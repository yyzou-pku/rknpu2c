// SPDX-License-Identifier: AGPL-3.0-only
//! Lowers canonicalized Level 1 `Graph IR` into Level 2 `Engine IR`.

use crate::ir::engine::{
    CnaCoreDesc, DpuOp, EngineGraph, EngineNode, EngineNodeId, EwBroadcast, EwOpKind, LutSpec,
    MemoryDomain, PpuDesc, SurfaceId, SurfaceLayout, SurfaceTensor, TilePlan, WeightLayout,
};
use crate::ir::graph::{ActKind, DType, Graph, GraphOp, QuantParam, TensorId, TensorRole, ValueRange};
use crate::target::TargetSpec;
use crate::transformation::analysis::dpu::{infer_broadcast, paired_read};
use anyhow::{bail, Result};
use std::collections::HashMap;

pub use crate::transformation::analysis::layout::factor_spatial_len;

/// For native FP16 Conv/Deconv + LUT, `PackCoefsPass` encodes `s_in = 16384 / x_max` as an
/// IEEE-754 `f16` BN multiplier (`max = 65504.0`). Ensure `x_range` has `abs_max >= 0.26`
/// (`16384 / 0.26 = 63015.4 < 65504.0`) so `s_in` never overflows `f16` to `+Inf`.
fn clamp_fp16_lut_x_range(x_range: Option<ValueRange>, is_fp16: bool) -> Option<ValueRange> {
    const MIN_FP16_LUT_XMAX: f32 = 0.26;
    if !is_fp16 {
        return x_range;
    }
    x_range.map(|r| {
        if r.abs_max() < MIN_FP16_LUT_XMAX {
            let lo = if r.min < 0.0 {
                r.min.min(-MIN_FP16_LUT_XMAX)
            } else {
                r.min
            };
            let hi = r.max.max(MIN_FP16_LUT_XMAX);
            ValueRange::new(lo, hi)
        } else {
            r
        }
    })
}

fn nchw_to_nhwc_u32(shape: &[usize]) -> [u32; 4] {
    match shape.len() {
        4 => [shape[0] as u32, shape[2] as u32, shape[3] as u32, shape[1] as u32],
        3 => {
            let (h, w) = factor_spatial_len(shape[2]);
            [shape[0] as u32, h, w, shape[1] as u32]
        }
        2 => [shape[0] as u32, 1, 1, shape[1] as u32],
        1 => [shape[0] as u32, 1, 1, 1],
        _ => [1, 1, 1, 1],
    }
}

pub fn lower_graph_to_engine(
    graph: &Graph,
    target: &TargetSpec,
    fp16_io: bool,
) -> Result<EngineGraph> {
    let mut eg = EngineGraph::default();
    eg.input_norm = graph.input_norm;
    let mut tid_to_sid: HashMap<TensorId, SurfaceId> = HashMap::new();

    // Create initial SurfaceTensors for every GraphTensor.
    for t in &graph.tensors {
        let is_const = t.role == TensorRole::Constant;
        let domain = if is_const {
            if t.dtype == DType::Int32 {
                MemoryDomain::DdrMisc
            } else {
                MemoryDomain::DdrWeight
            }
        } else if t.role == TensorRole::PersistentState {
            MemoryDomain::PersistentState
        } else {
            MemoryDomain::DdrScratch
        };

        let dims_nhwc = if is_const {
            // Check if this constant tensor is a 4D/3D activation operand (used by Add/Mul)
            // vs a Conv weight/bias: only Conv/Gemm/ConvTranspose weights use OIHW dims.
            let used_as_ew_const = t.users.iter().any(|&uid| {
                !graph.nodes[uid.0].dead
                    && matches!(
                        graph.nodes[uid.0].op,
                        GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Max { .. }
                    )
            });
            if used_as_ew_const {
                nchw_to_nhwc_u32(&t.shape)
            } else {
                match t.shape.len() {
                    4 => [t.shape[0] as u32, t.shape[1] as u32, t.shape[2] as u32, t.shape[3] as u32],
                    2 => [t.shape[0] as u32, t.shape[1] as u32, 1, 1],
                    1 => [t.shape[0] as u32, 1, 1, 1],
                    _ => [1, 1, 1, 1],
                }
            }
        } else {
            nchw_to_nhwc_u32(&t.shape)
        };

        let default_c2 = target.atomic_bytes / (t.dtype.byte_width() as u32).max(1);
        let layout = SurfaceLayout::Nc1hwc2 { c2: default_c2.max(1) };
        let (line_stride, surf_stride, byte_size) = layout.compute_geometry(dims_nhwc, t.dtype);

        let sid = SurfaceId(eg.surfaces.len());
        eg.surfaces.push(SurfaceTensor {
            id: sid,
            name: t.name.clone(),
            dims_nhwc,
            dtype: t.dtype,
            layout,
            quant: t.quant.clone(),
            domain,
            line_stride,
            surf_stride,
            ch_offset: 0,
            parent: None,
            byte_size,
            live_range: (0, 0),
            offset: 0,
        });
        tid_to_sid.insert(t.id, sid);
    }

    for &inp in &graph.inputs {
        eg.inputs.push(tid_to_sid[&inp]);
    }
    for &out in &graph.outputs {
        eg.outputs.push(tid_to_sid[&out]);
    }

    // Track whether any Conv+Sigmoid+Mul -> SiLU pattern exists.
    let mut skip_nodes = vec![false; graph.nodes.len()];

    // Pre-scan for Conv + Sigmoid + Mul (SiLU) fusion.
    let mut conv_silu_out: HashMap<usize, TensorId> = HashMap::new();
    for (idx, n) in graph.nodes.iter().enumerate() {
        if n.dead {
            continue;
        }
        if let GraphOp::Conv { act: ActKind::None, .. } = n.op {
            let y = n.outputs[0];
            if !graph.outputs.contains(&y) && graph.tensors[y.0].users.len() == 2 {
                let u0 = graph.tensors[y.0].users[0];
                let u1 = graph.tensors[y.0].users[1];
                let (sig_id, mul_id) = match (&graph.nodes[u0.0].op, &graph.nodes[u1.0].op) {
                    (GraphOp::Sigmoid, GraphOp::Mul) => (u0, u1),
                    (GraphOp::Mul, GraphOp::Sigmoid) => (u1, u0),
                    _ => continue,
                };
                let sig_out = graph.nodes[sig_id.0].outputs[0];
                if !graph.outputs.contains(&sig_out)
                    && graph.tensors[sig_out.0].users.len() == 1
                    && graph.nodes[mul_id.0].inputs.contains(&sig_out)
                    && graph.nodes[mul_id.0].inputs.contains(&y)
                {
                    skip_nodes[sig_id.0] = true;
                    skip_nodes[mul_id.0] = true;
                    conv_silu_out.insert(idx, graph.nodes[mul_id.0].outputs[0]);
                }
            }
        }
    }



    let mut is_first_conv = true;
    let mut ch_slice_alias: HashMap<SurfaceId, (SurfaceId, u32, [u32; 4])> = HashMap::new();
    let last_live_idx = graph
        .nodes
        .iter()
        .enumerate()
        .rev()
        .find(|(i, n)| !n.dead && !skip_nodes[*i])
        .map(|(i, _)| i)
        .unwrap_or(0);

    for (idx, n) in graph.nodes.iter().enumerate() {
        if n.dead || skip_nodes[idx] {
            continue;
        }
        let is_last = idx == last_live_idx;

        match &n.op {
            GraphOp::Conv {
                stride,
                pads,
                group,
                act,
                ..
            } => {
                let x_sid = tid_to_sid[&n.inputs[0]];
                let w_sid = tid_to_sid[&n.inputs[1]];
                let b_sid = tid_to_sid[&n.inputs[2]];
                let y_tid = conv_silu_out.get(&idx).copied().unwrap_or(n.outputs[0]);
                let y_sid = tid_to_sid[&y_tid];

                let w_shape = &graph.tensors[n.inputs[1].0].shape;
                let in_c = eg.surfaces[x_sid.0].dims_nhwc[3];
                let out_c = eg.surfaces[y_sid.0].dims_nhwc[3];
                let is_dw = *group > 1
                    && *group as usize == w_shape[0]
                    && w_shape[1] == 1
                    && in_c > 1
                    && out_c > 1;
                let is_pw = !is_dw && w_shape[2] == 1 && w_shape[3] == 1;
                let final_act = if conv_silu_out.contains_key(&idx) {
                    ActKind::Silu
                } else {
                    *act
                };
                let is_fp16_conv = graph.tensors[n.inputs[0].0].dtype == DType::Fp16
                    && graph.tensors[y_tid.0].dtype == DType::Fp16;
                let x_range = clamp_fp16_lut_x_range(
                    graph.tensors[y_tid.0]
                        .qmeta
                        .pre_act_range
                        .or_else(|| graph.tensors[n.inputs[0].0].effective_range()),
                    is_fp16_conv,
                );
                let y_range = graph.tensors[y_tid.0].effective_range();
                let conv_lut_id = LutSpec::from_act_with_ranges(final_act, x_range, y_range).map(|spec| {
                    let lid = eg.intern_lut(spec);
                    let lut_eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: lut_eid,
                        name: format!("{}_lut_load", n.name),
                        cna_core: None,
                        dpu: Some(DpuOp::LutInit {
                            lut_id: lid,
                            sync_prev: false,
                        }),
                        ppu: None,
                        inputs: vec![y_sid],
                        outputs: vec![y_sid],
                        tile_plan: TilePlan::Full,
                    });
                    lid
                });

                // Handle --fp16-io on first conv with 1-channel input: insert FP16->I8 DPU conversion
                // right after 1-ch FP16 first conv (matching rkt_ml.cpp).
                // RV1126B FirstConvF3 FP16 1-ch mode requires 8-pixel-aligned input width and
                // input window <= 4096 atoms.
                let x_in_h = eg.surfaces[x_sid.0].dims_nhwc[1];
                let x_in_w = eg.surfaces[x_sid.0].dims_nhwc[2];
                let fc_fp16_1ch = fp16_io
                    && is_first_conv
                    && !is_dw
                    && in_c == 1
                    && x_in_w > 0
                    && x_in_w % 8 == 0
                    && u64::from(x_in_h) * u64::from(x_in_w / 8) <= 4096
                    && w_shape[2] == 3
                    && w_shape[3] == 3
                    && stride[0] == 2
                    && stride[1] == 2;
                let weight_layout = if fc_fp16_1ch {
                    WeightLayout::CbufFirstConvFp16
                } else if is_dw {
                    WeightLayout::CbufDepthwise16
                } else if is_pw {
                    WeightLayout::CbufPointwise
                } else {
                    WeightLayout::CbufStandard
                };

                if fc_fp16_1ch {
                    eg.surfaces[x_sid.0].dtype = DType::Fp16;
                    let mid_sid = SurfaceId(eg.surfaces.len());
                    let mut mid_sf = eg.surfaces[y_sid.0].clone();
                    mid_sf.id = mid_sid;
                    mid_sf.name = format!("{}_fp16_mid", mid_sf.name);
                    mid_sf.dtype = DType::Fp16;
                    eg.surfaces.push(mid_sf);

                    let conv_eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: conv_eid,
                        name: n.name.clone(),
                        cna_core: Some(CnaCoreDesc {
                            weight_surface: w_sid,
                            bias_surface: b_sid,
                            weight_layout,
                            stride: *stride,
                            pads: *pads,
                            is_deconv: false,
                            depthwise: is_dw,
                            pointwise: is_pw,
                            in_ch_offset: 0,
                            in_byte_offset: 0,
                            in_view_override: None,
                            dynamic_weight: None,
                        }),
                        dpu: Some(DpuOp::ConvPost {
                            act: final_act,
                            lut_id: conv_lut_id,
                            ew_add: None,
                        }),
                        ppu: None,
                        inputs: vec![x_sid],
                        outputs: vec![mid_sid],
                        tile_plan: TilePlan::Full,
                    });

                    let cvt_eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: cvt_eid,
                        name: format!("{}_fp16_to_i8", n.name),
                        cna_core: None,
                        dpu: Some(DpuOp::Fp16ToI8 { quantize: false }),
                        ppu: None,
                        inputs: vec![mid_sid],
                        outputs: vec![y_sid],
                        tile_plan: TilePlan::Full,
                    });
                } else {
                    // Fuse standalone identity 1x1 DWConv+ReLU (emitted by LowerStandaloneActPattern)
                    // directly into a preceding single-use `Conv+Add` -> `Conv+Add+ReLU` (zero extra pass).
                    let kh_u = w_shape.get(2).copied().unwrap_or(1) as u32;
                    let kw_u = w_shape.get(3).copied().unwrap_or(1) as u32;
                    let is_id_relu = is_dw
                        && kh_u == 1
                        && kw_u == 1
                        && *stride == [1, 1]
                        && *pads == [0, 0, 0, 0]
                        && final_act == ActKind::Relu
                        && conv_lut_id.is_none()
                        && !(fp16_io && is_last)
                        && graph.tensors[n.inputs[1].0].name.ends_with("_id_w")
                        && !graph.outputs.contains(&n.inputs[0])
                        && graph.nodes.iter().filter(|m| m.inputs.contains(&n.inputs[0])).count() == 1;
                    let mut fused_add_relu = false;
                    if is_id_relu {
                        if let Some(prod_idx) = eg
                            .nodes
                            .iter()
                            .position(|en| en.outputs.first().copied() == Some(x_sid))
                        {
                            let can_fuse_relu = matches!(
                                &eg.nodes[prod_idx].dpu,
                                Some(DpuOp::ConvPost {
                                    act: ActKind::None,
                                    lut_id: None,
                                    ew_add: Some(_),
                                })
                            );
                            if can_fuse_relu {
                                let en = &mut eg.nodes[prod_idx];
                                if let Some(DpuOp::ConvPost { act, .. }) = &mut en.dpu {
                                    *act = ActKind::Relu;
                                }
                                en.outputs[0] = y_sid;
                                en.name = n.name.clone();
                                fused_add_relu = true;
                            }
                        }
                    }

                    let (eff_x_sid, eff_in_ch_offset, slice_view) =
                        if let Some(&(base_sid, ch_off, view_dims)) = ch_slice_alias.get(&x_sid) {
                            (base_sid, ch_off, Some([view_dims[1], view_dims[2], view_dims[3]]))
                        } else {
                            (x_sid, 0, None)
                        };

                    if fused_add_relu {
                        // Already fused into preceding Conv+Add.
                    } else {
                    // Allow zero-copy 2D Conv view over a contiguous 1D input `[1, L]` (`dims_nhwc = [1, 1, 1, L]`)
                    // when `w_ic == 16` (1 surface -> NC1HWC2 `[1, 1, H, kw, 16]` is byte-identical to linear `[1, L]`).
                    let x_dims = eg.surfaces[eff_x_sid.0].dims_nhwc;
                    let w_ic = w_shape.get(1).copied().unwrap_or(0) as u32;
                    let kw = kw_u;
                    let in_view_override = slice_view.or_else(|| {
                        if !is_dw
                            && x_dims[1] == 1
                            && x_dims[2] == 1
                            && w_ic == 16
                            && x_dims[3] > 16
                            && kw > 0
                            && x_dims[3] % (16 * kw) == 0
                        {
                            Some([x_dims[3] / (16 * kw), kw, 16])
                        } else {
                            None
                        }
                    });
                    if fp16_io && is_last && !is_dw && eg.surfaces[y_sid.0].dims_nhwc[3] <= 16 {
                        eg.surfaces[y_sid.0].dtype = DType::Fp16;
                    }
                    let eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: eid,
                        name: n.name.clone(),
                        cna_core: Some(CnaCoreDesc {
                            weight_surface: w_sid,
                            bias_surface: b_sid,
                            weight_layout,
                            stride: *stride,
                            pads: *pads,
                            is_deconv: false,
                            depthwise: is_dw,
                            pointwise: is_pw,
                            in_ch_offset: eff_in_ch_offset,
                            in_byte_offset: 0,
                            in_view_override,
                            dynamic_weight: None,
                        }),
                        dpu: Some(DpuOp::ConvPost {
                            act: final_act,
                            lut_id: conv_lut_id,
                            ew_add: None,
                        }),
                        ppu: None,
                        inputs: vec![eff_x_sid],
                        outputs: vec![y_sid],
                        tile_plan: TilePlan::Full,
                    });
                    }
                }
                is_first_conv = false;
            }
            GraphOp::Add => {
                let a = tid_to_sid[&n.inputs[0]];
                let b = tid_to_sid[&n.inputs[1]];
                let y = tid_to_sid[&n.outputs[0]];
                let bcast = infer_broadcast(
                    eg.surfaces[a.0].dims_nhwc,
                    eg.surfaces[b.0].dims_nhwc,
                    eg.surfaces[y.0].dims_nhwc,
                    [0, 0],
                ).map_err(|e| anyhow::anyhow!("{}: {e}", n.name))?;
                let has_const = matches!(eg.surfaces[a.0].domain, MemoryDomain::DdrWeight)
                    || matches!(eg.surfaces[b.0].domain, MemoryDomain::DdrWeight);

                // Fuse single-use Conv(act=None, !deconv, !dw) + residual Add into Conv's DPU EW
                // stage (scaling input_b via DPU_EW_CVT_SCALE_VALUE 0x4084, BN bypassed).
                let mut fused = false;
                if !(fp16_io && is_last) && !has_const && bcast == EwBroadcast::PerPixel
                    && paired_read(eg.surface(y).dims_nhwc[3], eg.surface(y).dtype)
                    && [a, b].iter().all(|&id| eg.surface(id).dims_nhwc == eg.surface(y).dims_nhwc)
                {
                    for &(cand_tid, cand_sid, other_sid) in
                        &[(n.inputs[0], a, b), (n.inputs[1], b, a)]
                    {
                        if graph.outputs.contains(&cand_tid) || graph.users(cand_tid).count() != 1
                        {
                            continue;
                        }
                        let Some(conv_idx) = eg
                            .nodes
                            .iter()
                            .position(|en| en.outputs.first().copied() == Some(cand_sid))
                        else {
                            continue;
                        };
                        // Ensure `other_sid` is already produced before `conv_idx` (or is a graph input).
                        let other_prod = eg
                            .nodes
                            .iter()
                            .position(|en| en.outputs.first().copied() == Some(other_sid));
                        if other_prod.is_some_and(|pi| pi >= conv_idx) {
                            continue;
                        }
                        let can_fuse = match (&eg.nodes[conv_idx].cna_core, &eg.nodes[conv_idx].dpu)
                        {
                            (
                                Some(cna),
                                Some(DpuOp::ConvPost {
                                    act: ActKind::None,
                                    lut_id: None,
                                    ew_add: None,
                                }),
                            ) if !cna.is_deconv
                                && !cna.depthwise
                                && !matches!(cna.weight_layout, WeightLayout::CbufFirstConvFp16) =>
                            {
                                let all_fp16 = eg.surfaces[eg.nodes[conv_idx].inputs[0].0].dtype
                                    == DType::Fp16
                                    && eg.surfaces[cand_sid.0].dtype == DType::Fp16
                                    && eg.surfaces[other_sid.0].dtype == DType::Fp16
                                    && eg.surfaces[y.0].dtype == DType::Fp16;
                                let dyn_has_scale = cna
                                    .dynamic_weight
                                    .is_some_and(|(_, _, sm)| (sm - 1.0).abs() > 1e-5);
                                if all_fp16 && !dyn_has_scale {
                                    true
                                } else if all_fp16 {
                                    false
                                } else {
                                    let in_sc = match &eg.surfaces[eg.nodes[conv_idx].inputs[0].0].quant
                                    {
                                        QuantParam::PerTensor { scale, .. } => *scale as f64,
                                        _ => 0.0,
                                    };
                                    let w_sc = if let Some((wsid, _, extra_mul)) = cna.dynamic_weight {
                                        match &eg.surfaces[wsid.0].quant {
                                            QuantParam::PerTensor { scale, .. } => {
                                                (*scale as f64) * (extra_mul as f64)
                                            }
                                            _ => 0.0,
                                        }
                                    } else {
                                        match &eg.surfaces[cna.weight_surface.0].quant {
                                            QuantParam::PerTensor { scale, .. } => *scale as f64,
                                            QuantParam::PerChannel { scales, .. } => {
                                                scales.iter().copied().fold(0.0f32, f32::max) as f64
                                            }
                                            _ => 0.0,
                                        }
                                    };
                                    let b_sc = match &eg.surfaces[other_sid.0].quant {
                                        QuantParam::PerTensor { scale, .. } => *scale as f64,
                                        _ => 0.0,
                                    };
                                    if in_sc > 0.0 && w_sc > 0.0 && b_sc > 0.0 {
                                        let ew_ratio = b_sc / (in_sc * w_sc);
                                        ew_ratio > 0.0 && ew_ratio < 32767.0
                                    } else {
                                        false
                                    }
                                }
                            }
                            _ => false,
                        };
                        if can_fuse {
                            let en = &mut eg.nodes[conv_idx];
                            if let Some(DpuOp::ConvPost { ew_add, .. }) = &mut en.dpu {
                                *ew_add = Some(other_sid);
                            }
                            en.inputs.push(other_sid);
                            en.outputs[0] = y;
                            en.name = n.name.clone();
                            fused = true;
                            break;
                        }
                    }
                }
                if !fused {
                    let eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: eid,
                        name: n.name.clone(),
                        cna_core: None,
                        dpu: Some(DpuOp::Elementwise {
                            op: EwOpKind::Add,
                            input_b: b,
                            broadcast: bcast,
                            a_ch_offset: 0,
                            b_ch_offset: 0,
                        }),
                        ppu: None,
                        inputs: vec![a, b],
                        outputs: vec![y],
                        tile_plan: TilePlan::Full,
                    });
                }
            }
            GraphOp::Sub => {
                let a = tid_to_sid[&n.inputs[0]];
                let b = tid_to_sid[&n.inputs[1]];
                let y = tid_to_sid[&n.outputs[0]];
                let bcast = infer_broadcast(
                    eg.surfaces[a.0].dims_nhwc,
                    eg.surfaces[b.0].dims_nhwc,
                    eg.surfaces[y.0].dims_nhwc,
                    [0, 0],
                ).map_err(|e| anyhow::anyhow!("{}: {e}", n.name))?;
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::Elementwise {
                        op: EwOpKind::Sub,
                        input_b: b,
                        broadcast: bcast,
                        a_ch_offset: 0,
                        b_ch_offset: 0,
                    }),
                    ppu: None,
                    inputs: vec![a, b],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::Max {
                a_ch_offset,
                b_ch_offset,
            } => {
                let a = tid_to_sid[&n.inputs[0]];
                let b = tid_to_sid[&n.inputs[1]];
                let y = tid_to_sid[&n.outputs[0]];
                let y_tid = n.outputs[0];
                let a_dims = eg.surfaces[a.0].dims_nhwc;
                let y_dims = eg.surfaces[y.0].dims_nhwc;
                // Zero-copy channel-slice elision: when `Max(x, x)` with identical 16-aligned
                // channel offsets feeds a single `Conv` (e.g. channel-split DWConv), alias it
                // directly via `CnaCoreDesc::in_ch_offset` with zero DDR copy.
                let is_zero_copy_ch_slice = n.inputs[0] == n.inputs[1]
                    && a_ch_offset == b_ch_offset
                    && *a_ch_offset % 16 == 0
                    && a_dims[1] == y_dims[1]
                    && a_dims[2] == y_dims[2]
                    && y_dims[3] % 16 == 0
                    && eg.surfaces[a.0].dtype == DType::Int8
                    && eg.surfaces[y.0].dtype == DType::Int8
                    && eg.surfaces[a.0].quant == eg.surfaces[y.0].quant
                    && !graph.outputs.contains(&y_tid)
                    && graph.nodes.iter().filter(|m| m.inputs.contains(&y_tid)).count() == 1
                    && graph.nodes.iter().any(|cons| {
                        cons.inputs.first().copied() == Some(y_tid)
                            && matches!(cons.op, GraphOp::Conv { .. })
                    });
                if is_zero_copy_ch_slice {
                    ch_slice_alias.insert(y, (a, *a_ch_offset, y_dims));
                    continue;
                }
                let bcast = infer_broadcast(
                    a_dims,
                    eg.surfaces[b.0].dims_nhwc,
                    y_dims,
                    [*a_ch_offset, *b_ch_offset],
                ).map_err(|e| anyhow::anyhow!("{}: {e}", n.name))?;
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::Elementwise {
                        op: EwOpKind::Max,
                        input_b: b,
                        broadcast: bcast,
                        a_ch_offset: *a_ch_offset,
                        b_ch_offset: *b_ch_offset,
                    }),
                    ppu: None,
                    inputs: vec![a, b],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::MaxPool {
                kernel,
                stride,
                pads,
            } => {
                let x = tid_to_sid[&n.inputs[0]];
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: None,
                    ppu: Some(PpuDesc {
                        kernel: *kernel,
                        stride: *stride,
                        pads: *pads,
                        flying_from_dpu: false,
                    }),
                    inputs: vec![x],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::Concat { axis } => {
                let ins: Vec<SurfaceId> = n.inputs.iter().map(|i| tid_to_sid[i]).collect();
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                // Reshape elimination can leave a pre-fold axis on a flattened
                // view. Only contiguous runs can be copied by SpatialConcat.
                let dims = |sid| eg.surface(sid).dims_nhwc;
                let pixels = |sid| u64::from(dims(sid)[1]) * u64::from(dims(sid)[2]);
                let dpu_op = if *axis != 1 && ins.iter().all(|&s| dims(s)[3] == dims(y)[3])
                    && ins.iter().map(|&s| pixels(s)).sum::<u64>() == pixels(y)
                    && (*axis == 2 || graph.tensor(n.outputs[0]).shape.len() == 3 || dims(y)[1] == 1)
                {
                    DpuOp::SpatialConcat
                } else if *axis == 1 && ins.iter().all(|&s| pixels(s) == pixels(y)) {
                    DpuOp::Concat
                } else {
                    bail!("{}: no contiguous DPU concat view for axis {axis}", n.name);
                };
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(dpu_op),
                    ppu: None,
                    inputs: ins,
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::ResizeNearest { .. } => {
                let x = tid_to_sid[&n.inputs[0]];
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::Resize),
                    ppu: None,
                    inputs: vec![x],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::ConvTranspose {
                stride,
                pads,
                act,
                ..
            } => {
                let x_sid = tid_to_sid[&n.inputs[0]];
                let w_sid = tid_to_sid[&n.inputs[1]];
                let b_sid = tid_to_sid[&n.inputs[2]];
                let y_sid = tid_to_sid[&n.outputs[0]];
                let is_fp16_deconv = graph.tensors[n.inputs[0].0].dtype == DType::Fp16
                    && graph.tensors[n.outputs[0].0].dtype == DType::Fp16;
                let x_range = clamp_fp16_lut_x_range(
                    graph.tensors[n.outputs[0].0]
                        .qmeta
                        .pre_act_range
                        .or_else(|| graph.tensors[n.inputs[0].0].effective_range()),
                    is_fp16_deconv,
                );
                let y_range = graph.tensors[n.outputs[0].0].effective_range();
                let deconv_lut_id = LutSpec::from_act_with_ranges(*act, x_range, y_range).map(|spec| {
                    let lid = eg.intern_lut(spec);
                    let lut_eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: lut_eid,
                        name: format!("{}_lut_load", n.name),
                        cna_core: None,
                        dpu: Some(DpuOp::LutInit {
                            lut_id: lid,
                            sync_prev: false,
                        }),
                        ppu: None,
                        inputs: vec![y_sid],
                        outputs: vec![y_sid],
                        tile_plan: TilePlan::Full,
                    });
                    lid
                });
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: Some(CnaCoreDesc {
                        weight_surface: w_sid,
                        bias_surface: b_sid,
                        weight_layout: WeightLayout::CbufStandard,
                        stride: *stride,
                        pads: *pads,
                        is_deconv: true,
                        depthwise: false,
                        pointwise: false,
                        in_ch_offset: 0,
                        in_byte_offset: 0,
                        in_view_override: None,
                        dynamic_weight: None,
                    }),
                    dpu: Some(DpuOp::ConvPost {
                        act: *act,
                        lut_id: deconv_lut_id,
                        ew_add: None,
                    }),
                    ppu: None,
                    inputs: vec![x_sid],
                    outputs: vec![y_sid],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::Mul => {
                let a = tid_to_sid[&n.inputs[0]];
                let b = tid_to_sid[&n.inputs[1]];
                let y = tid_to_sid[&n.outputs[0]];
                let bcast = infer_broadcast(
                    eg.surfaces[a.0].dims_nhwc,
                    eg.surfaces[b.0].dims_nhwc,
                    eg.surfaces[y.0].dims_nhwc,
                    [0, 0],
                ).map_err(|e| anyhow::anyhow!("{}: {e}", n.name))?;
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::Elementwise {
                        op: EwOpKind::Mul,
                        input_b: b,
                        broadcast: bcast,
                        a_ch_offset: 0,
                        b_ch_offset: 0,
                    }),
                    ppu: None,
                    inputs: vec![a, b],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::DynamicConv1x1 {
                in_ch_offset,
                wt_ch_offset,
                oc,
                scale_mul,
            } => {
                let x_sid = tid_to_sid[&n.inputs[0]];
                let w_sid = tid_to_sid[&n.inputs[1]];
                let y_sid = tid_to_sid[&n.outputs[0]];
                let in_dims = eg.surfaces[x_sid.0].dims_nhwc;
                let out_dims = eg.surfaces[y_sid.0].dims_nhwc;
                let valid_c = in_dims[3].saturating_sub(*in_ch_offset).clamp(1, 16);
                let eid = EngineNodeId(eg.nodes.len());
                let weights = eg.surface(w_sid);
                let pitch = u64::from(weights.dims_nhwc[1]) * u64::from(weights.dims_nhwc[2]);
                anyhow::ensure!(
                    pitch == (*oc as u64).next_multiple_of(2),
                    "{}: invalid dynamic weight pitch {pitch} for {oc} kernels", n.name
                );
                let dyn_wt_off = u32::try_from(
                    u64::from(*wt_ch_offset) * pitch * weights.dtype.byte_width() as u64,
                )?;
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: Some(CnaCoreDesc {
                        weight_surface: w_sid,
                        bias_surface: w_sid,
                        weight_layout: WeightLayout::CbufPointwise,
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        is_deconv: false,
                        depthwise: false,
                        pointwise: true,
                        in_ch_offset: *in_ch_offset,
                        in_byte_offset: 0,
                        in_view_override: Some([out_dims[1], out_dims[2], valid_c]),
                        dynamic_weight: Some((w_sid, dyn_wt_off, *scale_mul)),
                    }),
                    dpu: Some(DpuOp::ConvPost {
                        act: ActKind::None,
                        lut_id: None,
                        ew_add: None,
                    }),
                    ppu: None,
                    inputs: vec![x_sid, w_sid],
                    outputs: vec![y_sid],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::BlockTranspose4x4 {
                in_byte_offset,
                b_blocks,
                in_h_rows,
            } => {
                let x_sid = tid_to_sid[&n.inputs[0]];
                let w_sid = tid_to_sid[&n.inputs[1]];
                let b_sid = tid_to_sid[&n.inputs[2]];
                let y_sid = tid_to_sid[&n.outputs[0]];
                let pad_bottom = (4 * (*b_blocks)).saturating_sub(*in_h_rows);
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: Some(CnaCoreDesc {
                        weight_surface: w_sid,
                        bias_surface: b_sid,
                        weight_layout: WeightLayout::CbufStandard,
                        stride: [4, 4],
                        pads: [0, 0, pad_bottom, 0],
                        is_deconv: false,
                        depthwise: false,
                        pointwise: false,
                        in_ch_offset: 0,
                        in_byte_offset: *in_byte_offset,
                        in_view_override: Some([*in_h_rows, 4, 16]),
                        dynamic_weight: None,
                    }),
                    dpu: Some(DpuOp::ConvPost {
                        act: ActKind::None,
                        lut_id: None,
                        ew_add: None,
                    }),
                    ppu: None,
                    inputs: vec![x_sid],
                    outputs: vec![y_sid],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::AtomTranspose {
                s_in,
                p_in,
                dst_surf_atoms,
                dst_pix_offs,
                src_surf_atoms,
                src_pix_offs,
            } => {
                let ins: Vec<SurfaceId> = n.inputs.iter().map(|i| tid_to_sid[i]).collect();
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::AtomTranspose {
                        s_in: s_in.clone(),
                        p_in: *p_in,
                        dst_surf_atoms: *dst_surf_atoms,
                        dst_pix_offs: dst_pix_offs.clone(),
                        src_surf_atoms: src_surf_atoms.clone(),
                        src_pix_offs: src_pix_offs.clone(),
                    }),
                    ppu: None,
                    inputs: ins,
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::SpatialCrop2D { y0, x0, h, w } => {
                let x = tid_to_sid[&n.inputs[0]];
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::SpatialCrop2D {
                        y0: *y0,
                        x0: *x0,
                        h: *h,
                        w: *w,
                    }),
                    ppu: None,
                    inputs: vec![x],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::SpatialScatter2D {
                grid_h,
                grid_w,
                tile_h,
                tile_w,
            } => {
                let ins: Vec<SurfaceId> = n.inputs.iter().map(|i| tid_to_sid[i]).collect();
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::SpatialScatter2D {
                        grid_h: *grid_h,
                        grid_w: *grid_w,
                        tile_h: *tile_h,
                        tile_w: *tile_w,
                    }),
                    ppu: None,
                    inputs: ins,
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::SpatialSlice { start, len } => {
                let x = tid_to_sid[&n.inputs[0]];
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::SpatialSlice {
                        start: *start,
                        len: *len,
                    }),
                    ppu: None,
                    inputs: vec![x],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            GraphOp::DataConvert { dst_dtype } => {
                let x = tid_to_sid[&n.inputs[0]];
                let y = tid_to_sid[&n.outputs[0]];
                let src_dtype = eg.surfaces[x.0].dtype;
                let dpu = match (src_dtype, *dst_dtype) {
                    (DType::Int8, DType::Fp16) => DpuOp::I8ToFp16,
                    (DType::Fp16, DType::Int8) => DpuOp::Fp16ToI8 { quantize: true },
                    _ => bail!(
                        "Unsupported DataConvert {:?} -> {:?} on node '{}'",
                        src_dtype,
                        dst_dtype,
                        n.name
                    ),
                };
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(dpu),
                    ppu: None,
                    inputs: vec![x],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            other => bail!("Cannot lower uncanonicalized GraphOp {:?} to Engine IR", other),
        }
    }

    Ok(eg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fp16_io_does_not_promote_trailing_int8_depthwise_conv_output() -> Result<()> {
        let mut graph = Graph::default();
        let x = graph.add_tensor(
            "x".into(),
            vec![1, 16, 11, 11],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.05, zp: 0 },
            TensorRole::Input,
            None,
        );
        let w = graph.add_weight_i8("dw_w", vec![16, 1, 3, 3], vec![0.01; 16], vec![1u8; 16 * 9]);
        let b = graph.add_zero_bias("dw_b", 0.05, &vec![0.01; 16]);
        let y = graph.add_tensor(
            "y".into(),
            vec![1, 16, 11, 11],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.05, zp: 0 },
            TensorRole::Output,
            None,
        );
        graph.inputs = vec![x];
        graph.outputs = vec![y];
        graph.add_node(
            "dw".into(),
            GraphOp::Conv {
                stride: [1, 1],
                pads: [1, 1, 1, 1],
                group: 16,
                dilation: [1, 1],
                act: ActKind::None,
            },
            vec![x, w, b],
            vec![y],
        );
        graph.rebuild_use_def();

        let target = TargetSpec::rv1126b();
        let eg = lower_graph_to_engine(&graph, &target, true)?;
        let out_sid = eg.outputs[0];
        assert_eq!(
            eg.surfaces[out_sid.0].dtype,
            DType::Int8,
            "trailing INT8 DWConv must not promote output to Fp16 under fp16_io (hangs RV1126B DPU)"
        );
        Ok(())
    }

    #[test]
    fn fp16_lut_clamps_small_x_range_to_avoid_bn_f16_inf() {
        let clamped = clamp_fp16_lut_x_range(Some(ValueRange::new(0.0, 0.048)), true).unwrap();
        assert!(clamped.abs_max() >= 0.26);
        let spec = LutSpec::from_act_with_ranges(
            ActKind::rsqrt(1e-5),
            Some(clamped),
            Some(ValueRange::new(0.0, 100.0)),
        )
        .unwrap();
        let bn_scale = (16384.0 / spec.x_max()) as f32;
        assert!(
            half::f16::from_f32(bn_scale).is_finite(),
            "FP16 LUT BN scale {bn_scale} must fit in finite f16"
        );
        // INT8 Conv+LUT must remain untouched.
        let i8_r = clamp_fp16_lut_x_range(Some(ValueRange::new(0.0, 0.048)), false).unwrap();
        assert!((i8_r.max - 0.048).abs() < 1e-6);
    }
}
