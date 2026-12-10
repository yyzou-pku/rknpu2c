//! Lowers canonicalized Level 1 `Graph IR` into Level 2 `Engine IR`.

use crate::ir::engine::{
    CnaCoreDesc, DpuOp, EngineGraph, EngineNode, EngineNodeId, LutSpec, MemoryDomain, PpuDesc,
    SurfaceId, SurfaceLayout, SurfaceTensor, TilePlan, WeightLayout,
};
use crate::ir::graph::{ActKind, DType, Graph, GraphOp, QuantParam, TensorId, TensorRole};
use crate::target::TargetSpec;
use anyhow::{bail, Result};
use std::collections::HashMap;

fn nchw_to_nhwc_u32(shape: &[usize]) -> [u32; 4] {
    match shape.len() {
        4 => [shape[0] as u32, shape[2] as u32, shape[3] as u32, shape[1] as u32],
        3 => [shape[0] as u32, 1, shape[2] as u32, shape[1] as u32],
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
            match t.shape.len() {
                4 => [t.shape[0] as u32, t.shape[1] as u32, t.shape[2] as u32, t.shape[3] as u32],
                2 => [t.shape[0] as u32, t.shape[1] as u32, 1, 1],
                1 => [t.shape[0] as u32, 1, 1, 1],
                _ => [1, 1, 1, 1],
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
            if graph.tensors[y.0].users.len() == 2 {
                let u0 = graph.tensors[y.0].users[0];
                let u1 = graph.tensors[y.0].users[1];
                let (sig_id, mul_id) = match (&graph.nodes[u0.0].op, &graph.nodes[u1.0].op) {
                    (GraphOp::Sigmoid, GraphOp::Mul) => (u0, u1),
                    (GraphOp::Mul, GraphOp::Sigmoid) => (u1, u0),
                    _ => continue,
                };
                let sig_out = graph.nodes[sig_id.0].outputs[0];
                if graph.nodes[mul_id.0].inputs.contains(&sig_out)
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
                let conv_lut_id = LutSpec::from_act(final_act).map(|spec| {
                    let lid = eg.intern_lut(spec);
                    let lut_eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: lut_eid,
                        name: format!("{}_lut_load", n.name),
                        cna_core: None,
                        dpu: Some(DpuOp::LutInit {
                            lut_id: lid,
                            sync_prev: true,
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
                let fc_fp16_1ch = fp16_io
                    && is_first_conv
                    && !is_dw
                    && in_c == 1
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
                        }),
                        dpu: Some(DpuOp::ConvPost {
                            act: final_act,
                            lut_id: conv_lut_id,
                            out_fp16: true,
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
                        dpu: Some(DpuOp::Fp16ToI8),
                        ppu: None,
                        inputs: vec![mid_sid],
                        outputs: vec![y_sid],
                        tile_plan: TilePlan::Full,
                    });
                } else {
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
                        }),
                        dpu: Some(DpuOp::ConvPost {
                            act: final_act,
                            lut_id: conv_lut_id,
                            out_fp16: fp16_io && is_last,
                            ew_add: None,
                        }),
                        ppu: None,
                        inputs: vec![x_sid],
                        outputs: vec![y_sid],
                        tile_plan: TilePlan::Full,
                    });
                }
                is_first_conv = false;
            }
            GraphOp::Add => {
                let a = tid_to_sid[&n.inputs[0]];
                let b = tid_to_sid[&n.inputs[1]];
                let y = tid_to_sid[&n.outputs[0]];

                // Fuse single-use Conv(act=None, !deconv, !dw) + residual Add into Conv's DPU EW
                // stage (scaling input_b via DPU_EW_CVT_SCALE_VALUE 0x4084, BN bypassed).
                let mut fused = false;
                if !(fp16_io && is_last) {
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
                                    out_fp16: false,
                                    ew_add: None,
                                }),
                            ) if !cna.is_deconv
                                && !cna.depthwise
                                && !matches!(cna.weight_layout, WeightLayout::CbufFirstConvFp16) =>
                            {
                                let in_sc = match &eg.surfaces[eg.nodes[conv_idx].inputs[0].0].quant
                                {
                                    QuantParam::PerTensor { scale, .. } => *scale as f64,
                                    _ => 0.0,
                                };
                                let w_sc = match &eg.surfaces[cna.weight_surface.0].quant {
                                    QuantParam::PerTensor { scale, .. } => *scale as f64,
                                    QuantParam::PerChannel { scales, .. } => {
                                        scales.iter().copied().fold(0.0f32, f32::max) as f64
                                    }
                                    _ => 0.0,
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
                            is_mul: false,
                            input_b: b,
                            out_fp16: fp16_io && is_last,
                        }),
                        ppu: None,
                        inputs: vec![a, b],
                        outputs: vec![y],
                        tile_plan: TilePlan::Full,
                    });
                }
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
            GraphOp::Concat { .. } => {
                let ins: Vec<SurfaceId> = n.inputs.iter().map(|i| tid_to_sid[i]).collect();
                let y = tid_to_sid[&n.outputs[0]];
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::Concat),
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
                let deconv_lut_id = LutSpec::from_act(*act).map(|spec| {
                    let lid = eg.intern_lut(spec);
                    let lut_eid = EngineNodeId(eg.nodes.len());
                    eg.nodes.push(EngineNode {
                        id: lut_eid,
                        name: format!("{}_lut_load", n.name),
                        cna_core: None,
                        dpu: Some(DpuOp::LutInit {
                            lut_id: lid,
                            sync_prev: true,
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
                    }),
                    dpu: Some(DpuOp::ConvPost {
                        act: *act,
                        lut_id: deconv_lut_id,
                        out_fp16: fp16_io && is_last,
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
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuOp::Elementwise {
                        is_mul: true,
                        input_b: b,
                        out_fp16: fp16_io && is_last,
                    }),
                    ppu: None,
                    inputs: vec![a, b],
                    outputs: vec![y],
                    tile_plan: TilePlan::Full,
                });
            }
            other => bail!("Cannot lower uncanonicalized GraphOp {:?} to Engine IR", other),
        }
    }

    Ok(eg)
}
