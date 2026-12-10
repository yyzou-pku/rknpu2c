//! Lowers canonicalized Level 1 `Graph IR` into Level 2 `Engine IR`.

use crate::ir::engine::{
    CnaCoreDesc, DpuDesc, EngineGraph, EngineNode, EngineNodeId, MemoryDomain, PpuDesc,
    SurfaceId, SurfaceLayout, SurfaceTensor, TilePlan, WeightLayout,
};
use crate::ir::graph::{ActKind, DType, Graph, GraphOp, TensorId, TensorRole};
use crate::target::TargetSpec;
use anyhow::{bail, Result};
use std::collections::HashMap;

fn nchw_to_nhwc_u32(shape: &[usize]) -> [u32; 4] {
    match shape.len() {
        4 => [shape[0] as u32, shape[2] as u32, shape[3] as u32, shape[1] as u32],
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
    let mut needs_silu_lut = false;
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
                    needs_silu_lut = true;
                }
            }
        }
    }

    if needs_silu_lut {
        let eid = EngineNodeId(eg.nodes.len());
        eg.nodes.push(EngineNode {
            id: eid,
            name: "lut_init_silu".to_string(),
            cna_core: None,
            dpu: Some(DpuDesc {
                act: ActKind::Silu,
                ew_add_input: None,
                is_lut_init: true,
                is_concat: false,
                is_resize: false,
                is_fp16_to_i8: false,
                out_fp16: false,
            }),
            ppu: None,
            inputs: vec![],
            outputs: vec![],
            tile_plan: TilePlan::Full,
        });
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
                let is_dw = *group > 1 && *group as usize == w_shape[0] && w_shape[1] == 1;
                let is_pw = !is_dw && w_shape[2] == 1 && w_shape[3] == 1;
                let final_act = if conv_silu_out.contains_key(&idx) {
                    ActKind::Silu
                } else {
                    *act
                };

                // Handle --fp16-io on first conv with 1-channel input: insert FP16->I8 DPU conversion
                // right after 1-ch FP16 first conv (matching rkt_ml.cpp).
                let fc_fp16_1ch = fp16_io && is_first_conv && eg.surfaces[x_sid.0].dims_nhwc[3] == 1;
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
                            padding_same: pads.iter().any(|&p| p != 0),
                            depthwise: is_dw,
                            pointwise: is_pw,
                        }),
                        dpu: Some(DpuDesc {
                            act: final_act,
                            ew_add_input: None,
                            is_lut_init: false,
                            is_concat: false,
                            is_resize: false,
                            is_fp16_to_i8: false,
                            out_fp16: true,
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
                        dpu: Some(DpuDesc {
                            act: ActKind::None,
                            ew_add_input: None,
                            is_lut_init: false,
                            is_concat: false,
                            is_resize: false,
                            is_fp16_to_i8: true,
                            out_fp16: false,
                        }),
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
                            padding_same: pads.iter().any(|&p| p != 0),
                            depthwise: is_dw,
                            pointwise: is_pw,
                        }),
                        dpu: Some(DpuDesc {
                            act: final_act,
                            ew_add_input: None,
                            is_lut_init: false,
                            is_concat: false,
                            is_resize: false,
                            is_fp16_to_i8: false,
                            out_fp16: fp16_io && is_last,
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
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: None,
                    dpu: Some(DpuDesc {
                        act: ActKind::None,
                        ew_add_input: Some(b),
                        is_lut_init: false,
                        is_concat: false,
                        is_resize: false,
                        is_fp16_to_i8: false,
                        out_fp16: fp16_io && is_last,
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
                        padding_same: pads.iter().any(|&p| p != 0),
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
                    dpu: Some(DpuDesc {
                        act: ActKind::None,
                        ew_add_input: None,
                        is_lut_init: false,
                        is_concat: true,
                        is_resize: false,
                        is_fp16_to_i8: false,
                        out_fp16: false,
                    }),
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
                    dpu: Some(DpuDesc {
                        act: ActKind::None,
                        ew_add_input: None,
                        is_lut_init: false,
                        is_concat: false,
                        is_resize: true,
                        is_fp16_to_i8: false,
                        out_fp16: false,
                    }),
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
                let eid = EngineNodeId(eg.nodes.len());
                eg.nodes.push(EngineNode {
                    id: eid,
                    name: n.name.clone(),
                    cna_core: Some(CnaCoreDesc {
                        weight_surface: w_sid,
                        bias_surface: b_sid,
                        weight_layout: WeightLayout::CbufStandard,
                        stride: *stride,
                        padding_same: pads.iter().any(|&p| p != 0),
                        depthwise: false,
                        pointwise: false,
                    }),
                    dpu: Some(DpuDesc {
                        act: *act,
                        ew_add_input: None,
                        is_lut_init: false,
                        is_concat: false,
                        is_resize: false,
                        is_fp16_to_i8: false,
                        out_fp16: fp16_io && is_last,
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
                    dpu: Some(DpuDesc {
                        act: ActKind::None,
                        ew_add_input: Some(b),
                        is_lut_init: false,
                        is_concat: false,
                        is_resize: false,
                        is_fp16_to_i8: false,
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
