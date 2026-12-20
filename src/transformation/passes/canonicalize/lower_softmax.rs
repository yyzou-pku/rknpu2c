// SPDX-License-Identifier: AGPL-3.0-only
//! Softmax canonicalization passes:
//! 1. `BatchContiguousSoftmaxHeadsPattern` (`WholeGraph`): merges contiguous independent
//!    `Softmax { axis: 1 }` heads into `Concat -> Softmax -> SpatialSlice`.
//! 2. `LowerSoftmaxPattern` (`WholeGraph` for stage-grouped LUT deduplication across contiguous
//!    channel Softmaxes, plus full-spatial Softmax pyramid lowering).

use super::factor_dim;
use crate::ir::graph::{
    ActKind, Graph, GraphNode, GraphOp, NodeId, QuantParam, TensorId, ValueRange,
};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, RewritePattern};
use anyhow::Result;

pub struct BatchContiguousSoftmaxHeadsPattern;

impl RewritePattern for BatchContiguousSoftmaxHeadsPattern {
    fn name(&self) -> &'static str {
        "BatchContiguousSoftmaxHeads"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::WholeGraph
    }

    fn rewrite_graph(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let has_sm1 = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::Softmax { axis: 1 }));
        if !has_sm1 {
            return Ok(false);
        }

        let is_batchable = |node: &GraphNode, g: &Graph| -> Option<(usize, usize)> {
            if node.dead || !matches!(node.op, GraphOp::Softmax { axis: 1 }) {
                return None;
            }
            let x_sh = &g.tensors[node.inputs[0].0].shape;
            if x_sh.len() == 3 && x_sh[0] == 1 && x_sh[2] <= 2048 {
                Some((x_sh[1], x_sh[2]))
            } else if x_sh.len() == 4 && x_sh[0] == 1 && x_sh[2] == 1 && x_sh[3] <= 2048 {
                Some((x_sh[1], x_sh[3]))
            } else {
                None
            }
        };

        let old_nodes = std::mem::take(&mut graph.nodes);
        let mut new_nodes = Vec::with_capacity(old_nodes.len() + 16);
        let mut changed = false;
        let mut i = 0usize;
        while i < old_nodes.len() {
            if let Some((c0, l0)) = is_batchable(&old_nodes[i], graph) {
                let x0_t = &graph.tensors[old_nodes[i].inputs[0].0];
                let y0_t = &graph.tensors[old_nodes[i].outputs[0].0];
                let (x0_dtype, x0_quant) = (x0_t.dtype, x0_t.quant.clone());
                let (y0_dtype, y0_quant) = (y0_t.dtype, y0_t.quant.clone());

                let mut j = i + 1;
                let mut tot_l = l0;
                let mut seen_outs = vec![old_nodes[i].outputs[0]];
                while j < old_nodes.len() {
                    let Some((cj, lj)) = is_batchable(&old_nodes[j], graph) else {
                        break;
                    };
                    let xj_t = &graph.tensors[old_nodes[j].inputs[0].0];
                    let yj_t = &graph.tensors[old_nodes[j].outputs[0].0];
                    if cj != c0
                        || tot_l + lj > 2048
                        || xj_t.dtype != x0_dtype
                        || xj_t.quant != x0_quant
                        || yj_t.dtype != y0_dtype
                        || yj_t.quant != y0_quant
                        || seen_outs.contains(&old_nodes[j].inputs[0])
                    {
                        break;
                    }
                    tot_l += lj;
                    seen_outs.push(old_nodes[j].outputs[0]);
                    j += 1;
                }

                if j - i >= 2 {
                    let base_name = old_nodes[i].name.clone();
                    let in_tids: Vec<TensorId> = old_nodes[i..j].iter().map(|n| n.inputs[0]).collect();
                    let out_tids: Vec<TensorId> = old_nodes[i..j].iter().map(|n| n.outputs[0]).collect();
                    let lens: Vec<usize> = old_nodes[i..j]
                        .iter()
                        .map(|n| is_batchable(n, graph).unwrap().1)
                        .collect();

                    let cat_tid = graph.add_intermediate(
                        format!("{base_name}_bcat"),
                        vec![1, c0, tot_l],
                        x0_dtype,
                        x0_quant,
                    );
                    new_nodes.push(GraphNode {
                        id: NodeId(new_nodes.len()),
                        name: format!("{base_name}_bcat"),
                        op: GraphOp::Concat { axis: 2 },
                        inputs: in_tids,
                        outputs: vec![cat_tid],
                        dead: false,
                    });

                    let sm_tid = graph.add_intermediate(
                        format!("{base_name}_bsm"),
                        vec![1, c0, tot_l],
                        y0_dtype,
                        y0_quant,
                    );
                    new_nodes.push(GraphNode {
                        id: NodeId(new_nodes.len()),
                        name: format!("{base_name}_bsm"),
                        op: GraphOp::Softmax { axis: 1 },
                        inputs: vec![cat_tid],
                        outputs: vec![sm_tid],
                        dead: false,
                    });

                    let mut off = 0u32;
                    for (hi, (&ot, &lh)) in out_tids.iter().zip(lens.iter()).enumerate() {
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{base_name}_bslice_{hi}"),
                            op: GraphOp::SpatialSlice { start: off, len: lh as u32 },
                            inputs: vec![sm_tid],
                            outputs: vec![ot],
                            dead: false,
                        });
                        off += lh as u32;
                    }
                    changed = true;
                    i = j;
                    continue;
                }
            }
            let mut n = old_nodes[i].clone();
            n.id = NodeId(new_nodes.len());
            new_nodes.push(n);
            i += 1;
        }
        graph.nodes = new_nodes;
        Ok(changed)
    }
}

pub struct LowerSoftmaxPattern;

impl RewritePattern for LowerSoftmaxPattern {
    fn name(&self) -> &'static str {
        "LowerSoftmax"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::WholeGraph
    }

    fn rewrite_graph(&self, graph: &mut Graph, target: &TargetSpec) -> Result<bool> {
        let has_softmax = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::Softmax { .. }));
        if !has_softmax {
            return Ok(false);
        }

        let old_nodes = std::mem::take(&mut graph.nodes);
        let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
        let mut changed = false;
        let mut emitted_channel_sm = false;

        // Group contiguous independent `Softmax { axis: 1 }` heads by stage
        // (all ReduceMax+Sub -> all Exp -> all Recip -> all Mul) so `LutCanonicalizePass`
        // deduplicates Exp/Recip LutInit across all heads.
        let mut sm_pre: Vec<GraphNode> = Vec::new();
        let mut sm_exp: Vec<GraphNode> = Vec::new();
        let mut sm_inv: Vec<GraphNode> = Vec::new();
        let mut sm_mul: Vec<GraphNode> = Vec::new();
        let mut sm_outs: Vec<TensorId> = Vec::new();
        let flush_sm = |new_nodes: &mut Vec<GraphNode>,
                        sm_pre: &mut Vec<GraphNode>,
                        sm_exp: &mut Vec<GraphNode>,
                        sm_inv: &mut Vec<GraphNode>,
                        sm_mul: &mut Vec<GraphNode>,
                        sm_outs: &mut Vec<TensorId>| {
            for buf in [sm_pre, sm_exp, sm_inv, sm_mul] {
                for mut gn in buf.drain(..) {
                    gn.id = NodeId(new_nodes.len());
                    new_nodes.push(gn);
                }
            }
            sm_outs.clear();
        };

        let add_f32_const = |graph: &mut Graph, name: String, shape: Vec<usize>, vals: &[f32]| {
            let mut bytes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            graph.add_tensor(
                name,
                shape,
                crate::ir::graph::DType::Fp32,
                QuantParam::None,
                crate::ir::graph::TensorRole::Constant,
                Some(bytes),
            )
        };

        for n in old_nodes {
            if !n.dead {
                if let GraphOp::Softmax { axis } = n.op {
                    let (x_tid, final_out) = (n.inputs[0], n.outputs[0]);
                    let x_sh = graph.tensors[x_tid.0].shape.clone();
                    let x_dtype = graph.tensors[x_tid.0].dtype;
                    let sub_sc = 12.0f32 / 255.0f32;
                    let exp_sc = 1.0f32 / 255.0f32;
                    let sub_quant = QuantParam::PerTensor { scale: sub_sc, zp: 127 };
                    let exp_quant = QuantParam::PerTensor { scale: exp_sc, zp: -128 };
                    let ws = 1.0f32 / 127.0f32;

                    if (x_sh.len() == 4 || x_sh.len() == 3) && axis == 1 {
                        if sm_outs.contains(&x_tid) {
                            flush_sm(
                                &mut new_nodes,
                                &mut sm_pre,
                                &mut sm_exp,
                                &mut sm_inv,
                                &mut sm_mul,
                                &mut sm_outs,
                            );
                        }
                        sm_outs.push(final_out);
                        let c_dim = x_sh[1];
                        let mut one_sh = x_sh.clone();
                        one_sh[1] = 1;

                        // Native RV1126B (F3) all-FP16 Softmax for 16-aligned channels (uses fast
                        // FP16 DWConv for Exp): eliminates INT8 1/255 exp underflow and 1/sum(exp)
                        // quantization error on Transformer attention heads.
                        if target.soc == crate::target::SocKind::Rv1126b
                            && c_dim >= 16
                            && c_dim % 16 == 0
                        {
                            let mut sh16 = x_sh.clone();
                            sh16[1] = 16;
                            let (x_sc, _x_zp) = graph.tensor_scale_zp(x_tid);

                            // 1. Exact max along C in INT8 (monotonic affine preserves exact argmax).
                            let m_tid = graph.add_intermediate_like(
                                format!("{}_sm_max", n.name),
                                x_tid,
                                one_sh.clone(),
                            );
                            sm_pre.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_max", n.name),
                                op: GraphOp::ReduceMax { axis: 1 },
                                inputs: vec![x_tid],
                                outputs: vec![m_tid],
                                dead: false,
                            });

                            // 2. Lift m (C=1 -> C=16) and x to FP16, then d = x - m in FP16.
                            let m16_w = graph.add_weight_i8(
                                format!("{}_sm_m16_w", n.name),
                                vec![16, 1, 1, 1],
                                vec![ws; 16],
                                vec![127i8 as u8; 16],
                            );
                            let m16_b = graph.add_zero_bias(
                                format!("{}_sm_m16_b", n.name),
                                x_sc,
                                &vec![ws; 16],
                            );
                            let m16_i8 = graph.add_intermediate_like(
                                format!("{}_sm_m16_i8", n.name),
                                x_tid,
                                sh16.clone(),
                            );
                            sm_pre.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_m16_i8", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                inputs: vec![m_tid, m16_w, m16_b],
                                outputs: vec![m16_i8],
                                dead: false,
                            });
                            let m16_fp16 = graph.add_intermediate(
                                format!("{}_sm_m16_fp16", n.name),
                                sh16.clone(),
                                crate::ir::graph::DType::Fp16,
                                QuantParam::None,
                            );
                            sm_pre.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_m16_to_fp16", n.name),
                                op: GraphOp::DataConvert {
                                    dst_dtype: crate::ir::graph::DType::Fp16,
                                },
                                inputs: vec![m16_i8],
                                outputs: vec![m16_fp16],
                                dead: false,
                            });
                            let mut neg_bcast = vec![0.0f32; c_dim * 16];
                            for oc in 0..c_dim {
                                neg_bcast[oc * 16] = -1.0;
                            }
                            let nb_w = add_f32_const(
                                graph,
                                format!("{}_sm_nb_w", n.name),
                                vec![c_dim, 16, 1, 1],
                                &neg_bcast,
                            );
                            let nb_b = add_f32_const(
                                graph,
                                format!("{}_sm_nb_b", n.name),
                                vec![c_dim],
                                &vec![0.0f32; c_dim],
                            );
                            let m_neg_fp16 = graph.add_intermediate(
                                format!("{}_sm_m_neg_fp16", n.name),
                                x_sh.clone(),
                                crate::ir::graph::DType::Fp16,
                                QuantParam::None,
                            );
                            sm_pre.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_m_neg_fp16", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                inputs: vec![m16_fp16, nb_w, nb_b],
                                outputs: vec![m_neg_fp16],
                                dead: false,
                            });
                            let x_fp16 = if x_dtype == crate::ir::graph::DType::Fp16 {
                                x_tid
                            } else {
                                let t = graph.add_intermediate(
                                    format!("{}_sm_x_fp16", n.name),
                                    x_sh.clone(),
                                    crate::ir::graph::DType::Fp16,
                                    QuantParam::None,
                                );
                                sm_pre.push(GraphNode {
                                    id: NodeId(0),
                                    name: format!("{}_sm_x_to_fp16", n.name),
                                    op: GraphOp::DataConvert {
                                        dst_dtype: crate::ir::graph::DType::Fp16,
                                    },
                                    inputs: vec![x_tid],
                                    outputs: vec![t],
                                    dead: false,
                                });
                                t
                            };
                            let d_fp16 = graph.add_intermediate(
                                format!("{}_sm_sub_fp16", n.name),
                                x_sh.clone(),
                                crate::ir::graph::DType::Fp16,
                                QuantParam::None,
                            );
                            sm_pre.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_sub_fp16", n.name),
                                op: GraphOp::Add,
                                inputs: vec![x_fp16, m_neg_fp16],
                                outputs: vec![d_fp16],
                                dead: false,
                            });

                            // 3. e = Exp(d_fp16) in FP16 via DWConv1x1 (c%16==0) or diagonal Conv1x1.
                            let (exp_grp, exp_w) = if c_dim % 16 == 0 {
                                (
                                    c_dim as u32,
                                    add_f32_const(
                                        graph,
                                        format!("{}_sm_exp_w", n.name),
                                        vec![c_dim, 1, 1, 1],
                                        &vec![1.0f32; c_dim],
                                    ),
                                )
                            } else {
                                let mut diag = vec![0.0f32; c_dim * c_dim];
                                for c in 0..c_dim {
                                    diag[c * c_dim + c] = 1.0;
                                }
                                (
                                    1u32,
                                    add_f32_const(
                                        graph,
                                        format!("{}_sm_exp_w", n.name),
                                        vec![c_dim, c_dim, 1, 1],
                                        &diag,
                                    ),
                                )
                            };
                            let exp_b = add_f32_const(
                                graph,
                                format!("{}_sm_exp_b", n.name),
                                vec![c_dim],
                                &vec![0.0f32; c_dim],
                            );
                            let e_fp16 = graph.add_intermediate(
                                format!("{}_sm_exp_fp16", n.name),
                                x_sh.clone(),
                                crate::ir::graph::DType::Fp16,
                                QuantParam::None,
                            );
                            graph.tensors[e_fp16.0].qmeta.pre_act_range =
                                Some(ValueRange::new(-12.0, 0.0));
                            graph.tensors[e_fp16.0].qmeta.calib_range =
                                Some(ValueRange::new(0.0, 1.0));
                            sm_exp.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_exp_fp16", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: exp_grp,
                                    dilation: [1, 1],
                                    act: ActKind::Exp,
                                },
                                inputs: vec![d_fp16, exp_w, exp_b],
                                outputs: vec![e_fp16],
                                dead: false,
                            });

                            // 4. inv = Recip(sum(e_fp16)) in FP16 -> broadcast to C -> y = e * inv.
                            let sum_w = add_f32_const(
                                graph,
                                format!("{}_sm_sum_w", n.name),
                                vec![16, c_dim, 1, 1],
                                &vec![1.0f32; 16 * c_dim],
                            );
                            let sum_b = add_f32_const(
                                graph,
                                format!("{}_sm_sum_b", n.name),
                                vec![16],
                                &vec![0.0f32; 16],
                            );
                            let inv16_fp16 = graph.add_intermediate(
                                format!("{}_sm_inv16_fp16", n.name),
                                sh16,
                                crate::ir::graph::DType::Fp16,
                                QuantParam::None,
                            );
                            graph.tensors[inv16_fp16.0].qmeta.pre_act_range =
                                Some(ValueRange::new(0.0, c_dim as f32));
                            graph.tensors[inv16_fp16.0].qmeta.calib_range =
                                Some(ValueRange::new(0.0, 1.0));
                            sm_inv.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_inv16_fp16", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::recip(1.0),
                                },
                                inputs: vec![e_fp16, sum_w, sum_b],
                                outputs: vec![inv16_fp16],
                                dead: false,
                            });
                            let mut inv_bcast_vals = vec![0.0f32; c_dim * 16];
                            for oc in 0..c_dim {
                                inv_bcast_vals[oc * 16] = 1.0;
                            }
                            let ib_w = add_f32_const(
                                graph,
                                format!("{}_sm_ib_w", n.name),
                                vec![c_dim, 16, 1, 1],
                                &inv_bcast_vals,
                            );
                            let ib_b = add_f32_const(
                                graph,
                                format!("{}_sm_ib_b", n.name),
                                vec![c_dim],
                                &vec![0.0f32; c_dim],
                            );
                            let inv_fp16 = graph.add_intermediate(
                                format!("{}_sm_inv_fp16", n.name),
                                x_sh.clone(),
                                crate::ir::graph::DType::Fp16,
                                QuantParam::None,
                            );
                            sm_mul.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_inv_bcast", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                inputs: vec![inv16_fp16, ib_w, ib_b],
                                outputs: vec![inv_fp16],
                                dead: false,
                            });
                            let out_dt = graph.tensors[final_out.0].dtype;
                            if out_dt == crate::ir::graph::DType::Fp16 {
                                sm_mul.push(GraphNode {
                                    id: NodeId(0),
                                    name: format!("{}_sm_mul_fp16", n.name),
                                    op: GraphOp::Mul,
                                    inputs: vec![e_fp16, inv_fp16],
                                    outputs: vec![final_out],
                                    dead: false,
                                });
                            } else {
                                let y_fp16 = graph.add_intermediate(
                                    format!("{}_sm_y_fp16", n.name),
                                    x_sh,
                                    crate::ir::graph::DType::Fp16,
                                    QuantParam::None,
                                );
                                sm_mul.push(GraphNode {
                                    id: NodeId(0),
                                    name: format!("{}_sm_mul_fp16", n.name),
                                    op: GraphOp::Mul,
                                    inputs: vec![e_fp16, inv_fp16],
                                    outputs: vec![y_fp16],
                                    dead: false,
                                });
                                sm_mul.push(GraphNode {
                                    id: NodeId(0),
                                    name: format!("{}_sm_to_i8", n.name),
                                    op: GraphOp::DataConvert { dst_dtype: out_dt },
                                    inputs: vec![y_fp16],
                                    outputs: vec![final_out],
                                    dead: false,
                                });
                            }
                            changed = true;
                            emitted_channel_sm = true;
                            continue;
                        }

                        let m_tid = graph.add_intermediate_like(format!("{}_sm_max", n.name), x_tid, one_sh.clone());
                        sm_pre.push(GraphNode {
                            id: NodeId(0),
                            name: format!("{}_sm_max", n.name),
                            op: GraphOp::ReduceMax { axis: 1 },
                            inputs: vec![x_tid],
                            outputs: vec![m_tid],
                            dead: false,
                        });

                        let d_tid = graph.add_intermediate(format!("{}_sm_sub", n.name), x_sh.clone(), x_dtype, sub_quant);
                        sm_pre.push(GraphNode {
                            id: NodeId(0),
                            name: format!("{}_sm_sub", n.name),
                            op: GraphOp::Sub,
                            inputs: vec![x_tid, m_tid],
                            outputs: vec![d_tid],
                            dead: false,
                        });

                        let ew = graph.add_weight_i8(format!("{}_sm_exp_w", n.name), vec![c_dim, 1, 1, 1], vec![ws; c_dim], vec![127i8 as u8; c_dim]);
                        let eb = graph.add_zero_bias(format!("{}_sm_exp_b", n.name), sub_sc, &vec![ws; c_dim]);
                        let e_tid = graph.add_intermediate(format!("{}_sm_exp", n.name), x_sh, x_dtype, exp_quant.clone());
                        sm_exp.push(GraphNode {
                            id: NodeId(0),
                            name: format!("{}_sm_exp", n.name),
                            op: GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: c_dim as u32, dilation: [1, 1], act: ActKind::Exp },
                            inputs: vec![d_tid, ew, eb],
                            outputs: vec![e_tid],
                            dead: false,
                        });

                        let sw = graph.add_weight_i8(format!("{}_sm_sum_w", n.name), vec![1, c_dim, 1, 1], vec![ws], vec![127i8 as u8; c_dim]);
                        let sb = graph.add_zero_bias(format!("{}_sm_sum_b", n.name), exp_sc, &[ws]);
                        let inv_tid = graph.add_intermediate(format!("{}_sm_inv", n.name), one_sh, x_dtype, exp_quant);
                        graph.tensors[inv_tid.0].qmeta.pre_act_range = Some(ValueRange::new(0.0, c_dim as f32));
                        graph.tensors[inv_tid.0].qmeta.calib_range = Some(ValueRange::new(0.0, 1.0));
                        sm_inv.push(GraphNode {
                            id: NodeId(0),
                            name: format!("{}_sm_inv", n.name),
                            op: GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::recip(1.0) },
                            inputs: vec![e_tid, sw, sb],
                            outputs: vec![inv_tid],
                            dead: false,
                        });

                        sm_mul.push(GraphNode {
                            id: NodeId(0),
                            name: format!("{}_sm_mul", n.name),
                            op: GraphOp::Mul,
                            inputs: vec![e_tid, inv_tid],
                            outputs: vec![final_out],
                            dead: false,
                        });
                        changed = true;
                        continue;
                    } else if (x_sh.len() == 3 && axis == 2)
                        || (x_sh.len() == 4 && axis == 3 && x_sh[2] == 1)
                        || (x_sh.len() == 4 && axis == 2 && x_sh[3] == 1)
                    {
                        flush_sm(&mut new_nodes, &mut sm_pre, &mut sm_exp, &mut sm_inv, &mut sm_mul, &mut sm_outs);
                        let c_dim = x_sh[1];
                        let (h_dim, w_dim) = if x_sh.len() == 3 {
                            let (h, w) = crate::transformation::analysis::layout::factor_spatial_len(x_sh[2]);
                            (h as usize, w as usize)
                        } else if axis == 2 {
                            (x_sh[2], 1usize)
                        } else {
                            (1usize, x_sh[3])
                        };
                        let s_tot = h_dim * w_dim;
                        let fh = factor_dim(h_dim);
                        let fw = factor_dim(w_dim);
                        // RV1126B PPU pooling kernel config fields (`kh_m1`, `kw_m1`) are 3-bit
                        // unsigned (max kernel 8; `factor_dim` factors up to 7). When spatial
                        // length has a prime factor > 7 (e.g. 11, 13, 17, 31, 37), transpose
                        // spatial <-> channel and delegate to channel-axis Softmax (exact, no
                        // kernel-size limit).
                        if fh.iter().any(|&f| f > 7) || fw.iter().any(|&f| f > 7) {
                            let y_dtype = graph.tensors[final_out.0].dtype;
                            let y_quant = graph.tensors[final_out.0].quant.clone();
                            let x_tr = graph.add_intermediate_like(
                                format!("{}_sm_tr_in", n.name),
                                x_tid,
                                vec![1, s_tot, c_dim],
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm_tr_in", n.name),
                                op: GraphOp::Transpose { perm: vec![0, 2, 1] },
                                inputs: vec![x_tid],
                                outputs: vec![x_tr],
                                dead: false,
                            });
                            let y_tr = graph.add_intermediate(
                                format!("{}_sm_tr_ch", n.name),
                                vec![1, s_tot, c_dim],
                                y_dtype,
                                y_quant,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm_ch", n.name),
                                op: GraphOp::Softmax { axis: 1 },
                                inputs: vec![x_tr],
                                outputs: vec![y_tr],
                                dead: false,
                            });
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm_tr_out", n.name),
                                op: GraphOp::Transpose { perm: vec![0, 2, 1] },
                                inputs: vec![y_tr],
                                outputs: vec![final_out],
                                dead: false,
                            });
                            changed = true;
                            emitted_channel_sm = true;
                            continue;
                        }
                        let steps = fh.len().max(fw.len());

                        // 1. m = MaxPool pyramid -> [1, C, 1, 1]
                        let mut cur_m = x_tid;
                        let (mut cur_h, mut cur_w) = (h_dim, w_dim);
                        for step in 0..steps {
                            let kh = *fh.get(step).unwrap_or(&1);
                            let kw = *fw.get(step).unwrap_or(&1);
                            cur_h /= kh;
                            cur_w /= kw;
                            let next_m = graph.add_intermediate_like(
                                format!("{}_sm_mp{step}", n.name),
                                x_tid,
                                vec![1, c_dim, cur_h, cur_w],
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm_mp{step}", n.name),
                                op: GraphOp::MaxPool { kernel: [kh as u32, kw as u32], stride: [kh as u32, kw as u32], pads: [0, 0, 0, 0] },
                                inputs: vec![cur_m],
                                outputs: vec![next_m],
                                dead: false,
                            });
                            cur_m = next_m;
                        }

                        // 2. d = Sub(x, m)
                        let d_tid = graph.add_intermediate(format!("{}_sm_sub", n.name), vec![1, c_dim, h_dim, w_dim], x_dtype, sub_quant);
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_sm_sub", n.name),
                            op: GraphOp::Sub,
                            inputs: vec![x_tid, cur_m],
                            outputs: vec![d_tid],
                            dead: false,
                        });

                        // 3. e = DWConv1x1(d, Exp)
                        let ew = graph.add_weight_i8(format!("{}_sm_exp_w", n.name), vec![c_dim, 1, 1, 1], vec![ws; c_dim], vec![127i8 as u8; c_dim]);
                        let eb = graph.add_zero_bias(format!("{}_sm_exp_b", n.name), sub_sc, &vec![ws; c_dim]);
                        let e_tid = graph.add_intermediate(format!("{}_sm_exp", n.name), vec![1, c_dim, h_dim, w_dim], x_dtype, exp_quant.clone());
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_sm_exp", n.name),
                            op: GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: c_dim as u32, dilation: [1, 1], act: ActKind::Exp },
                            inputs: vec![d_tid, ew, eb],
                            outputs: vec![e_tid],
                            dead: false,
                        });

                        // 4. AvgPool pyramid -> final DWConv fused with Recip(S)
                        let mut cur_s = e_tid;
                        let (mut sh_cur, mut sw_cur) = (h_dim, w_dim);
                        for step in 0..steps {
                            let kh = *fh.get(step).unwrap_or(&1);
                            let kw = *fw.get(step).unwrap_or(&1);
                            sh_cur /= kh;
                            sw_cur /= kw;
                            let is_last = step + 1 == steps;
                            let next_s = graph.add_intermediate(
                                format!("{}_sm_ap{step}", n.name),
                                vec![1, c_dim, sh_cur, sw_cur],
                                x_dtype,
                                exp_quant.clone(),
                            );
                            if is_last {
                                let aws = (1.0f32 / (kh * kw) as f32) / 127.0f32;
                                let aw = graph.add_weight_i8(
                                    format!("{}_sm_ap{step}_w", n.name),
                                    vec![c_dim, 1, kh, kw],
                                    vec![aws; c_dim],
                                    vec![127i8 as u8; c_dim * kh * kw],
                                );
                                let ab = graph.add_zero_bias(format!("{}_sm_ap{step}_b", n.name), exp_sc, &vec![aws; c_dim]);
                                graph.tensors[next_s.0].qmeta.pre_act_range = Some(ValueRange::new(0.0, 1.0));
                                graph.tensors[next_s.0].qmeta.calib_range = Some(ValueRange::new(0.0, 1.0));
                                new_nodes.push(GraphNode {
                                    id: NodeId(new_nodes.len()),
                                    name: format!("{}_sm_inv", n.name),
                                    op: GraphOp::Conv { stride: [kh as u32, kw as u32], pads: [0, 0, 0, 0], group: c_dim as u32, dilation: [1, 1], act: ActKind::recip(s_tot as f32) },
                                    inputs: vec![cur_s, aw, ab],
                                    outputs: vec![next_s],
                                    dead: false,
                                });
                            } else {
                                new_nodes.push(GraphNode {
                                    id: NodeId(new_nodes.len()),
                                    name: format!("{}_sm_ap{step}", n.name),
                                    op: GraphOp::AvgPool { kernel: [kh as u32, kw as u32], stride: [kh as u32, kw as u32], pads: [0, 0, 0, 0] },
                                    inputs: vec![cur_s],
                                    outputs: vec![next_s],
                                    dead: false,
                                });
                            }
                            cur_s = next_s;
                        }

                        // 5. y = Mul(e, inv_s)
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_sm_mul", n.name),
                            op: GraphOp::Mul,
                            inputs: vec![e_tid, cur_s],
                            outputs: vec![final_out],
                            dead: false,
                        });
                        changed = true;
                        continue;
                    }
                }
            }
            flush_sm(&mut new_nodes, &mut sm_pre, &mut sm_exp, &mut sm_inv, &mut sm_mul, &mut sm_outs);
            let mut node = n;
            node.id = NodeId(new_nodes.len());
            new_nodes.push(node);
        }
        flush_sm(&mut new_nodes, &mut sm_pre, &mut sm_exp, &mut sm_inv, &mut sm_mul, &mut sm_outs);
        graph.nodes = new_nodes;
        if emitted_channel_sm {
            self.rewrite_graph(graph, target)?;
        }
        Ok(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, TensorRole};
    use crate::transformation::passes::pattern::PatternRewritePass;
    use crate::transformation::passes::GraphPass;
    use std::collections::HashSet;

    #[test]
    fn sequential_channel_softmax_flushes_before_dependent_head() -> Result<()> {
        for c_dim in [16usize, 19usize] {
            let mut graph = Graph::default();
            let mut mk = |name: &str, role| {
                graph.add_tensor(
                    name.into(),
                    vec![1, c_dim, 8, 8],
                    DType::Int8,
                    QuantParam::PerTensor { scale: 0.05, zp: 0 },
                    role,
                    None,
                )
            };
            let x = mk("x", TensorRole::Input);
            let y1 = mk("y1", TensorRole::Intermediate);
            let y2 = mk("y2", TensorRole::Output);
            graph.inputs = vec![x];
            graph.outputs = vec![y2];
            graph.add_node("sm1".into(), GraphOp::Softmax { axis: 1 }, vec![x], vec![y1]);
            graph.add_node("sm2".into(), GraphOp::Softmax { axis: 1 }, vec![y1], vec![y2]);
            graph.rebuild_use_def();

            let target = TargetSpec::rv1126b();
            let changed = PatternRewritePass::single(LowerSoftmaxPattern).run(&mut graph, &target)?;
            assert!(changed);

            // Every node's non-constant inputs must be defined before use.
            let mut defined: HashSet<TensorId> = graph.inputs.iter().copied().collect();
            for t in &graph.tensors {
                if t.role == TensorRole::Constant {
                    defined.insert(t.id);
                }
            }
            for node in graph.live_nodes() {
                for &inp in &node.inputs {
                    assert!(
                        defined.contains(&inp),
                        "c_dim={c_dim}: node {} reads tensor {:?} before its producer",
                        node.name,
                        inp
                    );
                }
                for &out in &node.outputs {
                    defined.insert(out);
                }
            }
            assert!(defined.contains(&y2));
        }
        Ok(())
    }

    #[test]
    fn lowers_4d_vertical_1d_softmax_axis2() -> Result<()> {
        let mut graph = Graph::default();
        let x = graph.add_tensor(
            "x".into(),
            vec![1, 16, 16, 1],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.05, zp: 0 },
            TensorRole::Input,
            None,
        );
        let y = graph.add_tensor(
            "y".into(),
            vec![1, 16, 16, 1],
            DType::Int8,
            QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 },
            TensorRole::Output,
            None,
        );
        graph.inputs.push(x);
        graph.outputs.push(y);
        graph.add_node("sm_h".into(), GraphOp::Softmax { axis: 2 }, vec![x], vec![y]);

        let target = TargetSpec::rv1126b();
        let changed = PatternRewritePass::single(LowerSoftmaxPattern).run(&mut graph, &target)?;
        assert!(changed);
        assert!(
            !graph
                .nodes
                .iter()
                .any(|n| !n.dead && matches!(n.op, GraphOp::Softmax { .. })),
            "4D [1,C,H,1] Softmax axis=2 must be fully lowered"
        );
        Ok(())
    }

    #[test]
    fn prime_spatial_softmax_compiles_without_pooling_kernel_overflow() -> Result<()> {
        let target = TargetSpec::rv1126b();
        let tmp = std::env::temp_dir().join("rknpu2c_test_prime_spatial_sm");
        std::fs::create_dir_all(&tmp)?;
        for &l in &[13usize, 17, 31, 37] {
            let mut graph = Graph::default();
            let x = graph.add_tensor(
                "x".into(),
                vec![1, 16, l],
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Input,
                None,
            );
            let y = graph.add_tensor(
                "y".into(),
                vec![1, 16, l],
                DType::Int8,
                QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 },
                TensorRole::Output,
                None,
            );
            graph.inputs.push(x);
            graph.outputs.push(y);
            graph.add_node("sm_sp".into(), GraphOp::Softmax { axis: 2 }, vec![x], vec![y]);
            graph.rebuild_use_def();

            let out_rknn = tmp.join(format!("sm_l{l}.rknn"));
            crate::compile_graph(&mut graph, &target, &out_rknn, &crate::CompileOptions::default())?;
            assert!(out_rknn.exists(), "expected compiled rknn for prime L={l}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }
}
