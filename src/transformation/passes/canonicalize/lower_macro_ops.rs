//! Lower high-level semantic macro `GraphOp`s (`L2Norm`, `ChannelSubsample`,
//! `MaxSigmoidAttn`, `DflHead`) into standard `GraphOp`s before downstream canonicalization.

use crate::ir::graph::{ActKind, GraphOp, NodeId, QuantParam, ValueRange};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

pub struct LowerMacroOpsPattern;

impl RewritePattern for LowerMacroOpsPattern {
    fn name(&self) -> &'static str {
        "LowerMacroOps"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["L2Norm", "ChannelSubsample", "MaxSigmoidAttn", "DflHead"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        match n.op {
            GraphOp::L2Norm => {
                let (x, y) = (n.inputs[0], n.outputs[0]);
                let x_sh = rewriter.graph.tensors[x.0].shape.clone();
                let c_in = x_sh[1];
                let x_dtype = rewriter.graph.tensors[x.0].dtype;
                let x_sc = match &rewriter.graph.tensors[x.0].quant {
                    QuantParam::PerTensor { scale, .. } => *scale,
                    _ => 1.0 / 127.0,
                };
                let x_max = (127.0 * x_sc).max(1e-3);
                let sq_max = (x_max * x_max).max(1e-4);
                let sq_sc = sq_max / 255.0;
                let sq_tid = rewriter.graph.add_intermediate(
                    format!("{}_sq", n.name),
                    x_sh.clone(),
                    x_dtype,
                    QuantParam::PerTensor { scale: sq_sc, zp: -128 },
                );
                rewriter.emit(format!("{}_sq", n.name), GraphOp::Mul, vec![x, x], vec![sq_tid]);

                let sum_max = (sq_max * (c_in as f32) * 0.25).max(1.0);
                let inv_max = 4.0f32;
                let ws = 1.0f32 / 127.0f32;
                let w_tid = rewriter.graph.add_weight_i8(
                    format!("{}_sum_w", n.name),
                    vec![1, c_in, 1, 1],
                    vec![ws],
                    vec![127i8 as u8; c_in],
                );
                let b_tid = rewriter.graph.add_zero_bias(format!("{}_sum_b", n.name), sq_sc, &[ws]);
                let mut inv_sh = x_sh;
                inv_sh[1] = 1;
                let inv_tid = rewriter.graph.add_intermediate(
                    format!("{}_inv", n.name),
                    inv_sh,
                    x_dtype,
                    QuantParam::PerTensor { scale: inv_max / 255.0, zp: -128 },
                );
                rewriter.graph.tensors[inv_tid.0].qmeta.pre_act_range =
                    Some(ValueRange::new(0.0, sum_max));
                rewriter.graph.tensors[inv_tid.0].qmeta.calib_range =
                    Some(ValueRange::new(0.0, inv_max));
                rewriter.emit(
                    format!("{}_rsqrt", n.name),
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::rsqrt(1e-12),
                    },
                    vec![sq_tid, w_tid, b_tid],
                    vec![inv_tid],
                );
                rewriter.emit(n.name, GraphOp::Mul, vec![x, inv_tid], vec![y]);
                Ok(true)
            }
            GraphOp::ChannelSubsample { stride_c } => {
                let (x, y) = (n.inputs[0], n.outputs[0]);
                let ic = rewriter.graph.tensors[x.0].shape[1];
                let oc = rewriter.graph.tensors[y.0].shape[1];
                let in_scale = rewriter.graph.tensor_scale(x);
                let ws = 1.0f32 / 127.0f32;
                let mut w_data = vec![0u8; oc * ic];
                for o in 0..oc {
                    let src_c = o * stride_c;
                    if src_c < ic {
                        w_data[o * ic + src_c] = 127i8 as u8;
                    }
                }
                let w_scales = vec![ws; oc];
                let w = rewriter.graph.add_weight_i8(
                    format!("{}_w", n.name),
                    vec![oc, ic, 1, 1],
                    w_scales.clone(),
                    w_data,
                );
                let b = rewriter.graph.add_zero_bias(format!("{}_b", n.name), in_scale, &w_scales);
                rewriter.emit(
                    n.name,
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
                Ok(true)
            }
            GraphOp::MaxSigmoidAttn { m_heads, c_head, n_text, h, w } => {
                let (feat, guide, y) = (n.inputs[0], n.inputs[1], n.outputs[0]);
                let mut f_heads = Vec::with_capacity(m_heads);
                let mut g_heads = Vec::with_capacity(m_heads);
                for mi in 0..m_heads {
                    f_heads.push(rewriter.graph.add_intermediate_like(
                        format!("{}_fh{mi}", n.name),
                        feat,
                        vec![1, c_head, h, w],
                    ));
                    g_heads.push(rewriter.graph.add_intermediate_like(
                        format!("{}_gh{mi}", n.name),
                        guide,
                        vec![1, c_head, n_text],
                    ));
                }
                rewriter.emit(
                    format!("{}_fsplit", n.name),
                    GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] },
                    vec![feat],
                    f_heads.clone(),
                );
                rewriter.emit(
                    format!("{}_gsplit", n.name),
                    GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] },
                    vec![guide],
                    g_heads.clone(),
                );
                let mut max_outs = Vec::with_capacity(m_heads);
                for mi in 0..m_heads {
                    let mm_out = rewriter.graph.add_intermediate_like(
                        format!("{}_mm{mi}", n.name),
                        y,
                        vec![1, n_text, h, w],
                    );
                    rewriter.emit(
                        format!("{}_mm{mi}", n.name),
                        GraphOp::MatMul { trans_a: true, trans_b: false, scale_mul: 1.0 },
                        vec![g_heads[mi], f_heads[mi]],
                        vec![mm_out],
                    );
                    let mx_out = rewriter.graph.add_intermediate_like(
                        format!("{}_mx{mi}", n.name),
                        y,
                        vec![1, 1, h, w],
                    );
                    rewriter.emit(
                        format!("{}_mx{mi}", n.name),
                        GraphOp::ReduceMax { axis: 1 },
                        vec![mm_out],
                        vec![mx_out],
                    );
                    max_outs.push(mx_out);
                }
                rewriter.emit(n.name, GraphOp::Concat { axis: 1 }, max_outs, vec![y]);
                Ok(true)
            }
            GraphOp::DflHead { n_groups, n_bins, w_vals, h, w } => {
                let (x, y) = (n.inputs[0], n.outputs[0]);
                let dtype = rewriter.graph.tensors[x.0].dtype;
                let sm_quant = QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 };
                let mut g_ins = Vec::with_capacity(n_groups);
                for gi in 0..n_groups {
                    g_ins.push(rewriter.graph.add_intermediate_like(
                        format!("{}_g{gi}", n.name),
                        x,
                        vec![1, n_bins, h, w],
                    ));
                }
                rewriter.emit(
                    format!("{}_split", n.name),
                    GraphOp::Split { axis: 1, splits: vec![n_bins; n_groups] },
                    vec![x],
                    g_ins.clone(),
                );
                let w_max = w_vals.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let ws = w_max / 127.0;
                let w_q: Vec<u8> = w_vals
                    .iter()
                    .map(|&v| (v / ws).round().clamp(-127.0, 127.0) as i8 as u8)
                    .collect();
                let mut g_outs = Vec::with_capacity(n_groups);
                for gi in 0..n_groups {
                    let sm_out = rewriter.graph.add_intermediate(
                        format!("{}_sm{gi}", n.name),
                        vec![1, n_bins, h, w],
                        dtype,
                        sm_quant.clone(),
                    );
                    rewriter.emit(
                        format!("{}_sm{gi}", n.name),
                        GraphOp::Softmax { axis: 1 },
                        vec![g_ins[gi]],
                        vec![sm_out],
                    );
                    let w_tid = rewriter.graph.add_weight_i8(
                        format!("{}_w{gi}", n.name),
                        vec![1, n_bins, 1, 1],
                        vec![ws],
                        w_q.clone(),
                    );
                    let b_tid =
                        rewriter.graph.add_zero_bias(format!("{}_b{gi}", n.name), 1.0 / 255.0, &[ws]);
                    let go = rewriter.graph.add_intermediate_like(
                        format!("{}_o{gi}", n.name),
                        y,
                        vec![1, 1, h, w],
                    );
                    rewriter.emit(
                        format!("{}_proj{gi}", n.name),
                        GraphOp::Conv {
                            stride: [1, 1],
                            pads: [0, 0, 0, 0],
                            group: 1,
                            dilation: [1, 1],
                            act: ActKind::None,
                        },
                        vec![sm_out, w_tid, b_tid],
                        vec![go],
                    );
                    g_outs.push(go);
                }
                rewriter.emit(n.name, GraphOp::Concat { axis: 1 }, g_outs, vec![y]);
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}
