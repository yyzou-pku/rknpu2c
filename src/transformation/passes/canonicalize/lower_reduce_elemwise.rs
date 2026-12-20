// SPDX-License-Identifier: AGPL-3.0-only
//! Channel reduction, elementwise `Div`, and channel-broadcast expansion patterns:
//! - `LowerReduceSumMeanPattern` (`Ops(&["ReduceSum", "ReduceMean"])`)
//! - `LowerReduceMaxPattern` (`Ops(&["ReduceMax"])`)
//! - `LowerDivPattern` (`Ops(&["Div"])`)
//! - `ExpandChannelBroadcastPattern` (`Ops(&["Add", "Sub", "Mul", "Max"])`)

use crate::ir::graph::{ActKind, GraphOp, NodeId, QuantParam, TensorRole, ValueRange};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

/// Lower channel-axis `ReduceSum(axis=1)` / `ReduceMean(axis=1)` into an `OC=1` 1x1 Conv.
pub struct LowerReduceSumMeanPattern;

impl RewritePattern for LowerReduceSumMeanPattern {
    fn name(&self) -> &'static str {
        "LowerReduceSumMean"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["ReduceSum", "ReduceMean"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let is_rmean = matches!(n.op, GraphOp::ReduceMean { axis: 1 });
        let is_rsum = matches!(n.op, GraphOp::ReduceSum { axis: 1 });
        if !is_rmean && !is_rsum {
            return Ok(false);
        }
        let x_tid = n.inputs[0];
        let y_tid = n.outputs[0];
        let x_shape = rewriter.graph.tensors[x_tid.0].shape.clone();
        let y_shape = rewriter.graph.tensors[y_tid.0].shape.clone();
        if (x_shape.len() != 4 && x_shape.len() != 3)
            || y_shape.len() != x_shape.len()
            || y_shape[0] != x_shape[0]
            || y_shape[1] != 1
            || y_shape[2..] != x_shape[2..]
        {
            return Ok(false);
        }
        let c_in = x_shape[1];
        let in_scale = rewriter.graph.tensor_scale(x_tid);
        let ws = if is_rmean {
            (1.0f32 / (c_in.max(1) as f32)) / 127.0f32
        } else {
            1.0f32 / 127.0f32
        };
        let w_tid = rewriter.graph.add_weight_i8(
            format!("{}_red_w", n.name),
            vec![1, c_in, 1, 1],
            vec![ws],
            vec![127i8 as u8; c_in],
        );
        let b_tid = rewriter.graph.add_zero_bias(format!("{}_red_b", n.name), in_scale, &[ws]);
        rewriter.emit(
            n.name,
            GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None },
            vec![x_tid, w_tid, b_tid],
            n.outputs,
        );
        Ok(true)
    }
}

/// Lower channel-axis `ReduceMax(axis=1)` into a binary-tree of DPU EW `Max` operations.
pub struct LowerReduceMaxPattern;

impl RewritePattern for LowerReduceMaxPattern {
    fn name(&self) -> &'static str {
        "LowerReduceMax"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["ReduceMax"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        if !matches!(n.op, GraphOp::ReduceMax { axis: 1 }) {
            return Ok(false);
        }
        let (x_tid, final_out) = (n.inputs[0], n.outputs[0]);
        let x_shape = rewriter.graph.tensors[x_tid.0].shape.clone();
        if x_shape.len() != 4 && x_shape.len() != 3 {
            return Ok(false);
        }
        let in_scale = rewriter.graph.tensor_scale(x_tid);
        let mut cur_tid = x_tid;
        let mut cur_c = x_shape[1];
        let mut step = 0usize;
        let make_shape = |c: usize| -> Vec<usize> {
            let mut sh = x_shape.clone();
            sh[1] = c;
            sh
        };

        if cur_c <= 1 {
            let ws = 1.0f32 / 127.0f32;
            let w_tid = rewriter.graph.add_weight_i8(format!("{}_rmax_id_w", n.name), vec![1, 1, 1, 1], vec![ws], vec![127i8 as u8]);
            let b_tid = rewriter.graph.add_zero_bias(format!("{}_rmax_id_b", n.name), in_scale, &[ws]);
            rewriter.emit(
                n.name,
                GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None },
                vec![cur_tid, w_tid, b_tid],
                vec![final_out],
            );
            return Ok(true);
        }

        while cur_c > 1 {
            if cur_c >= 32 {
                let shift = (cur_c / 2) & !15;
                let out_c = cur_c - shift;
                let out_tid = if out_c == 1 {
                    final_out
                } else {
                    rewriter.graph.add_intermediate_like(format!("{}_rmax_s{step}", n.name), x_tid, make_shape(out_c))
                };
                rewriter.emit(
                    format!("{}_rmax_s{step}", n.name),
                    GraphOp::Max { a_ch_offset: 0, b_ch_offset: shift as u32 },
                    vec![cur_tid, cur_tid],
                    vec![out_tid],
                );
                cur_tid = out_tid;
                cur_c = out_c;
            } else {
                let half = cur_c / 2;
                let rem = cur_c - half;
                let ws = 1.0f32 / 127.0f32;
                let mut w_data = vec![0u8; rem * cur_c];
                for j in 0..half {
                    w_data[j * cur_c + (rem + j)] = 127i8 as u8;
                }
                if rem > half {
                    w_data[(rem - 1) * cur_c + (rem - 1)] = 127i8 as u8;
                }
                let w_scales = vec![ws; rem];
                let w_tid = rewriter.graph.add_weight_i8(format!("{}_rmax_sh{step}_w", n.name), vec![rem, cur_c, 1, 1], w_scales.clone(), w_data);
                let b_tid = rewriter.graph.add_zero_bias(format!("{}_rmax_sh{step}_b", n.name), in_scale, &w_scales);
                let hi_tid = rewriter.graph.add_intermediate_like(format!("{}_rmax_hi{step}", n.name), x_tid, make_shape(rem));
                rewriter.emit(
                    format!("{}_rmax_sh{step}", n.name),
                    GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None },
                    vec![cur_tid, w_tid, b_tid],
                    vec![hi_tid],
                );
                let out_tid = if rem == 1 {
                    final_out
                } else {
                    rewriter.graph.add_intermediate_like(format!("{}_rmax_s{step}", n.name), x_tid, make_shape(rem))
                };
                rewriter.emit(
                    format!("{}_rmax_s{step}", n.name),
                    GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 },
                    vec![cur_tid, hi_tid],
                    vec![out_tid],
                );
                cur_tid = out_tid;
                cur_c = rem;
            }
            step += 1;
        }
        Ok(true)
    }
}

/// Lower `Div(a, b)` into `inv_b = DWConv1x1(b, act=Inv) -> Mul(a, inv_b)`.
pub struct LowerDivPattern;

impl RewritePattern for LowerDivPattern {
    fn name(&self) -> &'static str {
        "LowerDiv"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Div"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        if n.inputs.len() != 2 {
            return Ok(false);
        }
        let (a_tid, b_tid, y_tid) = (n.inputs[0], n.inputs[1], n.outputs[0]);
        let b_sh = rewriter.graph.tensors[b_tid.0].shape.clone();
        let b_dtype = rewriter.graph.tensors[b_tid.0].dtype;
        let (b_sc, b_zp) = match rewriter.graph.tensors[b_tid.0].quant {
            QuantParam::PerTensor { scale, zp } => (scale, zp),
            _ => (1.0 / 127.0, 0),
        };
        let b_max = (((127 - b_zp) as f32) * b_sc)
            .abs()
            .max((((-128 - b_zp) as f32) * b_sc).abs())
            .max(1e-3);
        let y_max = (1.0 / b_sc.max(1e-3)).min(16.0);
        let inv_sc = y_max / 127.0;
        let c_b = if b_sh.len() >= 2 { b_sh[1] } else { 1 };
        let ws = 1.0f32 / 127.0f32;
        let w_scales = vec![ws; c_b];
        let w_tid = rewriter.graph.add_weight_i8(format!("{}_inv_w", n.name), vec![c_b, 1, 1, 1], w_scales.clone(), vec![127i8 as u8; c_b]);
        let b_zero = rewriter.graph.add_zero_bias(format!("{}_inv_b", n.name), b_sc, &w_scales);
        let inv_tid = rewriter.graph.add_intermediate(
            format!("{}_inv_out", n.name),
            b_sh,
            b_dtype,
            QuantParam::PerTensor { scale: inv_sc, zp: 0 },
        );
        rewriter.graph.tensors[inv_tid.0].qmeta.pre_act_range = Some(ValueRange::new(0.0, b_max));
        rewriter.graph.tensors[inv_tid.0].qmeta.calib_range = Some(ValueRange::new(0.0, y_max));
        rewriter.emit(
            format!("{}_inv", n.name),
            GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: c_b as u32, dilation: [1, 1], act: ActKind::Inv },
            vec![b_tid, w_tid, b_zero],
            vec![inv_tid],
        );
        rewriter.emit(n.name, GraphOp::Mul, vec![a_tid, inv_tid], vec![y_tid]);
        Ok(true)
    }
}

/// Expand channel-broadcast elementwise `[1, C, H, W] op [1, 1, H, W]` (`C > 1`) via a
/// 1x1 broadcast Conv `[C, 1, 1, 1]` on the single-channel operand.
pub struct ExpandChannelBroadcastPattern;

impl RewritePattern for ExpandChannelBroadcastPattern {
    fn name(&self) -> &'static str {
        "ExpandChannelBroadcast"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Add", "Sub", "Mul", "Max"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let mut n = rewriter.graph.node(node_id).clone();
        if n.inputs.len() != 2 {
            return Ok(false);
        }
        let sa = &rewriter.graph.tensors[n.inputs[0].0].shape;
        let sb = &rewriter.graph.tensors[n.inputs[1].0].shape;
        let sy = &rewriter.graph.tensors[n.outputs[0].0].shape;
        let sp_match = sa[2..] == sb[2..]
            || sa[2..].iter().all(|&d| d == 1)
            || sb[2..].iter().all(|&d| d == 1);
        if sa.len() != sb.len()
            || (sa.len() != 4 && sa.len() != 3)
            || !sp_match
            || sy.get(1).copied().unwrap_or(1) <= 1
        {
            return Ok(false);
        }
        let (bcast_idx, target_c) = if sa[1] > 1 && sb[1] == 1 {
            (1, sa[1])
        } else if sb[1] > 1 && sa[1] == 1 {
            (0, sb[1])
        } else {
            return Ok(false);
        };

        let src_tid = n.inputs[bcast_idx];
        if rewriter.graph.tensors[src_tid.0].role == TensorRole::Constant && sa[2..] == sb[2..] {
            // Spatial-broadcast constant `[1, 1, H, W]` is supported natively by DPU
            // `EwBroadcast::PerChannelByPixel` without materializing a Conv on a constant.
            return Ok(false);
        }
        let mut dst_sh = rewriter.graph.tensors[src_tid.0].shape.clone();
        dst_sh[1] = target_c;
        let in_scale = rewriter.graph.tensor_scale(src_tid);
        let ws = 1.0f32 / 127.0f32;
        let w_scales = vec![ws; target_c];
        let w_tid = rewriter.graph.add_weight_i8(format!("{}_bcast_w", n.name), vec![target_c, 1, 1, 1], w_scales.clone(), vec![127i8 as u8; target_c]);
        let b_tid = rewriter.graph.add_zero_bias(format!("{}_bcast_b", n.name), in_scale, &w_scales);
        let exp_tid = rewriter.graph.add_intermediate_like(format!("{}_bcast_out", n.name), src_tid, dst_sh);
        rewriter.emit(
            format!("{}_bcast", n.name),
            GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None },
            vec![src_tid, w_tid, b_tid],
            vec![exp_tid],
        );
        n.inputs[bcast_idx] = exp_tid;
        rewriter.emit(n.name, n.op, n.inputs, n.outputs);
        Ok(true)
    }
}
