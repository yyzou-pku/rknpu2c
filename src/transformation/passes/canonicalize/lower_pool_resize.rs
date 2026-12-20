// SPDX-License-Identifier: AGPL-3.0-only
//! Pooling, Gemm, and ResizeNearest lowering patterns:
//! - `FactorStridedAvgPoolPattern` (`Ops(&["AvgPool"])`)
//! - `FactorLargePoolPyramidPattern` (`Ops(&["GlobalAvgPool", "AvgPool"])`)
//! - `LowerGemmAndPoolToConvPattern` (`Ops(&["Gemm", "GlobalAvgPool", "AvgPool"])`)
//! - `ExpandResizeNearestPattern` (`Ops(&["ResizeNearest"])`)

use super::factor_dim;
use crate::ir::graph::{ActKind, GraphOp, NodeId};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

/// Factor large strided AvgPool (e.g. LPRNet 4x10 s=[4,2] -> 4x2 s=[4,2] + 1x5 s=[1,1])
/// when kernel > 7 along an axis where kernel is divisible by stride.
pub struct FactorStridedAvgPoolPattern;

impl RewritePattern for FactorStridedAvgPoolPattern {
    fn name(&self) -> &'static str {
        "FactorStridedAvgPool"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["AvgPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::AvgPool { kernel, stride, pads } = n.op else {
            return Ok(false);
        };
        if !(pads == [0, 0, 0, 0]
            && kernel != stride
            && (kernel[0] > 7 || kernel[1] > 7)
            && kernel[0] % stride[0].max(1) == 0
            && kernel[1] % stride[1].max(1) == 0
            && (kernel[0] / stride[0].max(1)) <= 7
            && (kernel[1] / stride[1].max(1)) <= 7)
        {
            return Ok(false);
        }
        let (x_id, y_id) = (n.inputs[0], n.outputs[0]);
        let sh = rewriter.graph.tensors[x_id.0].shape.clone();
        let k2_h = kernel[0] / stride[0];
        let k2_w = kernel[1] / stride[1];
        let mid_h = (sh[2] - stride[0] as usize) / stride[0] as usize + 1;
        let mid_w = (sh[3] - stride[1] as usize) / stride[1] as usize + 1;
        let mid_tid = rewriter.graph.add_intermediate_like(
            format!("{}_s1", n.name),
            x_id,
            vec![sh[0], sh[1], mid_h, mid_w],
        );
        rewriter.emit(
            format!("{}_s1", n.name),
            GraphOp::AvgPool { kernel: stride, stride, pads: [0, 0, 0, 0] },
            vec![x_id],
            vec![mid_tid],
        );
        rewriter.emit(
            format!("{}_s2", n.name),
            GraphOp::AvgPool { kernel: [k2_h, k2_w], stride: [1, 1], pads: [0, 0, 0, 0] },
            vec![mid_tid],
            vec![y_id],
        );
        Ok(true)
    }
}

/// Expand large `GlobalAvgPool` (`h > 7 || w > 7`) and large `stride == kernel` `AvgPool`
/// into exact divisor `AvgPool` pyramids so every stage fits natively in CNA depthwise conv (`k <= 7`).
pub struct FactorLargePoolPyramidPattern;

impl RewritePattern for FactorLargePoolPyramidPattern {
    fn name(&self) -> &'static str {
        "FactorLargePoolPyramid"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["GlobalAvgPool", "AvgPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let x_id = n.inputs[0];
        let sh = rewriter.graph.tensors[x_id.0].shape.clone();
        if sh.len() != 4 {
            return Ok(false);
        }
        let (kh_tot, kw_tot) = match n.op {
            GraphOp::GlobalAvgPool if sh[2] > 7 || sh[3] > 7 => (sh[2], sh[3]),
            GraphOp::AvgPool { kernel, stride, pads }
                if pads == [0, 0, 0, 0] && kernel == stride && (kernel[0] > 7 || kernel[1] > 7) =>
            {
                (kernel[0] as usize, kernel[1] as usize)
            }
            _ => return Ok(false),
        };

        let fh = factor_dim(kh_tot);
        let fw = factor_dim(kw_tot);
        let steps = fh.len().max(fw.len());
        let final_out = n.outputs[0];
        let mut cur_in = x_id;
        let (mut cur_h, mut cur_w) = (sh[2], sh[3]);
        for step in 0..steps {
            let kh = *fh.get(step).unwrap_or(&1);
            let kw = *fw.get(step).unwrap_or(&1);
            cur_h /= kh;
            cur_w /= kw;
            let cur_out = if step + 1 == steps {
                final_out
            } else {
                rewriter.graph.add_intermediate_like(
                    format!("{}_gap_s{step}", n.name),
                    x_id,
                    vec![sh[0], sh[1], cur_h, cur_w],
                )
            };
            // When an axis reduces to a single output element (`cur_h == 1` or `cur_w == 1`),
            // stride along that axis is mathematically irrelevant; clamp to 1 so prime factors
            // > 7 (e.g. 13 for 1440x832, 17 for 1920x1088) stay within CNA's 3-bit stride field.
            let sh_step = if cur_h == 1 { 1 } else { kh as u32 };
            let sw_step = if cur_w == 1 { 1 } else { kw as u32 };
            rewriter.emit(
                format!("{}_gap_s{step}", n.name),
                GraphOp::AvgPool {
                    kernel: [kh as u32, kw as u32],
                    stride: [sh_step, sw_step],
                    pads: [0, 0, 0, 0],
                },
                vec![cur_in],
                vec![cur_out],
            );
            cur_in = cur_out;
        }
        Ok(true)
    }
}

/// Lower `Gemm` -> 1x1 pointwise Conv, and `GlobalAvgPool`/`AvgPool` -> depthwise Conv.
pub struct LowerGemmAndPoolToConvPattern;

impl RewritePattern for LowerGemmAndPoolToConvPattern {
    fn name(&self) -> &'static str {
        "LowerGemmAndPoolToConv"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Gemm", "GlobalAvgPool", "AvgPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        match n.op {
            GraphOp::Gemm { .. } => {
                let w_id = n.inputs[1];
                let w_shape = rewriter.graph.tensors[w_id.0].shape.clone();
                if w_shape.len() == 2 {
                    rewriter.graph.tensors[w_id.0].shape = vec![w_shape[0], w_shape[1], 1, 1];
                }
                rewriter.emit(
                    n.name,
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    n.inputs,
                    n.outputs,
                );
                Ok(true)
            }
            GraphOp::GlobalAvgPool => {
                let x_id = n.inputs[0];
                let x_shape = rewriter.graph.tensors[x_id.0].shape.clone();
                let in_scale = rewriter.graph.tensor_scale(x_id);
                let (c, h, w) = (x_shape[1], x_shape[2], x_shape[3]);
                let ws = (1.0f32 / (h * w) as f32) / 127.0f32;
                let w_scales = vec![ws; c];
                let w_tid = rewriter.graph.add_weight_i8(
                    format!("{}_avg_w", n.name),
                    vec![c, 1, h, w],
                    w_scales.clone(),
                    vec![127i8 as u8; c * h * w],
                );
                let b_tid = rewriter.graph.add_zero_bias(format!("{}_avg_b", n.name), in_scale, &w_scales);
                rewriter.emit(
                    n.name,
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: c as u32,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    vec![x_id, w_tid, b_tid],
                    n.outputs,
                );
                Ok(true)
            }
            GraphOp::AvgPool { kernel, stride, pads } => {
                let x_id = n.inputs[0];
                let c = rewriter.graph.tensors[x_id.0].shape[1];
                let in_scale = rewriter.graph.tensor_scale(x_id);
                let (kh, kw) = (kernel[0] as usize, kernel[1] as usize);
                let ws = (1.0f32 / (kh * kw) as f32) / 127.0f32;
                let w_scales = vec![ws; c];
                let w_tid = rewriter.graph.add_weight_i8(
                    format!("{}_avgp_w", n.name),
                    vec![c, 1, kh, kw],
                    w_scales.clone(),
                    vec![127i8 as u8; c * kh * kw],
                );
                let b_tid = rewriter.graph.add_zero_bias(format!("{}_avgp_b", n.name), in_scale, &w_scales);
                rewriter.emit(
                    n.name,
                    GraphOp::Conv {
                        stride,
                        pads,
                        group: c as u32,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    vec![x_id, w_tid, b_tid],
                    n.outputs,
                );
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Expand `ResizeNearest(scale > 2, power of 2)` into chained 2x `ResizeNearest` nodes.
pub struct ExpandResizeNearestPattern;

impl RewritePattern for ExpandResizeNearestPattern {
    fn name(&self) -> &'static str {
        "ExpandResizeNearest"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["ResizeNearest"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::ResizeNearest { scale_h, scale_w } = n.op else {
            return Ok(false);
        };
        // RV1126B DPU supports 2x, 4x, and 8x nearest-neighbor upsampling natively in a single pass;
        // only decompose larger power-of-two scales (> 8) into chained 2x steps.
        if !(scale_h == scale_w && scale_h > 8 && scale_h.is_power_of_two()) {
            return Ok(false);
        }
        let steps = scale_h.trailing_zeros() as usize;
        let mut cur_in = n.inputs[0];
        let final_out = n.outputs[0];
        let base_shape = rewriter.graph.tensors[cur_in.0].shape.clone();
        for step in 0..steps {
            let cur_out = if step + 1 == steps {
                final_out
            } else {
                let factor = 1usize << (step + 1);
                rewriter.graph.add_intermediate_like(
                    format!("{}_x{factor}", n.name),
                    final_out,
                    vec![base_shape[0], base_shape[1], base_shape[2] * factor, base_shape[3] * factor],
                )
            };
            rewriter.emit(
                format!("{}_step{step}", n.name),
                GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 },
                vec![cur_in],
                vec![cur_out],
            );
            cur_in = cur_out;
        }
        Ok(true)
    }
}

/// Decompose large stride-1 same-padded `MaxPool(k > 8)` (e.g. SPP 9x9 / 13x13 in PP-YOLOE)
/// into an exact chain of `<= 7x7` `MaxPool`s, since RV1126B PPU `0x6034` only encodes 3-bit
/// `kh-1`/`kw-1` (`<= 8`).
pub struct DecomposeLargeMaxPoolPattern;

impl RewritePattern for DecomposeLargeMaxPoolPattern {
    fn name(&self) -> &'static str {
        "DecomposeLargeMaxPool"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["MaxPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::MaxPool { kernel: [kh, kw], stride: [1, 1], pads: [pt, pl, pb, pr] } = n.op
        else {
            return Ok(false);
        };
        if kh != kw || kh <= 8 || kh % 2 == 0 {
            return Ok(false);
        }
        let half = (kh - 1) / 2;
        if pt != half || pl != half || pb != half || pr != half {
            return Ok(false);
        }
        let mut step_ks: Vec<u32> = Vec::new();
        let mut rem = kh - 1;
        while rem > 6 {
            step_ks.push(5);
            rem -= 4;
        }
        if rem > 0 {
            step_ks.push(rem + 1);
        }
        let mut cur_in = n.inputs[0];
        let final_out = n.outputs[0];
        let out_shape = rewriter.graph.tensors[final_out.0].shape.clone();
        for (si, &sk) in step_ks.iter().enumerate() {
            let sp = (sk - 1) / 2;
            let cur_out = if si + 1 == step_ks.len() {
                final_out
            } else {
                rewriter.graph.add_intermediate_like(
                    format!("{}_mp{si}", n.name),
                    final_out,
                    out_shape.clone(),
                )
            };
            rewriter.emit(
                format!("{}_mp{si}", n.name),
                GraphOp::MaxPool {
                    kernel: [sk, sk],
                    stride: [1, 1],
                    pads: [sp, sp, sp, sp],
                },
                vec![cur_in],
                vec![cur_out],
            );
            cur_in = cur_out;
        }
        Ok(true)
    }
}
