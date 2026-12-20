// SPDX-License-Identifier: AGPL-3.0-only
//! Post-fusion lowering patterns:
//! - `LowerStandaloneActPattern` (`Ops(&["Relu", "Sigmoid", ...])`): lowers unfused standalone
//!   activations into 1x1 identity depthwise Conv with the activation attached.
//! - `SplitOversizedConvOcPattern` (`Ops(&["Conv"])`): splits RV1126B Conv nodes whose 32-OC
//!   weight group exceeds 192 KB (or OC > 8192) into smaller OC chunks + `Concat`.

use crate::ir::graph::{ActKind, GraphOp, NodeId, QuantParam, TensorRole};
use crate::target::{SocKind, TargetSpec};
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::{Context, Result};

pub struct LowerStandaloneActPattern;

impl RewritePattern for LowerStandaloneActPattern {
    fn name(&self) -> &'static str {
        "StandaloneAct"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&[
            "Relu",
            "Gelu",
            "QuickGelu",
            "HardSwish",
            "Tanh",
            "UnaryAct",
            "Sigmoid",
            "HardSigmoid",
            "Clip",
            "LeakyRelu",
            "Sqrt",
            "Log",
        ])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let act = match n.op {
            GraphOp::Relu => ActKind::Relu,
            GraphOp::Gelu => ActKind::Gelu,
            GraphOp::QuickGelu => ActKind::QuickGelu,
            GraphOp::HardSwish => ActKind::HardSwish,
            GraphOp::Tanh => ActKind::Tanh,
            GraphOp::UnaryAct { act } => act,
            GraphOp::Sigmoid => ActKind::Sigmoid,
            GraphOp::HardSigmoid { alpha, beta } => ActKind::hard_sigmoid(alpha, beta),
            GraphOp::Clip { min, max } => {
                if min == 0.0 && max >= 1e6 {
                    ActKind::Relu
                } else {
                    ActKind::clip(min, max)
                }
            }
            GraphOp::LeakyRelu { alpha } => ActKind::leaky_relu(alpha),
            GraphOp::Sqrt => ActKind::Sqrt,
            GraphOp::Log => ActKind::Log,
            _ => return Ok(false),
        };
        let x_tid = n.inputs[0];
        let x_shape = rewriter.graph.tensors[x_tid.0].shape.clone();
        if x_shape.len() != 4 && x_shape.len() != 3 && x_shape.len() != 2 {
            return Ok(false);
        }
        let c = x_shape[1];
        let in_scale = rewriter.graph.tensor_scale(x_tid);
        let ws = 1.0f32 / 127.0f32;
        let w_scales = vec![ws; c];
        let w_tid = rewriter.graph.add_weight_i8(
            format!("{}_id_w", n.name),
            vec![c, 1, 1, 1],
            w_scales.clone(),
            vec![127i8 as u8; c],
        );
        let b_tid = rewriter.graph.add_zero_bias(format!("{}_id_b", n.name), in_scale, &w_scales);
        rewriter.emit(
            n.name,
            GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group: c as u32,
                dilation: [1, 1],
                act,
            },
            vec![x_tid, w_tid, b_tid],
            n.outputs,
        );
        Ok(true)
    }
}

pub struct SplitOversizedConvOcPattern;

impl RewritePattern for SplitOversizedConvOcPattern {
    fn name(&self) -> &'static str {
        "ConvOcSplit"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Conv"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        target: &TargetSpec,
    ) -> Result<bool> {
        if target.soc != SocKind::Rv1126b {
            return Ok(false);
        }
        // RV1126B F3 CNA weight ring-buffer requires 1 spare bank of headroom out of max 4 weight
        // banks => max 3 usable weight banks (192 KB) per kernel group.
        const MAX_WT_GROUP_BYTES: usize = 192 * 1024;
        const MAX_HW_OC: usize = 8192;

        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::Conv { group, .. } = n.op else {
            return Ok(false);
        };
        if n.inputs.len() < 3 {
            return Ok(false);
        }
        let (x_tid, w_tid, b_tid, y_tid) = (n.inputs[0], n.inputs[1], n.inputs[2], n.outputs[0]);
        let wt = &rewriter.graph.tensors[w_tid.0];
        if wt.shape.len() != 4 || wt.const_data.is_none() {
            return Ok(false);
        }
        let (oc, ic, kh, kw) = (wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3]);

        if group != 1 {
            return Ok(false);
        }
        let ic_aligned = (ic + 15) & !15;
        let chunk = if oc > 16 && ic_aligned * kh * kw * 32 > MAX_WT_GROUP_BYTES {
            16
        } else if oc > MAX_HW_OC {
            MAX_HW_OC
        } else {
            return Ok(false);
        };

        let wt = rewriter.graph.tensors[w_tid.0].clone();
        let bt = rewriter.graph.tensors[b_tid.0].clone();
        let yt = rewriter.graph.tensors[y_tid.0].clone();
        let w_raw = wt.const_data.as_deref().unwrap();
        let b_raw = bt.const_data.as_deref().unwrap();
        let w_stride = ic * kh * kw;

        let mut branch_outs = Vec::new();
        let (mut o0, mut ci) = (0usize, 0usize);
        while o0 < oc {
            let o1 = (o0 + chunk).min(oc);
            let oc_c = o1 - o0;
            let w_quant = match &wt.quant {
                QuantParam::PerChannel { axis, scales, zps } => QuantParam::PerChannel {
                    axis: *axis,
                    scales: scales[o0..o1].to_vec(),
                    zps: zps[o0..o1].to_vec(),
                },
                other => other.clone(),
            };
            let cw_tid = rewriter.graph.add_tensor(
                format!("{}_oc{ci}_w", n.name),
                vec![oc_c, ic, kh, kw],
                wt.dtype,
                w_quant,
                TensorRole::Constant,
                Some(w_raw[o0 * w_stride..o1 * w_stride].to_vec()),
            );
            let b_quant = match &bt.quant {
                QuantParam::PerChannel { axis, scales, zps } => QuantParam::PerChannel {
                    axis: *axis,
                    scales: scales[o0..o1].to_vec(),
                    zps: zps[o0..o1].to_vec(),
                },
                other => other.clone(),
            };
            let cb_tid = rewriter.graph.add_tensor(
                format!("{}_oc{ci}_b", n.name),
                vec![oc_c],
                bt.dtype,
                b_quant,
                TensorRole::Constant,
                Some(b_raw[o0 * 4..o1 * 4].to_vec()),
            );
            let mut cy_shape = yt.shape.clone();
            cy_shape[1] = oc_c;
            let cy_tid = rewriter.graph.add_intermediate_like(format!("{}_oc{ci}_out", n.name), y_tid, cy_shape);
            rewriter.emit(format!("{}_oc{ci}", n.name), n.op.clone(), vec![x_tid, cw_tid, cb_tid], vec![cy_tid]);
            branch_outs.push(cy_tid);
            o0 = o1;
            ci += 1;
        }
        rewriter.emit(format!("{}_oc_cat", n.name), GraphOp::Concat { axis: 1 }, branch_outs, vec![y_tid]);
        Ok(true)
    }
}


/// Split after precision selection so the CBUF model sees the actual
/// feature width and each branch takes its own slice of the final constants.
pub struct SplitDepthwisePattern;

impl RewritePattern for SplitDepthwisePattern {
    fn name(&self) -> &'static str {
        "DepthwiseChannelSplit"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Conv"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        target: &TargetSpec,
    ) -> Result<bool> {
        if target.soc != SocKind::Rv1126b {
            return Ok(false);
        }
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::Conv { group, stride, pads, dilation, act } = n.op else {
            return Ok(false);
        };
        if n.inputs.len() < 3 {
            return Ok(false);
        }
        let (x_tid, w_tid, b_tid, y_tid) = (n.inputs[0], n.inputs[1], n.inputs[2], n.outputs[0]);
        let wt = &rewriter.graph.tensors[w_tid.0];
        if wt.shape.len() != 4 || wt.const_data.is_none() {
            return Ok(false);
        }
        let (oc, ic, kh, kw) = (wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3]);

        if group <= 1 || group as usize != oc || ic != 1 {
            return Ok(false);
        }
        let input = &rewriter.graph.tensors[x_tid.0];
        let (channels, height, width) = match input.shape[..] {
            [_, c, h, w] => (c, h.try_into()?, w.try_into()?),
            [_, c, spatial] => {
                let (h, w) = crate::transformation::analysis::layout::factor_spatial_len(spatial);
                (c, h, w)
            }
            _ => return Ok(false),
        };
        anyhow::ensure!(channels == oc, "invalid depthwise input channel count");
        let bytes = input.dtype.byte_width() as u32;
        let mut max_c = crate::transformation::analysis::cbuf::depthwise_chunk(
            width, height, oc.try_into()?, bytes,
            kh.try_into()?, kw.try_into()?,
        ).ok_or_else(|| anyhow::anyhow!(
            "{}: no F3 CBUF partition for one depthwise channel group at width {width}, kernel {kh}x{kw}",
            n.name
        ))? as usize;
        // Keep the large-kernel overlap optimization for windows that fit
        // but would spend more than half their rows on repeated reads.
        if kh >= 5 && oc >= 96 && oc % 16 == 0 && height as usize >= 2 * kh {
            let entries = crate::transformation::analysis::cbuf::cna_entries_per_slice(
                width, oc as u32 * bytes,
            );
            if u64::from(entries) * 2 * kh as u64 > 6 * 1024 {
                max_c = max_c.min(64);
            }
        }
        if max_c >= oc {
            return Ok(false);
        }
        let wt = rewriter.graph.tensors[w_tid.0].clone();
        let bt = rewriter.graph.tensors[b_tid.0].clone();
        let xt = rewriter.graph.tensors[x_tid.0].clone();
        let yt = rewriter.graph.tensors[y_tid.0].clone();
        let w_raw = wt.const_data.as_deref().context("missing depthwise weights")?;
        let b_raw = bt.const_data.as_deref().context("missing depthwise bias")?;
        let w_stride = kh.checked_mul(kw).and_then(|k| k.checked_mul(wt.dtype.byte_width()))
            .context("depthwise kernel size overflow")?;
        let b_stride = bt.dtype.byte_width();
        anyhow::ensure!(
            oc.checked_mul(w_stride) == Some(w_raw.len()) && oc.checked_mul(b_stride) == Some(b_raw.len()),
            "{}: malformed depthwise constants", n.name
        );

        let mut branch_outs = Vec::new();
        let (mut o0, mut ci) = (0usize, 0usize);
        while o0 < oc {
            let o1 = (o0 + max_c).min(oc);
            let oc_c = o1 - o0;
            let mut cx_shape = xt.shape.clone();
            cx_shape[1] = oc_c;
            let cx_tid = rewriter.graph.add_intermediate_like(format!("{}_dw{ci}_in", n.name), x_tid, cx_shape);
            rewriter.emit(
                format!("{}_dw{ci}_slice", n.name),
                GraphOp::Max { a_ch_offset: o0 as u32, b_ch_offset: o0 as u32 },
                vec![x_tid, x_tid],
                vec![cx_tid],
            );
            let w_quant = match &wt.quant {
                QuantParam::PerChannel { axis, scales, zps } => QuantParam::PerChannel {
                    axis: *axis,
                    scales: scales[o0..o1].to_vec(),
                    zps: zps[o0..o1].to_vec(),
                },
                other => other.clone(),
            };
            let cw_tid = rewriter.graph.add_tensor(
                format!("{}_dw{ci}_w", n.name),
                vec![oc_c, 1, kh, kw],
                wt.dtype,
                w_quant,
                TensorRole::Constant,
                Some(w_raw[o0 * w_stride..o1 * w_stride].to_vec()),
            );
            let b_quant = match &bt.quant {
                QuantParam::PerChannel { axis, scales, zps } => QuantParam::PerChannel {
                    axis: *axis,
                    scales: scales[o0..o1].to_vec(),
                    zps: zps[o0..o1].to_vec(),
                },
                other => other.clone(),
            };
            let cb_tid = rewriter.graph.add_tensor(
                format!("{}_dw{ci}_b", n.name),
                vec![oc_c],
                bt.dtype,
                b_quant,
                TensorRole::Constant,
                Some(b_raw[o0 * b_stride..o1 * b_stride].to_vec()),
            );
            let mut cy_shape = yt.shape.clone();
            cy_shape[1] = oc_c;
            let cy_tid = rewriter.graph.add_intermediate_like(format!("{}_dw{ci}_out", n.name), y_tid, cy_shape);
            rewriter.emit(
                format!("{}_dw{ci}", n.name),
                GraphOp::Conv { stride, pads, group: oc_c as u32, dilation, act },
                vec![cx_tid, cw_tid, cb_tid],
                vec![cy_tid],
            );
            branch_outs.push(cy_tid);
            o0 = o1;
            ci += 1;
        }
        rewriter.emit(format!("{}_dw_cat", n.name), GraphOp::Concat { axis: 1 }, branch_outs, vec![y_tid]);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, Graph};
    use crate::transformation::passes::pattern::PatternRewritePass;
    use crate::transformation::passes::GraphPass;

    #[test]
    fn standalone_sqrt_and_log_lower_to_depthwise_conv_act() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.01, zp: 0 };
        let x = g.add_tensor("x".into(), vec![1, 16, 8, 8], DType::Int8, q.clone(), TensorRole::Input, None);
        let mid = g.add_intermediate("mid", vec![1, 16, 8, 8], DType::Int8, q.clone());
        let y = g.add_tensor("y".into(), vec![1, 16, 8, 8], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.emit_sqrt("sqrt0", x, mid);
        g.emit_log("log0", mid, y);

        let pass = PatternRewritePass::single(LowerStandaloneActPattern);
        let changed = pass.run(&mut g, &target).unwrap();
        assert!(changed);
        let live_ops: Vec<&GraphOp> = g.nodes.iter().filter(|n| !n.dead).map(|n| &n.op).collect();
        assert_eq!(live_ops.len(), 2);
        assert!(matches!(live_ops[0], GraphOp::Conv { group: 16, act: ActKind::Sqrt, .. }));
        assert!(matches!(live_ops[1], GraphOp::Conv { group: 16, act: ActKind::Log, .. }));
    }
}
