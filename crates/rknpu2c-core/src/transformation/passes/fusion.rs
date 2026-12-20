// SPDX-License-Identifier: AGPL-3.0-only
//! Activation & affine-DWConv fusion pass:
//! - Conv + Sigmoid + Mul -> Conv(act = Silu)
//! - Conv + Relu / Gelu / HardSigmoid / HardSwish / Sigmoid / Tanh / Clip / LeakyRelu -> Conv(act = ...)
//! - ConvTranspose + Relu / Sigmoid -> ConvTranspose(act = ...)
//! - Conv(act = None) + 1x1 DWConv(stride=1, pads=0, act = A) -> Conv(act = A)
//!   (folds adjacent Mul(const) -> Add(const) chains and trailing affine DWConvs into one Conv).

use crate::ir::graph::{ActKind, DType, Graph, GraphOp, NodeId, QuantParam, TensorRole};
use crate::transformation::passes::GraphPass;
use crate::target::TargetSpec;
use anyhow::Result;

pub struct ActivationFusionPass;

fn per_channel_scales_zero_zp(q: &QuantParam, c: usize) -> Option<Vec<f64>> {
    match q {
        QuantParam::PerChannel { scales, zps, .. } if scales.len() == c && zps.len() == c => {
            if zps.iter().all(|&z| z == 0) {
                Some(scales.iter().map(|&s| s as f64).collect())
            } else {
                None
            }
        }
        QuantParam::PerTensor { scale, zp } if *zp == 0 => Some(vec![*scale as f64; c]),
        _ => None,
    }
}

fn read_i32_le(bytes: &[u8]) -> Option<Vec<i32>> {
    if bytes.len() % 4 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|ch| i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]))
            .collect(),
    )
}

/// Fold `Conv1(act=None) -> 1x1 DWConv2(stride=1, pads=0, dilation=1, act=act2)` into a single `Conv`.
fn try_fold_conv_affine_dw(graph: &mut Graph, nid: NodeId, uid: NodeId) -> bool {
    let (n1_inputs, y1, n1_name) = {
        let n1 = graph.node(nid);
        if n1.dead || n1.inputs.len() != 3 || n1.outputs.len() != 1 {
            return false;
        }
        if !matches!(n1.op, GraphOp::Conv { act: ActKind::None, .. }) {
            return false;
        }
        (n1.inputs.clone(), n1.outputs[0], n1.name.clone())
    };
    if graph.outputs.contains(&y1) {
        return false;
    }
    let (n2_inputs, y2, act2, group2) = {
        let n2 = graph.node(uid);
        if n2.dead || n2.inputs.len() != 3 || n2.outputs.len() != 1 || n2.inputs[0] != y1 {
            return false;
        }
        match n2.op {
            GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group,
                dilation: [1, 1],
                act,
            } => (n2.inputs.clone(), n2.outputs[0], act, group as usize),
            _ => return false,
        }
    };

    let (x_tid, w1_tid, b1_tid) = (n1_inputs[0], n1_inputs[1], n1_inputs[2]);
    let (w2_tid, b2_tid) = (n2_inputs[1], n2_inputs[2]);

    let x_t = &graph.tensors[x_tid.0];
    let y1_t = &graph.tensors[y1.0];
    let w1_t = &graph.tensors[w1_tid.0];
    let b1_t = &graph.tensors[b1_tid.0];
    let w2_t = &graph.tensors[w2_tid.0];
    let b2_t = &graph.tensors[b2_tid.0];

    if x_t.dtype != DType::Int8
        || y1_t.dtype != DType::Int8
        || w1_t.dtype != DType::Int8
        || b1_t.dtype != DType::Int32
        || w2_t.dtype != DType::Int8
        || b2_t.dtype != DType::Int32
    {
        return false;
    }

    if w1_t.shape.len() != 4 || w2_t.shape.len() != 4 {
        return false;
    }
    let c = w1_t.shape[0];
    if c <= 1 || group2 != c || w2_t.shape != [c, 1, 1, 1] {
        return false;
    }
    if b1_t.shape != [c] || b2_t.shape != [c] {
        return false;
    }

    let in_scale = match x_t.quant {
        QuantParam::PerTensor { scale, .. } if scale > 0.0 && scale.is_finite() => scale as f64,
        _ => return false,
    };
    let mid_scale = match y1_t.quant {
        QuantParam::PerTensor { scale, .. } if scale > 0.0 && scale.is_finite() => scale as f64,
        _ => return false,
    };

    let Some(w1_scales) = per_channel_scales_zero_zp(&w1_t.quant, c) else {
        return false;
    };
    let Some(w2_scales) = per_channel_scales_zero_zp(&w2_t.quant, c) else {
        return false;
    };
    let b1_scales = per_channel_scales_zero_zp(&b1_t.quant, c)
        .unwrap_or_else(|| w1_scales.iter().map(|&s| in_scale * s).collect());
    let b2_scales = per_channel_scales_zero_zp(&b2_t.quant, c)
        .unwrap_or_else(|| w2_scales.iter().map(|&s| mid_scale * s).collect());

    let (Some(w1_bytes), Some(b1_bytes), Some(w2_bytes), Some(b2_bytes)) = (
        w1_t.const_data.as_deref(),
        b1_t.const_data.as_deref(),
        w2_t.const_data.as_deref(),
        b2_t.const_data.as_deref(),
    ) else {
        return false;
    };
    let (Some(b1_i32), Some(b2_i32)) = (read_i32_le(b1_bytes), read_i32_le(b2_bytes)) else {
        return false;
    };
    if w2_bytes.len() != c || b1_i32.len() != c || b2_i32.len() != c {
        return false;
    }
    let k_size = w1_t.shape[1] * w1_t.shape[2] * w1_t.shape[3];
    if w1_bytes.len() != c * k_size || k_size == 0 {
        return false;
    }

    let mut new_w_bytes = vec![0u8; c * k_size];
    let mut new_w_scales = vec![0.0f32; c];
    let mut new_b_bytes = Vec::with_capacity(c * 4);
    let mut new_b_scales = vec![0.0f32; c];

    for oc in 0..c {
        let w2_real = (w2_bytes[oc] as i8 as f64) * w2_scales[oc];
        let b1_real = (b1_i32[oc] as f64) * b1_scales[oc];
        let b2_real = (b2_i32[oc] as f64) * b2_scales[oc];
        let b_new_real = w2_real * b1_real + b2_real;

        let ws_new: f64;
        if k_size == 1 {
            // Exact scalar requantization for 1x1 DWConv -> 1x1 DWConv
            let w1_real = (w1_bytes[oc] as i8 as f64) * w1_scales[oc];
            let w_new_real = w2_real * w1_real;
            if w_new_real.abs() > 1e-12 {
                ws_new = w_new_real.abs() / 127.0;
                let qw: i8 = if w_new_real >= 0.0 { 127 } else { -127 };
                new_w_bytes[oc] = qw as u8;
            } else {
                ws_new = (b_new_real.abs() / (in_scale * 1e6)).max(1e-6);
                new_w_bytes[oc] = 0u8;
            }
        } else if w2_real.abs() > 1e-12 {
            ws_new = w1_scales[oc] * w2_real.abs();
            let neg = w2_real < 0.0;
            let src = &w1_bytes[oc * k_size..(oc + 1) * k_size];
            let dst = &mut new_w_bytes[oc * k_size..(oc + 1) * k_size];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                let q = s as i8;
                let q2 = if neg {
                    if q == i8::MIN { i8::MAX } else { -q }
                } else {
                    q
                };
                *d = q2 as u8;
            }
        } else {
            ws_new = (b_new_real.abs() / (in_scale * 1e6)).max(1e-6);
            // new_w_bytes slice already zeroed
        }

        if !ws_new.is_finite() || ws_new <= 0.0 {
            return false;
        }
        let bs_new = in_scale * ws_new;
        if !bs_new.is_finite() || bs_new <= 0.0 {
            return false;
        }
        let qb_f = b_new_real / bs_new;
        if !qb_f.is_finite() || qb_f.abs() > 1e9 {
            return false;
        }
        let qb = qb_f.round() as i32;
        new_w_scales[oc] = ws_new as f32;
        new_b_scales[oc] = bs_new as f32;
        new_b_bytes.extend_from_slice(&qb.to_le_bytes());
    }

    let w1_shape = w1_t.shape.clone();
    let new_w_tid = graph.add_tensor(
        format!("{n1_name}_aff_w"),
        w1_shape,
        DType::Int8,
        QuantParam::PerChannel {
            axis: 0,
            scales: new_w_scales,
            zps: vec![0; c],
        },
        TensorRole::Constant,
        Some(new_w_bytes),
    );
    let new_b_tid = graph.add_tensor(
        format!("{n1_name}_aff_b"),
        vec![c],
        DType::Int32,
        QuantParam::PerChannel {
            axis: 0,
            scales: new_b_scales,
            zps: vec![0; c],
        },
        TensorRole::Constant,
        Some(new_b_bytes),
    );

    if let GraphOp::Conv { ref mut act, .. } = graph.node_mut(nid).op {
        *act = act2;
    }
    graph.node_mut(nid).inputs[1] = new_w_tid;
    graph.node_mut(nid).inputs[2] = new_b_tid;
    graph.replace_op_output(nid, 0, y2);
    graph.erase_node(uid);
    true
}

impl GraphPass for ActivationFusionPass {
    fn name(&self) -> &'static str {
        "ActivationFusion"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let mut any_changed = false;

        loop {
            let mut changed = false;
            for nid in graph.live_node_ids() {
                if graph.node(nid).dead {
                    continue;
                }
                let is_conv_none =
                    matches!(graph.node(nid).op, GraphOp::Conv { act: ActKind::None, .. });
                let is_deconv_none = matches!(
                    graph.node(nid).op,
                    GraphOp::ConvTranspose { act: ActKind::None, .. }
                );
                if !is_conv_none && !is_deconv_none {
                    continue;
                }

                let y = graph.node(nid).outputs[0];

                // Pattern 1: Conv(None) + Sigmoid + Mul(y, sig_out) -> Conv(Silu)
                if is_conv_none && !graph.outputs.contains(&y) {
                    let users: Vec<_> = graph.users(y).collect();
                    if users.len() == 2 {
                        let pair = match (&graph.node(users[0]).op, &graph.node(users[1]).op) {
                            (GraphOp::Sigmoid, GraphOp::Mul) => Some((users[0], users[1])),
                            (GraphOp::Mul, GraphOp::Sigmoid) => Some((users[1], users[0])),
                            _ => None,
                        };
                        if let Some((sig_id, mul_id)) = pair {
                            let sig_out = graph.node(sig_id).outputs[0];
                            if !graph.outputs.contains(&sig_out)
                                && graph.single_user(sig_out) == Some(mul_id)
                                && graph.node(mul_id).inputs.contains(&sig_out)
                            {
                                let mul_out = graph.node(mul_id).outputs[0];
                                if let GraphOp::Conv { ref mut act, .. } = graph.node_mut(nid).op {
                                    *act = ActKind::Silu;
                                }
                                graph.replace_op_output(nid, 0, mul_out);
                                graph.erase_node(sig_id);
                                graph.erase_node(mul_id);
                                changed = true;
                                continue;
                            }
                        }
                    }
                }

                // Pattern 2: single-user elementwise activation fusion
                let Some(uid) = graph.single_user(y) else {
                    continue;
                };
                if graph.outputs.contains(&y) {
                    continue;
                }
                let fused_act = match graph.node(uid).op {
                    GraphOp::Relu => Some(ActKind::Relu),
                    GraphOp::Gelu if is_conv_none => Some(ActKind::Gelu),
                    GraphOp::QuickGelu if is_conv_none => Some(ActKind::QuickGelu),
                    GraphOp::HardSwish if is_conv_none => Some(ActKind::HardSwish),
                    GraphOp::Tanh if is_conv_none => Some(ActKind::Tanh),
                    GraphOp::UnaryAct { act } if is_conv_none => Some(act),
                    GraphOp::HardSigmoid { alpha, beta } if is_conv_none => {
                        Some(ActKind::hard_sigmoid(alpha, beta))
                    }
                    GraphOp::Clip { min, max } if is_conv_none => {
                        if min == 0.0 && max >= 1e6 {
                            Some(ActKind::Relu)
                        } else {
                            Some(ActKind::clip(min, max))
                        }
                    }
                    GraphOp::LeakyRelu { alpha } if is_conv_none => Some(ActKind::leaky_relu(alpha)),
                    GraphOp::Sigmoid => Some(ActKind::Sigmoid),
                    _ => None,
                };

                if let Some(new_act) = fused_act {
                    let mid_tid = graph.node(nid).outputs[0];
                    let mid_range = graph.tensors[mid_tid.0].effective_range();
                    let act_out = graph.node(uid).outputs[0];
                    if graph.tensors[act_out.0].qmeta.pre_act_range.is_none() {
                        graph.tensors[act_out.0].qmeta.pre_act_range = mid_range;
                    }
                    match &mut graph.node_mut(nid).op {
                        GraphOp::Conv { act, .. } | GraphOp::ConvTranspose { act, .. } => {
                            *act = new_act;
                        }
                        _ => {}
                    }
                    graph.replace_op_output(nid, 0, act_out);
                    graph.erase_node(uid);
                    changed = true;
                    continue;
                }

                // Pattern 3: Conv(None) + 1x1 DWConv(stride=1, pads=0, act=A) -> Conv(act=A)
                if is_conv_none && try_fold_conv_affine_dw(graph, nid, uid) {
                    changed = true;
                }
            }

            // Pattern 4: Algebraic SE-residual fusion (`x + x * act(se) -> x * (act(se) + 1)`):
            //   s = Conv(..., act=HardSigmoid(a, b))
            //   t = Mul(x, s)
            //   y = Add(x, t)   (or Add(t, x))
            // => s' = Conv(..., act=HardSigmoidPlusOne(a, b)) in [1, 2], y = Mul(x, s')
            // Eliminates the full-resolution residual Add pass + intermediate buffer completely.
            let n_nodes2 = graph.nodes.len();
            for mul_idx in 0..n_nodes2 {
                let mul_nid = NodeId(mul_idx);
                if graph.node(mul_nid).dead || !matches!(graph.node(mul_nid).op, GraphOp::Mul) {
                    continue;
                }
                let mul_ins = graph.node(mul_nid).inputs.clone();
                if mul_ins.len() < 2 {
                    continue;
                }
                let t_tid = graph.node(mul_nid).outputs[0];
                if graph.outputs.contains(&t_tid) {
                    continue;
                }
                let Some(add_nid) = graph.single_user(t_tid) else {
                    continue;
                };
                if graph.node(add_nid).dead || !matches!(graph.node(add_nid).op, GraphOp::Add) {
                    continue;
                }
                let add_ins = graph.node(add_nid).inputs.clone();
                if add_ins.len() < 2 {
                    continue;
                }
                // Identify (x_tid, s_tid) such that Add takes (x_tid, t_tid) in either order.
                let (x_tid, s_tid) = if add_ins[0] == mul_ins[0] && add_ins[1] == t_tid
                    || add_ins[1] == mul_ins[0] && add_ins[0] == t_tid
                {
                    (mul_ins[0], mul_ins[1])
                } else if add_ins[0] == mul_ins[1] && add_ins[1] == t_tid
                    || add_ins[1] == mul_ins[1] && add_ins[0] == t_tid
                {
                    (mul_ins[1], mul_ins[0])
                } else {
                    continue;
                };
                if graph.outputs.contains(&s_tid) || graph.single_user(s_tid) != Some(mul_nid) {
                    continue;
                }
                let Some(conv_nid) = graph.tensors[s_tid.0].producer else {
                    continue;
                };
                if graph.node(conv_nid).dead {
                    continue;
                }
                let y_tid = graph.node(add_nid).outputs[0];
                if graph.tensors[s_tid.0].dtype != crate::ir::graph::DType::Int8
                    || graph.tensors[t_tid.0].dtype != crate::ir::graph::DType::Int8
                    || graph.tensors[y_tid.0].dtype != crate::ir::graph::DType::Int8
                {
                    continue;
                }
                let hs_params = match graph.node(conv_nid).op {
                    GraphOp::Conv {
                        act: ActKind::HardSigmoid { alpha_bits, beta_bits },
                        ..
                    } => Some((alpha_bits, beta_bits)),
                    _ => None,
                };
                let Some((alpha_bits, beta_bits)) = hs_params else {
                    continue;
                };
                if x_tid == s_tid {
                    continue;
                }
                if let GraphOp::Conv { act, .. } = &mut graph.node_mut(conv_nid).op {
                    *act = ActKind::HardSigmoidPlusOne { alpha_bits, beta_bits };
                }
                graph.tensors[s_tid.0].quant = QuantParam::PerTensor {
                    scale: 2.0 / 255.0,
                    zp: -128,
                };
                graph.tensors[s_tid.0].qmeta.calib_range =
                    Some(crate::ir::graph::ValueRange::new(1.0, 2.0));
                graph.replace_op_output(mul_nid, 0, y_tid);
                graph.erase_node(add_nid);
                changed = true;
            }
            if !changed {
                break;
            }
            graph.rebuild_use_def();
            any_changed = true;
        }
        Ok(any_changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silu_fusion_preserves_intermediate_graph_outputs() -> Result<()> {
        let mut graph = Graph::default();
        let x = graph.add_tensor(
            "x".into(),
            vec![1, 16, 8, 8],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.05, zp: 0 },
            TensorRole::Input,
            None,
        );
        let w = graph.add_weight_i8("w", vec![16, 16, 1, 1], vec![0.01; 16], vec![1u8; 256]);
        let b = graph.add_zero_bias("b", 0.05, &vec![0.01; 16]);
        let y = graph.add_tensor(
            "conv_out".into(),
            vec![1, 16, 8, 8],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.05, zp: 0 },
            TensorRole::Output,
            None,
        );
        let sig = graph.add_tensor(
            "sig_out".into(),
            vec![1, 16, 8, 8],
            DType::Int8,
            QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 },
            TensorRole::Intermediate,
            None,
        );
        let mul = graph.add_tensor(
            "mul_out".into(),
            vec![1, 16, 8, 8],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.05, zp: 0 },
            TensorRole::Output,
            None,
        );
        graph.inputs = vec![x];
        graph.outputs = vec![y, mul];
        graph.add_node(
            "conv".into(),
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
        graph.add_node("sig".into(), GraphOp::Sigmoid, vec![y], vec![sig]);
        graph.add_node("mul".into(), GraphOp::Mul, vec![y, sig], vec![mul]);
        graph.rebuild_use_def();

        let target = TargetSpec::rv1126b();
        let changed = ActivationFusionPass.run(&mut graph, &target)?;
        assert!(!changed, "must not fuse Conv+Sigmoid+Mul when Conv output is a graph output");
        assert!(graph.live_nodes().any(|n| n.outputs.contains(&y)));
        assert!(graph.live_nodes().any(|n| n.outputs.contains(&mul)));
        Ok(())
    }
}
