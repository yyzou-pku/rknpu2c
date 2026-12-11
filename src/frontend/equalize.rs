//! Pre-quantization weight & activation equalization passes:
//! 1. **CLE (`cross_layer_equalize`)**: Data-free Cross-Layer Weight Equalization (Nagel et al. 2019,
//!    matches RKNPU `PTQ`) across `Conv -> [Relu|LeakyRelu|MaxPool|Resize]* -> Conv`
//!    pairs. Mathematically exact in FP32; balances per-channel weight/activation dynamic ranges.
//! 2. **SmoothQuant (`smooth_quant_equalize`)**: Activation-aware channel migration (Xiao et al. 2023,
//!    matches RKNPU `PTQ`) using calibrated `ch_abs_max` across `Mul(gamma)+Add(beta) ->
//!    [MatMul/Conv]+` (e.g. Transformer LayerNorm -> Q/K/V or FFN) and linear `Conv -> Conv` pairs.

use crate::frontend::onnx::proto;
use crate::frontend::onnx_ir::{OnnxGraph, OpId};
use std::collections::HashMap;

/// Data-free Cross-Layer Weight Equalization (CLE) on FP32 `OnnxGraph`.
/// Returns the number of equalized `(conv1, conv2)` pairs.
pub fn cross_layer_equalize(g: &mut OnnxGraph, max_iters: usize) -> usize {
    let mut pairs: Vec<(OpId, OpId, bool)> = Vec::new(); // (conv1, conv2, conv2_is_dw)

    for oid in g.live_op_ids() {
        if g.op(oid).op_type != "Conv" || g.op(oid).inputs.len() < 2 {
            continue;
        }
        let Some(&c1_out) = g.op(oid).outputs.first() else {
            continue;
        };
        let Some((w1_dims, _)) = g.const_f32(g.op(oid).inputs[1]) else {
            continue;
        };
        if w1_dims.len() != 4 {
            continue;
        }
        let oc1 = w1_dims[0] as usize;
        if oc1 == 0 {
            continue;
        }

        // Walk forward through strictly positive-scale-equivariant single-use ops:
        // f(s * x) == s * f(x) for s > 0.
        let mut cur_v = c1_out;
        let mut hops = 0usize;
        let mut target_c2 = None;
        while hops < 4 {
            let Some(u) = g.single_user(cur_v) else {
                break;
            };
            let ut = g.op(u).op_type.as_str();
            if ut == "Conv" && g.op(u).inputs.first() == Some(&cur_v) {
                target_c2 = Some(u);
                break;
            }
            if matches!(ut, "Relu" | "LeakyRelu" | "MaxPool" | "Resize" | "AveragePool")
                && g.op(u).inputs.first() == Some(&cur_v)
                && g.op(u).outputs.len() == 1
            {
                cur_v = g.op(u).outputs[0];
                hops += 1;
            } else {
                break;
            }
        }
        let Some(c2) = target_c2 else {
            continue;
        };
        if g.op(c2).inputs.len() < 2 {
            continue;
        }
        let Some((w2_dims, _)) = g.const_f32(g.op(c2).inputs[1]) else {
            continue;
        };
        if w2_dims.len() != 4 {
            continue;
        }
        let g2 = g.attr_i(c2, "group").unwrap_or(1) as usize;
        let is_dw2 = g2 == oc1 && w2_dims[0] as usize == oc1 && w2_dims[1] == 1;
        let is_std2 = g2 == 1 && w2_dims[1] as usize == oc1;
        if is_dw2 || is_std2 {
            pairs.push((oid, c2, is_dw2));
        }
    }

    if pairs.is_empty() {
        return 0;
    }

    let mut total_adjusted = 0usize;
    for _iter in 0..max_iters {
        let mut max_delta = 0.0f32;
        for &(c1, c2, is_dw2) in &pairs {
            let w1_vid = g.op(c1).inputs[1];
            let w2_vid = g.op(c2).inputs[1];
            let (Some((w1_dims, mut w1)), Some((w2_dims, mut w2))) =
                (g.const_f32(w1_vid), g.const_f32(w2_vid))
            else {
                continue;
            };
            let oc1 = w1_dims[0] as usize;
            let stride1 = w1.len() / oc1;
            let oc2 = w2_dims[0] as usize;
            let ic2 = w2_dims[1] as usize;
            let k2 = w2.len() / (oc2 * ic2);

            let mut r1 = vec![0.0f32; oc1];
            for c in 0..oc1 {
                let mut mx = 0.0f32;
                for &v in &w1[c * stride1..(c + 1) * stride1] {
                    mx = mx.max(v.abs());
                }
                r1[c] = mx;
            }
            let mut r2 = vec![0.0f32; oc1];
            if is_dw2 {
                for c in 0..oc1 {
                    let mut mx = 0.0f32;
                    for &v in &w2[c * k2..(c + 1) * k2] {
                        mx = mx.max(v.abs());
                    }
                    r2[c] = mx;
                }
            } else {
                for oc in 0..oc2 {
                    for c in 0..oc1 {
                        let base = (oc * ic2 + c) * k2;
                        let mut mx = r2[c];
                        for &v in &w2[base..base + k2] {
                            mx = mx.max(v.abs());
                        }
                        r2[c] = mx;
                    }
                }
            }

            let mut scales = vec![1.0f32; oc1];
            let mut pair_changed = false;
            for c in 0..oc1 {
                if r1[c] > 1e-6 && r2[c] > 1e-6 {
                    let s = (r1[c] / r2[c]).sqrt().clamp(0.1, 10.0);
                    let delta = (s - 1.0).abs();
                    if delta > 1e-3 {
                        scales[c] = s;
                        if delta > max_delta {
                            max_delta = delta;
                        }
                        pair_changed = true;
                    }
                }
            }
            if !pair_changed {
                continue;
            }

            // Apply: W1[c] /= s[c], b1[c] /= s[c], W2[:, c] *= s[c]
            for c in 0..oc1 {
                let inv_s = 1.0 / scales[c];
                for v in &mut w1[c * stride1..(c + 1) * stride1] {
                    *v *= inv_s;
                }
            }
            let new_w1 = g.add_const_f32(&format!("{}_cle", g.val(w1_vid).name), w1_dims, &w1);
            g.op_mut(c1).inputs[1] = new_w1;

            if g.op(c1).inputs.len() > 2 && !g.op(c1).inputs[2].is_none() {
                let b1_vid = g.op(c1).inputs[2];
                if let Some((b1_dims, mut b1)) = g.const_f32(b1_vid) {
                    if b1.len() == oc1 {
                        for c in 0..oc1 {
                            b1[c] /= scales[c];
                        }
                        let new_b1 =
                            g.add_const_f32(&format!("{}_cle", g.val(b1_vid).name), b1_dims, &b1);
                        g.op_mut(c1).inputs[2] = new_b1;
                    }
                }
            }

            if is_dw2 {
                for c in 0..oc1 {
                    let s = scales[c];
                    for v in &mut w2[c * k2..(c + 1) * k2] {
                        *v *= s;
                    }
                }
            } else {
                for oc in 0..oc2 {
                    for c in 0..oc1 {
                        let s = scales[c];
                        let base = (oc * ic2 + c) * k2;
                        for v in &mut w2[base..base + k2] {
                            *v *= s;
                        }
                    }
                }
            }
            let new_w2 = g.add_const_f32(&format!("{}_cle", g.val(w2_vid).name), w2_dims, &w2);
            g.op_mut(c2).inputs[1] = new_w2;
            total_adjusted += 1;
        }
        if max_delta < 1e-3 {
            break;
        }
    }

    total_adjusted
}

/// Activation-aware SmoothQuant (`Act_Equalization`) on FP32 `OnnxGraph`.
///
/// For any `Mul(x, gamma) -> Add(_, beta)` (typical LayerNorm affine output) whose output `y`
/// feeds exclusively into static-weight `MatMul(y, W)` or `Conv(y, W)` nodes (e.g. Transformer
/// Q/K/V or FFN projections) and exhibits strong per-channel outliers (`max / median > 3.0`),
/// migrates activation outliers into downstream weights with factor
/// `s_c = (act_max[c]^alpha) / (w_max[c]^(1 - alpha))` (`alpha = 0.5`).
///
/// Mathematically 100% exact in FP32. Returns the number of equalized sites.
pub fn smooth_quant_equalize(
    g: &mut OnnxGraph,
    ch_abs_max: &HashMap<String, Vec<f32>>,
    alpha: f32,
) -> usize {
    let mut sites = 0usize;

    for oid in g.live_op_ids() {
        if g.op(oid).dead || g.op(oid).op_type != "Add" || g.op(oid).inputs.len() != 2 {
            continue;
        }
        let add_ins = g.op(oid).inputs.clone();
        let Some(&y_vid) = g.op(oid).outputs.first() else {
            continue;
        };
        if g.is_graph_output(y_vid) {
            continue;
        }
        let y_name = g.val(y_vid).name.clone();
        let Some(act_max) = ch_abs_max.get(&y_name) else {
            continue;
        };
        let c_dim = act_max.len();
        if c_dim < 4 {
            continue;
        }

        // Check outlier ratio: only smooth when channels are genuinely imbalanced (> 3x).
        let mut sorted: Vec<f32> = act_max.iter().copied().filter(|&v| v > 1e-6).collect();
        if sorted.len() < 4 {
            continue;
        }
        sorted.sort_by(|a, b| a.total_cmp(b));
        let med = sorted[sorted.len() / 2].max(1e-6);
        let ratio = sorted[sorted.len() - 1] / med;
        if ratio < 3.0 {
            continue;
        }

        // Identify (mul_out, beta_vid) where mul_out is produced by single-use Mul(x, gamma).
        let (mul_out_vid, beta_vid) = if g.is_const(add_ins[1]) {
            (add_ins[0], add_ins[1])
        } else if g.is_const(add_ins[0]) {
            (add_ins[1], add_ins[0])
        } else {
            continue;
        };
        let Some((_, mut beta)) = g.const_f32(beta_vid) else {
            continue;
        };
        if beta.len() != c_dim {
            continue;
        }
        if g.single_user(mul_out_vid) != Some(oid) {
            continue;
        }
        let Some(mul_id) = g.val(mul_out_vid).producer else {
            continue;
        };
        if g.op(mul_id).dead || g.op(mul_id).op_type != "Mul" || g.op(mul_id).inputs.len() != 2 {
            continue;
        }
        let mul_ins = g.op(mul_id).inputs.clone();
        let (gamma_slot, gamma_vid) = if g.is_const(mul_ins[1]) {
            (1usize, mul_ins[1])
        } else if g.is_const(mul_ins[0]) {
            (0usize, mul_ins[0])
        } else {
            continue;
        };
        let Some((gamma_dims, mut gamma)) = g.const_f32(gamma_vid) else {
            continue;
        };
        if gamma.len() != c_dim {
            continue;
        }

        // All live users of `y_vid` must be static-weight MatMul(y, W[C, N]) or 1x1 Conv(y, W[OC, C, 1, 1]).
        let users: Vec<OpId> = g
            .val(y_vid)
            .users
            .iter()
            .copied()
            .filter(|&u| !g.op(u).dead)
            .collect();
        if users.is_empty() {
            continue;
        }
        let mut w_max = vec![0.0f32; c_dim];
        let mut all_ok = true;
        for &u in &users {
            let op = g.op(u);
            if op.op_type == "MatMul" && op.inputs.len() == 2 && op.inputs[0] == y_vid {
                if let Some((wd, w)) = g.const_f32(op.inputs[1]) {
                    if wd.len() == 2 && wd[0] as usize == c_dim {
                        let n_out = wd[1] as usize;
                        for c in 0..c_dim {
                            let mut mx = w_max[c];
                            for &v in &w[c * n_out..(c + 1) * n_out] {
                                mx = mx.max(v.abs());
                            }
                            w_max[c] = mx;
                        }
                        continue;
                    }
                }
            } else if op.op_type == "Conv"
                && op.inputs.len() >= 2
                && op.inputs[0] == y_vid
                && g.attr_i(u, "group").unwrap_or(1) == 1
            {
                if let Some((wd, w)) = g.const_f32(op.inputs[1]) {
                    if wd.len() == 4 && wd[1] as usize == c_dim {
                        let oc = wd[0] as usize;
                        let k = (wd[2] * wd[3]) as usize;
                        for o in 0..oc {
                            for c in 0..c_dim {
                                let base = (o * c_dim + c) * k;
                                let mut mx = w_max[c];
                                for &v in &w[base..base + k] {
                                    mx = mx.max(v.abs());
                                }
                                w_max[c] = mx;
                            }
                        }
                        continue;
                    }
                }
            }
            all_ok = false;
            break;
        }
        if !all_ok {
            continue;
        }

        let mut scales = vec![1.0f32; c_dim];
        for c in 0..c_dim {
            let a = act_max[c].max(1e-5);
            let w = w_max[c].max(1e-5);
            scales[c] = (a.powf(alpha) / w.powf(1.0 - alpha)).clamp(0.1, 10.0);
        }

        // Update gamma & beta: divide by scales[c]
        let beta_dims = g.const_f32(beta_vid).unwrap().0;
        for c in 0..c_dim {
            gamma[c] /= scales[c];
            beta[c] /= scales[c];
        }
        let new_gamma = g.add_const_f32(&format!("{}_sq", g.val(gamma_vid).name), gamma_dims, &gamma);
        let new_beta = g.add_const_f32(&format!("{}_sq", g.val(beta_vid).name), beta_dims, &beta);
        g.op_mut(mul_id).inputs[gamma_slot] = new_gamma;
        let beta_slot = if add_ins[1] == beta_vid { 1 } else { 0 };
        g.op_mut(oid).inputs[beta_slot] = new_beta;

        // Update every consumer MatMul / Conv weight: multiply input channel c by scales[c]
        for &u in &users {
            let op_type = g.op(u).op_type.clone();
            let w_vid = g.op(u).inputs[1];
            let Some((wd, mut w)) = g.const_f32(w_vid) else { continue };
            if op_type == "MatMul" {
                let n_out = wd[1] as usize;
                for c in 0..c_dim {
                    let s = scales[c];
                    for v in &mut w[c * n_out..(c + 1) * n_out] {
                        *v *= s;
                    }
                }
            } else {
                let oc = wd[0] as usize;
                let k = (wd[2] * wd[3]) as usize;
                for o in 0..oc {
                    for c in 0..c_dim {
                        let s = scales[c];
                        let base = (o * c_dim + c) * k;
                        for v in &mut w[base..base + k] {
                            *v *= s;
                        }
                    }
                }
            }
            let new_w = g.add_const_f32(&format!("{}_sq", g.val(w_vid).name), wd, &w);
            g.op_mut(u).inputs[1] = new_w;
        }
        sites += 1;
    }

    sites
}

/// Apply CLE and (optionally) SmoothQuant directly on a `proto::ModelProto`.
pub fn equalize_float_model(
    model: &mut proto::ModelProto,
    ch_abs_max: Option<&HashMap<String, Vec<f32>>>,
) -> (usize, usize) {
    let Some(gp) = model.graph.as_mut() else {
        return (0, 0);
    };
    let mut og = OnnxGraph::from_graph_proto(gp);
    let cle_n = cross_layer_equalize(&mut og, 10);
    if cle_n > 0 {
        og.rebuild_use_def();
    }
    let sq_n = if let Some(ch_max) = ch_abs_max {
        let n = smooth_quant_equalize(&mut og, ch_max, 0.5);
        if n > 0 {
            og.rebuild_use_def();
        }
        n
    } else {
        0
    };
    if cle_n > 0 || sq_n > 0 {
        *gp = og.to_graph_proto();
    }
    (cle_n, sq_n)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cle_balances_conv_relu_conv_exactly() {
        let mut gp = proto::GraphProto {
            name: Some("cle_test".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto {
            name: Some("x".to_string()),
            ..Default::default()
        });
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        // Conv1: oc=2, ic=1, 1x1; channel 0 has huge weight 100.0, channel 1 has tiny weight 0.1
        gp.initializer.push(proto::TensorProto {
            name: Some("w1".to_string()),
            dims: vec![2, 1, 1, 1],
            data_type: Some(1),
            float_data: vec![100.0, 0.1],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("b1".to_string()),
            dims: vec![2],
            data_type: Some(1),
            float_data: vec![10.0, 0.01],
            ..Default::default()
        });
        // Conv2: oc=1, ic=2, 1x1; channel 0 has tiny weight 0.01, channel 1 has huge weight 10.0
        gp.initializer.push(proto::TensorProto {
            name: Some("w2".to_string()),
            dims: vec![1, 2, 1, 1],
            data_type: Some(1),
            float_data: vec![0.01, 10.0],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".to_string()),
            input: vec!["x".into(), "w1".into(), "b1".into()],
            output: vec!["c1".into()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".to_string()),
            input: vec!["c1".into()],
            output: vec!["r1".into()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".to_string()),
            input: vec!["r1".into(), "w2".into()],
            output: vec!["y".into()],
            ..Default::default()
        });

        let mut og = OnnxGraph::from_graph_proto(&gp);
        let n = cross_layer_equalize(&mut og, 10);
        assert!(n > 0);
        let (_, w1_after) = og.const_f32(og.op(OpId(0)).inputs[1]).unwrap();
        let (_, b1_after) = og.const_f32(og.op(OpId(0)).inputs[2]).unwrap();
        let (_, w2_after) = og.const_f32(og.op(OpId(2)).inputs[1]).unwrap();
        // Mathematical invariance: for x = 2.0, y_orig = (100*2 + 10)*0.01 + (0.1*2 + 0.01)*10 = 2.1 + 2.1 = 4.2
        let y_after = (w1_after[0] * 2.0 + b1_after[0]).max(0.0) * w2_after[0]
            + (w1_after[1] * 2.0 + b1_after[1]).max(0.0) * w2_after[1];
        assert!((y_after - 4.2).abs() < 1e-4, "CLE changed FP32 output: {y_after}");
        // Dynamic range ratio of w1 reduced dramatically from 1000x to <= 10x!
        let ratio_after = w1_after[0].abs().max(w1_after[1].abs())
            / w1_after[0].abs().min(w1_after[1].abs());
        assert!(ratio_after < 15.0, "CLE did not balance channels: ratio={ratio_after}");
    }
}
