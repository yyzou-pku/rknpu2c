// SPDX-License-Identifier: AGPL-3.0-only
//! Pre-quantization weight & activation equalization passes:
//! 1. **CLE (`cross_layer_equalize`)**: Data-free Cross-Layer Weight Equalization (Nagel et al. 2019)
//!    across `Conv -> [Relu|LeakyRelu|MaxPool|Resize]* -> Conv` pairs.
//! 2. **HBF (`high_bias_fold`)**: High Bias Folding (AIMET) absorbing excess layer bias downstream.
//! 3. **SmoothQuant (`smooth_quant_equalize`)**: Activation-aware outlier migration (Xiao et al. 2023)
//!    across `LayerNormalization` / affine `Mul+Add` -> `MatMul`/`Gemm`/`Conv` sites.

use crate::frontend::onnx::proto;
use crate::ir::onnx::{OnnxGraph, OpId, ValueId};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinearOpKind {
    Conv { is_dw: bool },
    ConvTranspose { is_dw: bool },
    Gemm { trans_b: bool },
    MatMul,
}

impl LinearOpKind {
    fn classify(g: &OnnxGraph, oid: OpId) -> Option<(Self, usize, usize)> {
        let op = g.op(oid);
        if op.inputs.len() < 2 {
            return None;
        }
        let (wd, _) = g.const_f32(op.inputs[1])?;
        match op.op_type.as_str() {
            "Conv" if wd.len() == 4 => {
                let oc = wd[0] as usize;
                let ic_per_g = wd[1] as usize;
                let grp = g.attr_i(oid, "group").unwrap_or(1).max(1) as usize;
                if oc == 0 || ic_per_g == 0 {
                    return None;
                }
                if grp == 1 {
                    Some((Self::Conv { is_dw: false }, ic_per_g, oc))
                } else if grp == oc && ic_per_g == 1 {
                    Some((Self::Conv { is_dw: true }, oc, oc))
                } else {
                    None
                }
            }
            "ConvTranspose" if wd.len() == 4 => {
                // ONNX ConvTranspose weight layout: [IC, OC/group, KH, KW]
                let ic = wd[0] as usize;
                let oc_per_g = wd[1] as usize;
                let grp = g.attr_i(oid, "group").unwrap_or(1).max(1) as usize;
                if ic == 0 || oc_per_g == 0 {
                    return None;
                }
                if grp == 1 {
                    Some((Self::ConvTranspose { is_dw: false }, ic, oc_per_g))
                } else if grp == ic && oc_per_g == 1 {
                    Some((Self::ConvTranspose { is_dw: true }, ic, ic))
                } else {
                    None
                }
            }
            "Gemm" if wd.len() == 2 => {
                let trans_a = g.attr_i(oid, "transA").unwrap_or(0) != 0;
                if trans_a {
                    return None;
                }
                let trans_b = g.attr_i(oid, "transB").unwrap_or(0) != 0;
                let (ic, oc) = if trans_b {
                    (wd[1] as usize, wd[0] as usize)
                } else {
                    (wd[0] as usize, wd[1] as usize)
                };
                if ic == 0 || oc == 0 {
                    return None;
                }
                Some((Self::Gemm { trans_b }, ic, oc))
            }
            "MatMul" if wd.len() == 2 => {
                let (ic, oc) = (wd[0] as usize, wd[1] as usize);
                if ic == 0 || oc == 0 {
                    return None;
                }
                Some((Self::MatMul, ic, oc))
            }
            _ => None,
        }
    }

    fn out_ch_absmax(self, w: &[f32], wd: &[i64], oc: usize) -> Vec<f32> {
        let mut r = vec![0.0f32; oc];
        match self {
            Self::Conv { .. } | Self::Gemm { trans_b: true } => {
                let stride = w.len() / oc;
                for c in 0..oc {
                    let mut mx = 0.0f32;
                    for &v in &w[c * stride..(c + 1) * stride] {
                        mx = mx.max(v.abs());
                    }
                    r[c] = mx;
                }
            }
            Self::ConvTranspose { is_dw: true } => {
                let stride = w.len() / oc;
                for c in 0..oc {
                    let mut mx = 0.0f32;
                    for &v in &w[c * stride..(c + 1) * stride] {
                        mx = mx.max(v.abs());
                    }
                    r[c] = mx;
                }
            }
            Self::ConvTranspose { is_dw: false } => {
                let ic = wd[0] as usize;
                let k = (wd[2] * wd[3]) as usize;
                for i in 0..ic {
                    for o in 0..oc {
                        let base = (i * oc + o) * k;
                        let mut mx = r[o];
                        for &v in &w[base..base + k] {
                            mx = mx.max(v.abs());
                        }
                        r[o] = mx;
                    }
                }
            }
            Self::Gemm { trans_b: false } | Self::MatMul => {
                let ic = wd[0] as usize;
                for i in 0..ic {
                    let row = &w[i * oc..(i + 1) * oc];
                    for o in 0..oc {
                        r[o] = r[o].max(row[o].abs());
                    }
                }
            }
        }
        r
    }

    fn accum_in_ch_absmax(self, w: &[f32], wd: &[i64], acc: &mut [f32]) {
        let ic = acc.len();
        match self {
            Self::Conv { is_dw: true } | Self::ConvTranspose { .. } => {
                let stride = w.len() / ic;
                for c in 0..ic {
                    let mut mx = acc[c];
                    for &v in &w[c * stride..(c + 1) * stride] {
                        mx = mx.max(v.abs());
                    }
                    acc[c] = mx;
                }
            }
            Self::Conv { is_dw: false } => {
                let oc = wd[0] as usize;
                let k = (wd[2] * wd[3]) as usize;
                for o in 0..oc {
                    for c in 0..ic {
                        let base = (o * ic + c) * k;
                        let mut mx = acc[c];
                        for &v in &w[base..base + k] {
                            mx = mx.max(v.abs());
                        }
                        acc[c] = mx;
                    }
                }
            }
            Self::Gemm { trans_b: true } => {
                let oc = wd[0] as usize;
                for o in 0..oc {
                    let row = &w[o * ic..(o + 1) * ic];
                    for c in 0..ic {
                        acc[c] = acc[c].max(row[c].abs());
                    }
                }
            }
            Self::Gemm { trans_b: false } | Self::MatMul => {
                let oc = wd[1] as usize;
                for c in 0..ic {
                    let mut mx = acc[c];
                    for &v in &w[c * oc..(c + 1) * oc] {
                        mx = mx.max(v.abs());
                    }
                    acc[c] = mx;
                }
            }
        }
    }

    fn scale_out_ch(self, w: &mut [f32], wd: &[i64], scales: &[f32]) {
        let oc = scales.len();
        match self {
            Self::Conv { .. } | Self::Gemm { trans_b: true } | Self::ConvTranspose { is_dw: true } => {
                let stride = w.len() / oc;
                for c in 0..oc {
                    let inv_s = 1.0 / scales[c];
                    for v in &mut w[c * stride..(c + 1) * stride] {
                        *v *= inv_s;
                    }
                }
            }
            Self::ConvTranspose { is_dw: false } => {
                let ic = wd[0] as usize;
                let k = (wd[2] * wd[3]) as usize;
                for i in 0..ic {
                    for o in 0..oc {
                        let inv_s = 1.0 / scales[o];
                        let base = (i * oc + o) * k;
                        for v in &mut w[base..base + k] {
                            *v *= inv_s;
                        }
                    }
                }
            }
            Self::Gemm { trans_b: false } | Self::MatMul => {
                let ic = wd[0] as usize;
                for i in 0..ic {
                    let row = &mut w[i * oc..(i + 1) * oc];
                    for o in 0..oc {
                        row[o] /= scales[o];
                    }
                }
            }
        }
    }

    fn scale_in_ch(self, w: &mut [f32], wd: &[i64], scales: &[f32]) {
        let ic = scales.len();
        match self {
            Self::Conv { is_dw: true } | Self::ConvTranspose { .. } => {
                let stride = w.len() / ic;
                for c in 0..ic {
                    let s = scales[c];
                    for v in &mut w[c * stride..(c + 1) * stride] {
                        *v *= s;
                    }
                }
            }
            Self::Conv { is_dw: false } => {
                let oc = wd[0] as usize;
                let k = (wd[2] * wd[3]) as usize;
                for o in 0..oc {
                    for c in 0..ic {
                        let s = scales[c];
                        let base = (o * ic + c) * k;
                        for v in &mut w[base..base + k] {
                            *v *= s;
                        }
                    }
                }
            }
            Self::Gemm { trans_b: true } => {
                let oc = wd[0] as usize;
                for o in 0..oc {
                    let row = &mut w[o * ic..(o + 1) * ic];
                    for c in 0..ic {
                        row[c] *= scales[c];
                    }
                }
            }
            Self::Gemm { trans_b: false } | Self::MatMul => {
                let oc = wd[1] as usize;
                for c in 0..ic {
                    let s = scales[c];
                    for v in &mut w[c * oc..(c + 1) * oc] {
                        *v *= s;
                    }
                }
            }
        }
    }

    /// Compute `W_sum @ absorb_bias` for AIMET High Bias Folding (`aimet_common_cle.py:591-596`).
    fn bias_fold_correction(self, w: &[f32], wd: &[i64], absorb: &[f32]) -> Vec<f32> {
        match self {
            Self::Conv { is_dw: true } => {
                let oc = wd[0] as usize;
                let k = (wd[2] * wd[3]) as usize;
                let mut corr = vec![0.0f32; oc];
                for c in 0..oc {
                    let w_sum: f64 = w[c * k..(c + 1) * k].iter().map(|&v| v as f64).sum();
                    corr[c] = (w_sum * (absorb[c] as f64)) as f32;
                }
                corr
            }
            Self::Conv { is_dw: false } => {
                let oc = wd[0] as usize;
                let ic = wd[1] as usize;
                let k = (wd[2] * wd[3]) as usize;
                let mut corr = vec![0.0f32; oc];
                for o in 0..oc {
                    let mut acc = 0.0f64;
                    for c in 0..ic {
                        let base = (o * ic + c) * k;
                        let w_sum: f64 = w[base..base + k].iter().map(|&v| v as f64).sum();
                        acc += w_sum * (absorb[c] as f64);
                    }
                    corr[o] = acc as f32;
                }
                corr
            }
            Self::Gemm { trans_b: true } => {
                let oc = wd[0] as usize;
                let ic = wd[1] as usize;
                let mut corr = vec![0.0f32; oc];
                for o in 0..oc {
                    let row = &w[o * ic..(o + 1) * ic];
                    let acc: f64 = row
                        .iter()
                        .zip(absorb.iter())
                        .map(|(&wv, &av)| (wv as f64) * (av as f64))
                        .sum();
                    corr[o] = acc as f32;
                }
                corr
            }
            Self::Gemm { trans_b: false } | Self::MatMul => {
                let ic = wd[0] as usize;
                let oc = wd[1] as usize;
                let mut corr = vec![0.0f32; oc];
                for c in 0..ic {
                    let av = absorb[c] as f64;
                    if av == 0.0 {
                        continue;
                    }
                    let row = &w[c * oc..(c + 1) * oc];
                    for o in 0..oc {
                        corr[o] += (row[o] as f64 * av) as f32;
                    }
                }
                corr
            }
            Self::ConvTranspose { .. } => Vec::new(),
        }
    }
}

/// Qualcomm AIMET High Bias Folding (`aimet_common_cle.py:571-601`):
/// After Cross-Layer Weight Equalization (CLE), absorbs excess bias from `layer1` into `layer2`
/// via `b1' = b1 - absorb`, `b2' = b2 + W2_sum @ absorb`:
/// - Direct linear pair (`c1 -> c2`, no activation, zero-padded `c2`): absorbs the entire `b1`.
/// - ReLU-separated pair (`c1 -> Relu -> c2`, zero-padded `c2`): when calibration `ch_min[c] > 0`
///   proves channel `c` stays strictly positive (analogous to AIMET `beta - 3*sigma > 0`),
///   absorbs `min(0.9 * ch_min[c], b1[c])` so `ReLU(x - absorb) == ReLU(x) - absorb`.
pub fn high_bias_fold(
    g: &mut OnnxGraph,
    ch_min: Option<&HashMap<String, Vec<f32>>>,
) -> usize {
    let mut folded = 0usize;

    for oid in g.live_op_ids() {
        let Some((_k1, _ic1, oc1)) = LinearOpKind::classify(g, oid) else {
            continue;
        };
        if g.op(oid).inputs.len() < 3 || g.op(oid).inputs[2].is_none() {
            continue;
        }
        let Some(&c1_out) = g.op(oid).outputs.first() else {
            continue;
        };
        if g.is_graph_output(c1_out) {
            continue;
        }
        let Some(u1) = g.single_user(c1_out) else {
            continue;
        };

        let (c2, has_relu) = if g.op(u1).op_type == "Relu"
            && g.op(u1).inputs.first() == Some(&c1_out)
            && g.op(u1).outputs.len() == 1
        {
            let relu_out = g.op(u1).outputs[0];
            if g.is_graph_output(relu_out) {
                continue;
            }
            let Some(u2) = g.single_user(relu_out) else {
                continue;
            };
            if g.op(u2).inputs.first() != Some(&relu_out) {
                continue;
            }
            (u2, true)
        } else if g.op(u1).inputs.first() == Some(&c1_out) {
            (u1, false)
        } else {
            continue;
        };

        let Some((k2, ic2, oc2)) = LinearOpKind::classify(g, c2) else {
            continue;
        };
        if ic2 != oc1 || matches!(k2, LinearOpKind::ConvTranspose { .. } | LinearOpKind::MatMul) {
            continue;
        }
        if matches!(k2, LinearOpKind::Conv { .. }) {
            let has_pad = g
                .op(c2)
                .attrs
                .iter()
                .find(|a| a.name() == "pads")
                .map_or(false, |a| a.ints.iter().any(|&p| p != 0));
            if has_pad {
                continue;
            }
        }

        let b1_vid = g.op(oid).inputs[2];
        let Some((b1_dims, mut b1)) = g.const_f32(b1_vid) else {
            continue;
        };
        if b1.len() != oc1 {
            continue;
        }

        let absorb: Vec<f32> = if !has_relu {
            b1.clone()
        } else {
            let Some(cmin_map) = ch_min else {
                continue;
            };
            let c1_out_name = &g.val(c1_out).name;
            let Some(cmins) = cmin_map.get(c1_out_name.as_str()) else {
                continue;
            };
            if cmins.len() != oc1 {
                continue;
            }
            (0..oc1)
                .map(|c| {
                    if cmins[c] > 0.0 && b1[c] > 0.0 {
                        (cmins[c] * 0.9).min(b1[c]).max(0.0)
                    } else {
                        0.0
                    }
                })
                .collect()
        };

        let max_abs_absorb = absorb.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        if max_abs_absorb < 1e-4 {
            continue;
        }

        let w2_vid = g.op(c2).inputs[1];
        let Some((w2_dims, w2)) = g.const_f32(w2_vid) else {
            continue;
        };
        let bias_corr = k2.bias_fold_correction(&w2, &w2_dims, &absorb);
        if bias_corr.len() != oc2 {
            continue;
        }

        // Validate c2's existing bias (if present) before mutating b1 so we never leave
        // a partially folded bias pair if b2 is non-constant or broadcast-shaped.
        let existing_b2 = if g.op(c2).inputs.len() >= 3 && !g.op(c2).inputs[2].is_none() {
            let b2_vid = g.op(c2).inputs[2];
            let Some((b2_dims, b2)) = g.const_f32(b2_vid) else {
                continue;
            };
            if b2.len() != oc2 {
                continue;
            }
            Some((b2_vid, b2_dims, b2))
        } else {
            None
        };

        for c in 0..oc1 {
            b1[c] -= absorb[c];
        }
        let new_b1 = g.add_const_f32(&format!("{}_hbf", g.val(b1_vid).name), b1_dims, &b1);
        g.op_mut(oid).inputs[2] = new_b1;

        if let Some((b2_vid, b2_dims, mut b2)) = existing_b2 {
            for o in 0..oc2 {
                b2[o] += bias_corr[o];
            }
            let new_b2 = g.add_const_f32(&format!("{}_hbf", g.val(b2_vid).name), b2_dims, &b2);
            g.op_mut(c2).inputs[2] = new_b2;
        } else {
            let new_b2 = g.add_const_f32(
                &format!("{}_hbf_b", g.val(w2_vid).name),
                vec![oc2 as i64],
                &bias_corr,
            );
            while g.op(c2).inputs.len() < 3 {
                g.op_mut(c2).inputs.push(ValueId::NONE);
            }
            g.op_mut(c2).inputs[2] = new_b2;
        }
        folded += 1;
    }

    folded
}

/// Data-free Cross-Layer Weight Equalization (CLE) on FP32 `OnnxGraph`.
/// Covers `Conv`, `ConvTranspose`, `Gemm`, and static `MatMul` pairs separated by
/// positive-scale-equivariant ops (`Relu`, `LeakyRelu`, `MaxPool`, `Resize`, `AveragePool`).
/// Returns the number of equalized pairs.
pub fn cross_layer_equalize(g: &mut OnnxGraph, max_iters: usize) -> usize {
    let mut pairs: Vec<(OpId, LinearOpKind, OpId, LinearOpKind, usize)> = Vec::new();

    for oid in g.live_op_ids() {
        let Some((k1, _ic1, oc1)) = LinearOpKind::classify(g, oid) else {
            continue;
        };
        let Some(&c1_out) = g.op(oid).outputs.first() else {
            continue;
        };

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
            if matches!(ut, "Conv" | "ConvTranspose" | "Gemm" | "MatMul")
                && g.op(u).inputs.first() == Some(&cur_v)
            {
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
        let Some((k2, ic2, _oc2)) = LinearOpKind::classify(g, c2) else {
            continue;
        };
        if ic2 == oc1 {
            pairs.push((oid, k1, c2, k2, oc1));
        }
    }

    if pairs.is_empty() {
        return 0;
    }

    let mut total_adjusted = 0usize;
    for _iter in 0..max_iters {
        let mut max_delta = 0.0f32;
        for &(c1, k1, c2, k2, oc1) in &pairs {
            let w1_vid = g.op(c1).inputs[1];
            let w2_vid = g.op(c2).inputs[1];
            let (Some((w1_dims, mut w1)), Some((w2_dims, mut w2))) =
                (g.const_f32(w1_vid), g.const_f32(w2_vid))
            else {
                continue;
            };

            let r1 = k1.out_ch_absmax(&w1, &w1_dims, oc1);
            let mut r2 = vec![0.0f32; oc1];
            k2.accum_in_ch_absmax(&w2, &w2_dims, &mut r2);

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
            k1.scale_out_ch(&mut w1, &w1_dims, &scales);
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

            k2.scale_in_ch(&mut w2, &w2_dims, &scales);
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

/// Activation-aware SmoothQuant equalization on FP32 `OnnxGraph`.
///
/// Matches both:
/// - Fused `LayerNormalization(x, gamma[, beta])` (produced by `MacroOpFusePass`), and
/// - Decomposed `Mul(x, gamma) -> Add(_, beta)`
/// whose output `y` feeds exclusively into static-weight `MatMul`/`Gemm`/`Conv`/`ConvTranspose`
/// nodes and exhibits strong per-channel outliers (`max / median > 3.0`), migrating activation
/// outliers into downstream weights via `s_c = (act_max[c]^alpha) / (w_max[c]^(1 - alpha))`.
///
/// Mathematically 100% exact in FP32. Returns the number of equalized sites.
pub fn smooth_quant_equalize(
    g: &mut OnnxGraph,
    ch_abs_max: &HashMap<String, Vec<f32>>,
    alpha: f32,
) -> usize {
    let mut sites = 0usize;

    for oid in g.live_op_ids() {
        if g.op(oid).dead {
            continue;
        }
        let op_type = g.op(oid).op_type.clone();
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

        // Resolve (gamma_op, gamma_slot, gamma_vid, opt (beta_op, beta_slot, beta_vid))
        let affine: Option<(OpId, usize, ValueId, Option<(OpId, usize, ValueId)>)> =
            if op_type == "LayerNormalization" && g.op(oid).inputs.len() >= 2 {
                let g_vid = g.op(oid).inputs[1];
                let b_info = g
                    .op(oid)
                    .inputs
                    .get(2)
                    .copied()
                    .filter(|v| !v.is_none() && g.is_const(*v))
                    .map(|bv| (oid, 2usize, bv));
                if g.is_const(g_vid) {
                    Some((oid, 1usize, g_vid, b_info))
                } else {
                    None
                }
            } else if op_type == "Add" && g.op(oid).inputs.len() == 2 {
                let add_ins = g.op(oid).inputs.clone();
                let (mul_out_vid, beta_slot, beta_vid) = if g.is_const(add_ins[1]) {
                    (add_ins[0], 1usize, add_ins[1])
                } else if g.is_const(add_ins[0]) {
                    (add_ins[1], 0usize, add_ins[0])
                } else {
                    continue;
                };
                if g.single_user(mul_out_vid) != Some(oid) {
                    continue;
                }
                let Some(mul_id) = g.val(mul_out_vid).producer else {
                    continue;
                };
                if g.op(mul_id).dead || g.op(mul_id).op_type != "Mul" || g.op(mul_id).inputs.len() != 2
                {
                    continue;
                }
                let mul_ins = g.op(mul_id).inputs.clone();
                if g.is_const(mul_ins[1]) {
                    Some((mul_id, 1usize, mul_ins[1], Some((oid, beta_slot, beta_vid))))
                } else if g.is_const(mul_ins[0]) {
                    Some((mul_id, 0usize, mul_ins[0], Some((oid, beta_slot, beta_vid))))
                } else {
                    None
                }
            } else {
                None
            };
        let Some((gamma_op, gamma_slot, gamma_vid, beta_info)) = affine else {
            continue;
        };
        let Some((gamma_dims, mut gamma)) = g.const_f32(gamma_vid) else {
            continue;
        };
        if gamma.len() != c_dim {
            continue;
        }
        let mut beta_data = if let Some((b_op, b_slot, b_vid)) = beta_info {
            let Some((b_dims, b_vals)) = g.const_f32(b_vid) else {
                continue;
            };
            if b_vals.len() != c_dim {
                continue;
            }
            Some((b_op, b_slot, b_vid, b_dims, b_vals))
        } else {
            None
        };

        // All live users of `y_vid` must be static-weight linear ops consuming `y_vid` on input 0.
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
        let mut user_kinds: Vec<(OpId, LinearOpKind)> = Vec::with_capacity(users.len());
        let mut all_ok = true;
        for &u in &users {
            if g.op(u).inputs.first() != Some(&y_vid) {
                all_ok = false;
                break;
            }
            let Some((kind, ic, _)) = LinearOpKind::classify(g, u) else {
                all_ok = false;
                break;
            };
            if ic != c_dim {
                all_ok = false;
                break;
            }
            let Some((wd, w)) = g.const_f32(g.op(u).inputs[1]) else {
                all_ok = false;
                break;
            };
            kind.accum_in_ch_absmax(&w, &wd, &mut w_max);
            user_kinds.push((u, kind));
        }
        if !all_ok {
            continue;
        }

        // NNCF SmoothQuant scale computation (`nncf_smooth_quant.py:193-213`):
        // skip dead/zero channels (`scale = 1.0`), derive lower bound from the 10th
        // percentile of raw scales (floored at 0.1) so low-energy channels do not
        // blow up `1/scale`, and allow up to 100x outlier migration into weights.
        let mut scales = vec![1.0f32; c_dim];
        let mut valid_scales: Vec<f32> = Vec::with_capacity(c_dim);
        for c in 0..c_dim {
            if act_max[c] > 1e-5 && w_max[c] > 1e-5 {
                let s = act_max[c].powf(alpha) / w_max[c].powf(1.0 - alpha);
                if s.is_finite() && s > 0.0 {
                    scales[c] = s;
                    valid_scales.push(s);
                }
            }
        }
        if !valid_scales.is_empty() {
            valid_scales.sort_by(|a, b| a.total_cmp(b));
            let q10_idx = ((valid_scales.len() - 1) as f32 * 0.1).round() as usize;
            let min_scale = valid_scales[q10_idx].max(0.1);
            for c in 0..c_dim {
                if act_max[c] > 1e-5 && w_max[c] > 1e-5 {
                    scales[c] = scales[c].clamp(min_scale, 100.0);
                }
            }
        }

        // Update gamma (& optional beta): divide by scales[c]
        for c in 0..c_dim {
            gamma[c] /= scales[c];
        }
        let new_gamma = g.add_const_f32(&format!("{}_sq", g.val(gamma_vid).name), gamma_dims, &gamma);
        g.op_mut(gamma_op).inputs[gamma_slot] = new_gamma;
        if let Some((b_op, b_slot, b_vid, b_dims, ref mut b_vals)) = beta_data {
            for c in 0..c_dim {
                b_vals[c] /= scales[c];
            }
            let new_beta = g.add_const_f32(&format!("{}_sq", g.val(b_vid).name), b_dims, b_vals);
            g.op_mut(b_op).inputs[b_slot] = new_beta;
        }

        // Update every consumer weight: multiply input channel c by scales[c]
        for (u, kind) in user_kinds {
            let w_vid = g.op(u).inputs[1];
            let Some((wd, mut w)) = g.const_f32(w_vid) else { continue };
            kind.scale_in_ch(&mut w, &wd, &scales);
            let new_w = g.add_const_f32(&format!("{}_sq", g.val(w_vid).name), wd, &w);
            g.op_mut(u).inputs[1] = new_w;
        }
        sites += 1;
    }

    sites
}

/// Apply CLE, AIMET High Bias Folding (HBF), and (optionally) SmoothQuant on a `proto::ModelProto`.
pub fn equalize_float_model(
    model: &mut proto::ModelProto,
    ch_abs_max: Option<&HashMap<String, Vec<f32>>>,
    ch_min: Option<&HashMap<String, Vec<f32>>>,
) -> (usize, usize) {
    let Some(gp) = model.graph.as_mut() else {
        return (0, 0);
    };
    let mut og = OnnxGraph::from_graph_proto(gp);
    let cle_n = cross_layer_equalize(&mut og, 10);
    if cle_n > 0 {
        og.rebuild_use_def();
    }
    let hbf_n = high_bias_fold(&mut og, ch_min);
    if hbf_n > 0 {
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
    if cle_n > 0 || hbf_n > 0 || sq_n > 0 {
        *gp = og.to_graph_proto();
    }
    (cle_n + hbf_n, sq_n)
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

    #[test]
    fn hbf_folds_high_bias_into_next_conv_exactly() {
        let mut gp = proto::GraphProto {
            name: Some("hbf_test".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto { name: Some("x".into()), ..Default::default() });
        gp.output.push(proto::ValueInfoProto { name: Some("y".into()), ..Default::default() });
        gp.initializer.push(proto::TensorProto {
            name: Some("w1".into()), dims: vec![2, 1, 1, 1], data_type: Some(1),
            float_data: vec![1.0, 2.0], ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("b1".into()), dims: vec![2], data_type: Some(1),
            float_data: vec![50.0, -30.0], ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w2".into()), dims: vec![1, 2, 1, 1], data_type: Some(1),
            float_data: vec![0.5, -0.25], ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".into()),
            input: vec!["x".into(), "w1".into(), "b1".into()],
            output: vec!["c1".into()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".into()),
            input: vec!["c1".into(), "w2".into()],
            output: vec!["y".into()],
            ..Default::default()
        });

        let mut og = OnnxGraph::from_graph_proto(&gp);
        let n = high_bias_fold(&mut og, None);
        assert_eq!(n, 1);
        let (_, b1_after) = og.const_f32(og.op(OpId(0)).inputs[2]).unwrap();
        let (_, b2_after) = og.const_f32(og.op(OpId(1)).inputs[2]).unwrap();
        assert!(b1_after[0].abs() < 1e-5 && b1_after[1].abs() < 1e-5);
        // Expected b2 = 0.5 * 50.0 + (-0.25) * (-30.0) = 25.0 + 7.5 = 32.5
        assert!((b2_after[0] - 32.5).abs() < 1e-4, "HBF folded bias mismatch: {}", b2_after[0]);
    }
}
