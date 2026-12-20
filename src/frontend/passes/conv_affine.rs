// SPDX-License-Identifier: AGPL-3.0-only
//! Conv/MatMul affine folding (`ConvAffineFoldPass`) and standalone BN lowering (`StandaloneBnLowerPass`).

use crate::frontend::onnx::proto;
use crate::ir::onnx::{OnnxGraph, ValueId};
use super::OnnxPass;

// ---------------------------------------------------------------------------
// Pass 2: ConvAffineFoldPass (Conv+BN, Conv/ConvTranspose+Add, Conv+Mul/Div)
// ---------------------------------------------------------------------------
/// Returns `true` iff `dims` broadcasts strictly along channel axis 1 of a `conv_rank`-D tensor
/// (i.e. `[oc, 1, ..., 1]` or `[1, oc, 1, ..., 1]`), never along spatial axes like `[1, 1, 1, W]`
/// or 1D `[W]`.
fn is_channel_broadcast_dims(dims: &[i64], conv_rank: usize, oc: usize) -> bool {
    if conv_rank < 3 || oc == 0 {
        return false;
    }
    let oc_i = oc as i64;
    if dims.len() == conv_rank {
        dims[0] == 1 && dims[1] == oc_i && dims[2..].iter().all(|&d| d == 1)
    } else if dims.len() == conv_rank - 1 {
        dims[0] == oc_i && dims[1..].iter().all(|&d| d == 1)
    } else {
        false
    }
}

pub struct ConvAffineFoldPass;

impl OnnxPass for ConvAffineFoldPass {
    fn name(&self) -> &'static str {
        "ConvAffineFold"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        for oid in g.live_op_ids() {
            if g.op(oid).dead {
                continue;
            }
            let op_type = g.op(oid).op_type.clone();
            if op_type != "Conv" && op_type != "ConvTranspose" {
                continue;
            }
            let Some(&out_vid) = g.op(oid).outputs.first() else {
                continue;
            };
            let Some(u_id) = g.single_user(out_vid) else {
                continue;
            };
            let u_type = g.op(u_id).op_type.clone();

            // Pattern 1: Conv + BatchNormalization
            if op_type == "Conv" && u_type == "BatchNormalization" {
                let bn_ins = g.op(u_id).inputs.clone();
                let conv_ins = g.op(oid).inputs.clone();
                if bn_ins.len() >= 5
                    && bn_ins[0] == out_vid
                    && bn_ins[1..5].iter().all(|&v| g.is_const(v))
                    && conv_ins.len() >= 2
                {
                    if let (
                        Some((w_dims, w)),
                        Some((_, gamma)),
                        Some((_, beta)),
                        Some((_, mean)),
                        Some((_, var)),
                    ) = (
                        g.const_f32(conv_ins[1]),
                        g.const_f32(bn_ins[1]),
                        g.const_f32(bn_ins[2]),
                        g.const_f32(bn_ins[3]),
                        g.const_f32(bn_ins[4]),
                    ) {
                        let oc = w_dims[0] as usize;
                        if oc > 0
                            && gamma.len() == oc
                            && beta.len() == oc
                            && mean.len() == oc
                            && var.len() == oc
                        {
                            let b = if conv_ins.len() > 2 && !conv_ins[2].is_none() {
                                g.const_f32(conv_ins[2])
                                    .map(|(_, d)| d)
                                    .unwrap_or_else(|| vec![0.0; oc])
                            } else {
                                vec![0.0; oc]
                            };
                            let eps = g.attr_f(u_id, "epsilon").unwrap_or(1e-5);
                            let stride_c = w.len() / oc;
                            let mut w_new = vec![0.0f32; w.len()];
                            let mut b_new = vec![0.0f32; oc];
                            for c in 0..oc {
                                let scale = gamma[c] / (var[c] + eps).sqrt();
                                b_new[c] = (b[c] - mean[c]) * scale + beta[c];
                                let base = c * stride_c;
                                for k in 0..stride_c {
                                    w_new[base + k] = w[base + k] * scale;
                                }
                            }
                            let w_prefix = format!("{}_bnf", g.val(conv_ins[1]).name);
                            let b_prefix = format!("{}_bnf_b", g.op(oid).name);
                            let new_w = g.add_const_f32(&w_prefix, w_dims, &w_new);
                            let new_b = g.add_const_f32(&b_prefix, vec![oc as i64], &b_new);
                            let bn_out = g.op(u_id).outputs[0];

                            let conv_op = g.op_mut(oid);
                            conv_op.inputs[1] = new_w;
                            if conv_op.inputs.len() > 2 {
                                conv_op.inputs[2] = new_b;
                            } else {
                                conv_op.inputs.push(new_b);
                            }
                            conv_op.outputs[0] = bn_out;
                            g.erase_op(u_id);
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // Pattern 2: Conv / ConvTranspose + Add(const)
            if u_type == "Add" && g.op(u_id).inputs.len() == 2 {
                let u_ins = g.op(u_id).inputs.clone();
                let other = if u_ins[0] == out_vid { u_ins[1] } else { u_ins[0] };
                let conv_ins = g.op(oid).inputs.clone();
                if let (Some((b_dims, b_arr)), Some((w_dims, _))) =
                    (g.const_f32(other), g.const_f32(conv_ins[1]))
                {
                    let oc = if op_type == "ConvTranspose" && w_dims.len() >= 2 {
                        let grp = g.attr_i(oid, "group").unwrap_or(1).max(1) as usize;
                        (w_dims[1] as usize).saturating_mul(grp)
                    } else {
                        w_dims[0] as usize
                    };
                    let b_shape_ok = b_arr.len() == 1
                        || (b_arr.len() == oc && is_channel_broadcast_dims(&b_dims, w_dims.len(), oc));
                    if oc > 0 && b_shape_ok {
                        let mut b_new = if conv_ins.len() > 2 && !conv_ins[2].is_none() {
                            g.const_f32(conv_ins[2])
                                .map(|(_, d)| d)
                                .unwrap_or_else(|| vec![0.0; oc])
                        } else {
                            vec![0.0; oc]
                        };
                        for c in 0..oc {
                            b_new[c] += if b_arr.len() == 1 { b_arr[0] } else { b_arr[c] };
                        }
                        let b_prefix = format!("{}_folded_b", g.op(oid).name);
                        let new_b = g.add_const_f32(&b_prefix, vec![oc as i64], &b_new);
                        let add_out = g.op(u_id).outputs[0];

                        let conv_op = g.op_mut(oid);
                        if conv_op.inputs.len() > 2 {
                            conv_op.inputs[2] = new_b;
                        } else {
                            conv_op.inputs.push(new_b);
                        }
                        conv_op.outputs[0] = add_out;
                        g.erase_op(u_id);
                        changed = true;
                        continue;
                    }
                }
            }

            // Pattern 3: Conv + Mul(const) or Conv + Div(const), or
            // Conv -> [single-use Reshape/Transpose]* -> Mul/Div(scalar) (Attention 1/sqrt(d)).
            if op_type == "Conv" {
                let mut cur_vid = out_vid;
                let mut cur_uid = u_id;
                let mut hops = 0usize;
                while hops < 4
                    && matches!(g.op(cur_uid).op_type.as_str(), "Reshape" | "Transpose")
                {
                    let Some(&next_v) = g.op(cur_uid).outputs.first() else {
                        break;
                    };
                    let Some(next_u) = g.single_user(next_v) else {
                        break;
                    };
                    cur_vid = next_v;
                    cur_uid = next_u;
                    hops += 1;
                }
                let cu_type = g.op(cur_uid).op_type.clone();
                if (cu_type == "Mul" || cu_type == "Div") && g.op(cur_uid).inputs.len() == 2 {
                    let u_ins = g.op(cur_uid).inputs.clone();
                    let other = if cu_type == "Div" {
                        if u_ins[0] != cur_vid {
                            ValueId::NONE
                        } else {
                            u_ins[1]
                        }
                    } else if u_ins[0] == cur_vid {
                        u_ins[1]
                    } else {
                        u_ins[0]
                    };
                    let conv_ins = g.op(oid).inputs.clone();
                    if !other.is_none() {
                        if let (Some((c_dims, c_arr)), Some((w_dims, mut w_new))) =
                            (g.const_f32(other), g.const_f32(conv_ins[1]))
                        {
                            let oc = w_dims[0] as usize;
                            // When hopping across Reshape/Transpose, only scalar multipliers are
                            // channel-permutation invariant; direct Conv->Mul allows per-channel too
                            // (strictly along channel axis 1, never spatial broadcast like [1,1,1,W]).
                            let shape_ok = oc > 0
                                && (c_arr.len() == 1
                                    || (hops == 0
                                        && c_arr.len() == oc
                                        && is_channel_broadcast_dims(&c_dims, w_dims.len(), oc)));
                            if shape_ok {
                                let scales: Vec<f32> = (0..oc)
                                    .map(|c| {
                                        let v = if c_arr.len() == 1 { c_arr[0] } else { c_arr[c] };
                                        if cu_type == "Div" { 1.0 / v } else { v }
                                    })
                                    .collect();
                                if scales.iter().all(|s| s.is_finite()) {
                                    let stride_c = w_new.len() / oc;
                                    for c in 0..oc {
                                        let s = scales[c];
                                        let base = c * stride_c;
                                        for k in 0..stride_c {
                                            w_new[base + k] *= s;
                                        }
                                    }
                                    let w_prefix = format!("{}_mulf", g.val(conv_ins[1]).name);
                                    let new_w = g.add_const_f32(&w_prefix, w_dims, &w_new);
                                    let new_b_opt = if conv_ins.len() > 2 && !conv_ins[2].is_none() {
                                        g.const_f32(conv_ins[2]).map(|(_, mut b)| {
                                            for c in 0..oc.min(b.len()) {
                                                b[c] *= scales[c];
                                            }
                                            let b_prefix = format!("{}_mulf_b", g.op(oid).name);
                                            g.add_const_f32(&b_prefix, vec![b.len() as i64], &b)
                                        })
                                    } else {
                                        None
                                    };
                                    let mul_out = g.op(cur_uid).outputs[0];

                                    let conv_op = g.op_mut(oid);
                                    conv_op.inputs[1] = new_w;
                                    if let Some(nb) = new_b_opt {
                                        conv_op.inputs[2] = nb;
                                    }
                                    if hops == 0 {
                                        conv_op.outputs[0] = mul_out;
                                    } else {
                                        g.replace_all_uses(mul_out, cur_vid);
                                    }
                                    g.erase_op(cur_uid);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Pattern 4: Static-weight MatMul(x, W_const) -> [single-use Reshape/Transpose]* -> Mul/Div(scalar)
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "MatMul" || g.op(oid).inputs.len() != 2 {
                continue;
            }
            let w_vid = g.op(oid).inputs[1];
            if !g.is_const(w_vid) {
                continue;
            }
            let Some(&out_vid) = g.op(oid).outputs.first() else {
                continue;
            };
            let Some(mut cur_uid) = g.single_user(out_vid) else {
                continue;
            };
            let mut cur_vid = out_vid;
            let mut hops = 0usize;
            while hops < 4
                && matches!(g.op(cur_uid).op_type.as_str(), "Reshape" | "Transpose")
            {
                let Some(&next_v) = g.op(cur_uid).outputs.first() else {
                    break;
                };
                let Some(next_u) = g.single_user(next_v) else {
                    break;
                };
                cur_vid = next_v;
                cur_uid = next_u;
                hops += 1;
            }
            let cu_type = g.op(cur_uid).op_type.clone();
            if (cu_type != "Mul" && cu_type != "Div") || g.op(cur_uid).inputs.len() != 2 {
                continue;
            }
            let u_ins = g.op(cur_uid).inputs.clone();
            let other = if cu_type == "Div" {
                if u_ins[0] != cur_vid {
                    continue;
                }
                u_ins[1]
            } else if u_ins[0] == cur_vid {
                u_ins[1]
            } else {
                u_ins[0]
            };
            if let (Some((_, c_arr)), Some((w_dims, mut w_new))) =
                (g.const_f32(other), g.const_f32(w_vid))
            {
                if c_arr.len() == 1 {
                    let s = if cu_type == "Div" { 1.0 / c_arr[0] } else { c_arr[0] };
                    if s.is_finite() {
                        for x in &mut w_new {
                            *x *= s;
                        }
                        let w_prefix = format!("{}_mulf", g.val(w_vid).name);
                        let new_w = g.add_const_f32(&w_prefix, w_dims, &w_new);
                        let mul_out = g.op(cur_uid).outputs[0];
                        g.op_mut(oid).inputs[1] = new_w;
                        if hops == 0 {
                            g.op_mut(oid).outputs[0] = mul_out;
                        } else {
                            g.replace_all_uses(mul_out, cur_vid);
                        }
                        g.erase_op(cur_uid);
                        changed = true;
                    }
                }
            }
        }

        changed
    }
}


// ---------------------------------------------------------------------------
// Pass 5a: StridedConvSpaceToDepthPass
//   Rewrites narrow-input strided overlapping Conv (group=1, dilation=1,
//   1 <= sy, sx <= 4, sy*sx >= 2, kh > sy || kw > sx, ic*sy*sx <= 32,
//   H % sy == 0 && W % sx == 0) into an exact (sy x sx) stride-(sy, sx)
//   SpaceToDepth Conv (absorbing any single-use leading BatchNormalization, or
//   emitting an identity SpaceToDepth Conv when standalone) followed by a
//   compact stride-1 Conv (IC' = IC*sy*sx <= 32, kh' = ceil(kh/sy),
//   kw' = ceil(kw/sx)). Skips IC=3 3x3 s2 and 4x4 s4 when standalone so
//   RV1126B hardware FirstConvRgbF3 / FirstConvF3 still trigger.
// ---------------------------------------------------------------------------
pub struct StridedConvSpaceToDepthPass;

impl OnnxPass for StridedConvSpaceToDepthPass {
    fn name(&self) -> &'static str {
        "StridedConvSpaceToDepth"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;
        let mut idx = 0usize;
        while idx < g.ops.len() {
            let oid = crate::ir::onnx::OpId(idx);
            idx += 1;
            if g.op(oid).dead || g.op(oid).op_type != "Conv" {
                continue;
            }
            let ins = g.op(oid).inputs.clone();
            if ins.len() < 2 {
                continue;
            }
            if g.attr_i(oid, "group").unwrap_or(1) != 1 {
                continue;
            }
            let strides = g.attr_ints(oid, "strides").unwrap_or_else(|| vec![1, 1]);
            if strides.len() != 2 {
                continue;
            }
            let (sy, sx) = (strides[0] as usize, strides[1] as usize);
            if sy == 0 || sx == 0 || sy > 4 || sx > 4 || sy * sx < 2 {
                continue;
            }
            let dilations = g.attr_ints(oid, "dilations").unwrap_or_else(|| vec![1, 1]);
            if dilations != [1, 1] {
                continue;
            }
            if let Some(ap) = g.attr_s(oid, "auto_pad") {
                if !ap.is_empty() && ap != "NOTSET" && ap != "EXPLICIT" {
                    continue;
                }
            }
            let Some((w_dims, w_vals)) = g.const_f32(ins[1]) else {
                continue;
            };
            if w_dims.len() != 4 {
                continue;
            }
            let (oc, ic, kh, kw) = (
                w_dims[0] as usize,
                w_dims[1] as usize,
                w_dims[2] as usize,
                w_dims[3] as usize,
            );
            let ic_new = ic.saturating_mul(sy * sx);
            if ic == 0 || ic_new > 32 || (kh <= sy && kw <= sx) {
                continue;
            }
            let pads = g.attr_ints(oid, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
            if pads.len() != 4 || pads.iter().any(|&p| p < 0) {
                continue;
            }
            let (pt, pl, pb, pr) = (
                pads[0] as usize,
                pads[1] as usize,
                pads[2] as usize,
                pads[3] as usize,
            );

            // Require known spatial input dimensions divisible by (sy, sx).
            let x_vid = ins[0];
            let bn_oid = g.val(x_vid).producer.filter(|&pid| {
                !g.op(pid).dead
                    && g.op(pid).op_type == "BatchNormalization"
                    && g.single_user(x_vid) == Some(oid)
                    && g.op(pid).inputs.len() >= 5
                    && g.op(pid).inputs[1..5].iter().all(|&v| g.is_const(v))
            });
            // Preserve dedicated RV1126B hardware FirstConv fast-paths when no leading BN exists.
            if bn_oid.is_none()
                && ic == 3
                && ((kh == 3 && kw == 3 && sy == 2 && sx == 2)
                    || (kh == 4 && kw == 4 && sy == 4 && sx == 4))
            {
                continue;
            }
            // Only rewrite when kernel taps shrink meaningfully (large kernel >= 5 on some axis,
            // or ultra-narrow IC <= 2 where NC1HWC2 wastes >= 87.5% of MAC lanes).
            if kh < 5 && kw < 5 && ic > 2 {
                continue;
            }

            let src_vid = bn_oid.map(|pid| g.op(pid).inputs[0]).unwrap_or(x_vid);
            let Some(in_sh) = g.static_shape(src_vid) else {
                continue;
            };
            if in_sh.len() != 4
                || in_sh[1] as usize != ic
                || (in_sh[2] as usize) % sy != 0
                || (in_sh[3] as usize) % sx != 0
            {
                continue;
            }
            let (in_h, in_w) = (in_sh[2] as usize, in_sh[3] as usize);
            let oh = (in_h + pt + pb).checked_sub(kh).map(|v| v / sy + 1);
            let ow = (in_w + pl + pr).checked_sub(kw).map(|v| v / sx + 1);
            let (Some(oh), Some(ow)) = (oh, ow) else {
                continue;
            };

            // Compute exact packed stride-1 kernel dimensions and pads.
            let (sy_i, sx_i) = (sy as i32, sx as i32);
            let dy_min = (-(pt as i32)).div_euclid(sy_i);
            let dy_max = (kh as i32 - 1 - pt as i32).div_euclid(sy_i);
            let dx_min = (-(pl as i32)).div_euclid(sx_i);
            let dx_max = (kw as i32 - 1 - pl as i32).div_euclid(sx_i);
            let kh_new = (dy_max - dy_min + 1) as usize;
            let kw_new = (dx_max - dx_min + 1) as usize;
            let pt_new = (-dy_min) as usize;
            let pl_new = (-dx_min) as usize;
            let (h_packed, w_packed) = (in_h / sy, in_w / sx);
            let Some(pb_new) = (oh + kh_new - 1).checked_sub(h_packed + pt_new) else {
                continue;
            };
            let Some(pr_new) = (ow + kw_new - 1).checked_sub(w_packed + pl_new) else {
                continue;
            };

            let mut s2d_w = vec![0.0f32; ic_new * ic * sy * sx];
            let mut s2d_b_opt: Option<Vec<f32>> = None;
            if let Some(bn_id) = bn_oid {
                let bn_ins = g.op(bn_id).inputs.clone();
                let (Some((_, gamma)), Some((_, beta)), Some((_, mean)), Some((_, var))) = (
                    g.const_f32(bn_ins[1]),
                    g.const_f32(bn_ins[2]),
                    g.const_f32(bn_ins[3]),
                    g.const_f32(bn_ins[4]),
                ) else {
                    continue;
                };
                if gamma.len() != ic || beta.len() != ic || mean.len() != ic || var.len() != ic {
                    continue;
                }
                let eps = g.attr_f(bn_id, "epsilon").unwrap_or(1e-5);
                let mut s2d_b = vec![0.0f32; ic_new];
                for c in 0..ic {
                    let sc = gamma[c] / (var[c] + eps).sqrt();
                    let bi = beta[c] - mean[c] * sc;
                    for py in 0..sy {
                        for px in 0..sx {
                            let oc_k = (c * sy + py) * sx + px;
                            s2d_w[((oc_k * ic + c) * sy + py) * sx + px] = sc;
                            s2d_b[oc_k] = bi;
                        }
                    }
                }
                s2d_b_opt = Some(s2d_b);
            } else {
                for c in 0..ic {
                    for py in 0..sy {
                        for px in 0..sx {
                            let oc_k = (c * sy + py) * sx + px;
                            s2d_w[((oc_k * ic + c) * sy + py) * sx + px] = 1.0;
                        }
                    }
                }
            }

            // Build exact packed weights W'[oc, (ic*sy + py)*sx + px, ky', kx'].
            let mut w_new = vec![0.0f32; oc * ic_new * kh_new * kw_new];
            for o in 0..oc {
                for c in 0..ic {
                    for ky in 0..kh {
                        let dy = (ky as i32 - pt as i32).div_euclid(sy_i);
                        let py = (ky as i32 - pt as i32).rem_euclid(sy_i) as usize;
                        let ky_n = (dy - dy_min) as usize;
                        for kx in 0..kw {
                            let dx = (kx as i32 - pl as i32).div_euclid(sx_i);
                            let px = (kx as i32 - pl as i32).rem_euclid(sx_i) as usize;
                            let kx_n = (dx - dx_min) as usize;
                            let ic_n = (c * sy + py) * sx + px;
                            let src_i = ((o * ic + c) * kh + ky) * kw + kx;
                            let dst_i = ((o * ic_new + ic_n) * kh_new + ky_n) * kw_new + kx_n;
                            w_new[dst_i] = w_vals[src_i];
                        }
                    }
                }
            }

            let s2d_w_id =
                g.add_const_f32("s2d_w", vec![ic_new as i64, ic as i64, sy as i64, sx as i64], &s2d_w);
            let s2d_attrs = vec![
                proto::AttributeProto {
                    name: Some("kernel_shape".to_string()),
                    ints: vec![sy as i64, sx as i64],
                    r#type: Some(7),
                    ..Default::default()
                },
                proto::AttributeProto {
                    name: Some("strides".to_string()),
                    ints: vec![sy as i64, sx as i64],
                    r#type: Some(7),
                    ..Default::default()
                },
                proto::AttributeProto {
                    name: Some("pads".to_string()),
                    ints: vec![0, 0, 0, 0],
                    r#type: Some(7),
                    ..Default::default()
                },
            ];
            let mut s2d_inputs = vec![src_vid, s2d_w_id];
            if let Some(s2d_b) = s2d_b_opt {
                let s2d_b_id = g.add_const_f32("s2d_b", vec![ic_new as i64], &s2d_b);
                s2d_inputs.push(s2d_b_id);
            }
            let w_new_id = g.add_const_f32(
                "conv_s2d_w",
                vec![oc as i64, ic_new as i64, kh_new as i64, kw_new as i64],
                &w_new,
            );

            let (conv_oid, packed_vid) = if let Some(bn_id) = bn_oid {
                // Rewrite leading BN op in-place into (sy x sx) stride-(sy, sx) SpaceToDepth+BN Conv.
                let bn_op = g.op_mut(bn_id);
                bn_op.op_type = "Conv".to_string();
                bn_op.inputs = s2d_inputs;
                bn_op.attrs = s2d_attrs;
                (oid, x_vid)
            } else {
                // Insert a new identity (sy x sx) SpaceToDepth Conv immediately before `oid`.
                let s2d_out_name = g.fresh_name("s2d_out");
                let s2d_out = g.intern_value(&s2d_out_name);
                let s2d_op_name = g.fresh_name("s2d_conv");
                g.insert_op_before(oid, s2d_op_name, "Conv", s2d_inputs, vec![s2d_out], s2d_attrs);
                // `oid` shifted right by 1 after insertion.
                idx += 1;
                (crate::ir::onnx::OpId(oid.0 + 1), s2d_out)
            };

            let p_name = g.val(packed_vid).name.clone();
            g.values[packed_vid.0].value_info = Some(crate::frontend::quantize::make_value_info(
                p_name,
                &[in_sh[0] as usize, ic_new, h_packed, w_packed],
                1,
            ));

            // Rewrite Conv (kh x kw, stride 2) in-place into compact Conv (kh_new x kw_new, stride 1).
            let conv_op = g.op_mut(conv_oid);
            conv_op.inputs[0] = packed_vid;
            conv_op.inputs[1] = w_new_id;
            conv_op.attrs.retain(|a| {
                !matches!(
                    a.name(),
                    "kernel_shape" | "strides" | "pads" | "auto_pad"
                )
            });
            conv_op.attrs.push(proto::AttributeProto {
                name: Some("kernel_shape".to_string()),
                ints: vec![kh_new as i64, kw_new as i64],
                r#type: Some(7),
                ..Default::default()
            });
            conv_op.attrs.push(proto::AttributeProto {
                name: Some("strides".to_string()),
                ints: vec![1, 1],
                r#type: Some(7),
                ..Default::default()
            });
            conv_op.attrs.push(proto::AttributeProto {
                name: Some("pads".to_string()),
                ints: vec![pt_new as i64, pl_new as i64, pb_new as i64, pr_new as i64],
                r#type: Some(7),
                ..Default::default()
            });
            changed = true;
        }
        changed
    }
}

// ---------------------------------------------------------------------------
// Pass 5b: StandaloneBnLowerPass (remaining standalone BN -> 1x1 DWConv)
// ---------------------------------------------------------------------------
pub struct StandaloneBnLowerPass;

impl OnnxPass for StandaloneBnLowerPass {
    fn name(&self) -> &'static str {
        "StandaloneBnLower"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "BatchNormalization" {
                continue;
            }
            let ins = g.op(oid).inputs.clone();
            if ins.len() < 5 || !ins[1..5].iter().all(|&v| g.is_const(v)) {
                continue;
            }
            let (Some((_, gamma)), Some((_, beta)), Some((_, mean)), Some((_, var))) = (
                g.const_f32(ins[1]),
                g.const_f32(ins[2]),
                g.const_f32(ins[3]),
                g.const_f32(ins[4]),
            ) else {
                continue;
            };
            let oc = gamma.len();
            if oc == 0 || beta.len() != oc || mean.len() != oc || var.len() != oc {
                continue;
            }
            let eps = g.attr_f(oid, "epsilon").unwrap_or(1e-5);
            let mut w_new = vec![0.0f32; oc];
            let mut b_new = vec![0.0f32; oc];
            for c in 0..oc {
                let sc = gamma[c] / (var[c] + eps).sqrt();
                w_new[c] = sc;
                b_new[c] = beta[c] - mean[c] * sc;
            }
            let w_id = g.add_const_f32("bn_dw_w", vec![oc as i64, 1, 1, 1], &w_new);
            let b_id = g.add_const_f32("bn_dw_b", vec![oc as i64], &b_new);

            let op = g.op_mut(oid);
            op.op_type = "Conv".to_string();
            op.inputs = vec![ins[0], w_id, b_id];
            op.attrs = vec![
                proto::AttributeProto {
                    name: Some("group".to_string()),
                    i: Some(oc as i64),
                    r#type: Some(2), // INT
                    ..Default::default()
                },
                proto::AttributeProto {
                    name: Some("kernel_shape".to_string()),
                    ints: vec![1, 1],
                    r#type: Some(7), // INTS
                    ..Default::default()
                },
                proto::AttributeProto {
                    name: Some("strides".to_string()),
                    ints: vec![1, 1],
                    r#type: Some(7), // INTS
                    ..Default::default()
                },
                proto::AttributeProto {
                    name: Some("pads".to_string()),
                    ints: vec![0, 0, 0, 0],
                    r#type: Some(7), // INTS
                    ..Default::default()
                },
            ];
            changed = true;
        }
        changed
    }
}
