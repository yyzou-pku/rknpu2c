// SPDX-License-Identifier: AGPL-3.0-only
//! Elementwise algebraic simplification, activation collapse, Concat flattening, and parallel Conv merge.

use crate::ir::onnx::{OnnxGraph, ValueId};
use super::OnnxPass;

// ---------------------------------------------------------------------------
// Pass 3: ElemwiseSimplifyPass (algebraic identities, Relu/Clip, Concat, parallel Conv)
// ---------------------------------------------------------------------------
fn conv_merge_key(g: &OnnxGraph, oid: crate::ir::onnx::OpId) -> Option<(ValueId, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, String)> {
    let op = g.op(oid);
    if op.dead || op.op_type != "Conv" || op.inputs.len() < 2 {
        return None;
    }
    let group = g.attr_i(oid, "group").unwrap_or(1);
    if group != 1 {
        return None;
    }
    let ks = g.attr_ints(oid, "kernel_shape").unwrap_or_default();
    let st = g.attr_ints(oid, "strides").unwrap_or_else(|| vec![1, 1]);
    let pd = g.attr_ints(oid, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
    let dl = g.attr_ints(oid, "dilations").unwrap_or_else(|| vec![1, 1]);
    let ap = g.attr_s(oid, "auto_pad").unwrap_or_else(|| "NOTSET".to_string());
    Some((op.inputs[0], ks, st, pd, dl, ap))
}

pub struct ElemwiseSimplifyPass;

impl OnnxPass for ElemwiseSimplifyPass {
    fn name(&self) -> &'static str {
        "ElemwiseSimplify"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        for oid in g.live_op_ids() {
            if g.op(oid).dead {
                continue;
            }
            let op_type = g.op(oid).op_type.clone();
            let ins = g.op(oid).inputs.clone();
            let outs = g.op(oid).outputs.clone();

            match op_type.as_str() {
                // 1. Algebraic identities with scalar constants: x+0, x-0, x*1, x/1
                "Add" | "Sub" | "Mul" | "Div" if ins.len() == 2 && outs.len() == 1 => {
                    let check_const = |vid: ValueId| -> Option<f32> {
                        let (_, d) = g.const_f32(vid)?;
                        if d.len() == 1 { Some(d[0]) } else { None }
                    };
                    let identity_src = match op_type.as_str() {
                        "Add" => {
                            if check_const(ins[1]) == Some(0.0) {
                                Some(ins[0])
                            } else if check_const(ins[0]) == Some(0.0) {
                                Some(ins[1])
                            } else {
                                None
                            }
                        }
                        "Sub" => {
                            if check_const(ins[1]) == Some(0.0) {
                                Some(ins[0])
                            } else {
                                None
                            }
                        }
                        "Mul" => {
                            if check_const(ins[1]) == Some(1.0) {
                                Some(ins[0])
                            } else if check_const(ins[0]) == Some(1.0) {
                                Some(ins[1])
                            } else {
                                None
                            }
                        }
                        "Div" => {
                            if check_const(ins[1]) == Some(1.0) {
                                Some(ins[0])
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(src) = identity_src {
                        g.replace_all_uses(outs[0], src);
                        g.erase_op(oid);
                        changed = true;
                        continue;
                    }

                    // 2. Consecutive scalar Mul(x, c1)->Mul(_, c2) or Add(x, c1)->Add(_, c2)
                    if (op_type == "Mul" || op_type == "Add") && !outs[0].is_none() {
                        let (x1, c1_opt) = if let Some(v) = check_const(ins[1]) {
                            (ins[0], Some(v))
                        } else if let Some(v) = check_const(ins[0]) {
                            (ins[1], Some(v))
                        } else {
                            (ValueId::NONE, None)
                        };
                        if let (Some(c1), Some(u_id)) = (c1_opt, g.single_user(outs[0])) {
                            if g.op(u_id).op_type == op_type && g.op(u_id).inputs.len() == 2 {
                                let u_ins = g.op(u_id).inputs.clone();
                                let other = if u_ins[0] == outs[0] { u_ins[1] } else { u_ins[0] };
                                if let Some(c2) = check_const(other) {
                                    let combined = if op_type == "Mul" { c1 * c2 } else { c1 + c2 };
                                    if combined.is_finite() {
                                        let c_vid = g.add_const_f32("folded_scalar", vec![], &[combined]);
                                        let u_op = g.op_mut(u_id);
                                        u_op.inputs = vec![x1, c_vid];
                                        g.erase_op(oid);
                                        changed = true;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }

                // 3. No-op Pad elimination (all pads == 0)
                "Pad" if !ins.is_empty() && outs.len() == 1 => {
                    let pads = if ins.len() >= 2 && !ins[1].is_none() {
                        g.const_i64(ins[1]).map(|(_, v)| v)
                    } else {
                        g.attr_ints(oid, "pads")
                    };
                    if let Some(p) = pads {
                        if !p.is_empty() && p.iter().all(|&v| v == 0) {
                            g.replace_all_uses(outs[0], ins[0]);
                            g.erase_op(oid);
                            changed = true;
                            continue;
                        }
                    }
                }

                // 4. Relu -> Relu and Relu -> Clip(min, max)
                "Relu" if ins.len() == 1 && outs.len() == 1 => {
                    if let Some(u_id) = g.single_user(outs[0]) {
                        let u_type = g.op(u_id).op_type.as_str();
                        if u_type == "Relu" {
                            let u_out = g.op(u_id).outputs[0];
                            g.replace_all_uses(u_out, outs[0]);
                            g.erase_op(u_id);
                            changed = true;
                            continue;
                        } else if u_type == "Clip" && g.op(u_id).inputs.len() >= 2 {
                            let u_ins = g.op(u_id).inputs.clone();
                            let min_val = if !u_ins[1].is_none() {
                                g.const_f32(u_ins[1]).and_then(|(_, d)| if d.len() == 1 { Some(d[0]) } else { None })
                            } else {
                                Some(f32::NEG_INFINITY)
                            };
                            let max_val = if u_ins.len() >= 3 && !u_ins[2].is_none() {
                                g.const_f32(u_ins[2]).and_then(|(_, d)| if d.len() == 1 { Some(d[0]) } else { None })
                            } else {
                                Some(f32::INFINITY)
                            };
                            if let (Some(mn), Some(mx)) = (min_val, max_val) {
                                let new_mn = mn.max(0.0);
                                if new_mn <= mx {
                                    let new_mn_vid = g.add_const_f32("clip_min", vec![], &[new_mn]);
                                    let u_op = g.op_mut(u_id);
                                    u_op.inputs[0] = ins[0];
                                    u_op.inputs[1] = new_mn_vid;
                                    g.erase_op(oid);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 5. Clip -> Clip collapse (opset >= 11 scalar const inputs)
                "Clip" if ins.len() >= 2 && outs.len() == 1 => {
                    if let Some(u_id) = g.single_user(outs[0]) {
                        if g.op(u_id).op_type == "Clip" && g.op(u_id).inputs.len() >= 2 {
                            let read_bound = |v: ValueId, default: f32| -> Option<f32> {
                                if v.is_none() {
                                    Some(default)
                                } else {
                                    g.const_f32(v).and_then(|(_, d)| if d.len() == 1 { Some(d[0]) } else { None })
                                }
                            };
                            let u_ins = g.op(u_id).inputs.clone();
                            let mn1 = read_bound(ins[1], f32::NEG_INFINITY);
                            let mx1 = read_bound(ins.get(2).copied().unwrap_or(ValueId::NONE), f32::INFINITY);
                            let mn2 = read_bound(u_ins[1], f32::NEG_INFINITY);
                            let mx2 = read_bound(u_ins.get(2).copied().unwrap_or(ValueId::NONE), f32::INFINITY);
                            if let (Some(a1), Some(b1), Some(a2), Some(b2)) = (mn1, mx1, mn2, mx2) {
                                let mn = a1.max(a2);
                                let mx = b1.min(b2);
                                if mn <= mx {
                                    let mn_vid = if mn.is_finite() {
                                        g.add_const_f32("clip_min", vec![], &[mn])
                                    } else {
                                        ValueId::NONE
                                    };
                                    let mx_vid = if mx.is_finite() {
                                        g.add_const_f32("clip_max", vec![], &[mx])
                                    } else {
                                        ValueId::NONE
                                    };
                                    let u_op = g.op_mut(u_id);
                                    u_op.inputs = vec![ins[0], mn_vid, mx_vid];
                                    g.erase_op(oid);
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }

                // 6. Concat simplifications: 1-input Concat, Concat->Concat, parallel Conv merge
                "Concat" if outs.len() == 1 => {
                    if ins.len() == 1 {
                        g.replace_all_uses(outs[0], ins[0]);
                        g.erase_op(oid);
                        changed = true;
                        continue;
                    }
                    let ax = g.attr_i(oid, "axis").unwrap_or(0);
                    // 6a. Flatten single-use inner Concat with identical axis
                    let mut new_ins: Vec<ValueId> = Vec::with_capacity(ins.len());
                    let mut flattened = false;
                    let mut to_erase = Vec::new();
                    for &iv in &ins {
                        if let Some(pid) = g.val(iv).producer {
                            if !g.op(pid).dead
                                && g.op(pid).op_type == "Concat"
                                && g.attr_i(pid, "axis").unwrap_or(0) == ax
                                && g.single_user(iv) == Some(oid)
                            {
                                new_ins.extend_from_slice(&g.op(pid).inputs);
                                to_erase.push(pid);
                                flattened = true;
                                continue;
                            }
                        }
                        new_ins.push(iv);
                    }
                    if flattened {
                        g.op_mut(oid).inputs = new_ins;
                        for pid in to_erase {
                            g.erase_op(pid);
                        }
                        changed = true;
                        continue;
                    }

                    // 6b. Merge adjacent parallel Conv branches feeding Concat(axis=1)
                    if ax == 1 && ins.len() >= 2 {
                        let mut merged_ins: Vec<ValueId> = Vec::new();
                        let mut i = 0usize;
                        let mut did_merge = false;
                        while i < ins.len() {
                            let Some(p0) = g.val(ins[i]).producer else {
                                merged_ins.push(ins[i]);
                                i += 1;
                                continue;
                            };
                            let Some(k0) = conv_merge_key(g, p0) else {
                                merged_ins.push(ins[i]);
                                i += 1;
                                continue;
                            };
                            if g.single_user(ins[i]) != Some(oid) {
                                merged_ins.push(ins[i]);
                                i += 1;
                                continue;
                            }
                            let mut run = vec![p0];
                            let mut j = i + 1;
                            while j < ins.len() {
                                let Some(pj) = g.val(ins[j]).producer else { break };
                                if g.single_user(ins[j]) != Some(oid) {
                                    break;
                                }
                                if conv_merge_key(g, pj).as_ref() != Some(&k0) {
                                    break;
                                }
                                run.push(pj);
                                j += 1;
                            }
                            if run.len() >= 2 {
                                // Verify all convs have 4D f32 weights with matching [ic, kh, kw]
                                let mut w_cat: Vec<f32> = Vec::new();
                                let mut b_cat: Vec<f32> = Vec::new();
                                let mut oc_total: i64 = 0;
                                let mut tail_dims: Option<Vec<i64>> = None;
                                let mut any_bias = false;
                                let mut ok = true;
                                for &cid in &run {
                                    let c_ins = &g.op(cid).inputs;
                                    let Some((wd, w)) = g.const_f32(c_ins[1]) else {
                                        ok = false;
                                        break;
                                    };
                                    if wd.len() != 4 {
                                        ok = false;
                                        break;
                                    }
                                    let oc = wd[0];
                                    let tail = wd[1..].to_vec();
                                    if let Some(ref td) = tail_dims {
                                        if td != &tail {
                                            ok = false;
                                            break;
                                        }
                                    } else {
                                        tail_dims = Some(tail);
                                    }
                                    oc_total += oc;
                                    w_cat.extend_from_slice(&w);
                                    if c_ins.len() > 2 && !c_ins[2].is_none() {
                                        if let Some((_, b)) = g.const_f32(c_ins[2]) {
                                            if b.len() == oc as usize {
                                                any_bias = true;
                                                b_cat.extend_from_slice(&b);
                                            } else {
                                                ok = false;
                                                break;
                                            }
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    } else {
                                        b_cat.extend(std::iter::repeat(0.0f32).take(oc as usize));
                                    }
                                }
                                if ok {
                                    let td = tail_dims.unwrap();
                                    let new_w_dims = vec![oc_total, td[0], td[1], td[2]];
                                    let new_w = g.add_const_f32("merged_conv_w", new_w_dims, &w_cat);
                                    let new_b = if any_bias {
                                        Some(g.add_const_f32("merged_conv_b", vec![oc_total], &b_cat))
                                    } else {
                                        None
                                    };
                                    let keep_cid = run[0];
                                    let keep_out = g.op(keep_cid).outputs[0];
                                    let conv_op = g.op_mut(keep_cid);
                                    conv_op.inputs[1] = new_w;
                                    if let Some(nb) = new_b {
                                        if conv_op.inputs.len() > 2 {
                                            conv_op.inputs[2] = nb;
                                        } else {
                                            conv_op.inputs.push(nb);
                                        }
                                    } else if conv_op.inputs.len() > 2 {
                                        conv_op.inputs.truncate(2);
                                    }
                                    for &cid in &run[1..] {
                                        g.erase_op(cid);
                                    }
                                    merged_ins.push(keep_out);
                                    did_merge = true;
                                    i = j;
                                    continue;
                                }
                            }
                            merged_ins.push(ins[i]);
                            i += 1;
                        }
                        if did_merge {
                            if merged_ins.len() == 1 {
                                g.replace_all_uses(outs[0], merged_ins[0]);
                                g.erase_op(oid);
                            } else {
                                g.op_mut(oid).inputs = merged_ins;
                            }
                            changed = true;
                        }
                    }
                }
                _ => {}
            }
        }

        changed
    }
}

