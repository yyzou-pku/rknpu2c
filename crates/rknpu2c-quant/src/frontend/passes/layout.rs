// SPDX-License-Identifier: AGPL-3.0-only
//! Layout optimization passes: `TransposeMeshPass`, `LayoutSimplifyPass`, and dead-code elimination.

use crate::frontend::onnx::proto;
use crate::ir::onnx::{OnnxGraph, ValueId};
use std::collections::HashSet;
use super::OnnxPass;

// ---------------------------------------------------------------------------
// Pass 5: TransposeMeshPass (push Transpose across layout-invariant chains & Concat)
// ---------------------------------------------------------------------------
fn is_layout_invariant_op(g: &OnnxGraph, oid: crate::ir::onnx::OpId, cur_vid: ValueId) -> bool {
    let op = g.op(oid);
    match op.op_type.as_str() {
        "Relu" | "Sigmoid" | "Tanh" | "LeakyRelu" | "Silu" | "HardSigmoid" | "HardSwish"
        | "Gelu" | "QuickGelu" | "Erf" | "Abs" | "Neg" | "Sqrt" | "Exp" | "Floor" | "Ceil" => {
            op.inputs.len() == 1 && op.inputs[0] == cur_vid && op.outputs.len() == 1
        }
        "Clip" => {
            op.inputs.first() == Some(&cur_vid)
                && op.outputs.len() == 1
                && op.inputs.iter().skip(1).all(|&v| v.is_none() || g.is_const(v))
        }
        "Add" | "Sub" | "Mul" | "Div" => {
            if op.inputs.len() != 2 || op.outputs.len() != 1 {
                return false;
            }
            let other = if op.inputs[0] == cur_vid {
                op.inputs[1]
            } else if op.inputs[1] == cur_vid {
                op.inputs[0]
            } else {
                return false;
            };
            g.const_f32(other).map_or(false, |(_, d)| d.len() == 1)
        }
        _ => false,
    }
}

pub struct TransposeMeshPass;

impl OnnxPass for TransposeMeshPass {
    fn name(&self) -> &'static str {
        "TransposeMesh"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        // 1. Push Transpose(p1) across a single-use layout-invariant chain to merge/cancel with
        //    a downstream Transpose(p2). Strictly reduces Transpose count (never oscillates).
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "Transpose" {
                continue;
            }
            let Some(p1) = g.attr_ints(oid, "perm") else {
                continue;
            };
            let y1 = g.op(oid).outputs[0];
            let Some(first_u) = g.single_user(y1) else {
                continue;
            };
            if !is_layout_invariant_op(g, first_u, y1) {
                continue;
            }
            let mut cur_u = first_u;
            let mut cur_v = g.op(cur_u).outputs[0];
            let mut steps = 0usize;
            let mut target_tp: Option<crate::ir::onnx::OpId> = None;
            while steps < 16 {
                let Some(next_u) = g.single_user(cur_v) else {
                    break;
                };
                if g.op(next_u).op_type == "Transpose" {
                    target_tp = Some(next_u);
                    break;
                }
                if is_layout_invariant_op(g, next_u, cur_v) {
                    cur_u = next_u;
                    cur_v = g.op(cur_u).outputs[0];
                    steps += 1;
                } else {
                    break;
                }
            }
            let Some(tp2) = target_tp else {
                continue;
            };
            let Some(p2) = g.attr_ints(tp2, "perm") else {
                continue;
            };
            if p2.len() != p1.len() || !p2.iter().all(|&d| d >= 0 && (d as usize) < p1.len()) {
                continue;
            }
            let composed: Vec<i64> = p2.iter().map(|&d| p1[d as usize]).collect();
            let x = g.op(oid).inputs[0];
            let y2 = g.op(tp2).outputs[0];

            // Bypass tp1: redirect first_u's input from y1 -> x.
            for inp in &mut g.op_mut(first_u).inputs {
                if *inp == y1 {
                    *inp = x;
                }
            }
            g.erase_op(oid);

            let comp_is_id = composed.iter().enumerate().all(|(i, &p)| p == i as i64);
            if comp_is_id {
                g.replace_all_uses(y2, cur_v);
                g.erase_op(tp2);
            } else {
                g.set_attr_ints(tp2, "perm", composed);
            }
            changed = true;
        }

        // 2. Factor identical single-use Transpose(p) out of Concat(axis):
        //    Concat(Transpose(a, p), Transpose(b, p), axis=ax)
        //      -> Transpose(Concat(a, b, axis=p[ax]), p)
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "Concat" || g.op(oid).inputs.len() < 2 {
                continue;
            }
            let ax = g.attr_i(oid, "axis").unwrap_or(0);
            if ax < 0 {
                continue;
            }
            let ins = g.op(oid).inputs.clone();
            let mut common_perm: Option<Vec<i64>> = None;
            let mut tp_ops = Vec::with_capacity(ins.len());
            let mut pre_ins = Vec::with_capacity(ins.len());
            let mut ok = true;
            for &iv in &ins {
                if g.single_user(iv) != Some(oid) {
                    ok = false;
                    break;
                }
                let Some(pid) = g.val(iv).producer else {
                    ok = false;
                    break;
                };
                if g.op(pid).dead || g.op(pid).op_type != "Transpose" {
                    ok = false;
                    break;
                }
                let Some(perm) = g.attr_ints(pid, "perm") else {
                    ok = false;
                    break;
                };
                if (ax as usize) >= perm.len() {
                    ok = false;
                    break;
                }
                if let Some(ref cp) = common_perm {
                    if cp != &perm {
                        ok = false;
                        break;
                    }
                } else {
                    common_perm = Some(perm);
                }
                tp_ops.push(pid);
                pre_ins.push(g.op(pid).inputs[0]);
            }
            if !ok {
                continue;
            }
            let perm = common_perm.unwrap();
            let new_ax = perm[ax as usize];
            let concat_out = g.op(oid).outputs[0];

            // Create intermediate pre-transpose concat output value and reuse tp_ops[0] as the
            // single post-concat Transpose (placed after Concat by inserting a new op at the end?
            // No — keep topological order cleanly by updating Concat in place and pushing a new op
            // right after Concat in `g.ops`!).
            let mid_name = g.fresh_name(&format!("{}_pre_tp", g.val(concat_out).name));
            let mid_vid = g.intern_value(&mid_name);
            g.op_mut(oid).inputs = pre_ins;
            g.op_mut(oid).outputs = vec![mid_vid];
            g.set_attr_i(oid, "axis", new_ax);

            for pid in tp_ops {
                g.erase_op(pid);
            }

            // Insert the factored Transpose immediately after `oid` to preserve topological order.
            let new_tp = crate::ir::onnx::OnnxOp {
                id: crate::ir::onnx::OpId(0),
                name: format!("{}_factored_tp", g.op(oid).name),
                op_type: "Transpose".to_string(),
                domain: String::new(),
                inputs: vec![mid_vid],
                outputs: vec![concat_out],
                attrs: vec![proto::AttributeProto {
                    name: Some("perm".to_string()),
                    ints: perm,
                    r#type: Some(7), // INTS
                    ..Default::default()
                }],
                dead: false,
            };
            g.ops.insert(oid.0 + 1, new_tp);
            // Re-index OpIds after insertion and break out of this pass (fixed-point loop will
            // re-run cleanly with rebuilt use-def).
            for (idx, op) in g.ops.iter_mut().enumerate() {
                op.id = crate::ir::onnx::OpId(idx);
            }
            return true;
        }

        changed
    }
}

// ---------------------------------------------------------------------------
// Pass 6: LayoutSimplifyPass (Transpose cancel/compose, Reshape->Reshape, DCE)
// ---------------------------------------------------------------------------
pub struct LayoutSimplifyPass;

impl OnnxPass for LayoutSimplifyPass {
    fn name(&self) -> &'static str {
        "LayoutSimplify"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        for oid in g.live_op_ids() {
            if g.op(oid).dead {
                continue;
            }
            let op_type = g.op(oid).op_type.clone();

            // 1. Identity Transpose removal & adjacent Transpose(p1) -> Transpose(p2) composition
            if op_type == "Transpose" {
                if let Some(p1) = g.attr_ints(oid, "perm") {
                    let is_id = p1.iter().enumerate().all(|(i, &p)| p == i as i64);
                    if is_id {
                        let x = g.op(oid).inputs[0];
                        let y = g.op(oid).outputs[0];
                        g.replace_all_uses(y, x);
                        g.erase_op(oid);
                        changed = true;
                        continue;
                    }
                    let y1 = g.op(oid).outputs[0];
                    if let Some(u_id) = g.single_user(y1) {
                        if g.op(u_id).op_type == "Transpose" {
                            if let Some(p2) = g.attr_ints(u_id, "perm") {
                                if p2.len() == p1.len()
                                    && p2.iter().all(|&d| d >= 0 && (d as usize) < p1.len())
                                {
                                    let composed: Vec<i64> =
                                        p2.iter().map(|&d| p1[d as usize]).collect();
                                    let x = g.op(oid).inputs[0];
                                    let y2 = g.op(u_id).outputs[0];
                                    let comp_is_id =
                                        composed.iter().enumerate().all(|(i, &p)| p == i as i64);
                                    if comp_is_id {
                                        g.replace_all_uses(y2, x);
                                        g.erase_op(oid);
                                        g.erase_op(u_id);
                                    } else {
                                        g.op_mut(u_id).inputs[0] = x;
                                        g.set_attr_ints(u_id, "perm", composed);
                                        g.erase_op(oid);
                                    }
                                    changed = true;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }

            // 2. Collapse consecutive Reshape(Reshape(x, s1), s2) -> Reshape(x, s2)
            //    (only safe when s2 has no `0` copy-from-input-dim entries).
            if op_type == "Reshape" {
                let y1 = g.op(oid).outputs[0];
                if let Some(u_id) = g.single_user(y1) {
                    if g.op(u_id).op_type == "Reshape" && g.op(u_id).inputs.len() >= 2 {
                        let s2_safe = g
                            .const_i64(g.op(u_id).inputs[1])
                            .map(|(_, v)| !v.contains(&0))
                            .unwrap_or(false);
                        if s2_safe {
                            let x = g.op(oid).inputs[0];
                            g.op_mut(u_id).inputs[0] = x;
                            g.erase_op(oid);
                            changed = true;
                            continue;
                        }
                    }
                }
            }
        }

        // 3. Dead-code elimination (reverse reachability from graph.outputs)
        let mut live_vals: HashSet<ValueId> = g.outputs.iter().copied().collect();
        let mut live_ops = vec![false; g.ops.len()];
        let mut stack: Vec<ValueId> = g.outputs.clone();
        while let Some(vid) = stack.pop() {
            if vid.is_none() {
                continue;
            }
            if let Some(pid) = g.val(vid).producer {
                if !g.op(pid).dead && !live_ops[pid.0] {
                    live_ops[pid.0] = true;
                    for &inp in &g.op(pid).inputs {
                        if !inp.is_none() && live_vals.insert(inp) {
                            stack.push(inp);
                        }
                    }
                }
            }
        }
        for (i, op) in g.ops.iter_mut().enumerate() {
            if !op.dead && !live_ops[i] {
                op.dead = true;
                changed = true;
            }
        }

        changed
    }
}

