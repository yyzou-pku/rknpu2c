// SPDX-License-Identifier: AGPL-3.0-only
//! Pre-quantization macro-operator pattern recognition (`MacroOpFusePass`):
//! Fuses decomposed subgraphs into standard ONNX ops (`HardSwish`, `Gelu`, `LayerNormalization`)
//! BEFORE calibration/quantization so the calibrator, QDQ simulation, and NPU Graph IR operate on
//! the exact same macro-op boundaries (no fake intermediate QDQ nodes inside fused ops).

use crate::frontend::onnx::proto;
use crate::ir::onnx::{OnnxGraph, OpId, ValueId};

use super::OnnxPass;

fn is_scalar_near(g: &OnnxGraph, v: ValueId, target: f32, tol: f32) -> bool {
    g.const_f32(v)
        .map_or(false, |(_, d)| d.len() == 1 && (d[0] - target).abs() <= tol)
}

fn scalar_val(g: &OnnxGraph, v: ValueId) -> Option<f32> {
    let (_, d) = g.const_f32(v)?;
    if d.len() == 1 && d[0].is_finite() {
        Some(d[0])
    } else {
        None
    }
}

fn is_single_last_axis(g: &OnnxGraph, oid: OpId) -> Option<i64> {
    let axes = if g.op(oid).inputs.len() >= 2 && !g.op(oid).inputs[1].is_none() {
        g.const_i64(g.op(oid).inputs[1]).map(|(_, v)| v)?
    } else {
        g.attr_ints(oid, "axes")?
    };
    if axes.len() == 1 && axes[0] == -1 {
        Some(-1)
    } else {
        None
    }
}

pub struct MacroOpFusePass;

impl OnnxPass for MacroOpFusePass {
    fn name(&self) -> &'static str {
        "MacroOpFuse"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        // 1. Fuse HardSwish:
        //    (a) Mul(x, HardSigmoid(x, alpha~=1/6, beta~=0.5)) -> HardSwish(x)
        //    (b) Mul(x, Div(Clip(Add(x, 3), 0, 6), 6)) or Div(Mul(x, Clip(Add(x, 3), 0, 6)), 6)
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "Mul" || g.op(oid).inputs.len() != 2 {
                continue;
            }
            let ins = g.op(oid).inputs.clone();
            let mut matched_x: Option<(ValueId, OpId)> = None;
            for &(a, b) in &[(ins[0], ins[1]), (ins[1], ins[0])] {
                if let Some(pid) = g.val(b).producer {
                    if !g.op(pid).dead
                        && g.op(pid).op_type == "HardSigmoid"
                        && g.op(pid).inputs.first() == Some(&a)
                        && g.single_user(b) == Some(oid)
                    {
                        let alpha = g.attr_f(pid, "alpha").unwrap_or(0.2);
                        let beta = g.attr_f(pid, "beta").unwrap_or(0.5);
                        if (alpha - (1.0 / 6.0)).abs() < 1e-3 && (beta - 0.5).abs() < 1e-3 {
                            matched_x = Some((a, pid));
                            break;
                        }
                    }
                }
            }
            if let Some((x_vid, hs_id)) = matched_x {
                g.fuse_to_function(oid, &[hs_id, oid], "HardSwish", vec![x_vid], vec![], &[]);
                changed = true;
            }
        }

        // 2. Fuse exact Erf-based GELU:
        //    (a) Mul(Mul(x, 0.5), Add(Erf(Div(x, sqrt(2))), 1.0)) -> Gelu(x)
        //    (b) Mul(x, Mul(0.5, Add(Erf(Div(x, sqrt(2))), 1.0))) -> Gelu(x)
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "Erf" || g.op(oid).inputs.len() != 1 {
                continue;
            }
            let div_out = g.op(oid).inputs[0];
            let Some(div_id) = g.val(div_out).producer else {
                continue;
            };
            if g.op(div_id).dead || g.op(div_id).inputs.len() != 2 {
                continue;
            }
            let x_vid = if g.op(div_id).op_type == "Div"
                && is_scalar_near(g, g.op(div_id).inputs[1], std::f32::consts::SQRT_2, 1e-3)
            {
                g.op(div_id).inputs[0]
            } else if g.op(div_id).op_type == "Mul" {
                let d_ins = &g.op(div_id).inputs;
                if is_scalar_near(g, d_ins[1], std::f32::consts::FRAC_1_SQRT_2, 1e-3) {
                    d_ins[0]
                } else if is_scalar_near(g, d_ins[0], std::f32::consts::FRAC_1_SQRT_2, 1e-3) {
                    d_ins[1]
                } else {
                    continue;
                }
            } else {
                continue;
            };
            if g.single_user(div_out) != Some(oid) {
                continue;
            }
            let erf_out = g.op(oid).outputs[0];
            let Some(add_id) = g.single_user(erf_out) else {
                continue;
            };
            if g.op(add_id).op_type != "Add" || g.op(add_id).inputs.len() != 2 {
                continue;
            }
            let add_ins = &g.op(add_id).inputs;
            let add_other = if add_ins[0] == erf_out { add_ins[1] } else { add_ins[0] };
            if !is_scalar_near(g, add_other, 1.0, 1e-4) {
                continue;
            }
            let add_out = g.op(add_id).outputs[0];
            let Some(m1_id) = g.single_user(add_out) else {
                continue;
            };
            if g.op(m1_id).op_type != "Mul" || g.op(m1_id).inputs.len() != 2 {
                continue;
            }
            let m1_ins = g.op(m1_id).inputs.clone();
            let m1_other = if m1_ins[0] == add_out { m1_ins[1] } else { m1_ins[0] };

            // Case (a): m1_other is Mul(x, 0.5)
            if let Some(half_id) = g.val(m1_other).producer {
                if !g.op(half_id).dead
                    && g.op(half_id).op_type == "Mul"
                    && g.op(half_id).inputs.len() == 2
                    && g.single_user(m1_other) == Some(m1_id)
                {
                    let h_ins = &g.op(half_id).inputs;
                    let is_half_x = (h_ins[0] == x_vid && is_scalar_near(g, h_ins[1], 0.5, 1e-4))
                        || (h_ins[1] == x_vid && is_scalar_near(g, h_ins[0], 0.5, 1e-4));
                    if is_half_x {
                        g.fuse_to_function(
                            m1_id,
                            &[div_id, oid, add_id, half_id, m1_id],
                            "Gelu",
                            vec![x_vid],
                            vec![],
                            &[],
                        );
                        changed = true;
                        continue;
                    }
                }
            }
            // Case (b): m1_other is scalar 0.5, followed by Mul(x, m1_out)
            if is_scalar_near(g, m1_other, 0.5, 1e-4) {
                let m1_out = g.op(m1_id).outputs[0];
                if let Some(m2_id) = g.single_user(m1_out) {
                    if g.op(m2_id).op_type == "Mul" && g.op(m2_id).inputs.len() == 2 {
                        let m2_ins = &g.op(m2_id).inputs;
                        if (m2_ins[0] == x_vid && m2_ins[1] == m1_out)
                            || (m2_ins[1] == x_vid && m2_ins[0] == m1_out)
                        {
                            g.fuse_to_function(
                                m2_id,
                                &[div_id, oid, add_id, m1_id, m2_id],
                                "Gelu",
                                vec![x_vid],
                                vec![],
                                &[],
                            );
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            // Case (c): Mul(x, Add(Erf(Div(x, sqrt(2))), 1.0)) = 2 * GELU(x).
            //   (c1) Followed by Mul(..., 0.5) -> Gelu(x).
            //   (c2) Followed directly by Conv/Gemm (onnxsim folded `* 0.5` into W):
            //        rescale W *= 2.0 and rewrite Mul -> Gelu(x).
            if m1_other == x_vid {
                let m1_out = g.op(m1_id).outputs[0];
                if let Some(m2_id) = g.single_user(m1_out) {
                    let m2_type = g.op(m2_id).op_type.clone();
                    let m2_ins = g.op(m2_id).inputs.clone();
                    if m2_type == "Mul" && m2_ins.len() == 2 {
                        let m2_other = if m2_ins[0] == m1_out { m2_ins[1] } else { m2_ins[0] };
                        if is_scalar_near(g, m2_other, 0.5, 1e-4) {
                            g.fuse_to_function(
                                m2_id,
                                &[div_id, oid, add_id, m1_id, m2_id],
                                "Gelu",
                                vec![x_vid],
                                vec![],
                                &[],
                            );
                            changed = true;
                            continue;
                        }
                    } else if (m2_type == "Conv" || m2_type == "Gemm")
                        && m2_ins.len() >= 2
                        && m2_ins[0] == m1_out
                    {
                        if let Some((w_dims, mut w_vals)) = g.const_f32(m2_ins[1]) {
                            for v in &mut w_vals {
                                *v *= 2.0;
                            }
                            let w_prefix = format!("{}_gelu2x", g.val(m2_ins[1]).name);
                            let new_w = g.add_const_f32(&w_prefix, w_dims, &w_vals);
                            g.op_mut(m2_id).inputs[1] = new_w;
                            // `m1_id` computes `2 * GELU(x)` before weight rescaling; append `* 0.5`
                            // to the recorded `FunctionProto` body so `Gelu(x)` computes `1 * GELU(x)`.
                            let m1_outs = g.op(m1_id).outputs.clone();
                            let mut func = g.build_function_proto(
                                "Gelu",
                                &[div_id, oid, add_id, m1_id],
                                &[x_vid],
                                &m1_outs,
                                &[],
                                &[],
                            );
                            if let Some(last) = func.node.last_mut() {
                                if let Some(o0) = last.output.first_mut() {
                                    *o0 = "v_pre_half".to_string();
                                }
                            }
                            func.node.push(proto::NodeProto {
                                op_type: Some("Constant".to_string()),
                                output: vec!["c_half".to_string()],
                                attribute: vec![proto::AttributeProto {
                                    name: Some("value".to_string()),
                                    t: Some(proto::TensorProto {
                                        data_type: Some(1), // FLOAT
                                        float_data: vec![0.5],
                                        ..Default::default()
                                    }),
                                    r#type: Some(4), // TENSOR
                                    ..Default::default()
                                }],
                                ..Default::default()
                            });
                            func.node.push(proto::NodeProto {
                                op_type: Some("Mul".to_string()),
                                input: vec!["v_pre_half".to_string(), "c_half".to_string()],
                                output: vec!["out_0".to_string()],
                                ..Default::default()
                            });
                            g.register_function(func);
                            let op = g.op_mut(m1_id);
                            op.op_type = "Gelu".to_string();
                            op.domain.clear();
                            op.inputs = vec![x_vid];
                            op.attrs.clear();
                            for dead_id in [div_id, oid, add_id] {
                                g.erase_op(dead_id);
                            }
                            changed = true;
                            continue;
                        }
                    }
                }
            }
        }

        // 2b. Fuse QuickGELU: Mul(x, Sigmoid(Mul(x, 1.702))) -> QuickGelu(x)
        //     (used by OpenAI CLIP / ViT models; maps to a single hardware DPU LUT epilogue).
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "Sigmoid" || g.op(oid).inputs.len() != 1 {
                continue;
            }
            let sig_in = g.op(oid).inputs[0];
            let sig_out = g.op(oid).outputs[0];
            let Some(m1_id) = g.val(sig_in).producer else { continue };
            if g.op(m1_id).dead
                || g.op(m1_id).op_type != "Mul"
                || g.op(m1_id).inputs.len() != 2
                || g.single_user(sig_in) != Some(oid)
            {
                continue;
            }
            let m1_ins = &g.op(m1_id).inputs;
            let x_vid = if is_scalar_near(g, m1_ins[1], 1.702, 1e-3) {
                m1_ins[0]
            } else if is_scalar_near(g, m1_ins[0], 1.702, 1e-3) {
                m1_ins[1]
            } else {
                continue;
            };
            let Some(m2_id) = g.single_user(sig_out) else { continue };
            if g.op(m2_id).dead || g.op(m2_id).op_type != "Mul" || g.op(m2_id).inputs.len() != 2 {
                continue;
            }
            let m2_ins = &g.op(m2_id).inputs;
            if (m2_ins[0] == x_vid && m2_ins[1] == sig_out)
                || (m2_ins[1] == x_vid && m2_ins[0] == sig_out)
            {
                g.fuse_to_function(
                    m2_id,
                    &[m1_id, oid, m2_id],
                    "QuickGelu",
                    vec![x_vid],
                    vec![],
                    &[],
                );
                changed = true;
            }
        }

        // 3. Fuse standard LayerNormalization (axis = -1):
        //    mean = ReduceMean(x, axis=-1)
        //    xc   = Sub(x, mean)
        //    sq   = Pow(xc, 2.0) | Mul(xc, xc)
        //    var  = ReduceMean(sq, axis=-1)
        //    ve   = Add(var, eps)
        //    std  = Sqrt(ve)
        //    norm = Div(xc, std)
        //    y    = Add(Mul(norm, gamma), beta)   (beta optional)
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "ReduceMean" {
                continue;
            }
            let Some(axis) = is_single_last_axis(g, oid) else {
                continue;
            };
            let x_vid = g.op(oid).inputs[0];
            let mean_vid = g.op(oid).outputs[0];
            let Some(sub_id) = g.single_user(mean_vid) else {
                continue;
            };
            if g.op(sub_id).op_type != "Sub"
                || g.op(sub_id).inputs.len() != 2
                || g.op(sub_id).inputs[0] != x_vid
                || g.op(sub_id).inputs[1] != mean_vid
            {
                continue;
            }
            let xc_vid = g.op(sub_id).outputs[0];
            if g.is_graph_output(xc_vid) {
                continue;
            }
            let xc_users: Vec<OpId> = g
                .val(xc_vid)
                .users
                .iter()
                .copied()
                .filter(|&u| !g.op(u).dead)
                .collect();
            if xc_users.len() != 2 {
                continue;
            }
            let (mut sq_id_opt, mut div_id_opt) = (None, None);
            for &u in &xc_users {
                let op = g.op(u);
                if op.op_type == "Pow"
                    && op.inputs.len() == 2
                    && op.inputs[0] == xc_vid
                    && is_scalar_near(g, op.inputs[1], 2.0, 1e-4)
                {
                    sq_id_opt = Some(u);
                } else if op.op_type == "Mul"
                    && op.inputs.len() == 2
                    && op.inputs[0] == xc_vid
                    && op.inputs[1] == xc_vid
                {
                    sq_id_opt = Some(u);
                } else if op.op_type == "Div" && op.inputs.len() == 2 && op.inputs[0] == xc_vid {
                    div_id_opt = Some(u);
                }
            }
            let (Some(sq_id), Some(div_id)) = (sq_id_opt, div_id_opt) else {
                continue;
            };
            let sq_vid = g.op(sq_id).outputs[0];
            let Some(var_id) = g.single_user(sq_vid) else {
                continue;
            };
            if g.op(var_id).op_type != "ReduceMean" || is_single_last_axis(g, var_id) != Some(axis) {
                continue;
            }
            let var_vid = g.op(var_id).outputs[0];
            let Some(ve_id) = g.single_user(var_vid) else {
                continue;
            };
            if g.op(ve_id).op_type != "Add" || g.op(ve_id).inputs.len() != 2 {
                continue;
            }
            let ve_ins = &g.op(ve_id).inputs;
            let eps_vid = if ve_ins[0] == var_vid { ve_ins[1] } else { ve_ins[0] };
            let Some(eps) = scalar_val(g, eps_vid) else {
                continue;
            };
            let ve_vid = g.op(ve_id).outputs[0];
            let Some(sqrt_id) = g.single_user(ve_vid) else {
                continue;
            };
            if g.op(sqrt_id).op_type != "Sqrt" {
                continue;
            }
            let std_vid = g.op(sqrt_id).outputs[0];
            if g.single_user(std_vid) != Some(div_id) || g.op(div_id).inputs[1] != std_vid {
                continue;
            }
            let norm_vid = g.op(div_id).outputs[0];
            let Some(mul_id) = g.single_user(norm_vid) else {
                continue;
            };
            if g.op(mul_id).op_type != "Mul" || g.op(mul_id).inputs.len() != 2 {
                continue;
            }
            let mul_ins = &g.op(mul_id).inputs;
            let gamma_vid = if mul_ins[0] == norm_vid { mul_ins[1] } else { mul_ins[0] };
            let Some((g_dims, _)) = g.const_f32(gamma_vid) else {
                continue;
            };
            if g_dims.len() != 1 {
                continue;
            }
            let mul_out = g.op(mul_id).outputs[0];
            let mut target_id = mul_id;
            let mut beta_vid_opt: Option<ValueId> = None;
            let mut extra_dead: Option<OpId> = None;
            if let Some(add_id) = g.single_user(mul_out) {
                if g.op(add_id).op_type == "Add" && g.op(add_id).inputs.len() == 2 {
                    let a_ins = &g.op(add_id).inputs;
                    let b_cand = if a_ins[0] == mul_out { a_ins[1] } else { a_ins[0] };
                    if let Some((b_dims, _)) = g.const_f32(b_cand) {
                        if b_dims == g_dims {
                            beta_vid_opt = Some(b_cand);
                            extra_dead = Some(mul_id);
                            target_id = add_id;
                        }
                    }
                }
            }

            let mut body_ops = vec![oid, sub_id, sq_id, var_id, ve_id, sqrt_id, div_id, mul_id];
            if target_id != mul_id {
                body_ops.push(target_id);
            }
            let ln_inputs = if let Some(b_vid) = beta_vid_opt {
                vec![x_vid, gamma_vid, b_vid]
            } else {
                vec![x_vid, gamma_vid]
            };
            let ln_attrs = vec![
                proto::AttributeProto {
                    name: Some("axis".to_string()),
                    i: Some(axis),
                    r#type: Some(2), // INT
                    ..Default::default()
                },
                proto::AttributeProto {
                    name: Some("epsilon".to_string()),
                    f: Some(eps),
                    r#type: Some(1), // FLOAT
                    ..Default::default()
                },
            ];
            g.fuse_to_function(
                target_id,
                &body_ops,
                "LayerNormalization",
                ln_inputs,
                ln_attrs,
                &[(eps_vid, "epsilon")],
            );
            let _ = extra_dead;
            changed = true;
        }

        // 4. Fuse ReduceL2(x, axes=[-1|1]) -> Div(x, norm) into standard ONNX LpNormalization(p=2).
        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "ReduceL2" || g.op(oid).inputs.is_empty() {
                continue;
            }
            let axes = if g.op(oid).inputs.len() >= 2 && !g.op(oid).inputs[1].is_none() {
                g.const_i64(g.op(oid).inputs[1]).map(|(_, v)| v)
            } else {
                g.attr_ints(oid, "axes")
            };
            let Some(axes) = axes else { continue };
            if axes != [-1] && axes != [1] {
                continue;
            }
            let x_vid = g.op(oid).inputs[0];
            let norm_vid = g.op(oid).outputs[0];
            let Some(div_id) = g.single_user(norm_vid) else {
                continue;
            };
            if g.op(div_id).op_type != "Div"
                || g.op(div_id).inputs.len() != 2
                || g.op(div_id).inputs[0] != x_vid
                || g.op(div_id).inputs[1] != norm_vid
            {
                continue;
            }
            let div_op = g.op_mut(div_id);
            div_op.op_type = "LpNormalization".to_string();
            div_op.inputs = vec![x_vid];
            div_op.attrs = vec![
                proto::AttributeProto {
                    name: Some("axis".to_string()),
                    i: Some(axes[0]),
                    r#type: Some(2), // INT
                    ..Default::default()
                },
                proto::AttributeProto {
                    name: Some("p".to_string()),
                    i: Some(2),
                    r#type: Some(2), // INT
                    ..Default::default()
                },
            ];
            g.erase_op(oid);
            changed = true;
        }

        changed
    }
}
