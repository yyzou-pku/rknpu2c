// SPDX-License-Identifier: AGPL-3.0-only
//! Cleanup pass: Identity/Dropout removal, Constant->Initializer, +/-inf clamping, opset-9 upgrade.

use crate::frontend::onnx::proto;
use crate::ir::onnx::OnnxGraph;
use super::OnnxPass;

// ---------------------------------------------------------------------------
// Pass 1: CleanupPass (Identity/Dropout, Constant->Init, +/-inf clamp, legacy Upsample)
// ---------------------------------------------------------------------------
fn constant_op_to_proto(op: &crate::ir::onnx::OnnxOp, out_name: String) -> Option<proto::TensorProto> {
    for a in &op.attrs {
        match a.name() {
            "value" => {
                if let Some(mut t) = a.t.clone() {
                    t.name = Some(out_name);
                    return Some(t);
                }
            }
            "value_float" => {
                return Some(proto::TensorProto {
                    dims: vec![],
                    data_type: Some(1),
                    name: Some(out_name),
                    raw_data: Some(a.f().to_le_bytes().to_vec()),
                    ..Default::default()
                });
            }
            "value_floats" => {
                let mut raw = Vec::with_capacity(a.floats.len() * 4);
                for &v in &a.floats {
                    raw.extend_from_slice(&v.to_le_bytes());
                }
                return Some(proto::TensorProto {
                    dims: vec![a.floats.len() as i64],
                    data_type: Some(1),
                    name: Some(out_name),
                    raw_data: Some(raw),
                    ..Default::default()
                });
            }
            "value_int" => {
                return Some(proto::TensorProto {
                    dims: vec![],
                    data_type: Some(7),
                    name: Some(out_name),
                    int64_data: vec![a.i()],
                    ..Default::default()
                });
            }
            "value_ints" => {
                return Some(proto::TensorProto {
                    dims: vec![a.ints.len() as i64],
                    data_type: Some(7),
                    name: Some(out_name),
                    int64_data: a.ints.clone(),
                    ..Default::default()
                });
            }
            _ => {}
        }
    }
    None
}

pub struct CleanupPass {
    pub upgrade_opset9_slice: bool,
}

impl OnnxPass for CleanupPass {
    fn name(&self) -> &'static str {
        "Cleanup"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        // 1. Clamp +/-inf in FP32 initializers to +/-10000.0 (prevents FP16/INT8 calibration
        //    overflow in attention masks).
        for v in g.values.iter_mut().skip(1) {
            if let Some(tp) = v.constant.as_mut() {
                if tp.data_type() == 1 {
                    if !tp.float_data.is_empty() {
                        let mut mod_any = false;
                        for x in &mut tp.float_data {
                            if x.is_infinite() {
                                *x = if x.is_sign_positive() { 10000.0 } else { -10000.0 };
                                mod_any = true;
                            }
                        }
                        if mod_any {
                            changed = true;
                        }
                    } else if let Some(raw) = tp.raw_data.as_mut() {
                        if raw.len() % 4 == 0 {
                            let mut mod_any = false;
                            for ch in raw.chunks_exact_mut(4) {
                                let x = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                                if x.is_infinite() {
                                    let c: f32 = if x.is_sign_positive() { 10000.0 } else { -10000.0 };
                                    ch.copy_from_slice(&c.to_le_bytes());
                                    mod_any = true;
                                }
                            }
                            if mod_any {
                                changed = true;
                            }
                        }
                    }
                }
            }
        }

        // 2. Strip Identity / inference Dropout, fold Constant -> initializer, upgrade Upsample.
        for oid in g.live_op_ids() {
            let op_type = g.op(oid).op_type.clone();
            match op_type.as_str() {
                "Identity" | "Dropout" => {
                    let ins = g.op(oid).inputs.clone();
                    let outs = g.op(oid).outputs.clone();
                    if !ins.is_empty() && !outs.is_empty() && !ins[0].is_none() {
                        // Only strip Dropout if its optional mask output (outs[1]) is unused.
                        let mask_unused = outs.len() <= 1
                            || outs[1].is_none()
                            || (g.val(outs[1]).users.is_empty() && !g.is_graph_output(outs[1]));
                        if mask_unused {
                            g.replace_all_uses(outs[0], ins[0]);
                            g.erase_op(oid);
                            changed = true;
                        }
                    }
                }
                "Constant" => {
                    let outs = g.op(oid).outputs.clone();
                    if let Some(&out_vid) = outs.first() {
                        let out_name = g.val(out_vid).name.clone();
                        if let Some(tp) = constant_op_to_proto(g.op(oid), out_name) {
                            g.values[out_vid.0].constant = Some(tp);
                            g.erase_op(oid);
                            changed = true;
                        }
                    }
                }
                "Upsample" if g.op(oid).inputs.len() == 2 => {
                    let x_in = g.op(oid).inputs[0];
                    let sc_in = g.op(oid).inputs[1];
                    let roi = g.add_const_f32("upsample_roi", vec![0], &[]);
                    let op = g.op_mut(oid);
                    op.op_type = "Resize".to_string();
                    op.inputs = vec![x_in, roi, sc_in];
                    changed = true;
                }
                "Slice" if self.upgrade_opset9_slice && g.op(oid).inputs.len() == 1 => {
                    let starts = g.attr_ints(oid, "starts").unwrap_or_default();
                    let ends = g.attr_ints(oid, "ends").unwrap_or_default();
                    let axes = g.attr_ints(oid, "axes").unwrap_or_default();
                    let s_id = g.add_const_i64("slice_starts", vec![starts.len() as i64], &starts);
                    let e_id = g.add_const_i64("slice_ends", vec![ends.len() as i64], &ends);
                    let a_id = if !axes.is_empty() {
                        Some(g.add_const_i64("slice_axes", vec![axes.len() as i64], &axes))
                    } else {
                        None
                    };
                    let op = g.op_mut(oid);
                    op.inputs.push(s_id);
                    op.inputs.push(e_id);
                    if let Some(a) = a_id {
                        op.inputs.push(a);
                    }
                    op.attrs.clear();
                    changed = true;
                }
                _ => {}
            }
        }

        changed
    }
}

