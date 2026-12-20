// SPDX-License-Identifier: AGPL-3.0-only
//! Pad fusion pass: absorb constant-zero 4D `Pad` into downstream `Conv` / `-inf Pad` into `MaxPool`.

use crate::ir::onnx::OnnxGraph;
use super::OnnxPass;

// ---------------------------------------------------------------------------
// Pass 3: PadFusionPass (constant-zero 4D Pad -> Conv / MaxPool pads)
// ---------------------------------------------------------------------------
pub struct PadFusionPass;

impl OnnxPass for PadFusionPass {
    fn name(&self) -> &'static str {
        "PadFusion"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).op_type != "Pad" {
                continue;
            }
            let mode = g.attr_s(oid, "mode").unwrap_or_else(|| "constant".to_string());
            if mode != "constant" {
                continue;
            }
            // Extract pads (opset >= 11 input[1] or opset < 11 attr "pads")
            let pads = if g.op(oid).inputs.len() >= 2 && !g.op(oid).inputs[1].is_none() {
                match g.const_i64(g.op(oid).inputs[1]) {
                    Some((_, v)) => v,
                    None => continue,
                }
            } else {
                match g.attr_ints(oid, "pads") {
                    Some(v) => v,
                    None => continue,
                }
            };
            // Must be 4D spatial-only non-negative padding: [0, 0, pt, pl, 0, 0, pb, pr]
            if pads.len() != 8
                || pads[0] != 0
                || pads[1] != 0
                || pads[4] != 0
                || pads[5] != 0
                || pads[2] < 0
                || pads[3] < 0
                || pads[6] < 0
                || pads[7] < 0
            {
                continue;
            }
            // Check constant_value == 0.0 (default is 0.0)
            let const_val = if g.op(oid).inputs.len() >= 3 && !g.op(oid).inputs[2].is_none() {
                match g.const_f32(g.op(oid).inputs[2]) {
                    Some((_, v)) if v.len() == 1 => v[0],
                    _ => continue,
                }
            } else {
                g.attr_f(oid, "value").unwrap_or(0.0)
            };

            let Some(&pad_out) = g.op(oid).outputs.first() else {
                continue;
            };
            let Some(u_id) = g.single_user(pad_out) else {
                continue;
            };
            let u_type = g.op(u_id).op_type.as_str();
            if u_type != "Conv" && u_type != "MaxPool" {
                continue;
            }
            // For MaxPool, constant_value must be -inf (or 0.0 only if non-negative); only fuse
            // zero-pad into Conv cleanly (MaxPool pads with -inf in ONNX, not 0.0!).
            if u_type == "Conv" && const_val != 0.0 {
                continue;
            }
            if u_type == "MaxPool" && !(const_val.is_infinite() && const_val.is_sign_negative()) {
                continue;
            }
            if let Some(ap) = g.attr_s(u_id, "auto_pad") {
                if ap != "NOTSET" && !ap.is_empty() {
                    continue;
                }
            }
            let cur_pads = g.attr_ints(u_id, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
            if cur_pads.len() != 4 {
                continue;
            }
            let new_pads = vec![
                cur_pads[0] + pads[2],
                cur_pads[1] + pads[3],
                cur_pads[2] + pads[6],
                cur_pads[3] + pads[7],
            ];
            let pad_in = g.op(oid).inputs[0];
            g.set_attr_ints(u_id, "pads", new_pads);
            g.op_mut(u_id).inputs[0] = pad_in;
            g.erase_op(oid);
            changed = true;
        }

        changed
    }
}

