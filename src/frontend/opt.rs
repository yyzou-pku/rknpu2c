//! Pre-quantization FP32 ONNX graph optimization pipeline (`OnnxPassManager` over `OnnxGraph`).
//!
//! Runs modular, mathematically exact FP32 rewrites before calibration/quantization:
//! 1. `CleanupPass`: Identity/Dropout elimination, Constant->Initializer, +/-inf clamping,
//!    opset-9 Upsample/Slice upgrade, dead-code elimination.
//! 2. `ConvAffineFoldPass`: Conv+BN, Conv/ConvTranspose+Add(bias), Conv+Mul/Div(const).
//! 3. `PadFusionPass`: Absorb constant-zero 4D `Pad` into downstream `Conv`/`MaxPool` pads.
//! 4. `LayoutSimplifyPass`: Cancel/compose adjacent `Transpose`s, collapse `Reshape->Reshape`,
//!    and prune dead ops.

use crate::frontend::onnx::proto;
use crate::frontend::onnx_ir::{OnnxGraph, ValueId};
use anyhow::{anyhow, Result};
use std::collections::HashSet;

pub trait OnnxPass {
    fn name(&self) -> &'static str;
    fn run(&self, graph: &mut OnnxGraph) -> bool;
}

pub struct OnnxPassManager {
    passes: Vec<Box<dyn OnnxPass>>,
    max_rounds: usize,
}

impl OnnxPassManager {
    pub fn new() -> Self {
        Self {
            passes: Vec::new(),
            max_rounds: 6,
        }
    }

    pub fn add<P: OnnxPass + 'static>(&mut self, pass: P) {
        self.passes.push(Box::new(pass));
    }

    pub fn run(&self, graph: &mut OnnxGraph) -> bool {
        let mut any_changed = false;
        for _ in 0..self.max_rounds {
            let mut round_changed = false;
            for p in &self.passes {
                if p.run(graph) {
                    graph.rebuild_use_def();
                    round_changed = true;
                    any_changed = true;
                }
            }
            if !round_changed {
                break;
            }
        }
        any_changed
    }
}

// ---------------------------------------------------------------------------
// Pass 1: CleanupPass (Identity/Dropout, Constant->Init, +/-inf clamp, legacy Upsample)
// ---------------------------------------------------------------------------
fn constant_op_to_proto(op: &crate::frontend::onnx_ir::OnnxOp, out_name: String) -> Option<proto::TensorProto> {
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

        // 1. Clamp +/-inf in FP32 initializers to +/-10000.0 (matches RKNPU cleanup, prevents
        //    FP16/INT8 calibration overflow in attention masks).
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

// ---------------------------------------------------------------------------
// Pass 2: ConvAffineFoldPass (Conv+BN, Conv/ConvTranspose+Add, Conv+Mul/Div)
// ---------------------------------------------------------------------------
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
                if let (Some((_, b_arr)), Some((w_dims, _))) =
                    (g.const_f32(other), g.const_f32(conv_ins[1]))
                {
                    let oc = if op_type == "ConvTranspose" && w_dims.len() >= 2 {
                        w_dims[1] as usize
                    } else {
                        w_dims[0] as usize
                    };
                    if oc > 0 && (b_arr.len() == oc || b_arr.len() == 1) {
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

            // Pattern 3: Conv + Mul(const) or Conv + Div(const)
            if op_type == "Conv" && (u_type == "Mul" || u_type == "Div") && g.op(u_id).inputs.len() == 2 {
                let u_ins = g.op(u_id).inputs.clone();
                let other = if u_type == "Div" {
                    if u_ins[0] != out_vid {
                        continue;
                    }
                    u_ins[1]
                } else if u_ins[0] == out_vid {
                    u_ins[1]
                } else {
                    u_ins[0]
                };
                let conv_ins = g.op(oid).inputs.clone();
                if let (Some((_, c_arr)), Some((w_dims, mut w_new))) =
                    (g.const_f32(other), g.const_f32(conv_ins[1]))
                {
                    let oc = w_dims[0] as usize;
                    if oc > 0 && (c_arr.len() == 1 || c_arr.len() == oc) {
                        let scales: Vec<f32> = (0..oc)
                            .map(|c| {
                                let v = if c_arr.len() == 1 { c_arr[0] } else { c_arr[c] };
                                if u_type == "Div" { 1.0 / v } else { v }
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
                            let mul_out = g.op(u_id).outputs[0];

                            let conv_op = g.op_mut(oid);
                            conv_op.inputs[1] = new_w;
                            if let Some(nb) = new_b_opt {
                                conv_op.inputs[2] = nb;
                            }
                            conv_op.outputs[0] = mul_out;
                            g.erase_op(u_id);
                            changed = true;
                            continue;
                        }
                    }
                }
            }
        }

        changed
    }
}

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

// ---------------------------------------------------------------------------
// Pass 4: LayoutSimplifyPass (Transpose cancel/compose, Reshape->Reshape, DCE)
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

// ---------------------------------------------------------------------------
// Pass 5: StandaloneBnLowerPass (remaining standalone BN -> 1x1 DWConv)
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

/// Top-level pre-quantization ONNX optimization pipeline over `ModelProto`.
pub fn optimize_float_model(
    model: &mut proto::ModelProto,
    override_shape: Option<&[usize]>,
) -> Result<()> {
    let has_upsample = model
        .graph
        .as_ref()
        .map(|g| g.node.iter().any(|n| n.op_type() == "Upsample"))
        .unwrap_or(false);
    if has_upsample {
        for op in &mut model.opset_import {
            let dom = op.domain();
            if (dom.is_empty() || dom == "ai.onnx") && op.version() < 11 {
                op.version = Some(11);
            }
        }
    }

    let gp = model
        .graph
        .as_mut()
        .ok_or_else(|| anyhow!("ONNX model has no graph"))?;

    let mut og = OnnxGraph::from_graph_proto(gp);

    if let Some(shape) = override_shape {
        if let Some(&in0) = og.inputs.first() {
            let name = og.val(in0).name.clone();
            og.values[in0.0].value_info =
                Some(crate::frontend::quantize::make_value_info(name, shape, 1));
        }
        // Clear stale dynamic shapes so static shape inference runs cleanly.
        for v in og.values.iter_mut().skip(1) {
            if !og.inputs.contains(&v.id) {
                v.value_info = None;
            }
        }
    }

    let mut pm = OnnxPassManager::new();
    pm.add(CleanupPass {
        upgrade_opset9_slice: has_upsample,
    });
    pm.add(ConvAffineFoldPass);
    pm.add(PadFusionPass);
    pm.add(LayoutSimplifyPass);
    pm.run(&mut og);

    // Lower any remaining standalone BatchNormalization after Conv+BN folding has converged.
    if StandaloneBnLowerPass.run(&mut og) {
        og.rebuild_use_def();
    }

    *gp = og.to_graph_proto();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pad_fusion_and_transpose_cancellation() {
        let mut gp = proto::GraphProto {
            name: Some("opt_test".to_string()),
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
        gp.initializer.push(proto::TensorProto {
            name: Some("pads".to_string()),
            dims: vec![8],
            data_type: Some(7),
            int64_data: vec![0, 0, 1, 2, 0, 0, 1, 2],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w".to_string()),
            dims: vec![4, 3, 3, 3],
            data_type: Some(1),
            float_data: vec![1.0; 4 * 3 * 3 * 3],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("pad0".to_string()),
            op_type: Some("Pad".to_string()),
            input: vec!["x".to_string(), "pads".to_string()],
            output: vec!["x_pad".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("conv0".to_string()),
            op_type: Some("Conv".to_string()),
            input: vec!["x_pad".to_string(), "w".to_string()],
            output: vec!["c0".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("pads".to_string()),
                r#type: Some(7),
                ints: vec![1, 1, 1, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("tp1".to_string()),
            op_type: Some("Transpose".to_string()),
            input: vec!["c0".to_string()],
            output: vec!["t1".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 2, 3, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("tp2".to_string()),
            op_type: Some("Transpose".to_string()),
            input: vec!["t1".to_string()],
            output: vec!["y".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 3, 1, 2],
                ..Default::default()
            }],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        assert_eq!(g.node.len(), 1);
        assert_eq!(g.node[0].op_type(), "Conv");
        assert_eq!(g.node[0].input[0], "x");
        let pads = g.node[0]
            .attribute
            .iter()
            .find(|a| a.name() == "pads")
            .unwrap()
            .ints
            .clone();
        assert_eq!(pads, vec![2, 3, 2, 3]);
    }
}
