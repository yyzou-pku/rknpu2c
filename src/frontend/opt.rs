//! Pre-quantization FP32 ONNX graph optimization pipeline (`OnnxPassManager` over `OnnxGraph`).
//!
//! Runs modular, mathematically exact FP32 rewrites before calibration/quantization:
//! 1. `CleanupPass`: Identity/Dropout elimination, Constant->Initializer, +/-inf clamping,
//!    opset-9 Upsample/Slice upgrade.
//! 2. `ConstantFoldPass`: General compile-time constant folding (`Shape`, `Cast`, `Reshape`,
//!    `Squeeze`/`Unsqueeze`, `Concat`, `Gather`, `Slice`, `Transpose`, unary/binary arithmetic).
//! 3. `ConvAffineFoldPass`: Conv+BN, Conv/ConvTranspose+Add(bias), Conv+Mul/Div(const),
//!    including scalar scaling across single-use `Reshape`/`Transpose` and static `MatMul`.
//! 4. `ElemwiseSimplifyPass`: Algebraic identities (`+0`, `*1`, nop `Pad`, 1-in `Concat`),
//!    `Concat->Concat`, `Relu`/`Clip` collapse, consecutive scalar `Mul`/`Add`, parallel `Conv` merge.
//! 5. `PadFusionPass`: Absorb constant-zero 4D `Pad` into downstream `Conv`/`MaxPool` pads.
//! 6. `TransposeMeshPass`: Push `Transpose` across layout-invariant chains to cancel/compose
//!    with downstream `Transpose`, and factor identical `Transpose`s out of `Concat`.
//! 7. `LayoutSimplifyPass`: Cancel/compose adjacent `Transpose`s, collapse `Reshape->Reshape`,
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
// Pass 1.5: ConstantFoldPass (general compile-time constant subgraph folding)
// ---------------------------------------------------------------------------
const MAX_FOLD_ELEMS: usize = 65_536;

fn resolve_reshape_dims(in_numel: usize, in_dims: &[i64], target: &[i64]) -> Option<Vec<i64>> {
    let mut out = Vec::with_capacity(target.len());
    let mut neg_idx: Option<usize> = None;
    let mut known_prod: usize = 1;
    for (i, &d) in target.iter().enumerate() {
        if d == -1 {
            if neg_idx.is_some() {
                return None;
            }
            neg_idx = Some(i);
            out.push(1);
        } else if d == 0 {
            let copied = *in_dims.get(i)?;
            if copied <= 0 {
                return None;
            }
            known_prod = known_prod.checked_mul(copied as usize)?;
            out.push(copied);
        } else if d > 0 {
            known_prod = known_prod.checked_mul(d as usize)?;
            out.push(d);
        } else {
            return None;
        }
    }
    if let Some(ni) = neg_idx {
        if known_prod == 0 || in_numel % known_prod != 0 {
            return None;
        }
        out[ni] = (in_numel / known_prod) as i64;
    } else if known_prod != in_numel {
        return None;
    }
    Some(out)
}

fn transpose_nd<T: Copy>(data: &[T], dims: &[i64], perm: &[i64]) -> Option<(Vec<i64>, Vec<T>)> {
    let rank = dims.len();
    if perm.len() != rank || data.len() > MAX_FOLD_ELEMS {
        return None;
    }
    let mut seen = vec![false; rank];
    let mut out_dims = Vec::with_capacity(rank);
    for &p in perm {
        if p < 0 || (p as usize) >= rank || seen[p as usize] {
            return None;
        }
        seen[p as usize] = true;
        out_dims.push(dims[p as usize]);
    }
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1].checked_mul(dims[i + 1].max(0) as usize)?;
    }
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        out_strides[i] = out_strides[i + 1].checked_mul(out_dims[i + 1].max(0) as usize)?;
    }
    let numel = data.len();
    let mut out = Vec::with_capacity(numel);
    for oi in 0..numel {
        let mut rem = oi;
        let mut ii = 0usize;
        for d in 0..rank {
            let coord = rem / out_strides[d];
            rem %= out_strides[d];
            ii += coord * in_strides[perm[d] as usize];
        }
        out.push(data[ii]);
    }
    Some((out_dims, out))
}

fn broadcast_bin_f32(
    da: &[i64],
    a: &[f32],
    db: &[i64],
    b: &[f32],
    f: impl Fn(f32, f32) -> f32,
) -> Option<(Vec<i64>, Vec<f32>)> {
    let (out_dims, out): (Vec<i64>, Vec<f32>) = if da == db && a.len() == b.len() {
        (da.to_vec(), a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect())
    } else if b.len() == 1 {
        (da.to_vec(), a.iter().map(|&x| f(x, b[0])).collect())
    } else if a.len() == 1 {
        (db.to_vec(), b.iter().map(|&y| f(a[0], y)).collect())
    } else {
        return None;
    };
    if out.len() <= MAX_FOLD_ELEMS && out.iter().all(|v| v.is_finite()) {
        Some((out_dims, out))
    } else {
        None
    }
}

fn broadcast_bin_i64(
    da: &[i64],
    a: &[i64],
    db: &[i64],
    b: &[i64],
    f: impl Fn(i64, i64) -> Option<i64>,
) -> Option<(Vec<i64>, Vec<i64>)> {
    let (out_dims, out): (Vec<i64>, Option<Vec<i64>>) = if da == db && a.len() == b.len() {
        (da.to_vec(), a.iter().zip(b).map(|(&x, &y)| f(x, y)).collect())
    } else if b.len() == 1 {
        (da.to_vec(), a.iter().map(|&x| f(x, b[0])).collect())
    } else if a.len() == 1 {
        (db.to_vec(), b.iter().map(|&y| f(a[0], y)).collect())
    } else {
        return None;
    };
    let out = out?;
    if out.len() <= MAX_FOLD_ELEMS {
        Some((out_dims, out))
    } else {
        None
    }
}

pub struct ConstantFoldPass;

impl OnnxPass for ConstantFoldPass {
    fn name(&self) -> &'static str {
        "ConstantFold"
    }

    fn run(&self, g: &mut OnnxGraph) -> bool {
        let mut changed = false;

        for oid in g.live_op_ids() {
            if g.op(oid).dead || g.op(oid).outputs.len() != 1 {
                continue;
            }
            let out_vid = g.op(oid).outputs[0];
            if out_vid.is_none() || g.is_graph_output(out_vid) {
                continue;
            }
            let op_type = g.op(oid).op_type.clone();
            let ins = g.op(oid).inputs.clone();

            // Special case: Shape(x) only needs static_shape(x), not constant data.
            if op_type == "Shape" && ins.len() == 1 {
                if let Some(dims) = g.static_shape(ins[0]) {
                    let rank = dims.len() as i64;
                    let mut start = g.attr_i(oid, "start").unwrap_or(0);
                    let mut end = g.attr_i(oid, "end").unwrap_or(rank);
                    if start < 0 {
                        start += rank;
                    }
                    if end < 0 {
                        end += rank;
                    }
                    let s = start.clamp(0, rank) as usize;
                    let e = end.clamp(0, rank) as usize;
                    if s <= e {
                        let sub = &dims[s..e];
                        g.set_const_i64(out_vid, vec![sub.len() as i64], sub);
                        g.erase_op(oid);
                        changed = true;
                    }
                }
                continue;
            }

            // All non-empty inputs must be compile-time constants.
            if ins.is_empty() || !ins.iter().all(|&v| v.is_none() || g.is_const(v)) {
                continue;
            }

            match op_type.as_str() {
                "Cast" if ins.len() == 1 => {
                    let Some(to) = g.attr_i(oid, "to") else { continue };
                    if to == 1 {
                        if let Some((dims, d)) = g.const_f32(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                g.set_const_f32(out_vid, dims, &d);
                                g.erase_op(oid);
                                changed = true;
                            }
                        } else if let Some((dims, d)) = g.const_i64(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                let out: Vec<f32> = d.iter().map(|&v| v as f32).collect();
                                g.set_const_f32(out_vid, dims, &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        }
                    } else if to == 7 || to == 6 {
                        if let Some((dims, d)) = g.const_i64(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                g.set_const_i64(out_vid, dims, &d);
                                g.erase_op(oid);
                                changed = true;
                            }
                        } else if let Some((dims, d)) = g.const_f32(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                let out: Vec<i64> = d.iter().map(|&v| v as i64).collect();
                                g.set_const_i64(out_vid, dims, &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        }
                    }
                }
                "Neg" | "Abs" | "Sqrt" | "Reciprocal" | "Exp" | "Floor" | "Ceil"
                    if ins.len() == 1 =>
                {
                    if let Some((dims, d)) = g.const_f32(ins[0]) {
                        if d.len() <= MAX_FOLD_ELEMS {
                            let out: Vec<f32> = d
                                .iter()
                                .map(|&v| match op_type.as_str() {
                                    "Neg" => -v,
                                    "Abs" => v.abs(),
                                    "Sqrt" => v.sqrt(),
                                    "Reciprocal" => 1.0 / v,
                                    "Exp" => v.exp(),
                                    "Floor" => v.floor(),
                                    "Ceil" => v.ceil(),
                                    _ => v,
                                })
                                .collect();
                            if out.iter().all(|v| v.is_finite()) {
                                g.set_const_f32(out_vid, dims, &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        }
                    } else if op_type == "Neg" || op_type == "Abs" {
                        if let Some((dims, d)) = g.const_i64(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                let out: Vec<i64> = d
                                    .iter()
                                    .map(|&v| if op_type == "Neg" { -v } else { v.abs() })
                                    .collect();
                                g.set_const_i64(out_vid, dims, &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        }
                    }
                }
                "Add" | "Sub" | "Mul" | "Div" if ins.len() == 2 => {
                    if let (Some((da, a)), Some((db, b))) = (g.const_f32(ins[0]), g.const_f32(ins[1])) {
                        let folded = match op_type.as_str() {
                            "Add" => broadcast_bin_f32(&da, &a, &db, &b, |x, y| x + y),
                            "Sub" => broadcast_bin_f32(&da, &a, &db, &b, |x, y| x - y),
                            "Mul" => broadcast_bin_f32(&da, &a, &db, &b, |x, y| x * y),
                            "Div" => broadcast_bin_f32(&da, &a, &db, &b, |x, y| x / y),
                            _ => None,
                        };
                        if let Some((od, o)) = folded {
                            g.set_const_f32(out_vid, od, &o);
                            g.erase_op(oid);
                            changed = true;
                        }
                    } else if let (Some((da, a)), Some((db, b))) =
                        (g.const_i64(ins[0]), g.const_i64(ins[1]))
                    {
                        let folded = match op_type.as_str() {
                            "Add" => broadcast_bin_i64(&da, &a, &db, &b, |x, y| x.checked_add(y)),
                            "Sub" => broadcast_bin_i64(&da, &a, &db, &b, |x, y| x.checked_sub(y)),
                            "Mul" => broadcast_bin_i64(&da, &a, &db, &b, |x, y| x.checked_mul(y)),
                            "Div" => broadcast_bin_i64(&da, &a, &db, &b, |x, y| {
                                if y == 0 { None } else { x.checked_div(y) }
                            }),
                            _ => None,
                        };
                        if let Some((od, o)) = folded {
                            g.set_const_i64(out_vid, od, &o);
                            g.erase_op(oid);
                            changed = true;
                        }
                    }
                }
                "Unsqueeze" if !ins.is_empty() => {
                    let axes = if ins.len() >= 2 && !ins[1].is_none() {
                        g.const_i64(ins[1]).map(|(_, v)| v)
                    } else {
                        g.attr_ints(oid, "axes")
                    };
                    if let Some(axes) = axes {
                        let calc_dims = |dims: &[i64]| -> Option<Vec<i64>> {
                            let new_rank = dims.len() + axes.len();
                            let mut norm: Vec<usize> = Vec::with_capacity(axes.len());
                            for &a in &axes {
                                let aa = if a < 0 { a + new_rank as i64 } else { a };
                                if aa < 0 || (aa as usize) >= new_rank {
                                    return None;
                                }
                                norm.push(aa as usize);
                            }
                            norm.sort_unstable();
                            norm.dedup();
                            if norm.len() != axes.len() {
                                return None;
                            }
                            let mut out = Vec::with_capacity(new_rank);
                            let mut src = 0usize;
                            for i in 0..new_rank {
                                if norm.binary_search(&i).is_ok() {
                                    out.push(1);
                                } else {
                                    out.push(dims[src]);
                                    src += 1;
                                }
                            }
                            Some(out)
                        };
                        if let Some((dims, d)) = g.const_i64(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                if let Some(nd) = calc_dims(&dims) {
                                    g.set_const_i64(out_vid, nd, &d);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        } else if let Some((dims, d)) = g.const_f32(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                if let Some(nd) = calc_dims(&dims) {
                                    g.set_const_f32(out_vid, nd, &d);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                "Squeeze" if !ins.is_empty() => {
                    let axes_opt = if ins.len() >= 2 && !ins[1].is_none() {
                        g.const_i64(ins[1]).map(|(_, v)| Some(v))
                    } else {
                        Some(g.attr_ints(oid, "axes"))
                    };
                    if let Some(axes_opt) = axes_opt {
                        let calc_dims = |dims: &[i64]| -> Option<Vec<i64>> {
                            if let Some(axes) = &axes_opt {
                                let rank = dims.len() as i64;
                                let mut drop = vec![false; dims.len()];
                                for &a in axes {
                                    let aa = if a < 0 { a + rank } else { a };
                                    if aa < 0 || (aa as usize) >= dims.len() || dims[aa as usize] != 1
                                    {
                                        return None;
                                    }
                                    drop[aa as usize] = true;
                                }
                                Some(
                                    dims.iter()
                                        .enumerate()
                                        .filter(|&(i, _)| !drop[i])
                                        .map(|(_, &d)| d)
                                        .collect(),
                                )
                            } else {
                                Some(dims.iter().copied().filter(|&d| d != 1).collect())
                            }
                        };
                        if let Some((dims, d)) = g.const_i64(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                if let Some(nd) = calc_dims(&dims) {
                                    g.set_const_i64(out_vid, nd, &d);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        } else if let Some((dims, d)) = g.const_f32(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                if let Some(nd) = calc_dims(&dims) {
                                    g.set_const_f32(out_vid, nd, &d);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                "Reshape" if ins.len() >= 2 => {
                    if let Some((_, target)) = g.const_i64(ins[1]) {
                        if let Some((dims, d)) = g.const_i64(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                if let Some(nd) = resolve_reshape_dims(d.len(), &dims, &target) {
                                    g.set_const_i64(out_vid, nd, &d);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        } else if let Some((dims, d)) = g.const_f32(ins[0]) {
                            if d.len() <= MAX_FOLD_ELEMS {
                                if let Some(nd) = resolve_reshape_dims(d.len(), &dims, &target) {
                                    g.set_const_f32(out_vid, nd, &d);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                "Concat" => {
                    let axis = g.attr_i(oid, "axis").unwrap_or(0);
                    if axis == 0 || axis == -1 {
                        // Fold 1D i64 or f32 Concat (very common in shape calculation chains).
                        let all_1d_i64 = ins.iter().all(|&v| {
                            g.const_i64(v).map_or(false, |(dims, _)| dims.len() == 1)
                        });
                        if all_1d_i64 {
                            let mut out = Vec::new();
                            for &v in &ins {
                                if let Some((_, d)) = g.const_i64(v) {
                                    out.extend_from_slice(&d);
                                }
                            }
                            if out.len() <= MAX_FOLD_ELEMS {
                                g.set_const_i64(out_vid, vec![out.len() as i64], &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        } else {
                            let all_1d_f32 = ins.iter().all(|&v| {
                                g.const_f32(v).map_or(false, |(dims, _)| dims.len() == 1)
                            });
                            if all_1d_f32 {
                                let mut out = Vec::new();
                                for &v in &ins {
                                    if let Some((_, d)) = g.const_f32(v) {
                                        out.extend_from_slice(&d);
                                    }
                                }
                                if out.len() <= MAX_FOLD_ELEMS {
                                    g.set_const_f32(out_vid, vec![out.len() as i64], &out);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        }
                    }
                }
                "Gather" if ins.len() == 2 => {
                    let axis = g.attr_i(oid, "axis").unwrap_or(0);
                    if axis == 0 {
                        if let Some((idx_dims, idxs)) = g.const_i64(ins[1]) {
                            if let Some((dims, data)) = g.const_i64(ins[0]) {
                                if dims.len() == 1 && idxs.len() <= MAX_FOLD_ELEMS {
                                    let len = data.len() as i64;
                                    let out: Option<Vec<i64>> = idxs
                                        .iter()
                                        .map(|&i| {
                                            let ii = if i < 0 { i + len } else { i };
                                            if ii >= 0 && ii < len {
                                                Some(data[ii as usize])
                                            } else {
                                                None
                                            }
                                        })
                                        .collect();
                                    if let Some(out) = out {
                                        g.set_const_i64(out_vid, idx_dims, &out);
                                        g.erase_op(oid);
                                        changed = true;
                                    }
                                }
                            } else if let Some((dims, data)) = g.const_f32(ins[0]) {
                                if dims.len() == 1 && idxs.len() <= MAX_FOLD_ELEMS {
                                    let len = data.len() as i64;
                                    let out: Option<Vec<f32>> = idxs
                                        .iter()
                                        .map(|&i| {
                                            let ii = if i < 0 { i + len } else { i };
                                            if ii >= 0 && ii < len {
                                                Some(data[ii as usize])
                                            } else {
                                                None
                                            }
                                        })
                                        .collect();
                                    if let Some(out) = out {
                                        g.set_const_f32(out_vid, idx_dims, &out);
                                        g.erase_op(oid);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                "Slice" if ins.len() >= 3 => {
                    // Fold 1D constant Slice(data, starts, ends, [axes], [steps]).
                    if let (Some((_, starts)), Some((_, ends))) =
                        (g.const_i64(ins[1]), g.const_i64(ins[2]))
                    {
                        let axis_ok = ins.get(3).map_or(true, |&v| {
                            v.is_none() || g.const_i64(v).map_or(false, |(_, a)| a == [0] || a == [-1])
                        });
                        let step = ins
                            .get(4)
                            .and_then(|&v| if v.is_none() { None } else { g.const_i64(v) })
                            .map(|(_, s)| s);
                        let step_val = match step {
                            None => Some(1i64),
                            Some(s) if s.len() == 1 && s[0] > 0 => Some(s[0]),
                            _ => None,
                        };
                        if axis_ok && starts.len() == 1 && ends.len() == 1 {
                            if let Some(st) = step_val {
                                let slice_1d = |len: i64| -> (usize, usize) {
                                    let s = if starts[0] < 0 { starts[0] + len } else { starts[0] }
                                        .clamp(0, len) as usize;
                                    let e = if ends[0] < 0 { ends[0] + len } else { ends[0] }
                                        .clamp(0, len) as usize;
                                    (s, e)
                                };
                                if let Some((dims, data)) = g.const_i64(ins[0]) {
                                    if dims.len() == 1 && data.len() <= MAX_FOLD_ELEMS {
                                        let (s, e) = slice_1d(data.len() as i64);
                                        let out: Vec<i64> =
                                            (s..e).step_by(st as usize).map(|i| data[i]).collect();
                                        g.set_const_i64(out_vid, vec![out.len() as i64], &out);
                                        g.erase_op(oid);
                                        changed = true;
                                    }
                                } else if let Some((dims, data)) = g.const_f32(ins[0]) {
                                    if dims.len() == 1 && data.len() <= MAX_FOLD_ELEMS {
                                        let (s, e) = slice_1d(data.len() as i64);
                                        let out: Vec<f32> =
                                            (s..e).step_by(st as usize).map(|i| data[i]).collect();
                                        g.set_const_f32(out_vid, vec![out.len() as i64], &out);
                                        g.erase_op(oid);
                                        changed = true;
                                    }
                                }
                            }
                        }
                    }
                }
                "Transpose" if ins.len() == 1 => {
                    if let Some((dims, d)) = g.const_f32(ins[0]) {
                        let perm = g
                            .attr_ints(oid, "perm")
                            .unwrap_or_else(|| (0..dims.len() as i64).rev().collect());
                        if let Some((od, out)) = transpose_nd(&d, &dims, &perm) {
                            g.set_const_f32(out_vid, od, &out);
                            g.erase_op(oid);
                            changed = true;
                        }
                    } else if let Some((dims, d)) = g.const_i64(ins[0]) {
                        let perm = g
                            .attr_ints(oid, "perm")
                            .unwrap_or_else(|| (0..dims.len() as i64).rev().collect());
                        if let Some((od, out)) = transpose_nd(&d, &dims, &perm) {
                            g.set_const_i64(out_vid, od, &out);
                            g.erase_op(oid);
                            changed = true;
                        }
                    }
                }
                "ConstantOfShape" if ins.len() == 1 => {
                    if let Some((_, shape)) = g.const_i64(ins[0]) {
                        if shape.iter().all(|&d| d >= 0) {
                            let numel: Option<usize> = shape
                                .iter()
                                .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize));
                            if let Some(n) = numel.filter(|&n| n <= MAX_FOLD_ELEMS) {
                                let val_tp = g
                                    .op(oid)
                                    .attrs
                                    .iter()
                                    .find(|a| a.name() == "value")
                                    .and_then(|a| a.t.as_ref());
                                match val_tp {
                                    None => {
                                        g.set_const_f32(out_vid, shape, &vec![0.0f32; n]);
                                        g.erase_op(oid);
                                        changed = true;
                                    }
                                    Some(tp) if tp.data_type() == 1 => {
                                        let v = if !tp.float_data.is_empty() {
                                            tp.float_data[0]
                                        } else if tp.raw_data().len() >= 4 {
                                            let r = tp.raw_data();
                                            f32::from_le_bytes([r[0], r[1], r[2], r[3]])
                                        } else {
                                            0.0f32
                                        };
                                        g.set_const_f32(out_vid, shape, &vec![v; n]);
                                        g.erase_op(oid);
                                        changed = true;
                                    }
                                    Some(tp) if tp.data_type() == 7 || tp.data_type() == 6 => {
                                        let v = if !tp.int64_data.is_empty() {
                                            tp.int64_data[0]
                                        } else if !tp.int32_data.is_empty() {
                                            tp.int32_data[0] as i64
                                        } else if tp.data_type() == 7 && tp.raw_data().len() >= 8 {
                                            let r = tp.raw_data();
                                            i64::from_le_bytes([
                                                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7],
                                            ])
                                        } else if tp.data_type() == 6 && tp.raw_data().len() >= 4 {
                                            let r = tp.raw_data();
                                            i32::from_le_bytes([r[0], r[1], r[2], r[3]]) as i64
                                        } else {
                                            0i64
                                        };
                                        g.set_const_i64(out_vid, shape, &vec![v; n]);
                                        g.erase_op(oid);
                                        changed = true;
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                }
                "Equal" if ins.len() == 2 => {
                    if let (Some((da, a)), Some((db, b))) = (g.const_i64(ins[0]), g.const_i64(ins[1])) {
                        let res = if da == db && a.len() == b.len() {
                            Some((da, a.iter().zip(b.iter()).map(|(&x, &y)| x == y).collect::<Vec<_>>()))
                        } else if b.len() == 1 {
                            Some((da, a.iter().map(|&x| x == b[0]).collect::<Vec<_>>()))
                        } else if a.len() == 1 {
                            Some((db, b.iter().map(|&y| a[0] == y).collect::<Vec<_>>()))
                        } else {
                            None
                        };
                        if let Some((od, out)) = res.filter(|(_, o)| o.len() <= MAX_FOLD_ELEMS) {
                            g.set_const_bool(out_vid, od, &out);
                            g.erase_op(oid);
                            changed = true;
                        }
                    }
                }
                "Where" if ins.len() == 3 => {
                    if let Some((dc, cond)) = g.const_bool(ins[0]) {
                        let pick_i64 = |a: &[i64], b: &[i64], n: usize| -> Option<Vec<i64>> {
                            if (cond.len() == n || cond.len() == 1)
                                && (a.len() == n || a.len() == 1)
                                && (b.len() == n || b.len() == 1)
                            {
                                Some(
                                    (0..n)
                                        .map(|i| {
                                            let c = if cond.len() == 1 { cond[0] } else { cond[i] };
                                            if c {
                                                if a.len() == 1 { a[0] } else { a[i] }
                                            } else if b.len() == 1 {
                                                b[0]
                                            } else {
                                                b[i]
                                            }
                                        })
                                        .collect(),
                                )
                            } else {
                                None
                            }
                        };
                        if let (Some((da, a)), Some((db, b))) =
                            (g.const_i64(ins[1]), g.const_i64(ins[2]))
                        {
                            let n = cond.len().max(a.len()).max(b.len());
                            let od = if cond.len() == n {
                                dc.clone()
                            } else if a.len() == n {
                                da
                            } else {
                                db
                            };
                            if n <= MAX_FOLD_ELEMS {
                                if let Some(out) = pick_i64(&a, &b, n) {
                                    g.set_const_i64(out_vid, od, &out);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            }
                        } else if let (Some((da, a)), Some((db, b))) =
                            (g.const_f32(ins[1]), g.const_f32(ins[2]))
                        {
                            let n = cond.len().max(a.len()).max(b.len());
                            let od = if cond.len() == n {
                                dc.clone()
                            } else if a.len() == n {
                                da
                            } else {
                                db
                            };
                            if n <= MAX_FOLD_ELEMS
                                && (cond.len() == n || cond.len() == 1)
                                && (a.len() == n || a.len() == 1)
                                && (b.len() == n || b.len() == 1)
                            {
                                let out: Vec<f32> = (0..n)
                                    .map(|i| {
                                        let c = if cond.len() == 1 { cond[0] } else { cond[i] };
                                        if c {
                                            if a.len() == 1 { a[0] } else { a[i] }
                                        } else if b.len() == 1 {
                                            b[0]
                                        } else {
                                            b[i]
                                        }
                                    })
                                    .collect();
                                g.set_const_f32(out_vid, od, &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        }
                    }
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
                        if let (Some((_, c_arr)), Some((w_dims, mut w_new))) =
                            (g.const_f32(other), g.const_f32(conv_ins[1]))
                        {
                            let oc = w_dims[0] as usize;
                            // When hopping across Reshape/Transpose, only scalar multipliers are
                            // channel-permutation invariant; direct Conv->Mul allows per-channel too.
                            let shape_ok = oc > 0
                                && (c_arr.len() == 1 || (hops == 0 && c_arr.len() == oc));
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
// Pass 3: ElemwiseSimplifyPass (algebraic identities, Relu/Clip, Concat, parallel Conv)
// ---------------------------------------------------------------------------
fn conv_merge_key(g: &OnnxGraph, oid: crate::frontend::onnx_ir::OpId) -> Option<(ValueId, Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>, String)> {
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
                            if let Some(mn) = min_val {
                                let new_mn = mn.max(0.0);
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
// Pass 5: TransposeMeshPass (push Transpose across layout-invariant chains & Concat)
// ---------------------------------------------------------------------------
fn is_layout_invariant_op(g: &OnnxGraph, oid: crate::frontend::onnx_ir::OpId, cur_vid: ValueId) -> bool {
    let op = g.op(oid);
    match op.op_type.as_str() {
        "Relu" | "Sigmoid" | "Tanh" | "LeakyRelu" | "Silu" | "HardSigmoid" | "HardSwish"
        | "Gelu" | "Erf" | "Abs" | "Neg" | "Sqrt" | "Exp" | "Floor" | "Ceil" => {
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
            let mut target_tp: Option<crate::frontend::onnx_ir::OpId> = None;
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
            let new_tp = crate::frontend::onnx_ir::OnnxOp {
                id: crate::frontend::onnx_ir::OpId(0),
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
                op.id = crate::frontend::onnx_ir::OpId(idx);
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
    pm.add(ConstantFoldPass);
    pm.add(ConvAffineFoldPass);
    pm.add(ElemwiseSimplifyPass);
    pm.add(PadFusionPass);
    pm.add(TransposeMeshPass);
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

    #[test]
    fn constant_fold_shape_chain_and_arithmetic() {
        let mut gp = proto::GraphProto {
            name: Some("cf_test".to_string()),
            ..Default::default()
        };
        gp.input.push(crate::frontend::quantize::make_value_info(
            "x".to_string(),
            &[1, 8, 4, 4],
            1,
        ));
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        // Shape(x) -> Gather(idx=0) -> Unsqueeze(0) -> Concat([batch, -1]) -> Reshape(x, shape)
        gp.initializer.push(proto::TensorProto {
            name: Some("idx0".to_string()),
            dims: vec![],
            data_type: Some(7),
            int64_data: vec![0],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("neg1".to_string()),
            dims: vec![1],
            data_type: Some(7),
            int64_data: vec![-1],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("ax0".to_string()),
            dims: vec![1],
            data_type: Some(7),
            int64_data: vec![0],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Shape".to_string()),
            input: vec!["x".to_string()],
            output: vec!["sh".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Gather".to_string()),
            input: vec!["sh".to_string(), "idx0".to_string()],
            output: vec!["b0".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Unsqueeze".to_string()),
            input: vec!["b0".to_string(), "ax0".to_string()],
            output: vec!["b1".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Concat".to_string()),
            input: vec!["b1".to_string(), "neg1".to_string()],
            output: vec!["new_shape".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("axis".to_string()),
                r#type: Some(2),
                i: Some(0),
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Reshape".to_string()),
            input: vec!["x".to_string(), "new_shape".to_string()],
            output: vec!["y".to_string()],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        // Entire Shape -> Gather -> Unsqueeze -> Concat folded into a single constant!
        assert_eq!(g.node.len(), 1);
        assert_eq!(g.node[0].op_type(), "Reshape");
        let sh_init = g
            .initializer
            .iter()
            .find(|t| t.name() == "new_shape")
            .expect("new_shape should be folded into initializer");
        assert_eq!(sh_init.int64_data, vec![1, -1]);
    }

    #[test]
    fn elemwise_simplify_and_parallel_conv_merge() {
        let mut gp = proto::GraphProto {
            name: Some("par_conv_test".to_string()),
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
            name: Some("w1".to_string()),
            dims: vec![2, 3, 1, 1],
            data_type: Some(1),
            float_data: vec![1.0; 6],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w2".to_string()),
            dims: vec![4, 3, 1, 1],
            data_type: Some(1),
            float_data: vec![2.0; 12],
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("zero".to_string()),
            dims: vec![],
            data_type: Some(1),
            float_data: vec![0.0],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Add".to_string()),
            input: vec!["x".to_string(), "zero".to_string()],
            output: vec!["x0".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".to_string()),
            input: vec!["x0".to_string(), "w1".to_string()],
            output: vec!["c1".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Conv".to_string()),
            input: vec!["x0".to_string(), "w2".to_string()],
            output: vec!["c2".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Concat".to_string()),
            input: vec!["c1".to_string(), "c2".to_string()],
            output: vec!["cat".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("axis".to_string()),
                r#type: Some(2),
                i: Some(1),
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".to_string()),
            input: vec!["cat".to_string()],
            output: vec!["r1".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".to_string()),
            input: vec!["r1".to_string()],
            output: vec!["y".to_string()],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(gp),
            ..Default::default()
        };
        optimize_float_model(&mut model, None).unwrap();
        let g = model.graph.unwrap();
        // Add(0), second Conv, Concat, and second Relu all eliminated -> Conv(oc=6) -> Relu!
        assert_eq!(g.node.len(), 2);
        assert_eq!(g.node[0].op_type(), "Conv");
        assert_eq!(g.node[0].input[0], "x");
        assert_eq!(g.node[1].op_type(), "Relu");
        let w_name = &g.node[0].input[1];
        let w_init = g.initializer.iter().find(|t| t.name() == w_name).unwrap();
        assert_eq!(w_init.dims, vec![6, 3, 1, 1]);
    }

    #[test]
    fn transpose_mesh_cancels_across_activation_and_concat() {
        let mut gp = proto::GraphProto {
            name: Some("tp_mesh_test".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto {
            name: Some("a".to_string()),
            ..Default::default()
        });
        gp.input.push(proto::ValueInfoProto {
            name: Some("b".to_string()),
            ..Default::default()
        });
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("sc".to_string()),
            dims: vec![],
            data_type: Some(1),
            float_data: vec![0.5],
            ..Default::default()
        });
        // Transpose(a, [0,2,3,1]) + Transpose(b, [0,2,3,1]) -> Concat(axis=3) -> Relu -> Mul(0.5) -> Transpose([0,3,1,2])
        gp.node.push(proto::NodeProto {
            op_type: Some("Transpose".to_string()),
            input: vec!["a".to_string()],
            output: vec!["at".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 2, 3, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Transpose".to_string()),
            input: vec!["b".to_string()],
            output: vec!["bt".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("perm".to_string()),
                r#type: Some(7),
                ints: vec![0, 2, 3, 1],
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Concat".to_string()),
            input: vec!["at".to_string(), "bt".to_string()],
            output: vec!["cat".to_string()],
            attribute: vec![proto::AttributeProto {
                name: Some("axis".to_string()),
                r#type: Some(2),
                i: Some(3),
                ..Default::default()
            }],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Relu".to_string()),
            input: vec!["cat".to_string()],
            output: vec!["r".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Mul".to_string()),
            input: vec!["r".to_string(), "sc".to_string()],
            output: vec!["m".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            op_type: Some("Transpose".to_string()),
            input: vec!["m".to_string()],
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
        // All 3 Transposes completely cancelled -> Concat(axis=1) -> Relu -> Mul(0.5)!
        assert_eq!(g.node.len(), 3);
        assert_eq!(g.node[0].op_type(), "Concat");
        assert_eq!(
            g.node[0].attribute.iter().find(|a| a.name() == "axis").unwrap().i(),
            1
        );
        assert_eq!(g.node[1].op_type(), "Relu");
        assert_eq!(g.node[2].op_type(), "Mul");
    }
}
