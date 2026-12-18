// SPDX-License-Identifier: AGPL-3.0-only
//! General compile-time constant folding pass (`ConstantFoldPass`).

use crate::ir::onnx::OnnxGraph;
use super::OnnxPass;

// ---------------------------------------------------------------------------
// Pass 1.5: ConstantFoldPass (general compile-time constant subgraph folding)
// ---------------------------------------------------------------------------
const MAX_FOLD_ELEMS: usize = 262_144;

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
                    let raw_axis = g.attr_i(oid, "axis").unwrap_or(0);
                    if let Some((idx_dims, idxs)) = g.const_i64(ins[1]) {
                        fn gather_nd<T: Copy>(
                            dims: &[i64],
                            data: &[T],
                            idx_dims: &[i64],
                            idxs: &[i64],
                            raw_axis: i64,
                        ) -> Option<(Vec<i64>, Vec<T>)> {
                            let rank = dims.len();
                            if rank == 0 || dims.iter().any(|&d| d <= 0) || idx_dims.iter().any(|&d| d < 0) {
                                return None;
                            }
                            let axis_i = if raw_axis < 0 { raw_axis + rank as i64 } else { raw_axis };
                            if axis_i < 0 || axis_i as usize >= rank {
                                return None;
                            }
                            let axis = axis_i as usize;
                            let axis_len = dims[axis] as usize;
                            let outer: usize = dims[..axis].iter().map(|&d| d as usize).product();
                            let inner: usize = dims[axis + 1..].iter().map(|&d| d as usize).product();
                            let mut out_dims = Vec::with_capacity(rank - 1 + idx_dims.len());
                            out_dims.extend_from_slice(&dims[..axis]);
                            out_dims.extend_from_slice(idx_dims);
                            out_dims.extend_from_slice(&dims[axis + 1..]);
                            let out_len: usize = out_dims.iter().map(|&d| d as usize).product();
                            if out_len > MAX_FOLD_ELEMS {
                                return None;
                            }
                            let norm_idxs: Option<Vec<usize>> = idxs
                                .iter()
                                .map(|&i| {
                                    let ii = if i < 0 { i + axis_len as i64 } else { i };
                                    (ii >= 0 && (ii as usize) < axis_len).then_some(ii as usize)
                                })
                                .collect();
                            let norm_idxs = norm_idxs?;
                            let mut out = Vec::with_capacity(out_len);
                            for o in 0..outer {
                                let base = o * axis_len * inner;
                                for &ix in &norm_idxs {
                                    let src = base + ix * inner;
                                    out.extend_from_slice(&data[src..src + inner]);
                                }
                            }
                            Some((out_dims, out))
                        }
                        if let Some((dims, data)) = g.const_i64(ins[0]) {
                            if let Some((od, out)) = gather_nd(&dims, &data, &idx_dims, &idxs, raw_axis) {
                                g.set_const_i64(out_vid, od, &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        } else if let Some((dims, data)) = g.const_f32(ins[0]) {
                            if let Some((od, out)) = gather_nd(&dims, &data, &idx_dims, &idxs, raw_axis) {
                                g.set_const_f32(out_vid, od, &out);
                                g.erase_op(oid);
                                changed = true;
                            }
                        }
                    }
                }
                "Expand" if ins.len() == 2 => {
                    if let Some((_, shape_i64)) = g.const_i64(ins[1]) {
                        if shape_i64.iter().all(|&d| d > 0) {
                            fn expand_nd<T: Copy>(
                                in_dims: &[i64],
                                data: &[T],
                                target_dims: &[i64],
                            ) -> Option<(Vec<i64>, Vec<T>)> {
                                if in_dims.iter().any(|&d| d <= 0) {
                                    return None;
                                }
                                let out_rank = in_dims.len().max(target_dims.len());
                                let mut out_dims = vec![1usize; out_rank];
                                for i in 0..out_rank {
                                    let a = in_dims
                                        .len()
                                        .checked_sub(out_rank - i)
                                        .map(|k| in_dims[k] as usize)
                                        .unwrap_or(1);
                                    let b = target_dims
                                        .len()
                                        .checked_sub(out_rank - i)
                                        .map(|k| target_dims[k] as usize)
                                        .unwrap_or(1);
                                    if a == b {
                                        out_dims[i] = a;
                                    } else if a == 1 {
                                        out_dims[i] = b;
                                    } else if b == 1 {
                                        out_dims[i] = a;
                                    } else {
                                        return None;
                                    }
                                }
                                let out_len: usize = out_dims.iter().product();
                                if out_len == 0 || out_len > MAX_FOLD_ELEMS {
                                    return None;
                                }
                                let mut in_strides = vec![0usize; out_rank];
                                let mut stride = 1usize;
                                for i in (0..out_rank).rev() {
                                    let a = in_dims
                                        .len()
                                        .checked_sub(out_rank - i)
                                        .map(|k| in_dims[k] as usize)
                                        .unwrap_or(1);
                                    in_strides[i] = if a == 1 { 0 } else { stride };
                                    stride *= a;
                                }
                                let mut out = Vec::with_capacity(out_len);
                                for flat in 0..out_len {
                                    let mut rem = flat;
                                    let mut src = 0usize;
                                    for i in (0..out_rank).rev() {
                                        let coord = rem % out_dims[i];
                                        rem /= out_dims[i];
                                        src += coord * in_strides[i];
                                    }
                                    out.push(data[src]);
                                }
                                Some((out_dims.into_iter().map(|d| d as i64).collect(), out))
                            }
                            if let Some((dims, data)) = g.const_f32(ins[0]) {
                                if let Some((od, out)) = expand_nd(&dims, &data, &shape_i64) {
                                    g.set_const_f32(out_vid, od, &out);
                                    g.erase_op(oid);
                                    changed = true;
                                }
                            } else if let Some((dims, data)) = g.const_i64(ins[0]) {
                                if let Some((od, out)) = expand_nd(&dims, &data, &shape_i64) {
                                    g.set_const_i64(out_vid, od, &out);
                                    g.erase_op(oid);
                                    changed = true;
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

