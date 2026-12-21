// SPDX-License-Identifier: AGPL-3.0-only
//! Shape, view, slice, gather, split, concat, transpose, pad, and resize ONNX -> `Graph IR` importers.
//! Pure 1-to-1 ingestion: all N-D view/layout/multi-head/window lowering happens in `NdTo4dPass`.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{GraphOp, ReshapeDim, ReshapeSpec, ResizeCoordMode, TensorId, TensorRole};
use anyhow::{bail, Result};

#[derive(Clone, Copy, Debug)]
enum SymDim {
    Const(i64),
    InputDim(usize),
    Dynamic,
}

impl<'a> ImportCtx<'a> {
    pub(super) fn emit_shape_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        let ot = n.op_type();
        match ot {
            "Pad" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let pads: Vec<i64> = if let Some(p_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(p_in.as_str())
                        .copied()
                        .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                        .unwrap_or_default()
                } else {
                    attr_ints(n, "pads", &[])
                };
                if !pads.is_empty() && pads.iter().all(|&p| p == 0) {
                    self.alias_map.insert(self.canonical_act(&n.output[0]), x_name);
                } else {
                    let (x, y) = self.unary_io(n)?;
                    self.graph.emit_pad(node_name, x, y, pads);
                }
            }
            "Flatten" | "Reshape" | "Squeeze" | "Unsqueeze" => {
                let out_raw = &n.output[0];
                let out_cname = self.canonical_act(out_raw);
                let out_sh = self
                    .shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(out_raw.as_str()))
                    .cloned()
                    .unwrap_or_default();
                let x = self.act_in(&n.input[0])?;
                let y = self.act_out_or(out_raw, x)?;
                if !out_sh.is_empty() {
                    self.graph.tensors[y.0].shape = out_sh.clone();
                }
                if let Some(spec) = self.extract_reshape_spec(n) {
                    self.graph.reshape_specs.insert(node_name.clone(), spec);
                }
                self.graph.emit_reshape(node_name, x, y, out_sh);
            }
            "Slice" => {
                let starts: Vec<i64> = n
                    .input
                    .get(1)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "starts", &[0]));
                let ends: Vec<i64> = n
                    .input
                    .get(2)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "ends", &[1]));
                let axes: Vec<i64> = n
                    .input
                    .get(3)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| attr_ints(n, "axes", &[0]));
                let steps: Vec<i64> = n
                    .input
                    .get(4)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect())
                    .unwrap_or_else(|| vec![1; starts.len()]);
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_slice(node_name, x, y, starts, ends, axes, steps);
            }
            "Cast" | "Identity" => {
                let out_cname = self.canonical_act(&n.output[0]);
                let resolved = self.resolve_alias(&n.input[0]);
                self.alias_map.insert(out_cname, resolved);
            }
            "Constant" => {}
            "Expand" => {
                bail!("Unsupported dynamic Expand node {node_name} (constant Expand should be folded by const_fold)");
            }
            "Gather" => {
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let (indices, idx_shape) = n
                    .input
                    .get(1)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| {
                        (
                            extract_ints(tp).into_iter().map(|v| v as i64).collect::<Vec<_>>(),
                            tp.dims.iter().map(|&d| d as usize).collect::<Vec<_>>(),
                        )
                    })
                    .unwrap_or_default();
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_gather(node_name, x, y, raw_axis, indices, idx_shape);
            }
            "Split" => {
                let x = self.act_in(&n.input[0])?;
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let splits: Vec<usize> = if let Some(sp_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(sp_in.as_str())
                        .map(|tp| extract_ints(tp).into_iter().map(|v| v as usize).collect())
                        .unwrap_or_default()
                } else {
                    attr_ints(n, "split", &[]).into_iter().map(|v| v as usize).collect()
                };
                let mut outs = Vec::with_capacity(n.output.len());
                for out_raw in &n.output {
                    outs.push(self.act_out_or(out_raw, x)?);
                }
                self.graph.add_node(node_name, GraphOp::Split { axis: raw_axis, splits }, vec![x], outs);
            }
            "Transpose" => {
                let perm: Vec<usize> = attr_ints(n, "perm", &[])
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                let (x, y) = self.unary_io(n)?;
                self.graph.add_node(node_name, GraphOp::Transpose { perm }, vec![x], vec![y]);
            }
            "Concat" => {
                let raw_axis = attr_int(n, "axis", 1) as i32;
                let mut ins: Vec<TensorId> = Vec::with_capacity(n.input.len());
                let mut first_act: Option<TensorId> = None;
                for (ii, inp) in n.input.iter().enumerate() {
                    if let Some((cv, cd)) = self.resolve_const_f32_with_shape(inp) {
                        ins.push(self.add_const_f32_shaped(format!("{node_name}_c{ii}"), cd, &cv));
                    } else {
                        let t = self.act_in(inp)?;
                        if first_act.is_none() {
                            first_act = Some(t);
                        }
                        ins.push(t);
                    }
                }
                let y = if let Some(fa) = first_act {
                    self.act_out_or(&n.output[0], fa)?
                } else {
                    self.act_out(&n.output[0])?
                };
                self.graph.add_node(node_name, GraphOp::Concat { axis: raw_axis }, ins, vec![y]);
            }
            "Resize" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let out_cname = self.canonical_act(&n.output[0]);
                let xsh = self.graph.tensors[x.0].shape.clone();
                let mut ysh = self
                    .shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(n.output[0].as_str()))
                    .cloned()
                    .unwrap_or_default();
                if ysh.is_empty() && xsh.len() == 4 {
                    if let Some(sizes_tp) =
                        n.input.get(3).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str()))
                    {
                        let sz = extract_ints(sizes_tp);
                        if sz.len() == 4 && sz.iter().all(|&d| d > 0) {
                            ysh = sz.into_iter().map(|d| d as usize).collect();
                        }
                    } else if let Some(scales_tp) =
                        n.input.get(2).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str()))
                    {
                        let sc = extract_floats(scales_tp);
                        if sc.len() == 4 && sc.iter().all(|&s| s.is_finite() && s > 0.0) {
                            ysh = xsh
                                .iter()
                                .zip(sc.iter())
                                .map(|(&d, &s)| ((d as f32) * s).floor() as usize)
                                .collect();
                        }
                    }
                }
                if !xsh.is_empty() && xsh == ysh {
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                if xsh.len() != 4 || ysh.len() != 4 {
                    bail!("Unsupported Resize tensor rank in {node_name}: in={xsh:?}, out={ysh:?}");
                }
                if xsh[0] != ysh[0] || xsh[1] != ysh[1] {
                    bail!("Unsupported non-spatial Resize in {node_name}: in={xsh:?}, out={ysh:?}");
                }
                if xsh[2] == 0
                    || xsh[3] == 0
                    || ysh[2] < xsh[2]
                    || ysh[3] < xsh[3]
                    || ysh[2] % xsh[2] != 0
                    || ysh[3] % xsh[3] != 0
                {
                    bail!(
                        "Unsupported non-integral or downsampling Resize in {node_name}: in={xsh:?}, out={ysh:?}"
                    );
                }
                let sh = (ysh[2] / xsh[2]) as u32;
                let sw = (ysh[3] / xsh[3]) as u32;
                let antialias = attr_int(n, "antialias", 0);
                let exclude_outside = attr_int(n, "exclude_outside", 0);
                if antialias != 0 || exclude_outside != 0 {
                    bail!(
                        "Unsupported Resize attributes in {node_name}: antialias={antialias}, exclude_outside={exclude_outside}"
                    );
                }
                let axes = attr_ints(n, "axes", &[]);
                if !axes.is_empty() && axes != [2, 3] && axes != [-2, -1] {
                    bail!("Unsupported Resize axes={axes:?} in {node_name}");
                }
                let mode = attr_str(n, "mode").unwrap_or("nearest");
                let coord_mode = attr_str(n, "coordinate_transformation_mode").unwrap_or("half_pixel");
                let nearest_mode = attr_str(n, "nearest_mode").unwrap_or("round_prefer_floor");

                let is_factorable_scale = |mut s: u32| -> bool {
                    if s == 0 {
                        return false;
                    }
                    for f in [8u32, 7, 6, 5, 4, 3, 2] {
                        while s % f == 0 {
                            s /= f;
                        }
                    }
                    s == 1
                };
                let is_1x1_broadcast = xsh[2] == 1 && xsh[3] == 1;
                let op = match mode {
                    "nearest" => {
                        let scale_ok = (sh > 1 || sw > 1)
                            && is_factorable_scale(sh)
                            && is_factorable_scale(sw);
                        // Pixel duplication `y[i] = x[floor(i / s)]` matches:
                        // - any mode when input spatial shape is 1x1 (constant spatial broadcast)
                        // - `asymmetric` + `floor` for any integer scale `s >= 1`
                        // - `asymmetric` + `round_prefer_floor` for `s in {1, 2}` (`round_prefer_floor(0.5) == 0`)
                        // - `half_pixel` / `pytorch_half_pixel` + `round_prefer_floor` / `round_prefer_ceil`
                        //   for any integer scale `s >= 1` (since `|(2r + 1 - s) / (2s)| < 0.5` strictly)
                        let mode_ok = is_1x1_broadcast
                            || match (coord_mode, nearest_mode) {
                                ("asymmetric", "floor") => true,
                                ("asymmetric", "round_prefer_floor") => sh <= 2 && sw <= 2,
                                (
                                    "half_pixel" | "pytorch_half_pixel",
                                    "round_prefer_floor" | "round_prefer_ceil",
                                ) => true,
                                _ => false,
                            };
                        if !scale_ok || !mode_ok {
                            bail!(
                                "Unsupported Resize nearest configuration in {node_name}: scale=[{sh},{sw}], coord_mode={coord_mode}, nearest_mode={nearest_mode}"
                            );
                        }
                        GraphOp::ResizeNearest { scale_h: sh, scale_w: sw }
                    }
                    "linear" => {
                        // Bilinear interpolation of a 1x1 spatial map is exact constant replication.
                        if is_1x1_broadcast
                            && (sh > 1 || sw > 1)
                            && is_factorable_scale(sh)
                            && is_factorable_scale(sw)
                        {
                            GraphOp::ResizeNearest { scale_h: sh, scale_w: sw }
                        } else {
                            let bilinear_coord = match (coord_mode, sh, sw) {
                                ("half_pixel" | "pytorch_half_pixel", 2, 2)
                                | ("half_pixel" | "pytorch_half_pixel", 4, 4)
                                | ("half_pixel" | "pytorch_half_pixel", 8, 8) => {
                                    Some(ResizeCoordMode::HalfPixel)
                                }
                                ("asymmetric", 2, 2) => Some(ResizeCoordMode::Asymmetric),
                                _ => None,
                            };
                            let Some(cm) = bilinear_coord else {
                                bail!(
                                    "Unsupported Resize linear configuration in {node_name}: scale=[{sh},{sw}], coord_mode={coord_mode}"
                                );
                            };
                            GraphOp::ResizeBilinear { scale_h: sh, scale_w: sw, coord_mode: cm }
                        }
                    }
                    other => {
                        bail!("Unsupported Resize mode '{other}' in {node_name}");
                    }
                };
                let y = self.act_out_or(&n.output[0], x)?;
                if self.graph.tensors[y.0].shape.is_empty() {
                    self.graph.tensors[y.0].shape = ysh;
                }
                self.graph.add_node(node_name, op, vec![x], vec![y]);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    fn extract_reshape_spec(&self, n: &proto::NodeProto) -> Option<ReshapeSpec> {
        match n.op_type() {
            "Squeeze" => {
                let axes = self.extract_axes_input_or_attr(n, 1);
                Some(ReshapeSpec::Squeeze { axes })
            }
            "Unsqueeze" => {
                let axes = self.extract_axes_input_or_attr(n, 1);
                if axes.is_empty() {
                    None
                } else {
                    Some(ReshapeSpec::Unsqueeze { axes })
                }
            }
            "Flatten" => {
                let axis = attr_int(n, "axis", 1) as i32;
                Some(ReshapeSpec::Flatten { axis })
            }
            "Reshape" => {
                let x_raw = n.input.first()?.as_str();
                let shape_in = n.input.get(1)?.as_str();
                let allowzero = attr_int(n, "allowzero", 0) != 0;
                let sym = self.eval_shape_expr(shape_in, x_raw, 0)?;
                sym_dims_to_reshape_spec(&sym, allowzero)
            }
            _ => None,
        }
    }

    fn extract_axes_input_or_attr(&self, n: &proto::NodeProto, input_idx: usize) -> Vec<i64> {
        if let Some(ax_in) = n.input.get(input_idx).filter(|s| !s.is_empty()) {
            if let Some(vals) = self.eval_const_i64_vec(ax_in, 0) {
                return vals;
            }
        }
        attr_ints(n, "axes", &[])
    }

    fn eval_const_i64_vec(&self, name: &str, depth: usize) -> Option<Vec<i64>> {
        if depth > 16 {
            return None;
        }
        if let Some(tp) = self.inits.get(name) {
            return Some(extract_ints(tp).into_iter().map(|v| v as i64).collect());
        }
        let pn = self.prod_by_out.get(name)?;
        match pn.op_type() {
            "Constant" => pn
                .attribute
                .iter()
                .find(|a| a.name() == "value")
                .and_then(|a| a.t.as_ref())
                .map(|tp| extract_ints(tp).into_iter().map(|v| v as i64).collect()),
            "Identity" | "Cast" | "Unsqueeze" | "Squeeze" => {
                self.eval_const_i64_vec(pn.input.first()?.as_str(), depth + 1)
            }
            _ => None,
        }
    }

    fn same_shape_as(&self, src: &str, x_raw: &str) -> bool {
        let target = self.canonical_act(src);
        let mut cur = self.canonical_act(x_raw);
        for _ in 0..8 {
            if cur == target {
                return true;
            }
            let Some(&pn) = self.prod_by_out.get(cur.as_str()) else {
                break;
            };
            let next_raw = match pn.op_type() {
                "Identity" | "Cast" | "Relu" | "Sigmoid" | "Tanh" | "HardSigmoid" | "HardSwish"
                | "Clip" | "LeakyRelu" | "Sqrt" | "Log" | "Erf" | "Softmax"
                | "LayerNormalization" | "Dropout" => pn.input.first().map(|s| s.as_str()),
                "Add" | "Sub" | "Mul" | "Div" if pn.input.len() == 2 => {
                    let c0 = self.resolve_const_f32(&pn.input[0]).is_some_and(|v| v.len() == 1);
                    let c1 = self.resolve_const_f32(&pn.input[1]).is_some_and(|v| v.len() == 1);
                    if c1 && !c0 {
                        Some(pn.input[0].as_str())
                    } else if c0 && !c1 {
                        Some(pn.input[1].as_str())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            let Some(nr) = next_raw else {
                break;
            };
            cur = self.canonical_act(nr);
        }
        false
    }

    fn eval_shape_expr(&self, name: &str, x_raw: &str, depth: usize) -> Option<Vec<SymDim>> {
        if depth > 16 || name.is_empty() {
            return None;
        }
        if let Some(tp) = self.inits.get(name) {
            return Some(
                extract_ints(tp)
                    .into_iter()
                    .map(|v| SymDim::Const(v as i64))
                    .collect(),
            );
        }
        let pn = self.prod_by_out.get(name)?;
        match pn.op_type() {
            "Constant" => pn
                .attribute
                .iter()
                .find(|a| a.name() == "value")
                .and_then(|a| a.t.as_ref())
                .map(|tp| {
                    extract_ints(tp)
                        .into_iter()
                        .map(|v| SymDim::Const(v as i64))
                        .collect()
                }),
            "Identity" | "Cast" | "Unsqueeze" | "Squeeze" => {
                self.eval_shape_expr(pn.input.first()?.as_str(), x_raw, depth + 1)
            }
            "Shape" => {
                let src = pn.input.first()?.as_str();
                let src_cname = self.canonical_act(src);
                let rank = self
                    .shapes
                    .get(src_cname.as_str())
                    .or_else(|| self.shapes.get(src))?
                    .len();
                let r = rank as i64;
                let mut start = attr_int(pn, "start", 0);
                let mut end = attr_int(pn, "end", r);
                if start < 0 {
                    start += r;
                }
                if end < 0 {
                    end += r;
                }
                let s = start.clamp(0, r) as usize;
                let e = end.clamp(0, r) as usize;
                if s > e {
                    return None;
                }
                if self.same_shape_as(src, x_raw) {
                    Some((s..e).map(SymDim::InputDim).collect())
                } else {
                    Some(vec![SymDim::Dynamic; e - s])
                }
            }
            "Gather" => {
                if attr_int(pn, "axis", 0) != 0 || pn.input.len() < 2 {
                    return None;
                }
                let data = self.eval_shape_expr(&pn.input[0], x_raw, depth + 1)?;
                let indices = self.eval_const_i64_vec(&pn.input[1], depth + 1)?;
                let len = data.len() as i64;
                let mut out = Vec::with_capacity(indices.len());
                for idx in indices {
                    let ii = if idx < 0 { idx + len } else { idx };
                    if ii < 0 || ii >= len {
                        return None;
                    }
                    out.push(data[ii as usize]);
                }
                Some(out)
            }
            "Slice" => {
                let data = self.eval_shape_expr(pn.input.first()?.as_str(), x_raw, depth + 1)?;
                let starts = pn
                    .input
                    .get(1)
                    .and_then(|s| self.eval_const_i64_vec(s, depth + 1))
                    .unwrap_or_else(|| attr_ints(pn, "starts", &[]));
                let ends = pn
                    .input
                    .get(2)
                    .and_then(|s| self.eval_const_i64_vec(s, depth + 1))
                    .unwrap_or_else(|| attr_ints(pn, "ends", &[]));
                let axes = pn
                    .input
                    .get(3)
                    .filter(|s| !s.is_empty())
                    .and_then(|s| self.eval_const_i64_vec(s, depth + 1))
                    .unwrap_or_else(|| attr_ints(pn, "axes", &[0]));
                let steps = pn
                    .input
                    .get(4)
                    .filter(|s| !s.is_empty())
                    .and_then(|s| self.eval_const_i64_vec(s, depth + 1))
                    .unwrap_or_else(|| vec![1; starts.len()]);
                if starts.len() != 1 || ends.len() != 1 || axes != [0] || steps != [1] {
                    return None;
                }
                let len = data.len() as i64;
                let mut st = starts[0];
                let mut en = ends[0];
                if st < 0 {
                    st += len;
                }
                if en < 0 {
                    en += len;
                }
                let s = st.clamp(0, len) as usize;
                let e = en.clamp(0, len) as usize;
                if s > e {
                    return None;
                }
                Some(data[s..e].to_vec())
            }
            "Concat" => {
                let axis = attr_int(pn, "axis", 0);
                if axis != 0 && axis != -1 {
                    return None;
                }
                let mut out = Vec::new();
                for inp in &pn.input {
                    out.extend(self.eval_shape_expr(inp, x_raw, depth + 1)?);
                }
                Some(out)
            }
            "Add" | "Sub" | "Mul" | "Div" if pn.input.len() == 2 => {
                let a = self.eval_shape_expr(&pn.input[0], x_raw, depth + 1)?;
                let b = self.eval_shape_expr(&pn.input[1], x_raw, depth + 1)?;
                let len = a.len().max(b.len());
                if (a.len() != len && a.len() != 1) || (b.len() != len && b.len() != 1) {
                    return None;
                }
                let mut out = Vec::with_capacity(len);
                for i in 0..len {
                    let da = if a.len() == 1 { a[0] } else { a[i] };
                    let db = if b.len() == 1 { b[0] } else { b[i] };
                    let v = match (da, db) {
                        (SymDim::Const(x), SymDim::Const(y)) => match pn.op_type() {
                            "Add" => SymDim::Const(x.checked_add(y)?),
                            "Sub" => SymDim::Const(x.checked_sub(y)?),
                            "Mul" => SymDim::Const(x.checked_mul(y)?),
                            "Div" if y != 0 => SymDim::Const(x.checked_div(y)?),
                            _ => return None,
                        },
                        _ => SymDim::Dynamic,
                    };
                    out.push(v);
                }
                Some(out)
            }
            _ => None,
        }
    }
}

fn sym_dims_to_reshape_spec(sym: &[SymDim], allowzero: bool) -> Option<ReshapeSpec> {
    if sym.is_empty() {
        return None;
    }
    // Purely static positive target shapes stay static so mismatch rejection is preserved.
    if sym
        .iter()
        .all(|d| matches!(d, SymDim::Const(v) if *v > 0))
    {
        return None;
    }
    let dyn_count = sym
        .iter()
        .filter(|d| matches!(d, SymDim::Dynamic | SymDim::Const(-1)))
        .count();
    if dyn_count > 1 {
        return None;
    }
    let all_same_index = !allowzero
        && sym
            .iter()
            .enumerate()
            .all(|(i, d)| !matches!(d, SymDim::InputDim(ax) if *ax != i));
    if all_same_index {
        let mut target = Vec::with_capacity(sym.len());
        for &d in sym {
            match d {
                SymDim::Const(v) => target.push(v),
                SymDim::InputDim(_) => target.push(0),
                SymDim::Dynamic => target.push(-1),
            }
        }
        Some(ReshapeSpec::Target(target))
    } else {
        let mut dims = Vec::with_capacity(sym.len());
        for (i, &d) in sym.iter().enumerate() {
            match d {
                SymDim::Const(v) if v > 0 => dims.push(ReshapeDim::Const(v as usize)),
                SymDim::Const(0) if !allowzero => dims.push(ReshapeDim::InputDim(i)),
                SymDim::Const(-1) | SymDim::Dynamic => dims.push(ReshapeDim::Infer),
                SymDim::InputDim(ax) => dims.push(ReshapeDim::InputDim(ax)),
                _ => return None,
            }
        }
        Some(ReshapeSpec::Dims(dims))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{load_onnx, proto, LoadOptions};
    use crate::ir::graph::{GraphOp, ResizeCoordMode};
    use prost::Message;

    fn make_str_attr(name: &str, val: &str) -> proto::AttributeProto {
        proto::AttributeProto {
            name: Some(name.into()),
            r#type: Some(3), // STRING
            s: Some(val.as_bytes().to_vec()),
            ..Default::default()
        }
    }

    fn make_vi(name: &str, dims: &[i64]) -> proto::ValueInfoProto {
        proto::ValueInfoProto {
            name: Some(name.into()),
            r#type: Some(proto::TypeProto {
                value: Some(proto::type_proto::Value::TensorType(
                    proto::type_proto::Tensor {
                        elem_type: Some(1), // FLOAT
                        shape: Some(proto::TensorShapeProto {
                            dim: dims
                                .iter()
                                .map(|&d| proto::tensor_shape_proto::Dimension {
                                    value: Some(
                                        proto::tensor_shape_proto::dimension::Value::DimValue(d),
                                    ),
                                    ..Default::default()
                                })
                                .collect(),
                        }),
                    },
                )),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    fn import_resize(
        in_shape: &[i64],
        out_shape: &[i64],
        mode: &str,
        coord_mode: Option<&str>,
        nearest_mode: Option<&str>,
    ) -> anyhow::Result<crate::ir::graph::Graph> {
        let scales = vec![
            out_shape[0] as f32 / in_shape[0] as f32,
            out_shape[1] as f32 / in_shape[1] as f32,
            out_shape[2] as f32 / in_shape[2] as f32,
            out_shape[3] as f32 / in_shape[3] as f32,
        ];
        let scales_tp = proto::TensorProto {
            name: Some("scales".into()),
            dims: vec![4],
            data_type: Some(1),
            float_data: scales,
            ..Default::default()
        };
        let mut attrs = vec![make_str_attr("mode", mode)];
        if let Some(cm) = coord_mode {
            attrs.push(make_str_attr("coordinate_transformation_mode", cm));
        }
        if let Some(nm) = nearest_mode {
            attrs.push(make_str_attr("nearest_mode", nm));
        }
        let node = proto::NodeProto {
            name: Some("resize_0".into()),
            op_type: Some("Resize".into()),
            input: vec!["x".into(), String::new(), "scales".into()],
            output: vec!["y".into()],
            attribute: attrs,
            ..Default::default()
        };
        let model = proto::ModelProto {
            ir_version: Some(7),
            opset_import: vec![proto::OperatorSetIdProto {
                domain: Some(String::new()),
                version: Some(13),
            }],
            graph: Some(proto::GraphProto {
                name: Some("resize_test".into()),
                node: vec![node],
                initializer: vec![scales_tp],
                input: vec![make_vi("x", in_shape)],
                output: vec![make_vi("y", out_shape)],
                ..Default::default()
            }),
            ..Default::default()
        };
        let path = std::env::temp_dir().join(format!(
            "rknpu2c_resize_test_{}_{:?}_{:?}_{:?}.onnx",
            mode, coord_mode, nearest_mode, out_shape
        ));
        std::fs::write(&path, model.encode_to_vec())?;
        let res = load_onnx(&path, &LoadOptions::default());
        let _ = std::fs::remove_file(&path);
        res
    }

    #[test]
    fn resize_import_accepts_exact_modes_and_rejects_unsupported() {
        // Supported nearest modes
        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("half_pixel"), Some("round_prefer_floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 }));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "nearest", Some("asymmetric"), Some("floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 4, scale_w: 4 }));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("asymmetric"), Some("round_prefer_floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 }));

        // Supported linear modes -> ResizeBilinear
        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "linear", Some("half_pixel"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 2, scale_w: 2, coord_mode: ResizeCoordMode::HalfPixel }
        ));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "linear", Some("pytorch_half_pixel"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 4, scale_w: 4, coord_mode: ResizeCoordMode::HalfPixel }
        ));

        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "linear", Some("asymmetric"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 2, scale_w: 2, coord_mode: ResizeCoordMode::Asymmetric }
        ));

        // Anisotropic nearest & 1x1 linear broadcast & 8x half_pixel linear
        let g = import_resize(&[1, 8, 4, 4], &[1, 8, 8, 16], "nearest", Some("asymmetric"), Some("floor")).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 2, scale_w: 4 }));

        let g = import_resize(&[1, 16, 1, 1], &[1, 16, 16, 32], "linear", Some("half_pixel"), None).unwrap();
        assert!(matches!(g.node(g.live_node_ids()[0]).op, GraphOp::ResizeNearest { scale_h: 16, scale_w: 32 }));

        let g = import_resize(&[1, 8, 2, 4], &[1, 8, 16, 32], "linear", Some("half_pixel"), None).unwrap();
        assert!(matches!(
            g.node(g.live_node_ids()[0]).op,
            GraphOp::ResizeBilinear { scale_h: 8, scale_w: 8, coord_mode: ResizeCoordMode::HalfPixel }
        ));

        // Unsupported nearest / linear / cubic modes must error loudly
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("half_pixel"), Some("floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("asymmetric"), Some("ceil")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "nearest", Some("asymmetric"), Some("round_prefer_floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "nearest", Some("align_corners"), Some("round_prefer_floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 44, 44], "nearest", Some("asymmetric"), Some("floor")).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "linear", Some("align_corners"), None).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 12, 12], "linear", Some("half_pixel"), None).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 16, 16], "linear", Some("asymmetric"), None).is_err());
        assert!(import_resize(&[1, 8, 4, 4], &[1, 8, 8, 8], "cubic", Some("half_pixel"), None).is_err());
    }

    fn make_i64_init(name: &str, dims: &[i64], vals: &[i64]) -> proto::TensorProto {
        proto::TensorProto {
            name: Some(name.into()),
            dims: dims.to_vec(),
            data_type: Some(7), // INT64
            int64_data: vals.to_vec(),
            ..Default::default()
        }
    }

    fn make_f32_scalar_init(name: &str, val: f32) -> proto::TensorProto {
        proto::TensorProto {
            name: Some(name.into()),
            dims: vec![],
            data_type: Some(1), // FLOAT
            float_data: vec![val],
            ..Default::default()
        }
    }

    fn make_i8_scalar_init(name: &str, val: i32) -> proto::TensorProto {
        proto::TensorProto {
            name: Some(name.into()),
            dims: vec![],
            data_type: Some(3), // INT8
            int32_data: vec![val],
            ..Default::default()
        }
    }

    fn make_int_attr(name: &str, val: i64) -> proto::AttributeProto {
        proto::AttributeProto {
            name: Some(name.into()),
            r#type: Some(2), // INT
            i: Some(val),
            ..Default::default()
        }
    }

    fn make_qdq_pair(prefix: &str, src: &str, dst: &str) -> Vec<proto::NodeProto> {
        vec![
            proto::NodeProto {
                name: Some(format!("{prefix}_q")),
                op_type: Some("QuantizeLinear".into()),
                input: vec![src.into(), "q_scale".into(), "q_zp".into()],
                output: vec![format!("{prefix}_i8")],
                ..Default::default()
            },
            proto::NodeProto {
                name: Some(format!("{prefix}_dq")),
                op_type: Some("DequantizeLinear".into()),
                input: vec![format!("{prefix}_i8"), "q_scale".into(), "q_zp".into()],
                output: vec![dst.into()],
                ..Default::default()
            },
        ]
    }

    #[test]
    fn onnx_dynamic_shape_gather_concat_reshape_specializes() {
        use super::super::load_qdq_proto_to_graph;
        use rknpu2c_core::ir::shape_prop::rewrite_input_shapes;

        // Shape(x) -> Gather(0) -> Unsqueeze(0) -> Concat([dim0, dim1, -1]) -> Reshape(x, shape)
        let mut nodes = make_qdq_pair("in", "x", "x_dq");
        nodes.extend([
            proto::NodeProto {
                name: Some("shape_0".into()),
                op_type: Some("Shape".into()),
                input: vec!["x_dq".into()],
                output: vec!["sh".into()],
                ..Default::default()
            },
            proto::NodeProto {
                name: Some("gather_0".into()),
                op_type: Some("Gather".into()),
                input: vec!["sh".into(), "idx0".into()],
                output: vec!["d0".into()],
                attribute: vec![make_int_attr("axis", 0)],
                ..Default::default()
            },
            proto::NodeProto {
                name: Some("unsq_0".into()),
                op_type: Some("Unsqueeze".into()),
                input: vec!["d0".into(), "ax0".into()],
                output: vec!["d0_1d".into()],
                ..Default::default()
            },
            proto::NodeProto {
                name: Some("gather_1".into()),
                op_type: Some("Gather".into()),
                input: vec!["sh".into(), "idx1".into()],
                output: vec!["d1".into()],
                attribute: vec![make_int_attr("axis", 0)],
                ..Default::default()
            },
            proto::NodeProto {
                name: Some("unsq_1".into()),
                op_type: Some("Unsqueeze".into()),
                input: vec!["d1".into(), "ax0".into()],
                output: vec!["d1_1d".into()],
                ..Default::default()
            },
            proto::NodeProto {
                name: Some("concat_sh".into()),
                op_type: Some("Concat".into()),
                input: vec!["d0_1d".into(), "d1_1d".into(), "neg1".into()],
                output: vec!["target_sh".into()],
                attribute: vec![make_int_attr("axis", 0)],
                ..Default::default()
            },
            proto::NodeProto {
                name: Some("Reshape.54".into()),
                op_type: Some("Reshape".into()),
                input: vec!["x_dq".into(), "target_sh".into()],
                output: vec!["y_raw".into()],
                ..Default::default()
            },
        ]);
        nodes.extend(make_qdq_pair("out", "y_raw", "y"));

        let model = proto::ModelProto {
            ir_version: Some(7),
            opset_import: vec![proto::OperatorSetIdProto {
                domain: Some(String::new()),
                version: Some(13),
            }],
            graph: Some(proto::GraphProto {
                name: Some("dyn_reshape_test".into()),
                node: nodes,
                initializer: vec![
                    make_f32_scalar_init("q_scale", 1.0 / 64.0),
                    make_i8_scalar_init("q_zp", 0),
                    make_i64_init("idx0", &[], &[0]),
                    make_i64_init("idx1", &[], &[1]),
                    make_i64_init("ax0", &[1], &[0]),
                    make_i64_init("neg1", &[1], &[-1]),
                ],
                input: vec![make_vi("x", &[1, 120, 1, 120])],
                output: vec![make_vi("y", &[1, 120, 120])],
                value_info: vec![
                    make_vi("x_dq", &[1, 120, 1, 120]),
                    make_vi("y_raw", &[1, 120, 120]),
                ],
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut g = load_qdq_proto_to_graph(&model).unwrap();
        assert_eq!(
            g.reshape_specs.get("Reshape.54"),
            Some(&crate::ir::graph::ReshapeSpec::Target(vec![0, 0, -1]))
        );
        rewrite_input_shapes(&mut g, &[vec![1, 120, 1, 80]]).unwrap();
        assert_eq!(g.tensor(g.outputs[0]).shape, [1, 120, 80]);
        rewrite_input_shapes(&mut g, &[vec![1, 120, 1, 40]]).unwrap();
        assert_eq!(g.tensor(g.outputs[0]).shape, [1, 120, 40]);
        g.verify().unwrap();
    }

    #[test]
    fn onnx_static_reshape_stays_static_and_rejects_mismatch() {
        use super::super::load_qdq_proto_to_graph;
        use rknpu2c_core::ir::shape_prop::rewrite_input_shapes;

        let mut nodes = make_qdq_pair("in", "x", "x_dq");
        nodes.push(proto::NodeProto {
            name: Some("Reshape.static".into()),
            op_type: Some("Reshape".into()),
            input: vec!["x_dq".into(), "static_sh".into()],
            output: vec!["y_raw".into()],
            ..Default::default()
        });
        nodes.extend(make_qdq_pair("out", "y_raw", "y"));

        let model = proto::ModelProto {
            ir_version: Some(7),
            opset_import: vec![proto::OperatorSetIdProto {
                domain: Some(String::new()),
                version: Some(13),
            }],
            graph: Some(proto::GraphProto {
                name: Some("static_reshape_test".into()),
                node: nodes,
                initializer: vec![
                    make_f32_scalar_init("q_scale", 1.0 / 64.0),
                    make_i8_scalar_init("q_zp", 0),
                    make_i64_init("static_sh", &[3], &[1, 120, 120]),
                ],
                input: vec![make_vi("x", &[1, 120, 1, 120])],
                output: vec![make_vi("y", &[1, 120, 120])],
                value_info: vec![
                    make_vi("x_dq", &[1, 120, 1, 120]),
                    make_vi("y_raw", &[1, 120, 120]),
                ],
                ..Default::default()
            }),
            ..Default::default()
        };

        let mut g = load_qdq_proto_to_graph(&model).unwrap();
        assert!(!g.reshape_specs.contains_key("Reshape.static"));
        assert!(rewrite_input_shapes(&mut g, &[vec![1, 120, 1, 80]]).is_err());
    }

    #[test]
    #[ignore = "requires local models/ppocrv6/PP-OCRv6_small_rec.onnx"]
    fn ppocrv6_small_rec_dynamic_specialize_960_640_320() {
        use rknpu2c_core::ir::shape_prop::{
            rewrite_input_shapes, rewrite_input_shapes_with_bindings,
        };
        use rknpu2c_core::target::TargetSpec;
        use rknpu2c_core::{compile_graph, CompileOptions};
        use std::collections::HashMap;
        use std::path::PathBuf;

        let model_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../models/ppocrv6/PP-OCRv6_small_rec.onnx");
        assert!(model_path.exists(), "missing {}", model_path.display());

        let opts = LoadOptions {
            input_shape: Some(vec![1, 3, 48, 960]),
            ..Default::default()
        };
        let template = load_onnx(&model_path, &opts).unwrap();
        eprintln!(
            "Loaded PP-OCRv6_small_rec: {} nodes, {} preserved reshape_specs",
            template.nodes.len(),
            template.reshape_specs.len()
        );
        for (k, v) in &template.reshape_specs {
            eprintln!("  spec {k} => {v:?}");
        }

        let target = TargetSpec::from_name("rv1126b").unwrap();
        for width in [960usize, 640, 320] {
            let mut g = template.clone();
            rewrite_input_shapes(&mut g, &[vec![1, 3, 48, width]]).unwrap_or_else(|e| {
                panic!("rewrite_input_shapes failed for width={width}: {e:#}");
            });
            g.verify().unwrap();
            let out_sh = g.tensor(g.outputs[0]).shape.clone();
            eprintln!("width={width}: output shape = {out_sh:?}");
            assert_eq!(out_sh[0], 1);
            assert_eq!(out_sh[1], width / 8);

            let out_rknn = std::env::temp_dir().join(format!("ppocrv6_rec_{width}.rknn"));
            compile_graph(&mut g, &target, &out_rknn, &CompileOptions::default())
                .unwrap_or_else(|e| panic!("compile_graph failed for width={width}: {e:#}"));
            let _ = std::fs::remove_file(&out_rknn);
        }

        // Also verify explicit binding override works when a Reshape spec is removed.
        let mut g_no_spec = template.clone();
        g_no_spec.reshape_specs.remove("Reshape.54");
        assert!(
            rewrite_input_shapes(&mut g_no_spec.clone(), &[vec![1, 3, 48, 640]]).is_err(),
            "removing Reshape.54 spec must reject mismatched static target"
        );
        let mut bindings = HashMap::new();
        bindings.insert("Reshape.54".to_string(), vec![1, 120, -1]);
        rewrite_input_shapes_with_bindings(&mut g_no_spec, &[vec![1, 3, 48, 640]], &bindings)
            .unwrap();
        assert_eq!(g_no_spec.tensor(g_no_spec.outputs[0]).shape[1], 80);
    }
}
