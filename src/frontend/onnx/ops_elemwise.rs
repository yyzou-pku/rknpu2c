//! Elementwise, reduction, activation, LayerNorm, and Softmax ONNX -> `Graph IR` importers.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{ActKind, GraphOp, QuantParam};
use anyhow::{bail, Result};

impl<'a> ImportCtx<'a> {
    fn extract_reduce_axis(&self, n: &proto::NodeProto, rank: i32) -> i32 {
        let raw_axis = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
            self.inits
                .get(ax_in.as_str())
                .and_then(|tp| extract_ints(tp).first().copied())
                .unwrap_or(1)
        } else {
            *attr_ints(n, "axes", &[1]).first().unwrap_or(&1) as i32
        };
        if raw_axis < 0 { raw_axis + rank } else { raw_axis }
    }

    pub(super) fn emit_elemwise_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        let ot = n.op_type();
        let out_name = self.og.output[0].name();
        match ot {
            "ReduceMean" => {
                let (x, y) = self.unary_io(n)?;
                let x_sh = self.graph.tensors[x.0].shape.clone();
                let rank = x_sh.len() as i32;
                let has_axes_attr = n.attribute.iter().any(|a| a.name() == "axes" && !a.ints.is_empty());
                let raw_axes: Vec<i32> = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits.get(ax_in.as_str()).map(|tp| extract_ints(tp)).unwrap_or_else(|| (0..rank).collect())
                } else if has_axes_attr {
                    attr_ints(n, "axes", &[]).into_iter().map(|v| v as i32).collect()
                } else {
                    (0..rank).collect()
                };
                let mut axes: Vec<i32> = raw_axes.into_iter().map(|a| if a < 0 { a + rank } else { a }).collect();
                axes.sort_unstable();
                if axes == [1] {
                    self.graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![x], vec![y]);
                } else if axes == [2, 3] && x_sh.len() == 4 {
                    self.graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
                } else if axes == [2] && x_sh.len() == 4 {
                    if self.graph.tensors[y.0].shape.len() == 3 {
                        self.graph.tensors[y.0].shape = vec![x_sh[0], x_sh[1], 1, x_sh[3]];
                    }
                    self.graph.add_node(
                        node_name,
                        GraphOp::AvgPool { kernel: [x_sh[2] as u32, 1], stride: [x_sh[2] as u32, 1], pads: [0, 0, 0, 0] },
                        vec![x],
                        vec![y],
                    );
                } else if axes == [3] && x_sh.len() == 4 {
                    if self.graph.tensors[y.0].shape.len() == 3 {
                        self.graph.tensors[y.0].shape = vec![x_sh[0], x_sh[1], x_sh[2], 1];
                    }
                    self.graph.add_node(
                        node_name,
                        GraphOp::AvgPool { kernel: [1, x_sh[3] as u32], stride: [1, x_sh[3] as u32], pads: [0, 0, 0, 0] },
                        vec![x],
                        vec![y],
                    );
                } else if x_sh.len() == 4 && (axes == [0, 1, 2, 3] || axes == [1, 2, 3]) {
                    let mid = self.graph.add_intermediate_like(format!("{node_name}_gap"), x, vec![x_sh[0], x_sh[1], 1, 1]);
                    self.graph.tensors[y.0].shape = vec![x_sh[0], 1, 1, 1];
                    self.graph.add_node(format!("{node_name}_gap"), GraphOp::GlobalAvgPool, vec![x], vec![mid]);
                    self.graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![mid], vec![y]);
                } else {
                    bail!("Unsupported ReduceMean axes={axes:?} on shape {x_sh:?} (node {node_name})");
                }
            }
            "Pow" => {
                let Some(ev) = self.resolve_const_f32(&n.input[1]) else {
                    bail!("Unsupported dynamic Pow exponent (node {node_name})");
                };
                if ev.len() == 1 && (ev[0] - 2.0).abs() < 1e-5 {
                    let (x, y) = self.unary_io(n)?;
                    self.graph.add_node(node_name, GraphOp::Mul, vec![x, x], vec![y]);
                } else {
                    bail!("Unsupported Pow exponent {:?} (node {node_name})", ev);
                }
            }
            "Div" => {
                if let Some(c_vals) = self.resolve_const_f32(&n.input[1]) {
                    let (x, y) = self.unary_io(n)?;
                    let x_sh = &self.graph.tensors[x.0].shape;
                    let c = if x_sh.len() >= 2 { x_sh[1] } else { 1 };
                    let inv_vals: Vec<f32> = if c_vals.len() == 1 {
                        vec![1.0 / c_vals[0]; c]
                    } else if c_vals.len() == c {
                        c_vals.iter().map(|&v| 1.0 / v).collect()
                    } else {
                        bail!("Unsupported constant Div shape len={} vs C={} (node {node_name})", c_vals.len(), c);
                    };
                    self.graph.add_affine_dwconv1x1(node_name, x, y, &inv_vals, &[]);
                } else {
                    let (a, b, y) = self.binary_io(n)?;
                    if self.graph.tensors[b.0].shape.is_empty() && self.graph.tensors[a.0].shape.len() == 4 {
                        self.graph.tensors[b.0].shape = vec![1, 1, 1, 1];
                    }
                    self.graph.add_node(node_name, GraphOp::Div, vec![a, b], vec![y]);
                }
            }
            "ReduceMax" | "ReduceSum" => {
                let (x, y) = self.unary_io(n)?;
                let axis = self.extract_reduce_axis(n, self.graph.tensors[x.0].shape.len() as i32);
                let op = if ot == "ReduceMax" {
                    GraphOp::ReduceMax { axis }
                } else {
                    GraphOp::ReduceSum { axis }
                };
                self.graph.add_node(node_name, op, vec![x], vec![y]);
            }
            "Add" | "Sub" | "Mul" | "Max" => {
                let is_mul = ot == "Mul";
                let is_sub = ot == "Sub";
                let is_max = ot == "Max";
                let is_const = |raw: &str| {
                    let cn = self.canonical_act(raw);
                    self.inits.contains_key(raw)
                        || self.layout.scalar_const_override.contains_key(&cn)
                        || self.layout.const_tensor_override.contains_key(&cn)
                };
                let (a_is_init, b_is_init) = (is_const(&n.input[0]), is_const(&n.input[1]));
                let make_op = || match ot {
                    "Mul" => GraphOp::Mul,
                    "Sub" => GraphOp::Sub,
                    "Max" => GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 },
                    _ => GraphOp::Add,
                };
                if a_is_init ^ b_is_init {
                    let (act_raw, const_raw) = if b_is_init {
                        (&n.input[0], &n.input[1])
                    } else {
                        (&n.input[1], &n.input[0])
                    };
                    let act_cname = self.canonical_act(act_raw);
                    // Fold scalar Mul on multi-head attention tensors into MatMul's `scale_mul`.
                    if is_mul {
                        if let Some((heads, is_t)) = self.layout.multi_head.get(&act_cname).cloned() {
                            let c_vals = extract_floats(self.inits[const_raw.as_str()]);
                            if c_vals.len() == 1 {
                                let cv = c_vals[0];
                                let out_cname = self.canonical_act(&n.output[0]);
                                let (out_sc, out_zp) = self.qparams_of(out_cname.as_str()).ok().unwrap_or_else(|| {
                                    let (sc, zp) = self.graph.tensor_scale_zp(heads[0]);
                                    (sc * cv.abs(), zp)
                                });
                                let out_q = QuantParam::PerTensor { scale: out_sc, zp: out_zp };
                                let all_mm = heads.iter().all(|&htid| {
                                    self.graph.tensors[htid.0].producer.is_some_and(|pid| {
                                        matches!(self.graph.nodes[pid.0].op, GraphOp::MatMul { .. })
                                    })
                                });
                                if all_mm {
                                    for &htid in &heads {
                                        if let Some(pid) = self.graph.tensors[htid.0].producer {
                                            if let GraphOp::MatMul { scale_mul, .. } = &mut self.graph.nodes[pid.0].op {
                                                *scale_mul *= cv;
                                            }
                                        }
                                        self.graph.tensors[htid.0].quant = out_q.clone();
                                    }
                                } else {
                                    let prev_sc = self.layout.multi_head_scale.get(&act_cname).copied().unwrap_or(1.0);
                                    self.layout.multi_head_scale.insert(out_cname.clone(), prev_sc * cv);
                                }
                                self.finish_multi_head(&[&act_cname], out_cname, heads, is_t);
                                return Ok(true);
                            }
                        }
                    }
                    // Per-head relative position bias Add on multi-head / windowed attention scores.
                    if ot == "Add" {
                        if let Some((heads, is_t)) = self.layout.multi_head.get(&act_cname).cloned() {
                            let (c_vals, c_dims) =
                                if let Some(ct) = self.layout.const_tensor_override.get(&self.canonical_act(const_raw)) {
                                    ct.clone()
                                } else if let Some(c_tp) = self.inits.get(const_raw.as_str()) {
                                    (extract_floats(c_tp), c_tp.dims.iter().map(|&d| d as usize).collect())
                                } else {
                                    (Vec::new(), Vec::new())
                                };
                            let h_cnt = self.layout.win_multi_head.get(&act_cname).map(|wm| wm.4).unwrap_or(heads.len());
                            let (c_h, c_m, c_n) = match c_dims.as_slice() {
                                &[h, m, n] | &[1, h, m, n] => (h, m, n),
                                _ => (0, 0, 0),
                            };
                            if c_h == h_cnt && c_m == c_n && c_m > 0 && heads.len() % h_cnt == 0 {
                                let out_cname = self.canonical_act(&n.output[0]);
                                let h0_sh = self.graph.tensors[heads[0].0].shape.clone();
                                let h_dtype = self.graph.tensors[heads[0].0].dtype;
                                let out_q = self.out_qparam_or(&out_cname, heads[0]);
                                let s_dim = c_m;
                                let mut bias_tids = Vec::with_capacity(h_cnt);
                                for hi in 0..h_cnt {
                                    let mut buf = vec![0.0f32; s_dim * s_dim];
                                    for qi in 0..s_dim {
                                        for ki in 0..s_dim {
                                            let v = c_vals[(hi * s_dim + qi) * s_dim + ki];
                                            if is_t {
                                                buf[ki * s_dim + qi] = v;
                                            } else {
                                                buf[qi * s_dim + ki] = v;
                                            }
                                        }
                                    }
                                    let (q_data, q_sc, q_zp) = quantize_f32_asym_i8(&buf);
                                    bias_tids.push(self.graph.add_const_i8_per_tensor(
                                        format!("{node_name}_rpb_h{hi}"),
                                        h0_sh.clone(),
                                        q_sc,
                                        q_zp,
                                        q_data,
                                    ));
                                }
                                let mut out_heads = Vec::with_capacity(heads.len());
                                for (idx, htid) in heads.into_iter().enumerate() {
                                    let oh = self.graph.add_intermediate(
                                        format!("{out_cname}_s{idx}"),
                                        h0_sh.clone(),
                                        h_dtype,
                                        out_q.clone(),
                                    );
                                    let bt = bias_tids[idx % h_cnt];
                                    let pair = if b_is_init { vec![htid, bt] } else { vec![bt, htid] };
                                    self.graph.add_node(format!("{node_name}_s{idx}"), GraphOp::Add, pair, vec![oh]);
                                    out_heads.push(oh);
                                }
                                self.finish_multi_head(&[&act_cname], out_cname, out_heads, is_t);
                                return Ok(true);
                            }
                        }
                    }

                    let x_name = self.resolve_alias(act_raw);
                    let mut x = self.act_in(act_raw)?;
                    let y = self.act_out(&n.output[0])?;
                    let out_cname = self.canonical_act(&n.output[0]);
                    let act_is_t3d = self.is_transposed_3d(act_raw);
                    if let Some(&p) = self.layout.packed_4d.get(&act_cname) {
                        self.graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        self.layout.packed_4d.insert(out_cname.clone(), p);
                    } else {
                        self.propagate_t3d(act_raw, &n.output[0], x, y);
                    }
                    let (c_vals, c_dims): (Vec<f32>, Vec<usize>) =
                        if let Some(&sv) = self.layout.scalar_const_override.get(&self.canonical_act(const_raw)) {
                            (vec![sv], vec![])
                        } else if let Some(ct) = self.layout.const_tensor_override.get(&self.canonical_act(const_raw)) {
                            ct.clone()
                        } else {
                            let c_tp = self.inits[const_raw.as_str()];
                            (extract_floats(c_tp), c_tp.dims.iter().map(|&d| d as usize).collect())
                        };
                    let mut x_sh = self.graph.tensors[x.0].shape.clone();
                    // Positional embedding `[T, C]` or `[1, T, C]` on `transposed_3d` `[1, C, T]`.
                    let t_dim_t3d = match x_sh.as_slice() {
                        &[_, _, t, 1] | &[_, _, 1, t] | &[_, _, t] => t,
                        _ => 0,
                    };
                    if act_is_t3d
                        && t_dim_t3d > 0
                        && ((c_dims.len() == 2 && c_dims[0] == t_dim_t3d && c_dims[1] == x_sh[1])
                            || (c_dims.len() == 3 && c_dims[0] == 1 && c_dims[1] == t_dim_t3d && c_dims[2] == x_sh[1]))
                    {
                        let c_ch = x_sh[1];
                        let mut tr_vals = vec![0.0f32; c_ch * t_dim_t3d];
                        for t in 0..t_dim_t3d {
                            for c in 0..c_ch {
                                tr_vals[c * t_dim_t3d + t] = c_vals[t * c_ch + c];
                            }
                        }
                        let (q_data, q_sc, q_zp) = quantize_f32_asym_i8(&tr_vals);
                        let c_tid = self.graph.add_const_i8_per_tensor(
                            format!("{node_name}_pe_const"),
                            x_sh.clone(),
                            q_sc,
                            q_zp,
                            q_data,
                        );
                        self.graph.tensors[y.0].shape = x_sh;
                        let ops = if b_is_init { vec![x, c_tid] } else { vec![c_tid, x] };
                        self.graph.add_node(node_name, make_op(), ops, vec![y]);
                        return Ok(true);
                    }
                    // First entry into transposed_3d via 1D bias/scale on [1, T, C] or [T, 1, C].
                    if !act_is_t3d
                        && !is_max
                        && c_dims.len() == 1
                        && x_sh.len() == 3
                        && (x_sh[0] == 1 || x_sh[1] == 1)
                        && c_dims[0] == x_sh[2]
                    {
                        x = self.maybe_transpose_3d(act_raw, x);
                        x_sh = self.graph.tensors[x.0].shape.clone();
                        self.graph.tensors[y.0].shape = x_sh.clone();
                        self.layout.transposed_3d.insert(out_cname.clone());
                    }
                    // Fold single-use `Conv -> Add(1D bias)` directly into Conv's INT32 bias.
                    if ot == "Add"
                        && c_vals.len() == x_sh[1]
                        && self.use_count.get(&act_cname).copied().unwrap_or(0) == 1
                        && x_name != out_name
                    {
                        if let Some(pid) = self.graph.tensors[x.0].producer {
                            let can_fold = matches!(
                                self.graph.nodes[pid.0].op,
                                GraphOp::Conv { act: ActKind::None, group: 1, .. }
                            ) && self.graph.nodes[pid.0].inputs.len() >= 3
                                && self.graph.nodes[pid.0].outputs == [x];
                            if can_fold {
                                let b_tid = self.graph.nodes[pid.0].inputs[2];
                                let b_scales = match &self.graph.tensors[b_tid.0].quant {
                                    QuantParam::PerChannel { scales, .. } => scales.clone(),
                                    _ => vec![1.0; c_vals.len()],
                                };
                                let old_b = self.graph.tensors[b_tid.0].const_data.as_deref().unwrap_or(&[]);
                                let mut new_b = Vec::with_capacity(c_vals.len() * 4);
                                for (c, &bv) in c_vals.iter().enumerate() {
                                    let old_i = old_b
                                        .get(c * 4..c * 4 + 4)
                                        .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                                        .unwrap_or(0);
                                    let sc = (*b_scales.get(c).unwrap_or(&1.0)).max(1e-12);
                                    let add_i = ((bv as f64) / (sc as f64)).round() as i32;
                                    new_b.extend_from_slice(&old_i.saturating_add(add_i).to_le_bytes());
                                }
                                self.graph.tensors[b_tid.0].const_data = Some(new_b);
                                self.graph.nodes[pid.0].outputs[0] = y;
                                self.graph.tensors[y.0].producer = Some(pid);
                                self.graph.tensors[x.0].producer = None;
                                return Ok(true);
                            }
                        }
                    }
                    if (c_vals.len() == 1 || c_vals.len() == x_sh[1]) && !is_max {
                        let c_ch = x_sh[1];
                        let mut w_f = Vec::with_capacity(c_ch);
                        let mut b_f = Vec::with_capacity(c_ch);
                        for ch in 0..c_ch {
                            let cv = if c_vals.len() == 1 { c_vals[0] } else { c_vals[ch] };
                            let (wf, bf) = if is_mul {
                                (cv, 0.0f32)
                            } else if is_sub && b_is_init {
                                (1.0f32, -cv)
                            } else if is_sub {
                                (-1.0f32, cv)
                            } else {
                                (1.0f32, cv)
                            };
                            w_f.push(wf);
                            b_f.push(bf);
                        }
                        self.graph.add_affine_dwconv1x1(node_name, x, y, &w_f, &b_f);
                    } else if let Some(&(k_dim, m_dim, s_dim)) = self.layout.packed_4d.get(&act_cname) {
                        let c_tot = k_dim * m_dim;
                        let mut bcast = vec![0.0f32; c_tot * s_dim];
                        let c_m = if c_dims.len() >= 2 { c_dims[c_dims.len() - 2] } else { 1 };
                        let c_s = *c_dims.last().unwrap_or(&1);
                        for ki in 0..k_dim {
                            for mi in 0..m_dim {
                                let src_m = mi % c_m;
                                let dst_base = (ki * m_dim + mi) * s_dim;
                                for si in 0..s_dim {
                                    bcast[dst_base + si] = c_vals[src_m * c_s + (si % c_s)];
                                }
                            }
                        }
                        let (q_data, q_sc, q_zp) = quantize_f32_asym_i8(&bcast);
                        let c_tid = self.graph.add_const_i8_per_tensor(
                            format!("{node_name}_ew_const"),
                            vec![1, c_tot, s_dim],
                            q_sc,
                            q_zp,
                            q_data,
                        );
                        let ops = if b_is_init { vec![x, c_tid] } else { vec![c_tid, x] };
                        self.graph.add_node(node_name, make_op(), ops, vec![y]);
                    } else {
                        bail!("Unsupported constant {ot} shape {:?} with activation {:?}", c_dims, x_sh);
                    }
                } else {
                    let a_cname = self.canonical_act(&n.input[0]);
                    let b_cname = self.canonical_act(&n.input[1]);
                    let out_cname = self.canonical_act(&n.output[0]);
                    // Multi-head broadcast mask Add/Mul: `[H, T, T] op [1, T, T]`.
                    let mh_mask = if let Some((heads, is_t)) = self.layout.multi_head.get(&a_cname).cloned() {
                        Some((heads, is_t, &n.input[1], false))
                    } else if let Some((heads, is_t)) = self.layout.multi_head.get(&b_cname).cloned() {
                        Some((heads, is_t, &n.input[0], true))
                    } else {
                        None
                    };
                    if let Some((heads, is_t, other_raw, mh_is_rhs)) = mh_mask {
                        let mut o_tid = self.act_in(other_raw)?;
                        let o_sh = self.graph.tensors[o_tid.0].shape.clone();
                        let h_sh = self.graph.tensors[heads[0].0].shape.clone();
                        if is_t && o_sh.len() == 3 && o_sh[1] == h_sh[2] && o_sh[2] == h_sh[1] {
                            o_tid = self.ensure_transposed_3d(o_tid, o_sh[1], o_sh[2]);
                        }
                        let out_q = self.out_qparam_or(&out_cname, heads[0]);
                        let h_dtype = self.graph.tensors[heads[0].0].dtype;
                        let mut out_heads = Vec::with_capacity(heads.len());
                        for (hi, htid) in heads.into_iter().enumerate() {
                            let oh = self.graph.add_intermediate(
                                format!("{out_cname}_h{hi}"),
                                h_sh.clone(),
                                h_dtype,
                                out_q.clone(),
                            );
                            let pair = if mh_is_rhs { vec![o_tid, htid] } else { vec![htid, o_tid] };
                            self.graph.add_node(format!("{node_name}_h{hi}"), make_op(), pair, vec![oh]);
                            out_heads.push(oh);
                        }
                        self.finish_multi_head(&[&a_cname, &b_cname], out_cname, out_heads, is_t);
                        return Ok(true);
                    }
                    let (mut a, mut b, y) = self.binary_io(n)?;
                    let a_t3d = self.is_transposed_3d(&n.input[0]);
                    let b_t3d = self.is_transposed_3d(&n.input[1]);
                    if let Some(&p) = self
                        .layout
                        .packed_4d
                        .get(&a_cname)
                        .or_else(|| self.layout.packed_4d.get(&b_cname))
                    {
                        self.graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        self.layout.packed_4d.insert(out_cname, p);
                    } else if a_t3d || b_t3d {
                        a = self.maybe_transpose_3d(&n.input[0], a);
                        b = self.maybe_transpose_3d(&n.input[1], b);
                        self.graph.tensors[y.0].shape = self.graph.tensors[a.0].shape.clone();
                        self.layout.transposed_3d.insert(out_cname);
                    }
                    self.graph.add_node(node_name, make_op(), vec![a, b], vec![y]);
                }
            }
            "Sigmoid" => {
                if self.try_emit_batched_unary(n, &node_name, GraphOp::Sigmoid, |sh| sh.to_vec())? {
                    return Ok(true);
                }
                let (x, y) = self.unary_io(n)?;
                let in0_cname = self.canonical_act(&n.input[0]);
                if let Some(&p) = self.layout.packed_4d.get(&in0_cname) {
                    self.graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                    self.layout.packed_4d.insert(self.canonical_act(&n.output[0]), p);
                } else {
                    self.propagate_t3d(&n.input[0], &n.output[0], x, y);
                }
                self.graph.emit_sigmoid(node_name, x, y);
            }
            "Relu" => {
                if self.try_emit_batched_unary(n, &node_name, GraphOp::Relu, |sh| sh.to_vec())? {
                    return Ok(true);
                }
                let (x, y) = self.unary_io(n)?;
                self.propagate_t3d(&n.input[0], &n.output[0], x, y);
                self.graph.emit_relu(node_name, x, y);
            }
            "Tanh" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_tanh(node_name, x, y);
            }
            "Exp" => {
                if let Some(cv) = self.resolve_const_f32(&n.input[0]) {
                    if cv.len() == 1 {
                        self.layout.scalar_const_override.insert(self.canonical_act(&n.output[0]), cv[0].exp());
                        return Ok(true);
                    }
                }
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_unary_act(node_name, x, y, ActKind::Exp);
            }
            "LayerNormalization" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                let (mut x, y) = self.unary_io(n)?;
                let eps = attr_float(n, "epsilon", 1e-5);
                x = self.maybe_transpose_3d(&n.input[0], x);
                let c_dim = self.graph.tensors[x.0].shape[1];
                let gamma_f = n
                    .input
                    .get(1)
                    .and_then(|s| self.resolve_const_f32(s))
                    .unwrap_or_else(|| vec![1.0f32; c_dim]);
                let beta_f = n
                    .input
                    .get(2)
                    .and_then(|s| self.resolve_const_f32(s))
                    .unwrap_or_else(|| vec![0.0f32; c_dim]);
                let g_tid = self.graph.add_const_f32(format!("{node_name}_gamma"), &gamma_f);
                let b_tid = self.graph.add_const_f32(format!("{node_name}_beta"), &beta_f);
                self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                if let Some(&wp) = self.layout.win_partition.get(&in0_cname) {
                    self.layout.win_partition.insert(out_cname.clone(), wp);
                }
                self.layout.transposed_3d.insert(out_cname);
                self.graph.emit_layer_norm(node_name, x, g_tid, b_tid, y, eps, None);
            }
            "HardSigmoid" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_hard_sigmoid(
                    node_name,
                    x,
                    y,
                    attr_float(n, "alpha", 0.2),
                    attr_float(n, "beta", 0.5),
                );
            }
            "HardSwish" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_hard_swish(node_name, x, y);
            }
            "Gelu" => {
                let (x, y) = self.unary_io(n)?;
                self.propagate_t3d(&n.input[0], &n.output[0], x, y);
                self.graph.emit_gelu(node_name, x, y);
            }
            "LpNormalization" => {
                let (x, y) = self.unary_io(n)?;
                self.propagate_t3d(&n.input[0], &n.output[0], x, y);
                self.graph.emit_l2_norm(node_name, x, y);
            }
            "Clip" => {
                let (x, y) = self.unary_io(n)?;
                let mut min_v = attr_float(n, "min", f32::NEG_INFINITY);
                let mut max_v = attr_float(n, "max", f32::INFINITY);
                if let Some(v) = n.input.get(1).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str())).and_then(|tp| extract_floats(tp).first().copied()) {
                    min_v = v;
                }
                if let Some(v) = n.input.get(2).filter(|s| !s.is_empty()).and_then(|s| self.inits.get(s.as_str())).and_then(|tp| extract_floats(tp).first().copied()) {
                    max_v = v;
                }
                self.graph.emit_clip(node_name, x, y, min_v, max_v);
            }
            "LeakyRelu" => {
                let (x, y) = self.unary_io(n)?;
                self.graph.emit_leaky_relu(node_name, x, y, attr_float(n, "alpha", 0.01));
            }
            "Softmax" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                let raw_axis = attr_int(n, "axis", -1) as i32;
                if let Some((heads, is_t)) = self.layout.multi_head.get(&in0_cname).cloned() {
                    let in_rank = self
                        .shapes
                        .get(in0_cname.as_str())
                        .or_else(|| self.shapes.get(n.input[0].as_str()))
                        .map(|s| s.len() as i32)
                        .unwrap_or(4);
                    let ax = if raw_axis < 0 { raw_axis + in_rank } else { raw_axis };
                    if ax == in_rank - 1 {
                        let out_q = self
                            .qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                            .unwrap_or(QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 });
                        let phys_ax = if is_t { 1 } else { 2 };
                        let mut out_heads = Vec::with_capacity(heads.len());
                        for (hi, htid) in heads.into_iter().enumerate() {
                            let h_sh = self.graph.tensors[htid.0].shape.clone();
                            let h_dtype = self.graph.tensors[htid.0].dtype;
                            let oh = self.graph.add_intermediate(
                                format!("{out_cname}_h{hi}"),
                                h_sh,
                                h_dtype,
                                out_q.clone(),
                            );
                            self.graph.add_node(
                                format!("{node_name}_h{hi}"),
                                GraphOp::Softmax { axis: phys_ax },
                                vec![htid],
                                vec![oh],
                            );
                            out_heads.push(oh);
                        }
                        self.finish_multi_head(&[&in0_cname], out_cname, out_heads, is_t);
                        return Ok(true);
                    }
                }
                let (x, y) = self.unary_io(n)?;
                let rank = self.graph.tensors[x.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                if self.is_transposed_3d(&n.input[0]) && axis == 2 {
                    self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                    self.layout.transposed_3d.insert(out_cname);
                    self.graph.add_node(node_name, GraphOp::Softmax { axis: 1 }, vec![x], vec![y]);
                } else {
                    self.graph.add_node(node_name, GraphOp::Softmax { axis }, vec![x], vec![y]);
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
