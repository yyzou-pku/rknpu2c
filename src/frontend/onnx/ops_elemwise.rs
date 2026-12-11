//! Elementwise, reduction, activation, LayerNorm, and Softmax ONNX -> `Graph IR` importers.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{ActKind, DType, GraphOp, QuantParam, TensorRole};
use anyhow::{bail, Result};

impl<'a> ImportCtx<'a> {
    pub(super) fn emit_elemwise_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        let ot = n.op_type();
        let out_name = self.og.output[0].name();
        match ot {
            "ReduceMean" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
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
                    self.graph.add_node(node_name, GraphOp::AvgPool { kernel: [x_sh[2] as u32, 1], stride: [x_sh[2] as u32, 1], pads: [0, 0, 0, 0] }, vec![x], vec![y]);
                } else if axes == [3] && x_sh.len() == 4 {
                    if self.graph.tensors[y.0].shape.len() == 3 {
                        self.graph.tensors[y.0].shape = vec![x_sh[0], x_sh[1], x_sh[2], 1];
                    }
                    self.graph.add_node(node_name, GraphOp::AvgPool { kernel: [1, x_sh[3] as u32], stride: [1, x_sh[3] as u32], pads: [0, 0, 0, 0] }, vec![x], vec![y]);
                } else if x_sh.len() == 4 && (axes == [0, 1, 2, 3] || axes == [1, 2, 3]) {
                    let mid = self.graph.add_tensor(format!("{node_name}_gap"), vec![x_sh[0], x_sh[1], 1, 1], self.graph.tensors[x.0].dtype, self.graph.tensors[x.0].quant.clone(), TensorRole::Intermediate, None);
                    self.graph.tensors[y.0].shape = vec![x_sh[0], 1, 1, 1];
                    self.graph.add_node(format!("{node_name}_gap"), GraphOp::GlobalAvgPool, vec![x], vec![mid]);
                    self.graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![mid], vec![y]);
                } else {
                    bail!("Unsupported ReduceMean axes={axes:?} on shape {x_sh:?} (node {node_name})");
                }
            }
            "Pow" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let exp_vals = self.resolve_const_f32(&n.input[1]);
                let Some(ev) = exp_vals else { bail!("Unsupported dynamic Pow exponent (node {node_name})"); };
                if ev.len() == 1 && (ev[0] - 2.0).abs() < 1e-5 {
                    let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    self.graph.add_node(node_name, GraphOp::Mul, vec![x, x], vec![y]);
                } else {
                    bail!("Unsupported Pow exponent {:?} (node {node_name})", ev);
                }
            }
            "Div" => {
                let a_raw = &n.input[0];
                let b_raw = &n.input[1];
                if let Some(c_vals) = self.resolve_const_f32(b_raw) {
                    let x_name = self.resolve_alias(a_raw);
                    let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    let x_sh = self.graph.tensors[x.0].shape.clone();
                    let c = if x_sh.len() >= 2 { x_sh[1] } else { 1 };
                    let inv_vals: Vec<f32> = if c_vals.len() == 1 {
                        vec![1.0 / c_vals[0]; c]
                    } else if c_vals.len() == c {
                        c_vals.iter().map(|&v| 1.0 / v).collect()
                    } else {
                        bail!("Unsupported constant Div shape len={} vs C={} (node {node_name})", c_vals.len(), c);
                    };
                    let in_sc = match self.graph.tensors[x.0].quant { QuantParam::PerTensor { scale, .. } => scale, _ => 1.0 };
                    let mut w_data = Vec::with_capacity(c);
                    let mut w_scales = Vec::with_capacity(c);
                    for &v in &inv_vals {
                        let sc = (v.abs() / 127.0).max(1e-8);
                        w_data.push((v / sc).round().clamp(-127.0, 127.0) as i8 as u8);
                        w_scales.push(sc);
                    }
                    let w_tid = self.graph.add_tensor(format!("{node_name}_w"), vec![c, 1, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: w_scales.clone(), zps: vec![0; c] }, TensorRole::Constant, Some(w_data));
                    let b_tid = self.graph.add_tensor(format!("{node_name}_b"), vec![c], DType::Int32, QuantParam::PerChannel { axis: 0, scales: w_scales.iter().map(|&ws| ws * in_sc).collect(), zps: vec![0; c] }, TensorRole::Constant, Some(vec![0u8; c * 4]));
                    self.graph.add_node(node_name, GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: c as u32, dilation: [1, 1], act: ActKind::None }, vec![x, w_tid, b_tid], vec![y]);
                } else {
                    let a_name = self.resolve_alias(a_raw);
                    let b_name = self.resolve_alias(b_raw);
                    let a = self.get_act(&a_name, TensorRole::Intermediate)?;
                    let b = self.get_act(&b_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    if self.graph.tensors[b.0].shape.is_empty() && self.graph.tensors[a.0].shape.len() == 4 {
                        self.graph.tensors[b.0].shape = vec![1, 1, 1, 1];
                    }
                    self.graph.add_node(node_name, GraphOp::Div, vec![a, b], vec![y]);
                }
            }
            "ReduceMax" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let rank = self.graph.tensors[x.0].shape.len() as i32;
                let raw_axis = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(ax_in.as_str())
                        .and_then(|tp| extract_ints(tp).first().copied())
                        .unwrap_or(1)
                } else {
                    *attr_ints(n, "axes", &[1]).first().unwrap_or(&1) as i32
                };
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                self.graph.add_node(node_name, GraphOp::ReduceMax { axis }, vec![x], vec![y]);
            }
            "ReduceSum" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let raw_axis = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits
                        .get(ax_in.as_str())
                        .and_then(|tp| extract_ints(tp).first().copied())
                        .unwrap_or(1)
                } else {
                    *attr_ints(n, "axes", &[1]).first().unwrap_or(&1) as i32
                };
                let rank = self.graph.tensors[x.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                self.graph.add_node(node_name, GraphOp::ReduceSum { axis }, vec![x], vec![y]);
            }
            "Add" | "Sub" | "Mul" | "Max" => {
                let is_mul = ot == "Mul";
                let is_sub = ot == "Sub";
                let is_max = ot == "Max";
                let a_is_init = self.inits.contains_key(n.input[0].as_str())
                    || self.layout.scalar_const_override.contains_key(&self.canonical_act(&n.input[0]))
                    || self.layout.const_tensor_override.contains_key(&self.canonical_act(&n.input[0]));
                let b_is_init = self.inits.contains_key(n.input[1].as_str())
                    || self.layout.scalar_const_override.contains_key(&self.canonical_act(&n.input[1]))
                    || self.layout.const_tensor_override.contains_key(&self.canonical_act(&n.input[1]));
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
                    // Handle scalar Mul on multi-head attention tensors (e.g. Scores * 1/sqrt(d_k)):
                    // fold the scalar directly into the producing MatMul's `scale_mul` for zero overhead!
                    if is_mul {
                        if let Some((heads, is_t)) = self.layout.multi_head.get(&act_cname).cloned() {
                            let c_tp = self.inits[const_raw.as_str()];
                            let c_vals = extract_floats(c_tp);
                            if c_vals.len() == 1 {
                                let cv = c_vals[0];
                                let out_cname = self.canonical_act(&n.output[0]);
                                let (out_sc, out_zp) = self.qparams_of(out_cname.as_str())
                                    .ok()
                                    .unwrap_or_else(|| {
                                        match self.graph.tensors[heads[0].0].quant {
                                            QuantParam::PerTensor { scale, zp } => (scale * cv.abs(), zp),
                                            _ => (1.0, 0),
                                        }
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
                                            if let GraphOp::MatMul { scale_mul, .. } =
                                                &mut self.graph.nodes[pid.0].op
                                            {
                                                *scale_mul *= cv;
                                            }
                                        }
                                        self.graph.tensors[htid.0].quant = out_q.clone();
                                    }
                                    if let Some(&wm) = self.layout.win_multi_head.get(&act_cname) {
                                        self.layout.win_multi_head.insert(out_cname.clone(), wm);
                                    }
                                    self.layout.multi_head.insert(out_cname, (heads, is_t));
                                    return Ok(true);
                                } else {
                                    // Pre-MatMul scalar scaling (e.g. Q * 1/sqrt(d_k)): defer into
                                    // the downstream MatMul's `scale_mul` for zero overhead.
                                    let prev_sc = self.layout.multi_head_scale.get(&act_cname).copied().unwrap_or(1.0);
                                    self.layout.multi_head_scale.insert(out_cname.clone(), prev_sc * cv);
                                    if let Some(&wm) = self.layout.win_multi_head.get(&act_cname) {
                                        self.layout.win_multi_head.insert(out_cname.clone(), wm);
                                    }
                                    self.layout.multi_head.insert(out_cname, (heads, is_t));
                                    return Ok(true);
                                }
                            }
                        }
                    }
                    // Per-head relative position bias Add on multi-head / windowed attention scores:
                    // `[B, H, S, S] + [H, S, S]` (shared constant per head across all B windows).
                    if ot == "Add" {
                        if let Some((heads, is_t)) = self.layout.multi_head.get(&act_cname).cloned() {
                            let (c_vals, c_dims): (Vec<f32>, Vec<usize>) =
                                if let Some(ct) = self.layout.const_tensor_override.get(&self.canonical_act(const_raw)) {
                                    ct.clone()
                                } else if let Some(c_tp) = self.inits.get(const_raw.as_str()) {
                                    (extract_floats(c_tp), c_tp.dims.iter().map(|&d| d as usize).collect())
                                } else {
                                    (Vec::new(), Vec::new())
                                };
                            let h_cnt = self.layout.win_multi_head
                                .get(&act_cname)
                                .map(|wm| wm.4)
                                .unwrap_or(heads.len());
                            let (c_h, c_m, c_n) = match c_dims.as_slice() {
                                &[h, m, n] => (h, m, n),
                                &[1, h, m, n] => (h, m, n),
                                _ => (0, 0, 0),
                            };
                            if c_h == h_cnt && c_m == c_n && c_m > 0 && heads.len() % h_cnt == 0 {
                                let out_cname = self.canonical_act(&n.output[0]);
                                let h0_sh = self.graph.tensors[heads[0].0].shape.clone();
                                let h_dtype = self.graph.tensors[heads[0].0].dtype;
                                let out_q = self.qparams_of(out_cname.as_str())
                                    .ok()
                                    .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                                    .unwrap_or_else(|| self.graph.tensors[heads[0].0].quant.clone());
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
                                    let b_tid = self.graph.add_tensor(
                                        format!("{node_name}_rpb_h{hi}"),
                                        h0_sh.clone(),
                                        DType::Int8,
                                        QuantParam::PerTensor { scale: q_sc, zp: q_zp },
                                        TensorRole::Constant,
                                        Some(q_data),
                                    );
                                    bias_tids.push(b_tid);
                                }
                                let mut out_heads = Vec::with_capacity(heads.len());
                                for (idx, htid) in heads.into_iter().enumerate() {
                                    let oh = self.graph.add_tensor(
                                        format!("{out_cname}_s{idx}"),
                                        h0_sh.clone(),
                                        h_dtype,
                                        out_q.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    let bt = bias_tids[idx % h_cnt];
                                    let pair = if b_is_init { vec![htid, bt] } else { vec![bt, htid] };
                                    self.graph.add_node(
                                        format!("{node_name}_s{idx}"),
                                        GraphOp::Add,
                                        pair,
                                        vec![oh],
                                    );
                                    out_heads.push(oh);
                                }
                                if let Some(&wm) = self.layout.win_multi_head.get(&act_cname) {
                                    self.layout.win_multi_head.insert(out_cname.clone(), wm);
                                }
                                self.layout.multi_head.insert(out_cname, (out_heads, is_t));
                                return Ok(true);
                            }
                        }
                    }
                    let x_name = self.resolve_alias(act_raw);
                    let mut x = self.get_act(&x_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    let out_cname = self.canonical_act(&n.output[0]);
                    let act_is_t3d = self.layout.transposed_3d.contains(&act_cname)
                        || self.layout.transposed_3d.contains(&self.canonical_act(&x_name));
                    if let Some(&p) = self.layout.packed_4d.get(&act_cname) {
                        self.graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        self.layout.packed_4d.insert(out_cname.clone(), p);
                    } else if act_is_t3d {
                        self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                        self.layout.transposed_3d.insert(out_cname.clone());
                        if let Some(&wp) = self.layout.win_partition.get(&act_cname) {
                            self.layout.win_partition.insert(out_cname.clone(), wp);
                        }
                    }
                    let (c_vals, c_dims): (Vec<f32>, Vec<usize>) =
                        if let Some(&sv) = self.layout.scalar_const_override.get(&self.canonical_act(const_raw)) {
                            (vec![sv], vec![])
                        } else if let Some(ct) = self.layout.const_tensor_override.get(&self.canonical_act(const_raw))
                        {
                            ct.clone()
                        } else {
                            let c_tp = self.inits[const_raw.as_str()];
                            (
                                extract_floats(c_tp),
                                c_tp.dims.iter().map(|&d| d as usize).collect(),
                            )
                        };
                    let mut x_sh = self.graph.tensors[x.0].shape.clone();
                    let in_sc = match &self.graph.tensors[x.0].quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    // Constant [T, C] or [1, T, C] (e.g. positional embedding) on self.layout.transposed_3d [1, C, T] or [1, C, T, 1].
                    let t_dim_t3d = if x_sh.len() == 4 && x_sh[3] == 1 {
                        x_sh[2]
                    } else if x_sh.len() == 4 && x_sh[2] == 1 {
                        x_sh[3]
                    } else if x_sh.len() == 3 {
                        x_sh[2]
                    } else {
                        0
                    };
                    if act_is_t3d
                        && t_dim_t3d > 0
                        && ((c_dims.len() == 2 && c_dims[0] == t_dim_t3d && c_dims[1] == x_sh[1])
                            || (c_dims.len() == 3
                                && c_dims[0] == 1
                                && c_dims[1] == t_dim_t3d
                                && c_dims[2] == x_sh[1]))
                    {
                        let c_ch = x_sh[1];
                        let mut tr_vals = vec![0.0f32; c_ch * t_dim_t3d];
                        for t in 0..t_dim_t3d {
                            for c in 0..c_ch {
                                tr_vals[c * t_dim_t3d + t] = c_vals[t * c_ch + c];
                            }
                        }
                        let (q_data, q_sc, q_zp) = quantize_f32_asym_i8(&tr_vals);
                        let c_tid = self.graph.add_tensor(
                            format!("{node_name}_pe_const"),
                            x_sh.clone(),
                            DType::Int8,
                            QuantParam::PerTensor { scale: q_sc, zp: q_zp },
                            TensorRole::Constant,
                            Some(q_data),
                        );
                        self.graph.tensors[y.0].shape = x_sh.clone();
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
                        let (t_len, c_ch) = if x_sh[0] == 1 {
                            (x_sh[1], x_sh[2])
                        } else {
                            (x_sh[0], x_sh[2])
                        };
                        x = self.ensure_transposed_3d(x, t_len, c_ch);
                        x_sh = self.graph.tensors[x.0].shape.clone();
                        self.graph.tensors[y.0].shape = x_sh.clone();
                        self.layout.transposed_3d.insert(out_cname.clone());
                    }
                    // Fold `MatMul(const) -> Add(1D bias)` directly into the 1x1 Conv's int32 bias
                    // when single-use, avoiding an extra 1x1 DWConv and preserving int32 accumulation.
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
                                && self.graph.nodes[pid.0].outputs.len() == 1
                                && self.graph.nodes[pid.0].outputs[0] == x;
                            if can_fold {
                                let b_tid = self.graph.nodes[pid.0].inputs[2];
                                let b_scales = match &self.graph.tensors[b_tid.0].quant {
                                    QuantParam::PerChannel { scales, .. } => scales.clone(),
                                    _ => vec![1.0; c_vals.len()],
                                };
                                let old_b = self.graph.tensors[b_tid.0]
                                    .const_data
                                    .as_deref()
                                    .unwrap_or(&[]);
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
                        // Scalar or per-channel Add/Sub/Mul -> exact 1x1 DWConv.
                        let c_ch = x_sh[1];
                        let mut w_q = Vec::with_capacity(c_ch);
                        let mut w_scales = Vec::with_capacity(c_ch);
                        let mut b_scales = Vec::with_capacity(c_ch);
                        let mut b_bytes = Vec::with_capacity(c_ch * 4);
                        for ch in 0..c_ch {
                            let cv = if c_vals.len() == 1 { c_vals[0] } else { c_vals[ch] };
                            let (w_f, b_f) = if is_mul {
                                (cv, 0.0f32)
                            } else if is_sub && b_is_init {
                                (1.0f32, -cv)
                            } else if is_sub {
                                (-1.0f32, cv)
                            } else {
                                (1.0f32, cv)
                            };
                            let ws = (w_f.abs() / 127.0).max(1e-7);
                            let wq = (w_f / ws).round().clamp(-127.0, 127.0) as i8 as u8;
                            let bs = (in_sc * ws).max(1e-12);
                            let bq = ((b_f as f64) / (bs as f64)).round() as i32;
                            w_q.push(wq);
                            w_scales.push(ws);
                            b_scales.push(bs);
                            b_bytes.extend_from_slice(&bq.to_le_bytes());
                        }
                        let w_tid = self.graph.add_tensor(
                            format!("{node_name}_sc_w"),
                            vec![c_ch, 1, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: w_scales,
                                zps: vec![0; c_ch],
                            },
                            TensorRole::Constant,
                            Some(w_q),
                        );
                        let b_tid = self.graph.add_tensor(
                            format!("{node_name}_sc_b"),
                            vec![c_ch],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: b_scales,
                                zps: vec![0; c_ch],
                            },
                            TensorRole::Constant,
                            Some(b_bytes),
                        );
                        self.graph.add_node(
                            node_name,
                            GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: c_ch as u32,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            vec![x, w_tid, b_tid],
                            vec![y],
                        );
                    } else if let Some(&(k_dim, m_dim, s_dim)) = self.layout.packed_4d.get(&act_cname) {
                        // Spatial broadcast constant (e.g. [2, 8400] or [1, 8400] for yolov8-pose).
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
                        let c_tid = self.graph.add_tensor(
                            format!("{node_name}_ew_const"),
                            vec![1, c_tot, s_dim],
                            DType::Int8,
                            QuantParam::PerTensor { scale: q_sc, zp: q_zp },
                            TensorRole::Constant,
                            Some(q_data),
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
                    // Multi-head broadcast mask Add/Mul: `[H, T, T] op [1, T, T]` (e.g. attention mask).
                    let mh_mask = if let Some((heads, is_t)) = self.layout.multi_head.get(&a_cname).cloned() {
                        Some((heads, is_t, &n.input[1], false))
                    } else if let Some((heads, is_t)) = self.layout.multi_head.get(&b_cname).cloned() {
                        Some((heads, is_t, &n.input[0], true))
                    } else {
                        None
                    };
                    if let Some((heads, is_t, other_raw, mh_is_rhs)) = mh_mask {
                        let o_name = self.resolve_alias(other_raw);
                        let mut o_tid = self.get_act(&o_name, TensorRole::Intermediate)?;
                        let o_sh = self.graph.tensors[o_tid.0].shape.clone();
                        let h_sh = self.graph.tensors[heads[0].0].shape.clone();
                        if is_t && o_sh.len() == 3 && o_sh[1] == h_sh[2] && o_sh[2] == h_sh[1] {
                            if let Some(&cached) = self.layout.transposed_3d_cache.get(&o_tid) {
                                o_tid = cached;
                            } else {
                                let ot_tid = self.graph.add_tensor(
                                    format!("{}_mht", self.graph.tensors[o_tid.0].name),
                                    vec![1, o_sh[2], o_sh[1]],
                                    self.graph.tensors[o_tid.0].dtype,
                                    self.graph.tensors[o_tid.0].quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("{node_name}_mask_tr"),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![o_tid],
                                    vec![ot_tid],
                                );
                                self.layout.transposed_3d_cache.insert(o_tid, ot_tid);
                                o_tid = ot_tid;
                            }
                        }
                        let out_q = self.qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                            .unwrap_or_else(|| self.graph.tensors[heads[0].0].quant.clone());
                        let h_dtype = self.graph.tensors[heads[0].0].dtype;
                        let mut out_heads = Vec::with_capacity(heads.len());
                        for (hi, htid) in heads.into_iter().enumerate() {
                            let oh = self.graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                h_sh.clone(),
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            let pair = if mh_is_rhs { vec![o_tid, htid] } else { vec![htid, o_tid] };
                            self.graph.add_node(format!("{node_name}_h{hi}"), make_op(), pair, vec![oh]);
                            out_heads.push(oh);
                        }
                        if let Some(&wm) = self.layout.win_multi_head
                            .get(&a_cname)
                            .or_else(|| self.layout.win_multi_head.get(&b_cname))
                        {
                            self.layout.win_multi_head.insert(out_cname.clone(), wm);
                        }
                        self.layout.multi_head.insert(out_cname, (out_heads, is_t));
                        return Ok(true);
                    }
                    let a_name = self.resolve_alias(&n.input[0]);
                    let b_name = self.resolve_alias(&n.input[1]);
                    let mut a = self.get_act(&a_name, TensorRole::Intermediate)?;
                    let mut b = self.get_act(&b_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    let a_t3d = self.layout.transposed_3d.contains(&a_cname)
                        || self.layout.transposed_3d.contains(&self.canonical_act(&a_name));
                    let b_t3d = self.layout.transposed_3d.contains(&b_cname)
                        || self.layout.transposed_3d.contains(&self.canonical_act(&b_name));
                    if let Some(&p) = self.layout.packed_4d
                        .get(&a_cname)
                        .or_else(|| self.layout.packed_4d.get(&b_cname))
                    {
                        self.graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        self.layout.packed_4d.insert(out_cname, p);
                    } else if a_t3d || b_t3d {
                        if !a_t3d {
                            if let Some(&cached) = self.layout.transposed_3d_cache.get(&a) {
                                a = cached;
                            } else {
                                let ash = self.graph.tensors[a.0].shape.clone();
                                if ash.len() == 3 && (ash[0] == 1 || ash[1] == 1) {
                                    let (t_len, c_ch) = if ash[0] == 1 {
                                        (ash[1], ash[2])
                                    } else {
                                        (ash[0], ash[2])
                                    };
                                    let at = self.graph.add_tensor(
                                        format!("{}_t3d", self.graph.tensors[a.0].name),
                                        vec![1, c_ch, t_len],
                                        self.graph.tensors[a.0].dtype,
                                        self.graph.tensors[a.0].quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    if ash[0] != 1 {
                                        self.graph.tensors[a.0].shape = vec![1, t_len, c_ch];
                                    }
                                    self.graph.add_node(
                                        format!("Transpose_t3d_{}", self.graph.nodes.len()),
                                        GraphOp::Transpose { perm: vec![0, 2, 1] },
                                        vec![a],
                                        vec![at],
                                    );
                                    self.layout.transposed_3d_cache.insert(a, at);
                                    a = at;
                                }
                            }
                        }
                        if !b_t3d {
                            if let Some(&cached) = self.layout.transposed_3d_cache.get(&b) {
                                b = cached;
                            } else {
                                let bsh = self.graph.tensors[b.0].shape.clone();
                                if bsh.len() == 3 && (bsh[0] == 1 || bsh[1] == 1) {
                                    let (t_len, c_ch) = if bsh[0] == 1 {
                                        (bsh[1], bsh[2])
                                    } else {
                                        (bsh[0], bsh[2])
                                    };
                                    let bt = self.graph.add_tensor(
                                        format!("{}_t3d", self.graph.tensors[b.0].name),
                                        vec![1, c_ch, t_len],
                                        self.graph.tensors[b.0].dtype,
                                        self.graph.tensors[b.0].quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    if bsh[0] != 1 {
                                        self.graph.tensors[b.0].shape = vec![1, t_len, c_ch];
                                    }
                                    self.graph.add_node(
                                        format!("Transpose_t3d_{}", self.graph.nodes.len()),
                                        GraphOp::Transpose { perm: vec![0, 2, 1] },
                                        vec![b],
                                        vec![bt],
                                    );
                                    self.layout.transposed_3d_cache.insert(b, bt);
                                    b = bt;
                                }
                            }
                        }
                        self.graph.tensors[y.0].shape = self.graph.tensors[a.0].shape.clone();
                        self.layout.transposed_3d.insert(out_cname);
                    }
                    self.graph.add_node(node_name, make_op(), vec![a, b], vec![y]);
                }
            }
            "Sigmoid" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                if let Some(in_batch) = self.layout.batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = self.canonical_act(&n.output[0]);
                    let out_q = self.qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| self.graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = self.graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = self.graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            self.graph.tensors[x_b.0].shape.clone(),
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        self.graph.add_node(format!("{node_name}_b{bi}"), GraphOp::Sigmoid, vec![x_b], vec![y_b]);
                        out_batch.push(y_b);
                    }
                    self.layout.batched_tensors.insert(out_cname, out_batch);
                    return Ok(true);
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                if let Some(&p) = self.layout.packed_4d.get(&self.canonical_act(&n.input[0])) {
                    self.graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                    self.layout.packed_4d.insert(self.canonical_act(&n.output[0]), p);
                } else if self.layout.transposed_3d.contains(&self.canonical_act(&n.input[0])) {
                    self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                    self.layout.transposed_3d.insert(self.canonical_act(&n.output[0]));
                }
                self.graph.add_node(node_name, GraphOp::Sigmoid, vec![x], vec![y]);
            }
            "Relu" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                if let Some(in_batch) = self.layout.batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = self.canonical_act(&n.output[0]);
                    let out_q = self.qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| self.graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = self.graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = self.graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            self.graph.tensors[x_b.0].shape.clone(),
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        self.graph.add_node(format!("{node_name}_b{bi}"), GraphOp::Relu, vec![x_b], vec![y_b]);
                        out_batch.push(y_b);
                    }
                    self.layout.batched_tensors.insert(out_cname, out_batch);
                    return Ok(true);
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                if self.layout.transposed_3d.contains(&in0_cname)
                    || self.layout.transposed_3d.contains(&self.canonical_act(&x_name))
                {
                    self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                    self.layout.transposed_3d.insert(self.canonical_act(&n.output[0]));
                }
                self.graph.add_node(node_name, GraphOp::Relu, vec![x], vec![y]);
            }
            "Tanh" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                self.graph.add_node(node_name, GraphOp::Tanh, vec![x], vec![y]);
            }
            "Exp" => {
                if let Some(cv) = self.resolve_const_f32(&n.input[0]) {
                    if cv.len() == 1 {
                        self.layout.scalar_const_override.insert(self.canonical_act(&n.output[0]), cv[0].exp());
                        return Ok(true);
                    }
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                self.graph.add_node(
                    node_name,
                    GraphOp::UnaryAct { act: ActKind::Exp },
                    vec![x],
                    vec![y],
                );
            }
            "LayerNormalization" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                let x_name = self.resolve_alias(&n.input[0]);
                let mut x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let eps = attr_float(n, "epsilon", 1e-5);
                if !self.layout.transposed_3d.contains(&in0_cname)
                    && !self.layout.transposed_3d.contains(&self.canonical_act(&x_name))
                {
                    let xsh = self.graph.tensors[x.0].shape.clone();
                    if xsh.len() == 3 && (xsh[0] == 1 || xsh[1] == 1) {
                        let (t_len, c_dim) = if xsh[0] == 1 {
                            (xsh[1], xsh[2])
                        } else {
                            (xsh[0], xsh[2])
                        };
                        x = self.ensure_transposed_3d(x, t_len, c_dim);
                    }
                }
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
                let mut g_bytes = Vec::with_capacity(gamma_f.len() * 4);
                for &v in &gamma_f {
                    g_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let mut b_bytes = Vec::with_capacity(beta_f.len() * 4);
                for &v in &beta_f {
                    b_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let g_tid = self.graph.add_tensor(
                    format!("{node_name}_gamma"),
                    vec![gamma_f.len()],
                    DType::Fp32,
                    QuantParam::None,
                    TensorRole::Constant,
                    Some(g_bytes),
                );
                let b_tid = self.graph.add_tensor(
                    format!("{node_name}_beta"),
                    vec![beta_f.len()],
                    DType::Fp32,
                    QuantParam::None,
                    TensorRole::Constant,
                    Some(b_bytes),
                );
                self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                if let Some(&wp) = self.layout.win_partition.get(&in0_cname) {
                    self.layout.win_partition.insert(out_cname.clone(), wp);
                }
                self.layout.transposed_3d.insert(out_cname);
                self.graph.add_node(
                    node_name,
                    GraphOp::LayerNorm { eps, var_max: None },
                    vec![x, g_tid, b_tid],
                    vec![y],
                );
            }
            "HardSigmoid" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let alpha = attr_float(n, "alpha", 0.2);
                let beta = attr_float(n, "beta", 0.5);
                self.graph.add_node(node_name, GraphOp::HardSigmoid { alpha, beta }, vec![x], vec![y]);
            }
            "HardSwish" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                self.graph.add_node(node_name, GraphOp::HardSwish, vec![x], vec![y]);
            }
            "Gelu" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                if self.layout.transposed_3d.contains(&in0_cname) || self.layout.transposed_3d.contains(&self.canonical_act(&x_name)) {
                    self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                    self.layout.transposed_3d.insert(out_cname.clone());
                    if let Some(&wp) = self.layout.win_partition.get(&in0_cname) {
                        self.layout.win_partition.insert(out_cname, wp);
                    }
                }
                self.graph.add_node(node_name, GraphOp::Gelu, vec![x], vec![y]);
            }
            "LpNormalization" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                if self.layout.transposed_3d.contains(&in0_cname)
                    || self.layout.transposed_3d.contains(&self.canonical_act(&x_name))
                {
                    self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
                    self.layout.transposed_3d.insert(out_cname);
                }
                self.graph.add_node(node_name, GraphOp::L2Norm, vec![x], vec![y]);
            }
            "Clip" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let mut min_v = attr_float(n, "min", f32::NEG_INFINITY);
                let mut max_v = attr_float(n, "max", f32::INFINITY);
                if let Some(m_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    if let Some(tp) = self.inits.get(m_in.as_str()) {
                        if let Some(&v) = extract_floats(tp).first() {
                            min_v = v;
                        }
                    }
                }
                if let Some(m_in) = n.input.get(2).filter(|s| !s.is_empty()) {
                    if let Some(tp) = self.inits.get(m_in.as_str()) {
                        if let Some(&v) = extract_floats(tp).first() {
                            max_v = v;
                        }
                    }
                }
                self.graph.add_node(
                    node_name,
                    GraphOp::Clip { min: min_v, max: max_v },
                    vec![x],
                    vec![y],
                );
            }
            "LeakyRelu" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let alpha = attr_float(n, "alpha", 0.01);
                self.graph.add_node(node_name, GraphOp::LeakyRelu { alpha }, vec![x], vec![y]);
            }
            "Softmax" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                let raw_axis = attr_int(n, "axis", -1) as i32;
                if let Some((heads, is_t)) = self.layout.multi_head.get(&in0_cname).cloned() {
                    let in_rank = self.shapes
                        .get(in0_cname.as_str())
                        .or_else(|| self.shapes.get(n.input[0].as_str()))
                        .map(|s| s.len() as i32)
                        .unwrap_or(4);
                    let ax = if raw_axis < 0 { raw_axis + in_rank } else { raw_axis };
                    if ax == in_rank - 1 {
                        let out_q = self.qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                            .unwrap_or(QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 });
                        let phys_ax = if is_t { 1 } else { 2 };
                        let mut out_heads = Vec::with_capacity(heads.len());
                        for (hi, htid) in heads.into_iter().enumerate() {
                            let h_sh = self.graph.tensors[htid.0].shape.clone();
                            let h_dtype = self.graph.tensors[htid.0].dtype;
                            let oh = self.graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                h_sh,
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            self.graph.add_node(
                                format!("{node_name}_h{hi}"),
                                GraphOp::Softmax { axis: phys_ax },
                                vec![htid],
                                vec![oh],
                            );
                            out_heads.push(oh);
                        }
                        if let Some(&wm) = self.layout.win_multi_head.get(&in0_cname) {
                            self.layout.win_multi_head.insert(out_cname.clone(), wm);
                        }
                        self.layout.multi_head.insert(out_cname, (out_heads, is_t));
                        return Ok(true);
                    }
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let rank = self.graph.tensors[x.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                if (self.layout.transposed_3d.contains(&in0_cname)
                    || self.layout.transposed_3d.contains(&self.canonical_act(&x_name)))
                    && axis == 2
                {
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
