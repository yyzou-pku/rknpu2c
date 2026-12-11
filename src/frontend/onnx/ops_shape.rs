//! Shape, layout, Slice, Split, Concat, Gather, Transpose, Pad, and Resize ONNX -> `Graph IR` importers.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{ActKind, DType, GraphOp, QuantParam, TensorId, TensorRole};
use anyhow::{bail, Result};

impl<'a> ImportCtx<'a> {
    pub(super) fn emit_shape_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        let ot = n.op_type();
        match ot {
            "Pad" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let pads: Vec<i32> = if let Some(p_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    self.inits.get(p_in.as_str()).copied().map(extract_ints).unwrap_or_default()
                } else {
                    attr_ints(n, "pads", &[]).into_iter().map(|v| v as i32).collect()
                };
                if pads.iter().all(|&p| p == 0) {
                    self.alias_map.insert(self.canonical_act(&n.output[0]), x_name);
                } else {
                    bail!("Unsupported non-zero Pad pads={pads:?} (node {node_name})");
                }
            }
            "Flatten" | "Reshape" | "Squeeze" | "Unsqueeze" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_raw = &n.output[0];
                let out_cname = self.canonical_act(out_raw);
                let out_sh = self.shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(out_raw.as_str()))
                    .cloned()
                    .unwrap_or_default();

                // Pass-through Reshape/Squeeze on batched `[B, C, H, W]` tensors (e.g. YamNet).
                if let Some(in_batch) = self.layout.batched_tensors.get(&in0_cname).cloned() {
                    if !out_sh.is_empty() && out_sh[0] == in_batch.len() {
                        self.layout.batched_tensors.insert(out_cname, in_batch);
                        return Ok(true);
                    }
                }
                // Pass-through Squeeze/Reshape on multi-head `[1, H, M, S]` tensors (e.g. Squeeze(0)
                // after 5D QKV Slice, or identity Reshape after Q * 1/sqrt(d_k)).
                if let Some((heads, is_t)) = self.layout.multi_head.get(&in0_cname).cloned() {
                    let h_cnt = heads.len();
                    let h0_sh = self.graph.tensors[heads[0].0].shape.clone();
                    let (m_phys, s_phys) = if h0_sh.len() == 4 {
                        (h0_sh[1], h0_sh[2] * h0_sh[3])
                    } else {
                        (h0_sh[1], h0_sh[2])
                    };
                    let (m_log, s_log) = if is_t { (s_phys, m_phys) } else { (m_phys, s_phys) };
                    // Identity 4D or 3D multi-head view `[1, H, M_log, S_log]` / `[H, M_log, S_log]`
                    if (out_sh.len() == 4
                        && out_sh[0] == 1
                        && out_sh[1] == h_cnt
                        && out_sh[2] == m_log
                        && out_sh[3] == s_log)
                        || (out_sh.len() == 3
                            && out_sh[0] == h_cnt
                            && out_sh[1] == m_log
                            && out_sh[2] == s_log)
                    {
                        if let Some(&sc) = self.layout.multi_head_scale.get(&in0_cname) {
                            self.layout.multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        self.layout.multi_head.insert(out_cname, (heads, is_t));
                        return Ok(true);
                    }
                    // Window multi-head merge `[B, S, H, D]` -> `[B, S, H*D]`: Concat heads per window
                    // and SpatialScatter2D back into full `[1, H*D, gh*ws_h, gw*ws_w]`.
                    if let Some(&(gh, gw, ws_h, ws_w, h_heads)) = self.layout.win_multi_head.get(&in0_cname) {
                        let n_win = gh * gw;
                        if is_t
                            && heads.len() == n_win * h_heads
                            && out_sh == [n_win, ws_h * ws_w, h_heads * s_log]
                        {
                            let c_tot = h_heads * s_log;
                            let y = self.get_act(out_raw, TensorRole::Intermediate)?;
                            let y_dtype = self.graph.tensors[y.0].dtype;
                            let y_quant = self.graph.tensors[y.0].quant.clone();
                            self.graph.tensors[y.0].shape = vec![1, c_tot, gh * ws_h, gw * ws_w];
                            let mut win_tiles = Vec::with_capacity(n_win);
                            for wi in 0..n_win {
                                let w_heads: Vec<TensorId> =
                                    heads[wi * h_heads..(wi + 1) * h_heads].to_vec();
                                if w_heads.len() == 1 {
                                    win_tiles.push(w_heads[0]);
                                } else {
                                    let wt = self.graph.add_tensor(
                                        format!("{node_name}_w{wi}"),
                                        vec![1, c_tot, ws_h, ws_w],
                                        y_dtype,
                                        y_quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    self.graph.add_node(
                                        format!("{node_name}_w{wi}_cat"),
                                        GraphOp::Concat { axis: 1 },
                                        w_heads,
                                        vec![wt],
                                    );
                                    win_tiles.push(wt);
                                }
                            }
                            self.graph.add_node(
                                node_name,
                                GraphOp::SpatialScatter2D {
                                    grid_h: gh as u32,
                                    grid_w: gw as u32,
                                    tile_h: ws_h as u32,
                                    tile_w: ws_w as u32,
                                },
                                win_tiles,
                                vec![y],
                            );
                            self.layout.transposed_3d.insert(out_cname.clone());
                            self.layout.win_partition.insert(out_cname, (gh, gw, ws_h, ws_w));
                            return Ok(true);
                        }
                    }
                    // Merging `[1, L, H, D]` -> `[1, L, H*D]` directly into `transposed_3d` `[1, H*D, 1, L]`!
                    if out_sh.len() == 3
                        && out_sh[0] == 1
                        && out_sh[1] == m_log
                        && out_sh[2] == h_cnt * s_log
                        && is_t
                    {
                        let y = self.get_act(out_raw, TensorRole::Intermediate)?;
                        self.graph.tensors[y.0].shape = vec![1, h_cnt * s_log, 1, m_log];
                        self.layout.transposed_3d.insert(out_cname.clone());
                        let mut cat_ins = Vec::with_capacity(h_cnt);
                        for htid in heads {
                            if self.graph.tensors[htid.0].shape.len() == 3 {
                                self.graph.tensors[htid.0].shape = vec![1, s_log, 1, m_log];
                            }
                            cat_ins.push(htid);
                        }
                        if cat_ins.len() == 1 {
                            self.alias_map.insert(out_cname, self.graph.tensors[cat_ins[0].0].name.clone());
                        } else {
                            self.graph.add_node(node_name, GraphOp::Concat { axis: 1 }, cat_ins, vec![y]);
                        }
                        return Ok(true);
                    }
                    let out_matches = (out_sh.len() == 4
                        && out_sh[0] == 1
                        && out_sh[1] == h_cnt * m_log
                        && out_sh[2] * out_sh[3] == s_log)
                        || (out_sh.len() == 3
                            && out_sh[0] == 1
                            && out_sh[1] == h_cnt * m_log
                            && out_sh[2] == s_log);
                    if out_matches {
                        let mut cat_ins = Vec::with_capacity(h_cnt);
                        for (hi, htid) in heads.into_iter().enumerate() {
                            if is_t {
                                let h_dtype = self.graph.tensors[htid.0].dtype;
                                let h_quant = self.graph.tensors[htid.0].quant.clone();
                                let tr_sh = if out_sh.len() == 4 {
                                    vec![1, m_log, out_sh[2], out_sh[3]]
                                } else {
                                    vec![1, m_log, s_log]
                                };
                                let tr_tid = self.graph.add_tensor(
                                    format!("{node_name}_h{hi}_tr"),
                                    tr_sh,
                                    h_dtype,
                                    h_quant,
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("{node_name}_h{hi}_tr"),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![htid],
                                    vec![tr_tid],
                                );
                                cat_ins.push(tr_tid);
                            } else {
                                if out_sh.len() == 4 && self.graph.tensors[htid.0].shape.len() == 3 {
                                    self.graph.tensors[htid.0].shape =
                                        vec![1, m_log, out_sh[2], out_sh[3]];
                                }
                                cat_ins.push(htid);
                            }
                        }
                        let y = self.get_act(out_raw, TensorRole::Intermediate)?;
                        if cat_ins.len() == 1 {
                            self.alias_map.insert(out_cname, self.graph.tensors[cat_ins[0].0].name.clone());
                        } else {
                            self.graph.add_node(node_name, GraphOp::Concat { axis: 1 }, cat_ins, vec![y]);
                        }
                        return Ok(true);
                    }
                }

                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let in_sh = self.graph.tensors[x.0].shape.clone();
                if self.layout.transposed_3d.contains(&in0_cname) {
                    let c_phys = in_sh[1];
                    let l_phys = if in_sh.len() == 4 { in_sh[2] * in_sh[3] } else { in_sh[2] };
                    // 6D window partition/unpartition views backed by physical `[1, C, H, W]`.
                    if let Some(&(gh, ws_h, gw, ws_w, is_part)) = self.layout.win_6d.get(&in0_cname) {
                        if is_part && out_sh == [gh * gw, ws_h * ws_w, c_phys] {
                            self.layout.transposed_3d.insert(out_cname.clone());
                            self.layout.win_partition.insert(out_cname.clone(), (gh, gw, ws_h, ws_w));
                            self.alias_map.insert(out_cname, x_name);
                            return Ok(true);
                        }
                        if !is_part && out_sh == [1, gh * ws_h, gw * ws_w, c_phys] {
                            self.layout.transposed_3d.insert(out_cname.clone());
                            self.alias_map.insert(out_cname, x_name);
                            return Ok(true);
                        }
                    }
                    if let Some(&(gh, gw, ws_h, ws_w)) = self.layout.win_partition.get(&in0_cname) {
                        if out_sh == [1, gh, gw, ws_h, ws_w, c_phys] {
                            self.layout.transposed_3d.insert(out_cname.clone());
                            self.layout.win_6d.insert(out_cname.clone(), (gh, ws_h, gw, ws_w, true));
                            self.alias_map.insert(out_cname, x_name);
                            return Ok(true);
                        }
                        if out_sh.len() == 4
                            && out_sh[0] == gh * gw
                            && out_sh[1] == ws_h * ws_w
                            && out_sh[2] * out_sh[3] == c_phys
                        {
                            self.layout.transposed_3d.insert(out_cname.clone());
                            self.layout.win_qkv_4d.insert(
                                out_cname.clone(),
                                (gh, gw, ws_h, ws_w, out_sh[2], out_sh[3]),
                            );
                            self.alias_map.insert(out_cname, x_name);
                            return Ok(true);
                        }
                    }
                    // `[1, H, W, C] -> [1, gh, ws_h, gw, ws_w, C]` window grid view.
                    if out_sh.len() == 6
                        && out_sh[0] == 1
                        && out_sh[1] * out_sh[2] * out_sh[3] * out_sh[4] == l_phys
                        && out_sh[5] == c_phys
                    {
                        self.layout.transposed_3d.insert(out_cname.clone());
                        self.layout.win_6d.insert(
                            out_cname.clone(),
                            (out_sh[1], out_sh[2], out_sh[3], out_sh[4], false),
                        );
                        self.alias_map.insert(out_cname, x_name);
                        return Ok(true);
                    }
                    // 5D QKV view `[1, L, 3, H, D]` from transposed_3d `[1, 3*H*D, 1, L]`.
                    if out_sh.len() == 5
                        && out_sh[0] == 1
                        && out_sh[1] == l_phys
                        && out_sh[2] * out_sh[3] * out_sh[4] == c_phys
                    {
                        self.layout.qkv_5d.insert(out_cname, (x, l_phys, out_sh[2], out_sh[3], out_sh[4]));
                        return Ok(true);
                    }
                    // `[1, L, C] -> [1, H, W, C]` (incl. `[1, 1, L, C]`) or `[1, H, W, C] -> [1, L, C]`
                    // or 2D/3D frame chunking `[T, C] -> [G, T/G, C]` (e.g. YamNet `[336, 64] -> [7, 48, 64]`).
                    if (out_sh.len() == 4
                        && out_sh[0] == 1
                        && out_sh[1] * out_sh[2] == l_phys
                        && out_sh[3] == c_phys)
                        || (out_sh.len() == 3
                            && out_sh[0] * out_sh[1] == l_phys
                            && out_sh[2] == c_phys)
                    {
                        self.layout.transposed_3d.insert(out_cname.clone());
                        self.alias_map.insert(out_cname, x_name);
                        return Ok(true);
                    }
                }
                // 4D KV-cache input `[1, H, T, D] -> [H, T, D]` into `multi_head` (each head `[1, D, T]`, `is_t = true`)
                // using Split(axis=1) + exact strided 1xF Conv width-to-channel folding.
                if in_sh.len() == 4
                    && out_sh.len() == 3
                    && in_sh[0] == 1
                    && out_sh[0] == in_sh[1]
                    && out_sh[1] == in_sh[2]
                    && out_sh[2] == in_sh[3]
                {
                    let (h_cnt, t_len, d_dim) = (in_sh[1], in_sh[2], in_sh[3]);
                    let mut rem = d_dim;
                    let mut factors = Vec::new();
                    for f in [4usize, 3, 2] {
                        while rem % f == 0 {
                            factors.push(f);
                            rem /= f;
                        }
                    }
                    if rem == 1 && !factors.is_empty() {
                        let x_dtype = self.graph.tensors[x.0].dtype;
                        let x_quant = self.graph.tensors[x.0].quant.clone();
                        let in_sc = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let out_q = self.qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                            .unwrap_or_else(|| x_quant.clone());
                        let mut raw_heads = Vec::with_capacity(h_cnt);
                        for hi in 0..h_cnt {
                            raw_heads.push(self.graph.add_tensor(
                                format!("{node_name}_kv_h{hi}_raw"),
                                vec![1, 1, t_len, d_dim],
                                x_dtype,
                                x_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            ));
                        }
                        if h_cnt == 1 {
                            raw_heads[0] = x;
                        } else {
                            self.graph.add_node(
                                format!("{node_name}_kv_split"),
                                GraphOp::Split { axis: 1, splits: vec![1; h_cnt] },
                                vec![x],
                                raw_heads.clone(),
                            );
                        }
                        let ws = 1.0f32 / 127.0f32;
                        let mut heads = Vec::with_capacity(h_cnt);
                        for (hi, mut cur) in raw_heads.into_iter().enumerate() {
                            let mut cur_c = 1usize;
                            let mut cur_w = d_dim;
                            for (si, &f) in factors.iter().enumerate() {
                                let next_c = cur_c * f;
                                let next_w = cur_w / f;
                                let is_last = si + 1 == factors.len();
                                let mut w_data = vec![0u8; next_c * cur_c * f];
                                for kx in 0..f {
                                    for ic in 0..cur_c {
                                        let oc = kx * cur_c + ic;
                                        w_data[(oc * cur_c + ic) * f + kx] = 127i8 as u8;
                                    }
                                }
                                let w_tid = self.graph.add_tensor(
                                    format!("{node_name}_kv_h{hi}_s{si}_w"),
                                    vec![next_c, cur_c, 1, f],
                                    DType::Int8,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![ws; next_c],
                                        zps: vec![0; next_c],
                                    },
                                    TensorRole::Constant,
                                    Some(w_data),
                                );
                                let b_tid = self.graph.add_tensor(
                                    format!("{node_name}_kv_h{hi}_s{si}_b"),
                                    vec![next_c],
                                    DType::Int32,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![in_sc * ws; next_c],
                                        zps: vec![0; next_c],
                                    },
                                    TensorRole::Constant,
                                    Some(vec![0u8; next_c * 4]),
                                );
                                let nxt_sh = if is_last {
                                    vec![1, next_c, t_len, 1]
                                } else {
                                    vec![1, next_c, t_len, next_w]
                                };
                                let nxt = self.graph.add_tensor(
                                    format!("{out_cname}_h{hi}_s{si}"),
                                    nxt_sh,
                                    x_dtype,
                                    if is_last { out_q.clone() } else { x_quant.clone() },
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("{node_name}_kv_h{hi}_s{si}"),
                                    GraphOp::Conv {
                                        stride: [1, f as u32],
                                        pads: [0, 0, 0, 0],
                                        group: 1,
                                        dilation: [1, 1],
                                        act: ActKind::None,
                                    },
                                    vec![cur, w_tid, b_tid],
                                    vec![nxt],
                                );
                                cur = nxt;
                                cur_c = next_c;
                                cur_w = next_w;
                            }
                            heads.push(cur);
                        }
                        self.layout.multi_head.insert(out_cname, (heads, true));
                        return Ok(true);
                    }
                }
                let is_spatial_flatten = in_sh.len() == 4
                    && out_sh.len() == 3
                    && in_sh[0] == out_sh[0]
                    && in_sh[1] == out_sh[1]
                    && in_sh[2] * in_sh[3] == out_sh[2];
                let is_spatial_unflatten = in_sh.len() == 3
                    && out_sh.len() == 4
                    && in_sh[0] == out_sh[0]
                    && in_sh[1] == out_sh[1]
                    && in_sh[2] == out_sh[2] * out_sh[3];
                let is_channel_pack_4d = in_sh.len() == 3
                    && out_sh.len() == 4
                    && in_sh[0] == 1
                    && out_sh[0] == 1
                    && in_sh[1] == out_sh[1] * out_sh[2]
                    && in_sh[2] == out_sh[3];
                let is_channel_pack_4d_from_4d = in_sh.len() == 4
                    && out_sh.len() == 4
                    && in_sh[0] == 1
                    && out_sh[0] == 1
                    && in_sh[1] == out_sh[1] * out_sh[2]
                    && in_sh[2] * in_sh[3] == out_sh[3];
                let is_trivial = in_sh == out_sh
                    || is_spatial_flatten
                    || is_spatial_unflatten
                    || is_channel_pack_4d
                    || is_channel_pack_4d_from_4d
                    || (in_sh.len() == 4
                        && in_sh[2] == 1
                        && in_sh[3] == 1
                        && out_sh == vec![in_sh[0], in_sh[1]])
                    || (out_sh.len() == 4
                        && out_sh[2] == 1
                        && out_sh[3] == 1
                        && in_sh == vec![out_sh[0], out_sh[1]]);
                if is_channel_pack_4d || is_channel_pack_4d_from_4d {
                    self.layout.packed_4d.insert(out_cname.clone(), (out_sh[1], out_sh[2], out_sh[3]));
                    if is_channel_pack_4d_from_4d {
                        self.layout.head_spatial.insert(out_cname.clone(), (in_sh[2], in_sh[3]));
                    }
                    self.alias_map.insert(out_cname, x_name);
                } else if is_trivial {
                    if let Some(&p) = self.layout.packed_4d.get(&in0_cname) {
                        self.layout.packed_4d.insert(out_cname.clone(), p);
                    }
                    if let Some(&hs) = self.layout.head_spatial.get(&in0_cname) {
                        self.layout.head_spatial.insert(out_cname.clone(), hs);
                    }
                    self.alias_map.insert(out_cname, x_name);
                } else {
                    bail!(
                        "Unsupported non-trivial {ot} from {:?} to {:?} (node {node_name})",
                        in_sh,
                        out_sh
                    );
                }
            }
            "Slice" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let starts = n
                    .input
                    .get(1)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| attr_ints(n, "starts", &[0]).into_iter().map(|v| v as i32).collect());
                let ends = n
                    .input
                    .get(2)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| attr_ints(n, "ends", &[1]).into_iter().map(|v| v as i32).collect());
                let axes = n
                    .input
                    .get(3)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| attr_ints(n, "axes", &[0]).into_iter().map(|v| v as i32).collect());
                let steps = n
                    .input
                    .get(4)
                    .and_then(|s| self.inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| vec![1; starts.len()]);

                // Zero-copy identity Slice (e.g. starts=[0,0], ends=full_shape, steps=[1,1]).
                {
                    let out_cname = self.canonical_act(&n.output[0]);
                    let in_orig_sh = self.shapes
                        .get(in0_cname.as_str())
                        .or_else(|| self.shapes.get(n.input[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    let out_orig_sh = self.shapes
                        .get(out_cname.as_str())
                        .or_else(|| self.shapes.get(n.output[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    if !in_orig_sh.is_empty()
                        && in_orig_sh == out_orig_sh
                        && starts.iter().all(|&s| s == 0)
                        && steps.iter().all(|&s| s == 1)
                    {
                        let x_name = self.resolve_alias(&n.input[0]);
                        if self.layout.transposed_3d.contains(&in0_cname)
                            || self.layout.transposed_3d.contains(&self.canonical_act(&x_name))
                        {
                            self.layout.transposed_3d.insert(out_cname.clone());
                        }
                        self.alias_map.insert(out_cname, x_name);
                        return Ok(true);
                    }
                }

                // 5D QKV Slice along axis=0 (Q/K/V selector from `[3, 1, H, L, D]` backed by `[1, 3*H*D, 1, L]`).
                if starts.len() == 1 && steps.first().copied().unwrap_or(1) == 1 {
                    if let Some(&(x_tid, l_dim, qkv_cnt, h_dim, d_dim)) = self.layout.qkv_5d.get(&in0_cname) {
                        let raw_ax = axes.first().copied().unwrap_or(0);
                        let ax = if raw_ax < 0 { raw_ax + 5 } else { raw_ax };
                        let st = starts[0].max(0) as usize;
                        let en = (ends[0].max(0) as usize).min(qkv_cnt);
                        if ax == 0 && en == st + 1 {
                            let c_in = qkv_cnt * h_dim * d_dim;
                            let x_dtype = self.graph.tensors[x_tid.0].dtype;
                            let x_quant = self.graph.tensors[x_tid.0].quant.clone();
                            let in_sc = match &x_quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            let out_cname = self.canonical_act(&n.output[0]);
                            let out_q = self.qparams_of(out_cname.as_str())
                                .ok()
                                .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                                .unwrap_or_else(|| x_quant.clone());
                            // If `x_tid` was produced by a 1x1 QKV projection Conv (`ln_out -> 3*H*D`),
                            // slice its weights & bias directly into each head's `[D, base_ic, 1, 1]` Conv!
                            // This eliminates the intermediate `[1, 3*H*D, 1, L]` Conv + requantization and
                            // shrinks every head projection's IC by 3x (e.g. 360 -> 120).
                            let fused_qkv_src = self.graph.tensors[x_tid.0].producer.and_then(|pid| {
                                let pnode = &self.graph.nodes[pid.0];
                                if matches!(
                                    pnode.op,
                                    GraphOp::Conv {
                                        group: 1,
                                        act: ActKind::None,
                                        stride: [1, 1],
                                        pads: [0, 0, 0, 0],
                                        ..
                                    }
                                ) && pnode.inputs.len() >= 3
                                {
                                    let wt = &self.graph.tensors[pnode.inputs[1].0];
                                    let bt = &self.graph.tensors[pnode.inputs[2].0];
                                    if wt.shape.len() == 4
                                        && wt.shape[0] == c_in
                                        && wt.shape[2] == 1
                                        && wt.shape[3] == 1
                                        && wt.const_data.is_some()
                                        && bt.const_data.is_some()
                                    {
                                        return Some((
                                            pnode.inputs[0],
                                            pnode.inputs[1],
                                            pnode.inputs[2],
                                            wt.shape[1],
                                        ));
                                    }
                                }
                                None
                            });
                            let ws = 1.0f32 / 127.0f32;
                            let mut heads = Vec::with_capacity(h_dim);
                            for hi in 0..h_dim {
                                let ch_base = (st * h_dim + hi) * d_dim;
                                let (conv_in, w_tid, b_tid) =
                                    if let Some((base_x, base_w, base_b, base_ic)) = fused_qkv_src {
                                        let bw_raw = self.graph.tensors[base_w.0]
                                            .const_data
                                            .as_deref()
                                            .unwrap()
                                            [ch_base * base_ic..(ch_base + d_dim) * base_ic]
                                            .to_vec();
                                        let bb_raw = self.graph.tensors[base_b.0]
                                            .const_data
                                            .as_deref()
                                            .unwrap()
                                            [ch_base * 4..(ch_base + d_dim) * 4]
                                            .to_vec();
                                        let (w_sc, w_zp) = match &self.graph.tensors[base_w.0].quant {
                                            QuantParam::PerChannel { scales, zps, .. } => (
                                                scales[ch_base..ch_base + d_dim].to_vec(),
                                                zps[ch_base..ch_base + d_dim].to_vec(),
                                            ),
                                            _ => (vec![ws; d_dim], vec![0; d_dim]),
                                        };
                                        let (b_sc, b_zp) = match &self.graph.tensors[base_b.0].quant {
                                            QuantParam::PerChannel { scales, zps, .. } => (
                                                scales[ch_base..ch_base + d_dim].to_vec(),
                                                zps[ch_base..ch_base + d_dim].to_vec(),
                                            ),
                                            _ => (vec![in_sc * ws; d_dim], vec![0; d_dim]),
                                        };
                                        let w_t = self.graph.add_tensor(
                                            format!("{node_name}_qkv{st}_h{hi}_w"),
                                            vec![d_dim, base_ic, 1, 1],
                                            DType::Int8,
                                            QuantParam::PerChannel {
                                                axis: 0,
                                                scales: w_sc,
                                                zps: w_zp,
                                            },
                                            TensorRole::Constant,
                                            Some(bw_raw),
                                        );
                                        let b_t = self.graph.add_tensor(
                                            format!("{node_name}_qkv{st}_h{hi}_b"),
                                            vec![d_dim],
                                            DType::Int32,
                                            QuantParam::PerChannel {
                                                axis: 0,
                                                scales: b_sc,
                                                zps: b_zp,
                                            },
                                            TensorRole::Constant,
                                            Some(bb_raw),
                                        );
                                        (base_x, w_t, b_t)
                                    } else {
                                        let mut w_data = vec![0u8; d_dim * c_in];
                                        for j in 0..d_dim {
                                            w_data[j * c_in + (ch_base + j)] = 127i8 as u8;
                                        }
                                        let w_t = self.graph.add_tensor(
                                            format!("{node_name}_qkv{st}_h{hi}_w"),
                                            vec![d_dim, c_in, 1, 1],
                                            DType::Int8,
                                            QuantParam::PerChannel {
                                                axis: 0,
                                                scales: vec![ws; d_dim],
                                                zps: vec![0; d_dim],
                                            },
                                            TensorRole::Constant,
                                            Some(w_data),
                                        );
                                        let b_t = self.graph.add_tensor(
                                            format!("{node_name}_qkv{st}_h{hi}_b"),
                                            vec![d_dim],
                                            DType::Int32,
                                            QuantParam::PerChannel {
                                                axis: 0,
                                                scales: vec![in_sc * ws; d_dim],
                                                zps: vec![0; d_dim],
                                            },
                                            TensorRole::Constant,
                                            Some(vec![0u8; d_dim * 4]),
                                        );
                                        (x_tid, w_t, b_t)
                                    };
                                let h_tid = self.graph.add_tensor(
                                    format!("{out_cname}_h{hi}"),
                                    vec![1, d_dim, l_dim],
                                    x_dtype,
                                    out_q.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("{node_name}_qkv{st}_h{hi}"),
                                    GraphOp::Conv {
                                        stride: [1, 1],
                                        pads: [0, 0, 0, 0],
                                        group: 1,
                                        dilation: [1, 1],
                                        act: ActKind::None,
                                    },
                                    vec![conv_in, w_tid, b_tid],
                                    vec![h_tid],
                                );
                                heads.push(h_tid);
                            }
                            self.layout.multi_head.insert(out_cname, (heads, true));
                            return Ok(true);
                        }
                    }
                }

                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;

                if starts.len() == 1 && steps.first().copied().unwrap_or(1) == 1 {
                    let st = starts[0].max(0) as usize;
                    let raw_ax = axes.first().copied().unwrap_or(0);
                    let out_cname = self.canonical_act(&n.output[0]);

                    if let Some(&(k_dim, m_dim, s_dim)) = self.layout.packed_4d.get(&in0_cname) {
                        let ax = if raw_ax < 0 { raw_ax + 4 } else { raw_ax };
                        if ax == 2 {
                            let en = (ends[0].max(0) as usize).min(m_dim);
                            let m_out = en.saturating_sub(st);
                            let c_in = k_dim * m_dim;
                            let c_out = k_dim * m_out;
                            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                            self.graph.tensors[y.0].shape = vec![1, c_out, s_dim];
                            self.layout.packed_4d.insert(out_cname, (k_dim, m_out, s_dim));

                            let in_sc = match &self.graph.tensors[x.0].quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            let ws = 1.0f32 / 127.0f32;
                            let mut w_data = vec![0u8; c_out * c_in];
                            for ki in 0..k_dim {
                                for ji in 0..m_out {
                                    w_data[(ki * m_out + ji) * c_in + (ki * m_dim + st + ji)] = 127i8 as u8;
                                }
                            }
                            let w_tid = self.graph.add_tensor(
                                format!("{node_name}_sel_w"),
                                vec![c_out, c_in, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![ws; c_out],
                                    zps: vec![0; c_out],
                                },
                                TensorRole::Constant,
                                Some(w_data),
                            );
                            let b_tid = self.graph.add_tensor(
                                format!("{node_name}_sel_b"),
                                vec![c_out],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![in_sc * ws; c_out],
                                    zps: vec![0; c_out],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; c_out * 4]),
                            );
                            self.graph.add_node(
                                node_name,
                                GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                vec![x, w_tid, b_tid],
                                vec![y],
                            );
                            return Ok(true);
                        }
                    }

                    let x_sh = self.graph.tensors[x.0].shape.clone();
                    let ax = if raw_ax < 0 { raw_ax + x_sh.len() as i32 } else { raw_ax };
                    if (x_sh.len() == 4 || x_sh.len() == 3) && ax == 1 {
                        let c_in = x_sh[1];
                        let en = (ends[0].max(0) as usize).min(c_in);
                        let c_out = en.saturating_sub(st);
                        let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                        let in_sc = match &self.graph.tensors[x.0].quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let ws = 1.0f32 / 127.0f32;
                        let mut w_data = vec![0u8; c_out * c_in];
                        for c in 0..c_out {
                            w_data[c * c_in + (st + c)] = 127i8 as u8;
                        }
                        let w_tid = self.graph.add_tensor(
                            format!("{node_name}_sel_w"),
                            vec![c_out, c_in, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: vec![ws; c_out],
                                zps: vec![0; c_out],
                            },
                            TensorRole::Constant,
                            Some(w_data),
                        );
                        let b_tid = self.graph.add_tensor(
                            format!("{node_name}_sel_b"),
                            vec![c_out],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: vec![in_sc * ws; c_out],
                                zps: vec![0; c_out],
                            },
                            TensorRole::Constant,
                            Some(vec![0u8; c_out * 4]),
                        );
                        self.graph.add_node(
                            node_name,
                            GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: 1,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            vec![x, w_tid, b_tid],
                            vec![y],
                        );
                        return Ok(true);
                    }
                }
                bail!("Unsupported Slice node {node_name} (axes={axes:?}, starts={starts:?}, ends={ends:?})");
            }
            "Cast" | "Identity" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                if let Some(mh) = self.layout.multi_head.get(&in0_cname).cloned() {
                    self.layout.multi_head.insert(out_cname.clone(), mh);
                    if let Some(&sc) = self.layout.multi_head_scale.get(&in0_cname) {
                        self.layout.multi_head_scale.insert(out_cname, sc);
                    }
                } else {
                    let resolved = self.resolve_alias(&n.input[0]);
                    if self.layout.transposed_3d.contains(&in0_cname)
                        || self.layout.transposed_3d.contains(&self.canonical_act(&resolved))
                    {
                        self.layout.transposed_3d.insert(out_cname.clone());
                    }
                    self.alias_map.insert(out_cname, resolved);
                }
            }
            "Constant" => {}
            "Expand" => {
                let out_cname = self.canonical_act(&n.output[0]);
                if let Some(in_vals) = self.resolve_const_f32(&n.input[0]) {
                    let out_sh = self.shapes
                        .get(out_cname.as_str())
                        .or_else(|| self.shapes.get(n.output[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    let numel: usize = out_sh.iter().product();
                    if numel > 0 && !in_vals.is_empty() && numel % in_vals.len() == 0 {
                        let mut bcast = Vec::with_capacity(numel);
                        for _ in 0..(numel / in_vals.len()) {
                            bcast.extend_from_slice(&in_vals);
                        }
                        self.layout.const_tensor_override.insert(out_cname, (bcast, out_sh));
                        return Ok(true);
                    }
                }
                bail!("Unsupported dynamic Expand node {node_name}");
            }
            "Gather" => {
                let out_cname = self.canonical_act(&n.output[0]);
                let raw_axis = attr_int(n, "axis", 0) as i32;
                // Case A: constant table Gather (e.g. ViT position_embedding lookup)
                if let (Some(table_tp), Some(idx_tp)) = (
                    self.inits.get(n.input[0].as_str()),
                    self.inits.get(n.input[1].as_str()),
                ) {
                    let t_dims: Vec<usize> = table_tp.dims.iter().map(|&d| d as usize).collect();
                    let t_vals = extract_floats(table_tp);
                    let idxs = extract_ints(idx_tp);
                    let out_sh = self.shapes
                        .get(out_cname.as_str())
                        .or_else(|| self.shapes.get(n.output[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    let axis = if raw_axis < 0 { raw_axis + t_dims.len() as i32 } else { raw_axis } as usize;
                    if axis == 0 && t_dims.len() == 2 {
                        let row_len = t_dims[1];
                        let mut gathered = Vec::with_capacity(idxs.len() * row_len);
                        for &ix in &idxs {
                            let r = if ix < 0 { (ix + t_dims[0] as i32) as usize } else { ix as usize };
                            gathered.extend_from_slice(&t_vals[r * row_len..(r + 1) * row_len]);
                        }
                        self.layout.const_tensor_override.insert(out_cname, (gathered, out_sh));
                        return Ok(true);
                    }
                }
                let in0_cname = self.canonical_act(&n.input[0]);
                let x_name = self.resolve_alias(&n.input[0]);
                // Case C: Contiguous frame-window Gather on transposed_3d `[G, chunk_h, C]` -> `[B, k, chunk_h, C]`
                // (e.g. YamNet `[7, 48, 64]` with indices `[[0,1],[1,2],...,[5,6]]` -> 6 frames `[1, 1, 96, 64]`).
                if (self.layout.transposed_3d.contains(&in0_cname) || self.layout.transposed_3d.contains(&self.canonical_act(&x_name)))
                    && raw_axis == 0
                {
                    if let Some(idx_tp) = self.inits.get(n.input[1].as_str()) {
                        let idx_dims: Vec<usize> = idx_tp.dims.iter().map(|&d| d as usize).collect();
                        let idx_v = extract_ints(idx_tp);
                        let in_sh_orig = self.shapes
                            .get(in0_cname.as_str())
                            .or_else(|| self.shapes.get(n.input[0].as_str()))
                            .cloned()
                            .unwrap_or_default();
                        if idx_dims.len() == 2 && in_sh_orig.len() == 3 {
                            let (b_cnt, win_k) = (idx_dims[0], idx_dims[1]);
                            let (_g_cnt, chunk_h, c_dim) = (in_sh_orig[0], in_sh_orig[1], in_sh_orig[2]);
                            let contiguous_wins = (0..b_cnt).all(|bi| {
                                (1..win_k).all(|ki| idx_v[bi * win_k + ki] == idx_v[bi * win_k] + ki as i32)
                            });
                            if contiguous_wins {
                                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                                let x_sh = self.graph.tensors[x.0].shape.clone();
                                let t_len = if x_sh.len() == 4 { x_sh[2] * x_sh[3] } else { x_sh[2] };
                                let x_dtype = self.graph.tensors[x.0].dtype;
                                let x_quant = self.graph.tensors[x.0].quant.clone();
                                // Unfold `[1, C, T, 1]` -> `[1, 1, T, C]` via exact ConvTranspose width unfolding.
                                let mut rem = c_dim;
                                let mut factors = Vec::new();
                                for f in [4usize, 3, 2] {
                                    while rem % f == 0 {
                                        factors.push(f);
                                        rem /= f;
                                    }
                                }
                                if rem == 1 && !factors.is_empty() {
                                    let mut cur = x;
                                    let mut cur_c = c_dim;
                                    let mut cur_w = 1usize;
                                    let ws = 1.0f32 / 127.0f32;
                                    for (si, &f) in factors.iter().rev().enumerate() {
                                        let next_c = cur_c / f;
                                        let next_w = cur_w * f;
                                        let cur_sc = match &self.graph.tensors[cur.0].quant {
                                            QuantParam::PerTensor { scale, .. } => *scale,
                                            _ => 1.0,
                                        };
                                        let mut w_data = vec![0u8; cur_c * next_c * f];
                                        for kx in 0..f {
                                            for oc in 0..next_c {
                                                let ic = kx * next_c + oc;
                                                w_data[(ic * next_c + oc) * f + kx] = 127i8 as u8;
                                            }
                                        }
                                        let w_tid = self.graph.add_tensor(
                                            format!("{node_name}_u{si}_w"),
                                            vec![cur_c, next_c, 1, f],
                                            DType::Int8,
                                            QuantParam::PerChannel {
                                                axis: 0,
                                                scales: vec![ws; next_c],
                                                zps: vec![0; next_c],
                                            },
                                            TensorRole::Constant,
                                            Some(w_data),
                                        );
                                        let b_tid = self.graph.add_tensor(
                                            format!("{node_name}_u{si}_b"),
                                            vec![next_c],
                                            DType::Int32,
                                            QuantParam::PerChannel {
                                                axis: 0,
                                                scales: vec![cur_sc * ws; next_c],
                                                zps: vec![0; next_c],
                                            },
                                            TensorRole::Constant,
                                            Some(vec![0u8; next_c * 4]),
                                        );
                                        let nxt = self.graph.add_tensor(
                                            format!("{node_name}_u{si}"),
                                            vec![1, next_c, t_len, next_w],
                                            x_dtype,
                                            x_quant.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        );
                                        self.graph.add_node(
                                            format!("{node_name}_u{si}"),
                                            GraphOp::ConvTranspose {
                                                stride: [1, f as u32],
                                                pads: [0, 0, 0, 0],
                                                group: 1,
                                                dilation: [1, 1],
                                                act: ActKind::None,
                                            },
                                            vec![cur, w_tid, b_tid],
                                            vec![nxt],
                                        );
                                        cur = nxt;
                                        cur_c = next_c;
                                        cur_w = next_w;
                                    }
                                    let win_h = win_k * chunk_h;
                                    let mut batch_outs = Vec::with_capacity(b_cnt);
                                    for bi in 0..b_cnt {
                                        let y0 = (idx_v[bi * win_k] as usize) * chunk_h;
                                        let bt = self.graph.add_tensor(
                                            format!("{out_cname}_b{bi}"),
                                            vec![1, 1, win_h, c_dim],
                                            x_dtype,
                                            x_quant.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        );
                                        self.graph.add_node(
                                            format!("{node_name}_crop_b{bi}"),
                                            GraphOp::SpatialCrop2D {
                                                y0: y0 as u32,
                                                x0: 0,
                                                h: win_h as u32,
                                                w: c_dim as u32,
                                            },
                                            vec![cur],
                                            vec![bt],
                                        );
                                        batch_outs.push(bt);
                                    }
                                    self.layout.batched_tensors.insert(out_cname, batch_outs);
                                    return Ok(true);
                                }
                            }
                        }
                    }
                }
                // Case B: CLS token Gather(x, idx=0, axis=1) on transposed_3d `[1, C, T]` / `[1, C, 1, T]`
                let idx_vals = self.inits.get(n.input[1].as_str()).map(|tp| extract_ints(tp));
                if (self.layout.transposed_3d.contains(&in0_cname) || self.layout.transposed_3d.contains(&self.canonical_act(&x_name)))
                    && raw_axis == 1
                    && idx_vals.as_deref() == Some(&[0])
                {
                    let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    let xsh = self.graph.tensors[x.0].shape.clone();
                    let c_dim = xsh[1];
                    let (mut cur_h, mut cur_w) = if xsh.len() == 4 {
                        (xsh[2], xsh[3])
                    } else {
                        let t_len = xsh[2];
                        let mut bh = 1usize;
                        let mut bw = t_len;
                        let sq = (t_len as f64).sqrt() as usize;
                        for d in (1..=sq).rev() {
                            if t_len % d == 0 {
                                let (h, w) = (d, t_len / d);
                                if w <= 32 {
                                    bh = h;
                                    bw = w;
                                    break;
                                } else if h <= 32 {
                                    bh = w;
                                    bw = h;
                                    break;
                                }
                            }
                        }
                        (bh, bw)
                    };
                    let factor_le7 = |mut v: usize| -> Vec<usize> {
                        let mut out = Vec::new();
                        for f in [7usize, 6, 5, 4, 3, 2] {
                            while v % f == 0 {
                                out.push(f);
                                v /= f;
                            }
                        }
                        if v > 1 { out.push(v); }
                        out
                    };
                    let fh_list = factor_le7(cur_h);
                    let fw_list = factor_le7(cur_w);
                    let steps = fh_list.len().max(fw_list.len()).max(1);
                    let x_dtype = self.graph.tensors[x.0].dtype;
                    let x_quant = self.graph.tensors[x.0].quant.clone();
                    let in_sc = match &x_quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    let ws = 1.0f32 / 127.0f32;
                    let mut cur = x;
                    self.graph.tensors[y.0].shape = vec![1, c_dim, 1, 1];
                    self.layout.transposed_3d.insert(out_cname);
                    for si in 0..steps {
                        let sh = *fh_list.get(si).unwrap_or(&1);
                        let sw = *fw_list.get(si).unwrap_or(&1);
                        cur_h /= sh;
                        cur_w /= sw;
                        let is_last = si + 1 == steps;
                        let nxt = if is_last {
                            y
                        } else {
                            self.graph.add_tensor(
                                format!("{node_name}_cls_s{si}"),
                                vec![1, c_dim, cur_h, cur_w],
                                x_dtype,
                                x_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            )
                        };
                        let w_tid = self.graph.add_tensor(
                            format!("{node_name}_cls_s{si}_w"),
                            vec![c_dim, 1, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel { axis: 0, scales: vec![ws; c_dim], zps: vec![0; c_dim] },
                            TensorRole::Constant,
                            Some(vec![127i8 as u8; c_dim]),
                        );
                        let b_tid = self.graph.add_tensor(
                            format!("{node_name}_cls_s{si}_b"),
                            vec![c_dim],
                            DType::Int32,
                            QuantParam::PerChannel { axis: 0, scales: vec![in_sc * ws; c_dim], zps: vec![0; c_dim] },
                            TensorRole::Constant,
                            Some(vec![0u8; c_dim * 4]),
                        );
                        self.graph.add_node(
                            format!("{node_name}_cls_s{si}"),
                            GraphOp::Conv {
                                stride: [sh as u32, sw as u32],
                                pads: [0, 0, 0, 0],
                                group: c_dim as u32,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            vec![cur, w_tid, b_tid],
                            vec![nxt],
                        );
                        cur = nxt;
                    }
                    return Ok(true);
                }
                bail!("Unsupported Gather node {node_name} (axis={raw_axis})");
            }
            "Split" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let mut splits: Vec<usize> = if let Some(sp_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    if let Some(tp) = self.inits.get(sp_in.as_str()) {
                        extract_ints(tp).into_iter().map(|v| v as usize).collect()
                    } else {
                        Vec::new()
                    }
                } else {
                    attr_ints(n, "split", &[]).into_iter().map(|v| v as usize).collect()
                };

                // Windowed QKV Split along axis=3: `[B, S, H, 3*D] -> Q/K/V [B, S, H, D]`.
                // Extract per-head full `[1, D, H_img, W_img]` once via 1x1 Conv, then SpatialCrop2D
                // each `(wy, wx)` window into `B * H` multi_head slices `[1, D, ws_h, ws_w]` (`is_t = true`).
                if let Some(&(gh, gw, ws_h, ws_w, h_dim, m_dim)) = self.layout.win_qkv_4d.get(&in0_cname) {
                    let ax = if raw_axis < 0 { raw_axis + 4 } else { raw_axis };
                    if ax == 3 {
                        if splits.is_empty() && !n.output.is_empty() {
                            let n_out = n.output.len();
                            let base = m_dim / n_out;
                            let rem = m_dim % n_out;
                            splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                        }
                        let c_in = h_dim * m_dim;
                        let full_h = gh * ws_h;
                        let full_w = gw * ws_w;
                        let x_dtype = self.graph.tensors[x.0].dtype;
                        let x_quant = self.graph.tensors[x.0].quant.clone();
                        let in_sc = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let ws = 1.0f32 / 127.0f32;
                        let mut m_off = 0usize;
                        for (si, (&m_i, out_raw)) in splits.iter().zip(n.output.iter()).enumerate() {
                            let out_cname = self.canonical_act(out_raw);
                            let out_q = self.qparams_of(out_cname.as_str())
                                .ok()
                                .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                                .unwrap_or_else(|| x_quant.clone());
                            let mut full_heads = Vec::with_capacity(h_dim);
                            for hi in 0..h_dim {
                                let mut w_data = vec![0u8; m_i * c_in];
                                for j in 0..m_i {
                                    w_data[j * c_in + (hi * m_dim + m_off + j)] = 127i8 as u8;
                                }
                                let w_tid = self.graph.add_tensor(
                                    format!("{node_name}_s{si}_h{hi}_w"),
                                    vec![m_i, c_in, 1, 1],
                                    DType::Int8,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![ws; m_i],
                                        zps: vec![0; m_i],
                                    },
                                    TensorRole::Constant,
                                    Some(w_data),
                                );
                                let b_tid = self.graph.add_tensor(
                                    format!("{node_name}_s{si}_h{hi}_b"),
                                    vec![m_i],
                                    DType::Int32,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![in_sc * ws; m_i],
                                        zps: vec![0; m_i],
                                    },
                                    TensorRole::Constant,
                                    Some(vec![0u8; m_i * 4]),
                                );
                                let fh = self.graph.add_tensor(
                                    format!("{out_cname}_full_h{hi}"),
                                    vec![1, m_i, full_h, full_w],
                                    x_dtype,
                                    out_q.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("{node_name}_s{si}_h{hi}"),
                                    GraphOp::Conv {
                                        stride: [1, 1],
                                        pads: [0, 0, 0, 0],
                                        group: 1,
                                        dilation: [1, 1],
                                        act: ActKind::None,
                                    },
                                    vec![x, w_tid, b_tid],
                                    vec![fh],
                                );
                                full_heads.push(fh);
                            }
                            let mut slices = Vec::with_capacity(gh * gw * h_dim);
                            for wy in 0..gh {
                                for wx in 0..gw {
                                    let wi = wy * gw + wx;
                                    for (hi, &fh) in full_heads.iter().enumerate() {
                                        let wh = self.graph.add_tensor(
                                            format!("{out_cname}_w{wi}_h{hi}"),
                                            vec![1, m_i, ws_h, ws_w],
                                            x_dtype,
                                            out_q.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        );
                                        self.graph.add_node(
                                            format!("{node_name}_s{si}_w{wi}_h{hi}_crop"),
                                            GraphOp::SpatialCrop2D {
                                                y0: (wy * ws_h) as u32,
                                                x0: (wx * ws_w) as u32,
                                                h: ws_h as u32,
                                                w: ws_w as u32,
                                            },
                                            vec![fh],
                                            vec![wh],
                                        );
                                        slices.push(wh);
                                    }
                                }
                            }
                            self.layout.multi_head.insert(out_cname.clone(), (slices, true));
                            self.layout.win_multi_head.insert(out_cname, (gh, gw, ws_h, ws_w, h_dim));
                            m_off += m_i;
                        }
                        return Ok(true);
                    }
                }

                // Multi-head packed_4d Split along axis=2 (e.g. QKV [1, H, 128, 400] -> Q/K/V [1, H, 32/32/64, 400]).
                if let Some(&(h_dim, m_dim, s_dim)) = self.layout.packed_4d.get(&in0_cname) {
                    let ax = if raw_axis < 0 { raw_axis + 4 } else { raw_axis };
                    if ax == 2 {
                        if splits.is_empty() && !n.output.is_empty() {
                            let n_out = n.output.len();
                            let base = m_dim / n_out;
                            let rem = m_dim % n_out;
                            splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                        }
                        let c_in = h_dim * m_dim;
                        let x_dtype = self.graph.tensors[x.0].dtype;
                        let x_quant = self.graph.tensors[x.0].quant.clone();
                        let in_sc = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let sp_hw = self.layout.head_spatial.get(&in0_cname).copied();
                        let ws = 1.0f32 / 127.0f32;
                        let mut m_off = 0usize;
                        for (si, (&m_i, out_raw)) in splits.iter().zip(n.output.iter()).enumerate() {
                            let out_cname = self.canonical_act(out_raw);
                            let out_q = self.qparams_of(out_cname.as_str())
                                .ok()
                                .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                                .unwrap_or_else(|| x_quant.clone());
                            let mut heads = Vec::with_capacity(h_dim);
                            for hi in 0..h_dim {
                                let head_sh = if let Some((hh, hw)) = sp_hw {
                                    vec![1, m_i, hh, hw]
                                } else {
                                    vec![1, m_i, s_dim]
                                };
                                let mut w_data = vec![0u8; m_i * c_in];
                                for j in 0..m_i {
                                    w_data[j * c_in + (hi * m_dim + m_off + j)] = 127i8 as u8;
                                }
                                let w_tid = self.graph.add_tensor(
                                    format!("{node_name}_s{si}_h{hi}_w"),
                                    vec![m_i, c_in, 1, 1],
                                    DType::Int8,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![ws; m_i],
                                        zps: vec![0; m_i],
                                    },
                                    TensorRole::Constant,
                                    Some(w_data),
                                );
                                let b_tid = self.graph.add_tensor(
                                    format!("{node_name}_s{si}_h{hi}_b"),
                                    vec![m_i],
                                    DType::Int32,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![in_sc * ws; m_i],
                                        zps: vec![0; m_i],
                                    },
                                    TensorRole::Constant,
                                    Some(vec![0u8; m_i * 4]),
                                );
                                let h_tid = self.graph.add_tensor(
                                    format!("{out_cname}_h{hi}"),
                                    head_sh,
                                    x_dtype,
                                    out_q.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("{node_name}_s{si}_h{hi}"),
                                    GraphOp::Conv {
                                        stride: [1, 1],
                                        pads: [0, 0, 0, 0],
                                        group: 1,
                                        dilation: [1, 1],
                                        act: ActKind::None,
                                    },
                                    vec![x, w_tid, b_tid],
                                    vec![h_tid],
                                );
                                heads.push(h_tid);
                            }
                            self.layout.multi_head.insert(out_cname, (heads, false));
                            m_off += m_i;
                        }
                        return Ok(true);
                    }
                }

                let mut outs = Vec::with_capacity(n.output.len());
                for o in &n.output {
                    outs.push(self.get_act(o, TensorRole::Intermediate)?);
                }
                let x_is_t3d = self.layout.transposed_3d.contains(&in0_cname)
                    || self.layout.transposed_3d.contains(&self.canonical_act(&x_name));
                let rank = self.graph.tensors[x.0].shape.len() as i32;
                let mut axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                if x_is_t3d && axis == 2 {
                    axis = 1;
                    let t_len = self.graph.tensors[x.0].shape[2];
                    if splits.is_empty() && !outs.is_empty() {
                        let dim = self.graph.tensors[x.0].shape[1];
                        let n_out = outs.len();
                        let base = dim / n_out;
                        let rem = dim % n_out;
                        splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                    }
                    for (&o_tid, (&sp, o_raw)) in
                        outs.iter().zip(splits.iter().zip(n.output.iter()))
                    {
                        self.graph.tensors[o_tid.0].shape = vec![1, sp, t_len];
                        self.layout.transposed_3d.insert(self.canonical_act(o_raw));
                    }
                } else if splits.is_empty() && !outs.is_empty() {
                    let dim = self.graph.tensors[x.0].shape[axis as usize];
                    let n_out = outs.len();
                    let base = dim / n_out;
                    let rem = dim % n_out;
                    splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                }
                self.graph.add_node(
                    node_name,
                    GraphOp::Split { axis, splits },
                    vec![x],
                    outs,
                );
            }
            "Transpose" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                let out_cname = self.canonical_act(&n.output[0]);
                let perm: Vec<usize> = attr_ints(n, "perm", &[])
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                if let Some(&qkv) = self.layout.qkv_5d.get(&in0_cname) {
                    if perm == [2, 0, 3, 1, 4] {
                        self.layout.qkv_5d.insert(out_cname, qkv);
                        return Ok(true);
                    }
                }
                if let Some(&(gh, ws_h, gw, ws_w, is_part)) = self.layout.win_6d.get(&in0_cname) {
                    if perm == [0, 1, 3, 2, 4, 5] {
                        let x_name = self.resolve_alias(&n.input[0]);
                        self.layout.transposed_3d.insert(out_cname.clone());
                        self.layout.win_6d.insert(out_cname.clone(), (gh, ws_h, gw, ws_w, !is_part));
                        self.alias_map.insert(out_cname, x_name);
                        return Ok(true);
                    }
                }
                if let Some((heads, is_t)) = self.layout.multi_head.get(&in0_cname).cloned() {
                    if perm == [0, 1, 3, 2] || perm == [0, 2, 1] || perm == [0, 2, 3, 1] {
                        if let Some(&sc) = self.layout.multi_head_scale.get(&in0_cname) {
                            self.layout.multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        if let Some(&wm) = self.layout.win_multi_head.get(&in0_cname) {
                            self.layout.win_multi_head.insert(out_cname.clone(), wm);
                        }
                        self.layout.multi_head.insert(out_cname, (heads, !is_t));
                        return Ok(true);
                    }
                    if perm == [0, 2, 1, 3] {
                        // Head-merge or head-axis swap `[B, H, L, D] <-> [B, L, H, D]`; handled directly by downstream ops.
                        if let Some(&sc) = self.layout.multi_head_scale.get(&in0_cname) {
                            self.layout.multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        if let Some(&wm) = self.layout.win_multi_head.get(&in0_cname) {
                            self.layout.win_multi_head.insert(out_cname.clone(), wm);
                        }
                        self.layout.multi_head.insert(out_cname, (heads, is_t));
                        return Ok(true);
                    }
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let x_sh = self.graph.tensors[x.0].shape.clone();
                let x_is_t3d = self.layout.transposed_3d.contains(&in0_cname)
                    || self.layout.transposed_3d.contains(&self.canonical_act(&x_name));
                // Zero-copy swap of unit batch dim: [1, T, C] <-> [T, 1, C].
                if perm == [1, 0, 2] && x_sh.len() == 3 && (x_sh[0] == 1 || x_sh[1] == 1) {
                    if x_is_t3d {
                        self.layout.transposed_3d.insert(out_cname.clone());
                    }
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                // Zero-copy exit from transposed_3d: `[1, 1, L, C]` (physical `[1, C, 1, L]`)
                // with `perm = [0, 3, 1, 2]` becomes `[1, C, 1, L]`.
                if x_is_t3d && perm == [0, 3, 1, 2] {
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                // Zero-copy exit from transposed_3d: logical `[1, T, C]` (physical `[1, C, T]`)
                // with `perm = [0, 2, 1]` becomes `[1, C, T]`.
                if x_is_t3d && perm == [0, 2, 1] {
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                // Zero-copy entry into transposed_3d: `[1, C, L]` (or `[1, C, 1, L]` / `[1, C, L, 1]`)
                // with `perm = [0, 2, 1]` becomes logical `[1, L, C]`.
                // Note: do NOT mutate 4D `[1, C, L, 1]` shape in-place, because a producing
                // 1D Conv+Act needs output shape `[1, C, L, 1]` (not factored `[1, C, H, W]`)!
                let in0_orig_is_3d_flat = x_sh.len() == 4
                    && self.shapes
                        .get(in0_cname.as_str())
                        .or_else(|| self.shapes.get(n.input[0].as_str()))
                        .is_some_and(|s| {
                            s.len() == 3 && s[0] == 1 && s[1] == x_sh[1] && s[2] == x_sh[2] * x_sh[3]
                        });
                if !x_is_t3d
                    && perm == [0, 2, 1]
                    && x_sh[0] == 1
                    && (x_sh.len() == 3
                        || (x_sh.len() == 4 && (x_sh[2] == 1 || x_sh[3] == 1))
                        || in0_orig_is_3d_flat)
                {
                    if x_sh.len() == 3 && x_sh[2] <= 64 {
                        self.graph.tensors[x.0].shape = vec![1, x_sh[1], 1, x_sh[2]];
                    }
                    self.layout.transposed_3d.insert(out_cname.clone());
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let p = if perm.is_empty() {
                    (0..self.graph.tensors[x.0].shape.len()).rev().collect()
                } else {
                    perm
                };
                self.graph.add_node(node_name, GraphOp::Transpose { perm: p }, vec![x], vec![y]);
            }
            "Concat" => {
                let raw_axis = attr_int(n, "axis", 1) as i32;
                let out_cname = self.canonical_act(&n.output[0]);
                // Multi-head sequence-axis Concat (e.g. KV-cache `[H, T_prev, D] + [H, 1, D] -> [H, T_prev+1, D]`).
                let all_mh = !n.input.is_empty()
                    && n.input.iter().all(|inp| self.layout.multi_head.contains_key(&self.canonical_act(inp)));
                if all_mh && raw_axis == 1 {
                    let first_mh = self.layout.multi_head[&self.canonical_act(&n.input[0])].clone();
                    let h_cnt = first_mh.0.len();
                    let all_t = n
                        .input
                        .iter()
                        .all(|inp| {
                            let m = &self.layout.multi_head[&self.canonical_act(inp)];
                            m.0.len() == h_cnt && m.1
                        });
                    if all_t {
                        let out_q = self.qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                            .unwrap_or_else(|| self.graph.tensors[first_mh.0[0].0].quant.clone());
                        let h_dtype = self.graph.tensors[first_mh.0[0].0].dtype;
                        let d_dim = self.graph.tensors[first_mh.0[0].0].shape[1];
                        let t_tot: usize = n
                            .input
                            .iter()
                            .map(|inp| {
                                let sh = &self.graph.tensors[self.layout.multi_head[&self.canonical_act(inp)].0[0].0].shape;
                                if sh.len() == 4 { sh[2] * sh[3] } else { sh[2] }
                            })
                            .sum();
                        let mut out_heads = Vec::with_capacity(h_cnt);
                        for hi in 0..h_cnt {
                            let h_ins: Vec<TensorId> = n
                                .input
                                .iter()
                                .map(|inp| self.layout.multi_head[&self.canonical_act(inp)].0[hi])
                                .collect();
                            let oh = self.graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                vec![1, d_dim, t_tot],
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            self.graph.add_node(
                                format!("{node_name}_h{hi}"),
                                GraphOp::Concat { axis: 2 },
                                h_ins,
                                vec![oh],
                            );
                            out_heads.push(oh);
                        }
                        self.layout.multi_head.insert(out_cname, (out_heads, true));
                        return Ok(true);
                    }
                }
                // Prepend constant CLS token `[1, 1, C]` to transposed_3d `[1, C, 1, T]` (e.g. CLIP ViT).
                if n.input.len() == 2 && raw_axis == 1 {
                    let c0 = self.canonical_act(&n.input[0]);
                    let c1 = self.canonical_act(&n.input[1]);
                    let cls_pair = if let Some(ct) = self.layout.const_tensor_override.get(&c0).cloned() {
                        Some((ct, &n.input[1], true))
                    } else if let Some(ct) = self.layout.const_tensor_override.get(&c1).cloned() {
                        Some((ct, &n.input[0], false))
                    } else {
                        None
                    };
                    if let Some(((cls_vals, cls_dims), act_raw, cls_first)) = cls_pair {
                        let act_cname = self.canonical_act(act_raw);
                        let act_name = self.resolve_alias(act_raw);
                        if (self.layout.transposed_3d.contains(&act_cname)
                            || self.layout.transposed_3d.contains(&self.canonical_act(&act_name)))
                            && cls_dims.len() == 3
                            && cls_dims[0] == 1
                            && cls_dims[1] == 1
                        {
                            let act_tid = self.get_act(&act_name, TensorRole::Intermediate)?;
                            let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                            let ash = self.graph.tensors[act_tid.0].shape.clone();
                            let c_dim = ash[1];
                            if cls_dims[2] == c_dim {
                                let t_act = if ash.len() == 4 { ash[2] * ash[3] } else { ash[2] };
                                let (mut cur_h, mut cur_w) = if ash.len() == 4 {
                                    (ash[2], ash[3])
                                } else {
                                    (1, t_act)
                                };
                                let factor_le7 = |mut v: usize| -> Vec<usize> {
                                    let mut out = Vec::new();
                                    for f in [7usize, 6, 5, 4, 3, 2] {
                                        while v % f == 0 {
                                            out.push(f);
                                            v /= f;
                                        }
                                    }
                                    if v > 1 { out.push(v); }
                                    out
                                };
                                let fh_list = factor_le7(cur_h);
                                let fw_list = factor_le7(cur_w);
                                let steps = fh_list.len().max(fw_list.len()).max(1);
                                let a_dtype = self.graph.tensors[act_tid.0].dtype;
                                let a_quant = self.graph.tensors[act_tid.0].quant.clone();
                                let y_quant = self.graph.tensors[y.0].quant.clone();
                                let in_sc = match &a_quant {
                                    QuantParam::PerTensor { scale, .. } => *scale,
                                    _ => 1.0,
                                };
                                let ws = 1.0f32 / 127.0f32;
                                let mut cur = act_tid;
                                for si in 0..steps {
                                    let sh = *fh_list.get(si).unwrap_or(&1);
                                    let sw = *fw_list.get(si).unwrap_or(&1);
                                    cur_h /= sh;
                                    cur_w /= sw;
                                    let is_last = si + 1 == steps;
                                    let w_vals = if is_last { vec![0u8; c_dim] } else { vec![127i8 as u8; c_dim] };
                                    let bs = (in_sc * ws).max(1e-12);
                                    let mut b_bytes = Vec::with_capacity(c_dim * 4);
                                    if is_last {
                                        for &cv in &cls_vals {
                                            let bq = ((cv as f64) / (bs as f64))
                                                .round()
                                                .clamp(i32::MIN as f64, i32::MAX as f64)
                                                as i32;
                                            b_bytes.extend_from_slice(&bq.to_le_bytes());
                                        }
                                    } else {
                                        b_bytes.resize(c_dim * 4, 0);
                                    }
                                    let w_tid = self.graph.add_tensor(
                                        format!("{node_name}_clsgen_s{si}_w"),
                                        vec![c_dim, 1, 1, 1],
                                        DType::Int8,
                                        QuantParam::PerChannel { axis: 0, scales: vec![ws; c_dim], zps: vec![0; c_dim] },
                                        TensorRole::Constant,
                                        Some(w_vals),
                                    );
                                    let b_tid = self.graph.add_tensor(
                                        format!("{node_name}_clsgen_s{si}_b"),
                                        vec![c_dim],
                                        DType::Int32,
                                        QuantParam::PerChannel { axis: 0, scales: vec![bs; c_dim], zps: vec![0; c_dim] },
                                        TensorRole::Constant,
                                        Some(b_bytes),
                                    );
                                    let nxt = self.graph.add_tensor(
                                        format!("{node_name}_clsgen_s{si}"),
                                        vec![1, c_dim, cur_h, cur_w],
                                        a_dtype,
                                        if is_last { y_quant.clone() } else { a_quant.clone() },
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    self.graph.add_node(
                                        format!("{node_name}_clsgen_s{si}"),
                                        GraphOp::Conv {
                                            stride: [sh as u32, sw as u32],
                                            pads: [0, 0, 0, 0],
                                            group: c_dim as u32,
                                            dilation: [1, 1],
                                            act: ActKind::None,
                                        },
                                        vec![cur, w_tid, b_tid],
                                        vec![nxt],
                                    );
                                    cur = nxt;
                                }
                                let t_tot = t_act + 1;
                                self.graph.tensors[y.0].shape = if t_tot <= 64 {
                                    vec![1, c_dim, 1, t_tot]
                                } else {
                                    vec![1, c_dim, t_tot]
                                };
                                self.layout.transposed_3d.insert(out_cname);
                                let cat_ins = if cls_first { vec![cur, act_tid] } else { vec![act_tid, cur] };
                                self.graph.add_node(node_name, GraphOp::Concat { axis: 2 }, cat_ins, vec![y]);
                                return Ok(true);
                            }
                        }
                    }
                }
                let mut ins = Vec::with_capacity(n.input.len());
                let mut packed_branches: Vec<(usize, usize, usize)> = Vec::new();
                for inp in &n.input {
                    if let Some(&p) = self.layout.packed_4d.get(&self.canonical_act(inp)) {
                        packed_branches.push(p);
                    }
                    let resolved = self.resolve_alias(inp);
                    ins.push(self.get_act(&resolved, TensorRole::Intermediate)?);
                }
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let y_rank = self.graph.tensors[y.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + y_rank } else { raw_axis };

                let all_transposed_3d = !n.input.is_empty()
                    && n.input
                        .iter()
                        .all(|inp| self.layout.transposed_3d.contains(&self.canonical_act(inp)));
                if all_transposed_3d && axis == 1 {
                    let k_dim = self.graph.tensors[ins[0].0].shape[1];
                    let n_tot: usize = ins.iter().map(|&t| self.graph.tensors[t.0].shape[2]).sum();
                    self.graph.tensors[y.0].shape = vec![1, k_dim, n_tot];
                    self.layout.transposed_3d.insert(self.canonical_act(&n.output[0]));
                    self.graph.add_node(node_name, GraphOp::Concat { axis: 2 }, ins, vec![y]);
                } else if packed_branches.len() == ins.len() && !packed_branches.is_empty() && axis == 2 {
                    // Interleave packed `(K, M_i, S)` branches along M into `[1, K * sum(M_i), S]`.
                    let k_dim = packed_branches[0].0;
                    let s_dim = packed_branches[0].2;
                    let m_tot: usize = packed_branches.iter().map(|p| p.1).sum();
                    let c_tot = k_dim * m_tot;
                    self.graph.tensors[y.0].shape = vec![1, c_tot, s_dim];
                    self.layout.packed_4d.insert(self.canonical_act(&n.output[0]), (k_dim, m_tot, s_dim));

                    let y_dtype = self.graph.tensors[y.0].dtype;
                    let y_quant = self.graph.tensors[y.0].quant.clone();
                    let ws = 1.0f32 / 127.0f32;
                    let mut m_off = 0usize;
                    let mut scattered = Vec::with_capacity(ins.len());
                    for (bi, (&in_tid, &(_, m_i, _))) in
                        ins.iter().zip(packed_branches.iter()).enumerate()
                    {
                        let c_in = k_dim * m_i;
                        let in_sc = match &self.graph.tensors[in_tid.0].quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let mut w_data = vec![0u8; c_tot * c_in];
                        for ki in 0..k_dim {
                            for ji in 0..m_i {
                                w_data[(ki * m_tot + m_off + ji) * c_in + (ki * m_i + ji)] =
                                    127i8 as u8;
                            }
                        }
                        let w_tid = self.graph.add_tensor(
                            format!("{node_name}_pcat{bi}_w"),
                            vec![c_tot, c_in, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: vec![ws; c_tot],
                                zps: vec![0; c_tot],
                            },
                            TensorRole::Constant,
                            Some(w_data),
                        );
                        let b_tid = self.graph.add_tensor(
                            format!("{node_name}_pcat{bi}_b"),
                            vec![c_tot],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: vec![in_sc * ws; c_tot],
                                zps: vec![0; c_tot],
                            },
                            TensorRole::Constant,
                            Some(vec![0u8; c_tot * 4]),
                        );
                        let sc_out = self.graph.add_tensor(
                            format!("{node_name}_pcat{bi}_out"),
                            vec![1, c_tot, s_dim],
                            y_dtype,
                            y_quant.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        self.graph.add_node(
                            format!("{node_name}_pcat{bi}"),
                            GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: 1,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            vec![in_tid, w_tid, b_tid],
                            vec![sc_out],
                        );
                        scattered.push(sc_out);
                        m_off += m_i;
                    }
                    let mut acc = scattered[0];
                    for (ai, &rhs) in scattered[1..].iter().enumerate() {
                        let is_last = ai + 1 == scattered.len() - 1;
                        let add_out = if is_last {
                            y
                        } else {
                            self.graph.add_tensor(
                                format!("{node_name}_psum{ai}"),
                                vec![1, c_tot, s_dim],
                                y_dtype,
                                y_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            )
                        };
                        self.graph.add_node(
                            format!("{node_name}_psum{ai}"),
                            GraphOp::Add,
                            vec![acc, rhs],
                            vec![add_out],
                        );
                        acc = add_out;
                    }
                } else {
                    self.graph.add_node(node_name, GraphOp::Concat { axis }, ins, vec![y]);
                }
            }
            "Resize" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let out_cname = self.canonical_act(&n.output[0]);
                let xsh = self.graph.tensors[x.0].shape.clone();
                let ysh = self.shapes
                    .get(out_cname.as_str())
                    .or_else(|| self.shapes.get(n.output[0].as_str()))
                    .cloned()
                    .unwrap_or_default();
                let sh = if xsh.len() == 4 && ysh.len() == 4 && xsh[2] > 0 {
                    (ysh[2] / xsh[2]).max(1) as u32
                } else {
                    2
                };
                let sw = if xsh.len() == 4 && ysh.len() == 4 && xsh[3] > 0 {
                    (ysh[3] / xsh[3]).max(1) as u32
                } else {
                    2
                };
                if sh == 1 && sw == 1 && xsh == ysh {
                    self.alias_map.insert(out_cname, x_name);
                    return Ok(true);
                }
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                self.graph.add_node(
                    node_name,
                    GraphOp::ResizeNearest {
                        scale_h: sh,
                        scale_w: sw,
                    },
                    vec![x],
                    vec![y],
                );
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
