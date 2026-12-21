// SPDX-License-Identifier: AGPL-3.0-only
//! General N-D Tensor View & Layout Lowering (`lower_nd_views`).
//!
//! Lowers arbitrary N-D `Graph IR` (6D Swin/TinyViT window grids, 5D packed QKV, 4D multi-head
//! & channel-packed tensors, 3D NLC `[1, T, C]` sequence graphs, N-D `Slice`/`Gather`/`Split`/
//! `Concat`/`Reshape`/`Transpose`/`MatMul`/`Softmax`/`Add`/`Mul`/`LayerNorm`/`Gelu`) into 4D
//! `NC1HWC2`-ready `Graph IR`.
//!
//! All N-D view tracking is strictly local to this pass (`enum NdView`) — the ONNX frontend
//! emits pure 1-to-1 N-D `GraphOp`s with zero layout side-tables.

use crate::ir::graph::{
    ActKind, DType, Graph, GraphNode, GraphOp, LogicalLayout, NodeId, QuantParam, TensorId,
    TensorRole,
};
use anyhow::{bail, Result};
use std::collections::HashMap;

/// Algebraic representation of how a logical N-D `GraphTensor` is physically backed during
/// N-D -> 4D lowering.
#[derive(Clone, Debug)]
enum NdView {
    /// Standard tensor in physical NCHW/NCT order.
    Direct(TensorId),
    /// 3D `[1, T, C]` / `[T, 1, C]` (or windowed `[B, S, C]`) stored physically as `[1, C, T]`
    /// (or `[1, C, H, W]`). `win_grid` records `(gh, gw, ws_h, ws_w)` when representing a spatial
    /// window partition backed by full-frame `[1, C, gh*ws_h, gw*ws_w]`.
    Nlc {
        tid: TensorId,
        win_grid: Option<(usize, usize, usize, usize)>,
    },
    /// 4D channel-packed `[1, K, M, S]` stored physically as `[1, K*M, S]` (with optional `(H, W)`).
    Packed4d {
        tid: TensorId,
        k: usize,
        m: usize,
        s: usize,
        spatial: Option<(usize, usize)>,
    },
    /// Multi-head `[1, H, M, S]` / `[H, M, S]` / `[B*H, M, S]` stored as `Vec<TensorId>` of per-head
    /// 3D/4D tensors, plus lazy transpose (`is_t`) and deferred scalar `scale` (fused into `MatMul`).
    MultiHead {
        heads: Vec<TensorId>,
        is_t: bool,
        scale: f32,
        win: Option<(usize, usize, usize, usize, usize)>, // (gh, gw, ws_h, ws_w, h_heads)
    },
    /// 5D packed QKV `[1, L, qkv, H, D]` / `[qkv, 1, H, L, D]` backed by `[1, qkv*H*D, 1, L]`.
    Qkv5d {
        tid: TensorId,
        l: usize,
        qkv: usize,
        h: usize,
        d: usize,
    },
    /// 6D spatial window grid `[1, gh, ws_h, gw, ws_w, C]` backed by `[1, C, gh*ws_h, gw*ws_w]`.
    Win6d {
        tid: TensorId,
        gh: usize,
        ws_h: usize,
        gw: usize,
        ws_w: usize,
        is_part: bool,
    },
    /// 4D windowed QKV `[gh*gw, ws_h*ws_w, H, M]` backed by `[1, H*M, gh*ws_h, gw*ws_w]`.
    WinQkv4d {
        tid: TensorId,
        gh: usize,
        gw: usize,
        ws_h: usize,
        ws_w: usize,
        h: usize,
        m: usize,
    },
}

impl NdView {
    fn tid(&self) -> Option<TensorId> {
        match *self {
            NdView::Direct(t)
            | NdView::Nlc { tid: t, .. }
            | NdView::Packed4d { tid: t, .. }
            | NdView::Qkv5d { tid: t, .. }
            | NdView::Win6d { tid: t, .. }
            | NdView::WinQkv4d { tid: t, .. } => Some(t),
            NdView::MultiHead { .. } => None,
        }
    }

    fn is_nlc(&self) -> bool {
        matches!(self, NdView::Nlc { .. })
    }
}

fn quantize_f32_asym_i8(vals: &[f32]) -> (Vec<u8>, f32, i32) {
    let mut mn = f32::INFINITY;
    let mut mx = f32::NEG_INFINITY;
    for &v in vals {
        if v < mn {
            mn = v;
        }
        if v > mx {
            mx = v;
        }
    }
    if !mn.is_finite() || !mx.is_finite() {
        return (vec![0u8; vals.len()], 1.0 / 127.0, 0);
    }
    mn = mn.min(0.0);
    mx = mx.max(0.0);
    let sc = ((mx - mn) / 255.0).max(1e-7);
    let zp = (-128.0 - mn / sc).round().clamp(-128.0, 127.0) as i32;
    let data = vals
        .iter()
        .map(|&v| ((v / sc).round() as i32 + zp).clamp(-128, 127) as i8 as u8)
        .collect();
    (data, sc, zp)
}

fn const_f32_vals(graph: &Graph, tid: TensorId) -> Option<(Vec<f32>, Vec<usize>)> {
    let t = &graph.tensors[tid.0];
    if t.role != TensorRole::Constant || t.dtype != DType::Fp32 {
        return None;
    }
    let raw = t.const_data.as_deref()?;
    if raw.len() % 4 != 0 {
        return None;
    }
    let vals: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Some((vals, t.shape.clone()))
}

fn factor_le7(mut v: usize) -> Option<Vec<usize>> {
    if v == 0 {
        return None;
    }
    if v == 1 {
        return Some(Vec::new());
    }
    let mut factors = Vec::new();
    for f in [7usize, 5, 4, 3, 2] {
        while v % f == 0 {
            factors.push(f);
            v /= f;
        }
    }
    if v == 1 {
        Some(factors)
    } else {
        None
    }
}

/// Emit `ConvTranspose(1xF, s=[1,F])` width unfolding `[1, C, H, 1] -> [1, 1, H, C]`.
fn emit_width_unfold(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    mut cur: TensorId,
    c_dim: usize,
    t_len: usize,
    factors: &[usize],
    out_quant: &QuantParam,
    tag: &str,
) -> TensorId {
    if graph.tensors[cur.0].shape.len() == 3 {
        graph.tensors[cur.0].shape = vec![1, c_dim, t_len, 1];
    }
    let ws = 1.0f32 / 127.0f32;
    let dtype = graph.tensors[cur.0].dtype;
    let mut cur_c = c_dim;
    let mut cur_w = 1usize;
    for (si, &f) in factors.iter().rev().enumerate() {
        let next_c = cur_c / f;
        let next_w = cur_w * f;
        let cur_sc = graph.tensor_scale(cur);
        let mut w_data = vec![0u8; cur_c * next_c * f];
        for kx in 0..f {
            for oc in 0..next_c {
                let ic = kx * next_c + oc;
                w_data[(ic * next_c + oc) * f + kx] = 127i8 as u8;
            }
        }
        let w_scales = vec![ws; next_c];
        let w_tid = graph.add_weight_i8(
            format!("{tag}_u{si}_w"),
            vec![cur_c, next_c, 1, f],
            w_scales.clone(),
            w_data,
        );
        let b_tid = graph.add_zero_bias(format!("{tag}_u{si}_b"), cur_sc, &w_scales);
        let nxt = graph.add_intermediate(
            format!("{tag}_u{si}"),
            vec![1, next_c, t_len, next_w],
            dtype,
            out_quant.clone(),
        );
        push_node(
            out_nodes,
            format!("{tag}_u{si}"),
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
    cur
}

fn push_node(
    out_nodes: &mut Vec<GraphNode>,
    name: String,
    op: GraphOp,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
) -> NodeId {
    let id = NodeId(out_nodes.len());
    out_nodes.push(GraphNode {
        id,
        name,
        op,
        inputs,
        outputs,
        dead: false,
    });
    id
}

fn push_selector_conv1x1(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    name: String,
    x: TensorId,
    y: TensorId,
    oc: usize,
    ic: usize,
    w_data: Vec<u8>,
) {
    let ws = 1.0f32 / 127.0f32;
    let in_sc = graph.tensor_scale(x);
    let w_scales = vec![ws; oc];
    let w_tid = graph.add_weight_i8(format!("{name}_w"), vec![oc, ic, 1, 1], w_scales.clone(), w_data);
    let b_tid = graph.add_zero_bias(format!("{name}_b"), in_sc, &w_scales);
    push_node(
        out_nodes,
        name,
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
}

fn push_affine_dwconv1x1(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    name: String,
    x: TensorId,
    y: TensorId,
    w_f: &[f32],
    b_f: &[f32],
) {
    let c = w_f.len();
    let in_sc = graph.tensor_scale(x);
    let mut w_q = vec![0u8; c];
    let mut w_scales = vec![0.0f32; c];
    let mut b_bytes = Vec::with_capacity(c * 4);
    let mut b_scales = vec![0.0f32; c];
    for ch in 0..c {
        let wf = w_f[ch];
        let ws = (wf.abs() / 127.0).max(1e-7);
        w_q[ch] = (wf / ws).round().clamp(-127.0, 127.0) as i8 as u8;
        w_scales[ch] = ws;
        let bs = (in_sc * ws).max(1e-12);
        b_scales[ch] = bs;
        let bf = b_f.get(ch).copied().unwrap_or(0.0);
        let bq = ((bf as f64) / (bs as f64)).round() as i32;
        b_bytes.extend_from_slice(&bq.to_le_bytes());
    }
    let w_tid = graph.add_weight_i8(format!("{name}_w"), vec![c, 1, 1, 1], w_scales, w_q);
    let b_tid = graph.add_bias_i32(format!("{name}_b"), b_scales, b_bytes);
    push_node(
        out_nodes,
        name,
        GraphOp::Conv {
            stride: [1, 1],
            pads: [0, 0, 0, 0],
            group: c as u32,
            dilation: [1, 1],
            act: ActKind::None,
        },
        vec![x, w_tid, b_tid],
        vec![y],
    );
}

/// Ensure a 3D `[1, T, C]` (or `[T, 1, C]`) tensor is physically transposed to `[1, C, T]`,
/// caching the transposed tensor so multi-consumer inputs only transpose once.
fn ensure_nlc_tid(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    tr_cache: &mut HashMap<TensorId, TensorId>,
    tid: TensorId,
    t_len: usize,
    c_dim: usize,
) -> TensorId {
    if let Some(&cached) = tr_cache.get(&tid) {
        return cached;
    }
    let t_name = graph.tensors[tid.0].name.clone();
    let tr = graph.add_intermediate_like(format!("{t_name}_t3d"), tid, vec![1, c_dim, t_len]);
    push_node(
        out_nodes,
        format!("{t_name}_t3d"),
        GraphOp::Transpose { perm: vec![0, 2, 1] },
        vec![tid],
        vec![tr],
    );
    tr_cache.insert(tid, tr);
    tr
}

/// Lower all N-D views and N-D ops on `graph` into 4D `NC1HWC2`-compatible `Graph IR`.
pub(super) fn lower_nd_views(graph: &mut Graph) -> Result<bool> {
    // Quick check: if every tensor is <=4D, no Slice/Gather/Nlc/MHA/MultiHead/Einsum/const-elemwise
    // exists, we can still run cleanly in O(V+E) with zero overhead.
    let mut views: HashMap<TensorId, NdView> = HashMap::new();
    let mut tr_cache: HashMap<TensorId, TensorId> = HashMap::new();
    for (idx, t) in graph.tensors.iter().enumerate() {
        let tid = TensorId(idx);
        if t.logical_layout == LogicalLayout::Nlc {
            views.insert(tid, NdView::Nlc { tid, win_grid: None });
        } else {
            views.insert(tid, NdView::Direct(tid));
        }
    }

    // Track original logical shapes before we mutate physical shapes on `graph.tensors`.
    let orig_shapes: Vec<Vec<usize>> = graph.tensors.iter().map(|t| t.shape.clone()).collect();

    // Map `tid -> (producer_idx_in_out_nodes)` for live nodes we emit, used by QKV Conv weight slicing.
    let mut emitted_producer: HashMap<TensorId, NodeId> = HashMap::new();
    let mut any_changed = false;

    let orig_nodes = std::mem::take(&mut graph.nodes);
    let mut out_nodes: Vec<GraphNode> = Vec::with_capacity(orig_nodes.len());

    // Pre-index single-use Reshape -> Transpose (MHA split) and Transpose -> Reshape (MHA merge)
    // and YOLO-World DFL head patterns using `orig_nodes` so we can fuse them cleanly in one pass.
    let mut prod_of: HashMap<TensorId, usize> = HashMap::new();
    let mut use_cnt: HashMap<TensorId, usize> = HashMap::new();
    for (i, n) in orig_nodes.iter().enumerate() {
        if n.dead {
            continue;
        }
        for &o in &n.outputs {
            prod_of.insert(o, i);
        }
        for &inp in &n.inputs {
            *use_cnt.entry(inp).or_insert(0) += 1;
        }
    }

    let mut skip_idx: std::collections::HashSet<usize> = std::collections::HashSet::new();
    // MHA split: Reshape([1, T, H*D] -> [1, T, H, D]) -> Transpose([0,2,1,3] | [0,2,3,1])
    // or Reshape([T, 1, H*D] -> [T, H, D]) -> Transpose([1,0,2] | [1,2,0])
    let mut mha_split_at: HashMap<usize, (TensorId, usize, usize, usize, bool)> = HashMap::new();
    // MHA merge: Transpose([0,2,1,3] | [1,0,2]) -> Reshape([1, T, H*D] | [T, 1, H*D])
    let mut mha_merge_at: HashMap<usize, (TensorId, usize, usize)> = HashMap::new();
    // DFL head: Reshape([1,G,B,H*W]) -> Transpose([0,3,1,2]) -> Softmax(3) -> MatMul(const) -> Reshape -> Transpose([0,2,1]) -> Reshape([1,G,H,W])
    let mut dfl_at: HashMap<usize, (TensorId, usize, usize, Vec<f32>, usize, usize)> = HashMap::new();

    for (tr_i, tr) in orig_nodes.iter().enumerate() {
        if tr.dead {
            continue;
        }
        let GraphOp::Transpose { ref perm } = tr.op else { continue };
        let r_tid = tr.inputs[0];
        if use_cnt.get(&r_tid).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(&r_i) = prod_of.get(&r_tid) else { continue };
        if !matches!(orig_nodes[r_i].op, GraphOp::Reshape { .. }) {
            continue;
        }
        let x_tid = orig_nodes[r_i].inputs[0];
        let xsh = &orig_shapes[x_tid.0];
        let msh = &orig_shapes[r_tid.0];
        if xsh.len() == 3
            && msh.len() == 4
            && xsh[0] == 1
            && msh[0] == 1
            && xsh[1] == msh[1]
            && xsh[2] == msh[2] * msh[3]
            && (perm.as_slice() == [0, 2, 1, 3] || perm.as_slice() == [0, 2, 3, 1])
        {
            skip_idx.insert(r_i);
            mha_split_at.insert(tr_i, (x_tid, msh[2], msh[3], msh[1], perm.as_slice() == [0, 2, 1, 3]));
        } else if xsh.len() == 3
            && msh.len() == 3
            && xsh[1] == 1
            && xsh[0] == msh[0]
            && xsh[2] == msh[1] * msh[2]
            && (perm.as_slice() == [1, 0, 2] || perm.as_slice() == [1, 2, 0])
        {
            skip_idx.insert(r_i);
            mha_split_at.insert(tr_i, (x_tid, msh[1], msh[2], msh[0], perm.as_slice() == [1, 0, 2]));
        }
    }

    for (r_i, r) in orig_nodes.iter().enumerate() {
        if r.dead || skip_idx.contains(&r_i) || !matches!(r.op, GraphOp::Reshape { .. }) {
            continue;
        }
        let t_tid = r.inputs[0];
        if use_cnt.get(&t_tid).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some(&t_i) = prod_of.get(&t_tid) else { continue };
        if mha_split_at.contains_key(&t_i) {
            continue;
        }
        let GraphOp::Transpose { ref perm } = orig_nodes[t_i].op else { continue };
        let tr_in = orig_nodes[t_i].inputs[0];
        let ish = &orig_shapes[tr_in.0];
        let osh = &orig_shapes[r.outputs[0].0];
        if ish.len() == 4
            && osh.len() == 3
            && perm.as_slice() == [0, 2, 1, 3]
            && ish[0] == 1
            && osh[0] == 1
            && ish[2] == osh[1]
            && ish[1] * ish[3] == osh[2]
            && osh[1] > 64
        {
            skip_idx.insert(t_i);
            mha_merge_at.insert(r_i, (tr_in, osh[1], osh[2]));
        } else if ish.len() == 3
            && osh.len() == 3
            && perm.as_slice() == [1, 0, 2]
            && osh[1] == 1
            && ish[1] == osh[0]
            && ish[0] * ish[2] == osh[2]
        {
            skip_idx.insert(t_i);
            mha_merge_at.insert(r_i, (tr_in, osh[0], osh[2]));
        }
    }

    // Detect DFL head pattern on Graph IR.
    for (ro_i, ro) in orig_nodes.iter().enumerate() {
        if ro.dead || !matches!(ro.op, GraphOp::Reshape { .. }) {
            continue;
        }
        let Some(&t2_i) = prod_of.get(&ro.inputs[0]) else { continue };
        let GraphOp::Transpose { ref perm } = orig_nodes[t2_i].op else { continue };
        if perm.as_slice() != [0, 2, 1] {
            continue;
        }
        let Some(&sq_i) = prod_of.get(&orig_nodes[t2_i].inputs[0]) else { continue };
        if !matches!(orig_nodes[sq_i].op, GraphOp::Reshape { .. }) {
            continue;
        }
        let Some(&mm_i) = prod_of.get(&orig_nodes[sq_i].inputs[0]) else { continue };
        if !matches!(orig_nodes[mm_i].op, GraphOp::MatMul { .. }) || orig_nodes[mm_i].inputs.len() != 2 {
            continue;
        }
        // Check static MatMul weight: either Float32 or Int8 per-channel/per-tensor constant.
        let w_tid = orig_nodes[mm_i].inputs[1];
        let w_vals_opt: Option<Vec<f32>> = const_f32_vals(graph, w_tid).map(|(v, _)| v).or_else(|| {
            let wt = &graph.tensors[w_tid.0];
            if wt.role == TensorRole::Constant && wt.dtype == DType::Int8 {
                let raw = wt.const_data.as_deref()?;
                let sc = match &wt.quant {
                    QuantParam::PerChannel { scales, .. } => scales.first().copied().unwrap_or(1.0),
                    QuantParam::PerTensor { scale, .. } => *scale,
                    _ => 1.0,
                };
                Some(raw.iter().map(|&b| (b as i8 as f32) * sc).collect())
            } else {
                None
            }
        });
        let Some(w_vals) = w_vals_opt else { continue };
        let Some(&sm_i) = prod_of.get(&orig_nodes[mm_i].inputs[0]) else { continue };
        let GraphOp::Softmax { axis: 3 } = orig_nodes[sm_i].op else { continue };
        let Some(&t1_i) = prod_of.get(&orig_nodes[sm_i].inputs[0]) else { continue };
        let GraphOp::Transpose { ref perm } = orig_nodes[t1_i].op else { continue };
        if perm.as_slice() != [0, 3, 1, 2] {
            continue;
        }
        let Some(&r1_i) = prod_of.get(&orig_nodes[t1_i].inputs[0]) else { continue };
        if !matches!(orig_nodes[r1_i].op, GraphOp::Reshape { .. }) {
            continue;
        }
        let x_tid = orig_nodes[r1_i].inputs[0];
        let xs = &orig_shapes[x_tid.0];
        let r1s = &orig_shapes[orig_nodes[r1_i].outputs[0].0];
        if xs.len() == 4 && r1s.len() == 4 && r1s[1] * r1s[2] == xs[1] && w_vals.len() == r1s[2] {
            for s in [r1_i, t1_i, sm_i, mm_i, sq_i, t2_i] {
                skip_idx.insert(s);
            }
            dfl_at.insert(ro_i, (x_tid, r1s[1], r1s[2], w_vals, xs[2], xs[3]));
        }
    }

    for (ni, n) in orig_nodes.into_iter().enumerate() {
        if n.dead || skip_idx.contains(&ni) {
            any_changed = true;
            continue;
        }

        // Pattern 1: Fused DFL head
        if let Some((x_raw, n_groups, n_bins, w_vals, h, w)) = dfl_at.remove(&ni) {
            let x = views[&x_raw].tid().unwrap_or(x_raw);
            let y = n.outputs[0];
            let id = push_node(
                &mut out_nodes,
                n.name,
                GraphOp::DflHead { n_groups, n_bins, w_vals, h, w },
                vec![x],
                vec![y],
            );
            emitted_producer.insert(y, id);
            views.insert(y, NdView::Direct(y));
            any_changed = true;
            continue;
        }

        // Pattern 2: Fused MHA split
        if let Some((x_raw, h_dim, d_dim, t_dim, is_t)) = mha_split_at.remove(&ni) {
            let x_view = views[&x_raw].clone();
            let x = match x_view {
                NdView::Nlc { tid, .. } => tid,
                _ => bail!("MHA split expects NLC input for tensor '{}'", graph.tensors[x_raw.0].name),
            };
            let y = n.outputs[0];
            let out_name = graph.tensors[y.0].name.clone();
            let x_dtype = graph.tensors[x.0].dtype;
            let out_q = graph.tensors[y.0].quant.clone();
            let mut heads = Vec::with_capacity(h_dim);
            for hi in 0..h_dim {
                heads.push(graph.add_intermediate(
                    format!("{out_name}_h{hi}"),
                    vec![1, d_dim, t_dim],
                    x_dtype,
                    out_q.clone(),
                ));
            }
            push_node(
                &mut out_nodes,
                n.name,
                GraphOp::Split { axis: 1, splits: vec![d_dim; h_dim] },
                vec![x],
                heads.clone(),
            );
            views.insert(
                y,
                NdView::MultiHead { heads, is_t, scale: 1.0, win: None },
            );
            any_changed = true;
            continue;
        }

        // Pattern 3: Fused MHA merge
        if let Some((tr_in, t_dim, c_out)) = mha_merge_at.remove(&ni) {
            if let NdView::MultiHead { heads, is_t: true, .. } = views[&tr_in].clone() {
                let y = n.outputs[0];
                graph.tensors[y.0].shape = vec![1, c_out, t_dim];
                graph.tensors[y.0].logical_layout = LogicalLayout::Nlc;
                let id = push_node(
                    &mut out_nodes,
                    n.name,
                    GraphOp::Concat { axis: 1 },
                    heads,
                    vec![y],
                );
                emitted_producer.insert(y, id);
                views.insert(y, NdView::Nlc { tid: y, win_grid: None });
                any_changed = true;
                continue;
            }
        }

        match &n.op {
            GraphOp::Reshape { target_shape } => {
                let in_tid = n.inputs[0];
                let out_tid = n.outputs[0];
                let out_sh = if target_shape.is_empty() {
                    orig_shapes[out_tid.0].clone()
                } else {
                    target_shape.clone()
                };
                let in_view = views[&in_tid].clone();
                let handled = lower_reshape(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &n.name,
                    in_view,
                    out_tid,
                    &out_sh,
                )?;
                if handled {
                    any_changed = true;
                    continue;
                }
            }
            GraphOp::Transpose { perm } => {
                let in_tid = n.inputs[0];
                let out_tid = n.outputs[0];
                let in_view = views[&in_tid].clone();
                let orig_in_sh = &orig_shapes[in_tid.0];
                if lower_transpose(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &n.name,
                    in_view,
                    orig_in_sh,
                    out_tid,
                    perm,
                ) {
                    any_changed = true;
                    continue;
                }
            }
            GraphOp::Slice { starts, ends, axes, steps } => {
                let in_tid = n.inputs[0];
                let out_tid = n.outputs[0];
                let in_view = views[&in_tid].clone();
                lower_slice(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &use_cnt,
                    &n.name,
                    in_view,
                    &orig_shapes[in_tid.0],
                    &orig_shapes[out_tid.0],
                    out_tid,
                    starts,
                    ends,
                    axes,
                    steps,
                )?;
                any_changed = true;
                continue;
            }
            GraphOp::Gather { axis, indices, idx_shape } => {
                let in_tid = n.inputs[0];
                let out_tid = n.outputs[0];
                let in_view = views[&in_tid].clone();
                lower_gather(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &use_cnt,
                    &n.name,
                    in_view,
                    &orig_shapes[in_tid.0],
                    &orig_shapes[out_tid.0],
                    out_tid,
                    *axis,
                    indices,
                    idx_shape,
                )?;
                any_changed = true;
                continue;
            }
            GraphOp::Split { axis, splits } => {
                let in_tid = n.inputs[0];
                let in_view = views[&in_tid].clone();
                lower_split(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &n.name,
                    in_view,
                    &n.outputs,
                    *axis,
                    splits,
                )?;
                any_changed = true;
                continue;
            }
            GraphOp::Concat { axis } => {
                lower_concat(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &n.name,
                    &n.inputs,
                    n.outputs[0],
                    *axis,
                )?;
                any_changed = true;
                continue;
            }
            GraphOp::Gemm { .. } if n.inputs.len() >= 2 => {
                if let Some(NdView::Nlc { tid: x, win_grid }) = views.get(&n.inputs[0]).cloned() {
                    let w_tid = n.inputs[1];
                    let w_sh = graph.tensors[w_tid.0].shape.clone();
                    if graph.tensors[w_tid.0].role == TensorRole::Constant && w_sh.len() == 2 {
                        let (n_dim, k_dim) = (w_sh[0], w_sh[1]);
                        let xsh = graph.tensors[x.0].shape.clone();
                        let l_dim = if xsh.len() == 4 { xsh[2] * xsh[3] } else { xsh[2] };
                        let out_tid = n.outputs[0];
                        graph.tensors[out_tid.0].shape =
                            if xsh.len() == 4 && (l_dim <= 64 || (xsh[2] > 1 && xsh[3] > 1)) {
                                vec![1, n_dim, xsh[2], xsh[3]]
                            } else {
                                vec![1, n_dim, l_dim]
                            };
                        graph.tensors[w_tid.0].shape = vec![n_dim, k_dim, 1, 1];
                        let b_tid = if n.inputs.len() >= 3 {
                            n.inputs[2]
                        } else {
                            let in_sc = graph.tensor_scale(x);
                            let w_scales = match &graph.tensors[w_tid.0].quant {
                                QuantParam::PerChannel { scales, .. } => scales.clone(),
                                _ => vec![1.0; n_dim],
                            };
                            graph.add_zero_bias(format!("{}_b", n.name), in_sc, &w_scales)
                        };
                        let id = push_node(
                            &mut out_nodes,
                            n.name,
                            GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: 1,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            vec![x, w_tid, b_tid],
                            vec![out_tid],
                        );
                        emitted_producer.insert(out_tid, id);
                        views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid });
                        any_changed = true;
                        continue;
                    }
                }
            }
            GraphOp::MatMul { trans_a, trans_b, scale_mul } => {
                lower_matmul(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &mut tr_cache,
                    &n.name,
                    n.inputs[0],
                    n.inputs[1],
                    n.outputs[0],
                    &orig_shapes[n.outputs[0].0],
                    *trans_a,
                    *trans_b,
                    *scale_mul,
                )?;
                any_changed = true;
                continue;
            }
            GraphOp::Einsum { equation } if equation == "bchw,bkc->bkhw" && n.inputs.len() == 2 => {
                let feat_v = views[&n.inputs[0]].clone();
                let txt_v = views[&n.inputs[1]].clone();
                let feat = feat_v.tid().unwrap_or(n.inputs[0]);
                let txt = match txt_v {
                    NdView::Nlc { tid, .. } => tid,
                    NdView::Direct(tid) => {
                        let sh = graph.tensors[tid.0].shape.clone();
                        if sh.len() == 3 && (sh[0] == 1 || sh[1] == 1) {
                            let t_len = if sh[0] == 1 { sh[1] } else { sh[0] };
                            ensure_nlc_tid(graph, &mut out_nodes, &mut tr_cache, tid, t_len, sh[2])
                        } else {
                            tid
                        }
                    }
                    _ => n.inputs[1],
                };
                let y = n.outputs[0];
                let id = push_node(
                    &mut out_nodes,
                    n.name,
                    GraphOp::MatMul { trans_a: true, trans_b: false, scale_mul: 1.0 },
                    vec![txt, feat],
                    vec![y],
                );
                emitted_producer.insert(y, id);
                views.insert(y, NdView::Direct(y));
                any_changed = true;
                continue;
            }
            GraphOp::MaxSigmoidAttn { .. } if n.inputs.len() == 2 => {
                // `LowerMacroOpsPattern` splits `guide` along axis 1 into `[1, c_head, n_text]`
                // heads and feeds them to `MatMul(trans_a=true, trans_b=false)`, so `guide` must
                // remain in physical NLC `[1, m_heads*c_head, n_text]` layout rather than being
                // materialized back to `[1, n_text, m_heads*c_head]` by the generic fallback.
                let feat = views[&n.inputs[0]].tid().unwrap_or(n.inputs[0]);
                let guide = match views[&n.inputs[1]].clone() {
                    NdView::Nlc { tid, .. } => tid,
                    NdView::Direct(tid) => {
                        let sh = graph.tensors[tid.0].shape.clone();
                        if sh.len() == 3 && (sh[0] == 1 || sh[1] == 1) {
                            let t_len = if sh[0] == 1 { sh[1] } else { sh[0] };
                            any_changed = true;
                            ensure_nlc_tid(graph, &mut out_nodes, &mut tr_cache, tid, t_len, sh[2])
                        } else {
                            tid
                        }
                    }
                    v => v.tid().unwrap_or(n.inputs[1]),
                };
                let y = n.outputs[0];
                let id = push_node(&mut out_nodes, n.name, n.op, vec![feat, guide], vec![y]);
                emitted_producer.insert(y, id);
                views.insert(y, NdView::Direct(y));
                continue;
            }
            GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Max { .. } => {
                lower_binary_ew(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &mut tr_cache,
                    &n.name,
                    n.op.clone(),
                    n.inputs[0],
                    n.inputs[1],
                    n.outputs[0],
                )?;
                any_changed = true;
                continue;
            }
            GraphOp::Div => {
                let a = n.inputs[0];
                let b = n.inputs[1];
                let y = n.outputs[0];
                if let Some((c_vals, _)) = const_f32_vals(graph, b) {
                    let av = views[&a].clone();
                    let x = av.tid().unwrap_or(a);
                    let x_sh = &graph.tensors[x.0].shape;
                    let c = if x_sh.len() >= 2 { x_sh[1] } else { 1 };
                    let inv_vals: Vec<f32> = if c_vals.len() == 1 {
                        vec![1.0 / c_vals[0]; c]
                    } else if c_vals.len() == c {
                        c_vals.iter().map(|&v| 1.0 / v).collect()
                    } else {
                        bail!("Unsupported constant Div len={} vs C={c}", c_vals.len());
                    };
                    if let NdView::Nlc { win_grid, .. } = av {
                        graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                        graph.tensors[y.0].logical_layout = LogicalLayout::Nlc;
                        views.insert(y, NdView::Nlc { tid: y, win_grid });
                    } else {
                        views.insert(y, NdView::Direct(y));
                    }
                    push_affine_dwconv1x1(graph, &mut out_nodes, n.name, x, y, &inv_vals, &[]);
                    any_changed = true;
                    continue;
                }
                let av = views[&a].clone();
                let bv = views[&b].clone();
                let a_tid = av.tid().unwrap_or(a);
                let b_tid = bv.tid().unwrap_or(b);
                if let NdView::Nlc { win_grid, .. } = av {
                    graph.tensors[y.0].shape = graph.tensors[a_tid.0].shape.clone();
                    graph.tensors[y.0].logical_layout = LogicalLayout::Nlc;
                    views.insert(y, NdView::Nlc { tid: y, win_grid });
                } else {
                    views.insert(y, NdView::Direct(y));
                }
                if graph.tensors[b_tid.0].shape.is_empty() && graph.tensors[a_tid.0].shape.len() == 4 {
                    graph.tensors[b_tid.0].shape = vec![1, 1, 1, 1];
                }
                let id = push_node(&mut out_nodes, n.name, GraphOp::Div, vec![a_tid, b_tid], vec![y]);
                emitted_producer.insert(y, id);
                continue;
            }
            GraphOp::Softmax { axis } => {
                lower_softmax_nd(
                    graph,
                    &mut out_nodes,
                    &mut views,
                    &mut emitted_producer,
                    &n.name,
                    n.inputs[0],
                    n.outputs[0],
                    &orig_shapes[n.inputs[0].0],
                    *axis,
                )?;
                any_changed = true;
                continue;
            }
            GraphOp::LayerNorm { eps, var_max } => {
                let in0 = n.inputs[0];
                let y = n.outputs[0];
                let in_v = views[&in0].clone();
                let (x, win_grid) = match in_v {
                    NdView::Nlc { tid, win_grid } => (tid, win_grid),
                    NdView::Direct(tid) => {
                        let sh = graph.tensors[tid.0].shape.clone();
                        if sh.len() == 3 && (sh[0] == 1 || sh[1] == 1) {
                            let t_len = if sh[0] == 1 { sh[1] } else { sh[0] };
                            let tr = ensure_nlc_tid(graph, &mut out_nodes, &mut tr_cache, tid, t_len, sh[2]);
                            (tr, None)
                        } else {
                            (tid, None)
                        }
                    }
                    _ => (in0, None),
                };
                graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                graph.tensors[y.0].logical_layout = LogicalLayout::Nlc;
                let id = push_node(
                    &mut out_nodes,
                    n.name,
                    GraphOp::LayerNorm { eps: *eps, var_max: *var_max },
                    vec![x, n.inputs[1], n.inputs[2]],
                    vec![y],
                );
                emitted_producer.insert(y, id);
                views.insert(y, NdView::Nlc { tid: y, win_grid });
                any_changed = true;
                continue;
            }
            GraphOp::Gelu
            | GraphOp::QuickGelu
            | GraphOp::Relu
            | GraphOp::Sigmoid
            | GraphOp::HardSwish
            | GraphOp::Tanh
            | GraphOp::UnaryAct { .. }
            | GraphOp::HardSigmoid { .. }
            | GraphOp::Clip { .. }
            | GraphOp::LeakyRelu { .. }
            | GraphOp::L2Norm => {
                let in0 = n.inputs[0];
                let y = n.outputs[0];
                let in_v = views[&in0].clone();
                let x = in_v.tid().unwrap_or(in0);
                match in_v {
                    NdView::Packed4d { k, m, s, spatial, .. } => {
                        graph.tensors[y.0].shape = vec![1, k * m, s];
                        views.insert(y, NdView::Packed4d { tid: y, k, m, s, spatial });
                    }
                    NdView::Nlc { win_grid, .. } => {
                        graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                        graph.tensors[y.0].logical_layout = LogicalLayout::Nlc;
                        views.insert(y, NdView::Nlc { tid: y, win_grid });
                    }
                    _ => {
                        if matches!(n.op, GraphOp::Gelu | GraphOp::QuickGelu)
                            && graph.tensors[x.0].shape.len() == 4
                            && graph.tensors[x.0].shape[3] == 1
                            && graph.tensors[y.0].shape.len() == 3
                        {
                            graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                        }
                        views.insert(y, NdView::Direct(y));
                    }
                }
                let id = push_node(&mut out_nodes, n.name, n.op, vec![x], vec![y]);
                emitted_producer.insert(y, id);
                continue;
            }
            _ => {}
        }

        // Default: remap inputs through `views` and preserve node.
        let mut remapped_ins: Vec<TensorId> = Vec::with_capacity(n.inputs.len());
        for &t in &n.inputs {
            let mapped = match views.get(&t) {
                Some(&NdView::Nlc { tid, .. }) => {
                    let phys_sh = graph.tensors[tid.0].shape.clone();
                    let orig_sh = orig_shapes[t.0].clone();
                    let (c_phys, l_phys) = match phys_sh.as_slice() {
                        [1, c, l] => (*c, *l),
                        [1, c, h, w] => (*c, h * w),
                        _ => (0, 0),
                    };
                    if c_phys > 0
                        && l_phys > 0
                        && ((orig_sh.len() == 4
                            && orig_sh[0] == 1
                            && orig_sh[1] == l_phys
                            && orig_sh[2] * orig_sh[3] == c_phys)
                            || (orig_sh.len() == 3
                                && orig_sh[0] == 1
                                && orig_sh[1] == l_phys
                                && orig_sh[2] == c_phys))
                    {
                        let tr = match tr_cache.get(&tid).copied() {
                            Some(cached) if graph.tensors[cached.0].shape == orig_sh => cached,
                            _ => {
                                let t_name = graph.tensors[tid.0].name.clone();
                                let tr = graph.add_intermediate_like(
                                    format!("{t_name}_to_nchw"),
                                    tid,
                                    orig_sh,
                                );
                                push_node(
                                    &mut out_nodes,
                                    format!("{t_name}_to_nchw"),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![tid],
                                    vec![tr],
                                );
                                tr_cache.insert(tid, tr);
                                tr
                            }
                        };
                        any_changed = true;
                        tr
                    } else {
                        tid
                    }
                }
                Some(v) => v.tid().unwrap_or(t),
                None => t,
            };
            remapped_ins.push(mapped);
        }
        let outs = n.outputs.clone();
        let id = push_node(&mut out_nodes, n.name, n.op, remapped_ins, outs.clone());
        for o in outs {
            emitted_producer.insert(o, id);
            views.entry(o).or_insert(NdView::Direct(o));
        }
    }

    // Finalize graph outputs: unfold MultiHead KV-cache outputs and restore external NLC `[1, L, C]` layout.
    for i in 0..graph.outputs.len() {
        let out_tid = graph.outputs[i];
        let orig_sh = orig_shapes[out_tid.0].clone();
        let oname = graph.tensors[out_tid.0].name.clone();
        match views.get(&out_tid).cloned() {
            Some(NdView::MultiHead { heads, is_t, .. })
                if orig_sh.len() >= 4
                    && orig_sh[..orig_sh.len() - 3].iter().all(|&d| d == 1)
                    && orig_sh[orig_sh.len() - 3] == heads.len() =>
            {
                let nd = orig_sh.len();
                let (h_cnt, t_len, d_dim) = (orig_sh[nd - 3], orig_sh[nd - 2], orig_sh[nd - 1]);
                if let Some(factors) = factor_le7(d_dim) {
                    let out_q = graph.tensors[out_tid.0].quant.clone();
                    let mut exp_heads = Vec::with_capacity(h_cnt);
                    for (hi, mut htid) in heads.into_iter().enumerate() {
                        if !is_t {
                            let h_dtype = graph.tensors[htid.0].dtype;
                            let h_q = graph.tensors[htid.0].quant.clone();
                            let tr = graph.add_intermediate(
                                format!("{oname}_mh_h{hi}_tr"),
                                vec![1, d_dim, t_len],
                                h_dtype,
                                h_q,
                            );
                            push_node(
                                &mut out_nodes,
                                format!("{oname}_mh_h{hi}_tr"),
                                GraphOp::Transpose { perm: vec![0, 2, 1] },
                                vec![htid],
                                vec![tr],
                            );
                            htid = tr;
                        }
                        let exp = emit_width_unfold(
                            graph,
                            &mut out_nodes,
                            htid,
                            d_dim,
                            t_len,
                            &factors,
                            &out_q,
                            &format!("{oname}_kv_h{hi}"),
                        );
                        exp_heads.push(exp);
                    }
                    if h_cnt == 1 {
                        let single = exp_heads[0];
                        graph.tensors[single.0].role = TensorRole::Output;
                        graph.outputs[i] = single;
                    } else {
                        graph.tensors[out_tid.0].shape = vec![1, h_cnt, t_len, d_dim];
                        graph.tensors[out_tid.0].role = TensorRole::Output;
                        push_node(
                            &mut out_nodes,
                            format!("{oname}_kv_cat"),
                            GraphOp::Concat { axis: 1 },
                            exp_heads,
                            vec![out_tid],
                        );
                    }
                    any_changed = true;
                }
            }
            Some(NdView::Nlc { tid, .. }) => {
                let sh = graph.tensors[tid.0].shape.clone();
                let (k_dim, n_dim) = if sh.len() == 3 && sh[0] == 1 {
                    (sh[1], sh[2])
                } else if sh.len() == 4 && sh[0] == 1 && (sh[2] == 1 || sh[3] == 1) {
                    (sh[1], sh[2] * sh[3])
                } else {
                    (0, 0)
                };
                if k_dim > 0
                    && n_dim > 1
                    && (sh.len() == 3 || orig_sh == [1, n_dim, k_dim] || orig_sh == [n_dim, k_dim])
                {
                    let dtype = graph.tensors[tid.0].dtype;
                    let quant = graph.tensors[tid.0].quant.clone();
                    graph.tensors[tid.0].role = TensorRole::Intermediate;
                    let (final_shape, tr_perm) = if sh.len() == 4 {
                        if sh[2] == 1 {
                            (vec![1, n_dim, 1, k_dim], vec![0, 3, 2, 1])
                        } else {
                            (vec![1, n_dim, 1, k_dim], vec![0, 2, 3, 1])
                        }
                    } else {
                        (vec![1, n_dim, k_dim], vec![0, 2, 1])
                    };
                    let final_out = graph.add_tensor(
                        format!("{oname}_nlc_out"),
                        final_shape,
                        dtype,
                        quant,
                        TensorRole::Output,
                        None,
                    );
                    push_node(
                        &mut out_nodes,
                        format!("{oname}_out_tr"),
                        GraphOp::Transpose { perm: tr_perm },
                        vec![tid],
                        vec![final_out],
                    );
                    graph.outputs[i] = final_out;
                    any_changed = true;
                } else {
                    if tid != out_tid {
                        graph.tensors[tid.0].role = TensorRole::Output;
                        graph.outputs[i] = tid;
                        any_changed = true;
                    }
                    graph.tensors[graph.outputs[i].0].logical_layout = LogicalLayout::Nchw;
                }
            }
            Some(NdView::Direct(tid) | NdView::Packed4d { tid, .. }) if tid != out_tid => {
                graph.tensors[tid.0].role = TensorRole::Output;
                graph.outputs[i] = tid;
                any_changed = true;
            }
            _ => {}
        }
    }

    // Clear `LogicalLayout::Nlc` on all tensors after lowering so downstream `NdTo4dPass`
    // cleanup does not double-transpose outputs.
    for t in &mut graph.tensors {
        if t.logical_layout == LogicalLayout::Nlc {
            t.logical_layout = LogicalLayout::Nchw;
        }
    }

    graph.nodes = out_nodes;
    graph.rebuild_use_def();
    Ok(any_changed)
}

#[allow(clippy::too_many_arguments)]
fn lower_reshape(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    node_name: &str,
    in_view: NdView,
    out_tid: TensorId,
    out_sh: &[usize],
) -> Result<bool> {
    let out_name = graph.tensors[out_tid.0].name.clone();
    match in_view {
        NdView::MultiHead { heads, is_t, scale, win } => {
            let h_cnt = heads.len();
            let h0_sh = graph.tensors[heads[0].0].shape.clone();
            let (m_phys, s_phys) = if h0_sh.len() == 4 {
                (h0_sh[1], h0_sh[2] * h0_sh[3])
            } else {
                (h0_sh[1], h0_sh[2])
            };
            let (m_log, s_log) = if is_t { (s_phys, m_phys) } else { (m_phys, s_phys) };
            // Identity 4D/3D multi-head view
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
                views.insert(out_tid, NdView::MultiHead { heads, is_t, scale, win });
                return Ok(true);
            }
            // Window multi-head merge `[B, S, H, D] -> [B, S, H*D]`
            if let Some((gh, gw, ws_h, ws_w, h_heads)) = win {
                let n_win = gh * gw;
                if is_t && heads.len() == n_win * h_heads && out_sh == [n_win, ws_h * ws_w, h_heads * s_log] {
                    let c_tot = h_heads * s_log;
                    let y_dtype = graph.tensors[out_tid.0].dtype;
                    let y_quant = graph.tensors[out_tid.0].quant.clone();
                    graph.tensors[out_tid.0].shape = vec![1, c_tot, gh * ws_h, gw * ws_w];
                    let mut win_tiles = Vec::with_capacity(n_win);
                    for wi in 0..n_win {
                        let w_heads = heads[wi * h_heads..(wi + 1) * h_heads].to_vec();
                        if w_heads.len() == 1 {
                            win_tiles.push(w_heads[0]);
                        } else {
                            let wt = graph.add_intermediate(
                                format!("{node_name}_w{wi}"),
                                vec![1, c_tot, ws_h, ws_w],
                                y_dtype,
                                y_quant.clone(),
                            );
                            push_node(
                                out_nodes,
                                format!("{node_name}_w{wi}_cat"),
                                GraphOp::Concat { axis: 1 },
                                w_heads,
                                vec![wt],
                            );
                            win_tiles.push(wt);
                        }
                    }
                    let id = push_node(
                        out_nodes,
                        node_name.to_string(),
                        GraphOp::SpatialScatter2D {
                            grid_h: gh as u32,
                            grid_w: gw as u32,
                            tile_h: ws_h as u32,
                            tile_w: ws_w as u32,
                        },
                        win_tiles,
                        vec![out_tid],
                    );
                    emitted_producer.insert(out_tid, id);
                    views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: Some((gh, gw, ws_h, ws_w)) });
                    return Ok(true);
                }
            }
            // Merging `[1, L, H, D] -> [1, L, H*D]` or `[L, H*D]` directly into NLC `[1, H*D, 1, L]`
            let is_nlc_merge = (out_sh.len() == 3 && out_sh[0] == 1 && out_sh[1] == m_log && out_sh[2] == h_cnt * s_log)
                || (out_sh.len() == 2 && out_sh[0] == m_log && out_sh[1] == h_cnt * s_log);
            if is_nlc_merge && is_t {
                graph.tensors[out_tid.0].shape = vec![1, h_cnt * s_log, 1, m_log];
                let mut cat_ins = Vec::with_capacity(h_cnt);
                for htid in heads {
                    if graph.tensors[htid.0].shape.len() == 3 {
                        graph.tensors[htid.0].shape = vec![1, s_log, 1, m_log];
                    }
                    cat_ins.push(htid);
                }
                if cat_ins.len() == 1 {
                    views.insert(out_tid, NdView::Nlc { tid: cat_ins[0], win_grid: None });
                } else {
                    let id = push_node(
                        out_nodes,
                        node_name.to_string(),
                        GraphOp::Concat { axis: 1 },
                        cat_ins,
                        vec![out_tid],
                    );
                    emitted_producer.insert(out_tid, id);
                    views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: None });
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
                        let tr_sh = if out_sh.len() == 4 {
                            vec![1, m_log, out_sh[2], out_sh[3]]
                        } else {
                            vec![1, m_log, s_log]
                        };
                        let tr_tid = graph.add_intermediate_like(format!("{node_name}_h{hi}_tr"), htid, tr_sh);
                        push_node(
                            out_nodes,
                            format!("{node_name}_h{hi}_tr"),
                            GraphOp::Transpose { perm: vec![0, 2, 1] },
                            vec![htid],
                            vec![tr_tid],
                        );
                        cat_ins.push(tr_tid);
                    } else {
                        if out_sh.len() == 4 && graph.tensors[htid.0].shape.len() == 3 {
                            graph.tensors[htid.0].shape = vec![1, m_log, out_sh[2], out_sh[3]];
                        }
                        cat_ins.push(htid);
                    }
                }
                if cat_ins.len() == 1 {
                    views.insert(out_tid, NdView::Direct(cat_ins[0]));
                } else {
                    let id = push_node(
                        out_nodes,
                        node_name.to_string(),
                        GraphOp::Concat { axis: 1 },
                        cat_ins,
                        vec![out_tid],
                    );
                    emitted_producer.insert(out_tid, id);
                    views.insert(out_tid, NdView::Direct(out_tid));
                }
                return Ok(true);
            }
            bail!("Unsupported MultiHead Reshape to {out_sh:?} ({node_name})");
        }
        NdView::Win6d { tid, gh, ws_h, gw, ws_w, is_part } => {
            let c_phys = graph.tensors[tid.0].shape[1];
            if is_part && out_sh == [gh * gw, ws_h * ws_w, c_phys] {
                views.insert(out_tid, NdView::Nlc { tid, win_grid: Some((gh, gw, ws_h, ws_w)) });
                return Ok(true);
            }
            if !is_part
                && (out_sh == [1, gh * ws_h, gw * ws_w, c_phys]
                    || out_sh == [1, gh * ws_h * gw * ws_w, c_phys])
            {
                views.insert(out_tid, NdView::Nlc { tid, win_grid: None });
                return Ok(true);
            }
            bail!("Unsupported Win6d Reshape to {out_sh:?} ({node_name})");
        }
        NdView::Nlc { tid, win_grid } => {
            let in_sh = graph.tensors[tid.0].shape.clone();
            let c_phys = in_sh[1];
            let l_phys = if in_sh.len() == 4 { in_sh[2] * in_sh[3] } else { in_sh[2] };
            if let Some((gh, gw, ws_h, ws_w)) = win_grid {
                if out_sh == [1, gh, gw, ws_h, ws_w, c_phys] {
                    views.insert(out_tid, NdView::Win6d { tid, gh, ws_h, gw, ws_w, is_part: true });
                    return Ok(true);
                }
                if out_sh.len() == 4
                    && out_sh[0] == gh * gw
                    && out_sh[1] == ws_h * ws_w
                    && out_sh[2] * out_sh[3] == c_phys
                {
                    views.insert(
                        out_tid,
                        NdView::WinQkv4d { tid, gh, gw, ws_h, ws_w, h: out_sh[2], m: out_sh[3] },
                    );
                    return Ok(true);
                }
            }
            // `[1, H, W, C] -> [1, gh, ws_h, gw, ws_w, C]`
            if out_sh.len() == 6
                && out_sh[0] == 1
                && out_sh[1] * out_sh[2] * out_sh[3] * out_sh[4] == l_phys
                && out_sh[5] == c_phys
            {
                views.insert(
                    out_tid,
                    NdView::Win6d {
                        tid,
                        gh: out_sh[1],
                        ws_h: out_sh[2],
                        gw: out_sh[3],
                        ws_w: out_sh[4],
                        is_part: false,
                    },
                );
                return Ok(true);
            }
            // 5D QKV view `[1, L, 3, H, D]`
            if out_sh.len() == 5
                && out_sh[0] == 1
                && out_sh[1] == l_phys
                && out_sh[2] * out_sh[3] * out_sh[4] == c_phys
            {
                views.insert(
                    out_tid,
                    NdView::Qkv5d { tid, l: l_phys, qkv: out_sh[2], h: out_sh[3], d: out_sh[4] },
                );
                return Ok(true);
            }
            // `[1, L, C] <-> [1, H, W, C]` or `[1, 1, L, C]` or `[G, chunk_h, C]` or `[L, C]`
            if (out_sh.len() == 4 && out_sh[0] == 1 && out_sh[1] * out_sh[2] == l_phys && out_sh[3] == c_phys)
                || (out_sh.len() == 3 && out_sh[0] * out_sh[1] == l_phys && out_sh[2] == c_phys)
                || (out_sh.len() == 2 && out_sh[0] == l_phys && out_sh[1] == c_phys)
            {
                views.insert(out_tid, NdView::Nlc { tid, win_grid: None });
                return Ok(true);
            }
            bail!("Unsupported NLC Reshape from {in_sh:?} to {out_sh:?} ({node_name})");
        }
        NdView::Direct(x) | NdView::Packed4d { tid: x, .. } => {
            let in_sh = graph.tensors[x.0].shape.clone();
            // 4D KV-cache input `[1, H, T, D] -> [H, T, D]` into MultiHead via Split + 1xF Conv fold
            if in_sh.len() == 4
                && out_sh.len() == 3
                && in_sh[0] == 1
                && out_sh[0] == in_sh[1]
                && out_sh[1] == in_sh[2]
                && out_sh[2] == in_sh[3]
            {
                let (h_cnt, t_len, d_dim) = (in_sh[1], in_sh[2], in_sh[3]);
                if let Some(factors) = factor_le7(d_dim) {
                    let x_dtype = graph.tensors[x.0].dtype;
                    let x_quant = graph.tensors[x.0].quant.clone();
                    let in_sc = graph.tensor_scale(x);
                    let out_q = graph.tensors[out_tid.0].quant.clone();
                    let mut raw_heads = Vec::with_capacity(h_cnt);
                    for hi in 0..h_cnt {
                        raw_heads.push(graph.add_intermediate_like(
                            format!("{node_name}_kv_h{hi}_raw"),
                            x,
                            vec![1, 1, t_len, d_dim],
                        ));
                    }
                    if h_cnt == 1 {
                        raw_heads[0] = x;
                    } else {
                        push_node(
                            out_nodes,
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
                            let w_scales = vec![ws; next_c];
                            let w_tid = graph.add_weight_i8(
                                format!("{node_name}_kv_h{hi}_s{si}_w"),
                                vec![next_c, cur_c, 1, f],
                                w_scales.clone(),
                                w_data,
                            );
                            let b_tid = graph.add_zero_bias(format!("{node_name}_kv_h{hi}_s{si}_b"), in_sc, &w_scales);
                            let nxt_sh = if is_last {
                                vec![1, next_c, t_len, 1]
                            } else {
                                vec![1, next_c, t_len, next_w]
                            };
                            let nxt = graph.add_intermediate(
                                format!("{out_name}_h{hi}_s{si}"),
                                nxt_sh,
                                x_dtype,
                                if is_last { out_q.clone() } else { x_quant.clone() },
                            );
                            push_node(
                                out_nodes,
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
                    views.insert(out_tid, NdView::MultiHead { heads, is_t: true, scale: 1.0, win: None });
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
                || (in_sh.len() == 4 && in_sh[2] == 1 && in_sh[3] == 1 && out_sh == [in_sh[0], in_sh[1]])
                || (out_sh.len() == 4 && out_sh[2] == 1 && out_sh[3] == 1 && in_sh == [out_sh[0], out_sh[1]]);
            if is_trivial {
                if let NdView::Packed4d { k, m, s, spatial, .. } = in_view {
                    views.insert(out_tid, NdView::Packed4d { tid: x, k, m, s, spatial });
                } else {
                    views.insert(out_tid, NdView::Direct(x));
                }
                return Ok(true);
            }
            if is_channel_pack_4d || is_channel_pack_4d_from_4d {
                let spatial = if is_channel_pack_4d_from_4d {
                    Some((in_sh[2], in_sh[3]))
                } else {
                    None
                };
                views.insert(
                    out_tid,
                    NdView::Packed4d { tid: x, k: out_sh[1], m: out_sh[2], s: out_sh[3], spatial },
                );
                return Ok(true);
            }
            // Keep explicit Reshape (e.g. for batch unroll or later singleton elimination)
            let id = push_node(
                out_nodes,
                node_name.to_string(),
                GraphOp::Reshape { target_shape: out_sh.to_vec() },
                vec![x],
                vec![out_tid],
            );
            emitted_producer.insert(out_tid, id);
            views.insert(out_tid, NdView::Direct(out_tid));
            Ok(true)
        }
        _ => Ok(false),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_transpose(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    node_name: &str,
    in_view: NdView,
    orig_in_sh: &[usize],
    out_tid: TensorId,
    perm: &[usize],
) -> bool {
    match in_view {
        NdView::Qkv5d { tid, l, qkv, h, d } if perm == [2, 0, 3, 1, 4] => {
            views.insert(out_tid, NdView::Qkv5d { tid, l, qkv, h, d });
            return true;
        }
        NdView::Win6d { tid, gh, ws_h, gw, ws_w, is_part } if perm == [0, 1, 3, 2, 4, 5] => {
            views.insert(out_tid, NdView::Win6d { tid, gh, ws_h, gw, ws_w, is_part: !is_part });
            return true;
        }
        NdView::MultiHead { heads, is_t, scale, win } => {
            if perm == [0, 1, 3, 2] || perm == [0, 2, 1] || perm == [0, 2, 3, 1] {
                views.insert(out_tid, NdView::MultiHead { heads, is_t: !is_t, scale, win });
                return true;
            }
            if perm == [0, 2, 1, 3] {
                views.insert(out_tid, NdView::MultiHead { heads, is_t, scale, win });
                return true;
            }
        }
        NdView::Nlc { tid, win_grid } => {
            let x_sh = graph.tensors[tid.0].shape.clone();
            // `[1, H, W, C] -> [1, C, H, W]` (zero-copy exit from NLC)
            if perm == [0, 3, 1, 2] && x_sh.len() == 4 && x_sh[0] == 1 {
                views.insert(out_tid, NdView::Direct(tid));
                return true;
            }
            // `[1, T, C] -> [1, C, T]` (zero-copy exit from NLC)
            if perm == [0, 2, 1] {
                views.insert(out_tid, NdView::Direct(tid));
                return true;
            }
            // Singleton batch/seq swap `[T, 1, C] <-> [1, T, C]` preserves NLC physical `[1, C, T]`
            if perm == [1, 0, 2] && orig_in_sh.len() == 3 && (orig_in_sh[0] == 1 || orig_in_sh[1] == 1) {
                views.insert(out_tid, NdView::Nlc { tid, win_grid });
                return true;
            }
        }
        NdView::Direct(x) => {
            let x_sh = graph.tensors[x.0].shape.clone();
            // Singleton batch/seq swap `[T, 1, C] <-> [1, T, C]` is memory-identical
            if perm == [1, 0, 2] && x_sh.len() == 3 && (x_sh[0] == 1 || x_sh[1] == 1) {
                views.insert(out_tid, NdView::Direct(x));
                return true;
            }
            // `[1, C, H, W] -> [1, H, W, C]` (zero-copy entry into NLC)
            if perm == [0, 2, 3, 1] && x_sh.len() == 4 && x_sh[0] == 1 {
                views.insert(out_tid, NdView::Nlc { tid: x, win_grid: None });
                return true;
            }
            let orig_is_3d_flat = x_sh.len() == 4
                && orig_in_sh.len() == 3
                && orig_in_sh[0] == 1
                && orig_in_sh[1] == x_sh[1]
                && orig_in_sh[2] == x_sh[2] * x_sh[3];
            // `[1, C, L] -> [1, L, C]` (zero-copy entry into NLC)
            if perm == [0, 2, 1]
                && x_sh[0] == 1
                && (x_sh.len() == 3
                    || (x_sh.len() == 4 && (x_sh[2] == 1 || x_sh[3] == 1))
                    || orig_is_3d_flat)
            {
                if x_sh.len() == 3 && x_sh[2] <= 64 {
                    graph.tensors[x.0].shape = vec![1, x_sh[1], 1, x_sh[2]];
                }
                views.insert(out_tid, NdView::Nlc { tid: x, win_grid: None });
                return true;
            }
            let p = if perm.is_empty() {
                (0..x_sh.len()).rev().collect()
            } else {
                perm.to_vec()
            };
            let id = push_node(
                out_nodes,
                node_name.to_string(),
                GraphOp::Transpose { perm: p },
                vec![x],
                vec![out_tid],
            );
            emitted_producer.insert(out_tid, id);
            views.insert(out_tid, NdView::Direct(out_tid));
            return true;
        }
        _ => {}
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn lower_slice(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    use_cnt: &HashMap<TensorId, usize>,
    node_name: &str,
    in_view: NdView,
    in_orig_sh: &[usize],
    out_orig_sh: &[usize],
    out_tid: TensorId,
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<()> {
    // Zero-copy identity Slice (including NLC tensors whose physical shape [1,C,T,1] matches logical [T,C])
    let same_numel = !in_orig_sh.is_empty()
        && !out_orig_sh.is_empty()
        && in_orig_sh.iter().product::<usize>() == out_orig_sh.iter().product::<usize>();
    if !in_orig_sh.is_empty()
        && (in_orig_sh == out_orig_sh
            || (same_numel
                && axes.len() == ends.len()
                && axes.iter().zip(ends.iter()).all(|(&ax, &en)| {
                    let a = if ax < 0 { ax + out_orig_sh.len() as i64 } else { ax } as usize;
                    out_orig_sh.get(a).copied() == Some(en as usize)
                })))
        && starts.iter().all(|&s| s == 0)
        && steps.iter().all(|&s| s == 1)
    {
        views.insert(out_tid, in_view);
        return Ok(());
    }
    if starts.len() == 1 && steps.first().copied().unwrap_or(1) == 1 {
        let st = starts[0].max(0) as usize;
        let raw_ax = axes.first().copied().unwrap_or(0);
        match in_view {
            NdView::Qkv5d { tid: x_tid, l: l_dim, qkv: qkv_cnt, h: h_dim, d: d_dim } => {
                let ax = if raw_ax < 0 { raw_ax + 5 } else { raw_ax };
                let en = (ends[0].max(0) as usize).min(qkv_cnt);
                if ax == 0 && en == st + 1 {
                    let c_in = qkv_cnt * h_dim * d_dim;
                    let d_pad = (d_dim + 15) & !15;
                    let c_pad = qkv_cnt * h_dim * d_pad;
                    let x_dtype = graph.tensors[x_tid.0].dtype;
                    let x_q = graph.tensors[x_tid.0].quant.clone();
                    let out_q = graph.tensors[out_tid.0].quant.clone();
                    let out_name = graph.tensors[out_tid.0].name.clone();
                    let in_sc = graph.tensor_scale(x_tid);

                    // Fast path: pad QKV producer Conv1x1 output channels per head to 16-aligned
                    // `d_pad` (zero weights/bias on padding channels) and emit zero-copy 16-aligned
                    // channel-slice `Max(x, x, ch_off)` views (aliased to 0 hardware tasks in
                    // BufferAllocPass!). Eliminates 24 per-head slice Convs per Attention layer.
                    let is_1x1_i8_conv = |pidx: usize, want_group: Option<u32>| -> bool {
                        let pnode = &out_nodes[pidx];
                        let GraphOp::Conv {
                            group,
                            act: ActKind::None,
                            stride: [1, 1],
                            pads: [0, 0, 0, 0],
                            ..
                        } = pnode.op
                        else {
                            return false;
                        };
                        if let Some(wg) = want_group {
                            if group != wg {
                                return false;
                            }
                        }
                        if pnode.inputs.len() < 3 {
                            return false;
                        }
                        let wt = &graph.tensors[pnode.inputs[1].0];
                        let bt = &graph.tensors[pnode.inputs[2].0];
                        wt.dtype == DType::Int8
                            && wt.shape.len() == 4
                            && (wt.shape[0] == c_in || wt.shape[0] == c_pad)
                            && wt.shape[2] == 1
                            && wt.shape[3] == 1
                            && wt.const_data.is_some()
                            && bt.const_data.is_some()
                    };
                    let qkv_prod_idx = out_nodes
                        .iter()
                        .rposition(|n| !n.dead && n.outputs.contains(&x_tid));
                    // Match either direct `Conv1x1(group=1)` or `Conv1x1(group=1) -> DWConv1x1(bias)`
                    let qkv_chain: Option<(usize, Option<usize>)> = qkv_prod_idx.and_then(|pidx| {
                        if is_1x1_i8_conv(pidx, Some(1)) {
                            Some((pidx, None))
                        } else if is_1x1_i8_conv(pidx, Some(c_in as u32))
                            || is_1x1_i8_conv(pidx, Some(c_pad as u32))
                        {
                            let dw_in = out_nodes[pidx].inputs[0];
                            let mm_idx = out_nodes
                                .iter()
                                .rposition(|n| !n.dead && n.outputs.contains(&dw_in))?;
                            if is_1x1_i8_conv(mm_idx, Some(1))
                                && use_cnt.get(&dw_in).copied().unwrap_or(0) <= 1
                                && !graph.outputs.contains(&dw_in)
                            {
                                Some((pidx, Some(mm_idx)))
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    });
                    let can_zero_copy_qkv = x_dtype == DType::Int8
                        && out_q == x_q
                        && !graph.outputs.contains(&x_tid)
                        && use_cnt.get(&x_tid).copied().unwrap_or(0) == 1
                        && (d_pad * l_dim) % 64 == 0
                        && qkv_chain.is_some();
                    if can_zero_copy_qkv {
                        let pad_conv_oc = |graph: &mut Graph, out_nodes: &mut [GraphNode], pidx: usize| {
                            let (base_w, base_b) = (out_nodes[pidx].inputs[1], out_nodes[pidx].inputs[2]);
                            if d_pad <= d_dim || graph.tensors[base_w.0].shape[0] != c_in {
                                return;
                            }
                            let base_ic = graph.tensors[base_w.0].shape[1];
                            let w_name = graph.tensors[base_w.0].name.clone();
                            let b_name = graph.tensors[base_b.0].name.clone();
                            let bw_raw = graph.tensors[base_w.0].const_data.as_deref().unwrap().to_vec();
                            let bb_raw = graph.tensors[base_b.0].const_data.as_deref().unwrap().to_vec();
                            let n_heads_tot = qkv_cnt * h_dim;
                            let mut w_new = vec![0u8; c_pad * base_ic];
                            let mut b_new = vec![0u8; c_pad * 4];
                            for h_tot in 0..n_heads_tot {
                                let src_ch = h_tot * d_dim;
                                let dst_ch = h_tot * d_pad;
                                w_new[dst_ch * base_ic..(dst_ch + d_dim) * base_ic]
                                    .copy_from_slice(&bw_raw[src_ch * base_ic..(src_ch + d_dim) * base_ic]);
                                b_new[dst_ch * 4..(dst_ch + d_dim) * 4]
                                    .copy_from_slice(&bb_raw[src_ch * 4..(src_ch + d_dim) * 4]);
                            }
                            let pad_q = |q: &QuantParam| -> QuantParam {
                                match q {
                                    QuantParam::PerChannel { axis, scales, zps } => {
                                        let def_sc = *scales.first().unwrap_or(&1e-3);
                                        let mut ns = vec![def_sc; c_pad];
                                        let mut nz = vec![0i32; c_pad];
                                        for h_tot in 0..n_heads_tot {
                                            let src_ch = h_tot * d_dim;
                                            let dst_ch = h_tot * d_pad;
                                            ns[dst_ch..dst_ch + d_dim]
                                                .copy_from_slice(&scales[src_ch..src_ch + d_dim]);
                                            nz[dst_ch..dst_ch + d_dim]
                                                .copy_from_slice(&zps[src_ch..src_ch + d_dim]);
                                        }
                                        QuantParam::PerChannel { axis: *axis, scales: ns, zps: nz }
                                    }
                                    other => other.clone(),
                                }
                            };
                            let new_wq = pad_q(&graph.tensors[base_w.0].quant);
                            let new_bq = pad_q(&graph.tensors[base_b.0].quant);
                            let new_wf32 = graph.tensors[base_w.0].fp32_const.as_ref().map(|wf| {
                                let mut out = vec![0.0f32; c_pad * base_ic];
                                if wf.len() == c_in * base_ic {
                                    for h_tot in 0..n_heads_tot {
                                        let src_ch = h_tot * d_dim;
                                        let dst_ch = h_tot * d_pad;
                                        out[dst_ch * base_ic..(dst_ch + d_dim) * base_ic]
                                            .copy_from_slice(&wf[src_ch * base_ic..(src_ch + d_dim) * base_ic]);
                                    }
                                }
                                out
                            });
                            let new_bf32 = graph.tensors[base_b.0].fp32_const.as_ref().map(|bf| {
                                let mut out = vec![0.0f32; c_pad];
                                if bf.len() == c_in {
                                    for h_tot in 0..n_heads_tot {
                                        let src_ch = h_tot * d_dim;
                                        let dst_ch = h_tot * d_pad;
                                        out[dst_ch..dst_ch + d_dim]
                                            .copy_from_slice(&bf[src_ch..src_ch + d_dim]);
                                    }
                                }
                                out
                            });
                            let new_w = graph.add_tensor(
                                format!("{w_name}_hpad"),
                                vec![c_pad, base_ic, 1, 1],
                                DType::Int8,
                                new_wq,
                                TensorRole::Constant,
                                Some(w_new),
                            );
                            graph.tensors[new_w.0].fp32_const = new_wf32;
                            let new_b = graph.add_tensor(
                                format!("{b_name}_hpad"),
                                vec![c_pad],
                                DType::Int32,
                                new_bq,
                                TensorRole::Constant,
                                Some(b_new),
                            );
                            graph.tensors[new_b.0].fp32_const = new_bf32;
                            out_nodes[pidx].inputs[1] = new_w;
                            out_nodes[pidx].inputs[2] = new_b;
                            if let GraphOp::Conv { group, .. } = &mut out_nodes[pidx].op {
                                if *group == c_in as u32 {
                                    *group = c_pad as u32;
                                }
                            }
                            let out_t = out_nodes[pidx].outputs[0];
                            graph.tensors[out_t.0].shape[1] = c_pad;
                        };
                        let (pidx, mm_opt) = qkv_chain.unwrap();
                        if let Some(mm_idx) = mm_opt {
                            pad_conv_oc(graph, out_nodes, mm_idx);
                        }
                        pad_conv_oc(graph, out_nodes, pidx);
                        let mut heads = Vec::with_capacity(h_dim);
                        for hi in 0..h_dim {
                            let ch_off = ((st * h_dim + hi) * d_pad) as u32;
                            let h_tid = graph.add_intermediate(
                                format!("{out_name}_h{hi}"),
                                vec![1, d_dim, l_dim],
                                x_dtype,
                                out_q.clone(),
                            );
                            push_node(
                                out_nodes,
                                format!("{node_name}_qkv{st}_h{hi}"),
                                GraphOp::Max { a_ch_offset: ch_off, b_ch_offset: ch_off },
                                vec![x_tid, x_tid],
                                vec![h_tid],
                            );
                            heads.push(h_tid);
                        }
                        views.insert(out_tid, NdView::MultiHead { heads, is_t: true, scale: 1.0, win: None });
                        return Ok(());
                    }

                    // Fallback: fuse QKV projection Conv1x1 weights directly into per-head Conv1x1!
                    let fused_qkv_src = emitted_producer.get(&x_tid).and_then(|&pid| {
                        let pnode = &out_nodes[pid.0];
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
                            let wt = &graph.tensors[pnode.inputs[1].0];
                            let bt = &graph.tensors[pnode.inputs[2].0];
                            if wt.shape.len() == 4
                                && wt.shape[0] == c_in
                                && wt.shape[2] == 1
                                && wt.shape[3] == 1
                                && wt.const_data.is_some()
                                && bt.const_data.is_some()
                            {
                                return Some((pnode.inputs[0], pnode.inputs[1], pnode.inputs[2], wt.shape[1]));
                            }
                        }
                        None
                    });
                    let ws = 1.0f32 / 127.0f32;
                    let mut heads = Vec::with_capacity(h_dim);
                    for hi in 0..h_dim {
                        let ch_base = (st * h_dim + hi) * d_dim;
                        let (conv_in, w_tid, b_tid) = if let Some((base_x, base_w, base_b, base_ic)) = fused_qkv_src {
                            let bw_raw = graph.tensors[base_w.0].const_data.as_deref().unwrap()
                                [ch_base * base_ic..(ch_base + d_dim) * base_ic]
                                .to_vec();
                            let bb_raw = graph.tensors[base_b.0].const_data.as_deref().unwrap()
                                [ch_base * 4..(ch_base + d_dim) * 4]
                                .to_vec();
                            let (w_sc, w_zp) = match &graph.tensors[base_w.0].quant {
                                QuantParam::PerChannel { scales, zps, .. } => {
                                    (scales[ch_base..ch_base + d_dim].to_vec(), zps[ch_base..ch_base + d_dim].to_vec())
                                }
                                _ => (vec![ws; d_dim], vec![0; d_dim]),
                            };
                            let (b_sc, b_zp) = match &graph.tensors[base_b.0].quant {
                                QuantParam::PerChannel { scales, zps, .. } => {
                                    (scales[ch_base..ch_base + d_dim].to_vec(), zps[ch_base..ch_base + d_dim].to_vec())
                                }
                                _ => (vec![in_sc * ws; d_dim], vec![0; d_dim]),
                            };
                            let w_t = graph.add_tensor(
                                format!("{node_name}_qkv{st}_h{hi}_w"),
                                vec![d_dim, base_ic, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel { axis: 0, scales: w_sc, zps: w_zp },
                                TensorRole::Constant,
                                Some(bw_raw),
                            );
                            let b_t = graph.add_tensor(
                                format!("{node_name}_qkv{st}_h{hi}_b"),
                                vec![d_dim],
                                DType::Int32,
                                QuantParam::PerChannel { axis: 0, scales: b_sc, zps: b_zp },
                                TensorRole::Constant,
                                Some(bb_raw),
                            );
                            (base_x, w_t, b_t)
                        } else {
                            let mut w_data = vec![0u8; d_dim * c_in];
                            for j in 0..d_dim {
                                w_data[j * c_in + (ch_base + j)] = 127i8 as u8;
                            }
                            let w_scales = vec![ws; d_dim];
                            let w_t = graph.add_weight_i8(
                                format!("{node_name}_qkv{st}_h{hi}_w"),
                                vec![d_dim, c_in, 1, 1],
                                w_scales.clone(),
                                w_data,
                            );
                            let b_t = graph.add_zero_bias(format!("{node_name}_qkv{st}_h{hi}_b"), in_sc, &w_scales);
                            (x_tid, w_t, b_t)
                        };
                        let h_tid = graph.add_intermediate(
                            format!("{out_name}_h{hi}"),
                            vec![1, d_dim, l_dim],
                            x_dtype,
                            out_q.clone(),
                        );
                        push_node(
                            out_nodes,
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
                    views.insert(out_tid, NdView::MultiHead { heads, is_t: true, scale: 1.0, win: None });
                    return Ok(());
                }
            }
            NdView::Packed4d { tid: x, k: k_dim, m: m_dim, s: s_dim, spatial } => {
                let ax = if raw_ax < 0 { raw_ax + 4 } else { raw_ax };
                if ax == 2 {
                    let en = (ends[0].max(0) as usize).min(m_dim);
                    let m_out = en.saturating_sub(st);
                    let c_in = k_dim * m_dim;
                    let c_out = k_dim * m_out;
                    graph.tensors[out_tid.0].shape = vec![1, c_out, s_dim];
                    let mut w_data = vec![0u8; c_out * c_in];
                    for ki in 0..k_dim {
                        for ji in 0..m_out {
                            w_data[(ki * m_out + ji) * c_in + (ki * m_dim + st + ji)] = 127i8 as u8;
                        }
                    }
                    push_selector_conv1x1(graph, out_nodes, node_name.to_string(), x, out_tid, c_out, c_in, w_data);
                    views.insert(out_tid, NdView::Packed4d { tid: out_tid, k: k_dim, m: m_out, s: s_dim, spatial });
                    return Ok(());
                }
            }
            NdView::Direct(x) => {
                let x_sh = graph.tensors[x.0].shape.clone();
                let ax = if raw_ax < 0 { raw_ax + x_sh.len() as i64 } else { raw_ax };
                if (x_sh.len() == 4 || x_sh.len() == 3) && ax == 1 {
                    let c_in = x_sh[1];
                    let en = (ends[0].max(0) as usize).min(c_in);
                    let c_out = en.saturating_sub(st);
                    let mut w_data = vec![0u8; c_out * c_in];
                    for c in 0..c_out {
                        w_data[c * c_in + (st + c)] = 127i8 as u8;
                    }
                    push_selector_conv1x1(graph, out_nodes, node_name.to_string(), x, out_tid, c_out, c_in, w_data);
                    views.insert(out_tid, NdView::Direct(out_tid));
                    return Ok(());
                }
            }
            _ => {}
        }
    }
    bail!("Unsupported Slice node {node_name} (axes={axes:?}, starts={starts:?}, ends={ends:?})");
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn lower_gather(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    use_cnt: &HashMap<TensorId, usize>,
    node_name: &str,
    in_view: NdView,
    in_orig_sh: &[usize],
    out_orig_sh: &[usize],
    out_tid: TensorId,
    raw_axis: i32,
    indices: &[i64],
    idx_shape: &[usize],
) -> Result<()> {
    // 5D packed QKV `[qkv, 1, H, L, D]` scalar Gather(axis=0, idx=0/1/2) -> MultiHead `[1, H, L, D]`.
    if let NdView::Qkv5d { qkv, .. } = in_view {
        let ax = if raw_axis < 0 { raw_axis + 5 } else { raw_axis };
        if ax == 0 && indices.len() == 1 {
            let idx = indices[0];
            let norm_idx = if idx < 0 { idx + qkv as i64 } else { idx };
            if norm_idx >= 0 && (norm_idx as usize) < qkv {
                return lower_slice(
                    graph,
                    out_nodes,
                    views,
                    emitted_producer,
                    use_cnt,
                    node_name,
                    in_view,
                    in_orig_sh,
                    out_orig_sh,
                    out_tid,
                    &[norm_idx],
                    &[norm_idx + 1],
                    &[0],
                    &[1],
                );
            }
        }
    }
    let NdView::Nlc { tid: x, .. } = in_view else {
        bail!("Unsupported Gather node {node_name} (axis={raw_axis})");
    };
    let out_name = graph.tensors[out_tid.0].name.clone();
    // Case A: Contiguous frame-window Gather on NLC `[G, chunk_h, C]` -> `[B, k, chunk_h, C]` (YamNet)
    if raw_axis == 0 && idx_shape.len() == 2 && in_orig_sh.len() == 3 {
        let (b_cnt, win_k) = (idx_shape[0], idx_shape[1]);
        let (g_cnt, chunk_h, c_dim) = (in_orig_sh[0], in_orig_sh[1], in_orig_sh[2]);
        let contig = (0..b_cnt).all(|bi| {
            let base = indices[bi * win_k];
            base >= 0
                && (base as usize) + win_k <= g_cnt
                && (0..win_k).all(|j| indices[bi * win_k + j] == base + (j as i64))
        });
        if contig {
            let x_sh = graph.tensors[x.0].shape.clone();
            let t_len = if x_sh.len() == 4 { x_sh[2] * x_sh[3] } else { x_sh[2] };
            if x_sh[1] == c_dim && t_len == g_cnt * chunk_h {
                if let Some(factors) = factor_le7(c_dim) {
                    let x_dtype = graph.tensors[x.0].dtype;
                    let x_quant = graph.tensors[x.0].quant.clone();
                    let cur = emit_width_unfold(
                        graph,
                        out_nodes,
                        x,
                        c_dim,
                        t_len,
                        &factors,
                        &x_quant,
                        node_name,
                    );
                    let win_h = win_k * chunk_h;
                    let mut batch_outs = Vec::with_capacity(b_cnt);
                    for bi in 0..b_cnt {
                        let y0 = (indices[bi * win_k] as usize) * chunk_h;
                        let bt = graph.add_intermediate(
                            format!("{out_name}_b{bi}"),
                            vec![1, 1, win_h, c_dim],
                            x_dtype,
                            x_quant.clone(),
                        );
                        push_node(
                            out_nodes,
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
                    graph.tensors[out_tid.0].shape = vec![b_cnt, 1, win_h, c_dim];
                    let id = push_node(
                        out_nodes,
                        format!("{node_name}_bpack"),
                        GraphOp::Concat { axis: 0 },
                        batch_outs,
                        vec![out_tid],
                    );
                    emitted_producer.insert(out_tid, id);
                    views.insert(out_tid, NdView::Direct(out_tid));
                    return Ok(());
                }
            }
        }
    }
    // Case B: CLS token Gather(x, idx=0, axis=1) on NLC `[1, C, T]` / `[1, C, 1, T]`
    if raw_axis == 1 && indices == [0] {
        let x_sh = graph.tensors[x.0].shape.clone();
        let c_dim = x_sh[1];
        let t_len = if x_sh.len() == 4 { x_sh[2] * x_sh[3] } else { x_sh[2] };
        let mut cur = x;
        let mut cur_len = t_len;
        if x_sh.len() == 3 {
            graph.tensors[cur.0].shape = vec![1, c_dim, 1, t_len];
        }
        let x_dtype = graph.tensors[x.0].dtype;
        let x_quant = graph.tensors[x.0].quant.clone();
        let y_quant = graph.tensors[out_tid.0].quant.clone();
        let mut step = 0usize;
        while cur_len > 1 {
            let s = if cur_len >= 7 { 7 } else { cur_len };
            let next_len = cur_len.div_ceil(s);
            let is_last = next_len == 1;
            let nxt = if is_last {
                graph.tensors[out_tid.0].shape = vec![1, c_dim, 1, 1];
                out_tid
            } else {
                graph.add_intermediate(
                    format!("{node_name}_cls_s{step}"),
                    vec![1, c_dim, 1, next_len],
                    x_dtype,
                    x_quant.clone(),
                )
            };
            let ws = 1.0f32 / 127.0f32;
            let in_sc = graph.tensor_scale(cur);
            let mut w_data = vec![0u8; c_dim * s];
            for ch in 0..c_dim {
                w_data[ch * s] = 127i8 as u8;
            }
            let w_scales = vec![ws; c_dim];
            let w_tid = graph.add_weight_i8(
                format!("{node_name}_cls_s{step}_w"),
                vec![c_dim, 1, 1, s],
                w_scales.clone(),
                w_data,
            );
            let b_tid = graph.add_zero_bias(format!("{node_name}_cls_s{step}_b"), in_sc, &w_scales);
            let pad_r = ((next_len - 1) * s + s).saturating_sub(cur_len) as u32;
            let id = push_node(
                out_nodes,
                format!("{node_name}_cls_s{step}"),
                GraphOp::Conv {
                    stride: [1, s as u32],
                    pads: [0, 0, 0, pad_r],
                    group: c_dim as u32,
                    dilation: [1, 1],
                    act: ActKind::None,
                },
                vec![cur, w_tid, b_tid],
                vec![nxt],
            );
            if is_last {
                graph.tensors[out_tid.0].quant = y_quant.clone();
                emitted_producer.insert(out_tid, id);
            }
            cur = nxt;
            cur_len = next_len;
            step += 1;
        }
        views.insert(out_tid, NdView::Direct(out_tid));
        return Ok(());
    }
    bail!("Unsupported Gather node {node_name} (axis={raw_axis})");
}

#[allow(clippy::too_many_arguments)]
fn lower_split(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    node_name: &str,
    in_view: NdView,
    outputs: &[TensorId],
    raw_axis: i32,
    raw_splits: &[usize],
) -> Result<()> {
    let mut splits = raw_splits.to_vec();
    match in_view {
        NdView::WinQkv4d { tid: x, gh, gw, ws_h, ws_w, h: h_dim, m: m_dim } => {
            let ax = if raw_axis < 0 { raw_axis + 4 } else { raw_axis };
            if ax == 3 {
                if splits.is_empty() && !outputs.is_empty() {
                    let n_out = outputs.len();
                    let base = m_dim / n_out;
                    let rem = m_dim % n_out;
                    splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                }
                let c_in = h_dim * m_dim;
                let (full_h, full_w) = (gh * ws_h, gw * ws_w);
                let x_dtype = graph.tensors[x.0].dtype;
                let mut m_off = 0usize;
                for (si, (&m_i, &out_tid)) in splits.iter().zip(outputs.iter()).enumerate() {
                    let out_name = graph.tensors[out_tid.0].name.clone();
                    let out_q = graph.tensors[out_tid.0].quant.clone();
                    let mut full_heads = Vec::with_capacity(h_dim);
                    for hi in 0..h_dim {
                        let mut w_data = vec![0u8; m_i * c_in];
                        for j in 0..m_i {
                            w_data[j * c_in + (hi * m_dim + m_off + j)] = 127i8 as u8;
                        }
                        let fh = graph.add_intermediate(
                            format!("{out_name}_full_h{hi}"),
                            vec![1, m_i, full_h, full_w],
                            x_dtype,
                            out_q.clone(),
                        );
                        push_selector_conv1x1(
                            graph,
                            out_nodes,
                            format!("{node_name}_s{si}_h{hi}"),
                            x,
                            fh,
                            m_i,
                            c_in,
                            w_data,
                        );
                        full_heads.push(fh);
                    }
                    let mut slices = Vec::with_capacity(gh * gw * h_dim);
                    for wy in 0..gh {
                        for wx in 0..gw {
                            let wi = wy * gw + wx;
                            for (hi, &fh) in full_heads.iter().enumerate() {
                                let wh = graph.add_intermediate(
                                    format!("{out_name}_w{wi}_h{hi}"),
                                    vec![1, m_i, ws_h, ws_w],
                                    x_dtype,
                                    out_q.clone(),
                                );
                                push_node(
                                    out_nodes,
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
                    views.insert(
                        out_tid,
                        NdView::MultiHead {
                            heads: slices,
                            is_t: true,
                            scale: 1.0,
                            win: Some((gh, gw, ws_h, ws_w, h_dim)),
                        },
                    );
                    m_off += m_i;
                }
                return Ok(());
            }
        }
        NdView::Packed4d { tid: x, k: h_dim, m: m_dim, s: s_dim, spatial } => {
            let ax = if raw_axis < 0 { raw_axis + 4 } else { raw_axis };
            if ax == 2 {
                if splits.is_empty() && !outputs.is_empty() {
                    let n_out = outputs.len();
                    let base = m_dim / n_out;
                    let rem = m_dim % n_out;
                    splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                }
                let c_in = h_dim * m_dim;
                let x_dtype = graph.tensors[x.0].dtype;
                let mut m_off = 0usize;
                for (si, (&m_i, &out_tid)) in splits.iter().zip(outputs.iter()).enumerate() {
                    let out_name = graph.tensors[out_tid.0].name.clone();
                    let out_q = graph.tensors[out_tid.0].quant.clone();
                    let mut heads = Vec::with_capacity(h_dim);
                    for hi in 0..h_dim {
                        let mut w_data = vec![0u8; m_i * c_in];
                        for j in 0..m_i {
                            w_data[j * c_in + (hi * m_dim + m_off + j)] = 127i8 as u8;
                        }
                        let h_sh = if let Some((hs, ws_sp)) = spatial {
                            vec![1, m_i, hs, ws_sp]
                        } else {
                            vec![1, m_i, s_dim]
                        };
                        let h_tid = graph.add_intermediate(format!("{out_name}_h{hi}"), h_sh, x_dtype, out_q.clone());
                        push_selector_conv1x1(
                            graph,
                            out_nodes,
                            format!("{node_name}_s{si}_h{hi}"),
                            x,
                            h_tid,
                            m_i,
                            c_in,
                            w_data,
                        );
                        heads.push(h_tid);
                    }
                    views.insert(out_tid, NdView::MultiHead { heads, is_t: false, scale: 1.0, win: None });
                    m_off += m_i;
                }
                return Ok(());
            }
        }
        NdView::Nlc { tid: x, .. } => {
            let x_sh = graph.tensors[x.0].shape.clone();
            let rank = x_sh.len() as i32;
            let mut axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
            if axis == 2 {
                axis = 1;
                let t_len = if x_sh.len() == 4 { x_sh[2] * x_sh[3] } else { x_sh[2] };
                if splits.is_empty() && !outputs.is_empty() {
                    let dim = x_sh[1];
                    let n_out = outputs.len();
                    let base = dim / n_out;
                    let rem = dim % n_out;
                    splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                }
                for (&sp, &o_tid) in splits.iter().zip(outputs.iter()) {
                    graph.tensors[o_tid.0].shape = vec![1, sp, t_len];
                    views.insert(o_tid, NdView::Nlc { tid: o_tid, win_grid: None });
                }
            } else {
                for &o_tid in outputs {
                    views.insert(o_tid, NdView::Direct(o_tid));
                }
            }
            let id = push_node(
                out_nodes,
                node_name.to_string(),
                GraphOp::Split { axis, splits },
                vec![x],
                outputs.to_vec(),
            );
            for &o_tid in outputs {
                emitted_producer.insert(o_tid, id);
            }
            return Ok(());
        }
        _ => {}
    }
    let x = in_view.tid().unwrap();
    let x_sh = graph.tensors[x.0].shape.clone();
    let rank = x_sh.len() as i32;
    let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
    if splits.is_empty() && !outputs.is_empty() {
        let dim = x_sh[axis as usize];
        let n_out = outputs.len();
        let base = dim / n_out;
        let rem = dim % n_out;
        splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
    }
    let id = push_node(
        out_nodes,
        node_name.to_string(),
        GraphOp::Split { axis, splits },
        vec![x],
        outputs.to_vec(),
    );
    for &o_tid in outputs {
        emitted_producer.insert(o_tid, id);
        views.insert(o_tid, NdView::Direct(o_tid));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_concat(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    node_name: &str,
    inputs: &[TensorId],
    out_tid: TensorId,
    raw_axis: i32,
) -> Result<()> {
    let out_name = graph.tensors[out_tid.0].name.clone();
    // 1. Multi-head sequence-axis Concat (KV-cache)
    let all_mh = !inputs.is_empty()
        && inputs.iter().all(|t| matches!(views.get(t), Some(NdView::MultiHead { is_t: true, .. })));
    if all_mh && raw_axis == 1 {
        let first_heads = match &views[&inputs[0]] {
            NdView::MultiHead { heads, .. } => heads.clone(),
            _ => unreachable!(),
        };
        let h_cnt = first_heads.len();
        if inputs.iter().all(|t| matches!(&views[t], NdView::MultiHead { heads, .. } if heads.len() == h_cnt)) {
            let out_q = graph.tensors[out_tid.0].quant.clone();
            let h_dtype = graph.tensors[first_heads[0].0].dtype;
            let d_dim = graph.tensors[first_heads[0].0].shape[1];
            let t_tot: usize = inputs
                .iter()
                .map(|t| {
                    let h0 = match &views[t] {
                        NdView::MultiHead { heads, .. } => heads[0],
                        _ => unreachable!(),
                    };
                    let sh = &graph.tensors[h0.0].shape;
                    if sh.len() == 4 { sh[2] * sh[3] } else { sh[2] }
                })
                .sum();
            let mut out_heads = Vec::with_capacity(h_cnt);
            for hi in 0..h_cnt {
                let h_ins: Vec<TensorId> = inputs
                    .iter()
                    .map(|t| match &views[t] {
                        NdView::MultiHead { heads, .. } => heads[hi],
                        _ => unreachable!(),
                    })
                    .collect();
                let oh = graph.add_intermediate(format!("{out_name}_h{hi}"), vec![1, d_dim, t_tot], h_dtype, out_q.clone());
                push_node(out_nodes, format!("{node_name}_h{hi}"), GraphOp::Concat { axis: 2 }, h_ins, vec![oh]);
                out_heads.push(oh);
            }
            views.insert(out_tid, NdView::MultiHead { heads: out_heads, is_t: true, scale: 1.0, win: None });
            return Ok(());
        }
    }

    // 2. Prepend constant CLS token `[1, 1, C]` to NLC `[1, C, 1, T]` (CLIP ViT)
    if inputs.len() == 2 && raw_axis == 1 {
        let cls_pair = if let Some(ct) = const_f32_vals(graph, inputs[0]) {
            Some((ct, inputs[1], true))
        } else if let Some(ct) = const_f32_vals(graph, inputs[1]) {
            Some((ct, inputs[0], false))
        } else {
            None
        };
        if let Some(((cls_vals, cls_dims), act_raw, cls_first)) = cls_pair {
            if let NdView::Nlc { tid: act_tid, .. } = views[&act_raw].clone() {
                let ash = graph.tensors[act_tid.0].shape.clone();
                let c_dim = ash[1];
                if cls_dims == [1, 1, c_dim] {
                    let t_act = if ash.len() == 4 { ash[2] * ash[3] } else { ash[2] };
                    let (mut cur_h, mut cur_w) = if ash.len() == 4 { (ash[2], ash[3]) } else { (1, t_act) };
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
                    let mut cur = act_tid;
                    let mut step = 0usize;
                    let dtype = graph.tensors[act_tid.0].dtype;
                    let a_quant = graph.tensors[act_tid.0].quant.clone();
                    let y_quant = graph.tensors[out_tid.0].quant.clone();
                    for f in factor_le7(cur_h) {
                        if cur_h == 1 { break; }
                        let nh = cur_h / f;
                        let nxt = graph.add_intermediate(format!("{node_name}_cls_h{step}"), vec![1, c_dim, nh, cur_w], dtype, a_quant.clone());
                        let ws = 1.0f32 / 127.0f32;
                        let in_sc = graph.tensor_scale(cur);
                        let w_tid = graph.add_weight_i8(format!("{node_name}_cls_h{step}_w"), vec![c_dim, 1, f, 1], vec![ws; c_dim], vec![0u8; c_dim * f]);
                        let b_tid = graph.add_zero_bias(format!("{node_name}_cls_h{step}_b"), in_sc, &vec![ws; c_dim]);
                        push_node(out_nodes, format!("{node_name}_cls_h{step}"), GraphOp::Conv { stride: [f as u32, 1], pads: [0; 4], group: c_dim as u32, dilation: [1, 1], act: ActKind::None }, vec![cur, w_tid, b_tid], vec![nxt]);
                        cur = nxt;
                        cur_h = nh;
                        step += 1;
                    }
                    let w_factors = factor_le7(cur_w);
                    for (fi, &f) in w_factors.iter().enumerate() {
                        if cur_w == 1 { break; }
                        let nw = cur_w / f;
                        let is_last = fi + 1 == w_factors.len() && nw == 1;
                        let nxt = graph.add_intermediate(
                            format!("{node_name}_cls_w{step}"),
                            vec![1, c_dim, 1, nw],
                            dtype,
                            if is_last { y_quant.clone() } else { a_quant.clone() },
                        );
                        let ws = 1.0f32 / 127.0f32;
                        let in_sc = graph.tensor_scale(cur);
                        let w_tid = graph.add_weight_i8(format!("{node_name}_cls_w{step}_w"), vec![c_dim, 1, 1, f], vec![ws; c_dim], vec![0u8; c_dim * f]);
                        let bs = (in_sc * ws).max(1e-12);
                        let b_bytes = if is_last {
                            let mut bb = Vec::with_capacity(c_dim * 4);
                            for &cv in &cls_vals {
                                bb.extend_from_slice(&(((cv as f64) / (bs as f64)).round() as i32).to_le_bytes());
                            }
                            bb
                        } else {
                            vec![0u8; c_dim * 4]
                        };
                        let b_tid = graph.add_bias_i32(format!("{node_name}_cls_w{step}_b"), vec![bs; c_dim], b_bytes);
                        push_node(out_nodes, format!("{node_name}_cls_w{step}"), GraphOp::Conv { stride: [1, f as u32], pads: [0; 4], group: c_dim as u32, dilation: [1, 1], act: ActKind::None }, vec![cur, w_tid, b_tid], vec![nxt]);
                        cur = nxt;
                        cur_w = nw;
                        step += 1;
                    }
                    let cls_tid = cur;
                    graph.tensors[out_tid.0].shape = vec![1, c_dim, 1, t_act + 1];
                    let cat_ins = if cls_first { vec![cls_tid, act_tid] } else { vec![act_tid, cls_tid] };
                    let id = push_node(out_nodes, node_name.to_string(), GraphOp::Concat { axis: 2 }, cat_ins, vec![out_tid]);
                    emitted_producer.insert(out_tid, id);
                    views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: None });
                    return Ok(());
                }
            }
        }
    }

    // 3. Packed4d Concat along axis=2
    let mut p4_info: Option<(usize, usize)> = None;
    let mut p4_ms: Vec<usize> = Vec::with_capacity(inputs.len());
    let mut all_p4 = !inputs.is_empty() && raw_axis == 2;
    for &inp in inputs {
        if let Some(NdView::Packed4d { k, m, s, .. }) = views.get(&inp) {
            if let Some((k0, s0)) = p4_info {
                if k0 != *k || s0 != *s { all_p4 = false; break; }
            } else {
                p4_info = Some((*k, *s));
            }
            p4_ms.push(*m);
        } else {
            all_p4 = false;
            break;
        }
    }
    if all_p4 {
        let (k_dim, s_dim) = p4_info.unwrap();
        let m_tot: usize = p4_ms.iter().sum();
        let c_tot = k_dim * m_tot;
        let tids: Vec<TensorId> = inputs.iter().map(|t| views[t].tid().unwrap()).collect();
        graph.tensors[out_tid.0].shape = vec![1, c_tot, s_dim];
        let mut scattered = Vec::with_capacity(tids.len());
        let mut m_off = 0usize;
        for (bi, (&in_tid, &m_i)) in tids.iter().zip(p4_ms.iter()).enumerate() {
            let c_in = k_dim * m_i;
            let mut w_data = vec![0u8; c_tot * c_in];
            for ki in 0..k_dim {
                for ji in 0..m_i {
                    let dst_c = ki * m_tot + m_off + ji;
                    let src_c = ki * m_i + ji;
                    w_data[dst_c * c_in + src_c] = 127i8 as u8;
                }
            }
            let b_out = if tids.len() == 1 {
                out_tid
            } else {
                graph.add_intermediate_like(format!("{node_name}_p4scat{bi}"), out_tid, vec![1, c_tot, s_dim])
            };
            push_selector_conv1x1(graph, out_nodes, format!("{node_name}_p4scat{bi}"), in_tid, b_out, c_tot, c_in, w_data);
            scattered.push(b_out);
            m_off += m_i;
        }
        if scattered.len() > 1 {
            let mut acc = scattered[0];
            for (bi, &rhs) in scattered[1..].iter().enumerate() {
                let dst = if bi + 2 == scattered.len() {
                    out_tid
                } else {
                    graph.add_intermediate_like(format!("{node_name}_p4add{bi}"), out_tid, vec![1, c_tot, s_dim])
                };
                push_node(out_nodes, format!("{node_name}_p4add{bi}"), GraphOp::Add, vec![acc, rhs], vec![dst]);
                acc = dst;
            }
        }
        views.insert(out_tid, NdView::Packed4d { tid: out_tid, k: k_dim, m: m_tot, s: s_dim, spatial: None });
        return Ok(());
    }

    // 4. NLC Concat along axis=1 -> physical axis=2
    let tids: Vec<TensorId> = inputs.iter().map(|t| views[t].tid().unwrap_or(*t)).collect();
    let all_nlc = !inputs.is_empty() && inputs.iter().all(|t| views[t].is_nlc());
    if all_nlc && raw_axis == 1 {
        let k_dim = graph.tensors[tids[0].0].shape[1];
        let n_tot: usize = tids
            .iter()
            .map(|&t| {
                let sh = &graph.tensors[t.0].shape;
                if sh.len() == 4 { sh[2] * sh[3] } else { sh[2] }
            })
            .sum();
        graph.tensors[out_tid.0].shape = vec![1, k_dim, n_tot];
        let id = push_node(out_nodes, node_name.to_string(), GraphOp::Concat { axis: 2 }, tids, vec![out_tid]);
        emitted_producer.insert(out_tid, id);
        views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: None });
        return Ok(());
    }

    let rank = graph.tensors[tids[0].0].shape.len() as i32;
    let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
    let id = push_node(out_nodes, node_name.to_string(), GraphOp::Concat { axis }, tids, vec![out_tid]);
    emitted_producer.insert(out_tid, id);
    if graph.tensors[out_tid.0].logical_layout == LogicalLayout::Nlc {
        views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: None });
    } else {
        views.insert(out_tid, NdView::Direct(out_tid));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_matmul(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    tr_cache: &mut HashMap<TensorId, TensorId>,
    node_name: &str,
    a_in: TensorId,
    b_in: TensorId,
    out_tid: TensorId,
    out_orig_sh: &[usize],
    trans_a: bool,
    trans_b: bool,
    scale_mul: f32,
) -> Result<()> {
    let out_name = graph.tensors[out_tid.0].name.clone();
    // 1. Multi-head dynamic MatMul
    if let (
        NdView::MultiHead { heads: a_heads, is_t: a_t, scale: a_sc, win: a_win },
        NdView::MultiHead { heads: b_heads, is_t: b_t, scale: b_sc, win: b_win },
    ) = (views[&a_in].clone(), views[&b_in].clone())
    {
        if a_heads.len() == b_heads.len() {
            let out_q = graph.tensors[out_tid.0].quant.clone();
            let h_dtype = graph.tensors[a_heads[0].0].dtype;
            let (m_out, n_out) = if out_orig_sh.len() >= 2 {
                (out_orig_sh[out_orig_sh.len() - 2], out_orig_sh[out_orig_sh.len() - 1])
            } else {
                (1, 1)
            };
            let swap_trans = a_t && !b_t;
            let swap_both = a_t && b_t;
            let out_is_t = swap_trans || swap_both;
            let mm_scale = scale_mul * a_sc * b_sc;
            let mut out_heads = Vec::with_capacity(a_heads.len());
            for (hi, (&ha, &hb)) in a_heads.iter().zip(b_heads.iter()).enumerate() {
                let (lhs, rhs, ta, tb, phys_m, phys_n) = if swap_trans {
                    (hb, ha, true, false, n_out, m_out)
                } else if swap_both {
                    (hb, ha, false, false, n_out, m_out)
                } else {
                    (ha, hb, a_t, b_t, m_out, n_out)
                };
                let rhs_sh = &graph.tensors[rhs.0].shape;
                let h_out_sh = if !tb && rhs_sh.len() == 4 && rhs_sh[2] * rhs_sh[3] == phys_n {
                    vec![1, phys_m, rhs_sh[2], rhs_sh[3]]
                } else {
                    vec![1, phys_m, phys_n]
                };
                let oh = graph.add_intermediate(format!("{out_name}_h{hi}"), h_out_sh, h_dtype, out_q.clone());
                let id = push_node(
                    out_nodes,
                    format!("{node_name}_h{hi}"),
                    GraphOp::MatMul { trans_a: ta, trans_b: tb, scale_mul: mm_scale },
                    vec![lhs, rhs],
                    vec![oh],
                );
                emitted_producer.insert(oh, id);
                out_heads.push(oh);
            }
            views.insert(
                out_tid,
                NdView::MultiHead { heads: out_heads, is_t: out_is_t, scale: 1.0, win: a_win.or(b_win) },
            );
            return Ok(());
        }
    }

    // 2. Static-weight MatMul(X, W_const [N, K]) -> 1x1 Conv
    if graph.tensors[b_in.0].role == TensorRole::Constant && graph.tensors[b_in.0].dtype == DType::Int8 {
        let w_sh = graph.tensors[b_in.0].shape.clone();
        if w_sh.len() == 2 {
            let (n_dim, k_dim) = (w_sh[0], w_sh[1]);
            let av = views[&a_in].clone();
            let (x, win_grid, is_nlc) = match av {
                NdView::Nlc { tid, win_grid } => (tid, win_grid, true),
                NdView::Direct(tid) => {
                    let xsh = graph.tensors[tid.0].shape.clone();
                    if xsh.len() == 3 && (xsh[0] == 1 || xsh[1] == 1) && xsh[2] == k_dim {
                        let t_len = if xsh[0] == 1 { xsh[1] } else { xsh[0] };
                        let tr = ensure_nlc_tid(graph, out_nodes, tr_cache, tid, t_len, k_dim);
                        (tr, None, true)
                    } else {
                        (tid, None, false)
                    }
                }
                _ => (a_in, None, false),
            };
            let xsh = graph.tensors[x.0].shape.clone();
            if is_nlc {
                let l_dim = if xsh.len() == 4 { xsh[2] * xsh[3] } else { xsh[2] };
                graph.tensors[out_tid.0].shape =
                    if xsh.len() == 4 && (l_dim <= 64 || (xsh[2] > 1 && xsh[3] > 1)) {
                        vec![1, n_dim, xsh[2], xsh[3]]
                    } else {
                        vec![1, n_dim, l_dim]
                    };
                views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid });
            } else {
                views.insert(out_tid, NdView::Direct(out_tid));
            }
            graph.tensors[b_in.0].shape = vec![n_dim, k_dim, 1, 1];
            let in_sc = graph.tensor_scale(x);
            let w_scales = match &graph.tensors[b_in.0].quant {
                QuantParam::PerChannel { scales, .. } => scales.clone(),
                _ => vec![1.0; n_dim],
            };
            let b_tid = graph.add_zero_bias(format!("{node_name}_mm_b"), in_sc, &w_scales);
            let id = push_node(
                out_nodes,
                node_name.to_string(),
                GraphOp::Conv {
                    stride: [1, 1],
                    pads: [0, 0, 0, 0],
                    group: 1,
                    dilation: [1, 1],
                    act: ActKind::None,
                },
                vec![x, b_in, b_tid],
                vec![out_tid],
            );
            emitted_producer.insert(out_tid, id);
            return Ok(());
        }
    }

    // 3. Dynamic single-head MatMul
    let (a, ta) = match &views[&a_in] {
        NdView::Nlc { tid, .. } => (*tid, !trans_a),
        v => (v.tid().unwrap_or(a_in), trans_a),
    };
    let (b, tb) = match &views[&b_in] {
        NdView::Nlc { tid, .. } => (*tid, !trans_b),
        v => (v.tid().unwrap_or(b_in), trans_b),
    };
    let id = push_node(
        out_nodes,
        node_name.to_string(),
        GraphOp::MatMul { trans_a: ta, trans_b: tb, scale_mul },
        vec![a, b],
        vec![out_tid],
    );
    emitted_producer.insert(out_tid, id);
    views.insert(out_tid, NdView::Direct(out_tid));
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_binary_ew(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    tr_cache: &mut HashMap<TensorId, TensorId>,
    node_name: &str,
    op: GraphOp,
    a_in: TensorId,
    b_in: TensorId,
    out_tid: TensorId,
) -> Result<()> {
    let is_mul = matches!(op, GraphOp::Mul);
    let is_sub = matches!(op, GraphOp::Sub);
    let is_max = matches!(op, GraphOp::Max { .. });
    let is_add = matches!(op, GraphOp::Add);
    let a_const = const_f32_vals(graph, a_in);
    let b_const = const_f32_vals(graph, b_in);
    let out_name = graph.tensors[out_tid.0].name.clone();

    if a_const.is_some() ^ b_const.is_some() {
        let (act_in, (c_vals, c_dims), b_is_const) = if let Some(bc) = b_const {
            (a_in, bc, true)
        } else {
            (b_in, a_const.unwrap(), false)
        };
        let act_v = views[&act_in].clone();
        // 1. Multi-head scalar Mul -> fold into MatMul.scale_mul
        if is_mul {
            if let NdView::MultiHead { heads, is_t, scale, win } = act_v.clone() {
                if c_vals.len() == 1 {
                    let cv = c_vals[0];
                    let out_q = graph.tensors[out_tid.0].quant.clone();
                    let all_mm = heads.iter().all(|&htid| {
                        emitted_producer
                            .get(&htid)
                            .is_some_and(|&pid| matches!(out_nodes[pid.0].op, GraphOp::MatMul { .. }))
                    });
                    let new_scale = if all_mm {
                        for &htid in &heads {
                            if let Some(&pid) = emitted_producer.get(&htid) {
                                if let GraphOp::MatMul { scale_mul, .. } = &mut out_nodes[pid.0].op {
                                    *scale_mul *= cv;
                                }
                            }
                            graph.tensors[htid.0].quant = out_q.clone();
                        }
                        scale
                    } else {
                        scale * cv
                    };
                    views.insert(out_tid, NdView::MultiHead { heads, is_t, scale: new_scale, win });
                    return Ok(());
                }
            }
        }
        // 2. Multi-head relative position bias Add
        if is_add {
            if let NdView::MultiHead { heads, is_t, scale, win } = act_v.clone() {
                let h_cnt = win.map(|w| w.4).unwrap_or(heads.len());
                let (c_h, c_m, c_n) = match c_dims.as_slice() {
                    &[h, m, n] | &[1, h, m, n] => (h, m, n),
                    _ => (0, 0, 0),
                };
                if c_h == h_cnt && c_m == c_n && c_m > 0 && heads.len() % h_cnt == 0 {
                    let out_q = graph.tensors[out_tid.0].quant.clone();
                    let h_dtype = graph.tensors[heads[0].0].dtype;
                    let h_sh = graph.tensors[heads[0].0].shape.clone();
                    let mut bias_tids = Vec::with_capacity(h_cnt);
                    for hi in 0..h_cnt {
                        let base = hi * c_m * c_n;
                        let mut b_vals = vec![0.0f32; c_m * c_n];
                        if is_t {
                            for m in 0..c_m {
                                for n_i in 0..c_n {
                                    b_vals[n_i * c_m + m] = c_vals[base + m * c_n + n_i];
                                }
                            }
                        } else {
                            b_vals.copy_from_slice(&c_vals[base..base + c_m * c_n]);
                        }
                        let (q_data, q_sc, q_zp) = quantize_f32_asym_i8(&b_vals);
                        bias_tids.push(graph.add_const_i8_per_tensor(
                            format!("{node_name}_rpb_h{hi}"),
                            h_sh.clone(),
                            q_sc,
                            q_zp,
                            q_data,
                        ));
                    }
                    let mut out_heads = Vec::with_capacity(heads.len());
                    for (idx, htid) in heads.into_iter().enumerate() {
                        let oh = graph.add_intermediate(format!("{out_name}_h{idx}"), h_sh.clone(), h_dtype, out_q.clone());
                        push_node(out_nodes, format!("{node_name}_h{idx}"), GraphOp::Add, vec![htid, bias_tids[idx % h_cnt]], vec![oh]);
                        out_heads.push(oh);
                    }
                    views.insert(out_tid, NdView::MultiHead { heads: out_heads, is_t, scale, win });
                    return Ok(());
                }
            }
        }

        // 3. Regular / NLC / Packed4d constant Add/Sub/Mul
        let x = act_v.tid().unwrap_or(act_in);
        let x_sh = graph.tensors[x.0].shape.clone();
        match &act_v {
            NdView::Packed4d { k, m, s, spatial, .. } => {
                graph.tensors[out_tid.0].shape = vec![1, k * m, *s];
                views.insert(out_tid, NdView::Packed4d { tid: out_tid, k: *k, m: *m, s: *s, spatial: *spatial });
            }
            NdView::Nlc { win_grid, .. } => {
                graph.tensors[out_tid.0].shape = x_sh.clone();
                views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: *win_grid });
            }
            _ => {
                views.insert(out_tid, NdView::Direct(out_tid));
            }
        }
        // Positional embedding `[T, C]` or `[1, T, C]` on NLC `[1, C, T]`
        let t_dim_t3d = match x_sh.as_slice() {
            &[_, _, t, 1] | &[_, _, 1, t] | &[_, _, t] => t,
            _ => 0,
        };
        if act_v.is_nlc()
            && t_dim_t3d > 0
            && ((c_dims.len() == 2 && c_dims[0] == t_dim_t3d && c_dims[1] == x_sh[1])
                || (c_dims.len() == 3 && c_dims[0] == 1 && c_dims[1] == t_dim_t3d && c_dims[2] == x_sh[1]))
        {
            let c_ch = x_sh[1];
            let mut tr_vals = vec![0.0f32; c_ch * t_dim_t3d];
            for t in 0..t_dim_t3d {
                for ch in 0..c_ch {
                    tr_vals[ch * t_dim_t3d + t] = c_vals[t * c_ch + ch];
                }
            }
            let (q_data, q_sc, q_zp) = quantize_f32_asym_i8(&tr_vals);
            let c_tid = graph.add_const_i8_per_tensor(format!("{node_name}_pos_const"), x_sh, q_sc, q_zp, q_data);
            let ops = if b_is_const { vec![x, c_tid] } else { vec![c_tid, x] };
            let id = push_node(out_nodes, node_name.to_string(), op, ops, vec![out_tid]);
            emitted_producer.insert(out_tid, id);
            return Ok(());
        }
        // `[1, T, C]` / `[T, C]` on non-NLC 3D activation `[1, C, T]` or `[1, T, C]`
        if !act_v.is_nlc()
            && x_sh.len() == 3
            && x_sh[0] == 1
            && ((c_dims.len() == 2 && c_dims[0] == x_sh[1] && c_dims[1] == x_sh[2])
                || (c_dims.len() == 3 && c_dims[0] == 1 && c_dims[1] == x_sh[1] && c_dims[2] == x_sh[2]))
        {
            let (c_ch, t_len) = (x_sh[1], x_sh[2]);
            let (q_data, q_sc, q_zp) = quantize_f32_asym_i8(&c_vals);
            let c_tid = graph.add_const_i8_per_tensor(format!("{node_name}_ew_const"), vec![1, c_ch, t_len], q_sc, q_zp, q_data);
            let ops = if b_is_const { vec![x, c_tid] } else { vec![c_tid, x] };
            let id = push_node(out_nodes, node_name.to_string(), op, ops, vec![out_tid]);
            emitted_producer.insert(out_tid, id);
            return Ok(());
        }
        // `[1, T, C]` constant on non-NLC Direct `[1, T, C]` when `c_vals.len() == x_sh[2]` -> auto-NLC
        let (x_eff, x_sh_eff) = if matches!(act_v, NdView::Direct(_))
            && x_sh.len() == 3
            && (x_sh[0] == 1 || x_sh[1] == 1)
            && c_vals.len() == x_sh[2]
            && c_vals.len() != x_sh[1]
        {
            let t_len = if x_sh[0] == 1 { x_sh[1] } else { x_sh[0] };
            let tr = ensure_nlc_tid(graph, out_nodes, tr_cache, x, t_len, x_sh[2]);
            graph.tensors[out_tid.0].shape = vec![1, x_sh[2], t_len];
            views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: None });
            (tr, vec![1, x_sh[2], t_len])
        } else {
            (x, x_sh)
        };
        if (c_vals.len() == 1 || c_vals.len() == x_sh_eff[1]) && !is_max {
            let c_ch = x_sh_eff[1];
            let mut w_f = Vec::with_capacity(c_ch);
            let mut b_f = Vec::with_capacity(c_ch);
            for ch in 0..c_ch {
                let cv = if c_vals.len() == 1 { c_vals[0] } else { c_vals[ch] };
                let (wf, bf) = if is_mul {
                    (cv, 0.0f32)
                } else if is_sub && b_is_const {
                    (1.0f32, -cv)
                } else if is_sub {
                    (-1.0f32, cv)
                } else {
                    (1.0f32, cv)
                };
                w_f.push(wf);
                b_f.push(bf);
            }
            push_affine_dwconv1x1(graph, out_nodes, node_name.to_string(), x_eff, out_tid, &w_f, &b_f);
            return Ok(());
        }
        if let NdView::Packed4d { k: k_dim, m: m_dim, s: s_dim, .. } = act_v {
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
            let c_tid = graph.add_const_i8_per_tensor(format!("{node_name}_ew_const"), vec![1, c_tot, s_dim], q_sc, q_zp, q_data);
            let ops = if b_is_const { vec![x_eff, c_tid] } else { vec![c_tid, x_eff] };
            let id = push_node(out_nodes, node_name.to_string(), op, ops, vec![out_tid]);
            emitted_producer.insert(out_tid, id);
            return Ok(());
        }
        bail!("Unsupported constant elemwise shape {c_dims:?} with activation {x_sh_eff:?} ({node_name})");
    }

    // Dynamic binary elemwise
    let av = views[&a_in].clone();
    let bv = views[&b_in].clone();
    // Multi-head broadcast mask Add/Mul: `[H, T, T] op [1, T, T]`
    let mh_mask = match (&av, &bv) {
        (NdView::MultiHead { heads, is_t, scale, win }, _) => Some((heads.clone(), *is_t, *scale, *win, bv.tid().unwrap_or(b_in), false)),
        (_, NdView::MultiHead { heads, is_t, scale, win }) => Some((heads.clone(), *is_t, *scale, *win, av.tid().unwrap_or(a_in), true)),
        _ => None,
    };
    if let Some((heads, is_t, scale, win, mut o_tid, mh_is_rhs)) = mh_mask {
        let o_sh = graph.tensors[o_tid.0].shape.clone();
        let h_sh = graph.tensors[heads[0].0].shape.clone();
        if is_t && o_sh.len() == 3 && o_sh[1] == h_sh[2] && o_sh[2] == h_sh[1] {
            o_tid = ensure_nlc_tid(graph, out_nodes, tr_cache, o_tid, o_sh[1], o_sh[2]);
        }
        let out_q = graph.tensors[out_tid.0].quant.clone();
        let h_dtype = graph.tensors[heads[0].0].dtype;
        let mut out_heads = Vec::with_capacity(heads.len());
        for (hi, htid) in heads.into_iter().enumerate() {
            let oh = graph.add_intermediate(format!("{out_name}_h{hi}"), h_sh.clone(), h_dtype, out_q.clone());
            let pair = if mh_is_rhs { vec![o_tid, htid] } else { vec![htid, o_tid] };
            push_node(out_nodes, format!("{node_name}_h{hi}"), op.clone(), pair, vec![oh]);
            out_heads.push(oh);
        }
        views.insert(out_tid, NdView::MultiHead { heads: out_heads, is_t, scale, win });
        return Ok(());
    }

    let mut a = av.tid().unwrap_or(a_in);
    let mut b = bv.tid().unwrap_or(b_in);
    if av.is_nlc() && !bv.is_nlc() {
        let bsh = graph.tensors[b.0].shape.clone();
        if bsh.len() == 3 && (bsh[0] == 1 || bsh[1] == 1) {
            let t_len = if bsh[0] == 1 { bsh[1] } else { bsh[0] };
            b = ensure_nlc_tid(graph, out_nodes, tr_cache, b, t_len, bsh[2]);
        }
    } else if bv.is_nlc() && !av.is_nlc() {
        let ash = graph.tensors[a.0].shape.clone();
        if ash.len() == 3 && (ash[0] == 1 || ash[1] == 1) {
            let t_len = if ash[0] == 1 { ash[1] } else { ash[0] };
            a = ensure_nlc_tid(graph, out_nodes, tr_cache, a, t_len, ash[2]);
        }
    }
    match (&av, &bv) {
        (NdView::Packed4d { k, m, s, spatial, .. }, _) | (_, NdView::Packed4d { k, m, s, spatial, .. }) => {
            graph.tensors[out_tid.0].shape = vec![1, k * m, *s];
            views.insert(out_tid, NdView::Packed4d { tid: out_tid, k: *k, m: *m, s: *s, spatial: *spatial });
        }
        (NdView::Nlc { win_grid, .. }, _) | (_, NdView::Nlc { win_grid, .. }) => {
            graph.tensors[out_tid.0].shape = graph.tensors[if av.is_nlc() { a.0 } else { b.0 }].shape.clone();
            views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid: *win_grid });
        }
        _ => {
            views.insert(out_tid, NdView::Direct(out_tid));
        }
    }
    let id = push_node(out_nodes, node_name.to_string(), op, vec![a, b], vec![out_tid]);
    emitted_producer.insert(out_tid, id);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn lower_softmax_nd(
    graph: &mut Graph,
    out_nodes: &mut Vec<GraphNode>,
    views: &mut HashMap<TensorId, NdView>,
    emitted_producer: &mut HashMap<TensorId, NodeId>,
    node_name: &str,
    in_tid: TensorId,
    out_tid: TensorId,
    in_orig_sh: &[usize],
    raw_axis: i32,
) -> Result<()> {
    let out_name = graph.tensors[out_tid.0].name.clone();
    match views[&in_tid].clone() {
        NdView::MultiHead { heads, is_t, scale, win } => {
            let in_rank = if !in_orig_sh.is_empty() { in_orig_sh.len() as i32 } else { 4 };
            let ax = if raw_axis < 0 { raw_axis + in_rank } else { raw_axis };
            if ax == in_rank - 1 {
                let out_q = graph.tensors[out_tid.0].quant.clone();
                let phys_ax = if is_t { 1 } else { 2 };
                let mut out_heads = Vec::with_capacity(heads.len());
                for (hi, htid) in heads.into_iter().enumerate() {
                    let h_sh = graph.tensors[htid.0].shape.clone();
                    let h_dtype = graph.tensors[htid.0].dtype;
                    let oh = graph.add_intermediate(format!("{out_name}_h{hi}"), h_sh, h_dtype, out_q.clone());
                    push_node(out_nodes, format!("{node_name}_h{hi}"), GraphOp::Softmax { axis: phys_ax }, vec![htid], vec![oh]);
                    out_heads.push(oh);
                }
                views.insert(out_tid, NdView::MultiHead { heads: out_heads, is_t, scale, win });
                return Ok(());
            }
            bail!("Unsupported MultiHead Softmax axis={raw_axis} ({node_name})");
        }
        NdView::Nlc { tid: x, win_grid } => {
            let orig_rank = if !in_orig_sh.is_empty() {
                in_orig_sh.len() as i32
            } else {
                3
            };
            let axis = if raw_axis < 0 { raw_axis + orig_rank } else { raw_axis };
            let phys_ax = if axis == orig_rank - 1 { 1 } else { axis };
            graph.tensors[out_tid.0].shape = graph.tensors[x.0].shape.clone();
            let id = push_node(out_nodes, node_name.to_string(), GraphOp::Softmax { axis: phys_ax }, vec![x], vec![out_tid]);
            emitted_producer.insert(out_tid, id);
            views.insert(out_tid, NdView::Nlc { tid: out_tid, win_grid });
            Ok(())
        }
        other => {
            let x = other.tid().unwrap_or(in_tid);
            let rank = graph.tensors[x.0].shape.len() as i32;
            let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
            let id = push_node(out_nodes, node_name.to_string(), GraphOp::Softmax { axis }, vec![x], vec![out_tid]);
            emitted_producer.insert(out_tid, id);
            views.insert(out_tid, NdView::Direct(out_tid));
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qkv5d_scalar_gather_axis0_lowers_to_multihead() -> Result<()> {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
        // NLC input physically stored as [1, 3*2*16=96, 17]
        let x = g.add_tensor("x".into(), vec![1, 96, 17], DType::Int8, q.clone(), TensorRole::Input, None);
        g.tensors[x.0].logical_layout = LogicalLayout::Nlc;
        let r5 = g.add_tensor("r5".into(), vec![1, 17, 3, 2, 16], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let t5 = g.add_tensor("t5".into(), vec![3, 1, 2, 17, 16], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let q_out = g.add_tensor("q".into(), vec![1, 2, 17, 16], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let k_out = g.add_tensor("k".into(), vec![1, 2, 17, 16], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let kt = g.add_tensor("kt".into(), vec![1, 2, 16, 17], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let scores = g.add_tensor("scores".into(), vec![1, 2, 17, 17], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(scores);
        g.add_node("r5".into(), GraphOp::Reshape { target_shape: vec![1, 17, 3, 2, 16] }, vec![x], vec![r5]);
        g.add_node("t5".into(), GraphOp::Transpose { perm: vec![2, 0, 3, 1, 4] }, vec![r5], vec![t5]);
        g.add_node("gq".into(), GraphOp::Gather { axis: 0, indices: vec![0], idx_shape: vec![] }, vec![t5], vec![q_out]);
        g.add_node("gk".into(), GraphOp::Gather { axis: 0, indices: vec![1], idx_shape: vec![] }, vec![t5], vec![k_out]);
        g.add_node("kt".into(), GraphOp::Transpose { perm: vec![0, 1, 3, 2] }, vec![k_out], vec![kt]);
        g.add_node("mm".into(), GraphOp::MatMul { trans_a: false, trans_b: false, scale_mul: 0.25 }, vec![q_out, kt], vec![scores]);
        g.rebuild_use_def();

        let changed = lower_nd_views(&mut g)?;
        assert!(changed);
        assert!(
            !g.live_nodes().any(|n| matches!(n.op, GraphOp::Gather { .. })),
            "Qkv5d scalar Gather(axis=0) must be lowered"
        );
        let mm_cnt = g.live_nodes().filter(|n| matches!(n.op, GraphOp::MatMul { .. })).count();
        assert_eq!(mm_cnt, 2, "expected 2 per-head MatMuls after Qkv5d Gather lowering");
        Ok(())
    }
}
