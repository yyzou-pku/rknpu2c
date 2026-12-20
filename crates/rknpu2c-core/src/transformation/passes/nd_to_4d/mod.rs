// SPDX-License-Identifier: AGPL-3.0-only
//! Level 1 `NdTo4dPass`: Logical rank canonicalization & Reshape simplification on `Graph IR`.
//!
//! Runs as the first pass of `GraphPassManager` (before `CanonicalizePass`), ensuring:
//! 1. Consecutive `Reshape -> Reshape` chains collapse to a single `Reshape`.
//! 2. Identity / no-op `Reshape` (where `in_shape == out_shape`, or singleton-dim insert/remove
//!    preserving channel-first `NC1HWC2` atom ordering, e.g. `[1, C, 1, 1] <-> [1, C]`) is
//!    eliminated via RAUW (`replace_all_uses`).
//! 3. `LogicalLayout::Nlc` (`[1, L, C]`) tensors are tagged consistently across layout-preserving
//!    ops so downstream passes know logical vs physical axis semantics.

mod lower_nd;

use crate::ir::graph::{Graph, GraphOp, LogicalLayout, NodeId, TensorId, TensorRole};
use crate::target::TargetSpec;
use crate::transformation::passes::GraphPass;
use anyhow::Result;
use std::collections::HashMap;

fn live_user_count(graph: &Graph, tid: TensorId) -> usize {
    graph.tensors[tid.0]
        .users
        .iter()
        .filter(|&&u| !graph.node(u).dead)
        .count()
}

/// General N-D Graph IR pattern lowering (replaces legacy ONNX-import prescan heuristics):
/// 1. `Transpose([0,3,2,1]) -> MaxPool(1x1, pads=0, stride=[1,s]) -> Transpose([0,3,2,1])`
///    => `ChannelSubsample { stride_c: s }` (or identity RAUW when `s == 1`).
/// 2. `ReduceL2(x, axis=-1|1) -> Div(x, norm)` => `L2Norm(x)`.
/// 3. 5D grouped channel-broadcast elemwise:
///    `Reshape([1,M*C,H,W]->[1,M,C,H,W])` + `Reshape([1,M,H,W]->[1,M,1,H,W])` -> `Mul|Add` -> `Reshape([1,M*C,H,W])`
///    => `selector_conv1x1` channel broadcast + 4D `Mul|Add`.
/// 4. `Reshape(5D) + Reshape(4D) -> Einsum("bmchw,bnmc->bmhwn") -> ReduceMax`
///    => `MaxSigmoidAttn`.
fn lower_nd_graph_patterns(graph: &mut Graph) -> bool {
    let mut any = false;

    // 1. Transpose([0,3,2,1]) -> MaxPool(1x1, pads=0, s=[1,k]) -> Transpose([0,3,2,1])
    for t2_id in graph.live_node_ids() {
        if graph.node(t2_id).dead {
            continue;
        }
        let GraphOp::Transpose { ref perm } = graph.node(t2_id).op else {
            continue;
        };
        if perm.as_slice() != [0, 3, 2, 1] {
            continue;
        }
        let mp_tid = graph.node(t2_id).inputs[0];
        if live_user_count(graph, mp_tid) != 1 {
            continue;
        }
        let Some(mp_id) = graph.tensors[mp_tid.0].producer else { continue };
        let GraphOp::MaxPool { kernel: [1, 1], stride: [1, s_c], pads: [0, 0, 0, 0] } = graph.node(mp_id).op else {
            continue;
        };
        let t1_tid = graph.node(mp_id).inputs[0];
        if live_user_count(graph, t1_tid) != 1 {
            continue;
        }
        let Some(t1_id) = graph.tensors[t1_tid.0].producer else { continue };
        let GraphOp::Transpose { ref perm } = graph.node(t1_id).op else {
            continue;
        };
        if perm.as_slice() != [0, 3, 2, 1] {
            continue;
        }
        let x_tid = graph.node(t1_id).inputs[0];
        let y_tid = graph.node(t2_id).outputs[0];
        let s_c = s_c.max(1) as usize;
        if s_c == 1 && !graph.outputs.contains(&y_tid) {
            graph.replace_all_uses_with(y_tid, x_tid);
            graph.erase_node(t2_id);
        } else {
            graph.node_mut(t2_id).op = GraphOp::ChannelSubsample { stride_c: s_c };
            graph.node_mut(t2_id).inputs = vec![x_tid];
        }
        graph.erase_node(mp_id);
        graph.erase_node(t1_id);
        any = true;
    }

    // 2. ReduceL2(x, axis=-1|1) -> Div(x, norm) => L2Norm(x)
    for div_id in graph.live_node_ids() {
        if graph.node(div_id).dead || !matches!(graph.node(div_id).op, GraphOp::Div) {
            continue;
        }
        let a = graph.node(div_id).inputs[0];
        let b = graph.node(div_id).inputs[1];
        let Some(rl2_id) = graph.tensors[b.0].producer else { continue };
        if graph.node(rl2_id).dead {
            continue;
        }
        let GraphOp::ReduceL2 { axis } = graph.node(rl2_id).op else { continue };
        let a_rank = graph.tensors[a.0].shape.len() as i32;
        let norm_ax = if axis < 0 { axis + a_rank } else { axis };
        if graph.node(rl2_id).inputs[0] == a && (norm_ax == 1 || norm_ax == a_rank - 1) {
            graph.node_mut(div_id).op = GraphOp::L2Norm;
            graph.node_mut(div_id).inputs = vec![a];
            if live_user_count(graph, b) <= 1 {
                graph.erase_node(rl2_id);
            }
            any = true;
        }
    }

    // 3. 5D grouped channel-broadcast elemwise:
    //    Reshape(x:[1,M*C,H,W] -> [1,M,C,H,W]) + Reshape(g:[1,M,H,W] -> [1,M,1,H,W])
    //    -> Mul|Add -> Reshape([1,M*C,H,W])
    for ro_id in graph.live_node_ids() {
        if graph.node(ro_id).dead || !matches!(graph.node(ro_id).op, GraphOp::Reshape { .. }) {
            continue;
        }
        let ew_tid = graph.node(ro_id).inputs[0];
        if live_user_count(graph, ew_tid) != 1 {
            continue;
        }
        let Some(ew_id) = graph.tensors[ew_tid.0].producer else { continue };
        let ew_op = graph.node(ew_id).op.clone();
        if !matches!(ew_op, GraphOp::Mul | GraphOp::Add) {
            continue;
        }
        let in_a = graph.node(ew_id).inputs[0];
        let in_b = graph.node(ew_id).inputs[1];
        let sh_a = graph.tensors[in_a.0].shape.clone();
        let sh_b = graph.tensors[in_b.0].shape.clone();
        if sh_a.len() != 5 || sh_b.len() != 5 {
            continue;
        }
        let (feat_5d, gate_5d, m_heads, c_head) =
            if sh_a[1] == sh_b[1] && sh_b[2] == 1 && sh_a[2] > 1 {
                (in_a, in_b, sh_a[1], sh_a[2])
            } else if sh_a[1] == sh_b[1] && sh_a[2] == 1 && sh_b[2] > 1 {
                (in_b, in_a, sh_b[1], sh_b[2])
            } else {
                continue;
            };
        let (Some(rf_id), Some(rg_id)) = (
            graph.tensors[feat_5d.0].producer,
            graph.tensors[gate_5d.0].producer,
        ) else {
            continue;
        };
        if !matches!(graph.node(rf_id).op, GraphOp::Reshape { .. })
            || !matches!(graph.node(rg_id).op, GraphOp::Reshape { .. })
        {
            continue;
        }
        let x_tid = graph.node(rf_id).inputs[0];
        let g_tid = graph.node(rg_id).inputs[0];
        let y_tid = graph.node(ro_id).outputs[0];
        let x_sh = &graph.tensors[x_tid.0].shape;
        let g_sh = &graph.tensors[g_tid.0].shape;
        let y_sh = &graph.tensors[y_tid.0].shape;
        let c_tot = m_heads * c_head;
        if x_sh.len() != 4 || g_sh.len() != 4 || y_sh.len() != 4
            || x_sh[1] != c_tot || g_sh[1] != m_heads || y_sh[1] != c_tot
        {
            continue;
        }
        let node_name = graph.node(ro_id).name.clone();
        let mut w_data = vec![0u8; c_tot * m_heads];
        for mi in 0..m_heads {
            for ci in 0..c_head {
                w_data[(mi * c_head + ci) * m_heads + mi] = 127i8 as u8;
            }
        }
        let mut bcast_sh = g_sh.clone();
        bcast_sh[1] = c_tot;
        let g_exp = graph.add_intermediate_like(format!("{node_name}_gexp"), g_tid, bcast_sh);
        // Splice selector Conv1x1 right before `ro_id` and rewrite `ro_id` into the 4D ew_op.
        let before_len = graph.nodes.len();
        graph.add_selector_conv1x1(format!("{node_name}_bcast"), g_tid, g_exp, c_tot, m_heads, w_data);
        let bcast_nid = NodeId(before_len);
        // Move newly emitted bcast node right before `ro_id` in topological order by swapping
        // into `ew_id`'s slot (which precedes `ro_id`).
        let bcast_node = graph.nodes.pop().unwrap();
        graph.nodes[ew_id.0] = bcast_node;
        graph.nodes[ew_id.0].id = ew_id;
        let _ = bcast_nid;

        graph.node_mut(ro_id).op = ew_op;
        graph.node_mut(ro_id).inputs = vec![x_tid, g_exp];
        if live_user_count(graph, feat_5d) <= 1 {
            graph.erase_node(rf_id);
        }
        if live_user_count(graph, gate_5d) <= 1 {
            graph.erase_node(rg_id);
        }
        any = true;
    }

    // 4. Reshape(5D) + Reshape(4D) -> Einsum("bmchw,bnmc->bmhwn") -> ReduceMax => MaxSigmoidAttn
    for rm_id in graph.live_node_ids() {
        if graph.node(rm_id).dead || !matches!(graph.node(rm_id).op, GraphOp::ReduceMax { .. }) {
            continue;
        }
        let es_tid = graph.node(rm_id).inputs[0];
        if live_user_count(graph, es_tid) != 1 {
            continue;
        }
        let Some(es_id) = graph.tensors[es_tid.0].producer else { continue };
        let GraphOp::Einsum { ref equation } = graph.node(es_id).op else { continue };
        if equation != "bmchw,bnmc->bmhwn" || graph.node(es_id).inputs.len() != 2 {
            continue;
        }
        let f_tid = graph.node(es_id).inputs[0];
        let g_tid = graph.node(es_id).inputs[1];
        let (Some(rf_id), Some(rg_id)) = (
            graph.tensors[f_tid.0].producer,
            graph.tensors[g_tid.0].producer,
        ) else {
            continue;
        };
        if !matches!(graph.node(rf_id).op, GraphOp::Reshape { .. })
            || !matches!(graph.node(rg_id).op, GraphOp::Reshape { .. })
        {
            continue;
        }
        let fs = graph.tensors[f_tid.0].shape.clone();
        let gs = graph.tensors[g_tid.0].shape.clone();
        if fs.len() == 5 && gs.len() == 4 && fs[1] == gs[2] && fs[2] == gs[3] {
            let feat = graph.node(rf_id).inputs[0];
            let guide = graph.node(rg_id).inputs[0];
            graph.node_mut(rm_id).op = GraphOp::MaxSigmoidAttn {
                m_heads: fs[1],
                c_head: fs[2],
                n_text: gs[1],
                h: fs[3],
                w: fs[4],
            };
            graph.node_mut(rm_id).inputs = vec![feat, guide];
            graph.erase_node(es_id);
            if live_user_count(graph, f_tid) <= 1 {
                graph.erase_node(rf_id);
            }
            if live_user_count(graph, g_tid) <= 1 {
                graph.erase_node(rg_id);
            }
            any = true;
        }
    }

    // 5. NHWC flatten: Transpose([0,2,3,1]) ([1, A*K, H, W]) -> Reshape([1, H*W*A, K])
    //    => Split(axis=1) + AtomTranspose (or zero-copy RAUW when A==1) producing LogicalLayout::Nlc `[1, K, H*W*A]`.
    let mut nhwc_rewrites = Vec::new();
    for r_id in graph.live_node_ids() {
        if graph.node(r_id).dead || !matches!(graph.node(r_id).op, GraphOp::Reshape { .. }) {
            continue;
        }
        let t_tid = graph.node(r_id).inputs[0];
        if live_user_count(graph, t_tid) != 1 {
            continue;
        }
        let Some(t_id) = graph.tensors[t_tid.0].producer else { continue };
        let GraphOp::Transpose { ref perm } = graph.node(t_id).op else { continue };
        if perm.as_slice() != [0, 2, 3, 1] {
            continue;
        }
        let x_tid = graph.node(t_id).inputs[0];
        let y_tid = graph.node(r_id).outputs[0];
        let x_sh = &graph.tensors[x_tid.0].shape;
        let y_sh = &graph.tensors[y_tid.0].shape;
        if x_sh.len() == 4 && y_sh.len() == 3 && x_sh[0] == 1 && y_sh[0] == 1 {
            let (c_in, h, w) = (x_sh[1], x_sh[2], x_sh[3]);
            let (n_out, k_out) = (y_sh[1], y_sh[2]);
            if k_out > 0 && c_in % k_out == 0 {
                let a_cnt = c_in / k_out;
                if a_cnt * h * w == n_out && (a_cnt == 1 || k_out <= 16) {
                    nhwc_rewrites.push((t_id, r_id, x_tid, y_tid, h, w, a_cnt, k_out));
                }
            }
        }
    }
    for (t_id, r_id, x_tid, y_tid, h, w, a_cnt, k_out) in nhwc_rewrites {
        let n_out = h * w * a_cnt;
        let node_name = graph.node(r_id).name.clone();
        graph.tensors[y_tid.0].shape = vec![1, k_out, n_out];
        graph.tensors[y_tid.0].logical_layout = LogicalLayout::Nlc;
        if a_cnt == 1 {
            graph.tensors[x_tid.0].logical_layout = LogicalLayout::Nlc;
            graph.replace_all_uses_with(y_tid, x_tid);
            graph.erase_node(r_id);
            graph.erase_node(t_id);
        } else {
            let x_dtype = graph.tensors[x_tid.0].dtype;
            let x_quant = graph.tensors[x_tid.0].quant.clone();
            let mut anchor_tids = Vec::with_capacity(a_cnt);
            for ai in 0..a_cnt {
                anchor_tids.push(graph.add_tensor(
                    format!("{node_name}_a{ai}"),
                    vec![1, k_out, h, w],
                    x_dtype,
                    x_quant.clone(),
                    TensorRole::Intermediate,
                    None,
                ));
            }
            // Place Split in `t_id`'s slot (precedes `r_id`) and AtomTranspose in `r_id`'s slot.
            graph.nodes[t_id.0] = crate::ir::graph::GraphNode {
                id: t_id,
                name: format!("{node_name}_split"),
                op: GraphOp::Split { axis: 1, splits: vec![k_out; a_cnt] },
                inputs: vec![x_tid],
                outputs: anchor_tids.clone(),
                dead: false,
            };
            graph.nodes[r_id.0] = crate::ir::graph::GraphNode {
                id: r_id,
                name: format!("{node_name}_interleave"),
                op: GraphOp::AtomTranspose {
                    s_in: vec![1; a_cnt],
                    p_in: (h * w) as u32,
                    dst_surf_atoms: a_cnt as u32,
                    dst_pix_offs: (0..a_cnt as u32).collect(),
                    src_surf_atoms: Vec::new(),
                    src_pix_offs: Vec::new(),
                },
                inputs: anchor_tids,
                outputs: vec![y_tid],
                dead: false,
            };
        }
        any = true;
    }

    // 6. 1D audio STFT -> ComplexAbs -> Mel -> Log subgraph (e.g. YamNet):
    //    Reshape([1,L]) -> Pad -> Slice -> Reshape([R,F]) -> Gather([T,K]) -> Reshape([T,K*F])
    //    -> Mul(hann) -> Pad(fft) -> Transpose -> MatMul(rfft[2,B,fft]) -> Transpose
    //    -> {Gather(0)->Mul(x,x) + Gather(1)->Mul(x,x)} -> Add -> Reshape -> Sqrt -> Gemm(mel) -> Log
    //    => GraphOp::StftMelLog { ... } producing LogicalLayout::Nlc `[1, n_mel, n_frames, 1]`.
    for log_id in graph.live_node_ids() {
        if graph.node(log_id).dead || !matches!(graph.node(log_id).op, GraphOp::Log) {
            continue;
        }
        let Some(gemm_id) = graph.tensors[graph.node(log_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(gemm_id).op, GraphOp::Gemm { .. }) || graph.node(gemm_id).inputs.len() < 3 {
            continue;
        }
        let sqrt_out_tid = graph.node(gemm_id).inputs[0];
        let Some(sqrt_id) = graph.tensors[sqrt_out_tid.0].producer else { continue };
        if !matches!(graph.node(sqrt_id).op, GraphOp::Sqrt) {
            continue;
        }
        let Some(sqz_id) = graph.tensors[graph.node(sqrt_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(sqz_id).op, GraphOp::Reshape { .. }) {
            continue;
        }
        let Some(add_id) = graph.tensors[graph.node(sqz_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(add_id).op, GraphOp::Add) || graph.node(add_id).inputs.len() != 2 {
            continue;
        }
        let Some(pow0_id) = graph.tensors[graph.node(add_id).inputs[0].0].producer else { continue };
        let Some(pow1_id) = graph.tensors[graph.node(add_id).inputs[1].0].producer else { continue };
        if !matches!(graph.node(pow0_id).op, GraphOp::Mul)
            || !matches!(graph.node(pow1_id).op, GraphOp::Mul)
            || graph.node(pow0_id).inputs[0] != graph.node(pow0_id).inputs[1]
            || graph.node(pow1_id).inputs[0] != graph.node(pow1_id).inputs[1]
        {
            continue;
        }
        let Some(g0_id) = graph.tensors[graph.node(pow0_id).inputs[0].0].producer else { continue };
        let Some(g1_id) = graph.tensors[graph.node(pow1_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(g0_id).op, GraphOp::Gather { .. })
            || !matches!(graph.node(g1_id).op, GraphOp::Gather { .. })
            || graph.node(g0_id).inputs[0] != graph.node(g1_id).inputs[0]
        {
            continue;
        }
        let Some(tr2_id) = graph.tensors[graph.node(g0_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(tr2_id).op, GraphOp::Transpose { .. }) {
            continue;
        }
        let Some(mm_id) = graph.tensors[graph.node(tr2_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(mm_id).op, GraphOp::MatMul { .. }) || graph.node(mm_id).inputs.len() != 2 {
            continue;
        }
        let rfft_tid = graph.node(mm_id).inputs[0];
        if graph.tensors[rfft_tid.0].role != TensorRole::Constant {
            continue;
        }
        let Some(tr1_id) = graph.tensors[graph.node(mm_id).inputs[1].0].producer else { continue };
        if !matches!(graph.node(tr1_id).op, GraphOp::Transpose { .. }) {
            continue;
        }
        let Some(pad2_id) = graph.tensors[graph.node(tr1_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(pad2_id).op, GraphOp::Pad { .. }) {
            continue;
        }
        let Some(mul_id) = graph.tensors[graph.node(pad2_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(mul_id).op, GraphOp::Mul) || graph.node(mul_id).inputs.len() != 2 {
            continue;
        }
        let m_in0 = graph.node(mul_id).inputs[0];
        let m_in1 = graph.node(mul_id).inputs[1];
        let (rs3_tid, hann_tid) = if graph.tensors[m_in1.0].role == TensorRole::Constant {
            (m_in0, m_in1)
        } else if graph.tensors[m_in0.0].role == TensorRole::Constant {
            (m_in1, m_in0)
        } else {
            continue;
        };
        let Some(rs3_id) = graph.tensors[rs3_tid.0].producer else { continue };
        if !matches!(graph.node(rs3_id).op, GraphOp::Reshape { .. }) {
            continue;
        }
        let Some(gfr_id) = graph.tensors[graph.node(rs3_id).inputs[0].0].producer else { continue };
        let GraphOp::Gather { ref indices, ref idx_shape, .. } = graph.node(gfr_id).op else { continue };
        if idx_shape.len() != 2 || idx_shape[0] < 2 || idx_shape[1] < 2 {
            continue;
        }
        let (n_frames, win_steps) = (idx_shape[0], idx_shape[1]);
        let hop_steps = (indices[win_steps] - indices[0]).max(1) as usize;
        let rs1_out_tid = graph.node(gfr_id).inputs[0];
        let Some(rs1_id) = graph.tensors[rs1_out_tid.0].producer else { continue };
        if !matches!(graph.node(rs1_id).op, GraphOp::Reshape { .. }) {
            continue;
        }
        let rs1_sh = &graph.tensors[rs1_out_tid.0].shape;
        if rs1_sh.len() != 2 || rs1_sh[1] % 16 != 0 {
            continue;
        }
        let frame_len = rs1_sh[1];
        let Some(sl_id) = graph.tensors[graph.node(rs1_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(sl_id).op, GraphOp::Slice { .. }) {
            continue;
        }
        let Some(pad1_id) = graph.tensors[graph.node(sl_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(pad1_id).op, GraphOp::Pad { .. }) {
            continue;
        }
        let Some(rs0_id) = graph.tensors[graph.node(pad1_id).inputs[0].0].producer else { continue };
        if !matches!(graph.node(rs0_id).op, GraphOp::Reshape { .. }) {
            continue;
        }

        let x_tid = graph.node(rs0_id).inputs[0];
        let mel_w = graph.node(gemm_id).inputs[1];
        let mel_b = graph.node(gemm_id).inputs[2];
        let n_mel = graph.tensors[mel_w.0].shape[0];
        let (mag_scale, mag_zp) = match graph.tensors[sqrt_out_tid.0].quant {
            crate::ir::graph::QuantParam::PerTensor { scale, zp } => (scale, zp),
            _ => (25.0 / 255.0, -128),
        };
        let mel_scale = match graph.tensors[graph.node(gemm_id).outputs[0].0].quant {
            crate::ir::graph::QuantParam::PerTensor { scale, .. } => scale,
            _ => 120.0 / 255.0,
        };
        let y_tid = graph.node(log_id).outputs[0];
        graph.tensors[y_tid.0].shape = vec![1, n_mel, n_frames, 1];
        graph.tensors[y_tid.0].logical_layout = LogicalLayout::Nlc;
        graph.node_mut(log_id).op = GraphOp::StftMelLog {
            frame_len,
            win_steps,
            hop_steps,
            n_frames,
            mag_scale,
            mag_zp,
            mel_scale,
        };
        graph.node_mut(log_id).inputs = vec![x_tid, rfft_tid, hann_tid, mel_w, mel_b];
        for dead_id in [
            rs0_id, pad1_id, sl_id, rs1_id, gfr_id, rs3_id, mul_id, pad2_id, tr1_id, mm_id,
            tr2_id, g0_id, pow0_id, g1_id, pow1_id, add_id, sqz_id, sqrt_id, gemm_id,
        ] {
            graph.erase_node(dead_id);
        }
        any = true;
    }

    // 7. Fuse NCHW channel-axis LayerNorm2d on Graph IR (e.g. MobileSAM `LayerNorm2d`):
    //    `ReduceMean(axis=1) -> Sub -> Mul(xc, xc) -> ReduceMean(axis=1) -> Add(eps) -> Sqrt
    //     -> Div(xc, std) -> Mul(gamma) [-> Add(beta)]` => `GraphOp::LayerNorm { eps, var_max }`.
    //    (Standard ONNX `LayerNormalization(axis=1)` normalizes over trailing axes [1,2,3], so
    //    channel-only 2D LayerNorm stays decomposed through ONNX calibration and fuses here.)
    let decode_const_f32 = |g: &Graph, tid: TensorId| -> Option<Vec<f32>> {
        let t = &g.tensors[tid.0];
        if t.role != TensorRole::Constant {
            return None;
        }
        let raw = t.const_data.as_deref()?;
        match t.dtype {
            crate::ir::graph::DType::Fp32 => {
                if raw.len() % 4 != 0 {
                    return None;
                }
                Some(
                    raw.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect(),
                )
            }
            crate::ir::graph::DType::Int8 => match &t.quant {
                crate::ir::graph::QuantParam::PerTensor { scale, zp } => {
                    Some(raw.iter().map(|&b| ((b as i8 as i32) - zp) as f32 * scale).collect())
                }
                crate::ir::graph::QuantParam::PerChannel { scales, zps, .. } => {
                    if scales.is_empty() {
                        return None;
                    }
                    Some(
                        raw.iter()
                            .enumerate()
                            .map(|(i, &b)| {
                                let sc = scales[i % scales.len()];
                                let zp = zps.get(i % zps.len()).copied().unwrap_or(0);
                                ((b as i8 as i32) - zp) as f32 * sc
                            })
                            .collect(),
                    )
                }
                _ => None,
            },
            _ => None,
        }
    };

    for nid in graph.live_node_ids() {
        if graph.node(nid).dead {
            continue;
        }
        if !matches!(graph.node(nid).op, GraphOp::ReduceMean { axis: 1 })
            || graph.node(nid).inputs.len() != 1
        {
            continue;
        }
        let x_tid = graph.node(nid).inputs[0];
        if graph.tensors[x_tid.0].shape.len() != 4 {
            continue;
        }
        let c_dim = graph.tensors[x_tid.0].shape[1];
        let mean_tid = graph.node(nid).outputs[0];
        let mean_users: Vec<NodeId> = graph.tensors[mean_tid.0]
            .users
            .iter()
            .copied()
            .filter(|&u| !graph.node(u).dead)
            .collect();
        if mean_users.len() != 1 {
            continue;
        }
        let sub_id = mean_users[0];
        if !matches!(graph.node(sub_id).op, GraphOp::Sub)
            || graph.node(sub_id).inputs.as_slice() != [x_tid, mean_tid]
        {
            continue;
        }
        let xc_tid = graph.node(sub_id).outputs[0];
        let mut xc_users: Vec<NodeId> = graph.tensors[xc_tid.0]
            .users
            .iter()
            .copied()
            .filter(|&u| !graph.node(u).dead)
            .collect();
        xc_users.sort_by_key(|u| u.0);
        xc_users.dedup();
        if xc_users.len() != 2 {
            continue;
        }
        let (mut sq_id_opt, mut div_id_opt) = (None, None);
        for &u in &xc_users {
            let un = graph.node(u);
            if matches!(un.op, GraphOp::Mul) && un.inputs.as_slice() == [xc_tid, xc_tid] {
                sq_id_opt = Some(u);
            } else if matches!(un.op, GraphOp::Div)
                && un.inputs.len() == 2
                && un.inputs[0] == xc_tid
            {
                div_id_opt = Some(u);
            }
        }
        let (Some(sq_id), Some(div_id)) = (sq_id_opt, div_id_opt) else {
            continue;
        };
        let sq_tid = graph.node(sq_id).outputs[0];
        if live_user_count(graph, sq_tid) != 1 {
            continue;
        }
        let var_id = *graph.tensors[sq_tid.0]
            .users
            .iter()
            .find(|&&u| !graph.node(u).dead)
            .unwrap();
        if !matches!(graph.node(var_id).op, GraphOp::ReduceMean { axis: 1 }) {
            continue;
        }
        let var_tid = graph.node(var_id).outputs[0];
        if live_user_count(graph, var_tid) != 1 {
            continue;
        }
        let ve_id = *graph.tensors[var_tid.0]
            .users
            .iter()
            .find(|&&u| !graph.node(u).dead)
            .unwrap();
        if !matches!(graph.node(ve_id).op, GraphOp::Add) || graph.node(ve_id).inputs.len() != 2 {
            continue;
        }
        let ve_ins = &graph.node(ve_id).inputs;
        let eps_tid = if ve_ins[0] == var_tid { ve_ins[1] } else { ve_ins[0] };
        let Some(eps_vals) = decode_const_f32(graph, eps_tid) else {
            continue;
        };
        if eps_vals.len() != 1 || !eps_vals[0].is_finite() {
            continue;
        }
        let eps = eps_vals[0];
        let ve_tid = graph.node(ve_id).outputs[0];
        if live_user_count(graph, ve_tid) != 1 {
            continue;
        }
        let sqrt_id = *graph.tensors[ve_tid.0]
            .users
            .iter()
            .find(|&&u| !graph.node(u).dead)
            .unwrap();
        if !matches!(graph.node(sqrt_id).op, GraphOp::Sqrt) {
            continue;
        }
        let std_tid = graph.node(sqrt_id).outputs[0];
        if live_user_count(graph, std_tid) != 1 || graph.node(div_id).inputs[1] != std_tid {
            continue;
        }
        let norm_tid = graph.node(div_id).outputs[0];
        if live_user_count(graph, norm_tid) != 1 {
            continue;
        }
        let mul_id = *graph.tensors[norm_tid.0]
            .users
            .iter()
            .find(|&&u| !graph.node(u).dead)
            .unwrap();
        if !matches!(graph.node(mul_id).op, GraphOp::Mul) || graph.node(mul_id).inputs.len() != 2 {
            continue;
        }
        let mul_ins = &graph.node(mul_id).inputs;
        let gamma_tid = if mul_ins[0] == norm_tid { mul_ins[1] } else { mul_ins[0] };
        let Some(gamma_f) = decode_const_f32(graph, gamma_tid) else {
            continue;
        };
        if gamma_f.len() != c_dim {
            continue;
        }

        let mul_out = graph.node(mul_id).outputs[0];
        let mut target_id = mul_id;
        let mut beta_f = vec![0.0f32; c_dim];
        let mut extra_dead: Option<NodeId> = None;
        if live_user_count(graph, mul_out) == 1 && !graph.outputs.contains(&mul_out) {
            let add_id = *graph.tensors[mul_out.0]
                .users
                .iter()
                .find(|&&u| !graph.node(u).dead)
                .unwrap();
            if matches!(graph.node(add_id).op, GraphOp::Add) && graph.node(add_id).inputs.len() == 2
            {
                let a_ins = &graph.node(add_id).inputs;
                let b_cand = if a_ins[0] == mul_out { a_ins[1] } else { a_ins[0] };
                if let Some(bf) = decode_const_f32(graph, b_cand) {
                    if bf.len() == c_dim {
                        beta_f = bf;
                        extra_dead = Some(mul_id);
                        target_id = add_id;
                    }
                }
            }
        }

        let var_max = graph.tensors[var_tid.0]
            .qmeta
            .calib_range
            .map(|r| r.max)
            .filter(|&hi| hi.is_finite() && hi > 0.0)
            .or_else(|| match graph.tensors[var_tid.0].quant {
                crate::ir::graph::QuantParam::PerTensor { scale, zp } => {
                    let hi = (127 - zp) as f32 * scale;
                    (hi.is_finite() && hi > 0.0).then_some(hi)
                }
                _ => None,
            });
        let base_name = graph.node(target_id).name.clone();
        let g_tid = graph.add_const_f32(format!("{base_name}_gamma"), &gamma_f);
        let b_tid = graph.add_const_f32(format!("{base_name}_beta"), &beta_f);
        graph.node_mut(target_id).op = GraphOp::LayerNorm { eps, var_max };
        graph.node_mut(target_id).inputs = vec![x_tid, g_tid, b_tid];
        for dead_id in [nid, sub_id, sq_id, var_id, ve_id, sqrt_id, div_id] {
            graph.erase_node(dead_id);
        }
        if let Some(ed) = extra_dead {
            graph.erase_node(ed);
        }
        any = true;
    }

    if any {
        graph.rebuild_use_def();
    }
    any
}

/// General `B > 1` batch unrolling pass on Graph IR (replaces ad-hoc `batched_tensors` in `ctx.rs`):
/// Any `Concat { axis: 0 }` packing `B > 1` `[1, ...]` slices into `[B, ...]` is unrolled through
/// all downstream ops (Conv, Gemm, Pool, Elemwise, Reshape) into `B` independent `[1, ...]` ops,
/// and any batched graph output is packed via `Concat(axis=2) -> Transpose([0,2,1])` into `[1, B, C]`.
fn lower_batch_unroll(graph: &mut Graph) -> bool {
    let mut unrolled: HashMap<TensorId, Vec<TensorId>> = HashMap::new();
    let has_batch_concat = graph.live_node_ids().iter().any(|&nid| {
        matches!(graph.node(nid).op, GraphOp::Concat { axis: 0 }) && graph.node(nid).inputs.len() > 1
    });
    if !has_batch_concat {
        return false;
    }

    let orig_nodes = std::mem::take(&mut graph.nodes);
    let mut new_nodes = Vec::with_capacity(orig_nodes.len());
    let mut any = false;

    for mut n in orig_nodes {
        if n.dead {
            continue;
        }
        if matches!(n.op, GraphOp::Concat { axis: 0 }) && n.inputs.len() > 1 {
            unrolled.insert(n.outputs[0], n.inputs.clone());
            any = true;
            continue;
        }
        let batch_len = n
            .inputs
            .iter()
            .find_map(|tid| unrolled.get(tid).map(|v| v.len()));
        let Some(b_cnt) = batch_len else {
            n.id = NodeId(new_nodes.len());
            new_nodes.push(n);
            continue;
        };

        // Pass-through Reshape keeping batch dim B (e.g. [B, C, 1, 1] <-> [B, C]).
        if matches!(n.op, GraphOp::Reshape { .. }) {
            let x_slices = unrolled[&n.inputs[0]].clone();
            let y_sh = &graph.tensors[n.outputs[0].0].shape;
            if y_sh.first().copied() == Some(b_cnt) {
                unrolled.insert(n.outputs[0], x_slices);
                any = true;
                continue;
            }
        }

        // General per-batch clone for any op consuming one or more unrolled tensors.
        let out_tid = n.outputs[0];
        let out_t = graph.tensors[out_tid.0].clone();
        let mut slice_sh = out_t.shape.clone();
        if slice_sh.first().copied() == Some(b_cnt) {
            slice_sh[0] = 1;
        }
        if matches!(n.op, GraphOp::Gemm { .. } | GraphOp::GlobalAvgPool) && slice_sh.len() == 2 {
            slice_sh = vec![1, slice_sh[1], 1, 1];
        }
        let mut out_slices = Vec::with_capacity(b_cnt);
        for bi in 0..b_cnt {
            let y_b = graph.add_intermediate(
                format!("{}_b{bi}", out_t.name),
                slice_sh.clone(),
                out_t.dtype,
                out_t.quant.clone(),
            );
            let ins_b: Vec<TensorId> = n
                .inputs
                .iter()
                .map(|tid| unrolled.get(tid).map_or(*tid, |v| v[bi]))
                .collect();
            let nid = NodeId(new_nodes.len());
            new_nodes.push(crate::ir::graph::GraphNode {
                id: nid,
                name: format!("{}_b{bi}", n.name),
                op: n.op.clone(),
                inputs: ins_b,
                outputs: vec![y_b],
                dead: false,
            });
            out_slices.push(y_b);
        }
        unrolled.insert(out_tid, out_slices);
        any = true;
    }

    graph.nodes = new_nodes;

    // Pack any batched graph outputs into `[1, B, C]` via `Concat(axis=2) -> Transpose([0,2,1])`.
    for i in 0..graph.outputs.len() {
        let out_tid = graph.outputs[i];
        let Some(slices) = unrolled.get(&out_tid).cloned() else { continue };
        let b_cnt = slices.len();
        let s0 = graph.tensors[slices[0].0].clone();
        let c_dim = s0.shape.get(1).copied().unwrap_or(1);
        let oname = graph.tensors[out_tid.0].name.clone();
        let cat_tid = graph.add_tensor(
            format!("{oname}_bcat"),
            vec![1, c_dim, b_cnt],
            s0.dtype,
            s0.quant.clone(),
            TensorRole::Intermediate,
            None,
        );
        graph.add_node(
            format!("{oname}_bcat"),
            GraphOp::Concat { axis: 2 },
            slices,
            vec![cat_tid],
        );
        graph.tensors[out_tid.0].shape = vec![1, b_cnt, c_dim];
        graph.tensors[out_tid.0].role = TensorRole::Output;
        graph.add_node(
            format!("{oname}_btr"),
            GraphOp::Transpose { perm: vec![0, 2, 1] },
            vec![cat_tid],
            vec![out_tid],
        );
        any = true;
    }

    if any {
        graph.rebuild_use_def();
    }
    any
}

/// Returns true iff reshaping `a` -> `b` is a pure singleton-dim view change that preserves
/// physical `NC1HWC2` memory layout (identical total elements and identical channel dim `dim[1]`).
fn is_layout_preserving_reshape(a: &[usize], b: &[usize]) -> bool {
    if a == b {
        return true;
    }
    let prod_a: usize = a.iter().product();
    let prod_b: usize = b.iter().product();
    if prod_a != prod_b || prod_a == 0 {
        return false;
    }
    // Same batch=1 and channel dim C, differing only in trailing singleton spatial dims
    // (e.g. [1, C] <-> [1, C, 1] <-> [1, C, 1, 1] or [1, C, L] <-> [1, C, 1, L] <-> [1, C, L, 1]).
    if a.len() >= 2 && b.len() >= 2 && a[0] == 1 && b[0] == 1 && a[1] == b[1] {
        let sa: Vec<usize> = a[2..].iter().copied().filter(|&d| d != 1).collect();
        let sb: Vec<usize> = b[2..].iter().copied().filter(|&d| d != 1).collect();
        if sa == sb {
            return true;
        }
    }
    false
}

pub struct NdTo4dPass;

impl GraphPass for NdTo4dPass {
    fn name(&self) -> &'static str {
        "NdTo4d"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let mut any_changed = lower_nd_graph_patterns(graph);
        any_changed |= lower_nd::lower_nd_views(graph)?;
        any_changed |= lower_batch_unroll(graph);

        for _round in 0..8 {
            let mut changed = false;

            // 1. Collapse consecutive Reshape(Reshape(x, s1), s2) -> Reshape(x, s2)
            for nid in graph.live_node_ids() {
                if !matches!(graph.node(nid).op, GraphOp::Reshape { .. }) {
                    continue;
                }
                let out_tid = graph.node(nid).outputs[0];
                if graph.outputs.contains(&out_tid) {
                    continue;
                }
                let live_users: Vec<_> = graph.tensors[out_tid.0]
                    .users
                    .iter()
                    .copied()
                    .filter(|&u| !graph.node(u).dead)
                    .collect();
                if live_users.len() == 1 && matches!(graph.node(live_users[0]).op, GraphOp::Reshape { .. }) {
                    let x = graph.node(nid).inputs[0];
                    let u = live_users[0];
                    graph.node_mut(u).inputs[0] = x;
                    graph.erase_node(nid);
                    changed = true;
                }
            }

            if changed {
                graph.rebuild_use_def();
                any_changed = true;
            }

            // 2. Eliminate no-op / layout-preserving Reshape nodes when safe (same quant params
            //    and output is not a graph output with a different required external shape).
            let mut elim = false;
            for nid in graph.live_node_ids() {
                if !matches!(graph.node(nid).op, GraphOp::Reshape { .. }) {
                    continue;
                }
                let x = graph.node(nid).inputs[0];
                let y = graph.node(nid).outputs[0];
                let x_sh = graph.tensors[x.0].shape.clone();
                let y_sh = graph.tensors[y.0].shape.clone();
                if graph.tensors[x.0].quant == graph.tensors[y.0].quant
                    && is_layout_preserving_reshape(&x_sh, &y_sh)
                    && (!graph.outputs.contains(&y) || x_sh == y_sh)
                {
                    graph.replace_all_uses_with(y, x);
                    graph.erase_node(nid);
                    elim = true;
                }
            }
            if elim {
                graph.rebuild_use_def();
                any_changed = true;
                continue;
            }

            // 3. Propagate LogicalLayout::Nlc across 3D ops (Concat, Softmax, elemwise).
            for nid in graph.live_node_ids() {
                let n = graph.node(nid).clone();
                if n.inputs.is_empty() || n.outputs.is_empty() {
                    continue;
                }
                let in0: TensorId = n.inputs[0];
                let out0: TensorId = n.outputs[0];
                let in_ll = graph.tensors[in0.0].logical_layout;
                if in_ll != LogicalLayout::Nlc {
                    continue;
                }
                match n.op {
                    GraphOp::Concat { axis: 1 }
                        if n.inputs
                            .iter()
                            .all(|&t| graph.tensors[t.0].logical_layout == LogicalLayout::Nlc) =>
                    {
                        let k_dim = graph.tensors[in0.0].shape[1];
                        let n_tot: usize = n
                            .inputs
                            .iter()
                            .map(|&t| {
                                let sh = &graph.tensors[t.0].shape;
                                if sh.len() == 4 { sh[2] * sh[3] } else { sh[2] }
                            })
                            .sum();
                        graph.node_mut(nid).op = GraphOp::Concat { axis: 2 };
                        graph.tensors[out0.0].shape = vec![1, k_dim, n_tot];
                        graph.tensors[out0.0].logical_layout = LogicalLayout::Nlc;
                        changed = true;
                        any_changed = true;
                    }
                    GraphOp::Softmax { axis: 2 } => {
                        let sh = graph.tensors[in0.0].shape.clone();
                        graph.node_mut(nid).op = GraphOp::Softmax { axis: 1 };
                        graph.tensors[out0.0].shape = sh;
                        graph.tensors[out0.0].logical_layout = LogicalLayout::Nlc;
                        changed = true;
                        any_changed = true;
                    }
                    GraphOp::Relu
                    | GraphOp::Sigmoid
                    | GraphOp::Gelu
                    | GraphOp::QuickGelu
                    | GraphOp::HardSwish
                    | GraphOp::Tanh
                    | GraphOp::HardSigmoid { .. }
                    | GraphOp::Clip { .. }
                    | GraphOp::LeakyRelu { .. }
                    | GraphOp::Add
                    | GraphOp::Sub
                    | GraphOp::Mul
                        if graph.tensors[out0.0].logical_layout != LogicalLayout::Nlc =>
                    {
                        graph.tensors[out0.0].logical_layout = LogicalLayout::Nlc;
                        changed = true;
                        any_changed = true;
                    }
                    _ => {}
                }
            }

            if !changed {
                break;
            }
        }

        // Restore external `[1, N, K]` layout for any graph output still in `LogicalLayout::Nlc`.
        for i in 0..graph.outputs.len() {
            let out_tid = graph.outputs[i];
            if graph.tensors[out_tid.0].logical_layout == LogicalLayout::Nlc {
                let sh = graph.tensors[out_tid.0].shape.clone();
                if sh.len() == 3 && sh[0] == 1 {
                    let oname = graph.tensors[out_tid.0].name.clone();
                    let dtype = graph.tensors[out_tid.0].dtype;
                    let quant = graph.tensors[out_tid.0].quant.clone();
                    graph.tensors[out_tid.0].role = TensorRole::Intermediate;
                    let final_out = graph.add_tensor(
                        format!("{oname}_nlc_out"),
                        vec![1, sh[2], sh[1]],
                        dtype,
                        quant,
                        TensorRole::Output,
                        None,
                    );
                    graph.add_node(
                        format!("{oname}_out_tr"),
                        GraphOp::Transpose { perm: vec![0, 2, 1] },
                        vec![out_tid],
                        vec![final_out],
                    );
                    graph.outputs[i] = final_out;
                    any_changed = true;
                }
            }
        }
        if any_changed {
            graph.rebuild_use_def();
        }

        Ok(any_changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, QuantParam, TensorRole};

    #[test]
    fn nd_to_4d_collapses_and_eliminates_layout_preserving_reshapes() {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.01, zp: 0 };
        let x = g.add_tensor("x".into(), vec![1, 64, 1, 1], DType::Int8, q.clone(), TensorRole::Input, None);
        let r1 = g.add_tensor("r1".into(), vec![1, 64, 1], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let r2 = g.add_tensor("r2".into(), vec![1, 64], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![1, 64], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);

        g.add_node("rs1".into(), GraphOp::Reshape { target_shape: vec![1, 64, 1] }, vec![x], vec![r1]);
        g.add_node("rs2".into(), GraphOp::Reshape { target_shape: vec![1, 64] }, vec![r1], vec![r2]);
        g.add_node("relu".into(), GraphOp::Relu, vec![r2], vec![y]);

        let target = TargetSpec::from_name("rv1126b").unwrap();
        let changed = NdTo4dPass.run(&mut g, &target).unwrap();
        assert!(changed);
        // Both singleton-dim Reshapes collapsed & eliminated; only Relu remains with input = x!
        let live = g.live_node_ids();
        assert_eq!(live.len(), 1);
        assert!(matches!(g.node(live[0]).op, GraphOp::Relu));
        assert_eq!(g.node(live[0]).inputs[0], x);
    }

    #[test]
    fn nd_to_4d_fuses_l2norm_and_channel_subsample() {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.01, zp: 0 };
        let x = g.add_tensor("x".into(), vec![1, 64, 8, 8], DType::Int8, q.clone(), TensorRole::Input, None);
        let t1 = g.add_tensor("t1".into(), vec![1, 8, 8, 64], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let mp = g.add_tensor("mp".into(), vec![1, 8, 8, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let t2 = g.add_tensor("t2".into(), vec![1, 32, 8, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let nrm = g.add_tensor("nrm".into(), vec![1, 1, 8, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![1, 32, 8, 8], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);

        g.add_node("tr1".into(), GraphOp::Transpose { perm: vec![0, 3, 2, 1] }, vec![x], vec![t1]);
        g.add_node("mp".into(), GraphOp::MaxPool { kernel: [1, 1], stride: [1, 2], pads: [0; 4] }, vec![t1], vec![mp]);
        g.add_node("tr2".into(), GraphOp::Transpose { perm: vec![0, 3, 2, 1] }, vec![mp], vec![t2]);
        g.add_node("rl2".into(), GraphOp::ReduceL2 { axis: 1 }, vec![t2], vec![nrm]);
        g.add_node("div".into(), GraphOp::Div, vec![t2, nrm], vec![y]);

        let target = TargetSpec::from_name("rv1126b").unwrap();
        assert!(NdTo4dPass.run(&mut g, &target).unwrap());
        let live = g.live_node_ids();
        assert_eq!(live.len(), 2);
        assert!(matches!(g.node(live[0]).op, GraphOp::ChannelSubsample { stride_c: 2 }));
        assert!(matches!(g.node(live[1]).op, GraphOp::L2Norm));
    }

    #[test]
    fn nd_to_4d_lowers_5d_broadcast_mul_and_6d_window_roundtrip() {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.01, zp: 0 };
        // 6D window partition -> Relu -> 6D window reverse on [1, 32, 14, 14] (2x2 windows of 7x7)
        let x = g.add_tensor("x".into(), vec![1, 32, 14, 14], DType::Int8, q.clone(), TensorRole::Input, None);
        let nhwc = g.add_tensor("nhwc".into(), vec![1, 14, 14, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let w6 = g.add_tensor("w6".into(), vec![1, 2, 7, 2, 7, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let w6t = g.add_tensor("w6t".into(), vec![1, 2, 2, 7, 7, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let wp = g.add_tensor("wp".into(), vec![4, 49, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let wr = g.add_tensor("wr".into(), vec![4, 49, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let u6 = g.add_tensor("u6".into(), vec![1, 2, 2, 7, 7, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let u6t = g.add_tensor("u6t".into(), vec![1, 2, 7, 2, 7, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let unhwc = g.add_tensor("unhwc".into(), vec![1, 14, 14, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![1, 32, 14, 14], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);

        g.add_node("to_nhwc".into(), GraphOp::Transpose { perm: vec![0, 2, 3, 1] }, vec![x], vec![nhwc]);
        g.add_node("r_w6".into(), GraphOp::Reshape { target_shape: vec![1, 2, 7, 2, 7, 32] }, vec![nhwc], vec![w6]);
        g.add_node("t_w6".into(), GraphOp::Transpose { perm: vec![0, 1, 3, 2, 4, 5] }, vec![w6], vec![w6t]);
        g.add_node("r_wp".into(), GraphOp::Reshape { target_shape: vec![4, 49, 32] }, vec![w6t], vec![wp]);
        g.add_node("relu".into(), GraphOp::Relu, vec![wp], vec![wr]);
        g.add_node("r_u6".into(), GraphOp::Reshape { target_shape: vec![1, 2, 2, 7, 7, 32] }, vec![wr], vec![u6]);
        g.add_node("t_u6".into(), GraphOp::Transpose { perm: vec![0, 1, 3, 2, 4, 5] }, vec![u6], vec![u6t]);
        g.add_node("r_unhwc".into(), GraphOp::Reshape { target_shape: vec![1, 14, 14, 32] }, vec![u6t], vec![unhwc]);
        g.add_node("to_nchw".into(), GraphOp::Transpose { perm: vec![0, 3, 1, 2] }, vec![unhwc], vec![y]);

        let target = TargetSpec::from_name("rv1126b").unwrap();
        assert!(NdTo4dPass.run(&mut g, &target).unwrap());
        let live = g.live_node_ids();
        assert_eq!(live.len(), 1);
        assert!(matches!(g.node(live[0]).op, GraphOp::Relu));
        assert_eq!(g.node(live[0]).inputs[0], x);
        assert_eq!(g.tensors[g.outputs[0].0].shape, vec![1, 32, 14, 14]);
    }

    #[test]
    fn nd_to_4d_materializes_nlc_transpose_before_depthwise_conv_and_flips_matmul_trans() {
        use crate::ir::graph::ActKind;
        use crate::transformation::passes::canonicalize::lower_post_fusion::SplitDepthwisePattern;
        use crate::transformation::passes::pattern::PatternRewritePass;

        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.01, zp: 0 };
        // Reproduces Wave 2 DepthwiseChannelSplit failure:
        // Q/K/V [1, 24, 1, 8] -> Reshape [1, 24, 8] -> Transpose([0, 2, 1]) -> MatMul -> Softmax
        // -> MatMul -> Transpose([0, 2, 1]) -> Reshape([1, 24, 1, 8]) -> Tanh -> Exp -> DWConv(g=24)
        // -> Reshape([1, 24, 1, 8]) (trivial output reshape).
        let q_in = g.add_tensor("q".into(), vec![1, 24, 1, 8], DType::Int8, q.clone(), TensorRole::Input, None);
        let k_in = g.add_tensor("k".into(), vec![1, 24, 1, 8], DType::Int8, q.clone(), TensorRole::Input, None);
        let v_in = g.add_tensor("v".into(), vec![1, 24, 1, 8], DType::Int8, q.clone(), TensorRole::Input, None);
        let q3 = g.add_tensor("q3".into(), vec![1, 24, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let k3 = g.add_tensor("k3".into(), vec![1, 24, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let v3 = g.add_tensor("v3".into(), vec![1, 24, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let qt = g.add_tensor("qt".into(), vec![1, 8, 24], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let vt = g.add_tensor("vt".into(), vec![1, 8, 24], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let sc = g.add_tensor("sc".into(), vec![1, 8, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let ctx = g.add_tensor("ctx".into(), vec![1, 8, 24], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let ctx_t = g.add_tensor("ctx_t".into(), vec![1, 24, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let ctx_4d = g.add_tensor("ctx_4d".into(), vec![1, 24, 1, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let th = g.add_tensor("th".into(), vec![1, 24, 1, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let ex = g.add_tensor("ex".into(), vec![1, 24, 1, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let dw_w = g.add_weight_i8("dw_w", vec![24, 1, 1, 1], vec![0.01; 24], vec![127u8; 24]);
        let dw_b = g.add_zero_bias("dw_b", 0.01, &vec![0.01; 24]);
        let dw_y = g.add_tensor("dw_y".into(), vec![1, 24, 1, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let out = g.add_tensor("out".into(), vec![1, 24, 1, 8], DType::Int8, q, TensorRole::Output, None);
        g.inputs.extend([q_in, k_in, v_in]);
        g.outputs.push(out);

        g.add_node("rq".into(), GraphOp::Reshape { target_shape: vec![1, 24, 8] }, vec![q_in], vec![q3]);
        g.add_node("rk".into(), GraphOp::Reshape { target_shape: vec![1, 24, 8] }, vec![k_in], vec![k3]);
        g.add_node("rv".into(), GraphOp::Reshape { target_shape: vec![1, 24, 8] }, vec![v_in], vec![v3]);
        g.add_node("tq".into(), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![q3], vec![qt]);
        g.add_node("tv".into(), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![v3], vec![vt]);
        g.add_node("mm1".into(), GraphOp::MatMul { trans_a: false, trans_b: false, scale_mul: 1.0 }, vec![qt, k3], vec![sc]);
        g.add_node("mm2".into(), GraphOp::MatMul { trans_a: false, trans_b: false, scale_mul: 1.0 }, vec![sc, vt], vec![ctx]);
        g.add_node("tctx".into(), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![ctx], vec![ctx_t]);
        g.add_node("rctx".into(), GraphOp::Reshape { target_shape: vec![1, 24, 1, 8] }, vec![ctx_t], vec![ctx_4d]);
        g.add_node("tanh".into(), GraphOp::Tanh, vec![ctx_4d], vec![th]);
        g.add_node("exp".into(), GraphOp::UnaryAct { act: ActKind::Exp }, vec![th], vec![ex]);
        g.add_node(
            "dw".into(),
            GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 24, dilation: [1, 1], act: ActKind::None },
            vec![ex, dw_w, dw_b],
            vec![dw_y],
        );
        g.add_node("rout".into(), GraphOp::Reshape { target_shape: vec![1, 24, 1, 8] }, vec![dw_y], vec![out]);

        let target = TargetSpec::from_name("rv1126b").unwrap();
        assert!(NdTo4dPass.run(&mut g, &target).unwrap());

        // 1. Dynamic MatMul trans_a / trans_b must be flipped for NLC inputs.
        let mm1 = g.live_nodes().find(|n| n.name == "mm1").unwrap();
        assert!(matches!(mm1.op, GraphOp::MatMul { trans_a: true, trans_b: false, .. }));
        let mm2 = g.live_nodes().find(|n| n.name == "mm2").unwrap();
        assert!(matches!(mm2.op, GraphOp::MatMul { trans_a: false, trans_b: true, .. }));

        // 2. Depthwise Conv must receive a [1, 24, 1, 8] NCHW tensor (materialized Transpose), not [1, 8, 1, 24].
        let dw = g.live_nodes().find(|n| n.name == "dw").unwrap();
        assert_eq!(g.tensors[dw.inputs[0].0].shape, vec![1, 24, 1, 8]);

        // 3. Trivial output reshape must resolve to `dw_y` instead of leaving `out` dangling.
        assert_eq!(g.outputs[0], dw_y);

        // 4. DepthwiseChannelSplit must succeed without `invalid depthwise input channel count`.
        let dw_split = PatternRewritePass::single(SplitDepthwisePattern);
        dw_split.run(&mut g, &target).unwrap();
    }

    #[test]
    fn multihead_output_non_pow2_d_dim_and_5d_slice_materialize_cleanly() {
        use crate::compile_graph_to_rknn;
        use crate::ir::graph::{DType, QuantParam};

        let target = TargetSpec::from_name("rv1126b").unwrap();
        let tmp = std::env::temp_dir().join("rknpu2c_test_mh_outputs");
        std::fs::create_dir_all(&tmp).unwrap();

        // Case 1: 5D QKV Slice output [1, 1, 4, 20, 15] (d_dim = 15 = 3*5, 5D leading singleton)
        {
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
            // 3 * 4 * 15 = 180 channels in NCHW -> NLC [1, 20, 180] -> 5D QKV Slice
            let x4 = g.add_tensor("x4".into(), vec![1, 180, 1, 20], DType::Int8, q.clone(), TensorRole::Input, None);
            let x3 = g.add_tensor("x3".into(), vec![1, 180, 20], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let x = g.add_tensor("x".into(), vec![1, 20, 180], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let r5 = g.add_tensor("r5".into(), vec![1, 20, 3, 4, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let t5 = g.add_tensor("t5".into(), vec![3, 1, 4, 20, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let s5 = g.add_tensor("s5".into(), vec![1, 1, 4, 20, 15], DType::Int8, q, TensorRole::Output, None);
            g.inputs.push(x4);
            g.outputs.push(s5);
            g.add_node("r3".into(), GraphOp::Reshape { target_shape: vec![1, 180, 20] }, vec![x4], vec![x3]);
            g.add_node("t3".into(), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![x3], vec![x]);
            g.add_node("r5".into(), GraphOp::Reshape { target_shape: vec![1, 20, 3, 4, 15] }, vec![x], vec![r5]);
            g.add_node("t5".into(), GraphOp::Transpose { perm: vec![2, 0, 3, 1, 4] }, vec![r5], vec![t5]);
            g.add_node(
                "s5".into(),
                GraphOp::Slice { starts: vec![0], ends: vec![1], axes: vec![0], steps: vec![1] },
                vec![t5],
                vec![s5],
            );
            let out_path = tmp.join("mh_5d_slice_d15.rknn");
            compile_graph_to_rknn(&mut g, &target, &out_path, false, false)
                .expect("5D MultiHead Slice (d_dim=15) must materialize output and compile cleanly");
            assert!(out_path.exists());
        }

        // Case 2: 4D MultiHead Softmax output [1, 4, 20, 20] (d_dim = 20 = 4*5)
        {
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
            let x4 = g.add_tensor("x4".into(), vec![1, 180, 1, 20], DType::Int8, q.clone(), TensorRole::Input, None);
            let x3 = g.add_tensor("x3".into(), vec![1, 180, 20], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let x = g.add_tensor("x".into(), vec![1, 20, 180], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let r5 = g.add_tensor("r5".into(), vec![1, 20, 3, 4, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let t5 = g.add_tensor("t5".into(), vec![3, 1, 4, 20, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let q5 = g.add_tensor("q5".into(), vec![1, 1, 4, 20, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let k5 = g.add_tensor("k5".into(), vec![1, 1, 4, 20, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let q4 = g.add_tensor("q4".into(), vec![1, 4, 20, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let k4 = g.add_tensor("k4".into(), vec![1, 4, 20, 15], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let kt = g.add_tensor("kt".into(), vec![1, 4, 15, 20], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let mm = g.add_tensor("mm".into(), vec![1, 4, 20, 20], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let sm = g.add_tensor("sm".into(), vec![1, 4, 20, 20], DType::Int8, q, TensorRole::Output, None);
            g.inputs.push(x4);
            g.outputs.push(sm);
            g.add_node("r3".into(), GraphOp::Reshape { target_shape: vec![1, 180, 20] }, vec![x4], vec![x3]);
            g.add_node("t3".into(), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![x3], vec![x]);
            g.add_node("r5".into(), GraphOp::Reshape { target_shape: vec![1, 20, 3, 4, 15] }, vec![x], vec![r5]);
            g.add_node("t5".into(), GraphOp::Transpose { perm: vec![2, 0, 3, 1, 4] }, vec![r5], vec![t5]);
            g.add_node("q5".into(), GraphOp::Slice { starts: vec![0], ends: vec![1], axes: vec![0], steps: vec![1] }, vec![t5], vec![q5]);
            g.add_node("k5".into(), GraphOp::Slice { starts: vec![1], ends: vec![2], axes: vec![0], steps: vec![1] }, vec![t5], vec![k5]);
            g.add_node("q4".into(), GraphOp::Reshape { target_shape: vec![1, 4, 20, 15] }, vec![q5], vec![q4]);
            g.add_node("k4".into(), GraphOp::Reshape { target_shape: vec![1, 4, 20, 15] }, vec![k5], vec![k4]);
            g.add_node("kt".into(), GraphOp::Transpose { perm: vec![0, 1, 3, 2] }, vec![k4], vec![kt]);
            g.add_node("mm".into(), GraphOp::MatMul { trans_a: false, trans_b: false, scale_mul: 1.0 }, vec![q4, kt], vec![mm]);
            g.add_node("sm".into(), GraphOp::Softmax { axis: 3 }, vec![mm], vec![sm]);
            let out_path = tmp.join("mh_4d_softmax_d20.rknn");
            compile_graph_to_rknn(&mut g, &target, &out_path, false, false)
                .expect("4D MultiHead Softmax (d_dim=20) must materialize output and compile cleanly");
            assert!(out_path.exists());
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn max_sigmoid_attn_keeps_nlc_guide_without_to_nchw_transpose() {
        use crate::compile_graph_to_rknn;
        use crate::ir::graph::{DType, QuantParam};

        let target = TargetSpec::from_name("rv1126b").unwrap();
        let tmp = std::env::temp_dir().join("rknpu2c_test_max_sigmoid_attn");
        std::fs::create_dir_all(&tmp).unwrap();

        // Case 1: guide produced in NLC layout via MatMul ([1, 80, 32] x [128, 32]^T -> [1, 80, 128])
        // then reshaped to [1, 80, 4, 32] into Einsum("bmchw,bnmc->bmhwn") -> ReduceMax.
        {
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
            let feat = g.add_tensor("feat".into(), vec![1, 128, 8, 8], DType::Int8, q.clone(), TensorRole::Input, None);
            let txt = g.add_tensor("txt".into(), vec![1, 80, 32], DType::Int8, q.clone(), TensorRole::Input, None);
            let w_data = vec![1i8 as u8; 128 * 32];
            let w = g.add_weight_i8("w", vec![128, 32], vec![0.02; 128], w_data);
            let guide = g.add_tensor("guide".into(), vec![1, 80, 128], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let f5 = g.add_tensor("f5".into(), vec![1, 4, 32, 8, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let g4 = g.add_tensor("g4".into(), vec![1, 80, 4, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let es = g.add_tensor("es".into(), vec![1, 4, 8, 8, 80], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let out = g.add_tensor("out".into(), vec![1, 4, 8, 8], DType::Int8, q, TensorRole::Output, None);
            g.inputs.extend([feat, txt]);
            g.outputs.push(out);

            g.add_node("mm".into(), GraphOp::MatMul { trans_a: false, trans_b: true, scale_mul: 1.0 }, vec![txt, w], vec![guide]);
            g.add_node("rf".into(), GraphOp::Reshape { target_shape: vec![1, 4, 32, 8, 8] }, vec![feat], vec![f5]);
            g.add_node("rg".into(), GraphOp::Reshape { target_shape: vec![1, 80, 4, 32] }, vec![guide], vec![g4]);
            g.add_node("es".into(), GraphOp::Einsum { equation: "bmchw,bnmc->bmhwn".into() }, vec![f5, g4], vec![es]);
            g.add_node("rm".into(), GraphOp::ReduceMax { axis: 4 }, vec![es], vec![out]);

            let mut g_check = g.clone();
            assert!(NdTo4dPass.run(&mut g_check, &target).unwrap());
            let msa = g_check.live_nodes().find(|n| matches!(n.op, GraphOp::MaxSigmoidAttn { .. })).unwrap();
            assert_eq!(g_check.tensors[msa.inputs[1].0].shape, vec![1, 128, 80]);

            let out_path = tmp.join("max_sigmoid_attn_nlc.rknn");
            compile_graph_to_rknn(&mut g, &target, &out_path, false, false)
                .expect("MaxSigmoidAttn with NLC guide must compile without DPU read mismatch");
            assert!(out_path.exists());
        }

        // Case 2: guide is a direct 3D input [1, 80, 128] (not yet in NLC layout).
        {
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
            let feat = g.add_tensor("feat".into(), vec![1, 128, 8, 8], DType::Int8, q.clone(), TensorRole::Input, None);
            let guide = g.add_tensor("guide".into(), vec![1, 80, 128], DType::Int8, q.clone(), TensorRole::Input, None);
            let f5 = g.add_tensor("f5".into(), vec![1, 4, 32, 8, 8], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let g4 = g.add_tensor("g4".into(), vec![1, 80, 4, 32], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let es = g.add_tensor("es".into(), vec![1, 4, 8, 8, 80], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let out = g.add_tensor("out".into(), vec![1, 4, 8, 8], DType::Int8, q, TensorRole::Output, None);
            g.inputs.extend([feat, guide]);
            g.outputs.push(out);

            g.add_node("rf".into(), GraphOp::Reshape { target_shape: vec![1, 4, 32, 8, 8] }, vec![feat], vec![f5]);
            g.add_node("rg".into(), GraphOp::Reshape { target_shape: vec![1, 80, 4, 32] }, vec![guide], vec![g4]);
            g.add_node("es".into(), GraphOp::Einsum { equation: "bmchw,bnmc->bmhwn".into() }, vec![f5, g4], vec![es]);
            g.add_node("rm".into(), GraphOp::ReduceMax { axis: 4 }, vec![es], vec![out]);

            let out_path = tmp.join("max_sigmoid_attn_direct.rknn");
            compile_graph_to_rknn(&mut g, &target, &out_path, false, false)
                .expect("MaxSigmoidAttn with direct 3D guide must transpose to NLC and compile cleanly");
            assert!(out_path.exists());
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
