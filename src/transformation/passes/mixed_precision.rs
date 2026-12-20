// SPDX-License-Identifier: AGPL-3.0-only
//! Level 1 `MixedPrecisionPass`: promotes selected Graph nodes to FP16 and inserts
//! deduplicated `GraphOp::DataConvert` (`Int8 <-> Fp16`) ops at precision boundaries.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::ir::graph::{DType, Graph, GraphNode, GraphOp, NodeId, QuantParam, TensorId, TensorRole};
use crate::target::TargetSpec;
use crate::transformation::passes::GraphPass;

pub struct MixedPrecisionPass {
    /// Explicit node names or output tensor names to promote to FP16.
    pub fp16_layers: HashSet<String>,
    /// Automatically select the most quantization-sensitive eligible layers for FP16.
    pub auto_hybrid: bool,
    /// Maximum fraction of eligible ops promoted by `auto_hybrid` (default `0.25`).
    pub hybrid_ratio: f32,
    /// Minimum `self_cos` drop threshold: layers with `self_cos >= min_drop_cos` stay INT8.
    pub min_drop_cos: f32,
    /// If true, keep promoted graph outputs in FP16 rather than converting back to INT8.
    pub fp16_io: bool,
}

impl MixedPrecisionPass {
    pub fn new(
        fp16_layers: impl IntoIterator<Item = String>,
        auto_hybrid: bool,
        hybrid_ratio: f32,
        fp16_io: bool,
    ) -> Self {
        Self {
            fp16_layers: fp16_layers.into_iter().collect(),
            auto_hybrid,
            hybrid_ratio: hybrid_ratio.clamp(0.0, 1.0),
            min_drop_cos: 0.996,
            fp16_io,
        }
    }

    fn matches_pattern(&self, name: &str) -> bool {
        if self.fp16_layers.contains(name) {
            return true;
        }
        self.fp16_layers.iter().any(|pat| {
            if let Some(sub) = pat.strip_prefix('*').and_then(|s| s.strip_suffix('*')) {
                name.contains(sub)
            } else if let Some(suf) = pat.strip_prefix('*') {
                name.ends_with(suf)
            } else if let Some(pre) = pat.strip_suffix('*') {
                name.starts_with(pre)
            } else {
                false
            }
        })
    }

    fn op_supports_fp16(op: &GraphOp, graph: &Graph, inputs: &[TensorId], outputs: &[TensorId]) -> bool {
        let out_c = outputs
            .first()
            .and_then(|t| graph.tensors[t.0].shape.get(1).copied())
            .unwrap_or(0);
        if out_c == 0 {
            return false;
        }
        match op {
            GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Max { .. } => {
                if inputs.len() < 2 {
                    return false;
                }
                let t0 = &graph.tensors[inputs[0].0];
                let t1 = &graph.tensors[inputs[1].0];
                let r0 = t0.shape.len();
                let r1 = t1.shape.len();
                // Allow 3D `[1, C, L]` (and mixed 3D `[1, C, L]` + 4D `[1, C, 1, L]`)
                // same-volume `Add` (Transformer NLC residual) in FP16, while keeping
                // 3D `Sub`/`Mul`/`Max` (used inside INT8 Softmax) in INT8 to avoid
                // unnecessary FP16 <-> INT8 quantization bounces.
                if (r0 == 3 || r1 == 3) && (r0 == 3 || r0 == 4) && (r1 == 3 || r1 == 4) {
                    let s0 = &t0.shape;
                    let s1 = &t1.shape;
                    let sp0: usize = s0[2..].iter().product();
                    let sp1: usize = s1[2..].iter().product();
                    return matches!(op, GraphOp::Add)
                        && s0[0] == s1[0]
                        && s0[1] == s1[1]
                        && sp0 == sp1;
                }
                if r0 != 4 || r1 != 4 {
                    return false;
                }
                // Sub is non-commutative: LHS must be an activation tensor.
                if matches!(op, GraphOp::Sub) && t0.role == TensorRole::Constant {
                    return false;
                }
                if t0.role == TensorRole::Constant && t1.role == TensorRole::Constant {
                    return false;
                }
                let s0 = &t0.shape;
                let s1 = &t1.shape;
                let same = s0 == s1;
                let per_ch = s0[1] == s1[1] && ((s0[2] == 1 && s0[3] == 1) || (s1[2] == 1 && s1[3] == 1));
                let per_pix = s0[2] == s1[2] && s0[3] == s1[3] && (s0[1] == 1 || s1[1] == 1);
                same || per_ch || per_pix
            }
            GraphOp::MaxPool { .. } => {
                inputs.first().is_some_and(|t| graph.tensors[t.0].shape.len() == 4)
            }
            GraphOp::Concat { axis } => {
                if *axis == 1 {
                    let n_in = inputs.len();
                    n_in > 0
                        && inputs.iter().enumerate().all(|(idx, t)| {
                            let s = &graph.tensors[t.0].shape;
                            // Non-last branches must end on an 8-ch FP16 surface boundary;
                            // the final branch may have arbitrary positive channel count.
                            s.len() == 4
                                && s[1] > 0
                                && (idx + 1 == n_in || s[1] % 8 == 0)
                        })
                        && inputs
                            .iter()
                            .map(|t| graph.tensors[t.0].shape[1])
                            .sum::<usize>()
                            == out_c
                } else if *axis == 2 {
                    !inputs.is_empty()
                        && inputs.iter().all(|t| {
                            let s = &graph.tensors[t.0].shape;
                            s.len() == 4 && s[1] == out_c
                        })
                } else {
                    false
                }
            }
            GraphOp::SpatialSlice { .. }
            | GraphOp::SpatialCrop2D { .. }
            | GraphOp::SpatialScatter2D { .. } => {
                inputs.first().is_some_and(|t| graph.tensors[t.0].shape.len() == 4)
            }
            GraphOp::ResizeNearest { scale_h, scale_w } => {
                *scale_h == *scale_w
                    && matches!(*scale_h, 2 | 4 | 8)
                    && inputs.first().is_some_and(|t| graph.tensors[t.0].shape.len() == 4)
            }
            GraphOp::DynamicConv1x1 {
                wt_ch_offset,
                oc,
                scale_mul,
                ..
            } => {
                // RV1126B F3 FP16 Conv bypasses DPU OUT_CVT scaling, so only unit-scale
                // (`scale_mul == 1.0`) dynamic MatMuls can run in FP16 without dropping `1/sqrt(d)`.
                if inputs.len() < 2
                    || (*scale_mul - 1.0).abs() > 1e-5
                    || *oc < 2
                    || *oc % 2 != 0
                {
                    return false;
                }
                let x_t = &graph.tensors[inputs[0].0];
                let w_t = &graph.tensors[inputs[1].0];
                let x_c = x_t.shape.get(1).copied().unwrap_or(0);
                let w_c = w_t.shape.get(1).copied().unwrap_or(0);
                let w_sp: usize = w_t.shape.iter().skip(2).product();
                x_t.shape.len() >= 3
                    && w_t.shape.len() >= 3
                    && x_t.role != TensorRole::Constant
                    && w_t.role != TensorRole::Constant
                    && x_c >= 16
                    && w_c >= (*wt_ch_offset as usize) + 16
                    && w_sp == *oc
            }
            GraphOp::Conv { group, act, .. } => {
                // Support static-weight FP16 Conv/DWConv with any activation (None, Relu, or DPU LUT),
                // except 1-channel INT8 Softmax Recip/Exp sub-ops which must remain in INT8 Softmax.
                // CNA FP16 weight atoms are aligned to 16 input channels (2 FP16 surfaces per atom),
                // so require an even FP16 input surface count (`in_c.div_ceil(8) % 2 == 0`, i.e.
                // `align_up(in_c, 8) == align_up(in_c, 16)`); odd surface counts (e.g. ic=24, 36,
                // 516) misalign CNA feature vs weight channel strides across oc1 blocks on RV1126B.
                if out_c < 2
                    && matches!(
                        act,
                        crate::ir::graph::ActKind::Recip { .. } | crate::ir::graph::ActKind::Exp
                    )
                {
                    return false;
                }
                let in_t = inputs.first().map(|t| &graph.tensors[t.0]);
                let in_c = in_t.and_then(|t| t.shape.get(1).copied()).unwrap_or(0);
                let even_fp16_in_surf = in_c > 8 && in_c.div_ceil(8) % 2 == 0;
                let ok_grp = *group == 1 || (*group as usize == in_c && in_c > 0 && in_c % 16 == 0);
                let static_wt = inputs
                    .get(1)
                    .map(|t| graph.tensors[t.0].role == TensorRole::Constant)
                    .unwrap_or(false);
                let in_h = in_t.and_then(|t| t.shape.get(2).copied()).unwrap_or(1) as u32;
                let in_w = in_t.and_then(|t| t.shape.get(3).copied()).unwrap_or(1) as u32;
                let out_c = outputs
                    .first()
                    .and_then(|t| graph.tensors[t.0].shape.get(1).copied())
                    .unwrap_or(0) as u64;
                let w_sh = inputs.get(1).map(|t| graph.tensors[t.0].shape.as_slice()).unwrap_or(&[]);
                let kh = w_sh.get(2).copied().unwrap_or(1) as u32;
                let kw = w_sh.get(3).copied().unwrap_or(1) as u32;
                let is_dw = *group > 1 && *group as usize == in_c;
                let min_rows = kh.min(in_h).max(1);
                let eps_fp16 = crate::transformation::analysis::cbuf::cna_entries_per_slice(
                    in_w,
                    (in_c as u32) * 2,
                );
                let ic_pad = (in_c as u64).next_multiple_of(16);
                let oc_pad = out_c.next_multiple_of(16);
                let kernel_elems = ic_pad.saturating_mul(u64::from(kh)).saturating_mul(u64::from(kw));
                let wt_bytes = if is_dw {
                    kernel_elems.saturating_mul(2)
                } else {
                    kernel_elems.saturating_mul(oc_pad).saturating_mul(2)
                };
                let grp_bytes = if is_dw {
                    wt_bytes
                } else {
                    wt_bytes.min(kernel_elems.saturating_mul(32))
                };
                let fits_cbuf = (4u32..=6u32).any(|d| {
                    let wb = 8 - d;
                    crate::transformation::analysis::cbuf::partition_fits(
                        eps_fp16, min_rows, grp_bytes, is_dw, d, wb,
                    ) && (wb != 2 || is_dw || wt_bytes <= 64 * 1024)
                });
                ok_grp && even_fp16_in_surf && static_wt && inputs.len() >= 3 && fits_cbuf
            }
            GraphOp::ConvTranspose { stride, pads, .. } => {
                let in_t = inputs.first().map(|t| &graph.tensors[t.0]);
                let in_c = in_t.and_then(|t| t.shape.get(1).copied()).unwrap_or(0);
                let even_fp16_in_surf = in_c > 8 && in_c.div_ceil(8) % 2 == 0;
                let w_shape = inputs.get(1).map(|t| &graph.tensors[t.0].shape);
                let static_wt = inputs
                    .get(1)
                    .map(|t| graph.tensors[t.0].role == TensorRole::Constant)
                    .unwrap_or(false);
                // Native FP16 ConvTranspose supports unpadded stride-matched kernels (kh == sy, kw == sx,
                // e.g. 2x2 s=2, 1x2 s=[1,2], 2x1 s=[2,1], 1x4 s=[1,4]) within 3-bit hardware stride 1..=8.
                let valid_deconv = *pads == [0, 0, 0, 0]
                    && stride[0] >= 1
                    && stride[0] <= 8
                    && stride[1] >= 1
                    && stride[1] <= 8
                    && w_shape.is_some_and(|s| {
                        s.len() == 4
                            && s[2] == stride[0] as usize
                            && s[3] == stride[1] as usize
                    });
                let in_h = in_t.and_then(|t| t.shape.get(2).copied()).unwrap_or(1) as u32;
                let in_w = in_t.and_then(|t| t.shape.get(3).copied()).unwrap_or(1) as u32;
                let kh = inputs
                    .get(1)
                    .and_then(|t| graph.tensors[t.0].shape.get(2).copied())
                    .unwrap_or(1) as u32;
                let min_rows = kh.min(in_h).max(1);
                let eps_fp16 = crate::transformation::analysis::cbuf::entries_per_slice(in_w, (in_c as u32) * 2);
                let fits_cbuf = min_rows.saturating_mul(eps_fp16) <= 6 * 512;
                valid_deconv && even_fp16_in_surf && static_wt && inputs.len() >= 3 && fits_cbuf
            }
            _ => false,
        }
    }
}

impl GraphPass for MixedPrecisionPass {
    fn name(&self) -> &'static str {
        "MixedPrecision"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        // 1. Identify nodes to promote to FP16 (explicit list + optional sensitivity-driven solver
        //    + terminal probability-map Sigmoid graph outputs).
        let mut fp16_nodes: HashSet<NodeId> = HashSet::new();
        let mut native_fp16_outs: HashSet<TensorId> = HashSet::new();
        let mut orig_quant: HashMap<TensorId, (DType, QuantParam)> = HashMap::new();
        let mut eligible_nodes: Vec<(NodeId, TensorId)> = Vec::new();
        let graph_outs: HashSet<TensorId> = graph.outputs.iter().copied().collect();

        for node in &graph.nodes {
            if node.dead || !Self::op_supports_fp16(&node.op, graph, &node.inputs, &node.outputs) {
                continue;
            }
            let out_tid = match node.outputs.first() {
                Some(&t) => t,
                None => continue,
            };
            // Skip nodes already lowered natively to FP16 (e.g. FP16 LayerNorm).
            if graph.tensors[out_tid.0].dtype == DType::Fp16 {
                continue;
            }
            let input_may_overflow = node.inputs.iter().any(|&tid| {
                let t = &graph.tensors[tid.0];
                t.role != TensorRole::Constant && t.may_overflow_fp16()
            });
            if graph.tensors[out_tid.0].may_overflow_fp16() || input_may_overflow {
                if self.matches_pattern(&node.name)
                    || self.matches_pattern(&graph.tensors[out_tid.0].name)
                {
                    eprintln!(
                        "[mixed_precision] Skipping '{}' (output '{}' or input may overflow FP16)",
                        node.name, graph.tensors[out_tid.0].name
                    );
                }
                continue;
            }
            eligible_nodes.push((node.id, out_tid));
            let out_name = &graph.tensors[out_tid.0].name;
            // Probability-map `Sigmoid` directly producing a terminal graph output suffers
            // severe precision collapse under uniform INT8 `[0, 1]` quantization (`scale = 1/255`),
            // crushing low-confidence detection heads to 0/1 bits. Emit it via native FP16 DPU
            // LUT (`1/32767` resolution across `[0, 1]` with zero clipping) and keep the output FP16.
            let is_terminal_sigmoid_out = matches!(
                node.op,
                GraphOp::Conv { act: crate::ir::graph::ActKind::Sigmoid, .. }
            ) && graph_outs.contains(&out_tid)
                && graph.tensors[out_tid.0].users.is_empty();
            if is_terminal_sigmoid_out {
                fp16_nodes.insert(node.id);
                native_fp16_outs.insert(out_tid);
            } else if self.matches_pattern(&node.name) || self.matches_pattern(out_name) {
                fp16_nodes.insert(node.id);
            }
        }

        // Auto-hybrid solver: rank eligible layers by quantization sensitivity
        // (combining isolated `1 - self_cos` and cumulative `1 - cum_cos`, weighted by `euc_dist`)
        // and promote top `ceil(eligible * hybrid_ratio)` layers that show measurable drop.
        if self.auto_hybrid && !eligible_nodes.is_empty() && self.hybrid_ratio > 0.0 {
            let mut scored: Vec<(f32, NodeId, TensorId, f32, f32, f32)> = Vec::new();
            for &(nid, out_tid) in &eligible_nodes {
                if fp16_nodes.contains(&nid) {
                    continue;
                }
                let qm = graph.tensors[out_tid.0].qmeta;
                let sc = qm.self_cos.unwrap_or(1.0);
                let cc = qm.cum_cos.unwrap_or(1.0);
                let ed = qm.euc_dist.unwrap_or(0.0);
                // Only promote layers with genuine isolated quantization error (`self_cos < min_drop_cos`).
                // Downstream layers with `self_cos >= min_drop_cos` only suffer inherited `cum_cos` drop
                // from an upstream bottleneck; promoting them wastes latency without fixing the root cause.
                if sc < self.min_drop_cos {
                    let drop = (1.0 - sc).max(0.0) * 4.0 + (1.0 - cc).max(0.0);
                    let score = drop * (1.0 + ed.min(10.0));
                    scored.push((score, nid, out_tid, cc, sc, ed));
                }
            }
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let budget = ((eligible_nodes.len() as f32) * self.hybrid_ratio).ceil() as usize;
            let take_n = budget.min(scored.len());
            for &(score, nid, out_tid, cc, sc, ed) in scored.iter().take(take_n) {
                fp16_nodes.insert(nid);
                eprintln!(
                    "[auto_hybrid] Promoting '{}' (out='{}', cos={:.4}, self_cos={:.4}, euc={:.3}, score={:.4}) -> FP16",
                    graph.nodes[nid.0].name, graph.tensors[out_tid.0].name, cc, sc, ed, score
                );
            }
        }

        // Conv+Add atomic pairing: never split a fusible `Conv -> Add` pair across INT8/FP16
        // (splitting forces an extra intermediate INT8 quantization of the Conv output).
        if !fp16_nodes.is_empty() {
            let eligible_set: HashSet<NodeId> = eligible_nodes.iter().map(|&(n, _)| n).collect();
            let mut paired = 0usize;
            let snapshot: Vec<NodeId> = fp16_nodes.iter().copied().collect();
            for nid in snapshot {
                match &graph.nodes[nid.0].op {
                    GraphOp::Conv { .. } => {
                        if let Some(&out_tid) = graph.nodes[nid.0].outputs.first() {
                            let users = &graph.tensors[out_tid.0].users;
                            if users.len() == 1 {
                                let u = users[0];
                                if matches!(graph.nodes[u.0].op, GraphOp::Add)
                                    && eligible_set.contains(&u)
                                    && fp16_nodes.insert(u)
                                {
                                    paired += 1;
                                }
                            }
                        }
                    }
                    GraphOp::Add => {
                        for &in_tid in &graph.nodes[nid.0].inputs {
                            if let Some(p) = graph.tensors[in_tid.0].producer {
                                if matches!(graph.nodes[p.0].op, GraphOp::Conv { .. })
                                    && graph.tensors[in_tid.0].users.len() == 1
                                    && eligible_set.contains(&p)
                                    && fp16_nodes.insert(p)
                                {
                                    paired += 1;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            if paired > 0 {
                eprintln!("[auto_hybrid] Co-promoted {paired} Conv+Add partner node(s) to preserve fusion");
            }
        }

        // Sandwich-merging: if an eligible INT8 node sits directly between two FP16 nodes
        // (its primary activation input is produced by an FP16 node AND all its consumers are FP16),
        // promote it too to eliminate 2 unnecessary DataConvert round-trips.
        if !fp16_nodes.is_empty() {
            let mut merged = 0usize;
            for &(nid, _) in &eligible_nodes {
                if fp16_nodes.contains(&nid) {
                    continue;
                }
                let node = &graph.nodes[nid.0];
                let in0 = node.inputs[0];
                let prod_fp16 = graph.tensors[in0.0]
                    .producer
                    .map(|p| fp16_nodes.contains(&p))
                    .unwrap_or(false);
                if !prod_fp16 {
                    continue;
                }
                let out_tid = node.outputs[0];
                let users = &graph.tensors[out_tid.0].users;
                if !users.is_empty() && users.iter().all(|u| fp16_nodes.contains(u)) {
                    fp16_nodes.insert(nid);
                    merged += 1;
                }
            }
            if merged > 0 {
                eprintln!("[auto_hybrid] Merged {merged} isolated INT8 sandwich node(s) into FP16");
            }
        }

        // Keep INT8-only plumbing sub-ops in INT8 so they don't introduce redundant
        // `I8 -> FP16 -> I8` bounces inside INT8 Softmax/Attention subgraphs:
        //  (a) `Conv` shift helpers sandwiched between INT8 `Max` ops (inside `ReduceMax`),
        //  (b) `Add` accumulation chains whose inputs come from INT8 `DynamicConv1x1` ops.
        if !fp16_nodes.is_empty() {
            loop {
                let mut demote: Vec<NodeId> = Vec::new();
                for &nid in &fp16_nodes {
                    let node = &graph.nodes[nid.0];
                    match &node.op {
                        GraphOp::Conv { .. } => {
                            let in_is_i8_max = node
                                .inputs
                                .first()
                                .and_then(|t| graph.tensors[t.0].producer)
                                .is_some_and(|p| {
                                    !fp16_nodes.contains(&p)
                                        && matches!(graph.nodes[p.0].op, GraphOp::Max { .. })
                                });
                            let sole_user_is_i8_max = node
                                .outputs
                                .first()
                                .map(|t| &graph.tensors[t.0].users)
                                .is_some_and(|u| {
                                    u.len() == 1
                                        && !fp16_nodes.contains(&u[0])
                                        && matches!(graph.nodes[u[0].0].op, GraphOp::Max { .. })
                                });
                            if in_is_i8_max && sole_user_is_i8_max {
                                demote.push(nid);
                            }
                        }
                        GraphOp::Add => {
                            let has_i8_dynconv_in = node.inputs.iter().any(|t| {
                                graph.tensors[t.0].producer.is_some_and(|p| {
                                    !fp16_nodes.contains(&p)
                                        && matches!(graph.nodes[p.0].op, GraphOp::DynamicConv1x1 { .. })
                                })
                            });
                            if has_i8_dynconv_in {
                                demote.push(nid);
                            }
                        }
                        _ => {}
                    }
                }
                if demote.is_empty() {
                    break;
                }
                for nid in demote {
                    fp16_nodes.remove(&nid);
                }
            }
        }

        if fp16_nodes.is_empty() {
            return Ok(false);
        }

        for &nid in &fp16_nodes {
            for &out_tid in &graph.nodes[nid.0].outputs {
                let t = &mut graph.tensors[out_tid.0];
                if t.dtype != DType::Fp16 {
                    if t.qmeta.calib_range.is_none() {
                        t.qmeta.calib_range = t.effective_range();
                    }
                    orig_quant.insert(out_tid, (t.dtype, t.quant.clone()));
                    t.dtype = DType::Fp16;
                    t.quant = QuantParam::None;
                }
            }
        }

        // When fp16_io is enabled, promote non-RGB graph inputs whose consumers are all FP16
        // directly to FP16 so no I8ToFp16 boundary conversion is needed.
        if self.fp16_io && graph.input_norm.is_none() {
            for &in_tid in &graph.inputs {
                let t = &graph.tensors[in_tid.0];
                let c = t.shape.get(1).copied().unwrap_or(0);
                if t.dtype == DType::Int8
                    && !t.may_overflow_fp16()
                    && t.shape.len() == 4
                    && c > 8
                    && !t.users.is_empty()
                    && t.users.iter().all(|u| fp16_nodes.contains(u))
                {
                    let t_mut = &mut graph.tensors[in_tid.0];
                    if t_mut.qmeta.calib_range.is_none() {
                        t_mut.qmeta.calib_range = t_mut.effective_range();
                    }
                    orig_quant.insert(in_tid, (t_mut.dtype, t_mut.quant.clone()));
                    t_mut.dtype = DType::Fp16;
                    t_mut.quant = QuantParam::None;
                }
            }
        }

        // In `--fp16` / `--fp16-io` mode, fuse INT8/UInt8 -> FP16 direct output on first-layer
        // narrow-channel Conv stems (`in_c <= 8`, `act = None | Relu`) whose consumers are all
        // promoted to FP16: eliminates `I8ToFp16` and avoids INT8 activation clipping on
        // calibration-free `--fp16` builds.
        let mut direct_fp16_out_nodes: HashSet<NodeId> = HashSet::new();
        if self.fp16_io {
            for node in &graph.nodes {
                if node.dead || fp16_nodes.contains(&node.id) {
                    continue;
                }
                if let GraphOp::Conv {
                    group: 1,
                    act: crate::ir::graph::ActKind::None | crate::ir::graph::ActKind::Relu,
                    ..
                } = node.op
                {
                    let in_t = node.inputs.first().map(|t| &graph.tensors[t.0]);
                    let in_c = in_t.and_then(|t| t.shape.get(1).copied()).unwrap_or(0);
                    let out_c = node
                        .outputs
                        .first()
                        .and_then(|t| graph.tensors[t.0].shape.get(1).copied())
                        .unwrap_or(0);
                    // RV1126B F3 direct Int8->FP16 Conv DPU path is only valid for oc <= 16
                    // (1 INT8 CORE group); larger oc falls back to Int8 Conv + I8ToFp16.
                    let is_stem_input = in_c <= 8
                        && out_c > 0
                        && out_c <= 16
                        && in_t.is_some_and(|t| t.role == TensorRole::Input);
                    let static_wt = node
                        .inputs
                        .get(1)
                        .is_some_and(|t| graph.tensors[t.0].role == TensorRole::Constant);
                    if !is_stem_input || !static_wt || node.inputs.len() < 3 {
                        continue;
                    }
                    if let Some(&out_tid) = node.outputs.first() {
                        let users = &graph.tensors[out_tid.0].users;
                        if graph.tensors[out_tid.0].dtype == DType::Int8
                            && !graph.tensors[out_tid.0].may_overflow_fp16()
                            && !users.is_empty()
                            && users.iter().all(|u| fp16_nodes.contains(u))
                        {
                            direct_fp16_out_nodes.insert(node.id);
                        }
                    }
                }
            }
        }
        for &nid in &direct_fp16_out_nodes {
            if let Some(&out_tid) = graph.nodes[nid.0].outputs.first() {
                let t = &mut graph.tensors[out_tid.0];
                if t.dtype != DType::Fp16 {
                    if t.qmeta.calib_range.is_none() {
                        t.qmeta.calib_range = t.effective_range();
                    }
                    orig_quant.insert(out_tid, (t.dtype, t.quant.clone()));
                    t.dtype = DType::Fp16;
                    t.quant = QuantParam::None;
                }
            }
        }

        // 2. Rebuild node list in topological order, inserting deduplicated DataConvert nodes
        //    at every Int8 -> Fp16 and Fp16 -> Int8 boundary.
        let mut i8_to_fp16_cache: HashMap<TensorId, TensorId> = HashMap::new();
        let mut fp16_to_i8_cache: HashMap<TensorId, TensorId> = HashMap::new();
        let mut alias: HashMap<TensorId, TensorId> = HashMap::new();
        let old_nodes = std::mem::take(&mut graph.nodes);
        let mut new_nodes: Vec<GraphNode> = Vec::with_capacity(old_nodes.len() + fp16_nodes.len() * 2);

        for mut node in old_nodes {
            if node.dead {
                continue;
            }
            for inp in &mut node.inputs {
                while let Some(&mapped) = alias.get(inp) {
                    *inp = mapped;
                }
            }
            if let GraphOp::DataConvert { dst_dtype } = node.op {
                if let (Some(&src), Some(&dst)) = (node.inputs.first(), node.outputs.first()) {
                    let src_dt = graph.tensors[src.0].dtype;
                    if src_dt == dst_dtype && !graph.outputs.contains(&dst) {
                        alias.insert(dst, src);
                        continue;
                    }
                    // Elide FP16 -> Int8 (e.g. from native FP16 LayerNorm) when every live
                    // consumer of `dst` is promoted to FP16.
                    if src_dt == DType::Fp16
                        && dst_dtype == DType::Int8
                        && !graph.outputs.contains(&dst)
                        && !graph.tensors[dst.0].users.is_empty()
                        && graph.tensors[dst.0]
                            .users
                            .iter()
                            .all(|u| fp16_nodes.contains(u))
                    {
                        let dst_q = graph.tensors[dst.0].quant.clone();
                        if !matches!(dst_q, QuantParam::None) {
                            orig_quant.entry(src).or_insert((dst_dtype, dst_q));
                        }
                        alias.insert(dst, src);
                        continue;
                    }
                }
            }
            let node_is_fp16 = fp16_nodes.contains(&node.id)
                || (!direct_fp16_out_nodes.contains(&node.id)
                    && node
                        .outputs
                        .first()
                        .is_some_and(|&t| graph.tensors[t.0].dtype == DType::Fp16));
            let is_cvt = matches!(node.op, GraphOp::DataConvert { .. });

            // If a Conv / ConvTranspose node is promoted to FP16, convert its INT8 weights & INT32
            // biases to F32 using the original input and weight QuantParams before input edges are rewritten.
            if node_is_fp16
                && matches!(node.op, GraphOp::Conv { .. } | GraphOp::ConvTranspose { .. })
                && node.inputs.len() >= 3
            {
                let x_tid = node.inputs[0];
                let w_tid = node.inputs[1];
                let b_tid = node.inputs[2];
                let in_q = orig_quant
                    .get(&x_tid)
                    .map(|(_, q)| q.clone())
                    .unwrap_or_else(|| graph.tensors[x_tid.0].quant.clone());
                let in_scale = match in_q {
                    QuantParam::PerTensor { scale, .. } => scale,
                    QuantParam::PerChannel { ref scales, .. } if !scales.is_empty() => scales[0],
                    _ => 1.0,
                };
                if graph.tensors[w_tid.0].dtype != DType::Fp32 {
                    let w_t = &graph.tensors[w_tid.0];
                    let w_shape = w_t.shape.clone();
                    let is_deconv = matches!(node.op, GraphOp::ConvTranspose { .. });
                    let oc = if is_deconv {
                        w_shape.get(1).copied().unwrap_or(1)
                    } else {
                        w_shape.first().copied().unwrap_or(1)
                    };
                    let w_raw = w_t.const_data.clone().unwrap_or_default();
                    let w_signed = w_t.dtype.is_signed();
                    let (w_scales, w_zps): (Vec<f32>, Vec<i32>) = match &w_t.quant {
                        QuantParam::PerChannel { scales, zps, .. } => (scales.clone(), zps.clone()),
                        QuantParam::PerTensor { scale, zp } => (vec![*scale; oc], vec![*zp; oc]),
                        QuantParam::None => (vec![1.0; oc], vec![0; oc]),
                    };
                    let inner = if oc > 0 { w_raw.len() / oc } else { 0 };
                    let mut w_f32_bytes = Vec::with_capacity(w_raw.len() * 4);
                    if let Some(wf) = w_t.fp32_const.as_ref().filter(|v| v.len() == w_raw.len()) {
                        for &v in wf {
                            w_f32_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                    } else {
                        for c in 0..oc {
                            let sc = w_scales.get(c).copied().unwrap_or(1.0);
                            let zp = w_zps.get(c).copied().unwrap_or(0);
                            for k in 0..inner {
                                let b = w_raw[c * inner + k];
                                let qv = if w_signed { (b as i8) as i32 } else { b as i32 };
                                let v = (qv - zp) as f32 * sc;
                                w_f32_bytes.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                    }
                    let new_w = graph.add_tensor(
                        format!("{}__fp32", graph.tensors[w_tid.0].name),
                        w_shape,
                        DType::Fp32,
                        QuantParam::None,
                        TensorRole::Constant,
                        Some(w_f32_bytes),
                    );
                    node.inputs[1] = new_w;

                    let b_t = &graph.tensors[b_tid.0];
                    let b_shape = b_t.shape.clone();
                    let b_raw = b_t.const_data.clone().unwrap_or_default();
                    let mut b_f32_bytes = Vec::with_capacity(oc * 4);
                    if let Some(bf) = b_t.fp32_const.as_ref().filter(|v| v.len() == oc) {
                        for &v in bf {
                            b_f32_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                    } else {
                        for c in 0..oc {
                            let bi = if c * 4 + 4 <= b_raw.len() {
                                i32::from_le_bytes([
                                    b_raw[c * 4],
                                    b_raw[c * 4 + 1],
                                    b_raw[c * 4 + 2],
                                    b_raw[c * 4 + 3],
                                ])
                            } else {
                                0
                            };
                            let sc = w_scales.get(c).copied().unwrap_or(1.0);
                            let v = (bi as f32) * in_scale * sc;
                            b_f32_bytes.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    let new_b = graph.add_tensor(
                        format!("{}__fp32", graph.tensors[b_tid.0].name),
                        b_shape,
                        DType::Fp32,
                        QuantParam::None,
                        TensorRole::Constant,
                        Some(b_f32_bytes),
                    );
                    node.inputs[2] = new_b;
                }
            }

            if !is_cvt {
                for slot in 0..node.inputs.len() {
                    let in_tid = node.inputs[slot];
                    let in_t = &graph.tensors[in_tid.0];
                    if matches!(in_t.role, TensorRole::Constant) {
                        continue;
                    }
                    if node_is_fp16 && in_t.dtype == DType::Int8 {
                        let fp16_tid = if let Some(&cached) = i8_to_fp16_cache.get(&in_tid) {
                            cached
                        } else {
                            let shape = in_t.shape.clone();
                            let layout = in_t.logical_layout;
                            let mut qmeta = in_t.qmeta;
                            if qmeta.calib_range.is_none() {
                                qmeta.calib_range = in_t.effective_range();
                            }
                            let name = format!("{}__fp16", in_t.name);
                            let dst_tid = graph.add_tensor(
                                name.clone(),
                                shape,
                                DType::Fp16,
                                QuantParam::None,
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.tensors[dst_tid.0].logical_layout = layout;
                            graph.tensors[dst_tid.0].qmeta = qmeta;
                            let cvt_nid = NodeId(new_nodes.len());
                            new_nodes.push(GraphNode {
                                id: cvt_nid,
                                name: format!("cvt_i8_to_fp16_{}", in_tid.0),
                                op: GraphOp::DataConvert {
                                    dst_dtype: DType::Fp16,
                                },
                                inputs: vec![in_tid],
                                outputs: vec![dst_tid],
                                dead: false,
                            });
                            i8_to_fp16_cache.insert(in_tid, dst_tid);
                            dst_tid
                        };
                        node.inputs[slot] = fp16_tid;
                    } else if !node_is_fp16 && in_t.dtype == DType::Fp16 {
                        let i8_tid = if let Some(&cached) = fp16_to_i8_cache.get(&in_tid) {
                            cached
                        } else {
                            let (orig_dt, orig_q) = orig_quant
                                .get(&in_tid)
                                .cloned()
                                .unwrap_or((DType::Int8, QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 }));
                            let shape = in_t.shape.clone();
                            let layout = in_t.logical_layout;
                            let mut qmeta = in_t.qmeta;
                            if qmeta.calib_range.is_none() {
                                qmeta.calib_range = in_t.effective_range();
                            }
                            let name = format!("{}__int8", in_t.name);
                            let dst_tid = graph.add_tensor(
                                name,
                                shape,
                                orig_dt,
                                orig_q,
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.tensors[dst_tid.0].logical_layout = layout;
                            graph.tensors[dst_tid.0].qmeta = qmeta;
                            let cvt_nid = NodeId(new_nodes.len());
                            new_nodes.push(GraphNode {
                                id: cvt_nid,
                                name: format!("cvt_fp16_to_i8_{}", in_tid.0),
                                op: GraphOp::DataConvert { dst_dtype: orig_dt },
                                inputs: vec![in_tid],
                                outputs: vec![dst_tid],
                                dead: false,
                            });
                            fp16_to_i8_cache.insert(in_tid, dst_tid);
                            dst_tid
                        };
                        node.inputs[slot] = i8_tid;
                    }
                }
            }

            if node_is_fp16 {
                if let GraphOp::DynamicConv1x1 {
                    wt_ch_offset,
                    oc,
                    ..
                } = &mut node.op
                {
                    // Interleave the two consecutive FP16 weight surfaces (`2*g` and `2*g+1`,
                    // each holding `oc` 16B atoms) into `[oc, 16]` FP16 CNA 1x1 weight layout
                    // via a zero-arithmetic DPU `AtomTranspose(s_in=2, p_in=oc)`.
                    let w_tid = node.inputs[1];
                    let m = *oc as u32;
                    let surf_start = *wt_ch_offset / 8;
                    let packed_w = graph.add_tensor(
                        format!("{}_fp16wt", node.name),
                        vec![1, 16, *oc, 1],
                        DType::Fp16,
                        QuantParam::None,
                        TensorRole::Intermediate,
                        None,
                    );
                    let at_nid = NodeId(new_nodes.len());
                    new_nodes.push(GraphNode {
                        id: at_nid,
                        name: format!("{}_wt_interleave", node.name),
                        op: GraphOp::AtomTranspose {
                            s_in: vec![2],
                            p_in: m,
                            dst_surf_atoms: 2,
                            dst_pix_offs: vec![0],
                            src_surf_atoms: vec![m],
                            src_pix_offs: vec![surf_start * m],
                        },
                        inputs: vec![w_tid],
                        outputs: vec![packed_w],
                        dead: false,
                    });
                    node.inputs[1] = packed_w;
                    *wt_ch_offset = 0;
                }
            }

            node.id = NodeId(new_nodes.len());
            new_nodes.push(node);
        }

        // 3. Convert any promoted graph outputs back to INT8 unless fp16_io is enabled
        //    or the output is a natively-FP16 terminal probability-map Sigmoid output.
        if !self.fp16_io {
            for out_slot in 0..graph.outputs.len() {
                let out_tid = graph.outputs[out_slot];
                if graph.tensors[out_tid.0].dtype == DType::Fp16
                    && !native_fp16_outs.contains(&out_tid)
                    && orig_quant.contains_key(&out_tid)
                {
                    let (orig_dt, orig_q) = orig_quant
                        .get(&out_tid)
                        .cloned()
                        .unwrap_or((DType::Int8, QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 }));
                    let orig_name = graph.tensors[out_tid.0].name.clone();
                    let shape = graph.tensors[out_tid.0].shape.clone();
                    let layout = graph.tensors[out_tid.0].logical_layout;
                    let qmeta = graph.tensors[out_tid.0].qmeta;
                    graph.tensors[out_tid.0].name = format!("{orig_name}__fp16");
                    graph.tensors[out_tid.0].role = TensorRole::Intermediate;
                    let dst_tid = graph.add_tensor(
                        orig_name,
                        shape,
                        orig_dt,
                        orig_q,
                        TensorRole::Output,
                        None,
                    );
                    graph.tensors[dst_tid.0].logical_layout = layout;
                    graph.tensors[dst_tid.0].qmeta = qmeta;
                    let cvt_nid = NodeId(new_nodes.len());
                    new_nodes.push(GraphNode {
                        id: cvt_nid,
                        name: format!("cvt_out_fp16_to_i8_{}", out_tid.0),
                        op: GraphOp::DataConvert { dst_dtype: orig_dt },
                        inputs: vec![out_tid],
                        outputs: vec![dst_tid],
                        dead: false,
                    });
                    graph.outputs[out_slot] = dst_tid;
                }
            }
        }

        graph.nodes = new_nodes;
        eprintln!(
            "[mixed_precision] Promoted {} node(s) to FP16, inserted {} I8->FP16 and {} FP16->I8 DataConvert(s)",
            fp16_nodes.len(),
            i8_to_fp16_cache.len(),
            fp16_to_i8_cache.len()
        );
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{QuantParam, ValueRange};
    use crate::target::TargetSpec;

    #[test]
    fn auto_hybrid_selects_sensitive_skips_overflow_and_merges_sandwich() {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor { scale: 0.02, zp: 0 };
        let x = g.add_tensor("x".into(), vec![1, 16, 4, 4], DType::Int8, q.clone(), TensorRole::Input, None);
        let a = g.add_tensor("a".into(), vec![1, 16, 4, 4], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let b = g.add_tensor("b".into(), vec![1, 16, 4, 4], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let c = g.add_tensor("c".into(), vec![1, 16, 4, 4], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![1, 16, 4, 4], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);

        // a: very sensitive -> promoted
        g.tensors[a.0].qmeta.self_cos = Some(0.92);
        // b: accurate INT8, sandwiched between a and c -> merged into FP16
        g.tensors[b.0].qmeta.self_cos = Some(0.999);
        // c: sensitive -> promoted
        g.tensors[c.0].qmeta.self_cos = Some(0.94);
        // y: sensitive BUT overflows FP16 -> MUST stay INT8
        g.tensors[y.0].qmeta.self_cos = Some(0.85);
        g.tensors[y.0].qmeta.observed_range = Some(ValueRange::new(-100_000.0, 100_000.0));

        g.emit_add("n0", x, x, a);
        g.emit_mul("n1", a, a, b);
        g.emit_add("n2", b, b, c);
        g.emit_add("n3", c, c, y);
        g.rebuild_use_def();

        let target = TargetSpec::from_name("rv1126b").unwrap();
        let pass = MixedPrecisionPass::new([], true, 0.75, false);
        assert!(pass.run(&mut g, &target).unwrap());
        g.rebuild_use_def();
        g.verify().unwrap();

        // a, b (sandwich), c are FP16; y stayed INT8 due to FP16 overflow guard.
        assert_eq!(g.tensors[a.0].dtype, DType::Fp16);
        assert_eq!(g.tensors[b.0].dtype, DType::Fp16);
        assert_eq!(g.tensors[c.0].dtype, DType::Fp16);
        assert_eq!(g.tensors[y.0].dtype, DType::Int8);
        // Exactly 1 I8->FP16 (deduplicated for x) and 1 FP16->I8 (for c -> n3).
        let cvt_to_fp16 = g.nodes.iter().filter(|n| matches!(n.op, GraphOp::DataConvert { dst_dtype: DType::Fp16 })).count();
        let cvt_to_i8 = g.nodes.iter().filter(|n| matches!(n.op, GraphOp::DataConvert { dst_dtype: DType::Int8 })).count();
        assert_eq!(cvt_to_fp16, 1);
        assert_eq!(cvt_to_i8, 1);
    }

    #[test]
    fn mixed_precision_skips_per_tensor_fp16_overflow_and_preserves_lut_ranges() {
        let mut g = Graph::default();
        // PerTensor scale 1000.0 -> effective_range [-128000, 127000] overflows FP16 even without observed_range.
        let q_big = QuantParam::PerTensor { scale: 1000.0, zp: 0 };
        let q_pos = QuantParam::PerTensor { scale: 2.0 / 127.0, zp: 0 };
        let q_exp = QuantParam::PerTensor { scale: 8.0 / 255.0, zp: -128 };
        let x = g.add_tensor("x".into(), vec![1, 16, 4, 4], DType::Int8, q_pos.clone(), TensorRole::Input, None);
        let e = g.add_tensor("e".into(), vec![1, 16, 4, 4], DType::Int8, q_exp, TensorRole::Intermediate, None);
        let big = g.add_tensor("big".into(), vec![1, 16, 4, 4], DType::Int8, q_big, TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![1, 16, 4, 4], DType::Int8, q_pos, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);

        let w = g.add_weight_i8("w", vec![16, 1, 1, 1], vec![1.0 / 127.0; 16], vec![127u8; 16]);
        let b = g.add_zero_bias("b", 2.0 / 127.0, &vec![1.0 / 127.0; 16]);
        g.nodes.push(GraphNode {
            id: NodeId(0),
            name: "exp_dw".into(),
            op: GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group: 16,
                dilation: [1, 1],
                act: crate::ir::graph::ActKind::Exp,
            },
            inputs: vec![x, w, b],
            outputs: vec![e],
            dead: false,
        });
        g.emit_add("overflow_out", e, e, big);
        g.emit_add("overflow_in", big, big, y);
        g.rebuild_use_def();

        let target = TargetSpec::from_name("rv1126b").unwrap();
        let pass = MixedPrecisionPass::new(["*".into()], true, 1.0, false);
        assert!(pass.run(&mut g, &target).unwrap());
        g.rebuild_use_def();
        g.verify().unwrap();

        // exp_dw promoted to FP16 and preserved positive effective_range on both its DataConvert input and output.
        assert_eq!(g.tensors[e.0].dtype, DType::Fp16);
        let exp_node = g.nodes.iter().find(|n| n.name == "exp_dw").unwrap();
        let in_r = g.tensors[exp_node.inputs[0].0].effective_range().expect("DataConvert input range preserved");
        let out_r = g.tensors[e.0].effective_range().expect("promoted output range preserved");
        assert!(in_r.max > 1.5);
        assert!(out_r.max > 4.0);
        // overflow_out (output > 65504) and overflow_in (input > 65504) must both stay INT8.
        assert_eq!(g.tensors[big.0].dtype, DType::Int8);
        assert_eq!(g.tensors[y.0].dtype, DType::Int8);
    }

    #[test]
    fn fp16_conv_rejects_odd_fp16_input_surface_counts() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let q = QuantParam::PerTensor { scale: 0.02, zp: 0 };

        for (ic, expect_fp16) in [
            (3usize, false),
            (8, false),
            (16, true),
            (24, false),
            (28, true),
            (32, true),
            (36, false),
            (48, true),
            (512, true),
            (516, false),
            (528, true),
        ] {
            let mut g = Graph::default();
            let x = g.add_tensor("x".into(), vec![1, ic, 4, 18], DType::Int8, q.clone(), TensorRole::Input, None);
            let w = g.add_tensor(
                "w".into(),
                vec![16, ic, 1, 1],
                DType::Int8,
                q.clone(),
                TensorRole::Constant,
                Some(vec![1u8; 16 * ic]),
            );
            let b = g.add_tensor(
                "b".into(),
                vec![16],
                DType::Int32,
                QuantParam::None,
                TensorRole::Constant,
                Some(vec![0u8; 16 * 4]),
            );
            let y = g.add_tensor("y".into(), vec![1, 16, 4, 18], DType::Int8, q.clone(), TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "conv0".into(),
                GraphOp::Conv {
                    stride: [1, 1],
                    pads: [0, 0, 0, 0],
                    group: 1,
                    dilation: [1, 1],
                    act: crate::ir::graph::ActKind::None,
                },
                vec![x, w, b],
                vec![y],
            );
            g.rebuild_use_def();

            let pass = MixedPrecisionPass::new(["*".to_string()], false, 0.25, true);
            let _ = pass.run(&mut g, &target).unwrap();
            let actual_fp16 = g.tensors[y.0].dtype == DType::Fp16;
            assert_eq!(
                actual_fp16, expect_fp16,
                "ic={ic} (fp16_c1={}): expected fp16={expect_fp16}, got {actual_fp16}",
                ic.div_ceil(8)
            );
        }
    }

    #[test]
    fn fp16_conv_rejects_oversized_weight_group_ring() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let q = QuantParam::PerTensor { scale: 0.02, zp: 0 };
        let mut g = Graph::default();
        // 3x3 Conv with ic=1024, oc=16 -> FP16 weight group = 3*3*1024*16*2 = 288 KiB > 192 KiB ring limit.
        let x = g.add_tensor("x".into(), vec![1, 1024, 16, 32], DType::Int8, q.clone(), TensorRole::Input, None);
        let w = g.add_tensor(
            "w".into(),
            vec![16, 1024, 3, 3],
            DType::Int8,
            q.clone(),
            TensorRole::Constant,
            Some(vec![1u8; 16 * 1024 * 9]),
        );
        let b = g.add_tensor(
            "b".into(),
            vec![16],
            DType::Int32,
            QuantParam::None,
            TensorRole::Constant,
            Some(vec![0u8; 16 * 4]),
        );
        let y = g.add_tensor("y".into(), vec![1, 16, 16, 32], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "conv_big_wt".into(),
            GraphOp::Conv {
                stride: [1, 1],
                pads: [1, 1, 1, 1],
                group: 1,
                dilation: [1, 1],
                act: crate::ir::graph::ActKind::Relu,
            },
            vec![x, w, b],
            vec![y],
        );
        g.rebuild_use_def();

        let pass = MixedPrecisionPass::new(["*".to_string()], false, 0.25, true);
        let _ = pass.run(&mut g, &target).unwrap();
        assert_eq!(g.tensors[y.0].dtype, DType::Int8, "oversized 3x3x1024 FP16 Conv must stay INT8");
    }

    #[test]
    fn dynamic_conv1x1_non_unit_scale_mul_stays_int8_while_unit_promotes_fp16() {
        let target = TargetSpec::rv1126b();
        let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
        for (scale_mul, expect_fp16) in [(0.25f32, false), (1.0f32, true)] {
            let mut g = Graph::default();
            let x = g.add_tensor("x".into(), vec![1, 16, 16], DType::Int8, q.clone(), TensorRole::Input, None);
            let w = g.add_tensor("w".into(), vec![1, 16, 16], DType::Int8, q.clone(), TensorRole::Input, None);
            let y = g.add_tensor("y".into(), vec![1, 16, 16], DType::Int8, q.clone(), TensorRole::Output, None);
            g.inputs.extend([x, w]);
            g.outputs.push(y);
            g.add_node(
                "dmm".into(),
                GraphOp::DynamicConv1x1 {
                    in_ch_offset: 0,
                    wt_ch_offset: 0,
                    oc: 16,
                    scale_mul,
                },
                vec![x, w],
                vec![y],
            );
            g.rebuild_use_def();

            let pass = MixedPrecisionPass::new(["*".to_string()], false, 0.25, true);
            let _ = pass.run(&mut g, &target).unwrap();
            let actual_fp16 = g.tensors[y.0].dtype == DType::Fp16;
            assert_eq!(
                actual_fp16, expect_fp16,
                "scale_mul={scale_mul}: expected fp16={expect_fp16}, got {actual_fp16}"
            );
        }
    }

    #[test]
    fn terminal_sigmoid_graph_output_auto_promotes_to_fp16_in_int8_mode() {
        let target = TargetSpec::rv1126b();
        let q_in = QuantParam::PerTensor { scale: 0.1, zp: 0 };
        let q_prob = QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 };
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 80, 20, 20], DType::Int8, q_in.clone(), TensorRole::Input, None);
        let w_cls = g.add_tensor(
            "w_cls".into(),
            vec![80, 1, 1, 1],
            DType::Int8,
            QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 },
            TensorRole::Constant,
            Some(vec![127u8; 80]),
        );
        let b_cls = g.add_tensor(
            "b_cls".into(),
            vec![80],
            DType::Int32,
            QuantParam::None,
            TensorRole::Constant,
            Some(vec![0u8; 80 * 4]),
        );
        let y_cls = g.add_tensor("y_cls".into(), vec![1, 80, 20, 20], DType::Int8, q_prob, TensorRole::Output, None);

        let w_box = g.add_tensor(
            "w_box".into(),
            vec![4, 80, 1, 1],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.02, zp: 0 },
            TensorRole::Constant,
            Some(vec![1u8; 4 * 80]),
        );
        let b_box = g.add_tensor(
            "b_box".into(),
            vec![4],
            DType::Int32,
            QuantParam::None,
            TensorRole::Constant,
            Some(vec![0u8; 4 * 4]),
        );
        let y_box = g.add_tensor("y_box".into(), vec![1, 4, 20, 20], DType::Int8, q_in, TensorRole::Output, None);

        g.inputs.push(x);
        g.outputs.extend([y_cls, y_box]);
        g.add_node(
            "cls_sigmoid".into(),
            GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group: 80,
                dilation: [1, 1],
                act: crate::ir::graph::ActKind::Sigmoid,
            },
            vec![x, w_cls, b_cls],
            vec![y_cls],
        );
        g.add_node(
            "box_head".into(),
            GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group: 1,
                dilation: [1, 1],
                act: crate::ir::graph::ActKind::None,
            },
            vec![x, w_box, b_box],
            vec![y_box],
        );
        g.rebuild_use_def();

        let pass = MixedPrecisionPass::new(Vec::<String>::new(), false, 0.25, false);
        let changed = pass.run(&mut g, &target).unwrap();
        assert!(changed, "terminal Sigmoid graph output must be promoted to FP16");
        assert_eq!(g.tensors[g.outputs[0].0].dtype, DType::Fp16, "cls Sigmoid output must remain FP16");
        assert_eq!(g.tensors[g.outputs[1].0].dtype, DType::Int8, "non-Sigmoid bbox output must remain INT8");
        assert!(
            g.nodes.iter().any(|n| !n.dead && matches!(n.op, GraphOp::DataConvert { dst_dtype: DType::Fp16 })),
            "expected I8->FP16 DataConvert before promoted Sigmoid head"
        );
        assert!(
            !g.nodes.iter().any(|n| !n.dead && matches!(n.op, GraphOp::DataConvert { dst_dtype: DType::Int8 })),
            "terminal FP16 Sigmoid output must not be converted back to INT8"
        );
    }

    #[test]
    fn non_terminal_sigmoid_graph_output_with_consumer_stays_int8() {
        let target = TargetSpec::rv1126b();
        let q_in = QuantParam::PerTensor { scale: 0.1, zp: 0 };
        let q_prob = QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 };
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 80, 20, 20], DType::Int8, q_in, TensorRole::Input, None);
        let w = g.add_tensor(
            "w".into(),
            vec![80, 1, 1, 1],
            DType::Int8,
            QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 },
            TensorRole::Constant,
            Some(vec![127u8; 80]),
        );
        let b = g.add_tensor(
            "b".into(),
            vec![80],
            DType::Int32,
            QuantParam::None,
            TensorRole::Constant,
            Some(vec![0u8; 80 * 4]),
        );
        let y_sig = g.add_tensor("y_sig".into(), vec![1, 80, 20, 20], DType::Int8, q_prob.clone(), TensorRole::Output, None);
        let y_sum = g.add_tensor("y_sum".into(), vec![1, 80, 20, 20], DType::Int8, q_prob, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.extend([y_sig, y_sum]);
        g.add_node(
            "cls_sigmoid".into(),
            GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group: 80,
                dilation: [1, 1],
                act: crate::ir::graph::ActKind::Sigmoid,
            },
            vec![x, w, b],
            vec![y_sig],
        );
        g.add_node("downstream".into(), GraphOp::Add, vec![y_sig, y_sig], vec![y_sum]);
        g.rebuild_use_def();

        let pass = MixedPrecisionPass::new(Vec::<String>::new(), false, 0.25, false);
        let changed = pass.run(&mut g, &target).unwrap();
        assert!(!changed, "Sigmoid output with downstream consumer must not auto-promote in INT8 mode");
        assert_eq!(g.tensors[g.outputs[0].0].dtype, DType::Int8);
    }
}
