//! Shared state (`ImportCtx`) and deduplicated helpers for QDQ ONNX -> `Graph IR` ingestion.

use super::proto;
use super::proto_util::*;
use crate::ir::graph::{DType, Graph, GraphOp, QuantParam, TensorId, TensorRole};
use anyhow::{anyhow, bail, Result};
use std::collections::{HashMap, HashSet};

pub(super) struct StftMelDesc {
    pub x_raw: String,
    pub rfft_raw: String,
    pub hann_raw: String,
    pub sqrt_out: String,
    pub gemm_idx: usize,
    pub frame_len: usize,
    pub win_steps: usize,
    pub hop_steps: usize,
    pub n_frames: usize,
}

#[derive(Default)]
pub(super) struct PrescanTables {
    pub skip_nodes: HashSet<usize>,
    pub gelu_emit_at: HashMap<usize, String>,
    pub hswish_emit_at: HashMap<usize, String>,
    pub ln_emit_at: HashMap<usize, (String, String, String, f32, Option<f32>)>,
    pub nhwc_reshape_emit: HashMap<usize, (String, usize, usize, usize, usize)>,
    pub mha_split_emit: HashMap<usize, (String, usize, usize, usize, bool)>,
    pub mha_merge_emit: HashMap<usize, (String, usize, usize)>,
    pub yw_dfl_emit: HashMap<usize, (String, usize, usize, Vec<f32>, usize, usize)>,
    pub stft_emit: HashMap<usize, StftMelDesc>,
}

/// Legacy import-time layout/view tracking state (3D lazy-transpose, multi-head splits,
/// 5D QKV / 6D Swin window views, batched unrolling). Isolated here so each field can be
/// progressively migrated to explicit `frontend/passes/` or `transformation/passes/` until
/// `LayoutState` is eliminated completely.
#[derive(Default)]
pub(super) struct LayoutState {
    pub packed_4d: HashMap<String, (usize, usize, usize)>,
    pub head_spatial: HashMap<String, (usize, usize)>,
    pub multi_head: HashMap<String, (Vec<TensorId>, bool)>,
    pub multi_head_scale: HashMap<String, f32>,
    pub transposed_3d: HashSet<String>,
    pub transposed_3d_cache: HashMap<TensorId, TensorId>,
    pub qkv_5d: HashMap<String, (TensorId, usize, usize, usize, usize)>,
    pub win_6d: HashMap<String, (usize, usize, usize, usize, bool)>,
    pub win_partition: HashMap<String, (usize, usize, usize, usize)>,
    pub win_qkv_4d: HashMap<String, (usize, usize, usize, usize, usize, usize)>,
    pub win_multi_head: HashMap<String, (usize, usize, usize, usize, usize)>,
    pub batched_tensors: HashMap<String, Vec<TensorId>>,
}

pub(super) struct ImportCtx<'a> {
    pub og: &'a proto::GraphProto,
    pub inits: HashMap<&'a str, &'a proto::TensorProto>,
    pub shapes: HashMap<&'a str, Vec<usize>>,
    pub q_by_in: HashMap<&'a str, &'a proto::NodeProto>,
    pub q_in_by_out: HashMap<&'a str, &'a str>,
    pub dq_by_out: HashMap<&'a str, &'a proto::NodeProto>,
    pub use_count: HashMap<String, usize>,

    pub graph: Graph,
    pub act_map: HashMap<String, TensorId>,
    pub alias_map: HashMap<String, String>,
    pub layout: LayoutState,
}

impl<'a> ImportCtx<'a> {
    pub fn new(og: &'a proto::GraphProto) -> Self {
        let mut inits: HashMap<&'a str, &'a proto::TensorProto> = HashMap::new();
        let mut shapes: HashMap<&'a str, Vec<usize>> = HashMap::new();
        for init in &og.initializer {
            inits.insert(init.name(), init);
            shapes.insert(init.name(), init.dims.iter().map(|&d| d as usize).collect());
        }
        for vi in og
            .input
            .iter()
            .chain(og.value_info.iter())
            .chain(og.output.iter())
        {
            if let Some(sh) = vi_shape(vi) {
                shapes.insert(vi.name(), sh);
            }
        }

        let mut q_by_in: HashMap<&'a str, &'a proto::NodeProto> = HashMap::new();
        let mut q_in_by_out: HashMap<&'a str, &'a str> = HashMap::new();
        let mut dq_by_out: HashMap<&'a str, &'a proto::NodeProto> = HashMap::new();
        for n in &og.node {
            if n.op_type() == "QuantizeLinear" {
                q_by_in.insert(n.input[0].as_str(), n);
                q_in_by_out.insert(n.output[0].as_str(), n.input[0].as_str());
            } else if n.op_type() == "DequantizeLinear" {
                dq_by_out.insert(n.output[0].as_str(), n);
            }
        }

        Self {
            og,
            inits,
            shapes,
            q_by_in,
            q_in_by_out,
            dq_by_out,
            use_count: HashMap::new(),
            graph: Graph::default(),
            act_map: HashMap::new(),
            alias_map: HashMap::new(),
            layout: LayoutState::default(),
        }
    }

    pub fn canonical_act(&self, name: &str) -> String {
        if let Some(dq) = self.dq_by_out.get(name) {
            if let Some(&q_in) = self.q_in_by_out.get(dq.input[0].as_str()) {
                return q_in.to_string();
            }
        }
        name.to_string()
    }

    pub fn resolve_alias(&self, raw: &str) -> String {
        let mut cur = self.canonical_act(raw);
        while let Some(next) = self.alias_map.get(&cur) {
            cur = next.clone();
        }
        cur
    }

    pub fn qparams_of(&self, name: &str) -> Result<(f32, i32)> {
        if let Some(qn) = self.q_by_in.get(name) {
            let sc = *extract_floats(self.inits[qn.input[1].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty scale for {name}"))?;
            let zp = *extract_ints(self.inits[qn.input[2].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty zp for {name}"))?;
            return Ok((sc, zp));
        }
        if let Some(dq) = self.dq_by_out.get(name) {
            let sc = *extract_floats(self.inits[dq.input[1].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty scale for {name}"))?;
            let zp = *extract_ints(self.inits[dq.input[2].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty zp for {name}"))?;
            return Ok((sc, zp));
        }
        bail!("Missing Q/DQ params for tensor {name}")
    }

    pub fn resolve_const_f32(&self, name: &str) -> Option<Vec<f32>> {
        if let Some(tp) = self.inits.get(name) {
            let v = extract_floats(tp);
            if !v.is_empty() {
                return Some(v);
            }
            let vi = extract_ints(tp);
            if !vi.is_empty() {
                return Some(vi.into_iter().map(|x| x as f32).collect());
            }
        }
        if let Some(dq) = self.dq_by_out.get(name) {
            if let Some(tp) = self.inits.get(dq.input[0].as_str()) {
                let sc = self
                    .inits
                    .get(dq.input[1].as_str())
                    .and_then(|t| extract_floats(t).first().copied())
                    .unwrap_or(1.0);
                let zp = self
                    .inits
                    .get(dq.input[2].as_str())
                    .and_then(|t| extract_ints(t).first().copied())
                    .unwrap_or(0);
                let qs = extract_ints(tp);
                if !qs.is_empty() {
                    return Some(qs.into_iter().map(|q| (q - zp) as f32 * sc).collect());
                }
            }
        }
        None
    }

    pub fn resolve_const_f32_with_shape(&self, name: &str) -> Option<(Vec<f32>, Vec<usize>)> {
        let vals = self.resolve_const_f32(name)?;
        let dims = self
            .inits
            .get(name)
            .map(|tp| tp.dims.iter().map(|&d| d as usize).collect())
            .or_else(|| {
                self.dq_by_out
                    .get(name)
                    .and_then(|dq| self.inits.get(dq.input[0].as_str()))
                    .map(|tp| tp.dims.iter().map(|&d| d as usize).collect())
            })
            .or_else(|| self.shapes.get(name).cloned())
            .unwrap_or_else(|| vec![vals.len()]);
        Some((vals, dims))
    }

    pub fn get_act(&mut self, raw_name: &str, role: TensorRole) -> Result<TensorId> {
        let cname = self.canonical_act(raw_name);
        if let Some(&tid) = self.act_map.get(&cname) {
            return Ok(tid);
        }
        let q_lookup = if self.q_by_in.contains_key(cname.as_str()) {
            cname.as_str()
        } else {
            raw_name
        };
        let (sc, zp) = self.qparams_of(q_lookup)?;
        let sh = self
            .shapes
            .get(cname.as_str())
            .or_else(|| self.shapes.get(raw_name))
            .ok_or_else(|| anyhow!("Missing inferred shape for tensor {cname} (raw={raw_name})"))?
            .clone();
        let tid = self.graph.add_tensor(
            cname.clone(),
            sh,
            DType::Int8,
            QuantParam::PerTensor { scale: sc, zp },
            role,
            None,
        );
        self.act_map.insert(cname, tid);
        Ok(tid)
    }

    pub fn get_quant_const(&mut self, dq_out_name: &str, is_weight: bool) -> Result<TensorId> {
        let dq = self
            .dq_by_out
            .get(dq_out_name)
            .ok_or_else(|| anyhow!("Expected DQ node producing {dq_out_name}"))?;
        let arr = self.inits[dq.input[0].as_str()];
        let mut sc = extract_floats(self.inits[dq.input[1].as_str()]);
        let mut zp = extract_ints(self.inits[dq.input[2].as_str()]);
        let raw = extract_raw_bytes(arr);
        let axis = attr_int(dq, "axis", 0).max(0) as usize;
        let oc = arr.dims.get(axis).copied().unwrap_or(arr.dims[0]) as usize;
        if sc.len() == 1 {
            sc = vec![sc[0]; oc];
        }
        if zp.len() == 1 {
            zp = vec![zp[0]; oc];
        }
        let shape: Vec<usize> = arr.dims.iter().map(|&d| d as usize).collect();
        let dtype = if is_weight { DType::Int8 } else { DType::Int32 };
        let tid = self.graph.add_tensor(
            dq.input[0].clone(),
            shape,
            dtype,
            QuantParam::PerChannel {
                axis,
                scales: sc,
                zps: zp,
            },
            TensorRole::Constant,
            Some(raw),
        );
        Ok(tid)
    }

    /// Lazily transpose a 3D `[1, L, C]` (or `[L, 1, C]`) tensor into NPU-native `[1, C, L]`
    /// and cache the transposed `TensorId` so repeated consumers share a single Transpose node.
    pub fn ensure_transposed_3d(&mut self, x: TensorId, t_len: usize, c_dim: usize) -> TensorId {
        if let Some(&cached) = self.layout.transposed_3d_cache.get(&x) {
            return cached;
        }
        let xt = self.graph.add_intermediate_like(
            format!("{}_t3d", self.graph.tensors[x.0].name),
            x,
            vec![1, c_dim, t_len],
        );
        if self.graph.tensors[x.0].shape.first() != Some(&1) {
            self.graph.tensors[x.0].shape = vec![1, t_len, c_dim];
        }
        self.graph.add_node(
            format!("Transpose_t3d_{}", self.graph.nodes.len()),
            GraphOp::Transpose {
                perm: vec![0, 2, 1],
            },
            vec![x],
            vec![xt],
        );
        self.layout.transposed_3d_cache.insert(x, xt);
        xt
    }

    /// Resolve alias and fetch an input activation tensor.
    pub fn act_in(&mut self, raw: &str) -> Result<TensorId> {
        let name = self.resolve_alias(raw);
        self.get_act(&name, TensorRole::Intermediate)
    }

    /// Fetch an output activation tensor.
    pub fn act_out(&mut self, raw: &str) -> Result<TensorId> {
        self.get_act(raw, TensorRole::Intermediate)
    }

    /// Resolve a standard unary node's `(input[0], output[0])` activation pair.
    pub fn unary_io(&mut self, n: &proto::NodeProto) -> Result<(TensorId, TensorId)> {
        let x = self.act_in(&n.input[0])?;
        let y = self.act_out(&n.output[0])?;
        Ok((x, y))
    }

    /// Resolve a standard binary node's `(input[0], input[1], output[0])` activations.
    pub fn binary_io(&mut self, n: &proto::NodeProto) -> Result<(TensorId, TensorId, TensorId)> {
        let a = self.act_in(&n.input[0])?;
        let b = self.act_in(&n.input[1])?;
        let y = self.act_out(&n.output[0])?;
        Ok((a, b, y))
    }

    /// Look up Q/DQ params for `out_cname`, falling back to `fallback`'s quantization.
    pub fn out_qparam_or(&self, out_cname: &str, fallback: TensorId) -> QuantParam {
        self.qparams_of(out_cname)
            .ok()
            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
            .unwrap_or_else(|| self.graph.tensors[fallback.0].quant.clone())
    }

    /// Check whether `raw` (or its alias target) is tracked in `transposed_3d`.
    pub fn is_transposed_3d(&self, raw: &str) -> bool {
        let cname = self.canonical_act(raw);
        if self.layout.transposed_3d.contains(&cname) {
            return true;
        }
        let resolved = self.resolve_alias(raw);
        self.layout.transposed_3d.contains(&self.canonical_act(&resolved))
    }

    /// If `in_raw` is `transposed_3d`, propagate shape, `transposed_3d`, and `win_partition` to `out_raw`.
    pub fn propagate_t3d(&mut self, in_raw: &str, out_raw: &str, x: TensorId, y: TensorId) -> bool {
        if !self.is_transposed_3d(in_raw) {
            return false;
        }
        let in_cname = self.canonical_act(in_raw);
        let out_cname = self.canonical_act(out_raw);
        self.graph.tensors[y.0].shape = self.graph.tensors[x.0].shape.clone();
        self.layout.transposed_3d.insert(out_cname.clone());
        if let Some(&wp) = self.layout.win_partition.get(&in_cname) {
            self.layout.win_partition.insert(out_cname, wp);
        }
        true
    }

    /// If `raw` is not yet `transposed_3d` and `tid` is 3D `[1, L, C]` or `[L, 1, C]`, lazily transpose it.
    pub fn maybe_transpose_3d(&mut self, raw: &str, tid: TensorId) -> TensorId {
        if self.is_transposed_3d(raw) {
            return tid;
        }
        let sh = self.graph.tensors[tid.0].shape.clone();
        if sh.len() == 3 && (sh[0] == 1 || sh[1] == 1) {
            let t_len = if sh[0] == 1 { sh[1] } else { sh[0] };
            self.ensure_transposed_3d(tid, t_len, sh[2])
        } else {
            tid
        }
    }

    /// Register multi-head outputs and propagate `win_multi_head` from any source canonical name.
    pub fn finish_multi_head(
        &mut self,
        src_cnames: &[&str],
        out_cname: String,
        out_heads: Vec<TensorId>,
        is_t: bool,
    ) {
        if let Some(&wm) = src_cnames
            .iter()
            .find_map(|&s| self.layout.win_multi_head.get(s))
        {
            self.layout.win_multi_head.insert(out_cname.clone(), wm);
        }
        self.layout.multi_head.insert(out_cname, (out_heads, is_t));
    }

    /// Fetch Conv/ConvTranspose bias tensor from `n.input[2]`, or synthesize an all-zero INT32 bias.
    pub fn get_conv_bias(
        &mut self,
        n: &proto::NodeProto,
        node_name: &str,
        x: TensorId,
        w: TensorId,
        oc: usize,
    ) -> Result<TensorId> {
        if n.input.len() > 2 && self.dq_by_out.contains_key(n.input[2].as_str()) {
            return self.get_quant_const(&n.input[2], false);
        }
        let in_sc = self.graph.tensor_scale(x);
        let w_scales = match &self.graph.tensors[w.0].quant {
            QuantParam::PerChannel { scales, .. } => scales.clone(),
            _ => vec![1.0; oc],
        };
        Ok(self.graph.add_zero_bias(format!("{node_name}_zero_b"), in_sc, &w_scales))
    }

    /// If `n.input[0]` is a batched tensor list, emit `op` per batch element and return `Ok(true)`.
    pub fn try_emit_batched_unary(
        &mut self,
        n: &proto::NodeProto,
        node_name: &str,
        op: GraphOp,
        shape_fn: impl Fn(&[usize]) -> Vec<usize>,
    ) -> Result<bool> {
        let in0_cname = self.canonical_act(&n.input[0]);
        let Some(in_batch) = self.layout.batched_tensors.get(&in0_cname).cloned() else {
            return Ok(false);
        };
        let out_cname = self.canonical_act(&n.output[0]);
        let out_q = self.out_qparam_or(&out_cname, in_batch[0]);
        let dtype = self.graph.tensors[in_batch[0].0].dtype;
        let mut out_batch = Vec::with_capacity(in_batch.len());
        for (bi, x_b) in in_batch.into_iter().enumerate() {
            let y_sh = shape_fn(&self.graph.tensors[x_b.0].shape);
            let y_b = self.graph.add_intermediate(
                format!("{out_cname}_b{bi}"),
                y_sh,
                dtype,
                out_q.clone(),
            );
            self.graph.add_node(
                format!("{node_name}_b{bi}"),
                op.clone(),
                vec![x_b],
                vec![y_b],
            );
            out_batch.push(y_b);
        }
        self.layout.batched_tensors.insert(out_cname, out_batch);
        Ok(true)
    }
}
