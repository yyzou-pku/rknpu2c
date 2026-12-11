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
    pub ch_subsample_emit: HashMap<usize, (String, usize)>,
    pub nhwc_reshape_emit: HashMap<usize, (String, usize, usize, usize, usize)>,
    pub mha_split_emit: HashMap<usize, (String, usize, usize, usize, bool)>,
    pub mha_merge_emit: HashMap<usize, (String, usize, usize)>,
    pub yw_attn_emit: HashMap<usize, (String, String, usize, usize, usize, usize, usize)>,
    pub yw_gate_emit: HashMap<usize, (String, String, usize, usize)>,
    pub yw_dfl_emit: HashMap<usize, (String, usize, usize, Vec<f32>, usize, usize)>,
    pub l2norm_emit: HashMap<usize, String>,
    pub stft_emit: HashMap<usize, StftMelDesc>,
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
    pub packed_4d: HashMap<String, (usize, usize, usize)>,
    pub head_spatial: HashMap<String, (usize, usize)>,
    pub multi_head: HashMap<String, (Vec<TensorId>, bool)>,
    pub multi_head_scale: HashMap<String, f32>,
    pub transposed_3d: HashSet<String>,
    pub transposed_3d_cache: HashMap<TensorId, TensorId>,
    pub scalar_const_override: HashMap<String, f32>,
    pub const_tensor_override: HashMap<String, (Vec<f32>, Vec<usize>)>,
    pub qkv_5d: HashMap<String, (TensorId, usize, usize, usize, usize)>,
    pub win_6d: HashMap<String, (usize, usize, usize, usize, bool)>,
    pub win_partition: HashMap<String, (usize, usize, usize, usize)>,
    pub win_qkv_4d: HashMap<String, (usize, usize, usize, usize, usize, usize)>,
    pub win_multi_head: HashMap<String, (usize, usize, usize, usize, usize)>,
    pub batched_tensors: HashMap<String, Vec<TensorId>>,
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
            packed_4d: HashMap::new(),
            head_spatial: HashMap::new(),
            multi_head: HashMap::new(),
            multi_head_scale: HashMap::new(),
            transposed_3d: HashSet::new(),
            transposed_3d_cache: HashMap::new(),
            scalar_const_override: HashMap::new(),
            const_tensor_override: HashMap::new(),
            qkv_5d: HashMap::new(),
            win_6d: HashMap::new(),
            win_partition: HashMap::new(),
            win_qkv_4d: HashMap::new(),
            win_multi_head: HashMap::new(),
            batched_tensors: HashMap::new(),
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
        if let Some(&cached) = self.transposed_3d_cache.get(&x) {
            return cached;
        }
        let xt = self.graph.add_tensor(
            format!("{}_t3d", self.graph.tensors[x.0].name),
            vec![1, c_dim, t_len],
            self.graph.tensors[x.0].dtype,
            self.graph.tensors[x.0].quant.clone(),
            TensorRole::Intermediate,
            None,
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
        self.transposed_3d_cache.insert(x, xt);
        xt
    }
}
