// SPDX-License-Identifier: AGPL-3.0-only
//! Shared state (`ImportCtx`) and deduplicated helpers for QDQ ONNX -> `Graph IR` ingestion.

use super::proto;
use super::proto_util::*;
use crate::ir::graph::{DType, Graph, QuantParam, TensorId, TensorRole};
use anyhow::{anyhow, bail, Result};
use std::collections::HashMap;

pub(super) struct ImportCtx<'a> {
    pub og: &'a proto::GraphProto,
    pub inits: HashMap<&'a str, &'a proto::TensorProto>,
    pub prod_by_out: HashMap<&'a str, &'a proto::NodeProto>,
    pub shapes: HashMap<&'a str, Vec<usize>>,
    pub q_by_in: HashMap<&'a str, &'a proto::NodeProto>,
    pub q_in_by_out: HashMap<&'a str, &'a str>,
    pub dq_by_out: HashMap<&'a str, &'a proto::NodeProto>,

    pub graph: Graph,
    pub act_map: HashMap<String, TensorId>,
    pub alias_map: HashMap<String, String>,
    pub orig_fp32_consts: Option<&'a HashMap<String, Vec<f32>>>,
}

impl<'a> ImportCtx<'a> {
    pub fn new_with_fp32(
        og: &'a proto::GraphProto,
        orig_fp32_consts: Option<&'a HashMap<String, Vec<f32>>>,
    ) -> Self {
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
        let mut prod_by_out: HashMap<&'a str, &'a proto::NodeProto> = HashMap::new();
        for n in &og.node {
            if n.op_type() == "QuantizeLinear" {
                q_by_in.insert(n.input[0].as_str(), n);
                q_in_by_out.insert(n.output[0].as_str(), n.input[0].as_str());
            } else if n.op_type() == "DequantizeLinear" {
                dq_by_out.insert(n.output[0].as_str(), n);
            } else {
                for out in &n.output {
                    if !out.is_empty() {
                        prod_by_out.insert(out.as_str(), n);
                    }
                }
            }
        }

        // Propagate known shapes bidirectionally across QuantizeLinear / DequantizeLinear
        // chains so QDQ models without optional `graph.value_info` still preserve graph I/O shapes.
        for _ in 0..2 {
            for n in &og.node {
                if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear")
                    && !n.input.is_empty()
                    && !n.output.is_empty()
                {
                    let inp = n.input[0].as_str();
                    let out = n.output[0].as_str();
                    if let Some(sh) = shapes.get(inp).cloned() {
                        shapes.entry(out).or_insert(sh);
                    } else if let Some(sh) = shapes.get(out).cloned() {
                        shapes.entry(inp).or_insert(sh);
                    }
                }
            }
        }

        Self {
            og,
            inits,
            prod_by_out,
            shapes,
            q_by_in,
            q_in_by_out,
            dq_by_out,
            graph: Graph::default(),
            act_map: HashMap::new(),
            alias_map: HashMap::new(),
            orig_fp32_consts,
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
        if let Some(map) = self.orig_fp32_consts {
            if let Some(fp32) = map.get(dq.input[0].as_str()) {
                self.graph.tensors[tid.0].fp32_const = Some(fp32.clone());
            }
        }
        Ok(tid)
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

    /// Fetch an output activation tensor, falling back to `fallback`'s quant params if the ONNX
    /// shape/view node output was not individually wrapped in Q/DQ.
    pub fn act_out_or(&mut self, raw: &str, fallback: TensorId) -> Result<TensorId> {
        let cname = self.canonical_act(raw);
        if let Some(&tid) = self.act_map.get(&cname) {
            return Ok(tid);
        }
        let q_lookup = if self.q_by_in.contains_key(cname.as_str()) {
            cname.as_str()
        } else {
            raw
        };
        let quant = self
            .qparams_of(q_lookup)
            .ok()
            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
            .unwrap_or_else(|| self.graph.tensors[fallback.0].quant.clone());
        let sh = self
            .shapes
            .get(cname.as_str())
            .or_else(|| self.shapes.get(raw))
            .cloned()
            .unwrap_or_else(|| self.graph.tensors[fallback.0].shape.clone());
        let dtype = self.graph.tensors[fallback.0].dtype;
        let tid = self.graph.add_tensor(
            cname.clone(),
            sh,
            dtype,
            quant,
            TensorRole::Intermediate,
            None,
        );
        self.act_map.insert(cname, tid);
        Ok(tid)
    }

    /// Attach a float32 constant tensor with explicit N-D shape to the Graph IR.
    pub fn add_const_f32_shaped(&mut self, name: String, dims: Vec<usize>, vals: &[f32]) -> TensorId {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.graph.add_tensor(
            name,
            dims,
            DType::Fp32,
            QuantParam::None,
            TensorRole::Constant,
            Some(bytes),
        )
    }

    pub fn has_known_shape(&self, raw: &str) -> bool {
        let cname = self.canonical_act(raw);
        self.shapes.contains_key(cname.as_str()) || self.shapes.contains_key(raw)
    }

    pub fn set_inferred_shape(&mut self, tid: TensorId, raw: &'a str, shape: Vec<usize>) {
        self.graph.tensors[tid.0].shape = shape.clone();
        self.shapes.insert(raw, shape);
    }

    /// Resolve a standard unary node's `(input[0], output[0])` activation pair.
    pub fn unary_io(&mut self, n: &proto::NodeProto) -> Result<(TensorId, TensorId)> {
        let x = self.act_in(&n.input[0])?;
        let y = self.act_out_or(&n.output[0], x)?;
        Ok((x, y))
    }

    /// Resolve a standard binary node's `(input[0], input[1], output[0])` activations.
    pub fn binary_io(&mut self, n: &proto::NodeProto) -> Result<(TensorId, TensorId, TensorId)> {
        let a = self.act_in(&n.input[0])?;
        let b = self.act_in(&n.input[1])?;
        let y = self.act_out_or(&n.output[0], a)?;
        Ok((a, b, y))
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
}
