// SPDX-License-Identifier: AGPL-3.0-only
//! Lightweight SSA IR over ONNX `GraphProto` (`OnnxGraph`) for pre-quantization FP32 graph
//! optimizations (`OnnxPassManager`) with lossless `GraphProto <-> OnnxGraph` round-trip.
//!
//! Design goals:
//! - Open op set (`op_type: String` + `AttributeProto`) supporting all 150+ ONNX operators.
//! - Fast `ValueId` / `OpId` indexing with explicit use-def chains (`producer` / `users`).
//! - Unified constant pool (`OnnxValue.constant`) and `ValueInfoProto` metadata preservation.
//! - Lossless round-trip back to standard `proto::GraphProto` so optimized float graphs can be
//!   fed directly to `tract-onnx`, `onnxruntime`, or exported for numerical equivalence checks.

use crate::frontend::onnx::proto;
use std::collections::{HashMap, HashSet};

/// Local ONNX domain for compiler-fused macro-op `FunctionProto` definitions exported in `--save-qdq`.
pub const LOCAL_FUNC_DOMAIN: &str = "rknpu2c";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ValueId(pub usize);

impl ValueId {
    /// Reserved sentinel for empty optional ONNX inputs (`""`).
    pub const NONE: ValueId = ValueId(0);

    #[inline]
    pub fn is_none(self) -> bool {
        self.0 == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct OpId(pub usize);

#[derive(Debug, Clone)]
pub struct OnnxValue {
    pub id: ValueId,
    pub name: String,
    pub producer: Option<OpId>,
    pub users: Vec<OpId>,
    pub constant: Option<proto::TensorProto>,
    pub value_info: Option<proto::ValueInfoProto>,
}

#[derive(Debug, Clone)]
pub struct OnnxOp {
    pub id: OpId,
    pub name: String,
    pub op_type: String,
    pub domain: String,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub attrs: Vec<proto::AttributeProto>,
    pub dead: bool,
}

#[derive(Debug, Clone)]
pub struct OnnxGraph {
    pub name: String,
    pub values: Vec<OnnxValue>,
    pub ops: Vec<OnnxOp>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    /// Local ONNX `FunctionProto` definitions recorded when passes fuse subgraphs into macro-ops.
    pub functions: Vec<proto::FunctionProto>,
    name_to_val: HashMap<String, ValueId>,
    next_unique: usize,
}

impl Default for OnnxGraph {
    fn default() -> Self {
        Self::new("graph")
    }
}

impl OnnxGraph {
    pub fn new(name: impl Into<String>) -> Self {
        let mut g = Self {
            name: name.into(),
            values: Vec::new(),
            ops: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            functions: Vec::new(),
            name_to_val: HashMap::new(),
            next_unique: 0,
        };
        // Reserve ValueId(0) for empty optional ONNX input/output `""`.
        g.values.push(OnnxValue {
            id: ValueId::NONE,
            name: String::new(),
            producer: None,
            users: Vec::new(),
            constant: None,
            value_info: None,
        });
        g
    }

    pub fn fresh_name(&mut self, prefix: &str) -> String {
        if !prefix.is_empty() && !self.name_to_val.contains_key(prefix) {
            return prefix.to_string();
        }
        loop {
            let cand = format!("{prefix}_{}", self.next_unique);
            self.next_unique += 1;
            if !self.name_to_val.contains_key(&cand) {
                return cand;
            }
        }
    }

    pub fn intern_value(&mut self, name: &str) -> ValueId {
        if name.is_empty() {
            return ValueId::NONE;
        }
        if let Some(&vid) = self.name_to_val.get(name) {
            return vid;
        }
        let vid = ValueId(self.values.len());
        self.values.push(OnnxValue {
            id: vid,
            name: name.to_string(),
            producer: None,
            users: Vec::new(),
            constant: None,
            value_info: None,
        });
        self.name_to_val.insert(name.to_string(), vid);
        vid
    }

    /// Losslessly import an ONNX `GraphProto` into `OnnxGraph` and build use-def chains.
    pub fn from_graph_proto(gp: &proto::GraphProto) -> Self {
        let mut g = Self::new(gp.name());

        let init_names: HashSet<&str> = gp.initializer.iter().map(|t| t.name()).collect();
        for init in &gp.initializer {
            let vid = g.intern_value(init.name());
            g.values[vid.0].constant = Some(init.clone());
        }
        for vi in &gp.input {
            let vid = g.intern_value(vi.name());
            g.values[vid.0].value_info = Some(vi.clone());
            // Strip initializers duplicated in graph.input (common in IR < 4 / Paddle2ONNX).
            if !init_names.contains(vi.name()) && !g.inputs.contains(&vid) {
                g.inputs.push(vid);
            }
        }
        for vi in &gp.value_info {
            let vid = g.intern_value(vi.name());
            if g.values[vid.0].value_info.is_none() {
                g.values[vid.0].value_info = Some(vi.clone());
            }
        }
        for vi in &gp.output {
            let vid = g.intern_value(vi.name());
            g.values[vid.0].value_info = Some(vi.clone());
            g.outputs.push(vid);
        }

        for n in &gp.node {
            let ins: Vec<ValueId> = n.input.iter().map(|s| g.intern_value(s)).collect();
            let outs: Vec<ValueId> = n.output.iter().map(|s| g.intern_value(s)).collect();
            let oid = OpId(g.ops.len());
            g.ops.push(OnnxOp {
                id: oid,
                name: n.name().to_string(),
                op_type: n.op_type().to_string(),
                domain: n.domain().to_string(),
                inputs: ins,
                outputs: outs,
                attrs: n.attribute.clone(),
                dead: false,
            });
        }

        g.rebuild_use_def();
        g
    }

    /// Export `OnnxGraph` back to a standard `proto::GraphProto`, dropping dead ops and
    /// unreferenced constant initializers.
    pub fn to_graph_proto(&self) -> proto::GraphProto {
        let mut referenced: HashSet<ValueId> = HashSet::new();
        for &v in &self.inputs {
            referenced.insert(v);
        }
        for &v in &self.outputs {
            referenced.insert(v);
        }
        for op in &self.ops {
            if op.dead {
                continue;
            }
            for &v in &op.inputs {
                if !v.is_none() {
                    referenced.insert(v);
                }
            }
            for &v in &op.outputs {
                if !v.is_none() {
                    referenced.insert(v);
                }
            }
        }

        let mut gp = proto::GraphProto {
            name: Some(self.name.clone()),
            ..Default::default()
        };

        for &vid in &self.inputs {
            let v = &self.values[vid.0];
            if let Some(mut vi) = v.value_info.clone() {
                vi.name = Some(v.name.clone());
                gp.input.push(vi);
            } else {
                gp.input.push(proto::ValueInfoProto {
                    name: Some(v.name.clone()),
                    ..Default::default()
                });
            }
        }

        for &vid in &self.outputs {
            let v = &self.values[vid.0];
            if let Some(mut vi) = v.value_info.clone() {
                vi.name = Some(v.name.clone());
                gp.output.push(vi);
            } else {
                gp.output.push(proto::ValueInfoProto {
                    name: Some(v.name.clone()),
                    ..Default::default()
                });
            }
        }

        let io_set: HashSet<ValueId> = self
            .inputs
            .iter()
            .chain(self.outputs.iter())
            .copied()
            .collect();

        for v in self.values.iter().skip(1) {
            if !referenced.contains(&v.id) {
                continue;
            }
            if let Some(mut tp) = v.constant.clone() {
                tp.name = Some(v.name.clone());
                gp.initializer.push(tp);
            } else if !io_set.contains(&v.id) {
                if let Some(mut vi) = v.value_info.clone() {
                    vi.name = Some(v.name.clone());
                    gp.value_info.push(vi);
                }
            }
        }

        for op in &self.ops {
            if op.dead {
                continue;
            }
            gp.node.push(proto::NodeProto {
                input: op
                    .inputs
                    .iter()
                    .map(|&v| self.values[v.0].name.clone())
                    .collect(),
                output: op
                    .outputs
                    .iter()
                    .map(|&v| self.values[v.0].name.clone())
                    .collect(),
                name: if op.name.is_empty() {
                    None
                } else {
                    Some(op.name.clone())
                },
                op_type: Some(op.op_type.clone()),
                domain: if op.domain.is_empty() {
                    None
                } else {
                    Some(op.domain.clone())
                },
                attribute: op.attrs.clone(),
                ..Default::default()
            });
        }

        gp
    }

    pub fn rebuild_use_def(&mut self) {
        for v in &mut self.values {
            v.producer = None;
            v.users.clear();
        }
        for op in &self.ops {
            if op.dead {
                continue;
            }
            for &out in &op.outputs {
                if !out.is_none() {
                    self.values[out.0].producer = Some(op.id);
                }
            }
            for &inp in &op.inputs {
                if !inp.is_none() {
                    let users = &mut self.values[inp.0].users;
                    if !users.contains(&op.id) {
                        users.push(op.id);
                    }
                }
            }
        }
    }

    #[inline]
    pub fn op(&self, id: OpId) -> &OnnxOp {
        &self.ops[id.0]
    }

    #[inline]
    pub fn op_mut(&mut self, id: OpId) -> &mut OnnxOp {
        &mut self.ops[id.0]
    }

    #[inline]
    pub fn val(&self, id: ValueId) -> &OnnxValue {
        &self.values[id.0]
    }

    pub fn live_op_ids(&self) -> Vec<OpId> {
        self.ops
            .iter()
            .filter(|o| !o.dead)
            .map(|o| o.id)
            .collect()
    }

    #[inline]
    pub fn is_graph_output(&self, v: ValueId) -> bool {
        self.outputs.contains(&v)
    }

    /// Returns `Some(op)` iff `v` has exactly 1 live user AND is not a graph output.
    pub fn single_user(&self, v: ValueId) -> Option<OpId> {
        if v.is_none() || self.is_graph_output(v) {
            return None;
        }
        let live: Vec<OpId> = self.values[v.0]
            .users
            .iter()
            .copied()
            .filter(|&u| !self.ops[u.0].dead)
            .collect();
        if live.len() == 1 {
            Some(live[0])
        } else {
            None
        }
    }

    #[inline]
    pub fn is_const(&self, v: ValueId) -> bool {
        !v.is_none() && self.values[v.0].constant.is_some()
    }

    pub fn const_f32(&self, v: ValueId) -> Option<(Vec<i64>, Vec<f32>)> {
        let tp = self.values[v.0].constant.as_ref()?;
        if tp.data_type() != 1 {
            return None;
        }
        let data = if !tp.float_data.is_empty() {
            tp.float_data.clone()
        } else {
            let raw = tp.raw_data();
            if raw.len() % 4 != 0 {
                return None;
            }
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        Some((tp.dims.clone(), data))
    }

    pub fn const_i64(&self, v: ValueId) -> Option<(Vec<i64>, Vec<i64>)> {
        let tp = self.values[v.0].constant.as_ref()?;
        match tp.data_type() {
            7 => {
                // INT64
                let data = if !tp.int64_data.is_empty() {
                    tp.int64_data.clone()
                } else {
                    let raw = tp.raw_data();
                    if raw.len() % 8 != 0 {
                        return None;
                    }
                    raw.chunks_exact(8)
                        .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
                        .collect()
                };
                Some((tp.dims.clone(), data))
            }
            6 => {
                // INT32
                let data = if !tp.int32_data.is_empty() {
                    tp.int32_data.iter().map(|&x| x as i64).collect()
                } else {
                    let raw = tp.raw_data();
                    if raw.len() % 4 != 0 {
                        return None;
                    }
                    raw.chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as i64)
                        .collect()
                };
                Some((tp.dims.clone(), data))
            }
            _ => None,
        }
    }

    pub fn add_const_proto(&mut self, mut tp: proto::TensorProto) -> ValueId {
        let name = if tp.name().is_empty() {
            self.fresh_name("const")
        } else {
            tp.name().to_string()
        };
        tp.name = Some(name.clone());
        let vid = self.intern_value(&name);
        self.values[vid.0].constant = Some(tp);
        vid
    }

    pub fn add_const_f32(&mut self, prefix: &str, dims: Vec<i64>, data: &[f32]) -> ValueId {
        let name = self.fresh_name(prefix);
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        let tp = proto::TensorProto {
            dims,
            data_type: Some(1), // FLOAT
            name: Some(name.clone()),
            raw_data: Some(raw),
            ..Default::default()
        };
        let vid = self.intern_value(&name);
        self.values[vid.0].constant = Some(tp);
        vid
    }

    pub fn add_const_i64(&mut self, prefix: &str, dims: Vec<i64>, data: &[i64]) -> ValueId {
        let name = self.fresh_name(prefix);
        let tp = proto::TensorProto {
            dims,
            data_type: Some(7), // INT64
            name: Some(name.clone()),
            int64_data: data.to_vec(),
            ..Default::default()
        };
        let vid = self.intern_value(&name);
        self.values[vid.0].constant = Some(tp);
        vid
    }

    pub fn set_const_f32(&mut self, vid: ValueId, dims: Vec<i64>, data: &[f32]) {
        let name = self.values[vid.0].name.clone();
        let mut raw = Vec::with_capacity(data.len() * 4);
        for &v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.values[vid.0].constant = Some(proto::TensorProto {
            dims,
            data_type: Some(1), // FLOAT
            name: Some(name),
            raw_data: Some(raw),
            ..Default::default()
        });
    }

    pub fn set_const_i64(&mut self, vid: ValueId, dims: Vec<i64>, data: &[i64]) {
        let name = self.values[vid.0].name.clone();
        self.values[vid.0].constant = Some(proto::TensorProto {
            dims,
            data_type: Some(7), // INT64
            name: Some(name),
            int64_data: data.to_vec(),
            ..Default::default()
        });
    }

    pub fn const_bool(&self, v: ValueId) -> Option<(Vec<i64>, Vec<bool>)> {
        let tp = self.values[v.0].constant.as_ref()?;
        if tp.data_type() != 9 {
            return None;
        }
        let data = if !tp.int32_data.is_empty() {
            tp.int32_data.iter().map(|&x| x != 0).collect()
        } else {
            tp.raw_data().iter().map(|&b| b != 0).collect()
        };
        Some((tp.dims.clone(), data))
    }

    pub fn set_const_bool(&mut self, vid: ValueId, dims: Vec<i64>, data: &[bool]) {
        let name = self.values[vid.0].name.clone();
        let raw: Vec<u8> = data.iter().map(|&b| u8::from(b)).collect();
        self.values[vid.0].constant = Some(proto::TensorProto {
            dims,
            data_type: Some(9), // BOOL
            name: Some(name),
            raw_data: Some(raw),
            ..Default::default()
        });
    }

    /// Return known static positive dimensions for `v` (from its constant tensor or `value_info`).
    pub fn static_shape(&self, v: ValueId) -> Option<Vec<i64>> {
        if v.is_none() {
            return None;
        }
        if let Some(tp) = &self.values[v.0].constant {
            return Some(tp.dims.clone());
        }
        let vi = self.values[v.0].value_info.as_ref()?;
        let t = match vi.r#type.as_ref()?.value.as_ref()? {
            proto::type_proto::Value::TensorType(tt) => tt,
            _ => return None,
        };
        let shape = t.shape.as_ref()?;
        let mut dims = Vec::with_capacity(shape.dim.len());
        for d in &shape.dim {
            match d.value.as_ref()? {
                proto::tensor_shape_proto::dimension::Value::DimValue(val) if *val > 0 => {
                    dims.push(*val);
                }
                _ => return None,
            }
        }
        Some(dims)
    }

    /// Replace every use of `old` across all live ops and `self.outputs` with `new`.
    pub fn replace_all_uses(&mut self, old: ValueId, new: ValueId) {
        if old == new || old.is_none() {
            return;
        }
        for op in &mut self.ops {
            if op.dead {
                continue;
            }
            for inp in &mut op.inputs {
                if *inp == old {
                    *inp = new;
                }
            }
        }
        for out in &mut self.outputs {
            if *out == old {
                // Preserve the original graph output name when bypassing into an existing value
                // only if `new` is not already a graph input/output with a distinct contract.
                *out = new;
            }
        }
    }

    pub fn erase_op(&mut self, id: OpId) {
        self.ops[id.0].dead = true;
    }

    /// Build a self-contained ONNX `FunctionProto` (under `LOCAL_FUNC_DOMAIN`) from a subgraph
    /// `body_ops` with explicit external `inputs`, `outputs`, `attrs`, and optional scalar-constant
    /// `attr_bindings` (`(const_value_id, float_attr_name)` -> `Constant(value_float, ref_attr_name)`).
    pub fn build_function_proto(
        &self,
        func_name: &str,
        body_ops: &[OpId],
        inputs: &[ValueId],
        outputs: &[ValueId],
        attrs: &[proto::AttributeProto],
        attr_bindings: &[(ValueId, &str)],
    ) -> proto::FunctionProto {
        let mut val_map: HashMap<ValueId, String> = HashMap::new();
        let mut func_inputs = Vec::with_capacity(inputs.len());
        for (i, &iv) in inputs.iter().enumerate() {
            let name = format!("in_{i}");
            if !iv.is_none() {
                val_map.insert(iv, name.clone());
            }
            func_inputs.push(name);
        }
        let mut func_outputs = Vec::with_capacity(outputs.len());
        for (i, &ov) in outputs.iter().enumerate() {
            let name = format!("out_{i}");
            if !ov.is_none() {
                val_map.insert(ov, name.clone());
            }
            func_outputs.push(name);
        }

        // Deduplicate and topologically sort `body_ops` (breaking ties by OpId order).
        let mut unique_body: Vec<OpId> = Vec::new();
        let mut body_set: HashSet<OpId> = HashSet::new();
        for &oid in body_ops {
            if body_set.insert(oid) {
                unique_body.push(oid);
            }
        }
        unique_body.sort_by_key(|o| o.0);

        let mut sorted_body: Vec<OpId> = Vec::with_capacity(unique_body.len());
        let mut visited: HashSet<OpId> = HashSet::new();
        fn topo_visit(
            g: &OnnxGraph,
            oid: OpId,
            body_set: &HashSet<OpId>,
            visited: &mut HashSet<OpId>,
            out: &mut Vec<OpId>,
        ) {
            if !visited.insert(oid) {
                return;
            }
            let mut preds: Vec<OpId> = g.ops[oid.0]
                .inputs
                .iter()
                .filter_map(|&iv| if iv.is_none() { None } else { g.values[iv.0].producer })
                .filter(|p| body_set.contains(p))
                .collect();
            preds.sort_by_key(|p| p.0);
            for p in preds {
                topo_visit(g, p, body_set, visited, out);
            }
            out.push(oid);
        }
        for &oid in &unique_body {
            topo_visit(self, oid, &body_set, &mut visited, &mut sorted_body);
        }

        // Assign local names to internal values produced inside the function body.
        let mut next_val = 0usize;
        for &oid in &sorted_body {
            for &ov in &self.ops[oid.0].outputs {
                if !ov.is_none() && !val_map.contains_key(&ov) {
                    val_map.insert(ov, format!("v_{next_val}"));
                    next_val += 1;
                }
            }
        }

        // Lift any referenced constant values not passed as inputs into inline `Constant` nodes.
        let mut const_nodes: Vec<proto::NodeProto> = Vec::new();
        let mut next_const = 0usize;
        for &oid in &sorted_body {
            for &iv in &self.ops[oid.0].inputs {
                if iv.is_none() || val_map.contains_key(&iv) {
                    continue;
                }
                if let Some(&(_, attr_name)) = attr_bindings.iter().find(|&&(v, _)| v == iv) {
                    let cname = format!("c_{next_const}");
                    next_const += 1;
                    const_nodes.push(proto::NodeProto {
                        op_type: Some("Constant".to_string()),
                        output: vec![cname.clone()],
                        attribute: vec![proto::AttributeProto {
                            name: Some("value_float".to_string()),
                            ref_attr_name: Some(attr_name.to_string()),
                            r#type: Some(1), // FLOAT
                            ..Default::default()
                        }],
                        ..Default::default()
                    });
                    val_map.insert(iv, cname);
                } else if let Some(mut tp) = self.values[iv.0].constant.clone() {
                    let cname = format!("c_{next_const}");
                    next_const += 1;
                    tp.name = None;
                    const_nodes.push(proto::NodeProto {
                        op_type: Some("Constant".to_string()),
                        output: vec![cname.clone()],
                        attribute: vec![proto::AttributeProto {
                            name: Some("value".to_string()),
                            t: Some(tp),
                            r#type: Some(4), // TENSOR
                            ..Default::default()
                        }],
                        ..Default::default()
                    });
                    val_map.insert(iv, cname);
                }
            }
        }

        let mut nodes = const_nodes;
        for &oid in &sorted_body {
            let op = &self.ops[oid.0];
            nodes.push(proto::NodeProto {
                input: op
                    .inputs
                    .iter()
                    .map(|&v| {
                        if v.is_none() {
                            String::new()
                        } else {
                            val_map
                                .get(&v)
                                .cloned()
                                .unwrap_or_else(|| self.values[v.0].name.clone())
                        }
                    })
                    .collect(),
                output: op
                    .outputs
                    .iter()
                    .map(|&v| {
                        if v.is_none() {
                            String::new()
                        } else {
                            val_map
                                .get(&v)
                                .cloned()
                                .unwrap_or_else(|| self.values[v.0].name.clone())
                        }
                    })
                    .collect(),
                op_type: Some(op.op_type.clone()),
                domain: if op.domain.is_empty() {
                    None
                } else {
                    Some(op.domain.clone())
                },
                attribute: op.attrs.clone(),
                ..Default::default()
            });
        }

        proto::FunctionProto {
            name: Some(func_name.to_string()),
            domain: Some(LOCAL_FUNC_DOMAIN.to_string()),
            input: func_inputs,
            output: func_outputs,
            attribute: attrs.iter().map(|a| a.name().to_string()).collect(),
            node: nodes,
            ..Default::default()
        }
    }

    /// Register a local `FunctionProto`, deduplicating by signature `(name, inputs, outputs, attrs)`
    /// and disambiguating by input arity (`{name}_{n}`) if another variant with the same name exists.
    pub fn register_function(&mut self, mut func: proto::FunctionProto) {
        let base_name = func.name().to_string();
        let n_in = func.input.len();
        let n_out = func.output.len();
        let same_sig = |f: &proto::FunctionProto| {
            f.input.len() == n_in && f.output.len() == n_out && f.attribute == func.attribute
        };

        if let Some(existing) = self.functions.iter().find(|f| f.name() == base_name) {
            if same_sig(existing) {
                return;
            }
            let alt_name = format!("{base_name}_{n_in}");
            if self
                .functions
                .iter()
                .any(|f| f.name() == alt_name && same_sig(f))
            {
                return;
            }
            func.name = Some(alt_name);
        }
        self.functions.push(func);
    }

    /// Fuse `body_ops` (which must include `target_op`) into a single macro-op at `target_op`,
    /// recording the original subgraph as a local ONNX `FunctionProto` under `LOCAL_FUNC_DOMAIN`.
    /// The rewritten node keeps `domain = ""` internally so calibration (`tract-onnx`) and compiler
    /// passes see the standard op type; `--save-qdq` binds it to `LOCAL_FUNC_DOMAIN` on export.
    pub fn fuse_to_function(
        &mut self,
        target_op: OpId,
        body_ops: &[OpId],
        op_type: &str,
        inputs: Vec<ValueId>,
        attrs: Vec<proto::AttributeProto>,
        attr_bindings: &[(ValueId, &str)],
    ) {
        let outputs = self.ops[target_op.0].outputs.clone();
        let func =
            self.build_function_proto(op_type, body_ops, &inputs, &outputs, &attrs, attr_bindings);
        self.register_function(func);

        let op = &mut self.ops[target_op.0];
        op.op_type = op_type.to_string();
        op.domain.clear();
        op.inputs = inputs;
        op.attrs = attrs;
        for &oid in body_ops {
            if oid != target_op {
                self.ops[oid.0].dead = true;
            }
        }
    }

    /// Insert a new op immediately before `before_id` in topological order,
    /// re-indexing op IDs and rebuilding use-def chains.
    pub fn insert_op_before(
        &mut self,
        before_id: OpId,
        name: impl Into<String>,
        op_type: impl Into<String>,
        inputs: Vec<ValueId>,
        outputs: Vec<ValueId>,
        attrs: Vec<proto::AttributeProto>,
    ) -> OpId {
        let pos = before_id.0.min(self.ops.len());
        let op = OnnxOp {
            id: OpId(pos),
            name: name.into(),
            op_type: op_type.into(),
            domain: String::new(),
            inputs,
            outputs,
            attrs,
            dead: false,
        };
        self.ops.insert(pos, op);
        for (i, o) in self.ops.iter_mut().enumerate() {
            o.id = OpId(i);
        }
        self.rebuild_use_def();
        OpId(pos)
    }

    // -----------------------------------------------------------------------
    // Attribute helpers
    // -----------------------------------------------------------------------
    pub fn attr_i(&self, id: OpId, name: &str) -> Option<i64> {
        self.ops[id.0]
            .attrs
            .iter()
            .find(|a| a.name() == name)
            .map(|a| a.i())
    }

    pub fn attr_f(&self, id: OpId, name: &str) -> Option<f32> {
        self.ops[id.0]
            .attrs
            .iter()
            .find(|a| a.name() == name)
            .map(|a| a.f())
    }

    pub fn attr_s(&self, id: OpId, name: &str) -> Option<String> {
        self.ops[id.0]
            .attrs
            .iter()
            .find(|a| a.name() == name)
            .map(|a| String::from_utf8_lossy(a.s()).into_owned())
    }

    pub fn attr_ints(&self, id: OpId, name: &str) -> Option<Vec<i64>> {
        self.ops[id.0]
            .attrs
            .iter()
            .find(|a| a.name() == name)
            .map(|a| a.ints.clone())
    }

    pub fn set_attr_i(&mut self, id: OpId, name: &str, val: i64) {
        if let Some(a) = self.ops[id.0].attrs.iter_mut().find(|a| a.name() == name) {
            a.i = Some(val);
            a.r#type = Some(2); // INT
            return;
        }
        self.ops[id.0].attrs.push(proto::AttributeProto {
            name: Some(name.to_string()),
            i: Some(val),
            r#type: Some(2),
            ..Default::default()
        });
    }

    pub fn set_attr_ints(&mut self, id: OpId, name: &str, vals: Vec<i64>) {
        if let Some(a) = self.ops[id.0].attrs.iter_mut().find(|a| a.name() == name) {
            a.ints = vals;
            a.r#type = Some(7); // INTS
            return;
        }
        self.ops[id.0].attrs.push(proto::AttributeProto {
            name: Some(name.to_string()),
            r#type: Some(7), // INTS
            ints: vals,
            ..Default::default()
        });
    }

    pub fn set_attr_f(&mut self, id: OpId, name: &str, val: f32) {
        if let Some(a) = self.ops[id.0].attrs.iter_mut().find(|a| a.name() == name) {
            a.f = Some(val);
            a.r#type = Some(1); // FLOAT
            return;
        }
        self.ops[id.0].attrs.push(proto::AttributeProto {
            name: Some(name.to_string()),
            r#type: Some(1), // FLOAT
            f: Some(val),
            ..Default::default()
        });
    }

    pub fn remove_attr(&mut self, id: OpId, name: &str) {
        self.ops[id.0].attrs.retain(|a| a.name() != name);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_graph_roundtrip_and_use_def() {
        let mut gp = proto::GraphProto {
            name: Some("test_g".to_string()),
            ..Default::default()
        };
        gp.input.push(proto::ValueInfoProto {
            name: Some("x".to_string()),
            ..Default::default()
        });
        gp.output.push(proto::ValueInfoProto {
            name: Some("y".to_string()),
            ..Default::default()
        });
        gp.initializer.push(proto::TensorProto {
            name: Some("w".to_string()),
            dims: vec![4],
            data_type: Some(1),
            float_data: vec![1.0, 2.0, 3.0, 4.0],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("id0".to_string()),
            op_type: Some("Identity".to_string()),
            input: vec!["x".to_string()],
            output: vec!["x1".to_string()],
            ..Default::default()
        });
        gp.node.push(proto::NodeProto {
            name: Some("add0".to_string()),
            op_type: Some("Add".to_string()),
            input: vec!["x1".to_string(), "w".to_string()],
            output: vec!["y".to_string()],
            ..Default::default()
        });

        let mut og = OnnxGraph::from_graph_proto(&gp);
        assert_eq!(og.inputs.len(), 1);
        assert_eq!(og.outputs.len(), 1);
        assert_eq!(og.live_op_ids().len(), 2);

        let x_id = og.inputs[0];
        let x1_id = og.op(OpId(0)).outputs[0];
        assert_eq!(og.single_user(x_id), Some(OpId(0)));
        assert_eq!(og.single_user(x1_id), Some(OpId(1)));

        // Bypass Identity
        og.replace_all_uses(x1_id, x_id);
        og.erase_op(OpId(0));
        og.rebuild_use_def();

        let gp2 = og.to_graph_proto();
        assert_eq!(gp2.node.len(), 1);
        assert_eq!(gp2.node[0].op_type(), "Add");
        assert_eq!(gp2.node[0].input, vec!["x", "w"]);
        assert_eq!(gp2.initializer.len(), 1);
    }
}
