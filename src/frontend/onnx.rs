//! Pure Rust QDQ ONNX loader using `prost`-generated protobuf types.

use crate::frontend::quantize::{quantize_float_onnx, CalibMethod};
use crate::ir::graph::{ActKind, DType, Graph, GraphOp, QuantParam, TensorId, TensorRole};
use anyhow::{anyhow, bail, Context, Result};
use prost::Message;
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub mod proto {
    include!(concat!(env!("OUT_DIR"), "/onnx.rs"));
}

fn decode_model(path: &Path) -> Result<proto::ModelProto> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    proto::ModelProto::decode(bytes.as_slice())
        .with_context(|| format!("Failed to decode ONNX protobuf {}", path.display()))
}

fn is_qdq_model(model: &proto::ModelProto) -> bool {
    model.graph.as_ref().map_or(false, |g| {
        g.node
            .iter()
            .any(|n| matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear"))
    })
}

fn extract_floats(t: &proto::TensorProto) -> Vec<f32> {
    if !t.float_data.is_empty() {
        return t.float_data.clone();
    }
    let raw = t.raw_data();
    if !raw.is_empty() {
        return raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
    }
    Vec::new()
}

fn extract_ints(t: &proto::TensorProto) -> Vec<i32> {
    if !t.int32_data.is_empty() {
        return t.int32_data.clone();
    }
    if !t.int64_data.is_empty() {
        return t.int64_data.iter().map(|&v| v as i32).collect();
    }
    let raw = t.raw_data();
    if !raw.is_empty() {
        match t.data_type() {
            3 => return raw.iter().map(|&b| (b as i8) as i32).collect(), // INT8
            2 => return raw.iter().map(|&b| b as i32).collect(),         // UINT8
            6 => {
                return raw
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect()
            }
            7 => {
                return raw
                    .chunks_exact(8)
                    .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) as i32)
                    .collect()
            }
            _ => {}
        }
    }
    Vec::new()
}

fn extract_raw_bytes(t: &proto::TensorProto) -> Vec<u8> {
    let raw = t.raw_data();
    if !raw.is_empty() {
        return raw.to_vec();
    }
    if !t.int32_data.is_empty() {
        if t.data_type() == 3 || t.data_type() == 2 {
            return t.int32_data.iter().map(|&v| (v & 0xff) as u8).collect();
        }
        let mut out = Vec::with_capacity(t.int32_data.len() * 4);
        for &v in &t.int32_data {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return out;
    }
    Vec::new()
}

fn attr_int(n: &proto::NodeProto, name: &str, def: i64) -> i64 {
    n.attribute
        .iter()
        .find(|a| a.name() == name)
        .map_or(def, |a| a.i())
}

fn attr_ints(n: &proto::NodeProto, name: &str, def: &[i64]) -> Vec<i64> {
    n.attribute
        .iter()
        .find(|a| a.name() == name && !a.ints.is_empty())
        .map_or_else(|| def.to_vec(), |a| a.ints.clone())
}

fn attr_float(n: &proto::NodeProto, name: &str, def: f32) -> f32 {
    n.attribute
        .iter()
        .find(|a| a.name() == name)
        .map_or(def, |a| a.f())
}

fn attr_str<'a>(n: &'a proto::NodeProto, name: &str) -> Option<&'a str> {
    n.attribute
        .iter()
        .find(|a| a.name() == name)
        .and_then(|a| std::str::from_utf8(a.s()).ok())
}

fn vi_shape(vi: &proto::ValueInfoProto) -> Option<Vec<usize>> {
    let ty = vi.r#type.as_ref()?;
    if let Some(proto::type_proto::Value::TensorType(tt)) = &ty.value {
        let shape = tt.shape.as_ref()?;
        let dims: Vec<usize> = shape
            .dim
            .iter()
            .map(|d| match &d.value {
                Some(proto::tensor_shape_proto::dimension::Value::DimValue(v)) if *v > 0 => *v as usize,
                _ => 1,
            })
            .collect();
        if !dims.is_empty() {
            return Some(dims);
        }
    }
    None
}

pub fn load_onnx_to_graph(
    in_path: &Path,
    cal_npy: Option<&Path>,
    cal_method: CalibMethod,
    save_qdq: Option<&Path>,
    override_shape: Option<&[usize]>,
) -> Result<Graph> {
    let mut model = decode_model(in_path)?;

    if !is_qdq_model(&model) {
        let g = model.graph.as_ref().ok_or_else(|| anyhow!("ONNX model has no graph"))?;
        let in_vi = g.input.first().ok_or_else(|| anyhow!("ONNX graph has no inputs"))?;
        let in_shape = override_shape
            .map(|s| s.to_vec())
            .or_else(|| vi_shape(in_vi))
            .unwrap_or_else(|| vec![1, 1, 128, 128]);
        model = quantize_float_onnx(model, cal_npy, cal_method, &in_shape, override_shape, save_qdq)?;
    }

    load_qdq_proto_to_graph(&model)
}

pub fn load_qdq_proto_to_graph(model: &proto::ModelProto) -> Result<Graph> {
    let og = model.graph.as_ref().ok_or_else(|| anyhow!("ONNX model has no graph"))?;

    let mut inits: HashMap<&str, &proto::TensorProto> = HashMap::new();
    let mut shapes: HashMap<&str, Vec<usize>> = HashMap::new();
    for init in &og.initializer {
        inits.insert(init.name(), init);
        shapes.insert(init.name(), init.dims.iter().map(|&d| d as usize).collect());
    }
    for vi in og.input.iter().chain(og.value_info.iter()).chain(og.output.iter()) {
        if let Some(sh) = vi_shape(vi) {
            shapes.insert(vi.name(), sh);
        }
    }

    let mut q_by_in: HashMap<&str, &proto::NodeProto> = HashMap::new();
    let mut q_in_by_out: HashMap<&str, &str> = HashMap::new();
    let mut dq_by_out: HashMap<&str, &proto::NodeProto> = HashMap::new();
    for n in &og.node {
        if n.op_type() == "QuantizeLinear" {
            q_by_in.insert(n.input[0].as_str(), n);
            q_in_by_out.insert(n.output[0].as_str(), n.input[0].as_str());
        } else if n.op_type() == "DequantizeLinear" {
            dq_by_out.insert(n.output[0].as_str(), n);
        }
    }

    let canonical_act = |name: &str| -> String {
        if let Some(dq) = dq_by_out.get(name) {
            if let Some(&q_in) = q_in_by_out.get(dq.input[0].as_str()) {
                return q_in.to_string();
            }
        }
        name.to_string()
    };

    let qparams_of = |name: &str| -> Result<(f32, i32)> {
        if let Some(qn) = q_by_in.get(name) {
            let sc = *extract_floats(inits[qn.input[1].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty scale for {name}"))?;
            let zp = *extract_ints(inits[qn.input[2].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty zp for {name}"))?;
            return Ok((sc, zp));
        }
        if let Some(dq) = dq_by_out.get(name) {
            let sc = *extract_floats(inits[dq.input[1].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty scale for {name}"))?;
            let zp = *extract_ints(inits[dq.input[2].as_str()])
                .first()
                .ok_or_else(|| anyhow!("Empty zp for {name}"))?;
            return Ok((sc, zp));
        }
        bail!("Missing Q/DQ params for tensor {name}")
    };

    let mut graph = Graph::default();
    let mut act_map: HashMap<String, TensorId> = HashMap::new();

    let mut get_act = |graph: &mut Graph, raw_name: &str, role: TensorRole| -> Result<TensorId> {
        let cname = canonical_act(raw_name);
        if let Some(&tid) = act_map.get(&cname) {
            return Ok(tid);
        }
        let q_lookup = if q_by_in.contains_key(cname.as_str()) {
            cname.as_str()
        } else {
            raw_name
        };
        let (sc, zp) = qparams_of(q_lookup)?;
        let sh = shapes
            .get(cname.as_str())
            .or_else(|| shapes.get(raw_name))
            .ok_or_else(|| anyhow!("Missing inferred shape for tensor {cname} (raw={raw_name})"))?
            .clone();
        let tid = graph.add_tensor(
            cname.clone(),
            sh,
            DType::Int8,
            QuantParam::PerTensor { scale: sc, zp },
            role,
            None,
        );
        act_map.insert(cname, tid);
        Ok(tid)
    };

    let get_quant_const = |graph: &mut Graph, dq_out_name: &str, is_weight: bool| -> Result<TensorId> {
        let dq = dq_by_out
            .get(dq_out_name)
            .ok_or_else(|| anyhow!("Expected DQ node producing {dq_out_name}"))?;
        let arr = inits[dq.input[0].as_str()];
        let mut sc = extract_floats(inits[dq.input[1].as_str()]);
        let mut zp = extract_ints(inits[dq.input[2].as_str()]);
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
        let tid = graph.add_tensor(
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
    };

    let in_name = og.input[0].name();
    let out_name = og.output[0].name();
    let in_tid = get_act(&mut graph, in_name, TensorRole::Input)?;
    graph.inputs.push(in_tid);

    // Pre-scan standard 5-node ONNX GELU subgraphs:
    //   Div(x, sqrt2) -> Erf -> Add(_, 1.0) -> Mul(x, _) -> Mul(_, 0.5)
    let mut gelu_skip_nodes: HashSet<usize> = HashSet::new();
    let mut gelu_emit_at: HashMap<usize, String> = HashMap::new();
    {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        for (idx, n) in og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear") {
                continue;
            }
            if let Some(out) = n.output.first() {
                prod_idx.insert(canonical_act(out), idx);
            }
        }
        let is_const_input = |raw: &str| -> bool {
            inits.contains_key(raw)
                || dq_by_out
                    .get(raw)
                    .map_or(false, |dq| inits.contains_key(dq.input[0].as_str()))
        };
        for (mul2_idx, n) in og.node.iter().enumerate() {
            if n.op_type() != "Mul" || n.input.len() != 2 {
                continue;
            }
            let m1_raw = if is_const_input(&n.input[1]) && !is_const_input(&n.input[0]) {
                &n.input[0]
            } else if is_const_input(&n.input[0]) && !is_const_input(&n.input[1]) {
                &n.input[1]
            } else {
                continue;
            };
            let Some(&mul1_idx) = prod_idx.get(&canonical_act(m1_raw)) else { continue };
            let mul1 = &og.node[mul1_idx];
            if mul1.op_type() != "Mul" || mul1.input.len() != 2 {
                continue;
            }
            let mut matched = None;
            for (xi, ai) in [(0, 1), (1, 0)] {
                let x_raw = &mul1.input[xi];
                let a_raw = &mul1.input[ai];
                let Some(&add_idx) = prod_idx.get(&canonical_act(a_raw)) else { continue };
                let add_n = &og.node[add_idx];
                if add_n.op_type() != "Add" || add_n.input.len() != 2 {
                    continue;
                }
                let erf_raw = if is_const_input(&add_n.input[1]) {
                    &add_n.input[0]
                } else if is_const_input(&add_n.input[0]) {
                    &add_n.input[1]
                } else {
                    continue;
                };
                let Some(&erf_idx) = prod_idx.get(&canonical_act(erf_raw)) else { continue };
                let erf_n = &og.node[erf_idx];
                if erf_n.op_type() != "Erf" {
                    continue;
                }
                let Some(&div_idx) = prod_idx.get(&canonical_act(&erf_n.input[0])) else { continue };
                let div_n = &og.node[div_idx];
                if div_n.op_type() != "Div" {
                    continue;
                }
                if canonical_act(&div_n.input[0]) == canonical_act(x_raw) {
                    matched = Some((div_idx, erf_idx, add_idx, mul1_idx, x_raw.clone()));
                    break;
                }
            }
            if let Some((div_idx, erf_idx, add_idx, mul1_idx, x_raw)) = matched {
                gelu_skip_nodes.insert(div_idx);
                gelu_skip_nodes.insert(erf_idx);
                gelu_skip_nodes.insert(add_idx);
                gelu_skip_nodes.insert(mul1_idx);
                gelu_emit_at.insert(mul2_idx, x_raw);
            }
        }
    }

    // Pre-scan standard 9-node ONNX LayerNorm subgraphs:
    //   ReduceMean(x) -> Sub(x, mu) -> Pow(_, 2) -> ReduceMean(_) -> Add(_, eps)
    //   -> Sqrt(_) -> Div(sub, _) -> Mul(_, gamma) -> Add(_, beta)
    let mut ln_skip_nodes: HashSet<usize> = HashSet::new();
    let mut ln_emit_at: HashMap<usize, (String, String, String, f32)> = HashMap::new();
    let mut use_count: HashMap<String, usize> = HashMap::new();
    {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        for (idx, n) in og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear") {
                continue;
            }
            if let Some(out) = n.output.first() {
                prod_idx.insert(canonical_act(out), idx);
            }
            for inp in &n.input {
                if !inp.is_empty() {
                    *use_count.entry(canonical_act(inp)).or_insert(0) += 1;
                }
            }
        }
        let const_name_of = |raw: &str| -> Option<String> {
            if inits.contains_key(raw) {
                return Some(raw.to_string());
            }
            dq_by_out
                .get(raw)
                .and_then(|dq| inits.contains_key(dq.input[0].as_str()).then(|| dq.input[0].clone()))
        };
        for (add_b_idx, add_b) in og.node.iter().enumerate() {
            if add_b.op_type() != "Add" || add_b.input.len() != 2 {
                continue;
            }
            let (mul_g_raw, beta_name) =
                if let Some(bn) = const_name_of(&add_b.input[1]) {
                    (&add_b.input[0], bn)
                } else if let Some(bn) = const_name_of(&add_b.input[0]) {
                    (&add_b.input[1], bn)
                } else {
                    continue;
                };
            let Some(&mul_g_idx) = prod_idx.get(&canonical_act(mul_g_raw)) else { continue };
            let mul_g = &og.node[mul_g_idx];
            if mul_g.op_type() != "Mul" || mul_g.input.len() != 2 {
                continue;
            }
            let (div_raw, gamma_name) =
                if let Some(gn) = const_name_of(&mul_g.input[1]) {
                    (&mul_g.input[0], gn)
                } else if let Some(gn) = const_name_of(&mul_g.input[0]) {
                    (&mul_g.input[1], gn)
                } else {
                    continue;
                };
            let Some(&div_idx) = prod_idx.get(&canonical_act(div_raw)) else { continue };
            let div_n = &og.node[div_idx];
            if div_n.op_type() != "Div" || div_n.input.len() != 2 {
                continue;
            }
            let Some(&sqrt_idx) = prod_idx.get(&canonical_act(&div_n.input[1])) else { continue };
            let sqrt_n = &og.node[sqrt_idx];
            if sqrt_n.op_type() != "Sqrt" {
                continue;
            }
            let Some(&add_e_idx) = prod_idx.get(&canonical_act(&sqrt_n.input[0])) else { continue };
            let add_e = &og.node[add_e_idx];
            if add_e.op_type() != "Add" || add_e.input.len() != 2 {
                continue;
            }
            let (rm2_raw, eps_name) =
                if let Some(en) = const_name_of(&add_e.input[1]) {
                    (&add_e.input[0], en)
                } else if let Some(en) = const_name_of(&add_e.input[0]) {
                    (&add_e.input[1], en)
                } else {
                    continue;
                };
            let eps = inits
                .get(eps_name.as_str())
                .and_then(|tp| extract_floats(tp).first().copied())
                .unwrap_or(1e-5);
            let Some(&rm2_idx) = prod_idx.get(&canonical_act(rm2_raw)) else { continue };
            let rm2 = &og.node[rm2_idx];
            if rm2.op_type() != "ReduceMean" {
                continue;
            }
            let Some(&pow_idx) = prod_idx.get(&canonical_act(&rm2.input[0])) else { continue };
            let pow_n = &og.node[pow_idx];
            if pow_n.op_type() != "Pow" {
                continue;
            }
            let Some(&sub_idx) = prod_idx.get(&canonical_act(&pow_n.input[0])) else { continue };
            let sub_n = &og.node[sub_idx];
            if sub_n.op_type() != "Sub" || sub_n.input.len() != 2 {
                continue;
            }
            if canonical_act(&div_n.input[0]) != canonical_act(&sub_n.output[0]) {
                continue;
            }
            let Some(&rm1_idx) = prod_idx.get(&canonical_act(&sub_n.input[1])) else { continue };
            let rm1 = &og.node[rm1_idx];
            if rm1.op_type() != "ReduceMean" {
                continue;
            }
            if canonical_act(&rm1.input[0]) != canonical_act(&sub_n.input[0]) {
                continue;
            }
            for &si in &[rm1_idx, sub_idx, pow_idx, rm2_idx, add_e_idx, sqrt_idx, div_idx, mul_g_idx] {
                ln_skip_nodes.insert(si);
            }
            ln_emit_at.insert(
                add_b_idx,
                (sub_n.input[0].clone(), gamma_name, beta_name, eps),
            );
        }
    }

    // Pre-scan dead shape-computation subgraphs (Shape -> Gather/Unsqueeze/Concat/Cast -> Reshape.shape / Resize.sizes)
    // since all tensor shapes are already statically resolved.
    let mut shape_only_tensors: HashSet<String> = HashSet::new();
    let mut shape_only_nodes: HashSet<usize> = HashSet::new();
    for (idx, n) in og.node.iter().enumerate() {
        let op = n.op_type();
        if matches!(op, "QuantizeLinear" | "DequantizeLinear") {
            continue;
        }
        if op == "Shape" {
            shape_only_nodes.insert(idx);
            for o in &n.output {
                shape_only_tensors.insert(canonical_act(o));
            }
        } else if matches!(
            op,
            "Gather"
                | "Unsqueeze"
                | "Squeeze"
                | "Slice"
                | "Concat"
                | "Cast"
                | "Floor"
                | "Add"
                | "Sub"
                | "Mul"
                | "Div"
                | "Equal"
        ) && !n.input.is_empty()
            && n.input
                .iter()
                .any(|i| shape_only_tensors.contains(&canonical_act(i)))
            && n.input.iter().all(|i| {
                i.is_empty()
                    || shape_only_tensors.contains(&canonical_act(i))
                    || inits.contains_key(i.as_str())
            })
        {
            shape_only_nodes.insert(idx);
            for o in &n.output {
                shape_only_tensors.insert(canonical_act(o));
            }
        }
    }

    // Track zero-cost layout aliases (e.g. Flatten / Reshape [1, C, 1, 1] <-> [1, C]),
    // channel-packed 4D views `[1, K, M, S]` stored physically as `[1, K*M, S]`,
    // and split multi-head 4D tensors `[1, H, M, S]` represented as H separate 3D/4D head tensors
    // plus a lazy-transpose flag (`is_transposed = true` => physical `[1, S, M]` represents logical `[1, M, S]`).
    let mut alias_map: HashMap<String, String> = HashMap::new();
    let mut packed_4d: HashMap<String, (usize, usize, usize)> = HashMap::new();
    let mut head_spatial: HashMap<String, (usize, usize)> = HashMap::new();
    let mut multi_head: HashMap<String, (Vec<TensorId>, bool)> = HashMap::new();
    let mut multi_head_scale: HashMap<String, f32> = HashMap::new();
    // Logical `[1, L, C]` (or `[1, 1, L, C]`) tensors stored physically as `[1, C, 1, L]`
    // so Transformer LayerNorm / Linear / Swish / residual Add run natively on NPU with zero transposes.
    let mut transposed_3d: HashSet<String> = HashSet::new();
    // 5D QKV view `[1, L, 3, H, D]` (and its `[3, 1, H, L, D]` transpose) backed by physical `[1, 3*H*D, 1, L]`.
    let mut qkv_5d: HashMap<String, (TensorId, usize, usize, usize, usize)> = HashMap::new();
    let resolve_alias = |raw: &str, alias_map: &HashMap<String, String>| -> String {
        let mut cur = canonical_act(raw);
        while let Some(next) = alias_map.get(&cur) {
            cur = next.clone();
        }
        cur
    };
    let quantize_f32_asym_i8 = |vals: &[f32]| -> (Vec<u8>, f32, i32) {
        let mut lo = 0.0f32;
        let mut hi = 0.0f32;
        for &v in vals {
            if v.is_finite() {
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        let scale = ((hi - lo) / 255.0).max(1e-7);
        let zp = ((-128.0 - lo / scale).round() as i32).clamp(-128, 127);
        let data: Vec<u8> = vals
            .iter()
            .map(|&v| ((v / scale).round() as i32 + zp).clamp(-128, 127) as i8 as u8)
            .collect();
        (data, scale, zp)
    };

    for (node_idx, n) in og.node.iter().enumerate() {
        if gelu_skip_nodes.contains(&node_idx)
            || ln_skip_nodes.contains(&node_idx)
            || shape_only_nodes.contains(&node_idx)
        {
            continue;
        }
        if let Some((x_raw, gamma_name, beta_name, eps)) = ln_emit_at.get(&node_idx) {
            let x_cname = canonical_act(x_raw);
            let x_name = resolve_alias(x_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let out_cname = canonical_act(&n.output[0]);
            if transposed_3d.contains(&x_cname) {
                graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                transposed_3d.insert(out_cname);
            }
            let gamma_f = extract_floats(inits[gamma_name.as_str()]);
            let beta_f = extract_floats(inits[beta_name.as_str()]);
            let mut g_bytes = Vec::with_capacity(gamma_f.len() * 4);
            for &v in &gamma_f {
                g_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut b_bytes = Vec::with_capacity(beta_f.len() * 4);
            for &v in &beta_f {
                b_bytes.extend_from_slice(&v.to_le_bytes());
            }
            let node_name = if n.name().is_empty() {
                format!("LayerNorm_{}", graph.nodes.len())
            } else {
                format!("LayerNorm_{}", n.name())
            };
            let g_tid = graph.add_tensor(
                format!("{node_name}_gamma"),
                vec![gamma_f.len()],
                DType::Fp32,
                QuantParam::None,
                TensorRole::Constant,
                Some(g_bytes),
            );
            let b_tid = graph.add_tensor(
                format!("{node_name}_beta"),
                vec![beta_f.len()],
                DType::Fp32,
                QuantParam::None,
                TensorRole::Constant,
                Some(b_bytes),
            );
            graph.add_node(
                node_name,
                GraphOp::LayerNorm { eps: *eps },
                vec![x, g_tid, b_tid],
                vec![y],
            );
            continue;
        }
        if let Some(x_raw) = gelu_emit_at.get(&node_idx) {
            let x = get_act(&mut graph, x_raw, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() {
                format!("Gelu_{}", graph.nodes.len())
            } else {
                n.name().to_string()
            };
            graph.add_node(node_name, GraphOp::Gelu, vec![x], vec![y]);
            continue;
        }
        let ot = n.op_type();
        if ot == "QuantizeLinear" || ot == "DequantizeLinear" {
            continue;
        }
        let node_name = if n.name().is_empty() {
            format!("{}_{}", ot, graph.nodes.len())
        } else {
            n.name().to_string()
        };

        match ot {
            "Conv" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let w = get_quant_const(&mut graph, &n.input[1], true)?;
                let b = if n.input.len() > 2 && dq_by_out.contains_key(n.input[2].as_str()) {
                    get_quant_const(&mut graph, &n.input[2], false)?
                } else {
                    let oc = graph.tensors[w.0].shape[0];
                    let in_sc = match graph.tensors[x.0].quant {
                        QuantParam::PerTensor { scale, .. } => scale,
                        _ => 1.0,
                    };
                    let b_scales = match &graph.tensors[w.0].quant {
                        QuantParam::PerChannel { scales, .. } => {
                            scales.iter().map(|&ws| ws * in_sc).collect()
                        }
                        _ => vec![in_sc; oc],
                    };
                    graph.add_tensor(
                        format!("{node_name}_zero_b"),
                        vec![oc],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: b_scales,
                            zps: vec![0; oc],
                        },
                        TensorRole::Constant,
                        Some(vec![0u8; oc * 4]),
                    )
                };
                let grp = attr_int(n, "group", 1) as u32;
                let mut pads = attr_ints(n, "pads", &[0, 0, 0, 0]);
                let strides = attr_ints(n, "strides", &[1, 1]);
                let dil = attr_ints(n, "dilations", &[1, 1]);
                if pads.iter().all(|&v| v == 0) {
                    if let Some(ap) = attr_str(n, "auto_pad") {
                        if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                            let xsh = &graph.tensors[x.0].shape;
                            let ysh = &graph.tensors[y.0].shape;
                            let wsh = &graph.tensors[w.0].shape;
                            if xsh.len() == 4 && ysh.len() == 4 && wsh.len() == 4 {
                                let eff_kh = (wsh[2] as i64 - 1) * dil[0] + 1;
                                let eff_kw = (wsh[3] as i64 - 1) * dil[1] + 1;
                                let ph = ((ysh[2] as i64 - 1) * strides[0] + eff_kh - xsh[2] as i64).max(0);
                                let pw = ((ysh[3] as i64 - 1) * strides[1] + eff_kw - xsh[3] as i64).max(0);
                                let (pt, pl) = if ap == "SAME_LOWER" {
                                    ((ph + 1) / 2, (pw + 1) / 2)
                                } else {
                                    (ph / 2, pw / 2)
                                };
                                pads = vec![pt, pl, ph - pt, pw - pl];
                            }
                        }
                    }
                }
                graph.add_node(
                    node_name,
                    GraphOp::Conv {
                        stride: [strides[0] as u32, strides[1] as u32],
                        pads: [pads[0] as u32, pads[1] as u32, pads[2] as u32, pads[3] as u32],
                        group: grp,
                        dilation: [dil[0] as u32, dil[1] as u32],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
            }
            "Gemm" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let w = get_quant_const(&mut graph, &n.input[1], true)?;
                let b = get_quant_const(&mut graph, &n.input[2], false)?;
                let trans_b = attr_int(n, "transB", 1) != 0;
                graph.add_node(node_name, GraphOp::Gemm { trans_b }, vec![x, w, b], vec![y]);
            }
            "GlobalAveragePool" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
            }
            "ReduceMean" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let rank = graph.tensors[x.0].shape.len() as i32;
                let raw_axes: Vec<i32> = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    inits
                        .get(ax_in.as_str())
                        .map(|tp| extract_ints(tp))
                        .unwrap_or_else(|| vec![2, 3])
                } else {
                    attr_ints(n, "axes", &[2, 3]).into_iter().map(|v| v as i32).collect()
                };
                let mut axes: Vec<i32> = raw_axes
                    .into_iter()
                    .map(|a| if a < 0 { a + rank } else { a })
                    .collect();
                axes.sort_unstable();
                if axes == [1] {
                    graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![x], vec![y]);
                } else if axes == [2, 3] {
                    graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
                } else {
                    bail!("Unsupported ReduceMean axes={axes:?} (node {node_name})");
                }
            }
            "ReduceMax" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let rank = graph.tensors[x.0].shape.len() as i32;
                let raw_axis = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    inits
                        .get(ax_in.as_str())
                        .and_then(|tp| extract_ints(tp).first().copied())
                        .unwrap_or(1)
                } else {
                    *attr_ints(n, "axes", &[1]).first().unwrap_or(&1) as i32
                };
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                graph.add_node(node_name, GraphOp::ReduceMax { axis }, vec![x], vec![y]);
            }
            "ReduceSum" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let raw_axis = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    inits
                        .get(ax_in.as_str())
                        .and_then(|tp| extract_ints(tp).first().copied())
                        .unwrap_or(1)
                } else {
                    *attr_ints(n, "axes", &[1]).first().unwrap_or(&1) as i32
                };
                let rank = graph.tensors[x.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                graph.add_node(node_name, GraphOp::ReduceSum { axis }, vec![x], vec![y]);
            }
            "Flatten" | "Reshape" | "Squeeze" | "Unsqueeze" => {
                let in0_cname = canonical_act(&n.input[0]);
                let out_raw = &n.output[0];
                let out_cname = canonical_act(out_raw);
                let out_sh = shapes
                    .get(out_cname.as_str())
                    .or_else(|| shapes.get(out_raw.as_str()))
                    .cloned()
                    .unwrap_or_default();

                // Pass-through Squeeze/Reshape on multi-head `[1, H, M, S]` tensors (e.g. Squeeze(0)
                // after 5D QKV Slice, or identity Reshape after Q * 1/sqrt(d_k)).
                if let Some((heads, is_t)) = multi_head.get(&in0_cname).cloned() {
                    let h_cnt = heads.len();
                    let h0_sh = graph.tensors[heads[0].0].shape.clone();
                    let (m_phys, s_phys) = if h0_sh.len() == 4 {
                        (h0_sh[1], h0_sh[2] * h0_sh[3])
                    } else {
                        (h0_sh[1], h0_sh[2])
                    };
                    let (m_log, s_log) = if is_t { (s_phys, m_phys) } else { (m_phys, s_phys) };
                    // Identity 4D multi-head view `[1, H, M_log, S_log]`
                    if out_sh.len() == 4
                        && out_sh[0] == 1
                        && out_sh[1] == h_cnt
                        && out_sh[2] == m_log
                        && out_sh[3] == s_log
                    {
                        if let Some(&sc) = multi_head_scale.get(&in0_cname) {
                            multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        multi_head.insert(out_cname, (heads, is_t));
                        continue;
                    }
                    // Merging `[1, L, H, D]` -> `[1, L, H*D]` directly into `transposed_3d` `[1, H*D, 1, L]`!
                    if out_sh.len() == 3
                        && out_sh[0] == 1
                        && out_sh[1] == m_log
                        && out_sh[2] == h_cnt * s_log
                        && is_t
                    {
                        let y = get_act(&mut graph, out_raw, TensorRole::Intermediate)?;
                        graph.tensors[y.0].shape = vec![1, h_cnt * s_log, 1, m_log];
                        transposed_3d.insert(out_cname.clone());
                        let mut cat_ins = Vec::with_capacity(h_cnt);
                        for htid in heads {
                            if graph.tensors[htid.0].shape.len() == 3 {
                                graph.tensors[htid.0].shape = vec![1, s_log, 1, m_log];
                            }
                            cat_ins.push(htid);
                        }
                        if cat_ins.len() == 1 {
                            alias_map.insert(out_cname, graph.tensors[cat_ins[0].0].name.clone());
                        } else {
                            graph.add_node(node_name, GraphOp::Concat { axis: 1 }, cat_ins, vec![y]);
                        }
                        continue;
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
                                let h_dtype = graph.tensors[htid.0].dtype;
                                let h_quant = graph.tensors[htid.0].quant.clone();
                                let tr_sh = if out_sh.len() == 4 {
                                    vec![1, m_log, out_sh[2], out_sh[3]]
                                } else {
                                    vec![1, m_log, s_log]
                                };
                                let tr_tid = graph.add_tensor(
                                    format!("{node_name}_h{hi}_tr"),
                                    tr_sh,
                                    h_dtype,
                                    h_quant,
                                    TensorRole::Intermediate,
                                    None,
                                );
                                graph.add_node(
                                    format!("{node_name}_h{hi}_tr"),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![htid],
                                    vec![tr_tid],
                                );
                                cat_ins.push(tr_tid);
                            } else {
                                if out_sh.len() == 4 && graph.tensors[htid.0].shape.len() == 3 {
                                    graph.tensors[htid.0].shape =
                                        vec![1, m_log, out_sh[2], out_sh[3]];
                                }
                                cat_ins.push(htid);
                            }
                        }
                        let y = get_act(&mut graph, out_raw, TensorRole::Intermediate)?;
                        if cat_ins.len() == 1 {
                            alias_map.insert(out_cname, graph.tensors[cat_ins[0].0].name.clone());
                        } else {
                            graph.add_node(node_name, GraphOp::Concat { axis: 1 }, cat_ins, vec![y]);
                        }
                        continue;
                    }
                }

                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let in_sh = graph.tensors[x.0].shape.clone();
                if transposed_3d.contains(&in0_cname) {
                    let c_phys = in_sh[1];
                    let l_phys = if in_sh.len() == 4 { in_sh[2] * in_sh[3] } else { in_sh[2] };
                    // 5D QKV view `[1, L, 3, H, D]` from transposed_3d `[1, 3*H*D, 1, L]`.
                    if out_sh.len() == 5
                        && out_sh[0] == 1
                        && out_sh[1] == l_phys
                        && out_sh[2] * out_sh[3] * out_sh[4] == c_phys
                    {
                        qkv_5d.insert(out_cname, (x, l_phys, out_sh[2], out_sh[3], out_sh[4]));
                        continue;
                    }
                    // `[1, L, C] -> [1, 1, L, C]` (or `[1, L, C]`) stays zero-copy in transposed_3d.
                    if (out_sh.len() == 4
                        && out_sh[0] == 1
                        && out_sh[1] == 1
                        && out_sh[2] == l_phys
                        && out_sh[3] == c_phys)
                        || (out_sh.len() == 3
                            && out_sh[0] == 1
                            && out_sh[1] == l_phys
                            && out_sh[2] == c_phys)
                    {
                        transposed_3d.insert(out_cname.clone());
                        alias_map.insert(out_cname, x_name);
                        continue;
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
                    packed_4d.insert(out_cname.clone(), (out_sh[1], out_sh[2], out_sh[3]));
                    if is_channel_pack_4d_from_4d {
                        head_spatial.insert(out_cname.clone(), (in_sh[2], in_sh[3]));
                    }
                    alias_map.insert(out_cname, x_name);
                } else if is_trivial {
                    if let Some(&p) = packed_4d.get(&in0_cname) {
                        packed_4d.insert(out_cname.clone(), p);
                    }
                    if let Some(&hs) = head_spatial.get(&in0_cname) {
                        head_spatial.insert(out_cname.clone(), hs);
                    }
                    alias_map.insert(out_cname, x_name);
                } else {
                    bail!(
                        "Unsupported non-trivial {ot} from {:?} to {:?} (node {node_name})",
                        in_sh,
                        out_sh
                    );
                }
            }
            "Slice" => {
                let in0_cname = canonical_act(&n.input[0]);
                let starts = n
                    .input
                    .get(1)
                    .and_then(|s| inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| attr_ints(n, "starts", &[0]).into_iter().map(|v| v as i32).collect());
                let ends = n
                    .input
                    .get(2)
                    .and_then(|s| inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| attr_ints(n, "ends", &[1]).into_iter().map(|v| v as i32).collect());
                let axes = n
                    .input
                    .get(3)
                    .and_then(|s| inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| attr_ints(n, "axes", &[0]).into_iter().map(|v| v as i32).collect());
                let steps = n
                    .input
                    .get(4)
                    .and_then(|s| inits.get(s.as_str()))
                    .map(|tp| extract_ints(tp))
                    .unwrap_or_else(|| vec![1; starts.len()]);

                // 5D QKV Slice along axis=0 (Q/K/V selector from `[3, 1, H, L, D]` backed by `[1, 3*H*D, 1, L]`).
                if starts.len() == 1 && steps.first().copied().unwrap_or(1) == 1 {
                    if let Some(&(x_tid, l_dim, qkv_cnt, h_dim, d_dim)) = qkv_5d.get(&in0_cname) {
                        let raw_ax = axes.first().copied().unwrap_or(0);
                        let ax = if raw_ax < 0 { raw_ax + 5 } else { raw_ax };
                        let st = starts[0].max(0) as usize;
                        let en = (ends[0].max(0) as usize).min(qkv_cnt);
                        if ax == 0 && en == st + 1 {
                            let c_in = qkv_cnt * h_dim * d_dim;
                            let x_dtype = graph.tensors[x_tid.0].dtype;
                            let x_quant = graph.tensors[x_tid.0].quant.clone();
                            let in_sc = match &x_quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            let out_cname = canonical_act(&n.output[0]);
                            let out_q = qparams_of(out_cname.as_str())
                                .ok()
                                .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                                .unwrap_or_else(|| x_quant.clone());
                            // If `x_tid` was produced by a 1x1 QKV projection Conv (`ln_out -> 3*H*D`),
                            // slice its weights & bias directly into each head's `[D, base_ic, 1, 1]` Conv!
                            // This eliminates the intermediate `[1, 3*H*D, 1, L]` Conv + requantization and
                            // shrinks every head projection's IC by 3x (e.g. 360 -> 120).
                            let fused_qkv_src = graph.tensors[x_tid.0].producer.and_then(|pid| {
                                let pnode = &graph.nodes[pid.0];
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
                                        let bw_raw = graph.tensors[base_w.0]
                                            .const_data
                                            .as_deref()
                                            .unwrap()
                                            [ch_base * base_ic..(ch_base + d_dim) * base_ic]
                                            .to_vec();
                                        let bb_raw = graph.tensors[base_b.0]
                                            .const_data
                                            .as_deref()
                                            .unwrap()
                                            [ch_base * 4..(ch_base + d_dim) * 4]
                                            .to_vec();
                                        let (w_sc, w_zp) = match &graph.tensors[base_w.0].quant {
                                            QuantParam::PerChannel { scales, zps, .. } => (
                                                scales[ch_base..ch_base + d_dim].to_vec(),
                                                zps[ch_base..ch_base + d_dim].to_vec(),
                                            ),
                                            _ => (vec![ws; d_dim], vec![0; d_dim]),
                                        };
                                        let (b_sc, b_zp) = match &graph.tensors[base_b.0].quant {
                                            QuantParam::PerChannel { scales, zps, .. } => (
                                                scales[ch_base..ch_base + d_dim].to_vec(),
                                                zps[ch_base..ch_base + d_dim].to_vec(),
                                            ),
                                            _ => (vec![in_sc * ws; d_dim], vec![0; d_dim]),
                                        };
                                        let w_t = graph.add_tensor(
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
                                        let b_t = graph.add_tensor(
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
                                        let w_t = graph.add_tensor(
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
                                        let b_t = graph.add_tensor(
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
                                let h_tid = graph.add_tensor(
                                    format!("{out_cname}_h{hi}"),
                                    vec![1, d_dim, l_dim],
                                    x_dtype,
                                    out_q.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                graph.add_node(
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
                            multi_head.insert(out_cname, (heads, true));
                            continue;
                        }
                    }
                }

                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;

                if starts.len() == 1 && steps.first().copied().unwrap_or(1) == 1 {
                    let st = starts[0].max(0) as usize;
                    let raw_ax = axes.first().copied().unwrap_or(0);
                    let out_cname = canonical_act(&n.output[0]);

                    if let Some(&(k_dim, m_dim, s_dim)) = packed_4d.get(&in0_cname) {
                        let ax = if raw_ax < 0 { raw_ax + 4 } else { raw_ax };
                        if ax == 2 {
                            let en = (ends[0].max(0) as usize).min(m_dim);
                            let m_out = en.saturating_sub(st);
                            let c_in = k_dim * m_dim;
                            let c_out = k_dim * m_out;
                            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                            graph.tensors[y.0].shape = vec![1, c_out, s_dim];
                            packed_4d.insert(out_cname, (k_dim, m_out, s_dim));

                            let in_sc = match &graph.tensors[x.0].quant {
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
                            let w_tid = graph.add_tensor(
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
                            let b_tid = graph.add_tensor(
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
                            graph.add_node(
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
                            continue;
                        }
                    }

                    let x_sh = graph.tensors[x.0].shape.clone();
                    let ax = if raw_ax < 0 { raw_ax + x_sh.len() as i32 } else { raw_ax };
                    if (x_sh.len() == 4 || x_sh.len() == 3) && ax == 1 {
                        let c_in = x_sh[1];
                        let en = (ends[0].max(0) as usize).min(c_in);
                        let c_out = en.saturating_sub(st);
                        let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                        let in_sc = match &graph.tensors[x.0].quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let ws = 1.0f32 / 127.0f32;
                        let mut w_data = vec![0u8; c_out * c_in];
                        for c in 0..c_out {
                            w_data[c * c_in + (st + c)] = 127i8 as u8;
                        }
                        let w_tid = graph.add_tensor(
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
                        let b_tid = graph.add_tensor(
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
                        graph.add_node(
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
                        continue;
                    }
                }
                bail!("Unsupported Slice node {node_name} (axes={axes:?}, starts={starts:?}, ends={ends:?})");
            }
            "Add" | "Sub" | "Mul" | "Max" => {
                let is_mul = ot == "Mul";
                let is_sub = ot == "Sub";
                let is_max = ot == "Max";
                let a_is_init = inits.contains_key(n.input[0].as_str());
                let b_is_init = inits.contains_key(n.input[1].as_str());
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
                    let act_cname = canonical_act(act_raw);
                    // Handle scalar Mul on multi-head attention tensors (e.g. Scores * 1/sqrt(d_k)):
                    // fold the scalar directly into the producing MatMul's `scale_mul` for zero overhead!
                    if is_mul {
                        if let Some((heads, is_t)) = multi_head.get(&act_cname).cloned() {
                            let c_tp = inits[const_raw.as_str()];
                            let c_vals = extract_floats(c_tp);
                            if c_vals.len() == 1 {
                                let cv = c_vals[0];
                                let out_cname = canonical_act(&n.output[0]);
                                let (out_sc, out_zp) = qparams_of(out_cname.as_str())
                                    .ok()
                                    .unwrap_or_else(|| {
                                        match graph.tensors[heads[0].0].quant {
                                            QuantParam::PerTensor { scale, zp } => (scale * cv.abs(), zp),
                                            _ => (1.0, 0),
                                        }
                                    });
                                let out_q = QuantParam::PerTensor { scale: out_sc, zp: out_zp };
                                let all_mm = heads.iter().all(|&htid| {
                                    graph.tensors[htid.0].producer.is_some_and(|pid| {
                                        matches!(graph.nodes[pid.0].op, GraphOp::MatMul { .. })
                                    })
                                });
                                if all_mm {
                                    for &htid in &heads {
                                        if let Some(pid) = graph.tensors[htid.0].producer {
                                            if let GraphOp::MatMul { scale_mul, .. } =
                                                &mut graph.nodes[pid.0].op
                                            {
                                                *scale_mul *= cv;
                                            }
                                        }
                                        graph.tensors[htid.0].quant = out_q.clone();
                                    }
                                    multi_head.insert(out_cname, (heads, is_t));
                                    continue;
                                } else {
                                    // Pre-MatMul scalar scaling (e.g. Q * 1/sqrt(d_k)): defer into
                                    // the downstream MatMul's `scale_mul` for zero overhead.
                                    let prev_sc = multi_head_scale.get(&act_cname).copied().unwrap_or(1.0);
                                    multi_head_scale.insert(out_cname.clone(), prev_sc * cv);
                                    multi_head.insert(out_cname, (heads, is_t));
                                    continue;
                                }
                            }
                        }
                    }
                    let x_name = resolve_alias(act_raw, &alias_map);
                    let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    let out_cname = canonical_act(&n.output[0]);
                    if let Some(&p) = packed_4d.get(&act_cname) {
                        graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        packed_4d.insert(out_cname.clone(), p);
                    } else if transposed_3d.contains(&act_cname) {
                        graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                        transposed_3d.insert(out_cname.clone());
                    }
                    let c_tp = inits[const_raw.as_str()];
                    let c_vals = extract_floats(c_tp);
                    let c_dims: Vec<usize> = c_tp.dims.iter().map(|&d| d as usize).collect();
                    let x_sh = graph.tensors[x.0].shape.clone();
                    let in_sc = match &graph.tensors[x.0].quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    // Fold `MatMul(const) -> Add(1D bias)` directly into the 1x1 Conv's int32 bias
                    // when single-use, avoiding an extra 1x1 DWConv and preserving int32 accumulation.
                    if ot == "Add"
                        && c_vals.len() == x_sh[1]
                        && use_count.get(&act_cname).copied().unwrap_or(0) == 1
                        && x_name != out_name
                    {
                        if let Some(pid) = graph.tensors[x.0].producer {
                            let can_fold = matches!(
                                graph.nodes[pid.0].op,
                                GraphOp::Conv { act: ActKind::None, group: 1, .. }
                            ) && graph.nodes[pid.0].inputs.len() >= 3
                                && graph.nodes[pid.0].outputs.len() == 1
                                && graph.nodes[pid.0].outputs[0] == x;
                            if can_fold {
                                let b_tid = graph.nodes[pid.0].inputs[2];
                                let b_scales = match &graph.tensors[b_tid.0].quant {
                                    QuantParam::PerChannel { scales, .. } => scales.clone(),
                                    _ => vec![1.0; c_vals.len()],
                                };
                                let old_b = graph.tensors[b_tid.0]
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
                                graph.tensors[b_tid.0].const_data = Some(new_b);
                                graph.nodes[pid.0].outputs[0] = y;
                                graph.tensors[y.0].producer = Some(pid);
                                graph.tensors[x.0].producer = None;
                                continue;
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
                        let w_tid = graph.add_tensor(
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
                        let b_tid = graph.add_tensor(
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
                        graph.add_node(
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
                    } else if let Some(&(k_dim, m_dim, s_dim)) = packed_4d.get(&act_cname) {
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
                        let c_tid = graph.add_tensor(
                            format!("{node_name}_ew_const"),
                            vec![1, c_tot, s_dim],
                            DType::Int8,
                            QuantParam::PerTensor { scale: q_sc, zp: q_zp },
                            TensorRole::Constant,
                            Some(q_data),
                        );
                        let ops = if b_is_init { vec![x, c_tid] } else { vec![c_tid, x] };
                        graph.add_node(node_name, make_op(), ops, vec![y]);
                    } else {
                        bail!("Unsupported constant {ot} shape {:?} with activation {:?}", c_dims, x_sh);
                    }
                } else {
                    let a_name = resolve_alias(&n.input[0], &alias_map);
                    let b_name = resolve_alias(&n.input[1], &alias_map);
                    let a = get_act(&mut graph, &a_name, TensorRole::Intermediate)?;
                    let b = get_act(&mut graph, &b_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    if let Some(&p) = packed_4d
                        .get(&canonical_act(&n.input[0]))
                        .or_else(|| packed_4d.get(&canonical_act(&n.input[1])))
                    {
                        graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        packed_4d.insert(canonical_act(&n.output[0]), p);
                    } else if transposed_3d.contains(&canonical_act(&n.input[0]))
                        || transposed_3d.contains(&canonical_act(&n.input[1]))
                    {
                        graph.tensors[y.0].shape = graph.tensors[a.0].shape.clone();
                        transposed_3d.insert(canonical_act(&n.output[0]));
                    }
                    graph.add_node(node_name, make_op(), vec![a, b], vec![y]);
                }
            }
            "Sigmoid" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                if let Some(&p) = packed_4d.get(&canonical_act(&n.input[0])) {
                    graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                    packed_4d.insert(canonical_act(&n.output[0]), p);
                } else if transposed_3d.contains(&canonical_act(&n.input[0])) {
                    graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                    transposed_3d.insert(canonical_act(&n.output[0]));
                }
                graph.add_node(node_name, GraphOp::Sigmoid, vec![x], vec![y]);
            }
            "Relu" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::Relu, vec![x], vec![y]);
            }
            "HardSigmoid" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let alpha = attr_float(n, "alpha", 0.2);
                let beta = attr_float(n, "beta", 0.5);
                graph.add_node(node_name, GraphOp::HardSigmoid { alpha, beta }, vec![x], vec![y]);
            }
            "Clip" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let mut min_v = attr_float(n, "min", f32::NEG_INFINITY);
                let mut max_v = attr_float(n, "max", f32::INFINITY);
                if let Some(m_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    if let Some(tp) = inits.get(m_in.as_str()) {
                        if let Some(&v) = extract_floats(tp).first() {
                            min_v = v;
                        }
                    }
                }
                if let Some(m_in) = n.input.get(2).filter(|s| !s.is_empty()) {
                    if let Some(tp) = inits.get(m_in.as_str()) {
                        if let Some(&v) = extract_floats(tp).first() {
                            max_v = v;
                        }
                    }
                }
                graph.add_node(
                    node_name,
                    GraphOp::Clip { min: min_v, max: max_v },
                    vec![x],
                    vec![y],
                );
            }
            "LeakyRelu" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let alpha = attr_float(n, "alpha", 0.01);
                graph.add_node(node_name, GraphOp::LeakyRelu { alpha }, vec![x], vec![y]);
            }
            "Split" => {
                let in0_cname = canonical_act(&n.input[0]);
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let mut splits: Vec<usize> = if let Some(sp_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    if let Some(tp) = inits.get(sp_in.as_str()) {
                        extract_ints(tp).into_iter().map(|v| v as usize).collect()
                    } else {
                        Vec::new()
                    }
                } else {
                    attr_ints(n, "split", &[]).into_iter().map(|v| v as usize).collect()
                };

                // Multi-head packed_4d Split along axis=2 (e.g. QKV [1, H, 128, 400] -> Q/K/V [1, H, 32/32/64, 400]).
                if let Some(&(h_dim, m_dim, s_dim)) = packed_4d.get(&in0_cname) {
                    let ax = if raw_axis < 0 { raw_axis + 4 } else { raw_axis };
                    if ax == 2 {
                        if splits.is_empty() && !n.output.is_empty() {
                            let n_out = n.output.len();
                            let base = m_dim / n_out;
                            let rem = m_dim % n_out;
                            splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                        }
                        let c_in = h_dim * m_dim;
                        let x_dtype = graph.tensors[x.0].dtype;
                        let x_quant = graph.tensors[x.0].quant.clone();
                        let in_sc = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let sp_hw = head_spatial.get(&in0_cname).copied();
                        let ws = 1.0f32 / 127.0f32;
                        let mut m_off = 0usize;
                        for (si, (&m_i, out_raw)) in splits.iter().zip(n.output.iter()).enumerate() {
                            let out_cname = canonical_act(out_raw);
                            let out_q = qparams_of(out_cname.as_str())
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
                                let w_tid = graph.add_tensor(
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
                                let b_tid = graph.add_tensor(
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
                                let h_tid = graph.add_tensor(
                                    format!("{out_cname}_h{hi}"),
                                    head_sh,
                                    x_dtype,
                                    out_q.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                graph.add_node(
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
                            multi_head.insert(out_cname, (heads, false));
                            m_off += m_i;
                        }
                        continue;
                    }
                }

                let mut outs = Vec::with_capacity(n.output.len());
                for o in &n.output {
                    outs.push(get_act(&mut graph, o, TensorRole::Intermediate)?);
                }
                let rank = graph.tensors[x.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                if splits.is_empty() && !outs.is_empty() {
                    let dim = graph.tensors[x.0].shape[axis as usize];
                    let n_out = outs.len();
                    let base = dim / n_out;
                    let rem = dim % n_out;
                    splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                }
                graph.add_node(
                    node_name,
                    GraphOp::Split { axis, splits },
                    vec![x],
                    outs,
                );
            }
            "Transpose" => {
                let in0_cname = canonical_act(&n.input[0]);
                let out_cname = canonical_act(&n.output[0]);
                let perm: Vec<usize> = attr_ints(n, "perm", &[])
                    .into_iter()
                    .map(|v| v as usize)
                    .collect();
                if let Some(&qkv) = qkv_5d.get(&in0_cname) {
                    if perm == [2, 0, 3, 1, 4] {
                        qkv_5d.insert(out_cname, qkv);
                        continue;
                    }
                }
                if let Some((heads, is_t)) = multi_head.get(&in0_cname).cloned() {
                    if perm == [0, 1, 3, 2] {
                        if let Some(&sc) = multi_head_scale.get(&in0_cname) {
                            multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        multi_head.insert(out_cname, (heads, !is_t));
                        continue;
                    }
                    if perm == [0, 2, 1, 3] {
                        // Head-merge transpose `[1, H, L, D] -> [1, L, H, D]`; handled directly by downstream Reshape.
                        if let Some(&sc) = multi_head_scale.get(&in0_cname) {
                            multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        multi_head.insert(out_cname, (heads, is_t));
                        continue;
                    }
                }
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let x_sh = graph.tensors[x.0].shape.clone();
                // Zero-copy exit from transposed_3d: `[1, 1, L, C]` (physical `[1, C, 1, L]`)
                // with `perm = [0, 3, 1, 2]` becomes `[1, C, 1, L]`.
                if transposed_3d.contains(&in0_cname) && perm == [0, 3, 1, 2] {
                    alias_map.insert(out_cname, x_name);
                    continue;
                }
                // Zero-copy entry into transposed_3d: `[1, C, L]` (or `[1, C, 1, L]`) with
                // `perm = [0, 2, 1]` becomes logical `[1, L, C]` stored physically as `[1, C, 1, L]`.
                if !transposed_3d.contains(&in0_cname)
                    && perm == [0, 2, 1]
                    && x_sh[0] == 1
                    && (x_sh.len() == 3 || (x_sh.len() == 4 && x_sh[2] == 1))
                {
                    if x_sh.len() == 3 {
                        graph.tensors[x.0].shape = vec![1, x_sh[1], 1, x_sh[2]];
                    }
                    transposed_3d.insert(out_cname.clone());
                    alias_map.insert(out_cname, x_name);
                    continue;
                }
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let p = if perm.is_empty() {
                    (0..graph.tensors[x.0].shape.len()).rev().collect()
                } else {
                    perm
                };
                graph.add_node(node_name, GraphOp::Transpose { perm: p }, vec![x], vec![y]);
            }
            "Softmax" => {
                let in0_cname = canonical_act(&n.input[0]);
                let out_cname = canonical_act(&n.output[0]);
                let raw_axis = attr_int(n, "axis", -1) as i32;
                if let Some((heads, is_t)) = multi_head.get(&in0_cname).cloned() {
                    let ax = if raw_axis < 0 { raw_axis + 4 } else { raw_axis };
                    if ax == 3 {
                        let out_q = qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                            .unwrap_or(QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 });
                        let phys_ax = if is_t { 1 } else { 2 };
                        let mut out_heads = Vec::with_capacity(heads.len());
                        for (hi, htid) in heads.into_iter().enumerate() {
                            let h_sh = graph.tensors[htid.0].shape.clone();
                            let h_dtype = graph.tensors[htid.0].dtype;
                            let oh = graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                h_sh,
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.add_node(
                                format!("{node_name}_h{hi}"),
                                GraphOp::Softmax { axis: phys_ax },
                                vec![htid],
                                vec![oh],
                            );
                            out_heads.push(oh);
                        }
                        multi_head.insert(out_cname, (out_heads, is_t));
                        continue;
                    }
                }
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let rank = graph.tensors[x.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                graph.add_node(node_name, GraphOp::Softmax { axis }, vec![x], vec![y]);
            }
            "MatMul" => {
                let a_cname = canonical_act(&n.input[0]);
                let b_cname = canonical_act(&n.input[1]);
                let out_cname = canonical_act(&n.output[0]);

                // Batched multi-head dynamic MatMul: [1, H, M, K] @ [1, H, K, N] -> [1, H, M, N].
                if let (Some((a_heads, a_t)), Some((b_heads, b_t))) = (
                    multi_head.get(&a_cname).cloned(),
                    multi_head.get(&b_cname).cloned(),
                ) {
                    if a_heads.len() == b_heads.len() {
                        let out_q = qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                            .unwrap_or(QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 });
                        let h_dtype = graph.tensors[a_heads[0].0].dtype;
                        let out_sh_4d = shapes
                            .get(out_cname.as_str())
                            .or_else(|| shapes.get(n.output[0].as_str()))
                            .cloned()
                            .unwrap_or_default();
                        let (m_out, n_out) = if out_sh_4d.len() == 4 {
                            (out_sh_4d[2], out_sh_4d[3])
                        } else {
                            (1, 1)
                        };
                        // Algebraic identity: (A^T @ B) == (B^T @ A)^T.
                        // - When A is lazily transposed (`a_t && !b_t`, e.g. Q @ K^T), compute K^T @ Q
                        //   with zero transposes and output lazily-transposed `[1, N, M]` (`is_t = true`)
                        //   so downstream Softmax(axis=3) runs along channel axis=1.
                        // - When BOTH A and B are lazily transposed (`a_t && b_t`, e.g. Attn @ V),
                        //   compute V^T @ Attn^T (`lhs=B, trans_a=false, rhs=A, trans_b=false`) with only
                        //   1 transpose (on V) and output lazily-transposed `[1, N, M]` (`is_t = true`)
                        //   so downstream head merge `Concat(axis=1)` into `transposed_3d` needs zero transposes!
                        let swap_trans = a_t && !b_t;
                        let swap_both = a_t && b_t;
                        let out_is_t = swap_trans || swap_both;
                        let mm_scale = multi_head_scale.get(&a_cname).copied().unwrap_or(1.0)
                            * multi_head_scale.get(&b_cname).copied().unwrap_or(1.0);
                        let mut out_heads = Vec::with_capacity(a_heads.len());
                        for (hi, (&ha, &hb)) in a_heads.iter().zip(b_heads.iter()).enumerate() {
                            let (lhs, rhs, ta, tb, phys_m, phys_n) = if swap_trans {
                                (hb, ha, true, false, n_out, m_out)
                            } else if swap_both {
                                (hb, ha, false, false, n_out, m_out)
                            } else {
                                (ha, hb, a_t, b_t, m_out, n_out)
                            };
                            let rhs_sh = graph.tensors[rhs.0].shape.clone();
                            let h_out_sh = if !tb && rhs_sh.len() == 4 && rhs_sh[2] * rhs_sh[3] == phys_n {
                                vec![1, phys_m, rhs_sh[2], rhs_sh[3]]
                            } else {
                                vec![1, phys_m, phys_n]
                            };
                            let oh = graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                h_out_sh,
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.add_node(
                                format!("{node_name}_h{hi}"),
                                GraphOp::MatMul {
                                    trans_a: ta,
                                    trans_b: tb,
                                    scale_mul: mm_scale,
                                },
                                vec![lhs, rhs],
                                vec![oh],
                            );
                            out_heads.push(oh);
                        }
                        multi_head.insert(out_cname, (out_heads, out_is_t));
                        continue;
                    }
                }

                // Static-weight MatMul(X, W_const [K, N]) -> 1x1 Conv.
                if let Some(w_tp) = inits.get(n.input[1].as_str()) {
                    let x_name = resolve_alias(&n.input[0], &alias_map);
                    let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    let w_dims: Vec<usize> = w_tp.dims.iter().map(|&d| d as usize).collect();
                    if w_dims.len() == 2 {
                        let (k_dim, n_dim) = (w_dims[0], w_dims[1]);
                        if transposed_3d.contains(&a_cname) {
                            let x_sh = &graph.tensors[x.0].shape;
                            let l_dim = if x_sh.len() == 4 { x_sh[2] * x_sh[3] } else { x_sh[2] };
                            graph.tensors[y.0].shape = vec![1, n_dim, 1, l_dim];
                            transposed_3d.insert(out_cname.clone());
                        }
                        let wf = extract_floats(w_tp);
                        let mut w_q = vec![0u8; n_dim * k_dim];
                        let mut w_scales = vec![0.0f32; n_dim];
                        for o in 0..n_dim {
                            let mut ma = 0.0f32;
                            for k in 0..k_dim {
                                ma = ma.max(wf[k * n_dim + o].abs());
                            }
                            let sc = (ma / 127.0).max(1e-7);
                            w_scales[o] = sc;
                            for k in 0..k_dim {
                                w_q[o * k_dim + k] =
                                    (wf[k * n_dim + o] / sc).round().clamp(-127.0, 127.0) as i8 as u8;
                            }
                        }
                        let in_sc = match graph.tensors[x.0].quant {
                            QuantParam::PerTensor { scale, .. } => scale,
                            _ => 1.0,
                        };
                        let w_tid = graph.add_tensor(
                            format!("{node_name}_mm_w"),
                            vec![n_dim, k_dim, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: w_scales.clone(),
                                zps: vec![0; n_dim],
                            },
                            TensorRole::Constant,
                            Some(w_q),
                        );
                        let b_tid = graph.add_tensor(
                            format!("{node_name}_mm_b"),
                            vec![n_dim],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: w_scales.iter().map(|&s| s * in_sc).collect(),
                                zps: vec![0; n_dim],
                            },
                            TensorRole::Constant,
                            Some(vec![0u8; n_dim * 4]),
                        );
                        graph.add_node(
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
                        continue;
                    }
                }

                // Dynamic 3D/4D single-head MatMul(A, B).
                let a_name = resolve_alias(&n.input[0], &alias_map);
                let b_name = resolve_alias(&n.input[1], &alias_map);
                let a = get_act(&mut graph, &a_name, TensorRole::Intermediate)?;
                let b = get_act(&mut graph, &b_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(
                    node_name,
                    GraphOp::MatMul {
                        trans_a: false,
                        trans_b: false,
                        scale_mul: 1.0,
                    },
                    vec![a, b],
                    vec![y],
                );
            }
            "ConvTranspose" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let w = get_quant_const(&mut graph, &n.input[1], true)?;
                let b = if n.input.len() > 2 && dq_by_out.contains_key(n.input[2].as_str()) {
                    get_quant_const(&mut graph, &n.input[2], false)?
                } else {
                    let oc = graph.tensors[w.0].shape[1];
                    let in_sc = match graph.tensors[x.0].quant {
                        QuantParam::PerTensor { scale, .. } => scale,
                        _ => 1.0,
                    };
                    let b_scales = match &graph.tensors[w.0].quant {
                        QuantParam::PerChannel { scales, .. } => {
                            scales.iter().map(|&ws| ws * in_sc).collect()
                        }
                        _ => vec![in_sc; oc],
                    };
                    graph.add_tensor(
                        format!("{node_name}_zero_b"),
                        vec![oc],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: b_scales,
                            zps: vec![0; oc],
                        },
                        TensorRole::Constant,
                        Some(vec![0u8; oc * 4]),
                    )
                };
                let grp = attr_int(n, "group", 1) as u32;
                let mut pads = attr_ints(n, "pads", &[0, 0, 0, 0]);
                let strides = attr_ints(n, "strides", &[1, 1]);
                let dil = attr_ints(n, "dilations", &[1, 1]);
                if pads.iter().all(|&v| v == 0) {
                    if let Some(ap) = attr_str(n, "auto_pad") {
                        if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                            let xsh = &graph.tensors[x.0].shape;
                            let ysh = &graph.tensors[y.0].shape;
                            let wsh = &graph.tensors[w.0].shape;
                            if xsh.len() == 4 && ysh.len() == 4 && wsh.len() == 4 {
                                let eff_kh = (wsh[2] as i64 - 1) * dil[0] + 1;
                                let eff_kw = (wsh[3] as i64 - 1) * dil[1] + 1;
                                let ph = ((ysh[2] as i64 - 1) * strides[0] + eff_kh - xsh[2] as i64).max(0);
                                let pw = ((ysh[3] as i64 - 1) * strides[1] + eff_kw - xsh[3] as i64).max(0);
                                let (pt, pl) = if ap == "SAME_LOWER" {
                                    ((ph + 1) / 2, (pw + 1) / 2)
                                } else {
                                    (ph / 2, pw / 2)
                                };
                                pads = vec![pt, pl, ph - pt, pw - pl];
                            }
                        }
                    }
                }
                graph.add_node(
                    node_name,
                    GraphOp::ConvTranspose {
                        stride: [strides[0] as u32, strides[1] as u32],
                        pads: [pads[0] as u32, pads[1] as u32, pads[2] as u32, pads[3] as u32],
                        group: grp,
                        dilation: [dil[0] as u32, dil[1] as u32],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
            }
            "AveragePool" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let k = attr_ints(n, "kernel_shape", &[1, 1]);
                let s = attr_ints(n, "strides", &[1, 1]);
                let p = attr_ints(n, "pads", &[0, 0, 0, 0]);
                graph.add_node(
                    node_name,
                    GraphOp::AvgPool {
                        kernel: [k[0] as u32, k[1] as u32],
                        stride: [s[0] as u32, s[1] as u32],
                        pads: [p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32],
                    },
                    vec![x],
                    vec![y],
                );
            }
            "MaxPool" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let k = attr_ints(n, "kernel_shape", &[1, 1]);
                let s = attr_ints(n, "strides", &[1, 1]);
                let mut p = attr_ints(n, "pads", &[0, 0, 0, 0]);
                if p.iter().all(|&v| v == 0) {
                    if let Some(ap) = attr_str(n, "auto_pad") {
                        if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                            let xsh = &graph.tensors[x.0].shape;
                            let ysh = &graph.tensors[y.0].shape;
                            let ph = ((ysh[2] as i64 - 1) * s[0] + k[0] - xsh[2] as i64).max(0);
                            let pw = ((ysh[3] as i64 - 1) * s[1] + k[1] - xsh[3] as i64).max(0);
                            let (pt, pl) = if ap == "SAME_LOWER" {
                                ((ph + 1) / 2, (pw + 1) / 2)
                            } else {
                                (ph / 2, pw / 2)
                            };
                            p = vec![pt, pl, ph - pt, pw - pl];
                        }
                    }
                }
                graph.add_node(
                    node_name,
                    GraphOp::MaxPool {
                        kernel: [k[0] as u32, k[1] as u32],
                        stride: [s[0] as u32, s[1] as u32],
                        pads: [p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32],
                    },
                    vec![x],
                    vec![y],
                );
            }
            "Concat" => {
                let mut ins = Vec::with_capacity(n.input.len());
                let mut packed_branches: Vec<(usize, usize, usize)> = Vec::new();
                for inp in &n.input {
                    if let Some(&p) = packed_4d.get(&canonical_act(inp)) {
                        packed_branches.push(p);
                    }
                    let resolved = resolve_alias(inp, &alias_map);
                    ins.push(get_act(&mut graph, &resolved, TensorRole::Intermediate)?);
                }
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let raw_axis = attr_int(n, "axis", 1) as i32;
                let y_rank = graph.tensors[y.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + y_rank } else { raw_axis };

                if packed_branches.len() == ins.len() && !packed_branches.is_empty() && axis == 2 {
                    // Interleave packed `(K, M_i, S)` branches along M into `[1, K * sum(M_i), S]`.
                    let k_dim = packed_branches[0].0;
                    let s_dim = packed_branches[0].2;
                    let m_tot: usize = packed_branches.iter().map(|p| p.1).sum();
                    let c_tot = k_dim * m_tot;
                    graph.tensors[y.0].shape = vec![1, c_tot, s_dim];
                    packed_4d.insert(canonical_act(&n.output[0]), (k_dim, m_tot, s_dim));

                    let y_dtype = graph.tensors[y.0].dtype;
                    let y_quant = graph.tensors[y.0].quant.clone();
                    let ws = 1.0f32 / 127.0f32;
                    let mut m_off = 0usize;
                    let mut scattered = Vec::with_capacity(ins.len());
                    for (bi, (&in_tid, &(_, m_i, _))) in
                        ins.iter().zip(packed_branches.iter()).enumerate()
                    {
                        let c_in = k_dim * m_i;
                        let in_sc = match &graph.tensors[in_tid.0].quant {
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
                        let w_tid = graph.add_tensor(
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
                        let b_tid = graph.add_tensor(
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
                        let sc_out = graph.add_tensor(
                            format!("{node_name}_pcat{bi}_out"),
                            vec![1, c_tot, s_dim],
                            y_dtype,
                            y_quant.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        graph.add_node(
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
                            graph.add_tensor(
                                format!("{node_name}_psum{ai}"),
                                vec![1, c_tot, s_dim],
                                y_dtype,
                                y_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            )
                        };
                        graph.add_node(
                            format!("{node_name}_psum{ai}"),
                            GraphOp::Add,
                            vec![acc, rhs],
                            vec![add_out],
                        );
                        acc = add_out;
                    }
                } else {
                    graph.add_node(node_name, GraphOp::Concat { axis }, ins, vec![y]);
                }
            }
            "Resize" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let out_cname = canonical_act(&n.output[0]);
                let xsh = graph.tensors[x.0].shape.clone();
                let ysh = shapes
                    .get(out_cname.as_str())
                    .or_else(|| shapes.get(n.output[0].as_str()))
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
                    alias_map.insert(out_cname, x_name);
                    continue;
                }
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(
                    node_name,
                    GraphOp::ResizeNearest {
                        scale_h: sh,
                        scale_w: sw,
                    },
                    vec![x],
                    vec![y],
                );
            }
            _ => bail!("Unsupported ONNX operator: {ot}"),
        }
    }

    for ovi in &og.output {
        let oname = ovi.name();
        let resolved = resolve_alias(oname, &alias_map);
        let out_tid = get_act(&mut graph, &resolved, TensorRole::Output)?;
        graph.tensors[out_tid.0].role = TensorRole::Output;
        if !graph.outputs.contains(&out_tid) {
            graph.outputs.push(out_tid);
        }
        if oname == out_name {
            graph.tensors[out_tid.0].name = out_name.to_string();
        }
    }
    graph.tensors[in_tid.0].name = in_name.to_string();
    Ok(graph)
}
