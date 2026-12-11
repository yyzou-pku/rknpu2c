//! Pure Rust QDQ ONNX loader using `prost`-generated protobuf types.

use crate::frontend::quantize::{quantize_float_onnx, CalibMethod, CalibResult};
use crate::ir::graph::{ActKind, DType, Graph, GraphOp, QuantParam, TensorId, TensorRole, ValueRange};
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
        return Some(dims);
    }
    None
}

pub fn load_onnx_to_graph(
    in_path: &Path,
    cal_npy: Option<&Path>,
    cal_method: CalibMethod,
    save_qdq: Option<&Path>,
    override_shape: Option<&[usize]>,
    diag_quant: bool,
    equalize: bool,
    ibc: bool,
) -> Result<Graph> {
    let mut model = decode_model(in_path)?;

    let mut calib_opt: Option<CalibResult> = None;
    if !is_qdq_model(&model) {
        let g = model.graph.as_ref().ok_or_else(|| anyhow!("ONNX model has no graph"))?;
        let in_vi = g.input.first().ok_or_else(|| anyhow!("ONNX graph has no inputs"))?;
        let in_shape = override_shape
            .map(|s| s.to_vec())
            .or_else(|| vi_shape(in_vi).filter(|s| !s.is_empty()))
            .unwrap_or_else(|| vec![1, 1, 128, 128]);
        let (qdq_model, calib) = quantize_float_onnx(
            model,
            cal_npy,
            cal_method,
            &in_shape,
            override_shape,
            save_qdq,
            diag_quant,
            equalize,
            ibc,
        )?;
        model = qdq_model;
        calib_opt = Some(calib);
    }

    let mut graph = load_qdq_proto_to_graph(&model)?;
    if let Some(calib) = calib_opt {
        for t in &mut graph.tensors {
            if let Some(&(lo, hi)) = calib.ranges.get(&t.name) {
                t.qmeta.calib_range = Some(ValueRange::new(lo, hi));
            }
            if let Some(&(lo, hi)) = calib.observed_ranges.get(&t.name) {
                t.qmeta.observed_range = Some(ValueRange::new(lo, hi));
            }
            if calib.symmetric_tensors.contains(&t.name) {
                t.qmeta.symmetric = true;
            }
            if calib.locked_tensors.contains(&t.name)
                || matches!(t.role, TensorRole::Input | TensorRole::Output)
            {
                t.qmeta.locked = true;
            }
        }
        // Propagate calibrated LayerNormalization per-token `var_max` into `GraphOp::LayerNorm`.
        if !calib.ln_var_max.is_empty() {
            for n in &mut graph.nodes {
                if let GraphOp::LayerNorm { var_max, .. } = &mut n.op {
                    if var_max.is_none() {
                        if let Some(&out_tid) = n.outputs.first() {
                            if let Some(&vm) = calib.ln_var_max.get(&graph.tensors[out_tid.0].name) {
                                *var_max = Some(vm);
                            }
                        }
                    }
                }
            }
        }
    } else {
        for t in &mut graph.tensors {
            if matches!(t.role, TensorRole::Input | TensorRole::Output) {
                t.qmeta.locked = true;
            }
        }
    }
    Ok(graph)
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
    let mut in_tids: Vec<(TensorId, String)> = Vec::with_capacity(og.input.len());
    for ivi in &og.input {
        let iname = ivi.name();
        if let Ok(tid) = get_act(&mut graph, iname, TensorRole::Input) {
            graph.tensors[tid.0].role = TensorRole::Input;
            graph.inputs.push(tid);
            in_tids.push((tid, iname.to_string()));
        }
    }
    if graph.inputs.is_empty() {
        let in_tid = get_act(&mut graph, in_name, TensorRole::Input)?;
        graph.inputs.push(in_tid);
        in_tids.push((in_tid, in_name.to_string()));
    }

    // Pre-scan standard 5-node ONNX GELU subgraphs:
    //   Div(x, sqrt2) -> Erf -> Add(_, 1.0) -> Mul(x, _) -> Mul(_, 0.5)
    let mut gelu_skip_nodes: HashSet<usize> = HashSet::new();
    let mut gelu_emit_at: HashMap<usize, String> = HashMap::new();
    let mut hswish_emit_at: HashMap<usize, String> = HashMap::new();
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

        // Pre-scan 4-node Paddle/ONNX HardSwish subgraphs:
        //   Add(x, 3.0) -> Clip(_, 0.0, 6.0) -> Mul(x, _) -> Div(_, 6.0)
        // Fusing avoids 4 separate INT8 ops (including the 6x-inflated Mul(x, Clip(x+3)))
        // and lowers cleanly into Conv+HardSwish LUT.
        let scalar_const_val = |raw: &str| -> Option<f32> {
            let tp = inits.get(raw).copied().or_else(|| {
                dq_by_out
                    .get(raw)
                    .and_then(|dq| inits.get(dq.input[0].as_str()).copied())
            })?;
            let vals = extract_floats(tp);
            (vals.len() == 1).then(|| vals[0])
        };
        for (div_idx, div_n) in og.node.iter().enumerate() {
            if div_n.op_type() != "Div" || div_n.input.len() != 2 {
                continue;
            }
            if !scalar_const_val(&div_n.input[1]).is_some_and(|v| (v - 6.0).abs() < 1e-3) {
                continue;
            }
            let Some(&mul_idx) = prod_idx.get(&canonical_act(&div_n.input[0])) else { continue };
            let mul_n = &og.node[mul_idx];
            if mul_n.op_type() != "Mul" || mul_n.input.len() != 2 {
                continue;
            }
            for (xi, ci) in [(0, 1), (1, 0)] {
                let x_raw = &mul_n.input[xi];
                let c_raw = &mul_n.input[ci];
                let Some(&clip_idx) = prod_idx.get(&canonical_act(c_raw)) else { continue };
                let clip_n = &og.node[clip_idx];
                if clip_n.op_type() != "Clip" || clip_n.input.is_empty() {
                    continue;
                }
                let Some(&add_idx) = prod_idx.get(&canonical_act(&clip_n.input[0])) else { continue };
                let add_n = &og.node[add_idx];
                if add_n.op_type() != "Add" || add_n.input.len() != 2 {
                    continue;
                }
                let add_matches = (canonical_act(&add_n.input[0]) == canonical_act(x_raw)
                    && scalar_const_val(&add_n.input[1]).is_some_and(|v| (v - 3.0).abs() < 1e-3))
                    || (canonical_act(&add_n.input[1]) == canonical_act(x_raw)
                        && scalar_const_val(&add_n.input[0])
                            .is_some_and(|v| (v - 3.0).abs() < 1e-3));
                if add_matches {
                    gelu_skip_nodes.insert(add_idx);
                    gelu_skip_nodes.insert(clip_idx);
                    gelu_skip_nodes.insert(mul_idx);
                    hswish_emit_at.insert(div_idx, x_raw.clone());
                    break;
                }
            }
        }
    }

    // Pre-scan standard 9-node ONNX LayerNorm subgraphs:
    //   ReduceMean(x) -> Sub(x, mu) -> Pow(_, 2) -> ReduceMean(_) -> Add(_, eps)
    //   -> Sqrt(_) -> Div(sub, _) -> Mul(_, gamma) -> Add(_, beta)
    let mut ln_skip_nodes: HashSet<usize> = HashSet::new();
    let mut ln_emit_at: HashMap<usize, (String, String, String, f32, Option<f32>)> = HashMap::new();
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
            let cal_var_max = qparams_of(&canonical_act(&og.node[rm2_idx].output[0]))
                .or_else(|_| qparams_of(&og.node[rm2_idx].output[0]))
                .ok()
                .map(|(sc, zp)| ((127 - zp).max(1) as f32) * sc * 1.25)
                .filter(|v| v.is_finite() && *v > 0.0);
            ln_emit_at.insert(
                add_b_idx,
                (sub_n.input[0].clone(), gamma_name, beta_name, eps, cal_var_max),
            );
        }
    }

    // Pre-scan dead shape-computation subgraphs (Shape -> Gather/Unsqueeze/Concat/Cast/ConstantOfShape/Equal/Where -> Reshape.shape / Resize.sizes)
    // since all tensor shapes are already statically resolved.
    let mut shape_only_tensors: HashSet<String> = HashSet::new();
    let mut shape_only_nodes: HashSet<usize> = HashSet::new();
    let out_name_set: HashSet<&str> = og.output.iter().map(|o| o.name()).collect();
    let const_node_outs: HashSet<String> = og
        .node
        .iter()
        .filter(|n| n.op_type() == "Constant")
        .flat_map(|n| n.output.iter().map(|o| canonical_act(o)))
        .collect();
    for (idx, n) in og.node.iter().enumerate() {
        let op = n.op_type();
        if matches!(op, "QuantizeLinear" | "DequantizeLinear" | "Constant") {
            continue;
        }
        let all_non_float_out = !n.output.is_empty()
            && !n.input.iter().any(|i| {
                let c = canonical_act(i);
                shapes.contains_key(c.as_str())
                    || shapes.contains_key(i.as_str())
                    || dq_by_out.contains_key(i.as_str())
                    || q_by_in.contains_key(i.as_str())
            })
            && n.output.iter().all(|o| {
                let c = canonical_act(o);
                !shapes.contains_key(c.as_str())
                    && !shapes.contains_key(o.as_str())
                    && !out_name_set.contains(o.as_str())
                    && !dq_by_out.contains_key(o.as_str())
                    && !q_by_in.contains_key(o.as_str())
            });
        if op == "Shape"
            || (all_non_float_out
                && matches!(
                    op,
                    "Gather"
                        | "Unsqueeze"
                        | "Squeeze"
                        | "Slice"
                        | "Concat"
                        | "Reshape"
                        | "Cast"
                        | "Floor"
                        | "Add"
                        | "Sub"
                        | "Mul"
                        | "Div"
                        | "Equal"
                        | "Where"
                        | "ConstantOfShape"
                ))
        {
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
                | "Reshape"
                | "Cast"
                | "Floor"
                | "Add"
                | "Sub"
                | "Mul"
                | "Div"
                | "Equal"
                | "Where"
                | "ConstantOfShape"
        ) && !n.input.is_empty()
            && n.input
                .iter()
                .any(|i| shape_only_tensors.contains(&canonical_act(i)))
            && n.input.iter().all(|i| {
                let c = canonical_act(i);
                i.is_empty()
                    || shape_only_tensors.contains(&c)
                    || inits.contains_key(i.as_str())
                    || const_node_outs.contains(&c)
            })
        {
            shape_only_nodes.insert(idx);
            for o in &n.output {
                shape_only_tensors.insert(canonical_act(o));
            }
        }
    }

    // Pre-scan PyTorch MaxPool3d channel-stride export pattern (LPRNet):
    //   t1: Transpose([0,3,2,1]) -> mp: MaxPool(1x1, pads=0, strides=[1, s]) -> t2: Transpose([0,3,2,1])
    let mut ch_subsample_skip: HashSet<usize> = HashSet::new();
    let mut ch_subsample_emit: HashMap<usize, (String, usize)> = HashMap::new();
    // Pre-scan channels-last detection-head pattern (RetinaFace):
    //   t: Transpose([0,2,3,1]) ([1, A*K, H, W]) -> r: Reshape ([1, H*W*A, K])
    let mut nhwc_reshape_skip: HashSet<usize> = HashSet::new();
    let mut nhwc_reshape_emit: HashMap<usize, (String, usize, usize, usize, usize)> = HashMap::new();
    // Pre-scan Transformer multi-head split & merge patterns (Whisper, Lite-Transformer):
    let mut mha_split_skip: HashSet<usize> = HashSet::new();
    let mut mha_split_emit: HashMap<usize, (String, usize, usize, usize, bool)> = HashMap::new();
    let mut mha_merge_skip: HashSet<usize> = HashSet::new();
    let mut mha_merge_emit: HashMap<usize, (String, usize, usize)> = HashMap::new();
    // Pre-scan YOLO-World patterns (MaxSigmoidAttn, 5D broadcast gate Mul, DFL head):
    let mut yw_skip: HashSet<usize> = HashSet::new();
    let mut yw_attn_emit: HashMap<usize, (String, String, usize, usize, usize, usize, usize)> = HashMap::new();
    let mut yw_gate_emit: HashMap<usize, (String, String, usize, usize)> = HashMap::new();
    let mut yw_dfl_emit: HashMap<usize, (String, usize, usize, Vec<f32>, usize, usize)> = HashMap::new();
    {
        let mut prod_idx: HashMap<String, usize> = HashMap::new();
        let mut real_uses: HashMap<String, usize> = HashMap::new();
        for (idx, n) in og.node.iter().enumerate() {
            if matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear")
                || shape_only_nodes.contains(&idx)
            {
                continue;
            }
            for o in &n.output {
                prod_idx.insert(canonical_act(o), idx);
            }
            for i in &n.input {
                if !i.is_empty() {
                    *real_uses.entry(canonical_act(i)).or_insert(0) += 1;
                }
            }
        }
        // 1) Channel subsample
        for (t2_idx, t2) in og.node.iter().enumerate() {
            if t2.op_type() != "Transpose" || attr_ints(t2, "perm", &[]) != [0, 3, 2, 1] {
                continue;
            }
            let mp_key = canonical_act(&t2.input[0]);
            if real_uses.get(&mp_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&mp_idx) = prod_idx.get(&mp_key) else { continue };
            let mp = &og.node[mp_idx];
            if mp.op_type() != "MaxPool" { continue; }
            let ks = attr_ints(mp, "kernel_shape", &[]);
            let pads = attr_ints(mp, "pads", &[0, 0, 0, 0]);
            let strides = attr_ints(mp, "strides", &[1, 1]);
            if ks != [1, 1] || pads.iter().any(|&p| p != 0) || strides.len() != 2 || strides[0] != 1 {
                continue;
            }
            let t1_key = canonical_act(&mp.input[0]);
            if real_uses.get(&t1_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&t1_idx) = prod_idx.get(&t1_key) else { continue };
            let t1 = &og.node[t1_idx];
            if t1.op_type() != "Transpose" || attr_ints(t1, "perm", &[]) != [0, 3, 2, 1] {
                continue;
            }
            ch_subsample_skip.insert(t1_idx);
            ch_subsample_skip.insert(mp_idx);
            ch_subsample_emit.insert(t2_idx, (t1.input[0].clone(), strides[1].max(1) as usize));
        }
        // 2) NHWC Reshape detection head
        for (r_idx, r) in og.node.iter().enumerate() {
            if r.op_type() != "Reshape" || r.input.is_empty() { continue; }
            let t_key = canonical_act(&r.input[0]);
            if real_uses.get(&t_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&t_idx) = prod_idx.get(&t_key) else { continue };
            let t = &og.node[t_idx];
            if t.op_type() != "Transpose" || attr_ints(t, "perm", &[]) != [0, 2, 3, 1] { continue; }
            let in_key = canonical_act(&t.input[0]);
            let out_key = canonical_act(&r.output[0]);
            let Some(x_sh) = shapes.get(in_key.as_str()).or_else(|| shapes.get(t.input[0].as_str())) else { continue };
            let Some(y_sh) = shapes.get(out_key.as_str()).or_else(|| shapes.get(r.output[0].as_str())) else { continue };
            if x_sh.len() == 4 && y_sh.len() == 3 && x_sh[0] == 1 && y_sh[0] == 1 {
                let (c_in, h, w) = (x_sh[1], x_sh[2], x_sh[3]);
                let (n_out, k_out) = (y_sh[1], y_sh[2]);
                if k_out > 0 && c_in % k_out == 0 {
                    let a_cnt = c_in / k_out;
                    if a_cnt * h * w == n_out && (a_cnt == 1 || k_out <= 16) {
                        nhwc_reshape_skip.insert(t_idx);
                        nhwc_reshape_emit.insert(r_idx, (t.input[0].clone(), h, w, a_cnt, k_out));
                    }
                }
            }
        }
        // 3) MHA split & merge
        for (tr_idx, tr) in og.node.iter().enumerate() {
            if tr.op_type() != "Transpose" || tr.input.is_empty() { continue; }
            let perm: Vec<i64> = attr_ints(tr, "perm", &[]);
            let r_key = canonical_act(&tr.input[0]);
            if real_uses.get(&r_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&r_idx) = prod_idx.get(&r_key) else { continue };
            let r = &og.node[r_idx];
            if r.op_type() != "Reshape" { continue; }
            let in_sh = shapes.get(canonical_act(&r.input[0]).as_str()).or_else(|| shapes.get(r.input[0].as_str()));
            let mid_sh = shapes.get(r_key.as_str()).or_else(|| shapes.get(tr.input[0].as_str()));
            let (Some(xsh), Some(msh)) = (in_sh, mid_sh) else { continue };
            if xsh.len() == 3 && msh.len() == 4 && xsh[0] == 1 && msh[0] == 1
                && xsh[1] == msh[1] && xsh[2] == msh[2] * msh[3]
                && (perm == [0, 2, 1, 3] || perm == [0, 2, 3, 1])
            {
                mha_split_skip.insert(r_idx);
                mha_split_emit.insert(tr_idx, (r.input[0].clone(), msh[2], msh[3], msh[1], perm == [0, 2, 1, 3]));
            } else if xsh.len() == 3 && msh.len() == 3 && xsh[1] == 1
                && xsh[0] == msh[0] && xsh[2] == msh[1] * msh[2]
                && (perm == [1, 0, 2] || perm == [1, 2, 0])
            {
                mha_split_skip.insert(r_idx);
                mha_split_emit.insert(tr_idx, (r.input[0].clone(), msh[1], msh[2], msh[0], perm == [1, 0, 2]));
            }
        }
        for (r_idx, r) in og.node.iter().enumerate() {
            if r.op_type() != "Reshape" || r.input.is_empty() || mha_split_skip.contains(&r_idx) { continue; }
            let t_key = canonical_act(&r.input[0]);
            if real_uses.get(&t_key).copied().unwrap_or(0) != 1 { continue; }
            let Some(&t_idx) = prod_idx.get(&t_key) else { continue };
            let t = &og.node[t_idx];
            if t.op_type() != "Transpose" || mha_split_emit.contains_key(&t_idx) { continue; }
            let perm: Vec<i64> = attr_ints(t, "perm", &[]);
            let in_sh = shapes.get(canonical_act(&t.input[0]).as_str()).or_else(|| shapes.get(t.input[0].as_str()));
            let out_sh = shapes.get(canonical_act(&r.output[0]).as_str()).or_else(|| shapes.get(r.output[0].as_str()));
            let (Some(ish), Some(osh)) = (in_sh, out_sh) else { continue };
            if ish.len() == 4 && osh.len() == 3 && perm == [0, 2, 1, 3]
                && ish[0] == 1 && osh[0] == 1 && ish[2] == osh[1] && ish[1] * ish[3] == osh[2]
                && osh[1] > 64
            {
                // Keep 3D physical `[1, C, T]` for long sequences (Whisper T=1000) so CBUF tiles along H;
                // short sequences (PP-OCRv6 T=40) use upstream's `[1, C, 1, T]` path.
                mha_merge_skip.insert(t_idx);
                mha_merge_emit.insert(r_idx, (t.input[0].clone(), osh[1], osh[2]));
            } else if ish.len() == 3 && osh.len() == 3 && perm == [1, 0, 2]
                && osh[1] == 1 && ish[1] == osh[0] && ish[0] * ish[2] == osh[2]
            {
                mha_merge_skip.insert(t_idx);
                mha_merge_emit.insert(r_idx, (t.input[0].clone(), osh[0], osh[2]));
            }
        }
        // 4) YOLO-World MaxSigmoidAttn, 5D gate Mul, DFL head
        for (rm_idx, rm) in og.node.iter().enumerate() {
            if rm.op_type() != "ReduceMax" || rm.input.is_empty() { continue; }
            let Some(&es_idx) = prod_idx.get(&canonical_act(&rm.input[0])) else { continue };
            let es = &og.node[es_idx];
            if es.op_type() != "Einsum" || es.input.len() != 2 || attr_str(es, "equation") != Some("bmchw,bnmc->bmhwn") { continue; }
            let (Some(&rf_idx), Some(&rg_idx)) = (prod_idx.get(&canonical_act(&es.input[0])), prod_idx.get(&canonical_act(&es.input[1]))) else { continue };
            let (rf, rg) = (&og.node[rf_idx], &og.node[rg_idx]);
            if rf.op_type() != "Reshape" || rg.op_type() != "Reshape" { continue; }
            let fsh = shapes.get(canonical_act(&es.input[0]).as_str()).or_else(|| shapes.get(es.input[0].as_str()));
            let gsh = shapes.get(canonical_act(&es.input[1]).as_str()).or_else(|| shapes.get(es.input[1].as_str()));
            if let (Some(fs), Some(gs)) = (fsh, gsh) {
                if fs.len() == 5 && gs.len() == 4 && fs[1] == gs[2] && fs[2] == gs[3] {
                    yw_skip.insert(rf_idx);
                    yw_skip.insert(rg_idx);
                    yw_skip.insert(es_idx);
                    yw_attn_emit.insert(rm_idx, (rf.input[0].clone(), rg.input[0].clone(), fs[1], fs[2], gs[1], fs[3], fs[4]));
                }
            }
        }
        for (ro_idx, ro) in og.node.iter().enumerate() {
            if ro.op_type() != "Reshape" || ro.input.is_empty() { continue; }
            let Some(&mul_idx) = prod_idx.get(&canonical_act(&ro.input[0])) else { continue };
            let mul = &og.node[mul_idx];
            if mul.op_type() != "Mul" || mul.input.len() != 2 { continue; }
            let (Some(&ri_idx), Some(&us_idx)) = (prod_idx.get(&canonical_act(&mul.input[0])), prod_idx.get(&canonical_act(&mul.input[1]))) else { continue };
            let (ri, us) = (&og.node[ri_idx], &og.node[us_idx]);
            if ri.op_type() == "Reshape" && us.op_type() == "Unsqueeze" {
                let rsh = shapes.get(canonical_act(&mul.input[0]).as_str()).or_else(|| shapes.get(mul.input[0].as_str()));
                let ush = shapes.get(canonical_act(&mul.input[1]).as_str()).or_else(|| shapes.get(mul.input[1].as_str()));
                if let (Some(rs), Some(us_s)) = (rsh, ush) {
                    if rs.len() == 5 && us_s.len() == 5 && rs[1] == us_s[1] && us_s[2] == 1 {
                        yw_skip.insert(ri_idx);
                        yw_skip.insert(us_idx);
                        yw_skip.insert(mul_idx);
                        yw_gate_emit.insert(ro_idx, (ri.input[0].clone(), us.input[0].clone(), rs[1], rs[2]));
                    }
                }
            }
        }
        for (ro_idx, ro) in og.node.iter().enumerate() {
            if ro.op_type() != "Reshape" || ro.input.is_empty() { continue; }
            let Some(&t2_idx) = prod_idx.get(&canonical_act(&ro.input[0])) else { continue };
            let t2 = &og.node[t2_idx];
            if t2.op_type() != "Transpose" || attr_ints(t2, "perm", &[]) != [0, 2, 1] { continue; }
            let Some(&sq_idx) = prod_idx.get(&canonical_act(&t2.input[0])) else { continue };
            let sq = &og.node[sq_idx];
            if sq.op_type() != "Squeeze" { continue; }
            let Some(&mm_idx) = prod_idx.get(&canonical_act(&sq.input[0])) else { continue };
            let mm = &og.node[mm_idx];
            if mm.op_type() != "MatMul" || mm.input.len() != 2 { continue; }
            let Some(w_tp) = inits.get(mm.input[1].as_str()) else { continue };
            let w_vals = extract_floats(w_tp);
            let Some(&sm_idx) = prod_idx.get(&canonical_act(&mm.input[0])) else { continue };
            let sm = &og.node[sm_idx];
            if sm.op_type() != "Softmax" || attr_int(sm, "axis", -1) != 3 { continue; }
            let Some(&t1_idx) = prod_idx.get(&canonical_act(&sm.input[0])) else { continue };
            let t1 = &og.node[t1_idx];
            if t1.op_type() != "Transpose" || attr_ints(t1, "perm", &[]) != [0, 3, 1, 2] { continue; }
            let Some(&r1_idx) = prod_idx.get(&canonical_act(&t1.input[0])) else { continue };
            let r1 = &og.node[r1_idx];
            if r1.op_type() != "Reshape" { continue; }
            let xsh = shapes.get(canonical_act(&r1.input[0]).as_str()).or_else(|| shapes.get(r1.input[0].as_str()));
            let r1sh = shapes.get(canonical_act(&r1.output[0]).as_str()).or_else(|| shapes.get(r1.output[0].as_str()));
            if let (Some(xs), Some(r1s)) = (xsh, r1sh) {
                if xs.len() == 4 && r1s.len() == 4 && r1s[1] * r1s[2] == xs[1] && w_vals.len() == r1s[2] {
                    for s in [r1_idx, t1_idx, sm_idx, mm_idx, sq_idx, t2_idx] { yw_skip.insert(s); }
                    yw_dfl_emit.insert(ro_idx, (r1.input[0].clone(), r1s[1], r1s[2], w_vals, xs[2], xs[3]));
                }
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
    // Pre-scan `ReduceL2(x, axes=[-1]) -> Div(x, norm)` (L2 normalization, e.g. CLIP image_embeds).
    let mut l2norm_skip: HashSet<usize> = HashSet::new();
    let mut l2norm_emit: HashMap<usize, String> = HashMap::new();
    for (div_idx, n) in og.node.iter().enumerate() {
        if n.op_type() != "Div" || n.input.len() != 2 {
            continue;
        }
        let x_key = canonical_act(&n.input[0]);
        let d_key = canonical_act(&n.input[1]);
        if let Some((rl2_idx, rl2)) = og.node.iter().enumerate().find(|(_, m)| {
            m.op_type() == "ReduceL2"
                && !m.output.is_empty()
                && canonical_act(&m.output[0]) == d_key
                && !m.input.is_empty()
                && canonical_act(&m.input[0]) == x_key
        }) {
            let axes = attr_ints(rl2, "axes", &[-1]);
            if axes == [-1] || axes == [1] {
                l2norm_skip.insert(rl2_idx);
                l2norm_emit.insert(div_idx, n.input[0].clone());
            }
        }
    }

    let mut transposed_3d: HashSet<String> = HashSet::new();
    let mut transposed_3d_cache: HashMap<TensorId, TensorId> = HashMap::new();
    let mut scalar_const_override: HashMap<String, f32> = HashMap::new();
    let mut const_tensor_override: HashMap<String, (Vec<f32>, Vec<usize>)> = HashMap::new();
    // 5D QKV view `[1, L, 3, H, D]` (and its `[3, 1, H, L, D]` transpose) backed by physical `[1, 3*H*D, 1, L]`.
    let mut qkv_5d: HashMap<String, (TensorId, usize, usize, usize, usize)> = HashMap::new();
    // TinyViT/Swin 2D window-partition views backed by physical `[1, C, H, W]` (`transposed_3d`):
    // - `win_6d`: `(gh, ws_h, gw, ws_w, is_partitioned)` for `[1, gh, ws_h, gw, ws_w, C]` <-> `[1, gh, gw, ws_h, ws_w, C]`
    // - `win_partition`: `(gh, gw, ws_h, ws_w)` for `[gh*gw, ws_h*ws_w, C]`
    // - `win_qkv_4d`: `(gh, gw, ws_h, ws_w, h_heads, m_dim)` for `[gh*gw, ws_h*ws_w, H, M]`
    // - `win_multi_head`: `(gh, gw, ws_h, ws_w, h_heads)` on `multi_head` with `gh*gw*h_heads` slices
    let mut win_6d: HashMap<String, (usize, usize, usize, usize, bool)> = HashMap::new();
    let mut win_partition: HashMap<String, (usize, usize, usize, usize)> = HashMap::new();
    let mut win_qkv_4d: HashMap<String, (usize, usize, usize, usize, usize, usize)> = HashMap::new();
    let mut win_multi_head: HashMap<String, (usize, usize, usize, usize, usize)> = HashMap::new();
    // Batched `[B, C, H, W]` (`B > 1`) tensors unrolled as B independent `[1, C, H, W]` tensors sharing weights.
    let mut batched_tensors: HashMap<String, Vec<TensorId>> = HashMap::new();

    // Pre-scan 1D audio STFT -> ComplexAbs -> Mel -> Log subgraph (e.g. YamNet):
    //   Reshape([1,L]) -> Pad -> Slice -> Reshape([R,F]) -> Gather([T,K]) -> Reshape([T,K*F])
    //   -> Mul(hann) -> Pad(fft) -> Transpose -> MatMul(rfft[2,B,fft]) -> Transpose
    //   -> {Gather(0)->Pow(2) + Gather(1)->Pow(2)} -> Squeeze -> Sqrt -> Gemm(mel) -> Log
    struct StftMelDesc {
        x_raw: String,
        rfft_raw: String,
        hann_raw: String,
        sqrt_out: String,
        gemm_idx: usize,
        frame_len: usize,
        win_steps: usize,
        hop_steps: usize,
        n_frames: usize,
    }
    let mut stft_skip: HashSet<usize> = HashSet::new();
    let mut stft_emit: HashMap<usize, StftMelDesc> = HashMap::new();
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
        for (log_idx, log_n) in og.node.iter().enumerate() {
            if log_n.op_type() != "Log" || log_n.input.is_empty() {
                continue;
            }
            let Some(&gemm_idx) = prod_idx.get(&canonical_act(&log_n.input[0])) else { continue };
            let gemm_n = &og.node[gemm_idx];
            if gemm_n.op_type() != "Gemm" || gemm_n.input.len() < 2 {
                continue;
            }
            let Some(&sqrt_idx) = prod_idx.get(&canonical_act(&gemm_n.input[0])) else { continue };
            let sqrt_n = &og.node[sqrt_idx];
            if sqrt_n.op_type() != "Sqrt" {
                continue;
            }
            let Some(&sqz_idx) = prod_idx.get(&canonical_act(&sqrt_n.input[0])) else { continue };
            let sqz_n = &og.node[sqz_idx];
            if sqz_n.op_type() != "Squeeze" {
                continue;
            }
            let Some(&add_idx) = prod_idx.get(&canonical_act(&sqz_n.input[0])) else { continue };
            let add_n = &og.node[add_idx];
            if add_n.op_type() != "Add" || add_n.input.len() != 2 {
                continue;
            }
            let Some(&pow0_idx) = prod_idx.get(&canonical_act(&add_n.input[0])) else { continue };
            let Some(&pow1_idx) = prod_idx.get(&canonical_act(&add_n.input[1])) else { continue };
            let (pow0, pow1) = (&og.node[pow0_idx], &og.node[pow1_idx]);
            if pow0.op_type() != "Pow" || pow1.op_type() != "Pow" {
                continue;
            }
            let Some(&g0_idx) = prod_idx.get(&canonical_act(&pow0.input[0])) else { continue };
            let Some(&g1_idx) = prod_idx.get(&canonical_act(&pow1.input[0])) else { continue };
            let (g0, g1) = (&og.node[g0_idx], &og.node[g1_idx]);
            if g0.op_type() != "Gather" || g1.op_type() != "Gather" {
                continue;
            }
            if canonical_act(&g0.input[0]) != canonical_act(&g1.input[0]) {
                continue;
            }
            let Some(&tr2_idx) = prod_idx.get(&canonical_act(&g0.input[0])) else { continue };
            let tr2 = &og.node[tr2_idx];
            if tr2.op_type() != "Transpose" {
                continue;
            }
            let Some(&mm_idx) = prod_idx.get(&canonical_act(&tr2.input[0])) else { continue };
            let mm = &og.node[mm_idx];
            if mm.op_type() != "MatMul" || mm.input.len() != 2 || !inits.contains_key(mm.input[0].as_str()) {
                continue;
            }
            let Some(&tr1_idx) = prod_idx.get(&canonical_act(&mm.input[1])) else { continue };
            let tr1 = &og.node[tr1_idx];
            if tr1.op_type() != "Transpose" {
                continue;
            }
            let Some(&pad2_idx) = prod_idx.get(&canonical_act(&tr1.input[0])) else { continue };
            let pad2 = &og.node[pad2_idx];
            if pad2.op_type() != "Pad" {
                continue;
            }
            let Some(&mul_idx) = prod_idx.get(&canonical_act(&pad2.input[0])) else { continue };
            let mul_n = &og.node[mul_idx];
            if mul_n.op_type() != "Mul" || mul_n.input.len() != 2 {
                continue;
            }
            let (rs3_raw, hann_raw) = if inits.contains_key(mul_n.input[1].as_str()) {
                (&mul_n.input[0], mul_n.input[1].clone())
            } else if inits.contains_key(mul_n.input[0].as_str()) {
                (&mul_n.input[1], mul_n.input[0].clone())
            } else {
                continue;
            };
            let Some(&rs3_idx) = prod_idx.get(&canonical_act(rs3_raw)) else { continue };
            let rs3 = &og.node[rs3_idx];
            if rs3.op_type() != "Reshape" {
                continue;
            }
            let Some(&gfr_idx) = prod_idx.get(&canonical_act(&rs3.input[0])) else { continue };
            let gfr = &og.node[gfr_idx];
            if gfr.op_type() != "Gather" || gfr.input.len() < 2 {
                continue;
            }
            let Some(idx_tp) = inits.get(gfr.input[1].as_str()) else { continue };
            let idx_dims: Vec<usize> = idx_tp.dims.iter().map(|&d| d as usize).collect();
            let idx_vals = extract_ints(idx_tp);
            if idx_dims.len() != 2 || idx_dims[0] < 2 || idx_dims[1] < 2 {
                continue;
            }
            let (n_frames, win_steps) = (idx_dims[0], idx_dims[1]);
            let hop_steps = (idx_vals[win_steps] - idx_vals[0]).max(1) as usize;
            let Some(&rs1_idx) = prod_idx.get(&canonical_act(&gfr.input[0])) else { continue };
            let rs1 = &og.node[rs1_idx];
            if rs1.op_type() != "Reshape" {
                continue;
            }
            let rs1_sh = shapes
                .get(canonical_act(&rs1.output[0]).as_str())
                .cloned()
                .unwrap_or_default();
            if rs1_sh.len() != 2 || rs1_sh[1] % 16 != 0 {
                continue;
            }
            let frame_len = rs1_sh[1];
            let Some(&sl_idx) = prod_idx.get(&canonical_act(&rs1.input[0])) else { continue };
            let sl = &og.node[sl_idx];
            if sl.op_type() != "Slice" {
                continue;
            }
            let Some(&pad1_idx) = prod_idx.get(&canonical_act(&sl.input[0])) else { continue };
            let pad1 = &og.node[pad1_idx];
            if pad1.op_type() != "Pad" {
                continue;
            }
            let Some(&rs0_idx) = prod_idx.get(&canonical_act(&pad1.input[0])) else { continue };
            let rs0 = &og.node[rs0_idx];
            if rs0.op_type() != "Reshape" {
                continue;
            }
            for &si in &[
                rs0_idx, pad1_idx, sl_idx, rs1_idx, gfr_idx, rs3_idx, mul_idx, pad2_idx, tr1_idx,
                mm_idx, tr2_idx, g0_idx, pow0_idx, g1_idx, pow1_idx, add_idx, sqz_idx, sqrt_idx,
                gemm_idx,
            ] {
                stft_skip.insert(si);
            }
            stft_emit.insert(
                log_idx,
                StftMelDesc {
                    x_raw: rs0.input[0].clone(),
                    rfft_raw: mm.input[0].clone(),
                    hann_raw,
                    sqrt_out: sqrt_n.output[0].clone(),
                    gemm_idx,
                    frame_len,
                    win_steps,
                    hop_steps,
                    n_frames,
                },
            );
        }
    }
    let resolve_const_f32 = |name: &str| -> Option<Vec<f32>> {
        if let Some(tp) = inits.get(name) {
            let v = extract_floats(tp);
            if !v.is_empty() { return Some(v); }
            let vi = extract_ints(tp);
            if !vi.is_empty() { return Some(vi.into_iter().map(|x| x as f32).collect()); }
        }
        if let Some(dq) = dq_by_out.get(name) {
            if let Some(tp) = inits.get(dq.input[0].as_str()) {
                let sc = inits.get(dq.input[1].as_str()).and_then(|t| extract_floats(t).first().copied()).unwrap_or(1.0);
                let zp = inits.get(dq.input[2].as_str()).and_then(|t| extract_ints(t).first().copied()).unwrap_or(0);
                let qs = extract_ints(tp);
                if !qs.is_empty() {
                    return Some(qs.into_iter().map(|q| (q - zp) as f32 * sc).collect());
                }
            }
        }
        None
    };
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
            || ch_subsample_skip.contains(&node_idx)
            || nhwc_reshape_skip.contains(&node_idx)
            || mha_split_skip.contains(&node_idx)
            || mha_merge_skip.contains(&node_idx)
            || yw_skip.contains(&node_idx)
            || l2norm_skip.contains(&node_idx)
            || stft_skip.contains(&node_idx)
        {
            continue;
        }
        if let Some(stft) = stft_emit.get(&node_idx) {
            let x_name = resolve_alias(&stft.x_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let out_cname = canonical_act(&n.output[0]);
            let x_sh = graph.tensors[x.0].shape.clone();
            let total_samples: usize = x_sh.iter().product();
            let kw = stft.frame_len / 16;
            let kh = stft.win_steps;
            let in_rows = total_samples / stft.frame_len;
            // Exact number of frames whose window overlaps [0, in_rows), using CNA bottom pad <= 7.
            let n_valid = in_rows.div_ceil(stft.hop_steps).min(stft.n_frames);
            let need_rows = (n_valid - 1) * stft.hop_steps + kh;
            let pad_b = need_rows.saturating_sub(in_rows);
            let rfft_tp = inits[stft.rfft_raw.as_str()];
            let rfft_dims: Vec<usize> = rfft_tp.dims.iter().map(|&d| d as usize).collect();
            let rfft_f = extract_floats(rfft_tp);
            let hann_f = extract_floats(inits[stft.hann_raw.as_str()]);
            let n_bins = rfft_dims[1];
            let fft_len = rfft_dims[2];
            let x_dtype = graph.tensors[x.0].dtype;
            let x_sc = match graph.tensors[x.0].quant {
                QuantParam::PerTensor { scale, .. } => scale,
                _ => 1.0 / 127.0,
            };
            let (mag_sc, mag_zp) = qparams_of(canonical_act(&stft.sqrt_out).as_str())
                .unwrap_or((25.0 / 255.0, -128));
            let mag_q = QuantParam::PerTensor { scale: mag_sc, zp: mag_zp };
            let make_stft_relu = |graph: &mut Graph, part: usize, sign: f32, tag: &str| -> Result<TensorId> {
                let mut w_q = vec![0u8; n_bins * 16 * kh * kw];
                let mut w_sc = vec![0.0f32; n_bins];
                for oc in 0..n_bins {
                    let mut ma = 0.0f32;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            for ic in 0..16 {
                                let t_idx = ky * stft.frame_len + kx * 16 + ic;
                                let v = sign * rfft_f[(part * n_bins + oc) * fft_len + t_idx] * hann_f[t_idx];
                                ma = ma.max(v.abs());
                            }
                        }
                    }
                    let sc = (ma / 127.0).max(1e-7);
                    w_sc[oc] = sc;
                    for ky in 0..kh {
                        for kx in 0..kw {
                            for ic in 0..16 {
                                let t_idx = ky * stft.frame_len + kx * 16 + ic;
                                let v = sign * rfft_f[(part * n_bins + oc) * fft_len + t_idx] * hann_f[t_idx];
                                let dst = ((oc * 16 + ic) * kh + ky) * kw + kx;
                                w_q[dst] = (v / sc).round().clamp(-127.0, 127.0) as i8 as u8;
                            }
                        }
                    }
                }
                let w_tid = graph.add_tensor(
                    format!("stft_{tag}_w"),
                    vec![n_bins, 16, kh, kw],
                    DType::Int8,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: w_sc.clone(),
                        zps: vec![0; n_bins],
                    },
                    TensorRole::Constant,
                    Some(w_q),
                );
                let b_tid = graph.add_tensor(
                    format!("stft_{tag}_b"),
                    vec![n_bins],
                    DType::Int32,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: w_sc.iter().map(|&s| s * x_sc).collect(),
                        zps: vec![0; n_bins],
                    },
                    TensorRole::Constant,
                    Some(vec![0u8; n_bins * 4]),
                );
                let out_tid = graph.add_tensor(
                    format!("stft_{tag}_out"),
                    vec![1, n_bins, n_valid, 1],
                    x_dtype,
                    mag_q.clone(),
                    TensorRole::Intermediate,
                    None,
                );
                graph.add_node(
                    format!("stft_{tag}"),
                    GraphOp::Conv {
                        stride: [stft.hop_steps as u32, 1],
                        pads: [0, 0, pad_b as u32, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::Relu,
                    },
                    vec![x, w_tid, b_tid],
                    vec![out_tid],
                );
                Ok(out_tid)
            };
            // Linear ComplexAbs: |re| = Relu(+re) + Relu(-re), |im| = Relu(+im) + Relu(-im),
            // M = max(|re|, |im|), m = |re| + |im| - M,
            // |z| = 1.0043 * max(M, cos15*M + sin15*m, cos30*M + sin30*m, cos45*(M + m)) (±0.43% max err,
            // zero squaring quantization collapse on low-energy spectral bins!).
            let re_pos = make_stft_relu(&mut graph, 0, 1.0, "re_pos")?;
            let re_neg = make_stft_relu(&mut graph, 0, -1.0, "re_neg")?;
            let im_pos = make_stft_relu(&mut graph, 1, 1.0, "im_pos")?;
            let im_neg = make_stft_relu(&mut graph, 1, -1.0, "im_neg")?;
            let bin_sh = vec![1, n_bins, n_valid, 1];
            let abs_re = graph.add_tensor("stft_abs_re".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let abs_im = graph.add_tensor("stft_abs_im".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            graph.add_node("stft_abs_re".to_string(), GraphOp::Add, vec![re_pos, re_neg], vec![abs_re]);
            graph.add_node("stft_abs_im".to_string(), GraphOp::Add, vec![im_pos, im_neg], vec![abs_im]);
            let big_m = graph.add_tensor("stft_big_m".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let sum_ab = graph.add_tensor(
                "stft_sum_ab".to_string(),
                bin_sh.clone(),
                x_dtype,
                QuantParam::PerTensor { scale: mag_sc * 1.5, zp: mag_zp },
                TensorRole::Intermediate,
                None,
            );
            let small_m = graph.add_tensor("stft_small_m".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            graph.add_node("stft_big_m".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![abs_re, abs_im], vec![big_m]);
            graph.add_node("stft_sum_ab".to_string(), GraphOp::Add, vec![abs_re, abs_im], vec![sum_ab]);
            graph.add_node("stft_small_m".to_string(), GraphOp::Sub, vec![sum_ab, big_m], vec![small_m]);

            let make_scale_dw = |graph: &mut Graph, inp: TensorId, coeff: f32, tag: &str| -> TensorId {
                let in_sc = match graph.tensors[inp.0].quant {
                    QuantParam::PerTensor { scale, .. } => scale,
                    _ => mag_sc,
                };
                let ws = (coeff.abs() / 127.0).max(1e-7);
                let wq = (coeff / ws).round().clamp(-127.0, 127.0) as i8 as u8;
                let wt = graph.add_tensor(
                    format!("stft_{tag}_w"),
                    vec![n_bins, 1, 1, 1],
                    DType::Int8,
                    QuantParam::PerChannel { axis: 0, scales: vec![ws; n_bins], zps: vec![0; n_bins] },
                    TensorRole::Constant,
                    Some(vec![wq; n_bins]),
                );
                let bt = graph.add_tensor(
                    format!("stft_{tag}_b"),
                    vec![n_bins],
                    DType::Int32,
                    QuantParam::PerChannel { axis: 0, scales: vec![in_sc * ws; n_bins], zps: vec![0; n_bins] },
                    TensorRole::Constant,
                    Some(vec![0u8; n_bins * 4]),
                );
                let out = graph.add_tensor(format!("stft_{tag}"), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
                graph.add_node(
                    format!("stft_{tag}"),
                    GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: n_bins as u32, dilation: [1, 1], act: ActKind::None },
                    vec![inp, wt, bt],
                    vec![out],
                );
                out
            };
            let k_corr = 1.0043f32;
            let t0 = make_scale_dw(&mut graph, big_m, k_corr, "t0");
            let t1a = make_scale_dw(&mut graph, big_m, k_corr * 0.9659258, "t1a");
            let t1b = make_scale_dw(&mut graph, small_m, k_corr * 0.2588190, "t1b");
            let t1 = graph.add_tensor("stft_t1".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            graph.add_node("stft_t1".to_string(), GraphOp::Add, vec![t1a, t1b], vec![t1]);
            let t2a = make_scale_dw(&mut graph, big_m, k_corr * 0.8660254, "t2a");
            let t2b = make_scale_dw(&mut graph, small_m, k_corr * 0.5000000, "t2b");
            let t2 = graph.add_tensor("stft_t2".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            graph.add_node("stft_t2".to_string(), GraphOp::Add, vec![t2a, t2b], vec![t2]);
            let t3 = make_scale_dw(&mut graph, sum_ab, k_corr * 0.7071068, "t3");
            let m01 = graph.add_tensor("stft_m01".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let m23 = graph.add_tensor("stft_m23".to_string(), bin_sh.clone(), x_dtype, mag_q.clone(), TensorRole::Intermediate, None);
            let mag_tid = graph.add_tensor("stft_mag".to_string(), bin_sh, x_dtype, mag_q, TensorRole::Intermediate, None);
            graph.add_node("stft_m01".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![t0, t1], vec![m01]);
            graph.add_node("stft_m23".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![t2, t3], vec![m23]);
            graph.add_node("stft_mag".to_string(), GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![m01, m23], vec![mag_tid]);

            // Fused Mel filterbank 1x1 Conv + Log LUT on valid frames [1, 64, n_valid, 1].
            let gemm_n = &og.node[stft.gemm_idx];
            let mel_w = get_quant_const(&mut graph, &gemm_n.input[1], true)?;
            let mel_b = get_quant_const(&mut graph, &gemm_n.input[2], false)?;
            let mw_sh = graph.tensors[mel_w.0].shape.clone();
            let n_mel = mw_sh[0];
            if mw_sh.len() == 2 {
                graph.tensors[mel_w.0].shape = vec![mw_sh[0], mw_sh[1], 1, 1];
            }
            let (mel_sc, _mel_zp) = qparams_of(canonical_act(&gemm_n.output[0]).as_str())
                .unwrap_or((120.0 / 255.0, -128));
            let mel_max = (255.0 * mel_sc).max(1.0);
            let log_y_max = 8.0f32;
            let mel_bias_val: f32 = {
                let b_raw = graph.tensors[mel_b.0].const_data.as_deref().unwrap_or(&[]);
                let b0 = b_raw
                    .get(0..4)
                    .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                    .unwrap_or(0);
                let bs0 = match &graph.tensors[mel_b.0].quant {
                    QuantParam::PerChannel { scales, .. } => scales.first().copied().unwrap_or(1e-3),
                    _ => 1e-3,
                };
                ((b0 as f32) * bs0).max(1e-4)
            };
            let y_quant = graph.tensors[y.0].quant.clone();
            let y_sc = match y_quant {
                QuantParam::PerTensor { scale, .. } => scale,
                _ => 12.0 / 255.0,
            };
            graph.tensors[y.0].shape = vec![1, n_mel, stft.n_frames, 1];
            let valid_out = if n_valid == stft.n_frames {
                y
            } else {
                graph.add_tensor(
                    "stft_log_mel_valid".to_string(),
                    vec![1, n_mel, n_valid, 1],
                    x_dtype,
                    y_quant.clone(),
                    TensorRole::Intermediate,
                    None,
                )
            };
            graph.tensors[valid_out.0].qmeta.pre_act_range =
                Some(ValueRange::new(0.0, mel_max));
            graph.tensors[valid_out.0].qmeta.calib_range =
                Some(ValueRange::new(-log_y_max, log_y_max));
            graph.add_node(
                "stft_mel_log".to_string(),
                GraphOp::Conv {
                    stride: [1, 1],
                    pads: [0, 0, 0, 0],
                    group: 1,
                    dilation: [1, 1],
                    act: ActKind::Log,
                },
                vec![mag_tid, mel_w, mel_b],
                vec![valid_out],
            );
            if n_valid < stft.n_frames {
                let tail_n = stft.n_frames - n_valid;
                let tail_src = graph.add_tensor(
                    "stft_tail_src".to_string(),
                    vec![1, n_mel, tail_n, 1],
                    x_dtype,
                    y_quant.clone(),
                    TensorRole::Intermediate,
                    None,
                );
                graph.add_node(
                    "stft_tail_crop".to_string(),
                    GraphOp::SpatialCrop2D {
                        y0: 0,
                        x0: 0,
                        h: tail_n as u32,
                        w: 1,
                    },
                    vec![valid_out],
                    vec![tail_src],
                );
                let ws = 1.0f32 / 127.0f32;
                let bs = (y_sc * ws).max(1e-12);
                let fill_val = mel_bias_val.ln();
                let bq = ((fill_val as f64) / (bs as f64)).round() as i32;
                let mut b_bytes = Vec::with_capacity(n_mel * 4);
                for _ in 0..n_mel {
                    b_bytes.extend_from_slice(&bq.to_le_bytes());
                }
                let tw = graph.add_tensor(
                    "stft_tail_w".to_string(),
                    vec![n_mel, 1, 1, 1],
                    DType::Int8,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: vec![ws; n_mel],
                        zps: vec![0; n_mel],
                    },
                    TensorRole::Constant,
                    Some(vec![0u8; n_mel]),
                );
                let tb = graph.add_tensor(
                    "stft_tail_b".to_string(),
                    vec![n_mel],
                    DType::Int32,
                    QuantParam::PerChannel {
                        axis: 0,
                        scales: vec![bs; n_mel],
                        zps: vec![0; n_mel],
                    },
                    TensorRole::Constant,
                    Some(b_bytes),
                );
                let tail_const = graph.add_tensor(
                    "stft_tail_const".to_string(),
                    vec![1, n_mel, tail_n, 1],
                    x_dtype,
                    y_quant,
                    TensorRole::Intermediate,
                    None,
                );
                graph.add_node(
                    "stft_tail_fill".to_string(),
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: n_mel as u32,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    vec![tail_src, tw, tb],
                    vec![tail_const],
                );
                graph.add_node(
                    "stft_log_mel_cat".to_string(),
                    GraphOp::Concat { axis: 2 },
                    vec![valid_out, tail_const],
                    vec![y],
                );
            }
            transposed_3d.insert(out_cname);
            continue;
        }
        if let Some(x_raw) = l2norm_emit.get(&node_idx).cloned() {
            let x_cname = canonical_act(&x_raw);
            let x_name = resolve_alias(&x_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let out_cname = canonical_act(&n.output[0]);
            if transposed_3d.contains(&x_cname) || transposed_3d.contains(&canonical_act(&x_name)) {
                graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                transposed_3d.insert(out_cname);
            }
            let x_sh = graph.tensors[x.0].shape.clone();
            let c_in = x_sh[1];
            let x_dtype = graph.tensors[x.0].dtype;
            let x_sc = match &graph.tensors[x.0].quant {
                QuantParam::PerTensor { scale, .. } => *scale,
                _ => 1.0 / 127.0,
            };
            let x_max = (127.0 * x_sc).max(1e-3);
            let sq_max = (x_max * x_max).max(1e-4);
            let sq_sc = sq_max / 255.0;
            let sq_q = QuantParam::PerTensor { scale: sq_sc, zp: -128 };
            let node_name = if n.name().is_empty() {
                format!("L2Norm_{}", graph.nodes.len())
            } else {
                format!("L2Norm_{}", n.name())
            };
            let sq_tid = graph.add_tensor(
                format!("{node_name}_sq"),
                x_sh.clone(),
                x_dtype,
                sq_q,
                TensorRole::Intermediate,
                None,
            );
            graph.add_node(format!("{node_name}_sq"), GraphOp::Mul, vec![x, x], vec![sq_tid]);
            let sum_max = (sq_max * (c_in as f32) * 0.25).max(1.0);
            let inv_max = 4.0f32;
            let ws = 1.0f32 / 127.0f32;
            let w_tid = graph.add_tensor(
                format!("{node_name}_sum_w"),
                vec![1, c_in, 1, 1],
                DType::Int8,
                QuantParam::PerChannel { axis: 0, scales: vec![ws], zps: vec![0] },
                TensorRole::Constant,
                Some(vec![127i8 as u8; c_in]),
            );
            let b_tid = graph.add_tensor(
                format!("{node_name}_sum_b"),
                vec![1],
                DType::Int32,
                QuantParam::PerChannel { axis: 0, scales: vec![sq_sc * ws], zps: vec![0] },
                TensorRole::Constant,
                Some(vec![0u8; 4]),
            );
            let mut inv_sh = x_sh.clone();
            inv_sh[1] = 1;
            let inv_tid = graph.add_tensor(
                format!("{node_name}_inv"),
                inv_sh,
                x_dtype,
                QuantParam::PerTensor { scale: inv_max / 255.0, zp: -128 },
                TensorRole::Intermediate,
                None,
            );
            graph.tensors[inv_tid.0].qmeta.pre_act_range =
                Some(ValueRange::new(0.0, sum_max));
            graph.tensors[inv_tid.0].qmeta.calib_range =
                Some(ValueRange::new(0.0, inv_max));
            graph.add_node(
                format!("{node_name}_rsqrt"),
                GraphOp::Conv {
                    stride: [1, 1],
                    pads: [0, 0, 0, 0],
                    group: 1,
                    dilation: [1, 1],
                    act: ActKind::rsqrt(1e-12),
                },
                vec![sq_tid, w_tid, b_tid],
                vec![inv_tid],
            );
            graph.add_node(node_name, GraphOp::Mul, vec![x, inv_tid], vec![y]);
            continue;
        }
        if let Some((x_raw, stride_c)) = ch_subsample_emit.get(&node_idx) {
            let x_name = resolve_alias(x_raw, &alias_map);
            let out_key = canonical_act(&n.output[0]);
            if *stride_c == 1 {
                alias_map.insert(out_key, x_name);
            } else {
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let ic = graph.tensors[x.0].shape[1];
                let oc = graph.tensors[y.0].shape[1];
                let in_scale = match &graph.tensors[x.0].quant {
                    QuantParam::PerTensor { scale, .. } => *scale,
                    _ => 1.0,
                };
                let ws = 1.0f32 / 127.0f32;
                let mut w_data = vec![0u8; oc * ic];
                for o in 0..oc {
                    let src_c = o * *stride_c;
                    if src_c < ic { w_data[o * ic + src_c] = 127i8 as u8; }
                }
                let node_name = if n.name().is_empty() { format!("ChSubsample_{}", graph.nodes.len()) } else { n.name().to_string() };
                let w = graph.add_tensor(format!("{node_name}_w"), vec![oc, ic, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: vec![ws; oc], zps: vec![0; oc] }, TensorRole::Constant, Some(w_data));
                let b = graph.add_tensor(format!("{node_name}_b"), vec![oc], DType::Int32, QuantParam::PerChannel { axis: 0, scales: vec![in_scale * ws; oc], zps: vec![0; oc] }, TensorRole::Constant, Some(vec![0u8; oc * 4]));
                graph.add_node(node_name, GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None }, vec![x, w, b], vec![y]);
            }
            continue;
        }
        if let Some((x_raw, h, w, a_cnt, k_out)) = nhwc_reshape_emit.get(&node_idx).cloned() {
            let x_name = resolve_alias(&x_raw, &alias_map);
            let out_cname = canonical_act(&n.output[0]);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let n_out = h * w * a_cnt;
            graph.tensors[y.0].shape = vec![1, k_out, n_out];
            transposed_3d.insert(out_cname.clone());
            let node_name = if n.name().is_empty() { format!("NhwcReshape_{}", graph.nodes.len()) } else { n.name().to_string() };
            if a_cnt == 1 {
                alias_map.insert(out_cname, x_name);
            } else {
                let x_dtype = graph.tensors[x.0].dtype;
                let x_quant = graph.tensors[x.0].quant.clone();
                let mut anchor_tids = Vec::with_capacity(a_cnt);
                for ai in 0..a_cnt {
                    anchor_tids.push(graph.add_tensor(format!("{node_name}_a{ai}"), vec![1, k_out, h, w], x_dtype, x_quant.clone(), TensorRole::Intermediate, None));
                }
                graph.add_node(format!("{node_name}_split"), GraphOp::Split { axis: 1, splits: vec![k_out; a_cnt] }, vec![x], anchor_tids.clone());
                graph.add_node(format!("{node_name}_interleave"), GraphOp::AtomTranspose { s_in: vec![1; a_cnt], p_in: (h * w) as u32, dst_surf_atoms: a_cnt as u32, dst_pix_offs: (0..a_cnt as u32).collect(), src_surf_atoms: Vec::new(), src_pix_offs: Vec::new() }, anchor_tids, vec![y]);
            }
            continue;
        }
        if let Some((x_raw, h_dim, d_dim, t_dim, is_t)) = mha_split_emit.get(&node_idx).cloned() {
            let x_cname = canonical_act(&x_raw);
            let x_name = resolve_alias(&x_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let out_cname = canonical_act(&n.output[0]);
            let x_dtype = graph.tensors[x.0].dtype;
            let x_quant = graph.tensors[x.0].quant.clone();
            let out_q = qparams_of(out_cname.as_str()).ok().map(|(scale, zp)| QuantParam::PerTensor { scale, zp }).unwrap_or(x_quant);
            let mut heads = Vec::with_capacity(h_dim);
            for hi in 0..h_dim {
                heads.push(graph.add_tensor(format!("{out_cname}_h{hi}"), vec![1, d_dim, t_dim], x_dtype, out_q.clone(), TensorRole::Intermediate, None));
            }
            if !transposed_3d.contains(&x_cname) && !transposed_3d.contains(&canonical_act(&x_name)) {
                bail!("MHA split expects transposed_3d input for {x_raw}");
            }
            let node_name = if n.name().is_empty() { format!("MhaSplit_{}", graph.nodes.len()) } else { n.name().to_string() };
            graph.add_node(node_name, GraphOp::Split { axis: 1, splits: vec![d_dim; h_dim] }, vec![x], heads.clone());
            multi_head.insert(out_cname, (heads, is_t));
            continue;
        }
        if let Some((tr_in_raw, t_dim, c_out)) = mha_merge_emit.get(&node_idx).cloned() {
            let in_cname = canonical_act(&tr_in_raw);
            let out_cname = canonical_act(&n.output[0]);
            if let Some((heads, is_t)) = multi_head.get(&in_cname).cloned() {
                if !is_t { bail!("MHA merge expects lazily-transposed heads for {tr_in_raw}"); }
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.tensors[y.0].shape = vec![1, c_out, t_dim];
                transposed_3d.insert(out_cname);
                let node_name = if n.name().is_empty() { format!("MhaMerge_{}", graph.nodes.len()) } else { n.name().to_string() };
                graph.add_node(node_name, GraphOp::Concat { axis: 1 }, heads, vec![y]);
                continue;
            }
        }
        if let Some((feat_raw, guide_raw, m_heads, c_head, n_text, h, w)) = yw_attn_emit.get(&node_idx).cloned() {
            let feat_name = resolve_alias(&feat_raw, &alias_map);
            let guide_name = resolve_alias(&guide_raw, &alias_map);
            let feat = get_act(&mut graph, &feat_name, TensorRole::Intermediate)?;
            let guide = get_act(&mut graph, &guide_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() { format!("YwAttn_{}", graph.nodes.len()) } else { n.name().to_string() };
            let f_dtype = graph.tensors[feat.0].dtype;
            let f_quant = graph.tensors[feat.0].quant.clone();
            let g_quant = graph.tensors[guide.0].quant.clone();
            let y_quant = graph.tensors[y.0].quant.clone();
            let mut f_heads = Vec::with_capacity(m_heads);
            let mut g_heads = Vec::with_capacity(m_heads);
            for mi in 0..m_heads {
                f_heads.push(graph.add_tensor(format!("{node_name}_fh{mi}"), vec![1, c_head, h, w], f_dtype, f_quant.clone(), TensorRole::Intermediate, None));
                g_heads.push(graph.add_tensor(format!("{node_name}_gh{mi}"), vec![1, c_head, n_text], f_dtype, g_quant.clone(), TensorRole::Intermediate, None));
            }
            graph.add_node(format!("{node_name}_fsplit"), GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] }, vec![feat], f_heads.clone());
            graph.add_node(format!("{node_name}_gsplit"), GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] }, vec![guide], g_heads.clone());
            let mut max_outs = Vec::with_capacity(m_heads);
            for mi in 0..m_heads {
                let mm_out = graph.add_tensor(format!("{node_name}_mm{mi}"), vec![1, n_text, h, w], f_dtype, y_quant.clone(), TensorRole::Intermediate, None);
                graph.add_node(format!("{node_name}_mm{mi}"), GraphOp::MatMul { trans_a: true, trans_b: false, scale_mul: 1.0 }, vec![g_heads[mi], f_heads[mi]], vec![mm_out]);
                let mx_out = graph.add_tensor(format!("{node_name}_mx{mi}"), vec![1, 1, h, w], f_dtype, y_quant.clone(), TensorRole::Intermediate, None);
                graph.add_node(format!("{node_name}_mx{mi}"), GraphOp::ReduceMax { axis: 1 }, vec![mm_out], vec![mx_out]);
                max_outs.push(mx_out);
            }
            graph.add_node(node_name, GraphOp::Concat { axis: 1 }, max_outs, vec![y]);
            continue;
        }
        if let Some((x_raw, gate_raw, m_heads, c_head)) = yw_gate_emit.get(&node_idx).cloned() {
            let x_name = resolve_alias(&x_raw, &alias_map);
            let gate_name = resolve_alias(&gate_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let gate = get_act(&mut graph, &gate_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() { format!("YwGate_{}", graph.nodes.len()) } else { n.name().to_string() };
            let c_tot = m_heads * c_head;
            let in_sc = match graph.tensors[gate.0].quant { QuantParam::PerTensor { scale, .. } => scale, _ => 1.0 };
            let ws = 1.0f32 / 127.0f32;
            let mut w_data = vec![0u8; c_tot * m_heads];
            for mi in 0..m_heads { for ci in 0..c_head { w_data[(mi * c_head + ci) * m_heads + mi] = 127i8 as u8; } }
            let w_tid = graph.add_tensor(format!("{node_name}_bw"), vec![c_tot, m_heads, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: vec![ws; c_tot], zps: vec![0; c_tot] }, TensorRole::Constant, Some(w_data));
            let b_tid = graph.add_tensor(format!("{node_name}_bb"), vec![c_tot], DType::Int32, QuantParam::PerChannel { axis: 0, scales: vec![in_sc * ws; c_tot], zps: vec![0; c_tot] }, TensorRole::Constant, Some(vec![0u8; c_tot * 4]));
            let mut bcast_sh = graph.tensors[gate.0].shape.clone();
            bcast_sh[1] = c_tot;
            let g_exp = graph.add_tensor(format!("{node_name}_gexp"), bcast_sh, graph.tensors[gate.0].dtype, graph.tensors[gate.0].quant.clone(), TensorRole::Intermediate, None);
            graph.add_node(format!("{node_name}_bcast"), GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None }, vec![gate, w_tid, b_tid], vec![g_exp]);
            graph.add_node(node_name, GraphOp::Mul, vec![x, g_exp], vec![y]);
            continue;
        }
        if let Some((x_raw, n_groups, n_bins, w_vals, h, w)) = yw_dfl_emit.get(&node_idx).cloned() {
            let x_name = resolve_alias(&x_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() { format!("Dfl_{}", graph.nodes.len()) } else { n.name().to_string() };
            let dtype = graph.tensors[x.0].dtype;
            let x_quant = graph.tensors[x.0].quant.clone();
            let y_quant = graph.tensors[y.0].quant.clone();
            let sm_quant = QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 };
            let mut g_ins = Vec::with_capacity(n_groups);
            for gi in 0..n_groups {
                g_ins.push(graph.add_tensor(format!("{node_name}_g{gi}"), vec![1, n_bins, h, w], dtype, x_quant.clone(), TensorRole::Intermediate, None));
            }
            graph.add_node(format!("{node_name}_split"), GraphOp::Split { axis: 1, splits: vec![n_bins; n_groups] }, vec![x], g_ins.clone());
            let w_max = w_vals.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
            let ws = w_max / 127.0;
            let w_q: Vec<u8> = w_vals.iter().map(|&v| (v / ws).round().clamp(-127.0, 127.0) as i8 as u8).collect();
            let mut g_outs = Vec::with_capacity(n_groups);
            for gi in 0..n_groups {
                let sm_out = graph.add_tensor(format!("{node_name}_sm{gi}"), vec![1, n_bins, h, w], dtype, sm_quant.clone(), TensorRole::Intermediate, None);
                graph.add_node(format!("{node_name}_sm{gi}"), GraphOp::Softmax { axis: 1 }, vec![g_ins[gi]], vec![sm_out]);
                let w_tid = graph.add_tensor(format!("{node_name}_w{gi}"), vec![1, n_bins, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: vec![ws], zps: vec![0] }, TensorRole::Constant, Some(w_q.clone()));
                let b_tid = graph.add_tensor(format!("{node_name}_b{gi}"), vec![1], DType::Int32, QuantParam::PerChannel { axis: 0, scales: vec![(1.0 / 255.0) * ws], zps: vec![0] }, TensorRole::Constant, Some(vec![0u8; 4]));
                let go = graph.add_tensor(format!("{node_name}_o{gi}"), vec![1, 1, h, w], dtype, y_quant.clone(), TensorRole::Intermediate, None);
                graph.add_node(format!("{node_name}_proj{gi}"), GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None }, vec![sm_out, w_tid, b_tid], vec![go]);
                g_outs.push(go);
            }
            graph.add_node(node_name, GraphOp::Concat { axis: 1 }, g_outs, vec![y]);
            continue;
        }
        if let Some((x_raw, gamma_name, beta_name, eps, cal_var_max)) = ln_emit_at.get(&node_idx) {
            let x_cname = canonical_act(x_raw);
            let x_name = resolve_alias(x_raw, &alias_map);
            let mut x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let out_cname = canonical_act(&n.output[0]);
            if transposed_3d.contains(&x_cname) || transposed_3d.contains(&canonical_act(&x_name)) {
                graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                transposed_3d.insert(out_cname);
            } else {
                let xsh = graph.tensors[x.0].shape.clone();
                if xsh.len() == 3 && (xsh[0] == 1 || xsh[1] == 1) {
                    let (t_len, c_dim) = if xsh[0] == 1 { (xsh[1], xsh[2]) } else { (xsh[0], xsh[2]) };
                    if let Some(&cached) = transposed_3d_cache.get(&x) {
                        x = cached;
                    } else {
                        let xt = graph.add_tensor(format!("{}_t3d", graph.tensors[x.0].name), vec![1, c_dim, t_len], graph.tensors[x.0].dtype, graph.tensors[x.0].quant.clone(), TensorRole::Intermediate, None);
                        if xsh[0] != 1 { graph.tensors[x.0].shape = vec![1, t_len, c_dim]; }
                        graph.add_node(format!("Transpose_t3d_{}", graph.nodes.len()), GraphOp::Transpose { perm: vec![0, 2, 1] }, vec![x], vec![xt]);
                        transposed_3d_cache.insert(x, xt);
                        x = xt;
                    }
                    graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                    transposed_3d.insert(out_cname);
                }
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
                GraphOp::LayerNorm {
                    eps: *eps,
                    var_max: *cal_var_max,
                },
                vec![x, g_tid, b_tid],
                vec![y],
            );
            continue;
        }
        if let Some(x_raw) = gelu_emit_at.get(&node_idx) {
            let x_cname = canonical_act(x_raw);
            let x_name = resolve_alias(x_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            if transposed_3d.contains(&x_cname) || transposed_3d.contains(&canonical_act(&x_name)) {
                graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                transposed_3d.insert(canonical_act(&n.output[0]));
            } else if graph.tensors[x.0].shape.len() == 4
                && graph.tensors[x.0].shape[3] == 1
                && graph.tensors[y.0].shape.len() == 3
            {
                graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
            }
            let node_name = if n.name().is_empty() {
                format!("Gelu_{}", graph.nodes.len())
            } else {
                n.name().to_string()
            };
            graph.add_node(node_name, GraphOp::Gelu, vec![x], vec![y]);
            continue;
        }
        if let Some(x_raw) = hswish_emit_at.get(&node_idx) {
            let x_name = resolve_alias(x_raw, &alias_map);
            let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
            let node_name = if n.name().is_empty() {
                format!("HardSwish_{}", graph.nodes.len())
            } else {
                n.name().to_string()
            };
            graph.add_node(node_name, GraphOp::HardSwish, vec![x], vec![y]);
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
                let in0_cname = canonical_act(&n.input[0]);
                if let Some(in_batch) = batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = canonical_act(&n.output[0]);
                    let out_sh = shapes
                        .get(out_cname.as_str())
                        .or_else(|| shapes.get(n.output[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    let w = get_quant_const(&mut graph, &n.input[1], true)?;
                    let b = if n.input.len() > 2 && dq_by_out.contains_key(n.input[2].as_str()) {
                        get_quant_const(&mut graph, &n.input[2], false)?
                    } else {
                        let oc = graph.tensors[w.0].shape[0];
                        let in_sc = match graph.tensors[in_batch[0].0].quant {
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
                    let strides_2d = attr_ints(n, "strides", &[1, 1]);
                    let pads_2d = attr_ints(n, "pads", &[0, 0, 0, 0]);
                    let dil_2d = attr_ints(n, "dilations", &[1, 1]);
                    let out_q = qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_sh = if out_sh.len() == 4 {
                            vec![1, out_sh[1], out_sh[2], out_sh[3]]
                        } else {
                            out_sh.clone()
                        };
                        let y_b = graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            y_sh,
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        graph.add_node(
                            format!("{node_name}_b{bi}"),
                            GraphOp::Conv {
                                stride: [strides_2d[0] as u32, strides_2d[1] as u32],
                                pads: [pads_2d[0] as u32, pads_2d[1] as u32, pads_2d[2] as u32, pads_2d[3] as u32],
                                group: grp,
                                dilation: [dil_2d[0] as u32, dil_2d[1] as u32],
                                act: ActKind::None,
                            },
                            vec![x_b, w, b],
                            vec![y_b],
                        );
                        out_batch.push(y_b);
                    }
                    batched_tensors.insert(out_cname, out_batch);
                    continue;
                }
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
                let is_1d = graph.tensors[w.0].shape.len() == 3;
                let (strides_2d, mut pads_2d, dil_2d) = if is_1d {
                    let s1 = attr_ints(n, "strides", &[1]);
                    let p1 = attr_ints(n, "pads", &[0, 0]);
                    let d1 = attr_ints(n, "dilations", &[1]);
                    let wsh = graph.tensors[w.0].shape.clone();
                    graph.tensors[w.0].shape = vec![wsh[0], wsh[1], wsh[2], 1];
                    if graph.tensors[x.0].shape.len() == 3 {
                        let xsh = graph.tensors[x.0].shape.clone();
                        graph.tensors[x.0].shape = vec![xsh[0], xsh[1], xsh[2], 1];
                    }
                    if graph.tensors[y.0].shape.len() == 3 {
                        let ysh = graph.tensors[y.0].shape.clone();
                        graph.tensors[y.0].shape = vec![ysh[0], ysh[1], ysh[2], 1];
                    }
                    (vec![s1[0], 1], vec![p1[0], 0, *p1.get(1).unwrap_or(&p1[0]), 0], vec![d1[0], 1])
                } else {
                    (
                        attr_ints(n, "strides", &[1, 1]),
                        attr_ints(n, "pads", &[0, 0, 0, 0]),
                        attr_ints(n, "dilations", &[1, 1]),
                    )
                };
                if pads_2d.iter().all(|&v| v == 0) {
                    if let Some(ap) = attr_str(n, "auto_pad") {
                        if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                            let xsh = &graph.tensors[x.0].shape;
                            let ysh = &graph.tensors[y.0].shape;
                            let wsh = &graph.tensors[w.0].shape;
                            if xsh.len() == 4 && ysh.len() == 4 && wsh.len() == 4 {
                                let eff_kh = (wsh[2] as i64 - 1) * dil_2d[0] + 1;
                                let eff_kw = (wsh[3] as i64 - 1) * dil_2d[1] + 1;
                                let ph = ((ysh[2] as i64 - 1) * strides_2d[0] + eff_kh - xsh[2] as i64).max(0);
                                let pw = ((ysh[3] as i64 - 1) * strides_2d[1] + eff_kw - xsh[3] as i64).max(0);
                                let (pt, pl) = if ap == "SAME_LOWER" {
                                    ((ph + 1) / 2, (pw + 1) / 2)
                                } else {
                                    (ph / 2, pw / 2)
                                };
                                pads_2d = vec![pt, pl, ph - pt, pw - pl];
                            }
                        }
                    }
                }
                let kh = graph.tensors[w.0].shape[2];
                let kw = graph.tensors[w.0].shape[3];
                let sy = strides_2d[0] as usize;
                let sx = strides_2d[1] as usize;
                // Factor non-overlapping large-kernel patch-embedding Conv (e.g. CLIP ViT 32x32 s=32)
                // into exact SpaceToDepth Conv steps (k <= 4) + final Conv with reordered weights.
                if !is_1d
                    && grp == 1
                    && pads_2d.iter().all(|&v| v == 0)
                    && dil_2d == [1, 1]
                    && kh == sy
                    && kw == sx
                    && (kh > 7 || kw > 7)
                {
                    let factor_k = |mut k: usize| -> Option<Vec<usize>> {
                        let mut fs = Vec::new();
                        for f in [4usize, 3, 2] {
                            while k % f == 0 {
                                fs.push(f);
                                k /= f;
                            }
                        }
                        if k == 1 && fs.len() >= 2 { Some(fs) } else { None }
                    };
                    if let (Some(fh_list), Some(fw_list)) = (factor_k(kh), factor_k(kw)) {
                        if fh_list.len() == fw_list.len() {
                            let n_steps = fh_list.len();
                            let x_sh = graph.tensors[x.0].shape.clone();
                            let x_dtype = graph.tensors[x.0].dtype;
                            let x_quant = graph.tensors[x.0].quant.clone();
                            let in_sc = match &x_quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            let ws = 1.0f32 / 127.0f32;
                            let mut cur = x;
                            let mut cur_c = x_sh[1];
                            let mut cur_h = x_sh[2];
                            let mut cur_w = x_sh[3];
                            for si in 0..n_steps - 1 {
                                let fh = fh_list[si];
                                let fw = fw_list[si];
                                let next_c = cur_c * fh * fw;
                                let next_h = cur_h / fh;
                                let next_w = cur_w / fw;
                                let mut s2d_w = vec![0u8; next_c * cur_c * fh * fw];
                                for ky in 0..fh {
                                    for kx in 0..fw {
                                        for ic in 0..cur_c {
                                            let oc = (ky * fw + kx) * cur_c + ic;
                                            s2d_w[((oc * cur_c + ic) * fh + ky) * fw + kx] =
                                                127i8 as u8;
                                        }
                                    }
                                }
                                let sw_tid = graph.add_tensor(
                                    format!("{node_name}_s2d{si}_w"),
                                    vec![next_c, cur_c, fh, fw],
                                    DType::Int8,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![ws; next_c],
                                        zps: vec![0; next_c],
                                    },
                                    TensorRole::Constant,
                                    Some(s2d_w),
                                );
                                let sb_tid = graph.add_tensor(
                                    format!("{node_name}_s2d{si}_b"),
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
                                let nxt = graph.add_tensor(
                                    format!("{node_name}_s2d{si}_out"),
                                    vec![x_sh[0], next_c, next_h, next_w],
                                    x_dtype,
                                    x_quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                graph.add_node(
                                    format!("{node_name}_s2d{si}"),
                                    GraphOp::Conv {
                                        stride: [fh as u32, fw as u32],
                                        pads: [0, 0, 0, 0],
                                        group: 1,
                                        dilation: [1, 1],
                                        act: ActKind::None,
                                    },
                                    vec![cur, sw_tid, sb_tid],
                                    vec![nxt],
                                );
                                cur = nxt;
                                cur_c = next_c;
                                cur_h = next_h;
                                cur_w = next_w;
                            }
                            let last_fh = fh_list[n_steps - 1];
                            let last_fw = fw_list[n_steps - 1];
                            let oc_tot = graph.tensors[w.0].shape[0];
                            let ic0 = graph.tensors[w.0].shape[1];
                            let orig_w = graph.tensors[w.0].const_data.as_deref().unwrap_or(&[]);
                            let mut new_w = vec![0u8; oc_tot * cur_c * last_fh * last_fw];
                            for oc in 0..oc_tot {
                                for py in 0..kh {
                                    for px in 0..kw {
                                        let mut ry = py;
                                        let mut rx = px;
                                        let mut y_digs = Vec::with_capacity(n_steps);
                                        let mut x_digs = Vec::with_capacity(n_steps);
                                        for si in 0..n_steps {
                                            y_digs.push(ry % fh_list[si]);
                                            ry /= fh_list[si];
                                            x_digs.push(rx % fw_list[si]);
                                            rx /= fw_list[si];
                                        }
                                        let last_ky = y_digs[n_steps - 1];
                                        let last_kx = x_digs[n_steps - 1];
                                        for ic in 0..ic0 {
                                            let mut c_idx = ic;
                                            let mut stride_c = ic0;
                                            for si in 0..n_steps - 1 {
                                                c_idx += (y_digs[si] * fw_list[si] + x_digs[si])
                                                    * stride_c;
                                                stride_c *= fh_list[si] * fw_list[si];
                                            }
                                            let src = ((oc * ic0 + ic) * kh + py) * kw + px;
                                            let dst = ((oc * cur_c + c_idx) * last_fh + last_ky)
                                                * last_fw
                                                + last_kx;
                                            new_w[dst] = orig_w[src];
                                        }
                                    }
                                }
                            }
                            graph.tensors[w.0].shape = vec![oc_tot, cur_c, last_fh, last_fw];
                            graph.tensors[w.0].const_data = Some(new_w);
                            graph.add_node(
                                node_name,
                                GraphOp::Conv {
                                    stride: [last_fh as u32, last_fw as u32],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                vec![cur, w, b],
                                vec![y],
                            );
                            continue;
                        }
                    }
                }
                graph.add_node(
                    node_name,
                    GraphOp::Conv {
                        stride: [strides_2d[0] as u32, strides_2d[1] as u32],
                        pads: [pads_2d[0] as u32, pads_2d[1] as u32, pads_2d[2] as u32, pads_2d[3] as u32],
                        group: grp,
                        dilation: [dil_2d[0] as u32, dil_2d[1] as u32],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
            }
            "Gemm" => {
                let in0_cname = canonical_act(&n.input[0]);
                if let Some(in_batch) = batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = canonical_act(&n.output[0]);
                    let w = get_quant_const(&mut graph, &n.input[1], true)?;
                    let b = get_quant_const(&mut graph, &n.input[2], false)?;
                    let trans_b = attr_int(n, "transB", 1) != 0;
                    let oc = graph.tensors[w.0].shape[0];
                    let out_q = qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            vec![1, oc, 1, 1],
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        graph.add_node(
                            format!("{node_name}_b{bi}"),
                            GraphOp::Gemm { trans_b },
                            vec![x_b, w, b],
                            vec![y_b],
                        );
                        out_batch.push(y_b);
                    }
                    batched_tensors.insert(out_cname, out_batch);
                    continue;
                }
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let w = get_quant_const(&mut graph, &n.input[1], true)?;
                let b = get_quant_const(&mut graph, &n.input[2], false)?;
                let trans_b = attr_int(n, "transB", 1) != 0;
                graph.add_node(node_name, GraphOp::Gemm { trans_b }, vec![x, w, b], vec![y]);
            }
            "GlobalAveragePool" => {
                let in0_cname = canonical_act(&n.input[0]);
                if let Some(in_batch) = batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = canonical_act(&n.output[0]);
                    let out_q = qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = graph.tensors[in_batch[0].0].dtype;
                    let c_ch = graph.tensors[in_batch[0].0].shape[1];
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            vec![1, c_ch, 1, 1],
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        graph.add_node(
                            format!("{node_name}_b{bi}"),
                            GraphOp::GlobalAvgPool,
                            vec![x_b],
                            vec![y_b],
                        );
                        out_batch.push(y_b);
                    }
                    batched_tensors.insert(out_cname, out_batch);
                    continue;
                }
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
            }
            "ReduceMean" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let x_sh = graph.tensors[x.0].shape.clone();
                let rank = x_sh.len() as i32;
                let has_axes_attr = n.attribute.iter().any(|a| a.name() == "axes" && !a.ints.is_empty());
                let raw_axes: Vec<i32> = if let Some(ax_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    inits.get(ax_in.as_str()).map(|tp| extract_ints(tp)).unwrap_or_else(|| (0..rank).collect())
                } else if has_axes_attr {
                    attr_ints(n, "axes", &[]).into_iter().map(|v| v as i32).collect()
                } else {
                    (0..rank).collect()
                };
                let mut axes: Vec<i32> = raw_axes.into_iter().map(|a| if a < 0 { a + rank } else { a }).collect();
                axes.sort_unstable();
                if axes == [1] {
                    graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![x], vec![y]);
                } else if axes == [2, 3] && x_sh.len() == 4 {
                    graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
                } else if axes == [2] && x_sh.len() == 4 {
                    if graph.tensors[y.0].shape.len() == 3 {
                        graph.tensors[y.0].shape = vec![x_sh[0], x_sh[1], 1, x_sh[3]];
                    }
                    graph.add_node(node_name, GraphOp::AvgPool { kernel: [x_sh[2] as u32, 1], stride: [x_sh[2] as u32, 1], pads: [0, 0, 0, 0] }, vec![x], vec![y]);
                } else if axes == [3] && x_sh.len() == 4 {
                    if graph.tensors[y.0].shape.len() == 3 {
                        graph.tensors[y.0].shape = vec![x_sh[0], x_sh[1], x_sh[2], 1];
                    }
                    graph.add_node(node_name, GraphOp::AvgPool { kernel: [1, x_sh[3] as u32], stride: [1, x_sh[3] as u32], pads: [0, 0, 0, 0] }, vec![x], vec![y]);
                } else if x_sh.len() == 4 && (axes == [0, 1, 2, 3] || axes == [1, 2, 3]) {
                    let mid = graph.add_tensor(format!("{node_name}_gap"), vec![x_sh[0], x_sh[1], 1, 1], graph.tensors[x.0].dtype, graph.tensors[x.0].quant.clone(), TensorRole::Intermediate, None);
                    graph.tensors[y.0].shape = vec![x_sh[0], 1, 1, 1];
                    graph.add_node(format!("{node_name}_gap"), GraphOp::GlobalAvgPool, vec![x], vec![mid]);
                    graph.add_node(node_name, GraphOp::ReduceMean { axis: 1 }, vec![mid], vec![y]);
                } else {
                    bail!("Unsupported ReduceMean axes={axes:?} on shape {x_sh:?} (node {node_name})");
                }
            }
            "Pad" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let pads: Vec<i32> = if let Some(p_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    inits.get(p_in.as_str()).copied().map(extract_ints).unwrap_or_default()
                } else {
                    attr_ints(n, "pads", &[]).into_iter().map(|v| v as i32).collect()
                };
                if pads.iter().all(|&p| p == 0) {
                    alias_map.insert(canonical_act(&n.output[0]), x_name);
                } else {
                    bail!("Unsupported non-zero Pad pads={pads:?} (node {node_name})");
                }
            }
            "Pow" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let exp_vals = resolve_const_f32(&n.input[1]);
                let Some(ev) = exp_vals else { bail!("Unsupported dynamic Pow exponent (node {node_name})"); };
                if ev.len() == 1 && (ev[0] - 2.0).abs() < 1e-5 {
                    let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    graph.add_node(node_name, GraphOp::Mul, vec![x, x], vec![y]);
                } else {
                    bail!("Unsupported Pow exponent {:?} (node {node_name})", ev);
                }
            }
            "Div" => {
                let a_raw = &n.input[0];
                let b_raw = &n.input[1];
                if let Some(c_vals) = resolve_const_f32(b_raw) {
                    let x_name = resolve_alias(a_raw, &alias_map);
                    let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    let x_sh = graph.tensors[x.0].shape.clone();
                    let c = if x_sh.len() >= 2 { x_sh[1] } else { 1 };
                    let inv_vals: Vec<f32> = if c_vals.len() == 1 {
                        vec![1.0 / c_vals[0]; c]
                    } else if c_vals.len() == c {
                        c_vals.iter().map(|&v| 1.0 / v).collect()
                    } else {
                        bail!("Unsupported constant Div shape len={} vs C={} (node {node_name})", c_vals.len(), c);
                    };
                    let in_sc = match graph.tensors[x.0].quant { QuantParam::PerTensor { scale, .. } => scale, _ => 1.0 };
                    let mut w_data = Vec::with_capacity(c);
                    let mut w_scales = Vec::with_capacity(c);
                    for &v in &inv_vals {
                        let sc = (v.abs() / 127.0).max(1e-8);
                        w_data.push((v / sc).round().clamp(-127.0, 127.0) as i8 as u8);
                        w_scales.push(sc);
                    }
                    let w_tid = graph.add_tensor(format!("{node_name}_w"), vec![c, 1, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: w_scales.clone(), zps: vec![0; c] }, TensorRole::Constant, Some(w_data));
                    let b_tid = graph.add_tensor(format!("{node_name}_b"), vec![c], DType::Int32, QuantParam::PerChannel { axis: 0, scales: w_scales.iter().map(|&ws| ws * in_sc).collect(), zps: vec![0; c] }, TensorRole::Constant, Some(vec![0u8; c * 4]));
                    graph.add_node(node_name, GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: c as u32, dilation: [1, 1], act: ActKind::None }, vec![x, w_tid, b_tid], vec![y]);
                } else {
                    let a_name = resolve_alias(a_raw, &alias_map);
                    let b_name = resolve_alias(b_raw, &alias_map);
                    let a = get_act(&mut graph, &a_name, TensorRole::Intermediate)?;
                    let b = get_act(&mut graph, &b_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    if graph.tensors[b.0].shape.is_empty() && graph.tensors[a.0].shape.len() == 4 {
                        graph.tensors[b.0].shape = vec![1, 1, 1, 1];
                    }
                    graph.add_node(node_name, GraphOp::Div, vec![a, b], vec![y]);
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

                // Pass-through Reshape/Squeeze on batched `[B, C, H, W]` tensors (e.g. YamNet).
                if let Some(in_batch) = batched_tensors.get(&in0_cname).cloned() {
                    if !out_sh.is_empty() && out_sh[0] == in_batch.len() {
                        batched_tensors.insert(out_cname, in_batch);
                        continue;
                    }
                }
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
                        if let Some(&sc) = multi_head_scale.get(&in0_cname) {
                            multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        multi_head.insert(out_cname, (heads, is_t));
                        continue;
                    }
                    // Window multi-head merge `[B, S, H, D]` -> `[B, S, H*D]`: Concat heads per window
                    // and SpatialScatter2D back into full `[1, H*D, gh*ws_h, gw*ws_w]`.
                    if let Some(&(gh, gw, ws_h, ws_w, h_heads)) = win_multi_head.get(&in0_cname) {
                        let n_win = gh * gw;
                        if is_t
                            && heads.len() == n_win * h_heads
                            && out_sh == [n_win, ws_h * ws_w, h_heads * s_log]
                        {
                            let c_tot = h_heads * s_log;
                            let y = get_act(&mut graph, out_raw, TensorRole::Intermediate)?;
                            let y_dtype = graph.tensors[y.0].dtype;
                            let y_quant = graph.tensors[y.0].quant.clone();
                            graph.tensors[y.0].shape = vec![1, c_tot, gh * ws_h, gw * ws_w];
                            let mut win_tiles = Vec::with_capacity(n_win);
                            for wi in 0..n_win {
                                let w_heads: Vec<TensorId> =
                                    heads[wi * h_heads..(wi + 1) * h_heads].to_vec();
                                if w_heads.len() == 1 {
                                    win_tiles.push(w_heads[0]);
                                } else {
                                    let wt = graph.add_tensor(
                                        format!("{node_name}_w{wi}"),
                                        vec![1, c_tot, ws_h, ws_w],
                                        y_dtype,
                                        y_quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    graph.add_node(
                                        format!("{node_name}_w{wi}_cat"),
                                        GraphOp::Concat { axis: 1 },
                                        w_heads,
                                        vec![wt],
                                    );
                                    win_tiles.push(wt);
                                }
                            }
                            graph.add_node(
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
                            transposed_3d.insert(out_cname.clone());
                            win_partition.insert(out_cname, (gh, gw, ws_h, ws_w));
                            continue;
                        }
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
                    // 6D window partition/unpartition views backed by physical `[1, C, H, W]`.
                    if let Some(&(gh, ws_h, gw, ws_w, is_part)) = win_6d.get(&in0_cname) {
                        if is_part && out_sh == [gh * gw, ws_h * ws_w, c_phys] {
                            transposed_3d.insert(out_cname.clone());
                            win_partition.insert(out_cname.clone(), (gh, gw, ws_h, ws_w));
                            alias_map.insert(out_cname, x_name);
                            continue;
                        }
                        if !is_part && out_sh == [1, gh * ws_h, gw * ws_w, c_phys] {
                            transposed_3d.insert(out_cname.clone());
                            alias_map.insert(out_cname, x_name);
                            continue;
                        }
                    }
                    if let Some(&(gh, gw, ws_h, ws_w)) = win_partition.get(&in0_cname) {
                        if out_sh == [1, gh, gw, ws_h, ws_w, c_phys] {
                            transposed_3d.insert(out_cname.clone());
                            win_6d.insert(out_cname.clone(), (gh, ws_h, gw, ws_w, true));
                            alias_map.insert(out_cname, x_name);
                            continue;
                        }
                        if out_sh.len() == 4
                            && out_sh[0] == gh * gw
                            && out_sh[1] == ws_h * ws_w
                            && out_sh[2] * out_sh[3] == c_phys
                        {
                            transposed_3d.insert(out_cname.clone());
                            win_qkv_4d.insert(
                                out_cname.clone(),
                                (gh, gw, ws_h, ws_w, out_sh[2], out_sh[3]),
                            );
                            alias_map.insert(out_cname, x_name);
                            continue;
                        }
                    }
                    // `[1, H, W, C] -> [1, gh, ws_h, gw, ws_w, C]` window grid view.
                    if out_sh.len() == 6
                        && out_sh[0] == 1
                        && out_sh[1] * out_sh[2] * out_sh[3] * out_sh[4] == l_phys
                        && out_sh[5] == c_phys
                    {
                        transposed_3d.insert(out_cname.clone());
                        win_6d.insert(
                            out_cname.clone(),
                            (out_sh[1], out_sh[2], out_sh[3], out_sh[4], false),
                        );
                        alias_map.insert(out_cname, x_name);
                        continue;
                    }
                    // 5D QKV view `[1, L, 3, H, D]` from transposed_3d `[1, 3*H*D, 1, L]`.
                    if out_sh.len() == 5
                        && out_sh[0] == 1
                        && out_sh[1] == l_phys
                        && out_sh[2] * out_sh[3] * out_sh[4] == c_phys
                    {
                        qkv_5d.insert(out_cname, (x, l_phys, out_sh[2], out_sh[3], out_sh[4]));
                        continue;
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
                        transposed_3d.insert(out_cname.clone());
                        alias_map.insert(out_cname, x_name);
                        continue;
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
                        let x_dtype = graph.tensors[x.0].dtype;
                        let x_quant = graph.tensors[x.0].quant.clone();
                        let in_sc = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let out_q = qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                            .unwrap_or_else(|| x_quant.clone());
                        let mut raw_heads = Vec::with_capacity(h_cnt);
                        for hi in 0..h_cnt {
                            raw_heads.push(graph.add_tensor(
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
                            graph.add_node(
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
                                let w_tid = graph.add_tensor(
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
                                let b_tid = graph.add_tensor(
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
                                let nxt = graph.add_tensor(
                                    format!("{out_cname}_h{hi}_s{si}"),
                                    nxt_sh,
                                    x_dtype,
                                    if is_last { out_q.clone() } else { x_quant.clone() },
                                    TensorRole::Intermediate,
                                    None,
                                );
                                graph.add_node(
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
                        multi_head.insert(out_cname, (heads, true));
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

                // Zero-copy identity Slice (e.g. starts=[0,0], ends=full_shape, steps=[1,1]).
                {
                    let out_cname = canonical_act(&n.output[0]);
                    let in_orig_sh = shapes
                        .get(in0_cname.as_str())
                        .or_else(|| shapes.get(n.input[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    let out_orig_sh = shapes
                        .get(out_cname.as_str())
                        .or_else(|| shapes.get(n.output[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    if !in_orig_sh.is_empty()
                        && in_orig_sh == out_orig_sh
                        && starts.iter().all(|&s| s == 0)
                        && steps.iter().all(|&s| s == 1)
                    {
                        let x_name = resolve_alias(&n.input[0], &alias_map);
                        if transposed_3d.contains(&in0_cname)
                            || transposed_3d.contains(&canonical_act(&x_name))
                        {
                            transposed_3d.insert(out_cname.clone());
                        }
                        alias_map.insert(out_cname, x_name);
                        continue;
                    }
                }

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
                let a_is_init = inits.contains_key(n.input[0].as_str())
                    || scalar_const_override.contains_key(&canonical_act(&n.input[0]))
                    || const_tensor_override.contains_key(&canonical_act(&n.input[0]));
                let b_is_init = inits.contains_key(n.input[1].as_str())
                    || scalar_const_override.contains_key(&canonical_act(&n.input[1]))
                    || const_tensor_override.contains_key(&canonical_act(&n.input[1]));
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
                                    if let Some(&wm) = win_multi_head.get(&act_cname) {
                                        win_multi_head.insert(out_cname.clone(), wm);
                                    }
                                    multi_head.insert(out_cname, (heads, is_t));
                                    continue;
                                } else {
                                    // Pre-MatMul scalar scaling (e.g. Q * 1/sqrt(d_k)): defer into
                                    // the downstream MatMul's `scale_mul` for zero overhead.
                                    let prev_sc = multi_head_scale.get(&act_cname).copied().unwrap_or(1.0);
                                    multi_head_scale.insert(out_cname.clone(), prev_sc * cv);
                                    if let Some(&wm) = win_multi_head.get(&act_cname) {
                                        win_multi_head.insert(out_cname.clone(), wm);
                                    }
                                    multi_head.insert(out_cname, (heads, is_t));
                                    continue;
                                }
                            }
                        }
                    }
                    // Per-head relative position bias Add on multi-head / windowed attention scores:
                    // `[B, H, S, S] + [H, S, S]` (shared constant per head across all B windows).
                    if ot == "Add" {
                        if let Some((heads, is_t)) = multi_head.get(&act_cname).cloned() {
                            let (c_vals, c_dims): (Vec<f32>, Vec<usize>) =
                                if let Some(ct) = const_tensor_override.get(&canonical_act(const_raw)) {
                                    ct.clone()
                                } else if let Some(c_tp) = inits.get(const_raw.as_str()) {
                                    (extract_floats(c_tp), c_tp.dims.iter().map(|&d| d as usize).collect())
                                } else {
                                    (Vec::new(), Vec::new())
                                };
                            let h_cnt = win_multi_head
                                .get(&act_cname)
                                .map(|wm| wm.4)
                                .unwrap_or(heads.len());
                            let (c_h, c_m, c_n) = match c_dims.as_slice() {
                                &[h, m, n] => (h, m, n),
                                &[1, h, m, n] => (h, m, n),
                                _ => (0, 0, 0),
                            };
                            if c_h == h_cnt && c_m == c_n && c_m > 0 && heads.len() % h_cnt == 0 {
                                let out_cname = canonical_act(&n.output[0]);
                                let h0_sh = graph.tensors[heads[0].0].shape.clone();
                                let h_dtype = graph.tensors[heads[0].0].dtype;
                                let out_q = qparams_of(out_cname.as_str())
                                    .ok()
                                    .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                                    .unwrap_or_else(|| graph.tensors[heads[0].0].quant.clone());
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
                                    let b_tid = graph.add_tensor(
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
                                    let oh = graph.add_tensor(
                                        format!("{out_cname}_s{idx}"),
                                        h0_sh.clone(),
                                        h_dtype,
                                        out_q.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    let bt = bias_tids[idx % h_cnt];
                                    let pair = if b_is_init { vec![htid, bt] } else { vec![bt, htid] };
                                    graph.add_node(
                                        format!("{node_name}_s{idx}"),
                                        GraphOp::Add,
                                        pair,
                                        vec![oh],
                                    );
                                    out_heads.push(oh);
                                }
                                if let Some(&wm) = win_multi_head.get(&act_cname) {
                                    win_multi_head.insert(out_cname.clone(), wm);
                                }
                                multi_head.insert(out_cname, (out_heads, is_t));
                                continue;
                            }
                        }
                    }
                    let x_name = resolve_alias(act_raw, &alias_map);
                    let mut x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    let out_cname = canonical_act(&n.output[0]);
                    let act_is_t3d = transposed_3d.contains(&act_cname)
                        || transposed_3d.contains(&canonical_act(&x_name));
                    if let Some(&p) = packed_4d.get(&act_cname) {
                        graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        packed_4d.insert(out_cname.clone(), p);
                    } else if act_is_t3d {
                        graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                        transposed_3d.insert(out_cname.clone());
                        if let Some(&wp) = win_partition.get(&act_cname) {
                            win_partition.insert(out_cname.clone(), wp);
                        }
                    }
                    let (c_vals, c_dims): (Vec<f32>, Vec<usize>) =
                        if let Some(&sv) = scalar_const_override.get(&canonical_act(const_raw)) {
                            (vec![sv], vec![])
                        } else if let Some(ct) = const_tensor_override.get(&canonical_act(const_raw))
                        {
                            ct.clone()
                        } else {
                            let c_tp = inits[const_raw.as_str()];
                            (
                                extract_floats(c_tp),
                                c_tp.dims.iter().map(|&d| d as usize).collect(),
                            )
                        };
                    let mut x_sh = graph.tensors[x.0].shape.clone();
                    let in_sc = match &graph.tensors[x.0].quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    // Constant [T, C] or [1, T, C] (e.g. positional embedding) on transposed_3d [1, C, T] or [1, C, T, 1].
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
                        let c_tid = graph.add_tensor(
                            format!("{node_name}_pe_const"),
                            x_sh.clone(),
                            DType::Int8,
                            QuantParam::PerTensor { scale: q_sc, zp: q_zp },
                            TensorRole::Constant,
                            Some(q_data),
                        );
                        graph.tensors[y.0].shape = x_sh.clone();
                        let ops = if b_is_init { vec![x, c_tid] } else { vec![c_tid, x] };
                        graph.add_node(node_name, make_op(), ops, vec![y]);
                        continue;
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
                        if let Some(&cached) = transposed_3d_cache.get(&x) {
                            x = cached;
                        } else {
                            let xt = graph.add_tensor(
                                format!("{}_t3d", graph.tensors[x.0].name),
                                vec![1, c_ch, t_len],
                                graph.tensors[x.0].dtype,
                                graph.tensors[x.0].quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            if x_sh[0] != 1 {
                                graph.tensors[x.0].shape = vec![1, t_len, c_ch];
                            }
                            graph.add_node(
                                format!("Transpose_t3d_{}", graph.nodes.len()),
                                GraphOp::Transpose { perm: vec![0, 2, 1] },
                                vec![x],
                                vec![xt],
                            );
                            transposed_3d_cache.insert(x, xt);
                            x = xt;
                        }
                        x_sh = graph.tensors[x.0].shape.clone();
                        graph.tensors[y.0].shape = x_sh.clone();
                        transposed_3d.insert(out_cname.clone());
                    }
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
                    let a_cname = canonical_act(&n.input[0]);
                    let b_cname = canonical_act(&n.input[1]);
                    let out_cname = canonical_act(&n.output[0]);
                    // Multi-head broadcast mask Add/Mul: `[H, T, T] op [1, T, T]` (e.g. attention mask).
                    let mh_mask = if let Some((heads, is_t)) = multi_head.get(&a_cname).cloned() {
                        Some((heads, is_t, &n.input[1], false))
                    } else if let Some((heads, is_t)) = multi_head.get(&b_cname).cloned() {
                        Some((heads, is_t, &n.input[0], true))
                    } else {
                        None
                    };
                    if let Some((heads, is_t, other_raw, mh_is_rhs)) = mh_mask {
                        let o_name = resolve_alias(other_raw, &alias_map);
                        let mut o_tid = get_act(&mut graph, &o_name, TensorRole::Intermediate)?;
                        let o_sh = graph.tensors[o_tid.0].shape.clone();
                        let h_sh = graph.tensors[heads[0].0].shape.clone();
                        if is_t && o_sh.len() == 3 && o_sh[1] == h_sh[2] && o_sh[2] == h_sh[1] {
                            if let Some(&cached) = transposed_3d_cache.get(&o_tid) {
                                o_tid = cached;
                            } else {
                                let ot_tid = graph.add_tensor(
                                    format!("{}_mht", graph.tensors[o_tid.0].name),
                                    vec![1, o_sh[2], o_sh[1]],
                                    graph.tensors[o_tid.0].dtype,
                                    graph.tensors[o_tid.0].quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                graph.add_node(
                                    format!("{node_name}_mask_tr"),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![o_tid],
                                    vec![ot_tid],
                                );
                                transposed_3d_cache.insert(o_tid, ot_tid);
                                o_tid = ot_tid;
                            }
                        }
                        let out_q = qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                            .unwrap_or_else(|| graph.tensors[heads[0].0].quant.clone());
                        let h_dtype = graph.tensors[heads[0].0].dtype;
                        let mut out_heads = Vec::with_capacity(heads.len());
                        for (hi, htid) in heads.into_iter().enumerate() {
                            let oh = graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                h_sh.clone(),
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            let pair = if mh_is_rhs { vec![o_tid, htid] } else { vec![htid, o_tid] };
                            graph.add_node(format!("{node_name}_h{hi}"), make_op(), pair, vec![oh]);
                            out_heads.push(oh);
                        }
                        if let Some(&wm) = win_multi_head
                            .get(&a_cname)
                            .or_else(|| win_multi_head.get(&b_cname))
                        {
                            win_multi_head.insert(out_cname.clone(), wm);
                        }
                        multi_head.insert(out_cname, (out_heads, is_t));
                        continue;
                    }
                    let a_name = resolve_alias(&n.input[0], &alias_map);
                    let b_name = resolve_alias(&n.input[1], &alias_map);
                    let mut a = get_act(&mut graph, &a_name, TensorRole::Intermediate)?;
                    let mut b = get_act(&mut graph, &b_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    let a_t3d = transposed_3d.contains(&a_cname)
                        || transposed_3d.contains(&canonical_act(&a_name));
                    let b_t3d = transposed_3d.contains(&b_cname)
                        || transposed_3d.contains(&canonical_act(&b_name));
                    if let Some(&p) = packed_4d
                        .get(&a_cname)
                        .or_else(|| packed_4d.get(&b_cname))
                    {
                        graph.tensors[y.0].shape = vec![1, p.0 * p.1, p.2];
                        packed_4d.insert(out_cname, p);
                    } else if a_t3d || b_t3d {
                        if !a_t3d {
                            if let Some(&cached) = transposed_3d_cache.get(&a) {
                                a = cached;
                            } else {
                                let ash = graph.tensors[a.0].shape.clone();
                                if ash.len() == 3 && (ash[0] == 1 || ash[1] == 1) {
                                    let (t_len, c_ch) = if ash[0] == 1 {
                                        (ash[1], ash[2])
                                    } else {
                                        (ash[0], ash[2])
                                    };
                                    let at = graph.add_tensor(
                                        format!("{}_t3d", graph.tensors[a.0].name),
                                        vec![1, c_ch, t_len],
                                        graph.tensors[a.0].dtype,
                                        graph.tensors[a.0].quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    if ash[0] != 1 {
                                        graph.tensors[a.0].shape = vec![1, t_len, c_ch];
                                    }
                                    graph.add_node(
                                        format!("Transpose_t3d_{}", graph.nodes.len()),
                                        GraphOp::Transpose { perm: vec![0, 2, 1] },
                                        vec![a],
                                        vec![at],
                                    );
                                    transposed_3d_cache.insert(a, at);
                                    a = at;
                                }
                            }
                        }
                        if !b_t3d {
                            if let Some(&cached) = transposed_3d_cache.get(&b) {
                                b = cached;
                            } else {
                                let bsh = graph.tensors[b.0].shape.clone();
                                if bsh.len() == 3 && (bsh[0] == 1 || bsh[1] == 1) {
                                    let (t_len, c_ch) = if bsh[0] == 1 {
                                        (bsh[1], bsh[2])
                                    } else {
                                        (bsh[0], bsh[2])
                                    };
                                    let bt = graph.add_tensor(
                                        format!("{}_t3d", graph.tensors[b.0].name),
                                        vec![1, c_ch, t_len],
                                        graph.tensors[b.0].dtype,
                                        graph.tensors[b.0].quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    if bsh[0] != 1 {
                                        graph.tensors[b.0].shape = vec![1, t_len, c_ch];
                                    }
                                    graph.add_node(
                                        format!("Transpose_t3d_{}", graph.nodes.len()),
                                        GraphOp::Transpose { perm: vec![0, 2, 1] },
                                        vec![b],
                                        vec![bt],
                                    );
                                    transposed_3d_cache.insert(b, bt);
                                    b = bt;
                                }
                            }
                        }
                        graph.tensors[y.0].shape = graph.tensors[a.0].shape.clone();
                        transposed_3d.insert(out_cname);
                    }
                    graph.add_node(node_name, make_op(), vec![a, b], vec![y]);
                }
            }
            "Sigmoid" => {
                let in0_cname = canonical_act(&n.input[0]);
                if let Some(in_batch) = batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = canonical_act(&n.output[0]);
                    let out_q = qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            graph.tensors[x_b.0].shape.clone(),
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        graph.add_node(format!("{node_name}_b{bi}"), GraphOp::Sigmoid, vec![x_b], vec![y_b]);
                        out_batch.push(y_b);
                    }
                    batched_tensors.insert(out_cname, out_batch);
                    continue;
                }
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
                let in0_cname = canonical_act(&n.input[0]);
                if let Some(in_batch) = batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = canonical_act(&n.output[0]);
                    let out_q = qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            graph.tensors[x_b.0].shape.clone(),
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        graph.add_node(format!("{node_name}_b{bi}"), GraphOp::Relu, vec![x_b], vec![y_b]);
                        out_batch.push(y_b);
                    }
                    batched_tensors.insert(out_cname, out_batch);
                    continue;
                }
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                if transposed_3d.contains(&in0_cname)
                    || transposed_3d.contains(&canonical_act(&x_name))
                {
                    graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                    transposed_3d.insert(canonical_act(&n.output[0]));
                }
                graph.add_node(node_name, GraphOp::Relu, vec![x], vec![y]);
            }
            "Tanh" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::Tanh, vec![x], vec![y]);
            }
            "Cast" | "Identity" => {
                let in0_cname = canonical_act(&n.input[0]);
                let out_cname = canonical_act(&n.output[0]);
                if let Some(mh) = multi_head.get(&in0_cname).cloned() {
                    multi_head.insert(out_cname.clone(), mh);
                    if let Some(&sc) = multi_head_scale.get(&in0_cname) {
                        multi_head_scale.insert(out_cname, sc);
                    }
                } else {
                    let resolved = resolve_alias(&n.input[0], &alias_map);
                    if transposed_3d.contains(&in0_cname)
                        || transposed_3d.contains(&canonical_act(&resolved))
                    {
                        transposed_3d.insert(out_cname.clone());
                    }
                    alias_map.insert(out_cname, resolved);
                }
            }
            "Constant" => {}
            "Expand" => {
                let out_cname = canonical_act(&n.output[0]);
                if let Some(in_vals) = resolve_const_f32(&n.input[0]) {
                    let out_sh = shapes
                        .get(out_cname.as_str())
                        .or_else(|| shapes.get(n.output[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    let numel: usize = out_sh.iter().product();
                    if numel > 0 && !in_vals.is_empty() && numel % in_vals.len() == 0 {
                        let mut bcast = Vec::with_capacity(numel);
                        for _ in 0..(numel / in_vals.len()) {
                            bcast.extend_from_slice(&in_vals);
                        }
                        const_tensor_override.insert(out_cname, (bcast, out_sh));
                        continue;
                    }
                }
                bail!("Unsupported dynamic Expand node {node_name}");
            }
            "Gather" => {
                let out_cname = canonical_act(&n.output[0]);
                let raw_axis = attr_int(n, "axis", 0) as i32;
                // Case A: constant table Gather (e.g. ViT position_embedding lookup)
                if let (Some(table_tp), Some(idx_tp)) = (
                    inits.get(n.input[0].as_str()),
                    inits.get(n.input[1].as_str()),
                ) {
                    let t_dims: Vec<usize> = table_tp.dims.iter().map(|&d| d as usize).collect();
                    let t_vals = extract_floats(table_tp);
                    let idxs = extract_ints(idx_tp);
                    let out_sh = shapes
                        .get(out_cname.as_str())
                        .or_else(|| shapes.get(n.output[0].as_str()))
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
                        const_tensor_override.insert(out_cname, (gathered, out_sh));
                        continue;
                    }
                }
                let in0_cname = canonical_act(&n.input[0]);
                let x_name = resolve_alias(&n.input[0], &alias_map);
                // Case C: Contiguous frame-window Gather on transposed_3d `[G, chunk_h, C]` -> `[B, k, chunk_h, C]`
                // (e.g. YamNet `[7, 48, 64]` with indices `[[0,1],[1,2],...,[5,6]]` -> 6 frames `[1, 1, 96, 64]`).
                if (transposed_3d.contains(&in0_cname) || transposed_3d.contains(&canonical_act(&x_name)))
                    && raw_axis == 0
                {
                    if let Some(idx_tp) = inits.get(n.input[1].as_str()) {
                        let idx_dims: Vec<usize> = idx_tp.dims.iter().map(|&d| d as usize).collect();
                        let idx_v = extract_ints(idx_tp);
                        let in_sh_orig = shapes
                            .get(in0_cname.as_str())
                            .or_else(|| shapes.get(n.input[0].as_str()))
                            .cloned()
                            .unwrap_or_default();
                        if idx_dims.len() == 2 && in_sh_orig.len() == 3 {
                            let (b_cnt, win_k) = (idx_dims[0], idx_dims[1]);
                            let (_g_cnt, chunk_h, c_dim) = (in_sh_orig[0], in_sh_orig[1], in_sh_orig[2]);
                            let contiguous_wins = (0..b_cnt).all(|bi| {
                                (1..win_k).all(|ki| idx_v[bi * win_k + ki] == idx_v[bi * win_k] + ki as i32)
                            });
                            if contiguous_wins {
                                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                                let x_sh = graph.tensors[x.0].shape.clone();
                                let t_len = if x_sh.len() == 4 { x_sh[2] * x_sh[3] } else { x_sh[2] };
                                let x_dtype = graph.tensors[x.0].dtype;
                                let x_quant = graph.tensors[x.0].quant.clone();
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
                                        let cur_sc = match &graph.tensors[cur.0].quant {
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
                                        let w_tid = graph.add_tensor(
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
                                        let b_tid = graph.add_tensor(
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
                                        let nxt = graph.add_tensor(
                                            format!("{node_name}_u{si}"),
                                            vec![1, next_c, t_len, next_w],
                                            x_dtype,
                                            x_quant.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        );
                                        graph.add_node(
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
                                        let bt = graph.add_tensor(
                                            format!("{out_cname}_b{bi}"),
                                            vec![1, 1, win_h, c_dim],
                                            x_dtype,
                                            x_quant.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        );
                                        graph.add_node(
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
                                    batched_tensors.insert(out_cname, batch_outs);
                                    continue;
                                }
                            }
                        }
                    }
                }
                // Case B: CLS token Gather(x, idx=0, axis=1) on transposed_3d `[1, C, T]` / `[1, C, 1, T]`
                let idx_vals = inits.get(n.input[1].as_str()).map(|tp| extract_ints(tp));
                if (transposed_3d.contains(&in0_cname) || transposed_3d.contains(&canonical_act(&x_name)))
                    && raw_axis == 1
                    && idx_vals.as_deref() == Some(&[0])
                {
                    let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    let xsh = graph.tensors[x.0].shape.clone();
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
                    let x_dtype = graph.tensors[x.0].dtype;
                    let x_quant = graph.tensors[x.0].quant.clone();
                    let in_sc = match &x_quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    let ws = 1.0f32 / 127.0f32;
                    let mut cur = x;
                    graph.tensors[y.0].shape = vec![1, c_dim, 1, 1];
                    transposed_3d.insert(out_cname);
                    for si in 0..steps {
                        let sh = *fh_list.get(si).unwrap_or(&1);
                        let sw = *fw_list.get(si).unwrap_or(&1);
                        cur_h /= sh;
                        cur_w /= sw;
                        let is_last = si + 1 == steps;
                        let nxt = if is_last {
                            y
                        } else {
                            graph.add_tensor(
                                format!("{node_name}_cls_s{si}"),
                                vec![1, c_dim, cur_h, cur_w],
                                x_dtype,
                                x_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            )
                        };
                        let w_tid = graph.add_tensor(
                            format!("{node_name}_cls_s{si}_w"),
                            vec![c_dim, 1, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel { axis: 0, scales: vec![ws; c_dim], zps: vec![0; c_dim] },
                            TensorRole::Constant,
                            Some(vec![127i8 as u8; c_dim]),
                        );
                        let b_tid = graph.add_tensor(
                            format!("{node_name}_cls_s{si}_b"),
                            vec![c_dim],
                            DType::Int32,
                            QuantParam::PerChannel { axis: 0, scales: vec![in_sc * ws; c_dim], zps: vec![0; c_dim] },
                            TensorRole::Constant,
                            Some(vec![0u8; c_dim * 4]),
                        );
                        graph.add_node(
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
                    continue;
                }
                bail!("Unsupported Gather node {node_name} (axis={raw_axis})");
            }
            "Exp" => {
                if let Some(cv) = resolve_const_f32(&n.input[0]) {
                    if cv.len() == 1 {
                        scalar_const_override.insert(canonical_act(&n.output[0]), cv[0].exp());
                        continue;
                    }
                }
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(
                    node_name,
                    GraphOp::UnaryAct { act: ActKind::Exp },
                    vec![x],
                    vec![y],
                );
            }
            "Einsum" => {
                let eq = attr_str(n, "equation").unwrap_or("");
                if eq == "bchw,bkc->bkhw" && n.input.len() == 2 {
                    let f_name = resolve_alias(&n.input[0], &alias_map);
                    let t_name = resolve_alias(&n.input[1], &alias_map);
                    let feat = get_act(&mut graph, &f_name, TensorRole::Intermediate)?;
                    let mut txt = get_act(&mut graph, &t_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    let t_cname = canonical_act(&n.input[1]);
                    if !transposed_3d.contains(&t_cname)
                        && !transposed_3d.contains(&canonical_act(&t_name))
                    {
                        let tsh = graph.tensors[txt.0].shape.clone();
                        if tsh.len() == 3 && tsh[0] == 1 {
                            if let Some(&cached) = transposed_3d_cache.get(&txt) {
                                txt = cached;
                            } else {
                                let tt = graph.add_tensor(
                                    format!("{}_t3d", graph.tensors[txt.0].name),
                                    vec![1, tsh[2], tsh[1]],
                                    graph.tensors[txt.0].dtype,
                                    graph.tensors[txt.0].quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                graph.add_node(
                                    format!("Transpose_t3d_{}", graph.nodes.len()),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![txt],
                                    vec![tt],
                                );
                                transposed_3d_cache.insert(txt, tt);
                                txt = tt;
                            }
                        }
                    }
                    graph.add_node(
                        node_name,
                        GraphOp::MatMul {
                            trans_a: true,
                            trans_b: false,
                            scale_mul: 1.0,
                        },
                        vec![txt, feat],
                        vec![y],
                    );
                } else {
                    bail!("Unsupported Einsum equation '{eq}' (node {node_name})");
                }
            }
            "LayerNormalization" => {
                let in0_cname = canonical_act(&n.input[0]);
                let out_cname = canonical_act(&n.output[0]);
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let mut x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let eps = attr_float(n, "epsilon", 1e-5);
                if !transposed_3d.contains(&in0_cname)
                    && !transposed_3d.contains(&canonical_act(&x_name))
                {
                    let xsh = graph.tensors[x.0].shape.clone();
                    if xsh.len() == 3 && (xsh[0] == 1 || xsh[1] == 1) {
                        let (t_len, c_dim) = if xsh[0] == 1 {
                            (xsh[1], xsh[2])
                        } else {
                            (xsh[0], xsh[2])
                        };
                        if let Some(&cached) = transposed_3d_cache.get(&x) {
                            x = cached;
                        } else {
                            let xt = graph.add_tensor(
                                format!("{}_t3d", graph.tensors[x.0].name),
                                vec![1, c_dim, t_len],
                                graph.tensors[x.0].dtype,
                                graph.tensors[x.0].quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            if xsh[0] != 1 {
                                graph.tensors[x.0].shape = vec![1, t_len, c_dim];
                            }
                            graph.add_node(
                                format!("Transpose_t3d_{}", graph.nodes.len()),
                                GraphOp::Transpose { perm: vec![0, 2, 1] },
                                vec![x],
                                vec![xt],
                            );
                            transposed_3d_cache.insert(x, xt);
                            x = xt;
                        }
                    }
                }
                let c_dim = graph.tensors[x.0].shape[1];
                let gamma_f = n
                    .input
                    .get(1)
                    .and_then(|s| resolve_const_f32(s))
                    .unwrap_or_else(|| vec![1.0f32; c_dim]);
                let beta_f = n
                    .input
                    .get(2)
                    .and_then(|s| resolve_const_f32(s))
                    .unwrap_or_else(|| vec![0.0f32; c_dim]);
                let mut g_bytes = Vec::with_capacity(gamma_f.len() * 4);
                for &v in &gamma_f {
                    g_bytes.extend_from_slice(&v.to_le_bytes());
                }
                let mut b_bytes = Vec::with_capacity(beta_f.len() * 4);
                for &v in &beta_f {
                    b_bytes.extend_from_slice(&v.to_le_bytes());
                }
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
                graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                if let Some(&wp) = win_partition.get(&in0_cname) {
                    win_partition.insert(out_cname.clone(), wp);
                }
                transposed_3d.insert(out_cname);
                graph.add_node(
                    node_name,
                    GraphOp::LayerNorm { eps, var_max: None },
                    vec![x, g_tid, b_tid],
                    vec![y],
                );
            }
            "HardSigmoid" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let alpha = attr_float(n, "alpha", 0.2);
                let beta = attr_float(n, "beta", 0.5);
                graph.add_node(node_name, GraphOp::HardSigmoid { alpha, beta }, vec![x], vec![y]);
            }
            "HardSwish" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::HardSwish, vec![x], vec![y]);
            }
            "Gelu" => {
                let in0_cname = canonical_act(&n.input[0]);
                let out_cname = canonical_act(&n.output[0]);
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                if transposed_3d.contains(&in0_cname) || transposed_3d.contains(&canonical_act(&x_name)) {
                    graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                    transposed_3d.insert(out_cname.clone());
                    if let Some(&wp) = win_partition.get(&in0_cname) {
                        win_partition.insert(out_cname, wp);
                    }
                }
                graph.add_node(node_name, GraphOp::Gelu, vec![x], vec![y]);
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

                // Windowed QKV Split along axis=3: `[B, S, H, 3*D] -> Q/K/V [B, S, H, D]`.
                // Extract per-head full `[1, D, H_img, W_img]` once via 1x1 Conv, then SpatialCrop2D
                // each `(wy, wx)` window into `B * H` multi_head slices `[1, D, ws_h, ws_w]` (`is_t = true`).
                if let Some(&(gh, gw, ws_h, ws_w, h_dim, m_dim)) = win_qkv_4d.get(&in0_cname) {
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
                        let x_dtype = graph.tensors[x.0].dtype;
                        let x_quant = graph.tensors[x.0].quant.clone();
                        let in_sc = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let ws = 1.0f32 / 127.0f32;
                        let mut m_off = 0usize;
                        for (si, (&m_i, out_raw)) in splits.iter().zip(n.output.iter()).enumerate() {
                            let out_cname = canonical_act(out_raw);
                            let out_q = qparams_of(out_cname.as_str())
                                .ok()
                                .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                                .unwrap_or_else(|| x_quant.clone());
                            let mut full_heads = Vec::with_capacity(h_dim);
                            for hi in 0..h_dim {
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
                                let fh = graph.add_tensor(
                                    format!("{out_cname}_full_h{hi}"),
                                    vec![1, m_i, full_h, full_w],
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
                                    vec![fh],
                                );
                                full_heads.push(fh);
                            }
                            let mut slices = Vec::with_capacity(gh * gw * h_dim);
                            for wy in 0..gh {
                                for wx in 0..gw {
                                    let wi = wy * gw + wx;
                                    for (hi, &fh) in full_heads.iter().enumerate() {
                                        let wh = graph.add_tensor(
                                            format!("{out_cname}_w{wi}_h{hi}"),
                                            vec![1, m_i, ws_h, ws_w],
                                            x_dtype,
                                            out_q.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        );
                                        graph.add_node(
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
                            multi_head.insert(out_cname.clone(), (slices, true));
                            win_multi_head.insert(out_cname, (gh, gw, ws_h, ws_w, h_dim));
                            m_off += m_i;
                        }
                        continue;
                    }
                }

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
                let x_is_t3d = transposed_3d.contains(&in0_cname)
                    || transposed_3d.contains(&canonical_act(&x_name));
                let rank = graph.tensors[x.0].shape.len() as i32;
                let mut axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                if x_is_t3d && axis == 2 {
                    axis = 1;
                    let t_len = graph.tensors[x.0].shape[2];
                    if splits.is_empty() && !outs.is_empty() {
                        let dim = graph.tensors[x.0].shape[1];
                        let n_out = outs.len();
                        let base = dim / n_out;
                        let rem = dim % n_out;
                        splits = (0..n_out).map(|i| base + usize::from(i < rem)).collect();
                    }
                    for (&o_tid, (&sp, o_raw)) in
                        outs.iter().zip(splits.iter().zip(n.output.iter()))
                    {
                        graph.tensors[o_tid.0].shape = vec![1, sp, t_len];
                        transposed_3d.insert(canonical_act(o_raw));
                    }
                } else if splits.is_empty() && !outs.is_empty() {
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
                if let Some(&(gh, ws_h, gw, ws_w, is_part)) = win_6d.get(&in0_cname) {
                    if perm == [0, 1, 3, 2, 4, 5] {
                        let x_name = resolve_alias(&n.input[0], &alias_map);
                        transposed_3d.insert(out_cname.clone());
                        win_6d.insert(out_cname.clone(), (gh, ws_h, gw, ws_w, !is_part));
                        alias_map.insert(out_cname, x_name);
                        continue;
                    }
                }
                if let Some((heads, is_t)) = multi_head.get(&in0_cname).cloned() {
                    if perm == [0, 1, 3, 2] || perm == [0, 2, 1] || perm == [0, 2, 3, 1] {
                        if let Some(&sc) = multi_head_scale.get(&in0_cname) {
                            multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        if let Some(&wm) = win_multi_head.get(&in0_cname) {
                            win_multi_head.insert(out_cname.clone(), wm);
                        }
                        multi_head.insert(out_cname, (heads, !is_t));
                        continue;
                    }
                    if perm == [0, 2, 1, 3] {
                        // Head-merge or head-axis swap `[B, H, L, D] <-> [B, L, H, D]`; handled directly by downstream ops.
                        if let Some(&sc) = multi_head_scale.get(&in0_cname) {
                            multi_head_scale.insert(out_cname.clone(), sc);
                        }
                        if let Some(&wm) = win_multi_head.get(&in0_cname) {
                            win_multi_head.insert(out_cname.clone(), wm);
                        }
                        multi_head.insert(out_cname, (heads, is_t));
                        continue;
                    }
                }
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let x_sh = graph.tensors[x.0].shape.clone();
                let x_is_t3d = transposed_3d.contains(&in0_cname)
                    || transposed_3d.contains(&canonical_act(&x_name));
                // Zero-copy swap of unit batch dim: [1, T, C] <-> [T, 1, C].
                if perm == [1, 0, 2] && x_sh.len() == 3 && (x_sh[0] == 1 || x_sh[1] == 1) {
                    if x_is_t3d {
                        transposed_3d.insert(out_cname.clone());
                    }
                    alias_map.insert(out_cname, x_name);
                    continue;
                }
                // Zero-copy exit from transposed_3d: `[1, 1, L, C]` (physical `[1, C, 1, L]`)
                // with `perm = [0, 3, 1, 2]` becomes `[1, C, 1, L]`.
                if x_is_t3d && perm == [0, 3, 1, 2] {
                    alias_map.insert(out_cname, x_name);
                    continue;
                }
                // Zero-copy exit from transposed_3d: logical `[1, T, C]` (physical `[1, C, T]`)
                // with `perm = [0, 2, 1]` becomes `[1, C, T]`.
                if x_is_t3d && perm == [0, 2, 1] {
                    alias_map.insert(out_cname, x_name);
                    continue;
                }
                // Zero-copy entry into transposed_3d: `[1, C, L]` (or `[1, C, 1, L]` / `[1, C, L, 1]`)
                // with `perm = [0, 2, 1]` becomes logical `[1, L, C]`.
                // Note: do NOT mutate 4D `[1, C, L, 1]` shape in-place, because a producing
                // 1D Conv+Act needs output shape `[1, C, L, 1]` (not factored `[1, C, H, W]`)!
                let in0_orig_is_3d_flat = x_sh.len() == 4
                    && shapes
                        .get(in0_cname.as_str())
                        .or_else(|| shapes.get(n.input[0].as_str()))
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
                    let in_rank = shapes
                        .get(in0_cname.as_str())
                        .or_else(|| shapes.get(n.input[0].as_str()))
                        .map(|s| s.len() as i32)
                        .unwrap_or(4);
                    let ax = if raw_axis < 0 { raw_axis + in_rank } else { raw_axis };
                    if ax == in_rank - 1 {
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
                        if let Some(&wm) = win_multi_head.get(&in0_cname) {
                            win_multi_head.insert(out_cname.clone(), wm);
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
                if (transposed_3d.contains(&in0_cname)
                    || transposed_3d.contains(&canonical_act(&x_name)))
                    && axis == 2
                {
                    graph.tensors[y.0].shape = graph.tensors[x.0].shape.clone();
                    transposed_3d.insert(out_cname);
                    graph.add_node(node_name, GraphOp::Softmax { axis: 1 }, vec![x], vec![y]);
                } else {
                    graph.add_node(node_name, GraphOp::Softmax { axis }, vec![x], vec![y]);
                }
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
                        let out_sh_orig = shapes
                            .get(out_cname.as_str())
                            .or_else(|| shapes.get(n.output[0].as_str()))
                            .cloned()
                            .unwrap_or_default();
                        let (m_out, n_out) = if out_sh_orig.len() >= 2 {
                            (
                                out_sh_orig[out_sh_orig.len() - 2],
                                out_sh_orig[out_sh_orig.len() - 1],
                            )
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
                        if let Some(&wm) = win_multi_head
                            .get(&a_cname)
                            .or_else(|| win_multi_head.get(&b_cname))
                        {
                            win_multi_head.insert(out_cname.clone(), wm);
                        }
                        multi_head.insert(out_cname, (out_heads, out_is_t));
                        continue;
                    }
                }

                // Static-weight MatMul(X, W_const [K, N]) -> 1x1 Conv (supports both pre-quantized
                // per-channel DequantizeLinear(W_i8 [K, N]) and raw float initializers).
                let static_mm_weight: Option<(usize, usize, Vec<u8>, Vec<f32>)> =
                    if let Some(dq) = dq_by_out.get(n.input[1].as_str()) {
                        if let (Some(wq_tp), Some(ws_tp)) = (
                            inits.get(dq.input[0].as_str()),
                            inits.get(dq.input[1].as_str()),
                        ) {
                            let w_dims: Vec<usize> = wq_tp.dims.iter().map(|&d| d as usize).collect();
                            if w_dims.len() == 2 && wq_tp.data_type() == 3 {
                                let (k_dim, n_dim) = (w_dims[0], w_dims[1]);
                                let raw_kn = extract_raw_bytes(wq_tp);
                                let mut sc = extract_floats(ws_tp);
                                if sc.len() == 1 && n_dim > 1 {
                                    sc = vec![sc[0]; n_dim];
                                }
                                if raw_kn.len() == k_dim * n_dim && sc.len() == n_dim {
                                    let mut w_nk = vec![0u8; n_dim * k_dim];
                                    for o in 0..n_dim {
                                        for k in 0..k_dim {
                                            w_nk[o * k_dim + k] = raw_kn[k * n_dim + o];
                                        }
                                    }
                                    Some((k_dim, n_dim, w_nk, sc))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else if let Some(w_tp) = inits.get(n.input[1].as_str()) {
                        let w_dims: Vec<usize> = w_tp.dims.iter().map(|&d| d as usize).collect();
                        if w_dims.len() == 2 {
                            let (k_dim, n_dim) = (w_dims[0], w_dims[1]);
                            let wf = extract_floats(w_tp);
                            let mut w_q = vec![0u8; n_dim * k_dim];
                            let mut w_scales = vec![0.0f32; n_dim];
                            let mut max_w_sc = 0.0f32;
                            for o in 0..n_dim {
                                let mut ma = 0.0f32;
                                for k in 0..k_dim {
                                    ma = ma.max(wf[k * n_dim + o].abs());
                                }
                                let sc = (ma / 127.0).max(1e-7);
                                w_scales[o] = sc;
                                if sc > max_w_sc {
                                    max_w_sc = sc;
                                }
                            }
                            let min_w_sc = (max_w_sc / 512.0).max(1e-7);
                            for o in 0..n_dim {
                                let sc = w_scales[o].max(min_w_sc);
                                w_scales[o] = sc;
                                for k in 0..k_dim {
                                    w_q[o * k_dim + k] =
                                        (wf[k * n_dim + o] / sc).round().clamp(-127.0, 127.0) as i8 as u8;
                                }
                            }
                            Some((k_dim, n_dim, w_q, w_scales))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                if let Some((k_dim, n_dim, w_q, w_scales)) = static_mm_weight {
                    let x_name = resolve_alias(&n.input[0], &alias_map);
                    let mut x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                    let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                    {
                        let x_is_t3d = transposed_3d.contains(&a_cname)
                            || transposed_3d.contains(&canonical_act(&x_name));
                        let xsh = graph.tensors[x.0].shape.clone();
                        if x_is_t3d {
                            let l_dim = if xsh.len() == 4 { xsh[2] * xsh[3] } else { xsh[2] };
                            graph.tensors[y.0].shape = if xsh.len() == 4
                                && (l_dim <= 64 || (xsh[2] > 1 && xsh[3] > 1))
                            {
                                vec![1, n_dim, xsh[2], xsh[3]]
                            } else {
                                vec![1, n_dim, l_dim]
                            };
                            transposed_3d.insert(out_cname.clone());
                            if let Some(&wp) = win_partition.get(&a_cname) {
                                win_partition.insert(out_cname.clone(), wp);
                            }
                        } else if xsh.len() == 3 && (xsh[0] == 1 || xsh[1] == 1) && xsh[2] == k_dim
                        {
                            let t_len = if xsh[0] == 1 { xsh[1] } else { xsh[0] };
                            if let Some(&cached) = transposed_3d_cache.get(&x) {
                                x = cached;
                            } else {
                                let xt = graph.add_tensor(
                                    format!("{}_t3d", graph.tensors[x.0].name),
                                    vec![1, k_dim, t_len],
                                    graph.tensors[x.0].dtype,
                                    graph.tensors[x.0].quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                if xsh[0] != 1 {
                                    graph.tensors[x.0].shape = vec![1, t_len, k_dim];
                                }
                                graph.add_node(
                                    format!("Transpose_t3d_{}", graph.nodes.len()),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![x],
                                    vec![xt],
                                );
                                transposed_3d_cache.insert(x, xt);
                                x = xt;
                            }
                            graph.tensors[y.0].shape = vec![1, n_dim, t_len];
                            transposed_3d.insert(out_cname.clone());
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
                let raw_axis = attr_int(n, "axis", 1) as i32;
                let out_cname = canonical_act(&n.output[0]);
                // Multi-head sequence-axis Concat (e.g. KV-cache `[H, T_prev, D] + [H, 1, D] -> [H, T_prev+1, D]`).
                let all_mh = !n.input.is_empty()
                    && n.input.iter().all(|inp| multi_head.contains_key(&canonical_act(inp)));
                if all_mh && raw_axis == 1 {
                    let first_mh = multi_head[&canonical_act(&n.input[0])].clone();
                    let h_cnt = first_mh.0.len();
                    let all_t = n
                        .input
                        .iter()
                        .all(|inp| {
                            let m = &multi_head[&canonical_act(inp)];
                            m.0.len() == h_cnt && m.1
                        });
                    if all_t {
                        let out_q = qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                            .unwrap_or_else(|| graph.tensors[first_mh.0[0].0].quant.clone());
                        let h_dtype = graph.tensors[first_mh.0[0].0].dtype;
                        let d_dim = graph.tensors[first_mh.0[0].0].shape[1];
                        let t_tot: usize = n
                            .input
                            .iter()
                            .map(|inp| {
                                let sh = &graph.tensors[multi_head[&canonical_act(inp)].0[0].0].shape;
                                if sh.len() == 4 { sh[2] * sh[3] } else { sh[2] }
                            })
                            .sum();
                        let mut out_heads = Vec::with_capacity(h_cnt);
                        for hi in 0..h_cnt {
                            let h_ins: Vec<TensorId> = n
                                .input
                                .iter()
                                .map(|inp| multi_head[&canonical_act(inp)].0[hi])
                                .collect();
                            let oh = graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                vec![1, d_dim, t_tot],
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.add_node(
                                format!("{node_name}_h{hi}"),
                                GraphOp::Concat { axis: 2 },
                                h_ins,
                                vec![oh],
                            );
                            out_heads.push(oh);
                        }
                        multi_head.insert(out_cname, (out_heads, true));
                        continue;
                    }
                }
                // Prepend constant CLS token `[1, 1, C]` to transposed_3d `[1, C, 1, T]` (e.g. CLIP ViT).
                if n.input.len() == 2 && raw_axis == 1 {
                    let c0 = canonical_act(&n.input[0]);
                    let c1 = canonical_act(&n.input[1]);
                    let cls_pair = if let Some(ct) = const_tensor_override.get(&c0).cloned() {
                        Some((ct, &n.input[1], true))
                    } else if let Some(ct) = const_tensor_override.get(&c1).cloned() {
                        Some((ct, &n.input[0], false))
                    } else {
                        None
                    };
                    if let Some(((cls_vals, cls_dims), act_raw, cls_first)) = cls_pair {
                        let act_cname = canonical_act(act_raw);
                        let act_name = resolve_alias(act_raw, &alias_map);
                        if (transposed_3d.contains(&act_cname)
                            || transposed_3d.contains(&canonical_act(&act_name)))
                            && cls_dims.len() == 3
                            && cls_dims[0] == 1
                            && cls_dims[1] == 1
                        {
                            let act_tid = get_act(&mut graph, &act_name, TensorRole::Intermediate)?;
                            let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                            let ash = graph.tensors[act_tid.0].shape.clone();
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
                                let a_dtype = graph.tensors[act_tid.0].dtype;
                                let a_quant = graph.tensors[act_tid.0].quant.clone();
                                let y_quant = graph.tensors[y.0].quant.clone();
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
                                    let w_tid = graph.add_tensor(
                                        format!("{node_name}_clsgen_s{si}_w"),
                                        vec![c_dim, 1, 1, 1],
                                        DType::Int8,
                                        QuantParam::PerChannel { axis: 0, scales: vec![ws; c_dim], zps: vec![0; c_dim] },
                                        TensorRole::Constant,
                                        Some(w_vals),
                                    );
                                    let b_tid = graph.add_tensor(
                                        format!("{node_name}_clsgen_s{si}_b"),
                                        vec![c_dim],
                                        DType::Int32,
                                        QuantParam::PerChannel { axis: 0, scales: vec![bs; c_dim], zps: vec![0; c_dim] },
                                        TensorRole::Constant,
                                        Some(b_bytes),
                                    );
                                    let nxt = graph.add_tensor(
                                        format!("{node_name}_clsgen_s{si}"),
                                        vec![1, c_dim, cur_h, cur_w],
                                        a_dtype,
                                        if is_last { y_quant.clone() } else { a_quant.clone() },
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    graph.add_node(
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
                                graph.tensors[y.0].shape = if t_tot <= 64 {
                                    vec![1, c_dim, 1, t_tot]
                                } else {
                                    vec![1, c_dim, t_tot]
                                };
                                transposed_3d.insert(out_cname);
                                let cat_ins = if cls_first { vec![cur, act_tid] } else { vec![act_tid, cur] };
                                graph.add_node(node_name, GraphOp::Concat { axis: 2 }, cat_ins, vec![y]);
                                continue;
                            }
                        }
                    }
                }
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
                let y_rank = graph.tensors[y.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + y_rank } else { raw_axis };

                let all_transposed_3d = !n.input.is_empty()
                    && n.input
                        .iter()
                        .all(|inp| transposed_3d.contains(&canonical_act(inp)));
                if all_transposed_3d && axis == 1 {
                    let k_dim = graph.tensors[ins[0].0].shape[1];
                    let n_tot: usize = ins.iter().map(|&t| graph.tensors[t.0].shape[2]).sum();
                    graph.tensors[y.0].shape = vec![1, k_dim, n_tot];
                    transposed_3d.insert(canonical_act(&n.output[0]));
                    graph.add_node(node_name, GraphOp::Concat { axis: 2 }, ins, vec![y]);
                } else if packed_branches.len() == ins.len() && !packed_branches.is_empty() && axis == 2 {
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
        let out_cname = canonical_act(oname);
        if let Some((heads, is_t)) = multi_head.get(&out_cname).cloned() {
            let orig_sh = shapes.get(oname).cloned().unwrap_or_default();
            if is_t && orig_sh.len() == 4 && orig_sh[0] == 1 && orig_sh[1] == heads.len() {
                let (h_cnt, t_len, d_dim) = (orig_sh[1], orig_sh[2], orig_sh[3]);
                let mut rem = d_dim;
                let mut factors = Vec::new();
                for f in [4usize, 3, 2] {
                    while rem % f == 0 {
                        factors.push(f);
                        rem /= f;
                    }
                }
                if rem == 1 && !factors.is_empty() {
                    let h0_dtype = graph.tensors[heads[0].0].dtype;
                    let h0_quant = graph.tensors[heads[0].0].quant.clone();
                    let out_quant = qparams_of(oname)
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| h0_quant.clone());
                    let ws = 1.0f32 / 127.0f32;
                    let mut exp_heads = Vec::with_capacity(h_cnt);
                    for (hi, htid) in heads.into_iter().enumerate() {
                        // Ensure 4D `[1, D, T, 1]` shape for ConvTranspose width unfolding.
                        let mut cur = htid;
                        if graph.tensors[cur.0].shape.len() == 3 {
                            graph.tensors[cur.0].shape = vec![1, d_dim, t_len, 1];
                        }
                        let mut cur_c = d_dim;
                        let mut cur_w = 1usize;
                        for (si, &f) in factors.iter().rev().enumerate() {
                            let next_c = cur_c / f;
                            let next_w = cur_w * f;
                            let cur_sc = match &graph.tensors[cur.0].quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            // ONNX ConvTranspose weight shape `[IC, OC, kh, kw]`:
                            // `ic = kx * next_c + oc` maps channel `ic` to `(oc, kx)`.
                            let mut w_data = vec![0u8; cur_c * next_c * f];
                            for kx in 0..f {
                                for oc in 0..next_c {
                                    let ic = kx * next_c + oc;
                                    w_data[(ic * next_c + oc) * f + kx] = 127i8 as u8;
                                }
                            }
                            let w_tid = graph.add_tensor(
                                format!("{oname}_kv_h{hi}_u{si}_w"),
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
                            let b_tid = graph.add_tensor(
                                format!("{oname}_kv_h{hi}_u{si}_b"),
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
                            let nxt = graph.add_tensor(
                                format!("{oname}_kv_h{hi}_u{si}"),
                                vec![1, next_c, t_len, next_w],
                                h0_dtype,
                                out_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.add_node(
                                format!("{oname}_kv_h{hi}_u{si}"),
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
                        exp_heads.push(cur);
                    }
                    let final_out = graph.add_tensor(
                        oname.to_string(),
                        vec![1, h_cnt, t_len, d_dim],
                        h0_dtype,
                        out_quant,
                        TensorRole::Output,
                        None,
                    );
                    graph.add_node(
                        format!("{oname}_kv_cat"),
                        GraphOp::Concat { axis: 1 },
                        exp_heads,
                        vec![final_out],
                    );
                    if !graph.outputs.contains(&final_out) {
                        graph.outputs.push(final_out);
                    }
                    continue;
                }
            }
        }
        if let Some(batch_outs) = batched_tensors.get(&out_cname).cloned() {
            let b_cnt = batch_outs.len();
            let b0_sh = graph.tensors[batch_outs[0].0].shape.clone();
            let c_dim = b0_sh[1];
            let b0_dtype = graph.tensors[batch_outs[0].0].dtype;
            let b0_quant = graph.tensors[batch_outs[0].0].quant.clone();
            let cat_tid = graph.add_tensor(
                format!("{oname}_bcat"),
                vec![1, c_dim, b_cnt],
                b0_dtype,
                b0_quant.clone(),
                TensorRole::Intermediate,
                None,
            );
            graph.add_node(
                format!("{oname}_bcat"),
                GraphOp::Concat { axis: 2 },
                batch_outs,
                vec![cat_tid],
            );
            let final_out = graph.add_tensor(
                oname.to_string(),
                vec![1, b_cnt, c_dim],
                b0_dtype,
                b0_quant,
                TensorRole::Output,
                None,
            );
            graph.add_node(
                format!("{oname}_btr"),
                GraphOp::Transpose { perm: vec![0, 2, 1] },
                vec![cat_tid],
                vec![final_out],
            );
            if !graph.outputs.contains(&final_out) {
                graph.outputs.push(final_out);
            }
            continue;
        }
        let resolved = resolve_alias(oname, &alias_map);
        let mut out_tid = get_act(&mut graph, &resolved, TensorRole::Output)?;
        if transposed_3d.contains(&out_cname)
            || transposed_3d.contains(&canonical_act(&resolved))
        {
            let orig_sh = shapes.get(oname).cloned().unwrap_or_default();
            let cur_sh = graph.tensors[out_tid.0].shape.clone();
            let (k_dim, n_dim) = if cur_sh.len() == 3 {
                (cur_sh[1], cur_sh[2])
            } else if cur_sh.len() == 4 && (cur_sh[2] == 1 || cur_sh[3] == 1) {
                (cur_sh[1], cur_sh[2] * cur_sh[3])
            } else {
                (0, 0)
            };
            if k_dim > 0
                && n_dim > 1
                && (cur_sh.len() == 3 || orig_sh == [1, n_dim, k_dim] || orig_sh == [n_dim, k_dim])
            {
                let final_out = graph.add_tensor(
                    format!("{oname}_tr_out"),
                    vec![1, n_dim, k_dim],
                    graph.tensors[out_tid.0].dtype,
                    graph.tensors[out_tid.0].quant.clone(),
                    TensorRole::Output,
                    None,
                );
                graph.tensors[out_tid.0].role = TensorRole::Intermediate;
                graph.add_node(
                    format!("{oname}_out_transpose"),
                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                    vec![out_tid],
                    vec![final_out],
                );
                out_tid = final_out;
            }
        }
        graph.tensors[out_tid.0].role = TensorRole::Output;
        if !graph.outputs.contains(&out_tid) {
            graph.outputs.push(out_tid);
        }
        if oname == out_name {
            graph.tensors[out_tid.0].name = out_name.to_string();
        }
    }
    for (tid, iname) in in_tids {
        graph.tensors[tid.0].name = iname;
    }
    Ok(graph)
}
