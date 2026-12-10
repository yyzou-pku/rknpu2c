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

    // Track zero-cost layout aliases (e.g. Flatten / Reshape [1, C, 1, 1] <-> [1, C]).
    let mut alias_map: HashMap<String, String> = HashMap::new();
    let resolve_alias = |raw: &str, alias_map: &HashMap<String, String>| -> String {
        let mut cur = canonical_act(raw);
        while let Some(next) = alias_map.get(&cur) {
            cur = next.clone();
        }
        cur
    };

    for (node_idx, n) in og.node.iter().enumerate() {
        if gelu_skip_nodes.contains(&node_idx) || shape_only_nodes.contains(&node_idx) {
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
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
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
            "ReduceMean" | "GlobalAveragePool" => {
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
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
                let x_name = resolve_alias(&n.input[0], &alias_map);
                let x = get_act(&mut graph, &x_name, TensorRole::Intermediate)?;
                let in_sh = &graph.tensors[x.0].shape;
                let out_raw = &n.output[0];
                let out_cname = canonical_act(out_raw);
                let out_sh = shapes
                    .get(out_cname.as_str())
                    .or_else(|| shapes.get(out_raw.as_str()))
                    .cloned()
                    .unwrap_or_default();
                let is_spatial_flatten = in_sh.len() == 4
                    && out_sh.len() == 3
                    && in_sh[0] == out_sh[0]
                    && in_sh[1] == out_sh[1]
                    && in_sh[2] * in_sh[3] == out_sh[2];
                let is_trivial = in_sh == &out_sh
                    || is_spatial_flatten
                    || (in_sh.len() == 4
                        && in_sh[2] == 1
                        && in_sh[3] == 1
                        && out_sh == vec![in_sh[0], in_sh[1]])
                    || (out_sh.len() == 4
                        && out_sh[2] == 1
                        && out_sh[3] == 1
                        && in_sh == &vec![out_sh[0], out_sh[1]]);
                if is_trivial {
                    alias_map.insert(out_cname, x_name);
                } else {
                    bail!(
                        "Unsupported non-trivial {ot} from {:?} to {:?} (node {node_name})",
                        in_sh,
                        out_sh
                    );
                }
            }
            "Add" => {
                let a = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let b = get_act(&mut graph, &n.input[1], TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::Add, vec![a, b], vec![y]);
            }
            "Mul" => {
                let a = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let b = get_act(&mut graph, &n.input[1], TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::Mul, vec![a, b], vec![y]);
            }
            "Sigmoid" => {
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::Sigmoid, vec![x], vec![y]);
            }
            "Relu" => {
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                graph.add_node(node_name, GraphOp::Relu, vec![x], vec![y]);
            }
            "HardSigmoid" => {
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let alpha = attr_float(n, "alpha", 0.2);
                let beta = attr_float(n, "beta", 0.5);
                graph.add_node(node_name, GraphOp::HardSigmoid { alpha, beta }, vec![x], vec![y]);
            }
            "Clip" => {
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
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
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let alpha = attr_float(n, "alpha", 0.01);
                graph.add_node(node_name, GraphOp::LeakyRelu { alpha }, vec![x], vec![y]);
            }
            "Split" => {
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let mut outs = Vec::with_capacity(n.output.len());
                for o in &n.output {
                    outs.push(get_act(&mut graph, o, TensorRole::Intermediate)?);
                }
                let raw_axis = attr_int(n, "axis", 0) as i32;
                let rank = graph.tensors[x.0].shape.len() as i32;
                let axis = if raw_axis < 0 { raw_axis + rank } else { raw_axis };
                let mut splits: Vec<usize> = if let Some(sp_in) = n.input.get(1).filter(|s| !s.is_empty()) {
                    if let Some(tp) = inits.get(sp_in.as_str()) {
                        extract_ints(tp).into_iter().map(|v| v as usize).collect()
                    } else {
                        Vec::new()
                    }
                } else {
                    attr_ints(n, "split", &[]).into_iter().map(|v| v as usize).collect()
                };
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
            "ConvTranspose" => {
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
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
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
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
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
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
                for inp in &n.input {
                    let resolved = resolve_alias(inp, &alias_map);
                    ins.push(get_act(&mut graph, &resolved, TensorRole::Intermediate)?);
                }
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let axis = attr_int(n, "axis", 1) as i32;
                graph.add_node(node_name, GraphOp::Concat { axis }, ins, vec![y]);
            }
            "Resize" => {
                let x = get_act(&mut graph, &n.input[0], TensorRole::Intermediate)?;
                let y = get_act(&mut graph, &n.output[0], TensorRole::Intermediate)?;
                let xsh = &graph.tensors[x.0].shape;
                let ysh = &graph.tensors[y.0].shape;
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

    let out_tid = get_act(&mut graph, out_name, TensorRole::Output)?;
    graph.tensors[out_tid.0].role = TensorRole::Output;
    graph.outputs.push(out_tid);
    graph.tensors[in_tid.0].name = in_name.to_string();
    graph.tensors[out_tid.0].name = out_name.to_string();
    Ok(graph)
}
