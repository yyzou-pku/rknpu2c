//! Pure Rust ONNX static PTQ quantizer (zero Python / zero PyO3):
//! 1. Preprocesses ONNX protobuf (`override_shape`, strip `Identity`, fold `Conv+BN` and `Conv/ConvTranspose+Add(bias)`).
//! 2. Runs full-operator f32 forward calibration & static shape inference via pure-Rust `tract-onnx`.
//! 3. Computes 2048-bin Percentile (99.99%) activation ranges (matching ORT `CalibrationMethod.Percentile`).
//! 4. Emits a standard ONNX QDQ `ModelProto` (`QuantizeLinear` / `DequantizeLinear`, per-channel INT8 weights, INT32 biases).

use crate::frontend::onnx::proto;
use anyhow::{anyhow, bail, Context, Result};
use clap::ValueEnum;
use prost::Message;
use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::Path;
use tract_onnx::prelude::*;

const HIST_BINS: usize = 2048;
const PERCENTILE: f64 = 99.99;

/// Activation range calibration algorithm for pure-Rust static PTQ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum CalibMethod {
    /// 2048-bin histogram clipped at 99.99% (matches ORT CalibrationMethod.Percentile).
    Percentile,
    /// 2048-bin Entropy / KL-divergence minimization (matches TensorRT / ORT Entropy).
    Kl,
    /// 2048-bin asymmetric L2/MSE minimization (matches Rockchip MMSE / PyTorch HistogramObserver).
    Mse,
    /// Exact observed min/max without tail clipping.
    Minmax,
}

// ---------------------------------------------------------------------------
// Protobuf tensor helpers
// ---------------------------------------------------------------------------
fn extract_f32(t: &proto::TensorProto) -> Vec<f32> {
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

pub fn make_f32_tensor(name: String, dims: Vec<i64>, data: &[f32]) -> proto::TensorProto {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    proto::TensorProto {
        dims,
        data_type: Some(1), // FLOAT
        name: Some(name),
        raw_data: Some(raw),
        ..Default::default()
    }
}

fn make_i8_tensor(name: String, dims: Vec<i64>, data: &[i8]) -> proto::TensorProto {
    let raw: Vec<u8> = data.iter().map(|&v| v as u8).collect();
    proto::TensorProto {
        dims,
        data_type: Some(3), // INT8
        name: Some(name),
        raw_data: Some(raw),
        ..Default::default()
    }
}

fn make_i32_tensor(name: String, dims: Vec<i64>, data: &[i32]) -> proto::TensorProto {
    let mut raw = Vec::with_capacity(data.len() * 4);
    for &v in data {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    proto::TensorProto {
        dims,
        data_type: Some(6), // INT32
        name: Some(name),
        raw_data: Some(raw),
        ..Default::default()
    }
}

pub fn make_value_info(name: String, shape: &[usize], elem_type: i32) -> proto::ValueInfoProto {
    let dims = shape
        .iter()
        .map(|&d| proto::tensor_shape_proto::Dimension {
            value: Some(proto::tensor_shape_proto::dimension::Value::DimValue(d as i64)),
            denotation: None,
        })
        .collect();
    proto::ValueInfoProto {
        name: Some(name),
        r#type: Some(proto::TypeProto {
            value: Some(proto::type_proto::Value::TensorType(
                proto::type_proto::Tensor {
                    elem_type: Some(elem_type),
                    shape: Some(proto::TensorShapeProto { dim: dims }),
                },
            )),
            denotation: None,
        }),
        doc_string: None,
        metadata_props: Vec::new(),
    }
}

// ---------------------------------------------------------------------------
// Step 1: Pure-Rust ONNX preprocessing (static shape, strip Identity, fold Constant/BN/bias)
// ---------------------------------------------------------------------------
fn constant_node_to_initializer(n: &proto::NodeProto) -> Option<proto::TensorProto> {
    let out = n.output.first()?.clone();
    for a in &n.attribute {
        match a.name() {
            "value" => {
                if let Some(mut t) = a.t.clone() {
                    t.name = Some(out);
                    return Some(t);
                }
            }
            "value_float" => {
                return Some(make_f32_tensor(out, vec![], &[a.f()]));
            }
            "value_floats" => {
                return Some(make_f32_tensor(out, vec![a.floats.len() as i64], &a.floats));
            }
            "value_int" => {
                return Some(proto::TensorProto {
                    dims: vec![],
                    data_type: Some(7), // INT64
                    name: Some(out),
                    int64_data: vec![a.i()],
                    ..Default::default()
                });
            }
            "value_ints" => {
                return Some(proto::TensorProto {
                    dims: vec![a.ints.len() as i64],
                    data_type: Some(7), // INT64
                    name: Some(out),
                    int64_data: a.ints.clone(),
                    ..Default::default()
                });
            }
            _ => {}
        }
    }
    None
}

pub fn prepare_static_onnx(model: &mut proto::ModelProto, override_shape: Option<&[usize]>) -> Result<()> {
    // Preserve the original opset version during preprocessing so tract-onnx
    // interprets opset < 13 nodes (e.g. Unsqueeze/Slice/Split with attributes)
    // using their original schema. Opset is upgraded to >= 13 only when emitting QDQ.
    let g = model
        .graph
        .as_mut()
        .ok_or_else(|| anyhow!("ONNX model has no graph"))?;

    // Strip initializers duplicated in graph.input (common in ONNX IR < 4 and Paddle2ONNX exports)
    // so graph.input[0] is always a true runtime activation input.
    {
        let init_names: HashSet<String> = g
            .initializer
            .iter()
            .map(|t| t.name().to_string())
            .collect();
        g.input.retain(|vi| !init_names.contains(vi.name()));
    }

    if let Some(shape) = override_shape {
        if let Some(in0) = g.input.first_mut() {
            let name = in0.name().to_string();
            *in0 = make_value_info(name, shape, 1);
        }
        // Clear stale dynamic value_info / output shapes so tract-onnx infers concrete shapes cleanly.
        g.value_info.clear();
        for out in &mut g.output {
            out.r#type = None;
        }
    }

    // 1. Strip Identity nodes, fold Constant nodes into graph initializers,
    // and upgrade legacy opset-9 Upsample -> opset-11 Resize (along with opset-9 Slice attrs -> inputs).
    let has_upsample = g.node.iter().any(|n| n.op_type() == "Upsample");
    if has_upsample {
        for op in &mut model.opset_import {
            let dom = op.domain();
            if (dom.is_empty() || dom == "ai.onnx") && op.version() < 11 {
                op.version = Some(11);
            }
        }
    }
    let g = model
        .graph
        .as_mut()
        .ok_or_else(|| anyhow!("ONNX model has no graph"))?;
    let mut alias: HashMap<String, String> = HashMap::new();
    let old_nodes = std::mem::take(&mut g.node);
    let mut new_nodes = Vec::with_capacity(old_nodes.len());
    let mut slice_idx = 0usize;
    for mut n in old_nodes {
        for inp in &mut n.input {
            if let Some(a) = alias.get(inp.as_str()) {
                *inp = a.clone();
            }
        }
        if n.op_type() == "Identity" && !n.input.is_empty() && !n.output.is_empty() {
            alias.insert(n.output[0].clone(), n.input[0].clone());
            continue;
        }
        if n.op_type() == "Constant" {
            if let Some(tp) = constant_node_to_initializer(&n) {
                g.initializer.push(tp);
                continue;
            }
        }
        if n.op_type() == "Upsample" && n.input.len() == 2 {
            let x_in = n.input[0].clone();
            let sc_in = n.input[1].clone();
            let roi_name = format!("upsample_roi_{slice_idx}");
            slice_idx += 1;
            g.initializer.push(make_f32_tensor(roi_name.clone(), vec![0], &[]));
            n.op_type = Some("Resize".to_string());
            n.input = vec![x_in, roi_name, sc_in];
        } else if has_upsample && n.op_type() == "Slice" && n.input.len() == 1 {
            // Upgrade opset-9 Slice(x, starts=[..], ends=[..], axes=[..]) -> opset-11 Slice(x, starts, ends, axes)
            let starts: Vec<i64> = n.attribute.iter().find(|a| a.name() == "starts").map(|a| a.ints.clone()).unwrap_or_default();
            let ends: Vec<i64> = n.attribute.iter().find(|a| a.name() == "ends").map(|a| a.ints.clone()).unwrap_or_default();
            let axes: Vec<i64> = n.attribute.iter().find(|a| a.name() == "axes").map(|a| a.ints.clone()).unwrap_or_default();
            let mk_i64 = |name: String, vals: Vec<i64>| proto::TensorProto {
                dims: vec![vals.len() as i64],
                data_type: Some(7),
                name: Some(name),
                int64_data: vals,
                ..Default::default()
            };
            let s_name = format!("slice_starts_{slice_idx}");
            let e_name = format!("slice_ends_{slice_idx}");
            g.initializer.push(mk_i64(s_name.clone(), starts));
            g.initializer.push(mk_i64(e_name.clone(), ends));
            n.input.push(s_name);
            n.input.push(e_name);
            if !axes.is_empty() {
                let a_name = format!("slice_axes_{slice_idx}");
                g.initializer.push(mk_i64(a_name.clone(), axes));
                n.input.push(a_name);
            }
            n.attribute.clear();
            slice_idx += 1;
        }
        new_nodes.push(n);
    }
    g.node = new_nodes;
    for out in &mut g.output {
        if let Some(a) = alias.get(out.name()) {
            out.name = Some(a.clone());
        }
    }

    // 2. Fold Conv + BatchNormalization / Add(const) / Mul(const) to fixed point
    let mut init_map: HashMap<String, proto::TensorProto> = g
        .initializer
        .iter()
        .map(|t| (t.name().to_string(), t.clone()))
        .collect();
    let mut dead = vec![false; g.node.len()];
    let mut extra_inits: Vec<proto::TensorProto> = Vec::new();

    for _round in 0..4 {
        let mut users: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, n) in g.node.iter().enumerate() {
            if dead[idx] {
                continue;
            }
            for inp in &n.input {
                users.entry(inp.clone()).or_default().push(idx);
            }
        }
        let mut round_changed = false;
        for i in 0..g.node.len() {
        if dead[i] {
            continue;
        }
        let op_type = g.node[i].op_type().to_string();
        let out_name = match g.node[i].output.first() {
            Some(s) => s.clone(),
            None => continue,
        };
        let u_list = match users.get(&out_name) {
            Some(v) if v.len() == 1 => v.clone(),
            _ => continue,
        };
        let u_idx = u_list[0];
        if dead[u_idx] {
            continue;
        }

        if op_type == "Conv" && g.node[u_idx].op_type() == "BatchNormalization" {
            let bn = &g.node[u_idx];
            if bn.input.len() >= 5 && bn.input[1..5].iter().all(|k| init_map.contains_key(k)) {
                let w_name_orig = g.node[i].input[1].clone();
                if let Some(w_tp) = init_map.get(&w_name_orig) {
                    let w = extract_f32(w_tp);
                    let w_dims = w_tp.dims.clone();
                    let oc = w_dims[0] as usize;
                    let b = if g.node[i].input.len() > 2 {
                        init_map
                            .get(&g.node[i].input[2])
                            .map(extract_f32)
                            .unwrap_or_else(|| vec![0.0; oc])
                    } else {
                        vec![0.0; oc]
                    };
                    let gamma = extract_f32(&init_map[&bn.input[1]]);
                    let beta = extract_f32(&init_map[&bn.input[2]]);
                    let mean = extract_f32(&init_map[&bn.input[3]]);
                    let var = extract_f32(&init_map[&bn.input[4]]);
                    let eps = bn
                        .attribute
                        .iter()
                        .find(|a| a.name() == "epsilon")
                        .map_or(1e-5f32, |a| a.f());

                    let stride_c = w.len() / oc.max(1);
                    let mut w_new = vec![0.0f32; w.len()];
                    let mut b_new = vec![0.0f32; oc];
                    for c in 0..oc {
                        let scale = gamma[c] / (var[c] + eps).sqrt();
                        b_new[c] = (b[c] - mean[c]) * scale + beta[c];
                        let base = c * stride_c;
                        for k in 0..stride_c {
                            w_new[base + k] = w[base + k] * scale;
                        }
                    }

                    let new_w_name = format!("{w_name_orig}_bnf");
                    let new_b_name = format!("{}_bnf_b", g.node[i].name());
                    let w_new_tp = make_f32_tensor(new_w_name.clone(), w_dims, &w_new);
                    let b_new_tp = make_f32_tensor(new_b_name.clone(), vec![oc as i64], &b_new);
                    init_map.insert(new_w_name.clone(), w_new_tp.clone());
                    init_map.insert(new_b_name.clone(), b_new_tp.clone());
                    extra_inits.push(w_new_tp);
                    extra_inits.push(b_new_tp);

                    g.node[i].input[1] = new_w_name;
                    if g.node[i].input.len() > 2 {
                        g.node[i].input[2] = new_b_name;
                    } else {
                        g.node[i].input.push(new_b_name);
                    }
                    g.node[i].output[0] = g.node[u_idx].output[0].clone();
                    dead[u_idx] = true;
                    round_changed = true;
                }
            }
        } else if (op_type == "Conv" || op_type == "ConvTranspose")
            && g.node[u_idx].op_type() == "Add"
            && g.node[u_idx].input.len() == 2
        {
            let other = if g.node[u_idx].input[0] == out_name {
                g.node[u_idx].input[1].clone()
            } else {
                g.node[u_idx].input[0].clone()
            };
            if let Some(b_tp) = init_map.get(&other) {
                let w_tp_opt = init_map.get(&g.node[i].input[1]);
                let b_arr = extract_f32(b_tp);
                let oc = w_tp_opt
                    .map(|w| {
                        if op_type == "ConvTranspose" && w.dims.len() >= 2 {
                            w.dims[1] as usize
                        } else {
                            w.dims[0] as usize
                        }
                    })
                    .unwrap_or(b_arr.len());
                if b_arr.len() == oc || b_arr.len() == 1 {
                    let mut b_new = if g.node[i].input.len() > 2 {
                        init_map
                            .get(&g.node[i].input[2])
                            .map(extract_f32)
                            .unwrap_or_else(|| vec![0.0; oc])
                    } else {
                        vec![0.0; oc]
                    };
                    for c in 0..oc {
                        b_new[c] += if b_arr.len() == 1 { b_arr[0] } else { b_arr[c] };
                    }
                    let new_b_name = format!("{}_folded_b_{i}", g.node[i].name());
                    let b_new_tp =
                        make_f32_tensor(new_b_name.clone(), vec![oc as i64], &b_new);
                    init_map.insert(new_b_name.clone(), b_new_tp.clone());
                    extra_inits.push(b_new_tp);
                    if g.node[i].input.len() > 2 {
                        g.node[i].input[2] = new_b_name;
                    } else {
                        g.node[i].input.push(new_b_name);
                    }
                    g.node[i].output[0] = g.node[u_idx].output[0].clone();
                    dead[u_idx] = true;
                    round_changed = true;
                }
            }
        } else if op_type == "Conv"
            && g.node[u_idx].op_type() == "Mul"
            && g.node[u_idx].input.len() == 2
        {
            let other = if g.node[u_idx].input[0] == out_name {
                g.node[u_idx].input[1].clone()
            } else {
                g.node[u_idx].input[0].clone()
            };
            if let (Some(c_tp), Some(w_tp)) =
                (init_map.get(&other), init_map.get(&g.node[i].input[1]))
            {
                let c_arr = extract_f32(c_tp);
                let w_dims = w_tp.dims.clone();
                let oc = w_dims[0] as usize;
                if c_arr.len() == 1 || c_arr.len() == oc {
                    let mut w_new = extract_f32(w_tp);
                    let stride_c = w_new.len() / oc.max(1);
                    for c in 0..oc {
                        let s = if c_arr.len() == 1 { c_arr[0] } else { c_arr[c] };
                        let base = c * stride_c;
                        for k in 0..stride_c {
                            w_new[base + k] *= s;
                        }
                    }
                    let new_w_name = format!("{}_mulf_{i}", g.node[i].input[1]);
                    let w_new_tp = make_f32_tensor(new_w_name.clone(), w_dims, &w_new);
                    init_map.insert(new_w_name.clone(), w_new_tp.clone());
                    extra_inits.push(w_new_tp);
                    g.node[i].input[1] = new_w_name;

                    if g.node[i].input.len() > 2 {
                        if let Some(b_tp) = init_map.get(&g.node[i].input[2]) {
                            let mut b_new = extract_f32(b_tp);
                            for c in 0..oc.min(b_new.len()) {
                                let s = if c_arr.len() == 1 { c_arr[0] } else { c_arr[c] };
                                b_new[c] *= s;
                            }
                            let new_b_name = format!("{}_mulf_b_{i}", g.node[i].name());
                            let b_new_tp =
                                make_f32_tensor(new_b_name.clone(), vec![oc as i64], &b_new);
                            init_map.insert(new_b_name.clone(), b_new_tp.clone());
                            extra_inits.push(b_new_tp);
                            g.node[i].input[2] = new_b_name;
                        }
                    }
                    g.node[i].output[0] = g.node[u_idx].output[0].clone();
                    dead[u_idx] = true;
                    round_changed = true;
                }
            }
        }
        }
        if !round_changed {
            break;
        }
    }

    g.initializer.extend(extra_inits);
    let mut keep_idx = 0usize;
    g.node.retain(|_| {
        let k = !dead[keep_idx];
        keep_idx += 1;
        k
    });

    // 3. Lower any remaining standalone BatchNormalization (e.g. pre-activation BN in ResNet-v2)
    // into an exact 1x1 depthwise Conv (group = C) with folded scale & bias.
    let mut bn_extra_inits: Vec<proto::TensorProto> = Vec::new();
    for (idx, n) in g.node.iter_mut().enumerate() {
        if n.op_type() != "BatchNormalization" || n.input.len() < 5 {
            continue;
        }
        if !n.input[1..5].iter().all(|k| init_map.contains_key(k)) {
            continue;
        }
        let gamma = extract_f32(&init_map[&n.input[1]]);
        let beta = extract_f32(&init_map[&n.input[2]]);
        let mean = extract_f32(&init_map[&n.input[3]]);
        let var = extract_f32(&init_map[&n.input[4]]);
        let oc = gamma.len();
        if oc == 0 || beta.len() != oc || mean.len() != oc || var.len() != oc {
            continue;
        }
        let eps = n
            .attribute
            .iter()
            .find(|a| a.name() == "epsilon")
            .map_or(1e-5f32, |a| a.f());
        let mut w_new = vec![0.0f32; oc];
        let mut b_new = vec![0.0f32; oc];
        for c in 0..oc {
            let sc = gamma[c] / (var[c] + eps).sqrt();
            w_new[c] = sc;
            b_new[c] = beta[c] - mean[c] * sc;
        }
        let w_name = format!("bn_dw_{idx}_w");
        let b_name = format!("bn_dw_{idx}_b");
        bn_extra_inits.push(make_f32_tensor(w_name.clone(), vec![oc as i64, 1, 1, 1], &w_new));
        bn_extra_inits.push(make_f32_tensor(b_name.clone(), vec![oc as i64], &b_new));

        let x_in = n.input[0].clone();
        n.op_type = Some("Conv".to_string());
        n.input = vec![x_in, w_name, b_name];
        n.attribute = vec![
            proto::AttributeProto {
                name: Some("group".to_string()),
                i: Some(oc as i64),
                r#type: Some(2), // INT
                ..Default::default()
            },
            proto::AttributeProto {
                name: Some("kernel_shape".to_string()),
                ints: vec![1, 1],
                r#type: Some(7), // INTS
                ..Default::default()
            },
            proto::AttributeProto {
                name: Some("strides".to_string()),
                ints: vec![1, 1],
                r#type: Some(7),
                ..Default::default()
            },
            proto::AttributeProto {
                name: Some("pads".to_string()),
                ints: vec![0, 0, 0, 0],
                r#type: Some(7),
                ..Default::default()
            },
        ];
    }
    g.initializer.extend(bn_extra_inits);

    Ok(())
}

// ---------------------------------------------------------------------------
// Step 2: Calibration sample loader (.npy v1/v2/v3 or deterministic random)
// ---------------------------------------------------------------------------
fn load_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    if bytes.len() < 10 || &bytes[0..6] != b"\x93NUMPY" {
        bail!("{} is not a valid .npy file", path.display());
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = if major == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (
            u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize,
            12,
        )
    };
    let data_start = hdr_start + hdr_len;
    let hdr = std::str::from_utf8(&bytes[hdr_start..data_start])
        .context("Invalid UTF-8 in .npy header")?;
    if !hdr.contains("<f4") && !hdr.contains("=f4") {
        bail!("Calibration .npy must have float32 ('<f4') dtype; got header: {hdr}");
    }
    let shape_pos = hdr
        .find("'shape'")
        .or_else(|| hdr.find("\"shape\""))
        .context("Missing 'shape' in .npy header")?;
    let lparen = hdr[shape_pos..].find('(').context("Missing '(' in shape")? + shape_pos;
    let rparen = hdr[lparen..].find(')').context("Missing ')' in shape")? + lparen;
    let shape: Vec<usize> = hdr[lparen + 1..rparen]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<usize>().context("Invalid dim in .npy shape"))
        .collect::<Result<Vec<_>>>()?;

    let raw = &bytes[data_start..];
    let expected: usize = shape.iter().product();
    if raw.len() < expected * 4 {
        bail!(
            ".npy data truncated: expected {} f32 elements, got {} bytes",
            expected,
            raw.len()
        );
    }
    let data: Vec<f32> = raw[..expected * 4]
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((shape, data))
}

fn load_calibration_samples(cal_npy: Option<&Path>, in_shape: &[usize]) -> Result<Vec<Vec<f32>>> {
    let elem_per_sample: usize = in_shape.iter().product();
    if let Some(p) = cal_npy {
        let (shape, data) = load_npy_f32(p)?;
        if shape.len() == 4 && shape[0] > 1 {
            let n = shape[0];
            let single = data.len() / n;
            return Ok((0..n)
                .map(|i| data[i * single..(i + 1) * single].to_vec())
                .collect());
        }
        if data.len() == elem_per_sample {
            return Ok(vec![data]);
        }
        bail!(
            "Calibration .npy shape {:?} does not match input shape {:?}",
            shape,
            in_shape
        );
    }

    // Deterministic Xorshift64 PRNG in [0.0, 1.0), 4 samples (matching previous default)
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut samples = Vec::with_capacity(4);
    for _ in 0..4 {
        let mut buf = Vec::with_capacity(elem_per_sample);
        for _ in 0..elem_per_sample {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            buf.push(u);
        }
        samples.push(buf);
    }
    Ok(samples)
}

// ---------------------------------------------------------------------------
// Step 3: tract-onnx full-operator calibration & static shape inference
// ---------------------------------------------------------------------------
struct CalibResult {
    ranges: HashMap<String, (f32, f32)>,
    shapes: HashMap<String, Vec<usize>>,
}

fn compute_percentile_range(min_v: f32, max_v: f32, hist: &[u64], total: u64) -> (f32, f32) {
    if total == 0 || (max_v - min_v).abs() < 1e-12 {
        return (min_v, max_v);
    }
    let tail = ((1.0 - PERCENTILE / 100.0) * 0.5 * (total as f64)).round() as u64;
    let bin_w = (max_v - min_v) / (HIST_BINS as f32);

    let mut lo_bin = 0usize;
    let mut acc = 0u64;
    for (b, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc > tail {
            lo_bin = b;
            break;
        }
    }

    let mut hi_bin = HIST_BINS - 1;
    acc = 0;
    for (b, &cnt) in hist.iter().enumerate().rev() {
        acc += cnt;
        if acc > tail {
            hi_bin = b;
            break;
        }
    }

    let rmin = min_v + (lo_bin as f32) * bin_w;
    let rmax = min_v + ((hi_bin + 1) as f32) * bin_w;
    (rmin.max(min_v), rmax.min(max_v))
}

/// Compute optimal asymmetric `[rmin, rmax]` minimizing exact L2 quantization error (MSE)
/// over the 2048-bin histogram (matches Rockchip MMSE / PyTorch HistogramObserver).
fn compute_mse_range(min_v: f32, max_v: f32, hist: &[u64], total: u64) -> (f32, f32) {
    if total == 0 || (max_v - min_v).abs() < 1e-12 {
        return (min_v, max_v);
    }
    let n = hist.len();
    let bin_w = (max_v - min_v) / (n as f32);
    let mut nz: Vec<(f64, f64)> = Vec::with_capacity(n);
    for (b, &cnt) in hist.iter().enumerate() {
        if cnt > 0 {
            let x = (min_v as f64) + ((b as f64) + 0.5) * (bin_w as f64);
            nz.push((x, cnt as f64));
        }
    }
    if nz.len() <= 1 {
        return (min_v, max_v);
    }

    let mse_for = |lo: f64, hi: f64| -> f64 {
        let lo0 = lo.min(0.0);
        let hi0 = hi.max(0.0);
        let sc = ((hi0 - lo0) / 255.0).max(1e-7);
        let zp = (-128.0 - lo0 / sc).round().clamp(-128.0, 127.0);
        let inv_sc = 1.0 / sc;
        let mut err = 0.0f64;
        for &(x, cnt) in &nz {
            let q = (x * inv_sc + zp).round().clamp(-128.0, 127.0);
            let dq = (q - zp) * sc;
            let d = x - dq;
            err += cnt * d * d;
        }
        err
    };

    let lo_orig = (min_v as f64).min(0.0);
    let hi_orig = (max_v as f64).max(0.0);
    let mut best_lo = lo_orig;
    let mut best_hi = hi_orig;
    let mut best_mse = mse_for(best_lo, best_hi);

    // Coordinate descent on positive and negative tails independently so asymmetric
    // distributions (e.g. GELU [-0.17, 3.03]) clip extreme positive tails without
    // losing negative precision.
    let fracs = [
        1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.65, 0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25,
        0.2, 0.16, 0.13, 0.1, 0.08, 0.06,
    ];
    for _pass in 0..2 {
        if hi_orig > 1e-9 {
            let mut cur_hi = best_hi;
            for &f in &fracs {
                let cand = hi_orig * f;
                let m = mse_for(best_lo, cand);
                if m < best_mse {
                    best_mse = m;
                    cur_hi = cand;
                }
            }
            best_hi = cur_hi;
        }
        if lo_orig < -1e-9 {
            let mut cur_lo = best_lo;
            for &f in &fracs {
                let cand = lo_orig * f;
                let m = mse_for(cand, best_hi);
                if m < best_mse {
                    best_mse = m;
                    cur_lo = cand;
                }
            }
            best_lo = cur_lo;
        }
    }

    (
        (best_lo as f32).max(min_v),
        (best_hi as f32).min(max_v),
    )
}

/// Compute optimal `[rmin, rmax]` minimizing KL-divergence $D_{KL}(P \| Q)$
/// between the full 2048-bin distribution and its 255-level INT8 quantized expansion.
fn compute_kl_range(min_v: f32, max_v: f32, hist: &[u64], total: u64) -> (f32, f32) {
    if total == 0 || (max_v - min_v).abs() < 1e-12 {
        return (min_v, max_v);
    }
    let n = hist.len();
    let bin_w = (max_v - min_v) / (n as f32);
    let zero_bin = (((0.0 - min_v) / bin_w).round() as isize).clamp(0, (n - 1) as isize) as usize;
    const Q_BINS: usize = 255;

    let kl_for = |lo: usize, hi: usize| -> f64 {
        let len = hi - lo + 1;
        if len <= Q_BINS {
            // Do not falsely return 0.0 when over-clipping shrinks the window below Q_BINS.
            return f64::INFINITY;
        }
        // Build reference distribution P with tails folded into boundary bins
        let mut p = vec![0.0f64; len];
        let left_tail: u64 = hist[..lo].iter().sum();
        let right_tail: u64 = hist[hi + 1..].iter().sum();
        for i in 0..len {
            p[i] = hist[lo + i] as f64;
        }
        p[0] += left_tail as f64;
        p[len - 1] += right_tail as f64;
        let sum_p: f64 = p.iter().sum();
        if sum_p <= 0.0 {
            return f64::INFINITY;
        }
        for v in &mut p {
            *v /= sum_p;
        }

        // Quantize P into Q_BINS uniform buckets and expand back over non-zero P bins
        let mut q = vec![0.0f64; len];
        let step = (len as f64) / (Q_BINS as f64);
        for qb in 0..Q_BINS {
            let s = ((qb as f64) * step).floor() as usize;
            let e = ((((qb + 1) as f64) * step).floor() as usize).min(len).max(s + 1);
            let mut mass = 0.0f64;
            let mut nz = 0usize;
            for i in s..e {
                mass += p[i];
                if p[i] > 0.0 {
                    nz += 1;
                }
            }
            if nz > 0 {
                let avg = mass / (nz as f64);
                for i in s..e {
                    if p[i] > 0.0 {
                        q[i] = avg;
                    }
                }
            }
        }
        let sum_q: f64 = q.iter().sum();
        if sum_q <= 0.0 {
            return f64::INFINITY;
        }
        let mut kl = 0.0f64;
        for i in 0..len {
            if p[i] > 0.0 && q[i] > 0.0 {
                kl += p[i] * (p[i] / (q[i] / sum_q)).ln();
            }
        }
        kl
    };

    let mut best_kl = f64::INFINITY;
    let mut best = (0usize, n - 1);

    // Search shrinking radius `r_bins` around zero_bin (matching TensorRT/ORT symmetric
    // magnitude clipping: when the negative side is small, `lo` stays at 0 while the
    // positive outlier tail is clipped cleanly).
    let max_r = zero_bin.max((n - 1).saturating_sub(zero_bin));
    let mut fracs: Vec<f64> = (0..=48).map(|i| 1.0 - (i as f64) * (0.9 / 48.0)).collect();
    for &f in &[0.08, 0.06, 0.04, 0.03, 0.02, 0.015, 0.01] {
        fracs.push(f);
    }
    for frac in fracs {
        let r_bins = ((max_r as f64) * frac).round() as usize;
        let lo = zero_bin.saturating_sub(r_bins);
        let hi = (zero_bin + r_bins).min(n - 1);
        if hi <= lo {
            continue;
        }
        let kept: u64 = hist[lo..=hi].iter().sum();
        if (kept as f64) < 0.99 * (total as f64) {
            continue;
        }
        let kl = kl_for(lo, hi);
        if kl < best_kl {
            best_kl = kl;
            best = (lo, hi);
        }
    }

    let rmin = min_v + (best.0 as f32) * bin_w;
    let rmax = min_v + ((best.1 + 1) as f32) * bin_w;
    (rmin.max(min_v), rmax.min(max_v))
}

fn calibrate_with_tract(
    model_proto: &proto::ModelProto,
    in_shape: &[usize],
    samples: &[Vec<f32>],
    method: CalibMethod,
) -> Result<CalibResult> {
    let bytes = model_proto.encode_to_vec();
    let mut inf_model = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(&bytes))
        .context("tract-onnx failed to parse preprocessed ONNX model")?;

    let g = model_proto.graph.as_ref().unwrap();
    let extract_vi_spec = |vi: &proto::ValueInfoProto, fallback_shape: Option<&[usize]>| -> (Vec<usize>, i32) {
        let mut elem_type = 1i32;
        let mut dims = Vec::new();
        if let Some(ty) = &vi.r#type {
            if let Some(proto::type_proto::Value::TensorType(tt)) = &ty.value {
                elem_type = tt.elem_type.unwrap_or(1);
                if let Some(sh) = &tt.shape {
                    for d in &sh.dim {
                        match &d.value {
                            Some(proto::tensor_shape_proto::dimension::Value::DimValue(v)) if *v > 0 => {
                                dims.push(*v as usize);
                            }
                            _ => dims.push(1),
                        }
                    }
                }
            }
        }
        if let Some(fb) = fallback_shape {
            dims = fb.to_vec();
        }
        (dims, elem_type)
    };
    let mut input_specs: Vec<(String, Vec<usize>, i32)> = Vec::with_capacity(g.input.len());
    for (idx, vi) in g.input.iter().enumerate() {
        let fb = if idx == 0 { Some(in_shape) } else { None };
        let (dims, et) = extract_vi_spec(vi, fb);
        let dt = match et {
            7 => i64::datum_type(),
            6 => i32::datum_type(),
            9 => bool::datum_type(),
            _ => f32::datum_type(),
        };
        inf_model
            .set_input_fact(idx, InferenceFact::dt_shape(dt, &dims))
            .with_context(|| format!("tract-onnx failed to set input fact {idx} ({})", vi.name()))?;
        input_specs.push((vi.name().to_string(), dims, et));
    }

    let mut typed = inf_model
        .into_typed()
        .context("tract-onnx failed static shape/type inference")?;

    // Collect every known ONNX tensor name in the graph so we only tap real activations.
    let mut known_tensors: HashSet<String> = HashSet::new();
    for vi in &g.input {
        known_tensors.insert(vi.name().to_string());
    }
    for n in &g.node {
        for out in &n.output {
            if !out.is_empty() {
                known_tensors.insert(out.clone());
            }
        }
    }

    let mut tap_names: Vec<String> = Vec::new();
    let mut tap_outlets: Vec<OutletId> = Vec::new();
    let mut shapes: HashMap<String, Vec<usize>> = HashMap::new();
    let mut seen_names: HashSet<String> = HashSet::new();

    for node in typed.nodes() {
        for slot in 0..node.outputs.len() {
            let outlet = OutletId::new(node.id, slot);
            let fact = &node.outputs[slot].fact;
            if fact.datum_type != f32::datum_type() {
                continue;
            }
            let Some(shape_vec) = fact.shape.as_concrete().map(|s| s.to_vec()) else {
                continue;
            };
            let label = typed
                .outlet_label(outlet)
                .map(str::to_string)
                .unwrap_or_else(|| node.name.clone());
            if known_tensors.contains(&label) && seen_names.insert(label.clone()) {
                shapes.insert(label.clone(), shape_vec);
                tap_names.push(label);
                tap_outlets.push(outlet);
            }
        }
    }

    typed
        .select_output_outlets(&tap_outlets)
        .context("tract-onnx failed to expose calibration outlets")?;
    let runnable = typed
        .into_runnable()
        .context("tract-onnx failed to build runnable calibration plan")?;

    let n_taps = tap_names.len();
    let mut mins = vec![f32::INFINITY; n_taps];
    let mut maxs = vec![f32::NEG_INFINITY; n_taps];

    let build_run_inputs = |sample_idx: usize, sample0: &[f32]| -> Result<TVec<TValue>> {
        let mut tvs: TVec<TValue> = tvec!();
        for (idx, (name, dims, et)) in input_specs.iter().enumerate() {
            let numel: usize = dims.iter().product::<usize>().max(1);
            if idx == 0 && *et == 1 {
                let t = Tensor::from_shape(dims, sample0)
                    .context("Failed to build calibration input tensor 0")?;
                tvs.push(t.into());
            } else {
                let mut state: u64 = 0x9e37_79b9_7f4a_7c15u64
                    .wrapping_add((idx as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                    .wrapping_add((sample_idx as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb));
                let mut next_u64 = || -> u64 {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state
                };
                match *et {
                    7 => {
                        let data: Vec<i64> = (0..numel).map(|_| (next_u64() % 16) as i64).collect();
                        tvs.push(Tensor::from_shape(dims, &data)?.into());
                    }
                    6 => {
                        let data: Vec<i32> = (0..numel).map(|_| (next_u64() % 16) as i32).collect();
                        tvs.push(Tensor::from_shape(dims, &data)?.into());
                    }
                    9 => {
                        let data: Vec<bool> = vec![false; numel];
                        tvs.push(Tensor::from_shape(dims, &data)?.into());
                    }
                    _ => {
                        let is_mask = name.to_ascii_lowercase().contains("mask");
                        let data: Vec<f32> = if is_mask {
                            vec![0.0f32; numel]
                        } else {
                            (0..numel)
                                .map(|_| ((next_u64() & 0xffff) as f32 / 32767.5) - 1.0)
                                .collect()
                        };
                        tvs.push(Tensor::from_shape(dims, &data)?.into());
                    }
                }
            }
        }
        Ok(tvs)
    };

    // Pass 1: exact global min/max per activation tensor across all calibration samples
    for (si, sample) in samples.iter().enumerate() {
        let tvs = build_run_inputs(si, sample)?;
        let outs = runnable
            .run(tvs)
            .context("tract-onnx calibration pass 1 failed")?;
        for (i, tv) in outs.iter().enumerate() {
            if let Ok(view) = tv.to_plain_array_view::<f32>() {
                for &v in view.iter() {
                    if v.is_finite() {
                        if v < mins[i] { mins[i] = v; }
                        if v > maxs[i] { maxs[i] = v; }
                    }
                }
            }
        }
    }

    // Pass 2: exact 2048-bin histogram per tensor (skipped for Minmax)
    let mut hists = if method == CalibMethod::Minmax {
        Vec::new()
    } else {
        vec![vec![0u64; HIST_BINS]; n_taps]
    };
    let mut counts = vec![0u64; n_taps];
    if method != CalibMethod::Minmax {
        for (si, sample) in samples.iter().enumerate() {
            let tvs = build_run_inputs(si, sample)?;
            let outs = runnable
                .run(tvs)
                .context("tract-onnx calibration pass 2 failed")?;
            for (i, tv) in outs.iter().enumerate() {
                let (lo, hi) = (mins[i], maxs[i]);
                let span = hi - lo;
                if !span.is_finite() || span <= 1e-12 {
                    continue;
                }
                let inv = (HIST_BINS as f32) / span;
                if let Ok(view) = tv.to_plain_array_view::<f32>() {
                    let h = &mut hists[i];
                    for &v in view.iter() {
                        if v.is_finite() {
                            let b = (((v - lo) * inv) as usize).min(HIST_BINS - 1);
                            h[b] += 1;
                            counts[i] += 1;
                        }
                    }
                }
            }
        }
    }

    let mut ranges = HashMap::with_capacity(n_taps);
    for i in 0..n_taps {
        if mins[i].is_finite() && maxs[i].is_finite() {
            let (rmin, rmax) = match method {
                CalibMethod::Minmax => (mins[i], maxs[i]),
                CalibMethod::Percentile => {
                    compute_percentile_range(mins[i], maxs[i], &hists[i], counts[i])
                }
                CalibMethod::Kl => compute_kl_range(mins[i], maxs[i], &hists[i], counts[i]),
                CalibMethod::Mse => compute_mse_range(mins[i], maxs[i], &hists[i], counts[i]),
            };
            ranges.insert(tap_names[i].clone(), (rmin, rmax));
        }
    }

    Ok(CalibResult { ranges, shapes })
}

// ---------------------------------------------------------------------------
// Step 4: Build standard QDQ ModelProto (all ONNX op categories)
// ---------------------------------------------------------------------------
fn calc_asym_i8(rmin: f32, rmax: f32) -> (f32, i8) {
    let lo = rmin.min(0.0);
    let hi = rmax.max(0.0);
    let scale = ((hi - lo) / 255.0).max(1e-7);
    let zp = ((-128.0 - lo / scale).round() as i32).clamp(-128, 127) as i8;
    (scale, zp)
}

fn calc_sym_i8(rmin: f32, rmax: f32) -> (f32, i8) {
    let abs_max = rmin.abs().max(rmax.abs());
    let scale = (abs_max / 127.0).max(1e-7);
    (scale, 0i8)
}

fn ensure_act_qdq(
    tname: &str,
    act_qparams: &HashMap<String, (f32, i8)>,
    act_dq_name: &mut HashMap<String, String>,
    out_nodes: &mut Vec<proto::NodeProto>,
    extra_inits: &mut Vec<proto::TensorProto>,
) -> Option<String> {
    if let Some(existing) = act_dq_name.get(tname) {
        return Some(existing.clone());
    }
    let &(sc, zp) = act_qparams.get(tname)?;
    let sc_name = format!("{tname}_scale");
    let zp_name = format!("{tname}_zero_point");
    let q_name = format!("{tname}_quantized");
    let dq_name = format!("{tname}_DequantizeLinear_Output");

    extra_inits.push(make_f32_tensor(sc_name.clone(), vec![], &[sc]));
    extra_inits.push(make_i8_tensor(zp_name.clone(), vec![], &[zp]));

    out_nodes.push(proto::NodeProto {
        input: vec![tname.to_string(), sc_name.clone(), zp_name.clone()],
        output: vec![q_name.clone()],
        name: Some(format!("{tname}_QuantizeLinear")),
        op_type: Some("QuantizeLinear".to_string()),
        ..Default::default()
    });
    out_nodes.push(proto::NodeProto {
        input: vec![q_name, sc_name, zp_name],
        output: vec![dq_name.clone()],
        name: Some(format!("{tname}_DequantizeLinear")),
        op_type: Some("DequantizeLinear".to_string()),
        ..Default::default()
    });
    act_dq_name.insert(tname.to_string(), dq_name.clone());
    Some(dq_name)
}

fn build_qdq_model(mut model: proto::ModelProto, calib: CalibResult) -> Result<proto::ModelProto> {
    let g = model
        .graph
        .as_mut()
        .ok_or_else(|| anyhow!("ONNX model has no graph"))?;

    let mut init_map: HashMap<String, proto::TensorProto> = g
        .initializer
        .iter()
        .map(|t| (t.name().to_string(), t.clone()))
        .collect();

    let mut extra_inits: Vec<proto::TensorProto> = Vec::new();
    let mut act_qparams: HashMap<String, (f32, i8)> = HashMap::new();
    for (name, &(rmin, rmax)) in &calib.ranges {
        act_qparams.insert(name.clone(), calc_asym_i8(rmin, rmax));
    }

    // Probability-map `Sigmoid` outputs that directly feed a graph output (or `ReduceSum` ->
    // graph output, e.g. YOLOv10/YOLO11/YOLO-World/PP-OCR Det class & mask heads) are bounded
    // in [0, 1] and extremely sparse (99.995% background ~0, a handful of positive peaks ~0.8).
    // Never let percentile/MSE tail-clipping truncate those sparse positive detections!
    {
        let g_outs_set: HashSet<&str> = g.output.iter().map(|v| v.name()).collect();
        let mut sig_users: HashMap<&str, Vec<&str>> = HashMap::new();
        for node in &g.node {
            for i in &node.input {
                if !i.is_empty() {
                    sig_users.entry(i.as_str()).or_default().push(node.op_type());
                }
            }
        }
        for node in &g.node {
            if node.op_type() == "Sigmoid" {
                if let Some(out) = node.output.first() {
                    let is_prob_out = g_outs_set.contains(out.as_str())
                        || sig_users
                            .get(out.as_str())
                            .map_or(false, |u| u.iter().any(|&op| op == "ReduceSum"));
                    if is_prob_out {
                        act_qparams.insert(out.clone(), calc_asym_i8(0.0, 1.0));
                    }
                }
            }
        }
    }

    // Hardware data-movement / pooling ops (MaxPool, Resize, Reshape, Transpose, Split, etc.)
    // do not requantize in hardware; enforce output (scale, zp) == input (scale, zp) so the
    // QDQ model and NPU hardware stay bit-consistent (matches ORT / RKNN quantizers).
    for node in &g.node {
        if matches!(
            node.op_type(),
            "MaxPool"
                | "Resize"
                | "Reshape"
                | "Transpose"
                | "Flatten"
                | "Squeeze"
                | "Unsqueeze"
                | "Split"
                | "Slice"
                | "ReduceMax"
        ) {
            if let Some(in0) = node.input.first() {
                if let Some(&qp) = act_qparams.get(in0) {
                    for out in &node.output {
                        if !out.is_empty() {
                            act_qparams.insert(out.clone(), qp);
                        }
                    }
                }
            }
        }
    }

    // Unify single-use Concat branch (scale, zp) with Concat output (scale, zp) when the
    // scale ratio is reasonable (<= 4x). This enables zero-copy Concat buffer aliasing on
    // NPU without clipping (Concat's range already covers all branches) and eliminates
    // multi-MB DDR-to-DDR copy tasks.
    {
        let mut prod_of: HashMap<&str, usize> = HashMap::new();
        let mut use_cnt: HashMap<&str, usize> = HashMap::new();
        for (idx, n) in g.node.iter().enumerate() {
            for o in &n.output {
                if !o.is_empty() {
                    prod_of.insert(o.as_str(), idx);
                }
            }
            for i in &n.input {
                if !i.is_empty() {
                    *use_cnt.entry(i.as_str()).or_insert(0) += 1;
                }
            }
        }
        let g_ins: HashSet<&str> = g.input.iter().map(|v| v.name()).collect();
        let g_outs: HashSet<&str> = g.output.iter().map(|v| v.name()).collect();

        for node in &g.node {
            if node.op_type() != "Concat" {
                continue;
            }
            let Some(out_name) = node.output.first().filter(|s| !s.is_empty()) else {
                continue;
            };
            let Some(&out_qp) = act_qparams.get(out_name.as_str()) else {
                continue;
            };
            for inp in &node.input {
                if inp.is_empty() || g_ins.contains(inp.as_str()) || g_outs.contains(inp.as_str()) {
                    continue;
                }
                let Some(&in_qp) = act_qparams.get(inp.as_str()) else {
                    continue;
                };
                if in_qp.0 <= 0.0 || out_qp.0 < in_qp.0 * 0.98 || out_qp.0 > in_qp.0 * 4.0 {
                    continue;
                }
                // Walk backwards through single-use non-requantizing ops (Resize/MaxPool/etc.)
                // to the requantizing producer (Conv/Relu/Add/etc.).
                let mut chain: Vec<String> = Vec::new();
                let mut cur = inp.as_str();
                let mut ok = true;
                while !cur.is_empty() {
                    if g_ins.contains(cur) || g_outs.contains(cur) {
                        ok = false;
                        break;
                    }
                    let Some(&pi) = prod_of.get(cur) else {
                        ok = false;
                        break;
                    };
                    let pnode = &g.node[pi];
                    let is_passthrough = matches!(
                        pnode.op_type(),
                        "MaxPool"
                            | "Resize"
                            | "Reshape"
                            | "Transpose"
                            | "Flatten"
                            | "Squeeze"
                            | "Unsqueeze"
                            | "ReduceMax"
                    );
                    let uses = use_cnt.get(cur).copied().unwrap_or(0);
                    if is_passthrough {
                        if uses != 1 {
                            ok = false;
                            break;
                        }
                        chain.push(cur.to_string());
                        cur = pnode.input.first().map(|s| s.as_str()).unwrap_or("");
                    } else {
                        if uses == 1 {
                            chain.push(cur.to_string());
                        } else {
                            ok = false;
                        }
                        break;
                    }
                }
                if ok {
                    for tname in chain {
                        act_qparams.insert(tname, out_qp);
                    }
                }
            }
        }
        // Re-propagate non-requantizing ops in case an upstream multi-use producer was unified.
        for node in &g.node {
            if matches!(
                node.op_type(),
                "MaxPool"
                    | "Resize"
                    | "Reshape"
                    | "Transpose"
                    | "Flatten"
                    | "Squeeze"
                    | "Unsqueeze"
                    | "Split"
                    | "Slice"
                    | "ReduceMax"
            ) {
                if let Some(in0) = node.input.first() {
                    if let Some(&qp) = act_qparams.get(in0) {
                        for out in &node.output {
                            if !out.is_empty() {
                                act_qparams.insert(out.clone(), qp);
                            }
                        }
                    }
                }
            }
        }

        // Enforce symmetric quantization (zp = 0) on both operands of dynamic activation x activation
        // MatMul nodes (and walk back through non-requantizing layout ops like Transpose/Split/Reshape)
        // so CNA 1x1 dynamic MatMul has zero input/weight zero-point correction terms.
        let mut sym_roots: Vec<String> = Vec::new();
        for node in &g.node {
            if (node.op_type() == "MatMul" || node.op_type() == "Einsum")
                && node.input.len() >= 2
                && !init_map.contains_key(&node.input[0])
                && !init_map.contains_key(&node.input[1])
            {
                for inp in &node.input[..2] {
                    let mut cur = inp.as_str();
                    while !cur.is_empty() {
                        sym_roots.push(cur.to_string());
                        if let Some(&pi) = prod_of.get(cur) {
                            let pn = &g.node[pi];
                            if matches!(
                                pn.op_type(),
                                "Transpose" | "Reshape" | "Split" | "Slice" | "Flatten" | "Squeeze" | "Unsqueeze" | "Cast"
                            ) {
                                cur = pn.input.first().map(|s| s.as_str()).unwrap_or("");
                                continue;
                            }
                        }
                        break;
                    }
                }
            }
        }
        if !sym_roots.is_empty() {
            for tname in sym_roots {
                if let Some(&(rmin, rmax)) = calib.ranges.get(&tname) {
                    act_qparams.insert(tname, calc_sym_i8(rmin, rmax));
                }
            }
            for node in &g.node {
                if matches!(
                    node.op_type(),
                    "MaxPool"
                        | "Resize"
                        | "Reshape"
                        | "Transpose"
                        | "Flatten"
                        | "Squeeze"
                        | "Unsqueeze"
                        | "Split"
                        | "Slice"
                        | "ReduceMax"
                ) {
                    if let Some(in0) = node.input.first() {
                        if let Some(&qp) = act_qparams.get(in0) {
                            for out in &node.output {
                                if !out.is_empty() {
                                    act_qparams.insert(out.clone(), qp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Track which activation tensors already have Q->DQ inserted (tensor_name -> dq_name)
    let mut act_dq_name: HashMap<String, String> = HashMap::new();
    let mut qdq_nodes: Vec<proto::NodeProto> = Vec::new();

    // Quantize graph inputs upfront
    let graph_input_names: Vec<String> = g.input.iter().map(|vi| vi.name().to_string()).collect();
    for inp_name in &graph_input_names {
        ensure_act_qdq(inp_name, &act_qparams, &mut act_dq_name, &mut qdq_nodes, &mut extra_inits);
    }

    let orig_nodes = std::mem::take(&mut g.node);
    // Preserve standard 5-node GELU subgraphs (Div -> Erf -> Add -> Mul -> Mul) for onnx.rs GELU fusion.
    let mut gelu_protected_nodes: HashSet<usize> = HashSet::new();
    {
        let mut prod_of: HashMap<&str, usize> = HashMap::new();
        let mut users_of: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, n) in orig_nodes.iter().enumerate() {
            for o in &n.output {
                prod_of.insert(o.as_str(), idx);
            }
            for i in &n.input {
                users_of.entry(i.as_str()).or_default().push(idx);
            }
        }
        for (idx, n) in orig_nodes.iter().enumerate() {
            if n.op_type() == "MatMul" {
                // Keep scalar Mul immediately after MatMul (e.g. attention 1/sqrt(d_k) scaling)
                // intact so onnx.rs can fold it into MatMul scale_mul without a 4D DWConv.
                if let Some(mm_out) = n.output.first() {
                    if let Some(mm_users) = users_of.get(mm_out.as_str()) {
                        for &ui in mm_users {
                            if orig_nodes[ui].op_type() == "Mul" {
                                gelu_protected_nodes.insert(ui);
                            }
                        }
                    }
                }
                // Also keep scalar Mul feeding into dynamic MatMul (directly or via Reshape),
                // e.g. SVTR `Mul(Q, 1/sqrt(d_k)) -> Reshape -> MatMul(Q, K^T)`.
                if n.input.len() >= 2
                    && !init_map.contains_key(&n.input[0])
                    && !init_map.contains_key(&n.input[1])
                {
                    for inp in &n.input[..2] {
                        let mut cur = inp.as_str();
                        for _ in 0..3 {
                            if let Some(&pi) = prod_of.get(cur) {
                                let pop = orig_nodes[pi].op_type();
                                if pop == "Mul" {
                                    gelu_protected_nodes.insert(pi);
                                    break;
                                } else if matches!(
                                    pop,
                                    "Reshape" | "Transpose" | "Squeeze" | "Unsqueeze"
                                ) {
                                    cur = orig_nodes[pi]
                                        .input
                                        .first()
                                        .map(|s| s.as_str())
                                        .unwrap_or("");
                                    continue;
                                }
                            }
                            break;
                        }
                    }
                }
            }
            if n.op_type() == "Sqrt" {
                // Protect standard 9-node LayerNorm subgraphs:
                //   ReduceMean -> Sub -> Pow -> ReduceMean -> Add(eps) -> Sqrt -> Div -> Mul(gamma) -> Add(beta)
                // so onnx.rs can match and lower them cleanly to GraphOp::LayerNorm.
                gelu_protected_nodes.insert(idx);
                if let Some(add_eps_i) = n.input.first().and_then(|s| prod_of.get(s.as_str())).copied() {
                    gelu_protected_nodes.insert(add_eps_i);
                    for inp in &orig_nodes[add_eps_i].input {
                        if let Some(&rm2_i) = prod_of.get(inp.as_str()) {
                            gelu_protected_nodes.insert(rm2_i);
                            if let Some(&pow_i) = orig_nodes[rm2_i].input.first().and_then(|s| prod_of.get(s.as_str())) {
                                gelu_protected_nodes.insert(pow_i);
                                if let Some(&sub_i) = orig_nodes[pow_i].input.first().and_then(|s| prod_of.get(s.as_str())) {
                                    gelu_protected_nodes.insert(sub_i);
                                    for sinp in &orig_nodes[sub_i].input {
                                        if let Some(&rm1_i) = prod_of.get(sinp.as_str()) {
                                            if orig_nodes[rm1_i].op_type() == "ReduceMean" {
                                                gelu_protected_nodes.insert(rm1_i);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if let Some(sqrt_out) = n.output.first() {
                    if let Some(div_users) = users_of.get(sqrt_out.as_str()) {
                        for &div_i in div_users {
                            if orig_nodes[div_i].op_type() == "Div" {
                                gelu_protected_nodes.insert(div_i);
                                if let Some(div_out) = orig_nodes[div_i].output.first() {
                                    if let Some(mul_users) = users_of.get(div_out.as_str()) {
                                        for &mul_i in mul_users {
                                            if orig_nodes[mul_i].op_type() == "Mul" {
                                                gelu_protected_nodes.insert(mul_i);
                                                if let Some(mul_out) = orig_nodes[mul_i].output.first() {
                                                    if let Some(add_users) = users_of.get(mul_out.as_str()) {
                                                        for &add_i in add_users {
                                                            if orig_nodes[add_i].op_type() == "Add" {
                                                                gelu_protected_nodes.insert(add_i);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if n.op_type() == "Clip" {
                // Protect 4-node HardSwish subgraphs: Add(x, 3) -> Clip(0, 6) -> Mul(x, _) -> Div(_, 6)
                if let Some(&add_i) = n.input.first().and_then(|s| prod_of.get(s.as_str())) {
                    if orig_nodes[add_i].op_type() == "Add" {
                        if let Some(clip_out) = n.output.first() {
                            if let Some(m_users) = users_of.get(clip_out.as_str()) {
                                for &mul_i in m_users {
                                    if orig_nodes[mul_i].op_type() == "Mul" {
                                        if let Some(mul_out) = orig_nodes[mul_i].output.first() {
                                            if let Some(d_users) = users_of.get(mul_out.as_str()) {
                                                for &div_i in d_users {
                                                    if orig_nodes[div_i].op_type() == "Div" {
                                                        gelu_protected_nodes.insert(add_i);
                                                        gelu_protected_nodes.insert(idx);
                                                        gelu_protected_nodes.insert(mul_i);
                                                        gelu_protected_nodes.insert(div_i);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                continue;
            }
            if n.op_type() != "Erf" {
                continue;
            }
            gelu_protected_nodes.insert(idx);
            if let Some(inp) = n.input.first() {
                if let Some(&div_i) = prod_of.get(inp.as_str()) {
                    gelu_protected_nodes.insert(div_i);
                }
            }
            if let Some(erf_out) = n.output.first() {
                if let Some(add_users) = users_of.get(erf_out.as_str()) {
                    for &add_i in add_users {
                        gelu_protected_nodes.insert(add_i);
                        if let Some(add_out) = orig_nodes[add_i].output.first() {
                            if let Some(m1_users) = users_of.get(add_out.as_str()) {
                                for &m1_i in m1_users {
                                    gelu_protected_nodes.insert(m1_i);
                                    if let Some(m1_out) = orig_nodes[m1_i].output.first() {
                                        if let Some(m2_users) = users_of.get(m1_out.as_str()) {
                                            for &m2_i in m2_users {
                                                gelu_protected_nodes.insert(m2_i);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    let mut dw_const_idx = 0usize;
    for (orig_idx, mut node) in orig_nodes.into_iter().enumerate() {
        let mut op = node.op_type().to_string();

        // Wire activation inputs to their DequantizeLinear outputs
        let input_count = node.input.len();
        for idx in 0..input_count {
            let inp = node.input[idx].clone();
            if inp.is_empty() || init_map.contains_key(&inp) {
                continue;
            }
            if let Some(dq) = act_dq_name.get(&inp) {
                node.input[idx] = dq.clone();
            }
        }

        // Rewrite standalone Add/Sub/Mul/Div(4D_act, scalar_or_per_ch_const) into exact 1x1 DWConv
        // (excluding Erf-based GELU subgraphs).
        let is_gelu_part = gelu_protected_nodes.contains(&orig_idx);
        if !is_gelu_part
            && matches!(op.as_str(), "Add" | "Sub" | "Mul" | "Div")
            && node.input.len() == 2
        {
            let a_is_init = init_map.contains_key(&node.input[0]);
            let b_is_init = init_map.contains_key(&node.input[1]);
            if a_is_init ^ b_is_init && !(op == "Div" && a_is_init) {
                let (act_in, const_in) = if b_is_init {
                    (node.input[0].clone(), node.input[1].clone())
                } else {
                    (node.input[1].clone(), node.input[0].clone())
                };
                let act_raw = act_in
                    .strip_suffix("_DequantizeLinear_Output")
                    .unwrap_or(&act_in);
                if let Some(sh) = calib.shapes.get(act_raw) {
                    if sh.len() == 4 && sh[2] <= 4096 && sh[3] <= 4096 {
                        let c = sh[1];
                        let c_arr = extract_f32(&init_map[&const_in]);
                        if c_arr.len() == 1 || c_arr.len() == c {
                            let mut w_vals = vec![1.0f32; c];
                            let mut b_vals = vec![0.0f32; c];
                            for ch in 0..c {
                                let cv = if c_arr.len() == 1 { c_arr[0] } else { c_arr[ch] };
                                match op.as_str() {
                                    "Add" => b_vals[ch] = cv,
                                    "Sub" if b_is_init => b_vals[ch] = -cv,
                                    "Sub" => {
                                        w_vals[ch] = -1.0;
                                        b_vals[ch] = cv;
                                    }
                                    "Mul" => w_vals[ch] = cv,
                                    "Div" => w_vals[ch] = if cv.abs() > 1e-12 { 1.0 / cv } else { 0.0 },
                                    _ => {}
                                }
                            }
                            let w_name = format!("ew_const_dw_{dw_const_idx}_w");
                            let b_name = format!("ew_const_dw_{dw_const_idx}_b");
                            dw_const_idx += 1;
                            let w_tp = make_f32_tensor(w_name.clone(), vec![c as i64, 1, 1, 1], &w_vals);
                            let b_tp = make_f32_tensor(b_name.clone(), vec![c as i64], &b_vals);
                            init_map.insert(w_name.clone(), w_tp.clone());
                            init_map.insert(b_name.clone(), b_tp.clone());
                            extra_inits.push(w_tp);
                            extra_inits.push(b_tp);

                            node.op_type = Some("Conv".to_string());
                            node.input = vec![act_in, w_name, b_name];
                            node.attribute = vec![
                                proto::AttributeProto {
                                    name: Some("group".to_string()),
                                    i: Some(c as i64),
                                    r#type: Some(2),
                                    ..Default::default()
                                },
                                proto::AttributeProto {
                                    name: Some("kernel_shape".to_string()),
                                    ints: vec![1, 1],
                                    r#type: Some(7),
                                    ..Default::default()
                                },
                                proto::AttributeProto {
                                    name: Some("strides".to_string()),
                                    ints: vec![1, 1],
                                    r#type: Some(7),
                                    ..Default::default()
                                },
                                proto::AttributeProto {
                                    name: Some("pads".to_string()),
                                    ints: vec![0, 0, 0, 0],
                                    r#type: Some(7),
                                    ..Default::default()
                                },
                            ];
                            op = "Conv".to_string();
                        }
                    }
                }
            }
        }

        // Quantize weights (per-channel symmetric INT8) and biases (INT32) for Conv / ConvTranspose / Gemm
        if matches!(op.as_str(), "Conv" | "ConvTranspose" | "Gemm") && node.input.len() >= 2 {
            let in_orig = {
                // Recover pre-DQ activation name to look up input scale for bias quantization
                let raw_in = &node.input[0];
                raw_in
                    .strip_suffix("_DequantizeLinear_Output")
                    .unwrap_or(raw_in)
                    .to_string()
            };
            let in_scale = act_qparams.get(&in_orig).map_or(1.0 / 128.0, |&(s, _)| s);
            let w_name = node.input[1].clone();

            if let Some(w_tp) = init_map.get(&w_name) {
                let mut w_f32 = extract_f32(w_tp);
                let mut w_dims = w_tp.dims.clone();
                // Normalize Gemm with transB == 0 (`[IC, OC]`) to `[OC, IC]` (`transB == 1`)
                // so per-channel quantization and Conv1x1 lowering operate along OC (axis 0).
                if op == "Gemm" && w_dims.len() == 2 {
                    let trans_b = node
                        .attribute
                        .iter()
                        .find(|a| a.name() == "transB")
                        .map_or(0, |a| a.i());
                    if trans_b == 0 {
                        let (ic, oc) = (w_dims[0] as usize, w_dims[1] as usize);
                        let mut wt = vec![0.0f32; ic * oc];
                        for i in 0..ic {
                            for o in 0..oc {
                                wt[o * ic + i] = w_f32[i * oc + o];
                            }
                        }
                        w_f32 = wt;
                        w_dims = vec![oc as i64, ic as i64];
                        if let Some(a) = node.attribute.iter_mut().find(|a| a.name() == "transB") {
                            a.i = Some(1);
                        } else {
                            node.attribute.push(proto::AttributeProto {
                                name: Some("transB".to_string()),
                                i: Some(1),
                                r#type: Some(2),
                                ..Default::default()
                            });
                        }
                    }
                }
                let ch_axis: usize = if op == "ConvTranspose" && w_dims.len() >= 2 {
                    1
                } else {
                    0
                };
                let oc = w_dims[ch_axis] as usize;
                let mut w_scales = vec![0.0f32; oc];
                let mut w_q = vec![0i8; w_f32.len()];

                if ch_axis == 0 {
                    let inner = w_f32.len() / oc.max(1);
                    let mut max_w_sc = 0.0f32;
                    for c in 0..oc {
                        let slice = &w_f32[c * inner..(c + 1) * inner];
                        let max_abs = slice.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                        let sc = (max_abs / 127.0).max(1e-7);
                        w_scales[c] = sc;
                        if sc > max_w_sc {
                            max_w_sc = sc;
                        }
                    }
                    // Floor near-zero (pruned/dead BN-folded) channel weight scales relative to
                    // max_w_sc so the hardware 14-bit per-channel requant multiplier (16384 * rel)
                    // never collapses to 0/1 and INT32 biases never overflow the DPU BS ALU.
                    let min_w_sc = (max_w_sc / 512.0).max(1e-7);
                    for c in 0..oc {
                        let sc = w_scales[c].max(min_w_sc);
                        w_scales[c] = sc;
                        let slice = &w_f32[c * inner..(c + 1) * inner];
                        for (k, &v) in slice.iter().enumerate() {
                            w_q[c * inner + k] = (v / sc).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                } else {
                    // ConvTranspose: [IC, OC, KH, KW], quantize along axis 1 (OC)
                    let ic = w_dims[0] as usize;
                    let spatial: usize = w_dims[2..].iter().map(|&d| d as usize).product();
                    let mut max_w_sc = 0.0f32;
                    for c in 0..oc {
                        let mut max_abs = 0.0f32;
                        for i_c in 0..ic {
                            let base = (i_c * oc + c) * spatial;
                            for k in 0..spatial {
                                max_abs = max_abs.max(w_f32[base + k].abs());
                            }
                        }
                        let sc = (max_abs / 127.0).max(1e-7);
                        w_scales[c] = sc;
                        if sc > max_w_sc {
                            max_w_sc = sc;
                        }
                    }
                    let min_w_sc = (max_w_sc / 512.0).max(1e-7);
                    for c in 0..oc {
                        let sc = w_scales[c].max(min_w_sc);
                        w_scales[c] = sc;
                        for i_c in 0..ic {
                            let base = (i_c * oc + c) * spatial;
                            for k in 0..spatial {
                                w_q[base + k] =
                                    (w_f32[base + k] / sc).round().clamp(-127.0, 127.0) as i8;
                            }
                        }
                    }
                }

                let w_q_name = format!("{w_name}_quantized");
                let w_sc_name = format!("{w_name}_scale");
                let w_zp_name = format!("{w_name}_zero_point");
                let w_dq_name = format!("{w_name}_DequantizeLinear_Output");

                extra_inits.push(make_i8_tensor(w_q_name.clone(), w_dims, &w_q));
                extra_inits.push(make_f32_tensor(w_sc_name.clone(), vec![oc as i64], &w_scales));
                extra_inits.push(make_i8_tensor(w_zp_name.clone(), vec![oc as i64], &vec![0i8; oc]));

                let axis_attr = proto::AttributeProto {
                    name: Some("axis".to_string()),
                    i: Some(ch_axis as i64),
                    r#type: Some(2), // INT
                    ..Default::default()
                };
                qdq_nodes.push(proto::NodeProto {
                    input: vec![w_q_name, w_sc_name, w_zp_name],
                    output: vec![w_dq_name.clone()],
                    name: Some(format!("{w_name}_DequantizeLinear")),
                    op_type: Some("DequantizeLinear".to_string()),
                    attribute: vec![axis_attr],
                    ..Default::default()
                });
                node.input[1] = w_dq_name;

                // Quantize bias to INT32 if present
                if node.input.len() >= 3 {
                    let b_name = node.input[2].clone();
                    if let Some(b_tp) = init_map.get(&b_name) {
                        let mut b_f32 = extract_f32(b_tp);
                        if b_f32.len() == 1 && oc > 1 {
                            b_f32 = vec![b_f32[0]; oc];
                        }
                        let b_len = b_f32.len();
                        let mut b_q = vec![0i32; b_len];
                        let mut b_scales = vec![0.0f32; b_len];
                        for c in 0..b_len {
                            let ws = w_scales.get(c).copied().unwrap_or(w_scales[0]);
                            let bs = (in_scale * ws).max(1e-12);
                            b_scales[c] = bs;
                            b_q[c] = ((b_f32[c] as f64) / (bs as f64)).round() as i32;
                        }
                        let b_q_name = format!("{b_name}_quantized");
                        let b_sc_name = format!("{b_name}_scale");
                        let b_zp_name = format!("{b_name}_zero_point");
                        let b_dq_name = format!("{b_name}_DequantizeLinear_Output");

                        extra_inits.push(make_i32_tensor(b_q_name.clone(), vec![b_len as i64], &b_q));
                        extra_inits.push(make_f32_tensor(b_sc_name.clone(), vec![b_len as i64], &b_scales));
                        extra_inits.push(make_i32_tensor(b_zp_name.clone(), vec![b_len as i64], &vec![0i32; b_len]));

                        let b_axis_attr = proto::AttributeProto {
                            name: Some("axis".to_string()),
                            i: Some(0),
                            r#type: Some(2), // INT
                            ..Default::default()
                        };
                        qdq_nodes.push(proto::NodeProto {
                            input: vec![b_q_name, b_sc_name, b_zp_name],
                            output: vec![b_dq_name.clone()],
                            name: Some(format!("{b_name}_DequantizeLinear")),
                            op_type: Some("DequantizeLinear".to_string()),
                            attribute: vec![b_axis_attr],
                            ..Default::default()
                        });
                        node.input[2] = b_dq_name;
                    }
                }
            }
        }

        let outs = node.output.clone();
        qdq_nodes.push(node);

        // Insert Q->DQ on every calibrated output tensor of this node
        for out_name in &outs {
            if !out_name.is_empty() {
                ensure_act_qdq(out_name, &act_qparams, &mut act_dq_name, &mut qdq_nodes, &mut extra_inits);
            }
        }
    }

    // Redirect graph outputs to their DequantizeLinear outputs if quantized
    for out in &mut g.output {
        if let Some(dq) = act_dq_name.get(out.name()) {
            out.name = Some(dq.clone());
        }
    }

    g.node = qdq_nodes;
    g.initializer.extend(extra_inits);

    // Prune unused float initializers so saved QDQ models stay compact and warning-free.
    let used_inputs: HashSet<String> = g
        .node
        .iter()
        .flat_map(|n| n.input.iter().cloned())
        .collect();
    g.initializer.retain(|t| used_inputs.contains(t.name()));

    // Populate full static value_info shapes from tract-onnx inference
    let mut existing_vi: HashSet<String> = g
        .input
        .iter()
        .chain(g.output.iter())
        .chain(g.value_info.iter())
        .map(|vi| vi.name().to_string())
        .collect();
    for (name, shape) in &calib.shapes {
        if existing_vi.insert(name.clone()) {
            g.value_info.push(make_value_info(name.clone(), shape, 1));
        }
        if let Some(dq) = act_dq_name.get(name) {
            if existing_vi.insert(dq.clone()) {
                g.value_info.push(make_value_info(dq.clone(), shape, 1));
            }
        }
    }
    // Ensure graph outputs have static shapes
    for out in &mut g.output {
        let raw = out
            .name()
            .strip_suffix("_DequantizeLinear_Output")
            .unwrap_or(out.name());
        if let Some(shape) = calib.shapes.get(raw) {
            *out = make_value_info(out.name().to_string(), shape, 1);
        }
    }

    // Upgrade opset to >= 13 for emitted QDQ nodes (QuantizeLinear/DequantizeLinear axis attr)
    for op in &mut model.opset_import {
        let dom = op.domain();
        if (dom.is_empty() || dom == "ai.onnx") && op.version() < 13 {
            op.version = Some(13);
        }
    }

    Ok(model)
}

/// Pure-Rust static PTQ quantization entry point: takes a float ONNX `ModelProto`,
/// calibrates via `tract-onnx`, and returns a standard QDQ `ModelProto` (optionally saving it).
pub fn quantize_float_onnx(
    mut model: proto::ModelProto,
    cal_npy: Option<&Path>,
    cal_method: CalibMethod,
    in_shape: &[usize],
    override_shape: Option<&[usize]>,
    save_qdq: Option<&Path>,
) -> Result<proto::ModelProto> {
    prepare_static_onnx(&mut model, override_shape)?;
    let samples = load_calibration_samples(cal_npy, in_shape)?;
    let calib = calibrate_with_tract(&model, in_shape, &samples, cal_method)?;
    let qdq_model = build_qdq_model(model, calib)?;

    if let Some(p) = save_qdq {
        let encoded = qdq_model.encode_to_vec();
        std::fs::write(p, encoded)
            .with_context(|| format!("Failed to save QDQ ONNX to {}", p.display()))?;
    }
    Ok(qdq_model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn npy_v1_roundtrip_parse() {
        let vals = [1.25f32, -2.5, 0.0, 42.0];
        let hdr_str = "{'descr': '<f4', 'fortran_order': False, 'shape': (1, 1, 2, 2), }";
        let pad_len = (16 - ((10 + hdr_str.len() + 1) % 16)) % 16;
        let mut hdr = hdr_str.as_bytes().to_vec();
        hdr.extend(std::iter::repeat(b' ').take(pad_len));
        hdr.push(b'\n');

        let mut buf = Vec::new();
        buf.extend_from_slice(b"\x93NUMPY\x01\x00");
        buf.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
        buf.extend_from_slice(&hdr);
        for v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let p = std::env::temp_dir().join(format!("rknpu2c_test_{}.npy", std::process::id()));
        std::fs::write(&p, &buf).unwrap();
        let (shape, data) = load_npy_f32(&p).unwrap();
        let _ = std::fs::remove_file(&p);

        assert_eq!(shape, vec![1, 1, 2, 2]);
        assert_eq!(data, vals);
    }

    #[test]
    fn prepare_folds_conv_bn_and_identity() {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 1, 4, 4], 1));
        g.output.push(make_value_info("y".into(), &[1, 2, 4, 4], 1));
        g.initializer.push(make_f32_tensor("w".into(), vec![2, 1, 1, 1], &[2.0, -3.0]));
        g.initializer.push(make_f32_tensor("b".into(), vec![2], &[1.0, 2.0]));
        g.initializer.push(make_f32_tensor("gamma".into(), vec![2], &[4.0, 0.5]));
        g.initializer.push(make_f32_tensor("beta".into(), vec![2], &[0.25, -0.5]));
        g.initializer.push(make_f32_tensor("mean".into(), vec![2], &[0.5, 1.0]));
        // var = [4.0, 16.0], eps = 0 -> sqrt(var) = [2.0, 4.0], scale = [2.0, 0.125]
        g.initializer.push(make_f32_tensor("var".into(), vec![2], &[4.0, 16.0]));

        g.node.push(proto::NodeProto {
            input: vec!["x".into()],
            output: vec!["x_id".into()],
            op_type: Some("Identity".into()),
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            name: Some("conv0".into()),
            input: vec!["x_id".into(), "w".into(), "b".into()],
            output: vec!["c_out".into()],
            op_type: Some("Conv".into()),
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            input: vec!["c_out".into(), "gamma".into(), "beta".into(), "mean".into(), "var".into()],
            output: vec!["y".into()],
            op_type: Some("BatchNormalization".into()),
            attribute: vec![proto::AttributeProto {
                name: Some("epsilon".into()),
                f: Some(0.0),
                r#type: Some(1),
                ..Default::default()
            }],
            ..Default::default()
        });

        let mut model = proto::ModelProto {
            graph: Some(g),
            ..Default::default()
        };
        prepare_static_onnx(&mut model, None).unwrap();

        let g = model.graph.as_ref().unwrap();
        assert_eq!(g.node.len(), 1);
        assert_eq!(g.node[0].op_type(), "Conv");
        assert_eq!(g.node[0].input[0], "x");
        assert_eq!(g.node[0].output[0], "y");

        let w_folded = extract_f32(g.initializer.iter().find(|t| t.name() == "w_bnf").unwrap());
        let b_folded = extract_f32(g.initializer.iter().find(|t| t.name() == "conv0_bnf_b").unwrap());
        assert!((w_folded[0] - 4.0).abs() < 1e-5);
        assert!((w_folded[1] - (-0.375)).abs() < 1e-5);
        assert!((b_folded[0] - 1.25).abs() < 1e-5);
        assert!((b_folded[1] - (-0.375)).abs() < 1e-5);
    }

    #[test]
    fn kl_and_percentile_clip_outliers() {
        // Bell-shaped distribution in bins 0..80 (~[-1.0, +3.0]), plus 1 extreme outlier at +100.0
        let min_v = -1.0f32;
        let max_v = 100.0f32;
        let mut hist = vec![0u64; HIST_BINS];
        for b in 0..80 {
            let d = (b as f64 - 40.0) / 15.0;
            hist[b] = (5000.0 * (-0.5 * d * d).exp()).round() as u64;
        }
        hist[HIST_BINS - 1] = 1;
        let total: u64 = hist.iter().sum();

        let (_, p_hi) = compute_percentile_range(min_v, max_v, &hist, total);
        let (_, kl_hi) = compute_kl_range(min_v, max_v, &hist, total);
        assert!(p_hi < 5.0, "Percentile failed to clip outlier: p_hi={p_hi}");
        assert!(kl_hi < 15.0, "KL failed to clip outlier: kl_hi={kl_hi}");
    }
}
