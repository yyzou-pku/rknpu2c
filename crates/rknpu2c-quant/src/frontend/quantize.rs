// SPDX-License-Identifier: AGPL-3.0-only
//! Static post-training quantization (PTQ) calibrator and QDQ ONNX emitter:
//! 1. Preprocesses ONNX protobuf (`override_shape`, strip `Identity`, fold `Conv+BN` and bias adds).
//! 2. Runs FP32 forward calibration & static shape inference via `tract-onnx`.
//! 3. Computes activation ranges via Percentile, two-stage KL, or PPQ 2D MSE, plus weight MSE clipping.
//! 4. Applies isolated FastBiasCorrection, perturbation-based sensitivity ranking, and emits QDQ ONNX.

use crate::frontend::onnx::proto;
use anyhow::{anyhow, bail, Context, Result};
#[cfg(feature = "clap")]
use clap::ValueEnum;
use prost::Message;
use std::collections::{HashMap, HashSet};
use std::io::Cursor;
use std::path::Path;
use tract_onnx::prelude::*;

const HIST_BINS: usize = 2048;
const PERCENTILE: f64 = 99.99;

/// Activation range calibration algorithm for static PTQ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "clap", derive(ValueEnum))]
pub enum CalibMethod {
    /// 2048-bin histogram clipped at 99.99% (matches ORT CalibrationMethod.Percentile).
    Percentile,
    /// 2048-bin Entropy / KL-divergence minimization (matches TensorRT / ORT Entropy).
    Kl,
    /// Two-stage 2048-bin 2D L2/MSE minimization (PPQ TorchMSEObserver) with per-channel weight MSE clipping.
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
// Step 1: Pre-quantization ONNX graph optimization (`OnnxGraph` + `OnnxPassManager`)
// ---------------------------------------------------------------------------
pub fn prepare_static_onnx(model: &mut proto::ModelProto, override_shape: Option<&[usize]>) -> Result<()> {
    crate::frontend::passes::optimize_float_model(model, override_shape)
}

// ---------------------------------------------------------------------------
// Step 2: Calibration sample loader (.npy v1/v2/v3 or deterministic random)
// ---------------------------------------------------------------------------
enum NpyData {
    F32(Vec<f32>),
    U8(Vec<u8>),
    I64(Vec<i64>),
    I32(Vec<i32>),
}

#[derive(Clone, Debug)]
enum CalInputTensor {
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
}

fn load_npy_any(path: &Path) -> Result<(Vec<usize>, NpyData)> {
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
    let is_f32 = hdr.contains("<f4") || hdr.contains("=f4");
    let is_u8 = hdr.contains("|u1") || hdr.contains("<u1") || hdr.contains("=u1") || hdr.contains("'u1'");
    let is_i64 = hdr.contains("<i8") || hdr.contains("=i8");
    let is_i32 = hdr.contains("<i4") || hdr.contains("=i4");
    if !is_f32 && !is_u8 && !is_i64 && !is_i32 {
        bail!("Calibration .npy must have float32 ('<f4'), uint8 ('|u1'), int64 ('<i8'), or int32 ('<i4') dtype; got header: {hdr}");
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
    if is_f32 {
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
        Ok((shape, NpyData::F32(data)))
    } else if is_i64 {
        if raw.len() < expected * 8 {
            bail!(
                ".npy data truncated: expected {} i64 elements, got {} bytes",
                expected,
                raw.len()
            );
        }
        let data: Vec<i64> = raw[..expected * 8]
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        Ok((shape, NpyData::I64(data)))
    } else if is_i32 {
        if raw.len() < expected * 4 {
            bail!(
                ".npy data truncated: expected {} i32 elements, got {} bytes",
                expected,
                raw.len()
            );
        }
        let data: Vec<i32> = raw[..expected * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((shape, NpyData::I32(data)))
    } else {
        if raw.len() < expected {
            bail!(
                ".npy data truncated: expected {} u8 elements, got {} bytes",
                expected,
                raw.len()
            );
        }
        Ok((shape, NpyData::U8(raw[..expected].to_vec())))
    }
}

#[cfg(test)]
fn load_npy_f32(path: &Path) -> Result<(Vec<usize>, Vec<f32>)> {
    let (shape, data) = load_npy_any(path)?;
    match data {
        NpyData::F32(v) => Ok((shape, v)),
        _ => bail!("Expected f32 .npy"),
    }
}

fn normalize_u8_sample_to_nchw_f32(
    u8_data: &[u8],
    in_shape: &[usize],
    is_hwc: bool,
    input_norm: Option<([f32; 3], [f32; 3])>,
) -> Vec<f32> {
    let (c, h, w) = if in_shape.len() == 4 {
        (in_shape[1], in_shape[2], in_shape[3])
    } else {
        (1, 1, u8_data.len())
    };
    let hw = h * w;
    let mut out = vec![0.0f32; c * hw];
    for ch in 0..c {
        let (mean, inv_std) = match input_norm {
            Some((m, s)) if ch < 3 => (m[ch], 1.0 / s[ch].max(1e-12)),
            _ => (0.0, 1.0 / 255.0),
        };
        if is_hwc {
            for idx in 0..hw {
                let u = u8_data[idx * c + ch] as f32;
                out[ch * hw + idx] = (u - mean) * inv_std;
            }
        } else {
            for idx in 0..hw {
                let u = u8_data[ch * hw + idx] as f32;
                out[ch * hw + idx] = (u - mean) * inv_std;
            }
        }
    }
    out
}

fn load_single_cal_file(
    p: &Path,
    in_shape: &[usize],
    input_norm: Option<([f32; 3], [f32; 3])>,
    rgb2bgr: bool,
) -> Result<Vec<Vec<f32>>> {
    let elem_per_sample: usize = in_shape.iter().product();
    let ext = p
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    if matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "bmp") {
        if in_shape.len() != 4 {
            bail!(
                "Image calibration file {} requires 4D NCHW input shape, got {:?}",
                p.display(),
                in_shape
            );
        }
        let (c, h, w) = (in_shape[1], in_shape[2], in_shape[3]);
        let img = image::open(p)
            .with_context(|| format!("Failed to decode image {}", p.display()))?;
        let resized = img.resize_exact(
            w as u32,
            h as u32,
            image::imageops::FilterType::Triangle,
        );
        let raw = match c {
            1 => resized.to_luma8().into_raw(),
            3 => {
                let mut buf = resized.to_rgb8().into_raw();
                if rgb2bgr {
                    for px in buf.chunks_exact_mut(3) {
                        px.swap(0, 2);
                    }
                }
                buf
            }
            _ => bail!(
                "Image calibration file {} only supports 1- or 3-channel inputs, got C={c}",
                p.display()
            ),
        };
        return Ok(vec![normalize_u8_sample_to_nchw_f32(
            &raw, in_shape, true, input_norm,
        )]);
    }

    if ext == "raw" || ext == "bin" {
        let raw = std::fs::read(p).with_context(|| format!("Failed to read {}", p.display()))?;
        if raw.len() != elem_per_sample {
            bail!(
                "Raw calibration file {} has {} bytes, expected {} for shape {:?}",
                p.display(),
                raw.len(),
                elem_per_sample,
                in_shape
            );
        }
        return Ok(vec![normalize_u8_sample_to_nchw_f32(
            &raw, in_shape, true, input_norm,
        )]);
    }

    let (shape, data) = load_npy_any(p)?;
    match data {
        NpyData::F32(v) => {
            if shape.len() == 4 && shape[0] > 1 && v.len() == shape[0] * elem_per_sample {
                let n = shape[0];
                return Ok((0..n)
                    .map(|i| v[i * elem_per_sample..(i + 1) * elem_per_sample].to_vec())
                    .collect());
            }
            if v.len() == elem_per_sample {
                return Ok(vec![v]);
            }
            bail!(
                "Calibration .npy {} shape {:?} does not match input shape {:?}",
                p.display(),
                shape,
                in_shape
            );
        }
        NpyData::U8(v) => {
            let (c, h, w) = if in_shape.len() == 4 {
                (in_shape[1], in_shape[2], in_shape[3])
            } else {
                (1, 1, elem_per_sample)
            };
            let is_hwc = (shape.len() == 3 && shape == [h, w, c])
                || (shape.len() == 4 && shape[1..] == [h, w, c]);
            let is_nchw = (shape.len() == 3 && shape == [c, h, w])
                || (shape.len() == 4 && shape[1..] == [c, h, w]);
            if !is_hwc && !is_nchw {
                bail!(
                    "UInt8 calibration .npy {} shape {:?} does not match NCHW {:?} or NHWC [N,{},{},{}]",
                    p.display(),
                    shape,
                    in_shape,
                    h,
                    w,
                    c
                );
            }
            let n = if shape.len() == 4 { shape[0] } else { 1 };
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let slice = &v[i * elem_per_sample..(i + 1) * elem_per_sample];
                out.push(normalize_u8_sample_to_nchw_f32(
                    slice, in_shape, is_hwc, input_norm,
                ));
            }
            Ok(out)
        }
        NpyData::I64(_) | NpyData::I32(_) => {
            bail!("Expected float32 or uint8 calibration .npy for {}, got integer dtype", p.display());
        }
    }
}

fn extract_model_input_specs(
    model_proto: &proto::ModelProto,
    in_shape: &[usize],
) -> Vec<(String, Vec<usize>, i32)> {
    let g = model_proto.graph.as_ref().unwrap();
    let mut specs = Vec::with_capacity(g.input.len());
    for (idx, vi) in g.input.iter().enumerate() {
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
        if idx == 0 {
            dims = in_shape.to_vec();
        }
        specs.push((vi.name().to_string(), dims, elem_type));
    }
    specs
}

fn load_cal_input_for_spec(
    p: &Path,
    dims: &[usize],
    elem_type: i32,
    input_norm: Option<([f32; 3], [f32; 3])>,
    rgb2bgr: bool,
) -> Result<CalInputTensor> {
    let numel: usize = dims.iter().product::<usize>().max(1);
    match elem_type {
        7 => {
            let (shape, data) = load_npy_any(p)?;
            let v: Vec<i64> = match data {
                NpyData::I64(v) => v,
                NpyData::I32(v) => v.into_iter().map(i64::from).collect(),
                NpyData::F32(v) => v.into_iter().map(|x| x as i64).collect(),
                NpyData::U8(v) => v.into_iter().map(i64::from).collect(),
            };
            if v.len() != numel {
                bail!("Calibration .npy {} shape {:?} ({} elems) does not match input shape {:?}", p.display(), shape, v.len(), dims);
            }
            Ok(CalInputTensor::I64(v))
        }
        6 => {
            let (shape, data) = load_npy_any(p)?;
            let v: Vec<i32> = match data {
                NpyData::I32(v) => v,
                NpyData::I64(v) => v.into_iter().map(|x| x as i32).collect(),
                NpyData::F32(v) => v.into_iter().map(|x| x as i32).collect(),
                NpyData::U8(v) => v.into_iter().map(i32::from).collect(),
            };
            if v.len() != numel {
                bail!("Calibration .npy {} shape {:?} ({} elems) does not match input shape {:?}", p.display(), shape, v.len(), dims);
            }
            Ok(CalInputTensor::I32(v))
        }
        _ => {
            let mut loaded = load_single_cal_file(p, dims, input_norm, rgb2bgr)?;
            if loaded.len() != 1 {
                bail!("Multi-input calibration line entry {} must hold 1 sample, got {}", p.display(), loaded.len());
            }
            Ok(CalInputTensor::F32(loaded.remove(0)))
        }
    }
}

/// Loads single-input or multi-input (space-separated `.txt` list, matching RKNN-Toolkit2
/// `dataset.txt` convention: `in0.npy in1.npy ...`) calibration samples.
fn load_multi_input_calibration_samples(
    cal_path: Option<&Path>,
    model_proto: &proto::ModelProto,
    in_shape: &[usize],
    input_norm: Option<([f32; 3], [f32; 3])>,
    rgb2bgr: bool,
) -> Result<Vec<Vec<CalInputTensor>>> {
    if let Some(p) = cal_path {
        let is_txt = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.eq_ignore_ascii_case("txt"))
            .unwrap_or(false);
        if is_txt {
            let txt = std::fs::read_to_string(p)
                .with_context(|| format!("Failed to read calibration list {}", p.display()))?;
            let has_multi = txt.lines().any(|line| {
                let t = line.trim();
                !t.is_empty() && !t.starts_with('#') && t.split_whitespace().count() > 1
            });
            if has_multi {
                let specs = extract_model_input_specs(model_proto, in_shape);
                let base = p.parent().unwrap_or_else(|| Path::new("."));
                let mut samples = Vec::new();
                for line in txt.lines() {
                    let trimmed = line.trim();
                    if trimmed.is_empty() || trimmed.starts_with('#') {
                        continue;
                    }
                    let tokens: Vec<&str> = trimmed.split_whitespace().collect();
                    if tokens.len() > specs.len() {
                        bail!(
                            "Calibration list {} has {} inputs on line, but model only has {} inputs",
                            p.display(),
                            tokens.len(),
                            specs.len()
                        );
                    }
                    let mut row = Vec::with_capacity(tokens.len());
                    for (idx, tok) in tokens.iter().enumerate() {
                        let entry = Path::new(tok);
                        let full = if entry.is_absolute() {
                            entry.to_path_buf()
                        } else {
                            base.join(entry)
                        };
                        let (_, dims, et) = &specs[idx];
                        let norm = if idx == 0 { input_norm } else { None };
                        let bgr = if idx == 0 { rgb2bgr } else { false };
                        row.push(load_cal_input_for_spec(&full, dims, *et, norm, bgr)?);
                    }
                    samples.push(row);
                }
                if samples.is_empty() {
                    bail!("Calibration list {} yielded 0 samples", p.display());
                }
                eprintln!(
                    "[calib] loaded {} multi-input sample(s) from list {}",
                    samples.len(),
                    p.display()
                );
                return Ok(samples);
            }
        }
    }
    let single = load_calibration_samples(cal_path, in_shape, input_norm, rgb2bgr)?;
    Ok(single
        .into_iter()
        .map(|s| vec![CalInputTensor::F32(s)])
        .collect())
}

fn load_calibration_samples(
    cal_path: Option<&Path>,
    in_shape: &[usize],
    input_norm: Option<([f32; 3], [f32; 3])>,
    rgb2bgr: bool,
) -> Result<Vec<Vec<f32>>> {
    let elem_per_sample: usize = in_shape.iter().product();
    if let Some(p) = cal_path {
        if p.is_dir() {
            let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(p)
                .with_context(|| format!("Failed to read calibration dir {}", p.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|path| {
                    matches!(
                        path.extension().and_then(|s| s.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
                        Some("npy" | "raw" | "bin" | "png" | "jpg" | "jpeg" | "bmp")
                    )
                })
                .collect();
            entries.sort();
            if entries.is_empty() {
                bail!(
                    "Calibration directory {} contains no .npy/.raw/.bin/.png/.jpg/.bmp files",
                    p.display()
                );
            }
            let mut samples = Vec::new();
            for ep in &entries {
                samples.extend(load_single_cal_file(ep, in_shape, input_norm, rgb2bgr)?);
            }
            eprintln!("[calib] loaded {} samples from directory {}", samples.len(), p.display());
            return Ok(samples);
        }
        if p.extension().and_then(|s| s.to_str()).map(|s| s.eq_ignore_ascii_case("txt")).unwrap_or(false) {
            let txt = std::fs::read_to_string(p)
                .with_context(|| format!("Failed to read calibration list {}", p.display()))?;
            let base = p.parent().unwrap_or_else(|| Path::new("."));
            let mut samples = Vec::new();
            for line in txt.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                let entry = Path::new(trimmed);
                let full = if entry.is_absolute() {
                    entry.to_path_buf()
                } else {
                    base.join(entry)
                };
                samples.extend(load_single_cal_file(&full, in_shape, input_norm, rgb2bgr)?);
            }
            if samples.is_empty() {
                bail!("Calibration list {} yielded 0 samples", p.display());
            }
            eprintln!("[calib] loaded {} samples from list {}", samples.len(), p.display());
            return Ok(samples);
        }
        let samples = load_single_cal_file(p, in_shape, input_norm, rgb2bgr)?;
        if samples.len() > 1 {
            eprintln!("[calib] loaded {} samples from {}", samples.len(), p.display());
        }
        return Ok(samples);
    }

    // Deterministic Xorshift64 PRNG, 4 samples (matching previous default).
    // When `input_norm` is active, sample uniform uint8 [0..255] and normalize per channel.
    let mut state: u64 = 0x1234_5678_9abc_def0;
    let mut samples = Vec::with_capacity(4);
    let hw = if in_shape.len() == 4 { in_shape[2] * in_shape[3] } else { elem_per_sample };
    for _ in 0..4 {
        let mut buf = Vec::with_capacity(elem_per_sample);
        for idx in 0..elem_per_sample {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let u = ((state >> 40) as f32) / ((1u32 << 24) as f32);
            if let Some((mean, std)) = input_norm {
                let ch = (idx / hw.max(1)).min(2);
                buf.push((u * 255.0 - mean[ch]) / std[ch].max(1e-12));
            } else {
                buf.push(u);
            }
        }
        samples.push(buf);
    }
    Ok(samples)
}

// ---------------------------------------------------------------------------
// Step 3: tract-onnx full-operator calibration & static shape inference
// ---------------------------------------------------------------------------
pub struct CalibResult {
    pub ranges: HashMap<String, (f32, f32)>,
    pub observed_ranges: HashMap<String, (f32, f32)>,
    pub ch_abs_max: HashMap<String, Vec<f32>>,
    pub ch_min: HashMap<String, Vec<f32>>,
    pub ch_mean: HashMap<String, Vec<f32>>,
    /// Exact max per-token variance `max(mean((x - mean)^2))` for `LayerNormalization` nodes,
    /// keyed by the LayerNormalization output tensor name.
    pub ln_var_max: HashMap<String, f32>,
    pub shapes: HashMap<String, Vec<usize>>,
    pub symmetric_tensors: HashSet<String>,
    pub locked_tensors: HashSet<String>,
    /// Per-tensor `(cum_cos, self_cos, euc_dist)` from offline FP32 vs QDQ sensitivity analysis.
    pub layer_sensitivity: HashMap<String, (f32, f32, f32)>,
    /// Original FP32 weights/biases keyed by quantized initializer name (`*_quantized`) for W16A16.
    pub orig_fp32_consts: HashMap<String, Vec<f32>>,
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

/// Compute optimal asymmetric `[rmin, rmax]` minimizing exact bin-level L2 quantization error
/// using OpenPPL PPQ `TorchMSEObserver` (`ppq_observer_range.py:422-494`) 2D `(start, step)`
/// search over the 2048-bin histogram (with coarse-to-fine refinement).
fn compute_mse_range(min_v: f32, max_v: f32, hist: &[u64], total: u64) -> (f32, f32) {
    compute_mse_range_inner(min_v, max_v, hist, total, &[], &[])
}

fn compute_mse_range_inner(
    min_v: f32,
    max_v: f32,
    hist: &[u64],
    total: u64,
    left_tails: &[(f64, f64)],
    right_tails: &[(f64, f64)],
) -> (f32, f32) {
    if total == 0 || (max_v - min_v).abs() < 1e-12 {
        return (min_v, max_v);
    }
    let n = hist.len();
    let bin_w = ((max_v - min_v) as f64) / (n as f64);
    if !bin_w.is_finite() || bin_w <= 0.0 {
        return (min_v, max_v);
    }
    // Compact non-zero bins for fast O(nnz) PPQ `compute_mse_loss` evaluation.
    let mut nz: Vec<(usize, f64)> = Vec::with_capacity(n);
    for (idx, &cnt) in hist.iter().enumerate() {
        if cnt > 0 {
            nz.push((idx, cnt as f64));
        }
    }
    if nz.len() <= 1 && left_tails.is_empty() && right_tails.is_empty() {
        return (min_v, max_v);
    }

    // Precompute exact O(1) L2 tail moments in `bin_w` units:
    // - Left tails have `v < min_v`, so `pos = (v - min_v) / bin_w < 0 <= start`.
    //   Distance to `start` is `start - pos = start + (-pos)` (both >= 0, zero cancellation).
    // - Right tails have `v > max_v`, so `d = (v - max_v) / bin_w > 0`.
    //   Distance to `end.min(n)` is `d + (n - end.min(n))` (both >= 0, zero cancellation).
    let (mut lt_c, mut lt_s, mut lt_q) = (0.0f64, 0.0f64, 0.0f64);
    for &(v, cnt) in left_tails {
        let neg_pos = ((min_v as f64) - v).max(0.0) / bin_w;
        lt_c += cnt;
        lt_s += cnt * neg_pos;
        lt_q += cnt * neg_pos * neg_pos;
    }
    let (mut rt_c, mut rt_s, mut rt_q) = (0.0f64, 0.0f64, 0.0f64);
    for &(v, cnt) in right_tails {
        let d = (v - (max_v as f64)).max(0.0) / bin_w;
        rt_c += cnt;
        rt_s += cnt * d;
        rt_q += cnt * d * d;
    }

    const Q_LEVELS: usize = 255;
    let max_step = (n / Q_LEVELS) + 1;

    // Exact PPQ `TorchMSEObserver.compute_mse_loss` (`ppq_observer_range.py:422-454`):
    // assumes uniform density within each histogram bin and evaluates exact L2 error
    // in bin-width units for `[start, end = start + Q_LEVELS * step]`, plus exact L2
    // clipping error for any out-of-window tail bins.
    let ppq_mse_loss = |start: usize, step: usize| -> f64 {
        let end = start + Q_LEVELS * step;
        let mut loss = 0.0f64;
        for &(idx, cnt) in &nz {
            let err = if idx < start {
                ((start - idx - 1) as f64) + 0.5
            } else if idx > end {
                ((idx - end) as f64) + 0.5
            } else {
                let l_idx = (idx - start) % step;
                let r_idx = step - l_idx - 1;
                if l_idx == r_idx {
                    (l_idx as f64) + 0.25
                } else {
                    let l_err = (l_idx as f64) + 0.5;
                    let r_err = (r_idx as f64) + 0.5;
                    l_err.min(r_err)
                }
            };
            loss += cnt * err * err;
        }
        if lt_c > 0.0 {
            let s = start as f64;
            loss += lt_c * s * s + 2.0 * lt_s * s + lt_q;
        }
        if rt_c > 0.0 {
            let e_rem = (n.saturating_sub(end)) as f64;
            loss += rt_c * e_rem * e_rem + 2.0 * rt_s * e_rem + rt_q;
        }
        loss
    };

    // Start must be <= 0.0 (zero must stay representable inside [rmin, rmax]).
    let zero_bin = if min_v >= 0.0 {
        0usize
    } else if max_v <= 0.0 {
        n - 1
    } else {
        (((-min_v as f64) / bin_w).floor() as usize).min(n - 1)
    };

    // Baseline: full minmax coverage
    let mut best_start = 0usize;
    let mut best_step = max_step;
    let mut best_loss = ppq_mse_loss(best_start, best_step);

    // Stage 1: PPQ coarse 2D grid search (`OBSERVER_MSE_COMPUTE_INTERVAL = 8`)
    const COARSE_INTERVAL: usize = 8;
    let mut start = 0usize;
    while start <= zero_bin {
        for step in 1..=max_step {
            let end = start + Q_LEVELS * step;
            if end < zero_bin {
                continue;
            }
            if end > n + Q_LEVELS {
                break;
            }
            let loss = ppq_mse_loss(start, step);
            if loss < best_loss {
                best_loss = loss;
                best_start = start;
                best_step = step;
            }
        }
        start += COARSE_INTERVAL;
    }

    // Stage 2: Fine 1-bin refinement around the coarse winner
    let s_lo = best_start.saturating_sub(COARSE_INTERVAL);
    let s_hi = (best_start + COARSE_INTERVAL).min(zero_bin);
    let st_lo = best_step.saturating_sub(2).max(1);
    let st_hi = (best_step + 2).min(max_step);
    for s in s_lo..=s_hi {
        for st in st_lo..=st_hi {
            let end = s + Q_LEVELS * st;
            if end < zero_bin || end > n + Q_LEVELS {
                continue;
            }
            let loss = ppq_mse_loss(s, st);
            if loss < best_loss {
                best_loss = loss;
                best_start = s;
                best_step = st;
            }
        }
    }

    let best_end = best_start + Q_LEVELS * best_step;
    let rmin = ((min_v as f64) + (best_start as f64) * bin_w) as f32;
    let rmax = ((min_v as f64) + (best_end as f64) * bin_w) as f32;
    (rmin.max(min_v).min(0.0), rmax.min(max_v).max(0.0))
}

/// Two-stage zoom-in PPQ MSE calibration with exact tail L2 accounting:
/// 1. Reconstructs exact coarse tail bins outside `[zlo, zhi]` capped to observed `(lt, rt)` counts.
/// 2. Searches the fine `[zlo, zhi]` histogram with exact O(1) L2 clipping penalty for all tail bins,
///    preventing over-clipping toward sparse high-energy tails while keeping extreme >4x outliers
///    (e.g. Whisper attention sinks at `-434` on a `[-5, +5]` body) bounded to `[zlo, zhi]`.
#[allow(clippy::too_many_arguments)]
fn compute_mse_range_with_tails(
    min_v: f32,
    max_v: f32,
    coarse_hist: &[u64],
    zlo: f32,
    zhi: f32,
    zoom_hist: &[u64],
    lt: u64,
    rt: u64,
) -> (f32, f32) {
    let in_cnt: u64 = zoom_hist.iter().sum();
    if lt == 0 && rt == 0 {
        return compute_mse_range(zlo, zhi, zoom_hist, in_cnt);
    }
    let coarse_n = coarse_hist.len();
    let coarse_w = ((max_v - min_v) as f64) / (coarse_n as f64);
    if !coarse_w.is_finite() || coarse_w <= 0.0 {
        return compute_mse_range(zlo, zhi, zoom_hist, in_cnt);
    }

    // Extract left tail bins (< zlo) walking outside-in so counts sum exactly to `lt`.
    let mut left_tails: Vec<(f64, f64)> = Vec::new();
    if lt > 0 {
        let mut rem = lt;
        for (b, &cnt) in coarse_hist.iter().enumerate() {
            if rem == 0 {
                break;
            }
            let lo_b = (min_v as f64) + (b as f64) * coarse_w;
            if lo_b >= zlo as f64 {
                break;
            }
            if cnt == 0 {
                continue;
            }
            let hi_b = lo_b + coarse_w;
            let take = cnt.min(rem);
            let eff_hi = hi_b.min(zlo as f64);
            left_tails.push((0.5 * (lo_b + eff_hi), take as f64));
            rem -= take;
        }
        if rem > 0 {
            left_tails.push((zlo as f64, rem as f64));
        }
    }

    // Extract right tail bins (> zhi) walking outside-in so counts sum exactly to `rt`.
    let mut right_tails: Vec<(f64, f64)> = Vec::new();
    if rt > 0 {
        let mut rem = rt;
        for (b, &cnt) in coarse_hist.iter().enumerate().rev() {
            if rem == 0 {
                break;
            }
            let lo_b = (min_v as f64) + (b as f64) * coarse_w;
            let hi_b = lo_b + coarse_w;
            if hi_b <= zhi as f64 {
                break;
            }
            if cnt == 0 {
                continue;
            }
            let take = cnt.min(rem);
            let eff_lo = lo_b.max(zhi as f64);
            right_tails.push((0.5 * (eff_lo + hi_b), take as f64));
            rem -= take;
        }
        if rem > 0 {
            right_tails.push((zhi as f64, rem as f64));
        }
    }

    compute_mse_range_inner(zlo, zhi, zoom_hist, in_cnt, &left_tails, &right_tails)
}

/// Compute optimal `[rmin, rmax]` minimizing KL-divergence $D_{KL}(P \| Q)$
/// between the full 2048-bin distribution and its 255-level INT8 quantized expansion.
fn compute_kl_range(min_v: f32, max_v: f32, hist: &[u64], total: u64) -> (f32, f32) {
    compute_kl_range_with_tails(min_v, max_v, hist, total, 0, 0)
}

fn compute_kl_range_with_tails(
    min_v: f32,
    max_v: f32,
    hist: &[u64],
    total: u64,
    extra_left_tail: u64,
    extra_right_tail: u64,
) -> (f32, f32) {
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
        // Build reference distribution P (with clipped tails folded into boundary bins)
        // and unfolded in-window histogram H (matching TensorRT / OpenPPL PPQ TorchHistObserver:
        // Q must be quantized from unfolded H, NOT tail-folded P, so clipping mass is properly penalized).
        let mut p_raw = vec![0.0f64; len];
        let mut p = vec![0.0f64; len];
        let left_tail: u64 = hist[..lo].iter().sum::<u64>() + extra_left_tail;
        let right_tail: u64 = hist[hi + 1..].iter().sum::<u64>() + extra_right_tail;
        for i in 0..len {
            let v = hist[lo + i] as f64;
            p_raw[i] = v;
            p[i] = v;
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

        // Quantize unfolded p_raw into Q_BINS uniform buckets and expand back over non-zero bins
        let mut q = vec![0.0f64; len];
        let step = (len as f64) / (Q_BINS as f64);
        for qb in 0..Q_BINS {
            let s = ((qb as f64) * step).floor() as usize;
            let e = ((((qb + 1) as f64) * step).floor() as usize).min(len).max(s + 1);
            let mut mass = 0.0f64;
            let mut nz = 0usize;
            for i in s..e {
                mass += p_raw[i];
                if p_raw[i] > 0.0 {
                    nz += 1;
                }
            }
            if nz > 0 {
                let avg = mass / (nz as f64);
                for i in s..e {
                    if p_raw[i] > 0.0 {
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
    samples: &[Vec<CalInputTensor>],
    method: CalibMethod,
) -> Result<CalibResult> {
    let bytes = model_proto.encode_to_vec();
    let mut inf_model = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(&bytes))
        .context("tract-onnx failed to parse preprocessed ONNX model")?;

    let g = model_proto.graph.as_ref().unwrap();
    let input_specs = extract_model_input_specs(model_proto, in_shape);
    for (idx, (name, dims, et)) in input_specs.iter().enumerate() {
        let dt = match *et {
            7 => i64::datum_type(),
            6 => i32::datum_type(),
            9 => bool::datum_type(),
            _ => f32::datum_type(),
        };
        inf_model
            .set_input_fact(idx, InferenceFact::dt_shape(dt, dims))
            .with_context(|| format!("tract-onnx failed to set input fact {idx} ({name})"))?;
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
    // Per-channel stats (abs_max, min & mean) collected in pass 1 for SmoothQuant / HBF / IBC.
    let mut ch_amax: Vec<Vec<f32>> = vec![Vec::new(); n_taps];
    let mut ch_mins: Vec<Vec<f32>> = vec![Vec::new(); n_taps];
    let mut ch_sum: Vec<Vec<f64>> = vec![Vec::new(); n_taps];
    let mut ch_cnt: Vec<u64> = vec![0; n_taps];
    // Map LayerNormalization input tensor name -> list of output tensor names to record exact var_max.
    let mut ln_in_to_outs: HashMap<String, Vec<String>> = HashMap::new();
    for n in &g.node {
        if n.op_type() == "LayerNormalization" {
            if let (Some(inp), Some(out)) = (n.input.first(), n.output.first()) {
                if !inp.is_empty() && !out.is_empty() {
                    ln_in_to_outs.entry(inp.clone()).or_default().push(out.clone());
                }
            }
        }
    }
    let mut ln_var_max: HashMap<String, f32> = HashMap::new();

    let build_run_inputs = |sample_idx: usize, sample_row: &[CalInputTensor]| -> Result<TVec<TValue>> {
        let mut tvs: TVec<TValue> = tvec!();
        for (idx, (name, dims, et)) in input_specs.iter().enumerate() {
            let numel: usize = dims.iter().product::<usize>().max(1);
            if let Some(cal_t) = sample_row.get(idx) {
                let tv: TValue = match (*et, cal_t) {
                    (7, CalInputTensor::I64(v)) => Tensor::from_shape(dims, v)?.into(),
                    (7, CalInputTensor::I32(v)) => {
                        let d: Vec<i64> = v.iter().map(|&x| i64::from(x)).collect();
                        Tensor::from_shape(dims, &d)?.into()
                    }
                    (7, CalInputTensor::F32(v)) => {
                        let d: Vec<i64> = v.iter().map(|&x| x as i64).collect();
                        Tensor::from_shape(dims, &d)?.into()
                    }
                    (6, CalInputTensor::I32(v)) => Tensor::from_shape(dims, v)?.into(),
                    (6, CalInputTensor::I64(v)) => {
                        let d: Vec<i32> = v.iter().map(|&x| x as i32).collect();
                        Tensor::from_shape(dims, &d)?.into()
                    }
                    (6, CalInputTensor::F32(v)) => {
                        let d: Vec<i32> = v.iter().map(|&x| x as i32).collect();
                        Tensor::from_shape(dims, &d)?.into()
                    }
                    (_, CalInputTensor::F32(v)) => Tensor::from_shape(dims, v)
                        .with_context(|| format!("Failed to build calibration input tensor {idx} ({name})"))?
                        .into(),
                    (_, CalInputTensor::I64(v)) => {
                        let d: Vec<f32> = v.iter().map(|&x| x as f32).collect();
                        Tensor::from_shape(dims, &d)?.into()
                    }
                    (_, CalInputTensor::I32(v)) => {
                        let d: Vec<f32> = v.iter().map(|&x| x as f32).collect();
                        Tensor::from_shape(dims, &d)?.into()
                    }
                };
                tvs.push(tv);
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

    // Pass 1: exact global min/max + per-channel abs_max/mean per activation tensor
    for (si, sample) in samples.iter().enumerate() {
        let tvs = build_run_inputs(si, sample)?;
        let outs = runnable
            .run(tvs)
            .context("tract-onnx calibration pass 1 failed")?;
        for (i, tv) in outs.iter().enumerate() {
            if let Ok(view) = tv.to_plain_array_view::<f32>() {
                let sh = view.shape();
                if let Some(slice) = view.as_slice() {
                    for &v in slice {
                        if v.is_finite() {
                            if v < mins[i] { mins[i] = v; }
                            if v > maxs[i] { maxs[i] = v; }
                        }
                    }
                    // Accumulate per-channel abs_max & mean for NCHW (4D) or [..., C] (2D/3D).
                    if sh.len() == 4 && sh[1] > 0 && sh[1] <= 8192 {
                        let (n_b, c, hw) = (sh[0], sh[1], sh[2] * sh[3]);
                        if ch_amax[i].is_empty() {
                            ch_amax[i] = vec![0.0f32; c];
                            ch_mins[i] = vec![f32::INFINITY; c];
                            ch_sum[i] = vec![0.0f64; c];
                        }
                        if ch_amax[i].len() == c && slice.len() == n_b * c * hw {
                            for b in 0..n_b {
                                for ch in 0..c {
                                    let base = (b * c + ch) * hw;
                                    let mut mx = ch_amax[i][ch];
                                    let mut mn = ch_mins[i][ch];
                                    let mut sm = 0.0f64;
                                    for &v in &slice[base..base + hw] {
                                        if v.is_finite() {
                                            let a = v.abs();
                                            if a > mx { mx = a; }
                                            if v < mn { mn = v; }
                                            sm += v as f64;
                                        }
                                    }
                                    ch_amax[i][ch] = mx;
                                    ch_mins[i][ch] = mn;
                                    ch_sum[i][ch] += sm;
                                }
                            }
                            ch_cnt[i] += (n_b * hw) as u64;
                        }
                    } else if (sh.len() == 2 || sh.len() == 3) && *sh.last().unwrap() > 0 && *sh.last().unwrap() <= 8192 {
                        let c = *sh.last().unwrap();
                        let rows = slice.len() / c;
                        if ch_amax[i].is_empty() {
                            ch_amax[i] = vec![0.0f32; c];
                            ch_mins[i] = vec![f32::INFINITY; c];
                            ch_sum[i] = vec![0.0f64; c];
                        }
                        if ch_amax[i].len() == c && rows * c == slice.len() {
                            for r in 0..rows {
                                let row = &slice[r * c..(r + 1) * c];
                                for ch in 0..c {
                                    let v = row[ch];
                                    if v.is_finite() {
                                        let a = v.abs();
                                        if a > ch_amax[i][ch] { ch_amax[i][ch] = a; }
                                        if v < ch_mins[i][ch] { ch_mins[i][ch] = v; }
                                        ch_sum[i][ch] += v as f64;
                                    }
                                }
                            }
                            ch_cnt[i] += rows as u64;
                        }
                    }
                    // Compute exact per-token variance upper bound for LayerNormalization inputs.
                    if let Some(ln_outs) = ln_in_to_outs.get(&tap_names[i]) {
                        if let Some(&c) = sh.last().filter(|&&c| c > 0) {
                            let rows = slice.len() / c;
                            let mut vmax = 0.0f32;
                            for r in 0..rows {
                                let row = &slice[r * c..(r + 1) * c];
                                let mean = row.iter().map(|&v| v as f64).sum::<f64>() / (c as f64);
                                let var = row
                                    .iter()
                                    .map(|&v| {
                                        let d = (v as f64) - mean;
                                        d * d
                                    })
                                    .sum::<f64>()
                                    / (c as f64);
                                if var.is_finite() && (var as f32) > vmax {
                                    vmax = var as f32;
                                }
                            }
                            if vmax > 0.0 {
                                for out_name in ln_outs {
                                    let entry = ln_var_max.entry(out_name.clone()).or_insert(0.0);
                                    if vmax > *entry {
                                        *entry = vmax;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &v in view.iter() {
                        if v.is_finite() {
                            if v < mins[i] { mins[i] = v; }
                            if v > maxs[i] { maxs[i] = v; }
                        }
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

    // Pass 2b (Two-Stage Zoom-In Histogram for KL & MSE):
    // When extreme outliers compress >75% of the 2048 linear bins into <0.02% tail mass
    // (e.g. Whisper [-434, +28] where body [-5, +5] occupies only ~40 bins), both KL
    // (`len <= 255` floor) and MSE (bin-width aliasing) lose resolution. Rebuild a fine
    // 2048-bin histogram zoomed onto the 99.99% body (+15% margin), preserving exact tail counts.
    let mut zoom_hists: HashMap<usize, (f32, f32, Vec<u64>, u64, u64)> = HashMap::new();
    if matches!(method, CalibMethod::Kl | CalibMethod::Mse) {
        let mut zoom_specs: Vec<(usize, f32, f32)> = Vec::new();
        for i in 0..n_taps {
            if !mins[i].is_finite() || !maxs[i].is_finite() || counts[i] == 0 {
                continue;
            }
            let full_span = maxs[i] - mins[i];
            if full_span <= 1e-6 {
                continue;
            }
            let (p_lo, p_hi) = compute_percentile_range(mins[i], maxs[i], &hists[i], counts[i]);
            let body_span = p_hi - p_lo;
            if body_span > 1e-6 && body_span < 0.25 * full_span {
                let margin = body_span * 0.15;
                let zlo = (p_lo.min(0.0) - margin).max(mins[i]);
                let zhi = (p_hi.max(0.0) + margin).min(maxs[i]);
                if zhi - zlo > 1e-6 {
                    zoom_specs.push((i, zlo, zhi));
                }
            }
        }
        if !zoom_specs.is_empty() {
            for &(i, zlo, zhi) in &zoom_specs {
                zoom_hists.insert(i, (zlo, zhi, vec![0u64; HIST_BINS], 0u64, 0u64));
            }
            for (si, sample) in samples.iter().enumerate() {
                let tvs = build_run_inputs(si, sample)?;
                let outs = runnable
                    .run(tvs)
                    .context("tract-onnx calibration zoom-in pass failed")?;
                for &(i, zlo, zhi) in &zoom_specs {
                    let inv = (HIST_BINS as f32) / (zhi - zlo);
                    if let Ok(view) = outs[i].to_plain_array_view::<f32>() {
                        let (_, _, zh, l_tail, r_tail) = zoom_hists.get_mut(&i).unwrap();
                        for &v in view.iter() {
                            if !v.is_finite() {
                                continue;
                            }
                            if v < zlo {
                                *l_tail += 1;
                            } else if v > zhi {
                                *r_tail += 1;
                            } else {
                                let b = (((v - zlo) * inv) as usize).min(HIST_BINS - 1);
                                zh[b] += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut ranges = HashMap::with_capacity(n_taps);
    let mut observed_ranges = HashMap::with_capacity(n_taps);
    let mut ch_abs_max = HashMap::new();
    let mut ch_min = HashMap::new();
    let mut ch_mean = HashMap::new();
    for i in 0..n_taps {
        if mins[i].is_finite() && maxs[i].is_finite() {
            observed_ranges.insert(tap_names[i].clone(), (mins[i], maxs[i]));
            let (rmin, rmax) = match method {
                CalibMethod::Minmax => (mins[i], maxs[i]),
                CalibMethod::Percentile => {
                    compute_percentile_range(mins[i], maxs[i], &hists[i], counts[i])
                }
                CalibMethod::Kl => {
                    if let Some((zlo, zhi, zh, lt, rt)) = zoom_hists.get(&i) {
                        compute_kl_range_with_tails(*zlo, *zhi, zh, counts[i], *lt, *rt)
                    } else {
                        compute_kl_range(mins[i], maxs[i], &hists[i], counts[i])
                    }
                }
                CalibMethod::Mse => {
                    if let Some((zlo, zhi, zh, lt, rt)) = zoom_hists.get(&i) {
                        compute_mse_range_with_tails(
                            mins[i], maxs[i], &hists[i], *zlo, *zhi, zh, *lt, *rt,
                        )
                    } else {
                        compute_mse_range(mins[i], maxs[i], &hists[i], counts[i])
                    }
                }
            };
            ranges.insert(tap_names[i].clone(), (rmin, rmax));
        }
        if !ch_amax[i].is_empty() && ch_cnt[i] > 0 {
            let denom = ch_cnt[i] as f64;
            let means: Vec<f32> = ch_sum[i].iter().map(|&s| (s / denom) as f32).collect();
            ch_abs_max.insert(tap_names[i].clone(), std::mem::take(&mut ch_amax[i]));
            ch_min.insert(tap_names[i].clone(), std::mem::take(&mut ch_mins[i]));
            ch_mean.insert(tap_names[i].clone(), means);
        }
    }

    // Recompute `ln_var_max` on post-clipping activations whenever a LayerNorm input
    // had extreme outliers clipped by percentile/KL/MSE calibration. On RV1126B,
    // LayerNorm receives the INT8-clamped tensor rather than unclipped FP32, so using
    // the raw FP32 variance upper bound wastes Rsqrt LUT resolution by 10-100x.
    if method != CalibMethod::Minmax && !ln_in_to_outs.is_empty() {
        let clipped_ln_taps: Vec<(usize, f32, f32)> = (0..n_taps)
            .filter_map(|i| {
                if !ln_in_to_outs.contains_key(&tap_names[i]) {
                    return None;
                }
                let &(rmin, rmax) = ranges.get(&tap_names[i])?;
                if rmin > mins[i] + 1e-4 || rmax < maxs[i] - 1e-4 {
                    Some((i, rmin, rmax))
                } else {
                    None
                }
            })
            .collect();
        if !clipped_ln_taps.is_empty() {
            for &(i, _, _) in &clipped_ln_taps {
                if let Some(ln_outs) = ln_in_to_outs.get(&tap_names[i]) {
                    for out_name in ln_outs {
                        ln_var_max.insert(out_name.clone(), 0.0);
                    }
                }
            }
            for (si, sample) in samples.iter().enumerate() {
                let tvs = build_run_inputs(si, sample)?;
                let outs = runnable
                    .run(tvs)
                    .context("tract-onnx post-clipping LayerNorm variance pass failed")?;
                for &(i, rmin, rmax) in &clipped_ln_taps {
                    let Some(ln_outs) = ln_in_to_outs.get(&tap_names[i]) else {
                        continue;
                    };
                    if let Ok(view) = outs[i].to_plain_array_view::<f32>() {
                        if let Some(slice) = view.as_slice() {
                            let sh = view.shape();
                            if let Some(&c) = sh.last().filter(|&&c| c > 0) {
                                let rows = slice.len() / c;
                                let mut vmax = 0.0f32;
                                for r in 0..rows {
                                    let row = &slice[r * c..(r + 1) * c];
                                    let mean = row
                                        .iter()
                                        .map(|&v| v.clamp(rmin, rmax) as f64)
                                        .sum::<f64>()
                                        / (c as f64);
                                    let var = row
                                        .iter()
                                        .map(|&v| {
                                            let d = (v.clamp(rmin, rmax) as f64) - mean;
                                            d * d
                                        })
                                        .sum::<f64>()
                                        / (c as f64);
                                    if var.is_finite() && (var as f32) > vmax {
                                        vmax = var as f32;
                                    }
                                }
                                if vmax > 0.0 {
                                    for out_name in ln_outs {
                                        let entry =
                                            ln_var_max.entry(out_name.clone()).or_insert(0.0);
                                        if vmax > *entry {
                                            *entry = vmax;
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

    Ok(CalibResult {
        ranges,
        observed_ranges,
        ch_abs_max,
        ch_min,
        ch_mean,
        ln_var_max,
        shapes,
        symmetric_tensors: HashSet::new(),
        locked_tensors: HashSet::new(),
        layer_sensitivity: HashMap::new(),
        orig_fp32_consts: HashMap::new(),
    })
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

fn is_qparam_passthrough(op: &str) -> bool {
    matches!(
        op,
        "Identity"
            | "Dropout"
            | "Pad"
            | "MaxPool"
            | "Resize"
            | "Reshape"
            | "Transpose"
            | "Flatten"
            | "Squeeze"
            | "Unsqueeze"
            | "Split"
            | "Slice"
            | "ReduceMax"
            | "DepthToSpace"
            | "SpaceToDepth"
            | "Gather"
            | "Tile"
            | "Expand"
    )
}

fn propagate_passthrough_qparams(
    g: &proto::GraphProto,
    act_qparams: &mut HashMap<String, (f32, i8)>,
) -> bool {
    let mut any_changed = false;
    for _ in 0..8 {
        let mut changed = false;
        for node in &g.node {
            if !is_qparam_passthrough(node.op_type()) {
                continue;
            }
            if let Some(in0) = node.input.first() {
                if let Some(&qp) = act_qparams.get(in0) {
                    for out in &node.output {
                        if !out.is_empty() && act_qparams.get(out) != Some(&qp) {
                            act_qparams.insert(out.clone(), qp);
                            changed = true;
                            any_changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    any_changed
}

/// Fixed-point quantization parameter optimizer (`QuantOptimizer`):
/// 1. Tightens calibrated ranges for mathematically bounded activations (`Relu`, `Sigmoid`,
///    `Softmax`, `Tanh`) before computing asymmetric int8 `(scale, zp)`.
/// 2. Protects sparse probability-map `Sigmoid` outputs (`[0, 1]`).
/// 3. Converges passthrough propagation (`MaxPool`/`Resize`/`Reshape`/`Transpose`/`Split`/...)
///    and single-use `Concat` branch alignment (`0.98 * in_s <= out_s <= 4.0 * in_s`) in a
///    fixed-point loop so multi-stage FPN/PAN/UNet chains unlock zero-copy `BufferAliasPass`.
/// 4. Enforces symmetric quantization (`zp = 0`) on both operands of dynamic `MatMul`/`Einsum`
///    and re-propagates downstream passthrough ops.
fn optimize_quant_params_with_meta(
    g: &proto::GraphProto,
    init_map: &HashMap<String, proto::TensorProto>,
    raw_ranges: &HashMap<String, (f32, f32)>,
) -> (HashMap<String, (f32, i8)>, HashSet<String>, HashSet<String>) {
    let mut ranges = raw_ranges.clone();
    let mut symmetric_tensors: HashSet<String> = HashSet::new();
    let mut locked_tensors: HashSet<String> = HashSet::new();

    // 1. Tighten mathematically bounded activation ranges (`Relu`, `HardSwish`, `HardSigmoid`,
    //    `Sigmoid`, `Softmax`, `Tanh`) before computing asymmetric int8 `(scale, zp)`.
    for node in &g.node {
        let Some(out) = node.output.first().filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(&(rmin, rmax)) = ranges.get(out.as_str()) else {
            continue;
        };
        let in_abs = node
            .input
            .first()
            .and_then(|inp| ranges.get(inp.as_str()))
            .map(|&(lo, hi)| lo.abs().max(hi.abs()))
            .unwrap_or(0.0);
        // When a bounded activation produces all-zero calibration outputs (e.g. strictly negative
        // inputs into `Relu`), avoid collapsing its range to `[0, 1e-5]` (`out_scale = 1e-7`),
        // which can push `in_scale * w_scale / out_scale` above CNA's 15-bit `out_cvt_scale`.
        // Inheriting the input magnitude keeps `0.0` exact at `q = out_zp` with a well-conditioned scale.
        let zero_floor = if in_abs > 1e-5 { in_abs } else { 1.0 };
        let tightened = match node.op_type() {
            "Relu" => (rmin.max(0.0), if rmax <= 1e-5 { zero_floor } else { rmax }),
            "HardSwish" => (
                rmin.max(-0.375),
                if rmax <= 1e-5 && rmin >= -1e-5 {
                    zero_floor
                } else {
                    rmax.max(1e-5)
                },
            ),
            "HardSigmoid" | "Softmax" | "Sigmoid" => (
                rmin.max(0.0),
                if rmax <= 1e-5 { 1.0 } else { rmax.min(1.0) },
            ),
            "Tanh" => (rmin.max(-1.0), rmax.min(1.0)),
            _ if rmin.abs() <= 1e-5 && rmax.abs() <= 1e-5 => (0.0, zero_floor),
            _ => continue,
        };
        ranges.insert(out.clone(), tightened);
    }

    let g_ins: HashSet<&str> = g.input.iter().map(|v| v.name()).collect();
    let g_outs: HashSet<&str> = g.output.iter().map(|v| v.name()).collect();
    let mut prod_of: HashMap<&str, usize> = HashMap::new();
    let mut use_cnt: HashMap<&str, usize> = HashMap::new();
    let mut user_ops: HashMap<&str, Vec<&str>> = HashMap::new();
    for (idx, n) in g.node.iter().enumerate() {
        for o in &n.output {
            if !o.is_empty() {
                prod_of.insert(o.as_str(), idx);
            }
        }
        // Metadata-only consumers (`Shape`/`Size`) do not consume tensor values and are
        // stripped before NPU execution; ignore them in `use_cnt` so single-use Concat/MatMul
        // branches feeding a `Shape` op still unify quantization parameters cleanly.
        let is_meta_op = matches!(n.op_type(), "Shape" | "Size");
        for i in &n.input {
            if !i.is_empty() {
                if !is_meta_op {
                    *use_cnt.entry(i.as_str()).or_insert(0) += 1;
                }
                user_ops.entry(i.as_str()).or_default().push(n.op_type());
            }
        }
    }

    // 1b. Clamp single-use `Tanh` inputs to their active LUT domain (`[-5, 5]`) when not directly
    //     fused into a preceding `Conv`/`Gemm` (fused `Conv+Sigmoid` already evaluates the `[-12, 12]`
    //     LUT directly from the INT32 accumulator, and clamping standalone `Sigmoid` logits can shift
    //     the zero-point on sparse detection heads).
    for node in &g.node {
        if node.op_type() != "Tanh" {
            continue;
        }
        let bound = 5.0f32;
        let Some(inp) = node.input.first().filter(|s| !s.is_empty()) else {
            continue;
        };
        if g_ins.contains(inp.as_str())
            || g_outs.contains(inp.as_str())
            || use_cnt.get(inp.as_str()).copied().unwrap_or(0) != 1
        {
            continue;
        }
        if let Some(&(rmin, rmax)) = ranges.get(inp.as_str()) {
            let clamped = (rmin.max(-bound), rmax.min(bound));
            if clamped.1 > clamped.0 {
                ranges.insert(inp.clone(), clamped);
            }
        }
    }

    let mut act_qparams: HashMap<String, (f32, i8)> = HashMap::with_capacity(ranges.len());
    for (name, &(rmin, rmax)) in &ranges {
        act_qparams.insert(name.clone(), calc_asym_i8(rmin, rmax));
    }

    for v in g.input.iter().chain(g.output.iter()) {
        if !v.name().is_empty() {
            locked_tensors.insert(v.name().to_string());
        }
    }

    // 2. Probability-map `Sigmoid` outputs directly feeding a graph output (or `ReduceSum` ->
    // graph output, e.g. YOLOv10/YOLO11/YOLO-World/PP-OCR Det class & mask heads) are bounded
    // in [0, 1] and extremely sparse (99.995% background ~0, a handful of positive peaks ~0.8).
    // Never let percentile/MSE tail-clipping truncate those sparse positive detections.
    for node in &g.node {
        if node.op_type() == "Sigmoid" {
            if let Some(out) = node.output.first() {
                let is_prob_out = g_outs.contains(out.as_str())
                    || user_ops
                        .get(out.as_str())
                        .map_or(false, |u| u.iter().any(|&op| op == "ReduceSum"));
                if is_prob_out {
                    act_qparams.insert(out.clone(), calc_asym_i8(0.0, 1.0));
                    locked_tensors.insert(out.clone());
                }
            }
        }
    }

    // 3. Fixed-point passthrough propagation + single-use Concat/Where branch unification
    //    + AveragePool I/O alignment.
    for _ in 0..4 {
        propagate_passthrough_qparams(g, &mut act_qparams);

        let mut opt_changed = false;
        // 3a. Align AveragePool / GlobalAveragePool output to input qparam when input range covers
        //     output without excessive resolution loss (<= 1.5x).
        for node in &g.node {
            if !matches!(node.op_type(), "AveragePool" | "GlobalAveragePool") {
                continue;
            }
            let (Some(in0), Some(out0)) = (
                node.input.first().filter(|s| !s.is_empty()),
                node.output.first().filter(|s| !s.is_empty()),
            ) else {
                continue;
            };
            if g_outs.contains(out0.as_str()) || locked_tensors.contains(out0.as_str()) {
                continue;
            }
            if let (Some(&in_qp), Some(&out_qp)) =
                (act_qparams.get(in0.as_str()), act_qparams.get(out0.as_str()))
            {
                if in_qp != out_qp
                    && out_qp.0 > 0.0
                    && in_qp.0 >= out_qp.0 * 0.98
                    && in_qp.0 <= out_qp.0 * 1.5
                {
                    act_qparams.insert(out0.clone(), in_qp);
                    opt_changed = true;
                }
            }
        }

        // 3b. Align input branches of `Concat` (all inputs) and `Where` (inputs[1..3])
        //     to the output qparam to avoid redundant requantization and unlock zero-copy Concat.
        for node in &g.node {
            let is_concat = node.op_type() == "Concat";
            let branch_inputs: &[String] = match node.op_type() {
                "Concat" => &node.input[..],
                "Where" if node.input.len() >= 3 => &node.input[1..3],
                _ => continue,
            };
            let Some(out_name) = node.output.first().filter(|s| !s.is_empty()) else {
                continue;
            };
            let Some(&orig_out_qp) = act_qparams.get(out_name.as_str()) else {
                continue;
            };

            let mut out_qp = orig_out_qp;
            if is_concat && !g_outs.contains(out_name.as_str()) {
                let in_qps: Vec<(f32, i8)> = branch_inputs
                    .iter()
                    .filter_map(|s| act_qparams.get(s.as_str()).copied())
                    .filter(|qp| qp.0 > 0.0)
                    .collect();
                if in_qps.len() == branch_inputs.len() && !in_qps.is_empty() {
                    // Rule A: if all branches already share the exact same (scale, zp)
                    // (e.g. SPPF cv1 + MaxPool x3), inherit it losslessly.
                    if in_qps.iter().all(|&qp| qp == in_qps[0]) {
                        out_qp = in_qps[0];
                        if act_qparams.get(out_name.as_str()) != Some(&out_qp) {
                            act_qparams.insert(out_name.clone(), out_qp);
                            opt_changed = true;
                        }
                    } else {
                        // Rule B: when a Concat feeds only Conv/QLinearConv (e.g. C2f/FPN/PAN),
                        // ensure its output range covers all branch ranges if percentile
                        // calibration clipped the wider concat tensor tighter than a branch.
                        let only_conv_consumers = g
                            .node
                            .iter()
                            .filter(|n| n.input.iter().any(|i| i == out_name))
                            .all(|n| n.op_type() == "Conv");
                        let max_in_s = in_qps.iter().map(|qp| qp.0).fold(0.0f32, f32::max);
                        let min_in_s = in_qps.iter().map(|qp| qp.0).fold(f32::INFINITY, f32::min);
                        if only_conv_consumers
                            && out_qp.0 < max_in_s * 0.999
                            && max_in_s <= out_qp.0 * 1.20
                            && max_in_s <= min_in_s * 1.35
                        {
                            let mut u_min = (-128 - out_qp.1 as i32) as f32 * out_qp.0;
                            let mut u_max = (127 - out_qp.1 as i32) as f32 * out_qp.0;
                            for &(s, zp) in &in_qps {
                                u_min = u_min.min((-128 - zp as i32) as f32 * s);
                                u_max = u_max.max((127 - zp as i32) as f32 * s);
                            }
                            let lo = u_min.min(0.0);
                            let hi = u_max.max(0.0);
                            let s = ((hi - lo) / 255.0).max(1e-7);
                            let zp = (-128.0 - lo / s).round().clamp(-128.0, 127.0) as i8;
                            if s <= out_qp.0 * 1.20 {
                                out_qp = (s, zp);
                                if act_qparams.get(out_name.as_str()) != Some(&out_qp) {
                                    act_qparams.insert(out_name.clone(), out_qp);
                                    opt_changed = true;
                                }
                            }
                        }
                    }
                }
            }

            for inp in branch_inputs {
                if inp.is_empty() || g_ins.contains(inp.as_str()) || g_outs.contains(inp.as_str()) {
                    continue;
                }
                let Some(&in_qp) = act_qparams.get(inp.as_str()) else {
                    continue;
                };
                if in_qp == out_qp
                    || in_qp.0 <= 0.0
                    || out_qp.0 < in_qp.0 * 0.98
                    || out_qp.0 > in_qp.0 * 4.0
                {
                    continue;
                }
                // Walk backwards through non-requantizing ops (Resize/MaxPool/etc.)
                // to the requantizing producer (Conv/Relu/Add/etc.).
                // For Split in C2f/C3k2 blocks, allow walking through Split when the scale
                // expansion is modest (<= 1.6x) so the whole Split->Concat run becomes zero-copy.
                let mut chain: Vec<String> = Vec::new();
                let mut cur = inp.as_str();
                let mut ok = true;
                let mut crossed_split = false;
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
                    let is_split = is_concat
                        && pnode.op_type() == "Split"
                        && pnode
                            .output
                            .iter()
                            .filter(|s| !s.is_empty())
                            .all(|sout| branch_inputs.iter().any(|b| b == sout));
                    let is_passthrough = is_qparam_passthrough(pnode.op_type())
                        && !matches!(pnode.op_type(), "Split" | "Slice");
                    let uses = use_cnt.get(cur).copied().unwrap_or(0);
                    if is_split {
                        if out_qp.0 > in_qp.0 * 1.25 {
                            ok = false;
                            break;
                        }
                        crossed_split = true;
                        for sout in &pnode.output {
                            if !sout.is_empty() && !g_outs.contains(sout.as_str()) {
                                chain.push(sout.clone());
                            }
                        }
                        cur = pnode.input.first().map(|s| s.as_str()).unwrap_or("");
                    } else if is_passthrough {
                        if uses != 1 {
                            ok = false;
                            break;
                        }
                        chain.push(cur.to_string());
                        cur = pnode.input.first().map(|s| s.as_str()).unwrap_or("");
                    } else {
                        let allow_multi = is_concat && crossed_split && out_qp.0 <= in_qp.0 * 1.25;
                        if uses == 1 || allow_multi {
                            chain.push(cur.to_string());
                        } else {
                            ok = false;
                        }
                        break;
                    }
                }
                if ok {
                    for tname in chain {
                        if act_qparams.get(&tname) != Some(&out_qp) {
                            act_qparams.insert(tname, out_qp);
                            opt_changed = true;
                        }
                    }
                }
            }
        }
        if !opt_changed {
            break;
        }
    }
    propagate_passthrough_qparams(g, &mut act_qparams);

    // 4. Enforce symmetric quantization (zp = 0) on both operands of dynamic activation x
    // activation MatMul/Einsum nodes (walking back through layout ops) so CNA 1x1 dynamic
    // MatMul has zero input/weight zero-point correction terms.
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
                            "Transpose"
                                | "Reshape"
                                | "Split"
                                | "Slice"
                                | "Gather"
                                | "Flatten"
                                | "Squeeze"
                                | "Unsqueeze"
                                | "Cast"
                        ) {
                            cur = pn.input.first().map(|s| s.as_str()).unwrap_or("");
                            continue;
                        }
                        // Also walk through constant-scalar Mul (e.g. Q * 1/sqrt(d) folded into
                        // MatMul.scale_mul) so the underlying activation feeding DynamicConv1x1
                        // gets symmetric zp = 0.
                        if pn.op_type() == "Mul" && pn.input.len() >= 2 {
                            let a_const = init_map.contains_key(&pn.input[0]);
                            let b_const = init_map.contains_key(&pn.input[1]);
                            if a_const ^ b_const {
                                cur = if a_const { pn.input[1].as_str() } else { pn.input[0].as_str() };
                                continue;
                            }
                        }
                    }
                    break;
                }
            }
        }
    }
    if !sym_roots.is_empty() {
        for tname in sym_roots {
            if let Some(&(rmin, rmax)) = ranges.get(&tname) {
                act_qparams.insert(tname.clone(), calc_sym_i8(rmin, rmax));
                symmetric_tensors.insert(tname);
            }
        }
        propagate_passthrough_qparams(g, &mut act_qparams);
    }

    (act_qparams, symmetric_tensors, locked_tensors)
}

#[cfg(test)]
fn optimize_quant_params(
    g: &proto::GraphProto,
    init_map: &HashMap<String, proto::TensorProto>,
    raw_ranges: &HashMap<String, (f32, f32)>,
) -> HashMap<String, (f32, i8)> {
    optimize_quant_params_with_meta(g, init_map, raw_ranges).0
}

/// Compute symmetric INT8 weight scale for one output channel.
/// When `use_mse` is true (under `--cal-method mse`), searches candidate clip ratios in `[0.20, 1.0]`
/// via coarse-to-fine exact L2 minimization (handles SmoothQuant-migrated outlier weights cleanly).
fn calc_sym_weight_scale(vals: &[f32], use_mse: bool) -> f32 {
    let max_abs = vals.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    if max_abs <= 1e-7 {
        return 1e-7;
    }
    let absmax_sc = (max_abs / 127.0).max(1e-7);
    if !use_mse || vals.len() < 16 {
        return absmax_sc;
    }
    let eval_err = |ratio: f32| -> (f32, f64) {
        let sc = (absmax_sc * ratio).max(1e-7);
        let inv = 1.0 / sc;
        let mut err = 0.0f64;
        for &v in vals {
            let q = (v * inv).round().clamp(-127.0, 127.0);
            let d = (v - q * sc) as f64;
            err += d * d;
        }
        (sc, err)
    };
    let mut best_ratio = 1.0f32;
    let mut best_sc = absmax_sc;
    let mut best_err = f64::INFINITY;
    // Coarse sweep: 1.00 down to 0.20 in 0.04 steps
    for step in 0..=20 {
        let ratio = 1.0 - (step as f32) * 0.04;
        let (sc, err) = eval_err(ratio);
        if err < best_err {
            best_err = err;
            best_sc = sc;
            best_ratio = ratio;
        }
    }
    // Fine sweep: +/- 0.04 around coarse winner in 0.005 steps
    let lo_r = (best_ratio - 0.04).max(0.20);
    let hi_r = (best_ratio + 0.04).min(1.0);
    let mut r = lo_r;
    while r <= hi_r + 1e-5 {
        let (sc, err) = eval_err(r.min(1.0));
        if err < best_err {
            best_err = err;
            best_sc = sc;
        }
        r += 0.005;
    }
    best_sc
}

fn build_qdq_model(
    mut model: proto::ModelProto,
    calib: &mut CalibResult,
    cal_method: CalibMethod,
    ibc: bool,
) -> Result<proto::ModelProto> {
    let use_mse_weights = cal_method == CalibMethod::Mse;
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
    let (act_qparams, sym_set, lock_set) =
        optimize_quant_params_with_meta(g, &init_map, &calib.ranges);
    calib.symmetric_tensors = sym_set;
    calib.locked_tensors = lock_set;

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
                        let c_tp = &init_map[&const_in];
                        let c_arr = extract_f32(c_tp);
                        let c_dims = &c_tp.dims;
                        let is_per_ch = c_arr.len() == c
                            && ((c_dims.len() == 4
                                && c_dims[0] == 1
                                && c_dims[1] == c as i64
                                && c_dims[2] == 1
                                && c_dims[3] == 1)
                                || (c_dims.len() == 3
                                    && c_dims[0] == c as i64
                                    && c_dims[1] == 1
                                    && c_dims[2] == 1));
                        if c_arr.len() == 1 || is_per_ch {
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

        // Quantize weights (per-channel symmetric INT8) and biases (INT32) for
        // Conv / ConvTranspose / Gemm / static-weight 2D MatMul.
        let is_static_2d_matmul = op == "MatMul"
            && node.input.len() == 2
            && init_map
                .get(&node.input[1])
                .map_or(false, |t| t.dims.len() == 2 && t.dims[1] > 1);
        if (matches!(op.as_str(), "Conv" | "ConvTranspose" | "Gemm") || is_static_2d_matmul)
            && node.input.len() >= 2
        {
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
                let ch_axis: usize = if (op == "ConvTranspose" || is_static_2d_matmul) && w_dims.len() >= 2 {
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
                        let sc = calc_sym_weight_scale(slice, use_mse_weights);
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
                    // ConvTranspose `[IC, OC, KH, KW]` or MatMul `[IC, OC]`: quantize along axis 1 (OC)
                    let ic = w_dims[0] as usize;
                    let spatial: usize = w_dims[2..].iter().map(|&d| d as usize).product::<usize>().max(1);
                    let mut max_w_sc = 0.0f32;
                    let mut col_buf = Vec::with_capacity(ic * spatial);
                    for c in 0..oc {
                        col_buf.clear();
                        for i_c in 0..ic {
                            let base = (i_c * oc + c) * spatial;
                            col_buf.extend_from_slice(&w_f32[base..base + spatial]);
                        }
                        let sc = calc_sym_weight_scale(&col_buf, use_mse_weights);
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

                calib.orig_fp32_consts.insert(w_q_name.clone(), w_f32.clone());
                extra_inits.push(make_i8_tensor(w_q_name.clone(), w_dims.clone(), &w_q));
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

                // Analytical Bias Correction (IBC): compensate per-channel output mean drift
                // caused by weight quantization: delta_b[oc] = sum_{ic,kh,kw} (W - W_hat) * E[x_ic] * overlap(kh,kw).
                // Purely local per layer (zero downstream double-counting) and O(weights) fast.
                // Only applied when the input has >= 16 spatial/batch elements so E[x_ic] is a
                // genuine statistical mean (not a single 1x1 vector after GlobalAveragePool).
                let mut ibc_delta = vec![0.0f32; oc];
                let mut has_ibc_delta = false;
                if ibc && matches!(op.as_str(), "Conv" | "Gemm") && ch_axis == 0 {
                    let in_stat_elems = calib
                        .shapes
                        .get(&in_orig)
                        .map(|sh| match sh.len() {
                            4 => sh[0] * sh[2] * sh[3],
                            2 => sh[0],
                            _ => 0,
                        })
                        .unwrap_or(0);
                    if in_stat_elems >= 16 {
                        if let Some(in_mean) = calib.ch_mean.get(&in_orig) {
                            let group = if op == "Conv" {
                                node.attribute
                                    .iter()
                                    .find(|a| a.name() == "group")
                                    .map_or(1usize, |a| a.i().max(1) as usize)
                            } else {
                                1usize
                            };
                            let ic_per_g = w_dims.get(1).copied().unwrap_or(0) as usize;
                            let kh = w_dims.get(2).copied().unwrap_or(1).max(1) as usize;
                            let kw = w_dims.get(3).copied().unwrap_or(1).max(1) as usize;
                            let spatial = kh * kw;
                            let oc_per_g = oc / group.max(1);

                            // Exact per-tap valid (non-zero-padded) fraction for padded 2D Conv.
                            let tap_frac: Vec<f64> = if op == "Conv" && spatial > 1 {
                                let pads = node
                                    .attribute
                                    .iter()
                                    .find(|a| a.name() == "pads")
                                    .map(|a| a.ints.clone())
                                    .unwrap_or_else(|| vec![0, 0, 0, 0]);
                                let strides = node
                                    .attribute
                                    .iter()
                                    .find(|a| a.name() == "strides")
                                    .map(|a| a.ints.clone())
                                    .unwrap_or_else(|| vec![1, 1]);
                                let dilations = node
                                    .attribute
                                    .iter()
                                    .find(|a| a.name() == "dilations")
                                    .map(|a| a.ints.clone())
                                    .unwrap_or_else(|| vec![1, 1]);
                                let (in_h, in_w) = calib
                                    .shapes
                                    .get(&in_orig)
                                    .filter(|s| s.len() == 4)
                                    .map(|s| (s[2] as i64, s[3] as i64))
                                    .unwrap_or((1, 1));
                                let (pt, pl, pb, pr) = if pads.len() == 4 {
                                    (pads[0], pads[1], pads[2], pads[3])
                                } else {
                                    (0, 0, 0, 0)
                                };
                                let (sh, sw) = (
                                    strides.first().copied().unwrap_or(1).max(1),
                                    strides.get(1).copied().unwrap_or(1).max(1),
                                );
                                let (dh, dw) = (
                                    dilations.first().copied().unwrap_or(1).max(1),
                                    dilations.get(1).copied().unwrap_or(1).max(1),
                                );
                                let out_h = ((in_h + pt + pb - dh * (kh as i64 - 1) - 1) / sh + 1).max(1);
                                let out_w = ((in_w + pl + pr - dw * (kw as i64 - 1) - 1) / sw + 1).max(1);
                                let mut fracs = Vec::with_capacity(spatial);
                                for r in 0..kh as i64 {
                                    let valid_y = (0..out_h)
                                        .filter(|&oy| {
                                            let iy = oy * sh - pt + r * dh;
                                            iy >= 0 && iy < in_h
                                        })
                                        .count() as f64
                                        / (out_h as f64);
                                    for c_k in 0..kw as i64 {
                                        let valid_x = (0..out_w)
                                            .filter(|&ox| {
                                                let ix = ox * sw - pl + c_k * dw;
                                                ix >= 0 && ix < in_w
                                            })
                                            .count() as f64
                                            / (out_w as f64);
                                        fracs.push(valid_y * valid_x);
                                    }
                                }
                                fracs
                            } else {
                                vec![1.0; spatial]
                            };

                            if ic_per_g > 0 && oc_per_g > 0 && ic_per_g * group == in_mean.len() {
                                for c in 0..oc {
                                    let g_idx = c / oc_per_g;
                                    let sc = w_scales[c];
                                    let mut corr = 0.0f64;
                                    for i in 0..ic_per_g {
                                        let mu = in_mean[g_idx * ic_per_g + i] as f64;
                                        let base = (c * ic_per_g + i) * spatial;
                                        for k in 0..spatial {
                                            let w_orig = w_f32[base + k] as f64;
                                            let w_dq = (w_q[base + k] as f64) * (sc as f64);
                                            corr += (w_orig - w_dq) * mu * tap_frac[k];
                                        }
                                    }
                                    if corr.is_finite() {
                                        ibc_delta[c] = corr as f32;
                                        if corr.abs() > 1e-6 {
                                            has_ibc_delta = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if ibc && op == "ConvTranspose" && ch_axis == 1 && w_dims.len() == 4 {
                    let in_stat_elems = calib
                        .shapes
                        .get(&in_orig)
                        .map(|sh| if sh.len() == 4 { sh[0] * sh[2] * sh[3] } else { 0 })
                        .unwrap_or(0);
                    if in_stat_elems >= 16 {
                        if let Some(in_mean) = calib.ch_mean.get(&in_orig) {
                            let group = node
                                .attribute
                                .iter()
                                .find(|a| a.name() == "group")
                                .map_or(1usize, |a| a.i().max(1) as usize);
                            let ic_tot = w_dims[0] as usize;
                            let oc_per_g = w_dims[1] as usize;
                            let kh = w_dims[2].max(1) as usize;
                            let kw = w_dims[3].max(1) as usize;
                            let spatial = kh * kw;
                            let strides = node
                                .attribute
                                .iter()
                                .find(|a| a.name() == "strides")
                                .map(|a| a.ints.clone())
                                .unwrap_or_else(|| vec![1, 1]);
                            let sh = strides.first().copied().unwrap_or(1).max(1) as f64;
                            let sw = strides.get(1).copied().unwrap_or(1).max(1) as f64;
                            let inv_stride_area = 1.0 / (sh * sw);
                            if group == 1 && oc_per_g == oc && ic_tot == in_mean.len() {
                                for c in 0..oc {
                                    let sc = w_scales[c];
                                    let mut corr = 0.0f64;
                                    for i in 0..ic_tot {
                                        let mu = in_mean[i] as f64;
                                        let base = (i * oc + c) * spatial;
                                        for k in 0..spatial {
                                            let w_orig = w_f32[base + k] as f64;
                                            let w_dq = (w_q[base + k] as f64) * (sc as f64);
                                            corr += (w_orig - w_dq) * mu * inv_stride_area;
                                        }
                                    }
                                    if corr.is_finite() {
                                        ibc_delta[c] = corr as f32;
                                        if corr.abs() > 1e-6 {
                                            has_ibc_delta = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if ibc && op == "Gemm" && ch_axis == 1 && w_dims.len() == 2 {
                    let in_stat_elems = calib
                        .shapes
                        .get(&in_orig)
                        .map(|sh| if sh.len() == 2 { sh[0] } else { 0 })
                        .unwrap_or(0);
                    if in_stat_elems >= 16 {
                        if let Some(in_mean) = calib.ch_mean.get(&in_orig) {
                            let ic_tot = w_dims[0] as usize;
                            if ic_tot == in_mean.len() && w_dims[1] as usize == oc {
                                for c in 0..oc {
                                    let sc = w_scales[c];
                                    let mut corr = 0.0f64;
                                    for i in 0..ic_tot {
                                        let mu = in_mean[i] as f64;
                                        let idx = i * oc + c;
                                        let w_orig = w_f32[idx] as f64;
                                        let w_dq = (w_q[idx] as f64) * (sc as f64);
                                        corr += (w_orig - w_dq) * mu;
                                    }
                                    if corr.is_finite() {
                                        ibc_delta[c] = corr as f32;
                                        if corr.abs() > 1e-6 {
                                            has_ibc_delta = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Quantize bias to INT32 if present (or synthesize one when IBC has non-zero correction)
                let existing_bias_f32 = if node.input.len() >= 3 {
                    init_map.get(&node.input[2]).map(|b_tp| {
                        let mut bf = extract_f32(b_tp);
                        if bf.len() == 1 && oc > 1 {
                            bf = vec![bf[0]; oc];
                        }
                        bf
                    })
                } else {
                    None
                };
                if let Some(mut b_f32) = existing_bias_f32.or_else(|| {
                    if has_ibc_delta {
                        Some(vec![0.0f32; oc])
                    } else {
                        None
                    }
                }) {
                    let b_name = if node.input.len() >= 3 && !node.input[2].is_empty() {
                        node.input[2].clone()
                    } else {
                        format!("{w_name}_ibc_b")
                    };
                    let orig_b_f32 = b_f32.clone();
                    if has_ibc_delta && b_f32.len() == oc {
                        // NNCF FastBiasCorrection safety guard (`nncf_fast_bias_corr.py:195-223`):
                        // reject the bias update if the maximum relative shift on a non-zero bias
                        // exceeds `threshold = 2.0`, preventing outlier-driven bias corruption.
                        const IBC_REL_SHIFT_THRESHOLD: f32 = 2.0;
                        let all_nonzero = orig_b_f32.iter().all(|&b| b.abs() > 1e-6);
                        let rel_shift_ok = if all_nonzero {
                            let max_rel = orig_b_f32
                                .iter()
                                .zip(ibc_delta.iter())
                                .map(|(&b, &d)| (d / b).abs())
                                .fold(0.0f32, f32::max);
                            max_rel < IBC_REL_SHIFT_THRESHOLD
                        } else {
                            true
                        };
                        if rel_shift_ok {
                            for c in 0..oc {
                                b_f32[c] += ibc_delta[c];
                            }
                        }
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

                    calib.orig_fp32_consts.insert(b_q_name.clone(), orig_b_f32);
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
                    if node.input.len() >= 3 {
                        node.input[2] = b_dq_name;
                    } else {
                        node.input.push(b_dq_name);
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

    // Upgrade opset to >= 13 for emitted QDQ nodes (QuantizeLinear/DequantizeLinear axis attr),
    // and migrate any opset <= 12 `Unsqueeze`/`Squeeze` `axes` attribute to input[1] so the
    // emitted QDQ ONNX stays 100% valid opset-13 for ORT / tract-onnx evaluation.
    let mut upgraded_axes_idx = 0usize;
    for node in &mut g.node {
        if matches!(node.op_type(), "Unsqueeze" | "Squeeze") && node.input.len() == 1 {
            if let Some(pos) = node.attribute.iter().position(|a| a.name() == "axes") {
                let axes = node.attribute.remove(pos).ints;
                let ax_name = format!("__opset13_axes_{upgraded_axes_idx}");
                upgraded_axes_idx += 1;
                g.initializer.push(proto::TensorProto {
                    dims: vec![axes.len() as i64],
                    data_type: Some(7), // INT64
                    name: Some(ax_name.clone()),
                    int64_data: axes,
                    ..Default::default()
                });
                node.input.push(ax_name);
            }
        }
    }
    for op in &mut model.opset_import {
        let dom = op.domain();
        if (dom.is_empty() || dom == "ai.onnx") && op.version() < 13 {
            op.version = Some(13);
        }
    }
    // Keep any local FunctionProto bodies synced with the upgraded opset (>= 13).
    let default_opset = model
        .opset_import
        .iter()
        .find(|op| op.domain().is_empty() || op.domain() == "ai.onnx")
        .map(|op| op.version())
        .filter(|&v| v >= 13)
        .unwrap_or(13);
    for func in &mut model.functions {
        let mut has_default = false;
        for op in &mut func.opset_import {
            let dom = op.domain();
            if dom.is_empty() || dom == "ai.onnx" {
                has_default = true;
                if op.version() < default_opset {
                    op.version = Some(default_opset);
                }
            }
        }
        if !has_default {
            func.opset_import.push(proto::OperatorSetIdProto {
                domain: Some(String::new()),
                version: Some(default_opset),
            });
        }
        let mut const_nodes: Vec<proto::NodeProto> = Vec::new();
        let mut fn_axes_idx = 0usize;
        for node in &mut func.node {
            if matches!(node.op_type(), "Unsqueeze" | "Squeeze") && node.input.len() == 1 {
                if let Some(pos) = node.attribute.iter().position(|a| a.name() == "axes") {
                    let axes = node.attribute.remove(pos).ints;
                    let ax_name = format!("__fn_opset13_axes_{fn_axes_idx}");
                    fn_axes_idx += 1;
                    const_nodes.push(proto::NodeProto {
                        op_type: Some("Constant".to_string()),
                        output: vec![ax_name.clone()],
                        attribute: vec![proto::AttributeProto {
                            name: Some("value".to_string()),
                            t: Some(proto::TensorProto {
                                dims: vec![axes.len() as i64],
                                data_type: Some(7), // INT64
                                int64_data: axes,
                                ..Default::default()
                            }),
                            r#type: Some(4), // TENSOR
                            ..Default::default()
                        }],
                        ..Default::default()
                    });
                    node.input.push(ax_name);
                }
            }
        }
        if !const_nodes.is_empty() {
            const_nodes.append(&mut func.node);
            func.node = const_nodes;
        }
    }

    Ok(model)
}

#[derive(Debug, Clone)]
pub struct LayerQuantDiag {
    pub tensor_name: String,
    pub op_type: String,
    pub cos: f64,
    /// Isolated single-tensor activation quantization cosine on FP32 golden (`single` mode).
    pub self_cos: f64,
    pub euc_dist: f64,
    pub sqnr_db: f64,
    pub mae: f64,
    pub obs_range: (f32, f32),
    pub cal_range: (f32, f32),
    pub ch_outlier_ratio: f32,
    pub is_graph_output: bool,
}

fn eval_model_taps(
    model_proto: &proto::ModelProto,
    in_shape: &[usize],
    sample0: &[f32],
    target_names: &HashSet<String>,
) -> Result<HashMap<String, Vec<f32>>> {
    let bytes = model_proto.encode_to_vec();
    let mut inf_model = tract_onnx::onnx()
        .model_for_read(&mut Cursor::new(&bytes))
        .context("tract-onnx failed to parse model for diagnostic")?;
    let g = model_proto.graph.as_ref().unwrap();
    let mut input_specs: Vec<(String, Vec<usize>, i32)> = Vec::with_capacity(g.input.len());
    for (idx, vi) in g.input.iter().enumerate() {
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
        if idx == 0 {
            dims = in_shape.to_vec();
        }
        let dt = match elem_type {
            7 => DatumType::I64,
            6 => DatumType::I32,
            9 => DatumType::Bool,
            _ => DatumType::F32,
        };
        let fact = InferenceFact::dt_shape(dt, dims.clone());
        if idx < inf_model.inputs.len() {
            inf_model.set_input_fact(idx, fact)?;
        }
        input_specs.push((vi.name().to_string(), dims, elem_type));
    }

    let mut typed = inf_model
        .into_typed()
        .context("tract-onnx failed type inference for diagnostic")?;
    let mut tap_names = Vec::new();
    let mut tap_outlets = Vec::new();
    let mut seen = HashSet::new();
    for node in typed.nodes() {
        for slot in 0..node.outputs.len() {
            let outlet = OutletId::new(node.id, slot);
            if typed.outlet_fact(outlet).map_or(true, |f| f.datum_type != f32::datum_type()) {
                continue;
            }
            let label = typed
                .outlet_label(outlet)
                .map(str::to_string)
                .unwrap_or_else(|| node.name.clone());
            if target_names.contains(&label) && seen.insert(label.clone()) {
                tap_names.push(label);
                tap_outlets.push(outlet);
            }
        }
    }
    typed.select_output_outlets(&tap_outlets)?;
    let runnable = typed.into_runnable()?;

    let mut tvs: TVec<TValue> = tvec!();
    for (idx, (name, dims, et)) in input_specs.iter().enumerate() {
        let numel: usize = dims.iter().product::<usize>().max(1);
        if idx == 0 && *et == 1 {
            tvs.push(Tensor::from_shape(dims, sample0)?.into());
        } else {
            let mut state: u64 = 0x9e37_79b9_7f4a_7c15u64
                .wrapping_add((idx as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9))
                .wrapping_add(0x94d0_49bb_1331_11eb);
            let mut next_u64 = || -> u64 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                state
            };
            match *et {
                7 => tvs.push(Tensor::from_shape(dims, &(0..numel).map(|_| (next_u64() % 16) as i64).collect::<Vec<_>>())?.into()),
                6 => tvs.push(Tensor::from_shape(dims, &(0..numel).map(|_| (next_u64() % 16) as i32).collect::<Vec<_>>())?.into()),
                9 => tvs.push(Tensor::from_shape(dims, &vec![false; numel])?.into()),
                _ => {
                    let data: Vec<f32> = if name.to_ascii_lowercase().contains("mask") {
                        vec![0.0; numel]
                    } else {
                        (0..numel).map(|_| ((next_u64() & 0xffff) as f32 / 32767.5) - 1.0).collect()
                    };
                    tvs.push(Tensor::from_shape(dims, &data)?.into());
                }
            }
        }
    }
    let outs = runnable.run(tvs)?;
    let mut map = HashMap::with_capacity(tap_names.len());
    for (name, tv) in tap_names.into_iter().zip(outs.into_iter()) {
        if let Ok(view) = tv.to_plain_array_view::<f32>() {
            map.insert(name, view.iter().copied().collect());
        }
    }
    Ok(map)
}

/// Offline per-layer FP32 vs QDQ sensitivity diagnostic using `tract-onnx`.
/// When `dump_taps` is provided, writes `<sanitized_name>.fp32.f32` and `<sanitized_name>.qdq.f32`
/// so `npu-verify run --compare-ops <dir>` can perform 3-way (`FP32 vs QDQ vs RV1126B NPU`) analysis.
pub fn diagnose_quant_sensitivity(
    fp32_model: &proto::ModelProto,
    qdq_model: &proto::ModelProto,
    calib: &CalibResult,
    in_shape: &[usize],
    sample0: &[f32],
    dump_taps: Option<&Path>,
) -> Result<Vec<LayerQuantDiag>> {
    let fg = fp32_model.graph.as_ref().ok_or_else(|| anyhow!("No FP32 graph"))?;
    let g_outs: HashSet<&str> = fg.output.iter().map(|v| v.name()).collect();
    let mut prod_op: HashMap<&str, &str> = HashMap::new();
    let mut fp_targets: HashSet<String> = HashSet::new();
    let mut qdq_targets: HashSet<String> = HashSet::new();
    for n in &fg.node {
        for o in &n.output {
            if !o.is_empty() {
                prod_op.insert(o.as_str(), n.op_type());
                fp_targets.insert(o.clone());
                qdq_targets.insert(o.clone());
                qdq_targets.insert(format!("{o}_DequantizeLinear_Output"));
            }
        }
    }

    let fp_vals = eval_model_taps(fp32_model, in_shape, sample0, &fp_targets)?;
    let qdq_vals = eval_model_taps(qdq_model, in_shape, sample0, &qdq_targets)?;

    if let Some(dir) = dump_taps {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("Failed to create tap dir {}", dir.display()))?;
    }
    let sanitize = |s: &str| -> String {
        s.chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                    c
                } else {
                    '_'
                }
            })
            .collect()
    };
    let write_f32 = |p: &Path, vals: &[f32]| -> Result<()> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(p, bytes).with_context(|| format!("write {}", p.display()))
    };

    let mut diags = Vec::new();
    for n in &fg.node {
        for o in &n.output {
            let Some(fv) = fp_vals.get(o.as_str()) else { continue };
            let qv_opt = qdq_vals
                .get(&format!("{o}_DequantizeLinear_Output"))
                .or_else(|| qdq_vals.get(o.as_str()));
            let Some(qv) = qv_opt else { continue };
            if fv.len() != qv.len() || fv.is_empty() {
                continue;
            }
            if let Some(dir) = dump_taps {
                let san = sanitize(o);
                let _ = write_f32(&dir.join(format!("{san}.fp32.f32")), fv);
                let _ = write_f32(&dir.join(format!("{san}.qdq.f32")), qv);
            }
            let (mut dot, mut nf, mut nq, mut sq_err, mut abs_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in fv.iter().zip(qv.iter()) {
                let (af, bf) = (a as f64, b as f64);
                dot += af * bf;
                nf += af * af;
                nq += bf * bf;
                let d = af - bf;
                sq_err += d * d;
                abs_err += d.abs();
            }
            let cos = if nf > 1e-18 && nq > 1e-18 {
                dot / (nf.sqrt() * nq.sqrt())
            } else if sq_err < 1e-12 {
                1.0
            } else {
                0.0
            };
            // Isolated single-layer activation quantization cosine on FP32 golden tensor (`single` mode).
            let cal_range = calib.ranges.get(o.as_str()).copied().unwrap_or((0.0, 0.0));
            let self_cos = if cal_range.1 > cal_range.0 {
                let (sc, zp) = if calib.symmetric_tensors.contains(o.as_str()) {
                    calc_sym_i8(cal_range.0, cal_range.1)
                } else {
                    calc_asym_i8(cal_range.0, cal_range.1)
                };
                let (scf, zpf) = (sc as f64, zp as f64);
                let inv = 1.0 / scf.max(1e-12);
                let (mut sdot, mut snq) = (0.0f64, 0.0f64);
                for &a in fv {
                    let af = a as f64;
                    let q = (af * inv + zpf).round().clamp(-128.0, 127.0);
                    let dq = (q - zpf) * scf;
                    sdot += af * dq;
                    snq += dq * dq;
                }
                if nf > 1e-18 && snq > 1e-18 {
                    sdot / (nf.sqrt() * snq.sqrt())
                } else {
                    1.0
                }
            } else {
                1.0
            };
            let euc_dist = if nf > 1e-18 {
                (sq_err / nf).sqrt()
            } else {
                sq_err.sqrt()
            };
            let sqnr_db = if sq_err > 1e-18 && nf > 1e-18 {
                10.0 * (nf / sq_err).log10()
            } else {
                99.9
            };
            let mae = abs_err / (fv.len() as f64);
            let ch_outlier_ratio = calib
                .ch_abs_max
                .get(o.as_str())
                .map(|v| {
                    let mut s: Vec<f32> = v.iter().copied().filter(|&x| x > 1e-7).collect();
                    if s.len() < 2 {
                        return 1.0;
                    }
                    s.sort_by(|a, b| a.total_cmp(b));
                    let med = s[s.len() / 2].max(1e-7);
                    s[s.len() - 1] / med
                })
                .unwrap_or(1.0);
            diags.push(LayerQuantDiag {
                tensor_name: o.clone(),
                op_type: prod_op.get(o.as_str()).copied().unwrap_or("?").to_string(),
                cos,
                self_cos,
                euc_dist,
                sqnr_db,
                mae,
                obs_range: calib.observed_ranges.get(o.as_str()).copied().unwrap_or((0.0, 0.0)),
                cal_range,
                ch_outlier_ratio,
                is_graph_output: g_outs.contains(o.as_str()),
            });
        }
    }
    Ok(diags)
}

/// Intel OpenVINO NNCF isolated `FastBiasCorrection` (`nncf_fast_bias_corr.py:152-223`):
/// Evaluates clean FP32 layer inputs `x_fp`, computes the exact isolated per-channel input
/// quantization mean drift `dx_mean[i] = E[x_fp - QDQ(x_fp)]_i`, and propagates it through
/// each layer's quantized weights `delta_b[c] = sum_i W_q[c, i] * dx_mean[i]`.
/// Combined with the weight-rounding term already applied in `build_qdq_model`, the total
/// bias shift equals the exact isolated single-layer error `E[W_fp * x_fp - W_q * QDQ(x_fp)]`
/// with zero cross-layer double-counting, guarded by NNCF's `threshold = 2.0` magnitude check.
fn apply_empirical_fast_bias_correction(
    fp32_model: &proto::ModelProto,
    qdq_model: &mut proto::ModelProto,
    calib: &CalibResult,
    in_shape: &[usize],
    samples: &[Vec<f32>],
) -> Result<usize> {
    let Some(sample_count) = Some(samples.len().min(4)).filter(|&n| n > 0) else {
        return Ok(0);
    };
    let g = qdq_model
        .graph
        .as_ref()
        .ok_or_else(|| anyhow!("No QDQ graph"))?;

    // Map DequantizeLinear output -> (quantized_init_or_tensor, scale_init, zp_init)
    let mut dq_map: HashMap<String, (String, String, Option<String>)> = HashMap::new();
    for n in &g.node {
        if n.op_type() == "DequantizeLinear" && n.input.len() >= 2 && !n.output.is_empty() {
            dq_map.insert(
                n.output[0].clone(),
                (n.input[0].clone(), n.input[1].clone(), n.input.get(2).cloned()),
            );
        }
    }
    // Map QuantizeLinear output -> raw FP32 input name
    let mut q_in_map: HashMap<String, String> = HashMap::new();
    for n in &g.node {
        if n.op_type() == "QuantizeLinear" && !n.input.is_empty() && !n.output.is_empty() {
            q_in_map.insert(n.output[0].clone(), n.input[0].clone());
        }
    }

    let init_map: HashMap<String, &proto::TensorProto> = g
        .initializer
        .iter()
        .map(|t| (t.name().to_string(), t))
        .collect();

    struct BiasSite {
        op_type: String,
        in_fp_name: String,
        in_scale: f32,
        in_zp: i8,
        in_shape: Vec<usize>,
        out_name: String,
        w_q_name: String,
        w_sc_name: String,
        b_q_name: String,
        b_sc_name: String,
        group: usize,
        oc: usize,
    }
    let mut sites: Vec<BiasSite> = Vec::new();
    let mut in_targets: HashSet<String> = HashSet::new();

    for n in &g.node {
        if !matches!(n.op_type(), "Conv" | "Gemm") || n.input.len() < 3 {
            continue;
        }
        let Some(out_name) = n.output.first().filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some((x_q_name, x_sc_name, x_zp_name)) = dq_map.get(&n.input[0]) else {
            continue;
        };
        let Some(in_fp_name) = q_in_map.get(x_q_name) else {
            continue;
        };
        let Some((w_q_name, w_sc_name, _)) = dq_map.get(&n.input[1]) else {
            continue;
        };
        let Some((b_q_name, b_sc_name, _)) = dq_map.get(&n.input[2]) else {
            continue;
        };
        let Some(in_sh) = calib.shapes.get(in_fp_name.as_str()) else {
            continue;
        };
        let stat_elems = match in_sh.len() {
            4 => in_sh[0] * in_sh[2] * in_sh[3],
            2 => in_sh[0],
            3 => in_sh[0] * in_sh[1],
            _ => 0,
        };
        if stat_elems < 16 {
            continue;
        }
        let Some(x_sc_tp) = init_map.get(x_sc_name.as_str()) else {
            continue;
        };
        let in_scale = extract_f32(x_sc_tp).first().copied().unwrap_or(0.0);
        if in_scale <= 1e-12 {
            continue;
        }
        let in_zp = x_zp_name
            .as_deref()
            .and_then(|z| init_map.get(z))
            .map(|tp| {
                if !tp.raw_data().is_empty() {
                    tp.raw_data()[0] as i8
                } else {
                    tp.int32_data.first().copied().unwrap_or(0) as i8
                }
            })
            .unwrap_or(0);
        let Some(w_tp) = init_map.get(w_q_name.as_str()) else {
            continue;
        };
        let oc = w_tp.dims.first().copied().unwrap_or(0) as usize;
        if oc == 0 {
            continue;
        }
        let group = n
            .attribute
            .iter()
            .find(|a| a.name() == "group")
            .map_or(1usize, |a| a.i().max(1) as usize);

        in_targets.insert(in_fp_name.clone());
        sites.push(BiasSite {
            op_type: n.op_type().to_string(),
            in_fp_name: in_fp_name.clone(),
            in_scale,
            in_zp,
            in_shape: in_sh.clone(),
            out_name: out_name.clone(),
            w_q_name: w_q_name.clone(),
            w_sc_name: w_sc_name.clone(),
            b_q_name: b_q_name.clone(),
            b_sc_name: b_sc_name.clone(),
            group,
            oc,
        });
    }
    if sites.is_empty() {
        return Ok(0);
    }

    // Collect clean FP32 inputs once and compute isolated `E[x_fp - QDQ(x_fp)]` per channel.
    let mut dx_sum: HashMap<(String, u32, i8), Vec<f64>> = HashMap::new();
    let mut dx_cnt: HashMap<(String, u32, i8), u64> = HashMap::new();
    for s in &samples[..sample_count] {
        let fp_vals = eval_model_taps(fp32_model, in_shape, s, &in_targets)?;
        let mut seen_key: HashSet<(String, u32, i8)> = HashSet::new();
        for site in &sites {
            let key = (site.in_fp_name.clone(), site.in_scale.to_bits(), site.in_zp);
            if !seen_key.insert(key.clone()) {
                continue;
            }
            let Some(v) = fp_vals.get(&site.in_fp_name) else {
                continue;
            };
            let inv_sc = 1.0 / (site.in_scale as f64);
            let sc = site.in_scale as f64;
            let zp = site.in_zp as f64;
            if site.in_shape.len() == 4 {
                let (n_b, c, hw) = (
                    site.in_shape[0],
                    site.in_shape[1],
                    site.in_shape[2] * site.in_shape[3],
                );
                if v.len() == n_b * c * hw {
                    let acc = dx_sum.entry(key.clone()).or_insert_with(|| vec![0.0f64; c]);
                    for b in 0..n_b {
                        for ch in 0..c {
                            let base = (b * c + ch) * hw;
                            let mut sm = 0.0f64;
                            for &x in &v[base..base + hw] {
                                if x.is_finite() {
                                    let xf = x as f64;
                                    let q = (xf * inv_sc + zp).round().clamp(-128.0, 127.0);
                                    let dq = (q - zp) * sc;
                                    sm += xf - dq;
                                }
                            }
                            acc[ch] += sm;
                        }
                    }
                    *dx_cnt.entry(key).or_insert(0) += (n_b * hw) as u64;
                }
            } else if site.in_shape.len() == 2 || site.in_shape.len() == 3 {
                let c = *site.in_shape.last().unwrap();
                let rows = v.len() / c.max(1);
                if c > 0 && rows * c == v.len() {
                    let acc = dx_sum.entry(key.clone()).or_insert_with(|| vec![0.0f64; c]);
                    for r in 0..rows {
                        let row = &v[r * c..(r + 1) * c];
                        for ch in 0..c {
                            if row[ch].is_finite() {
                                let xf = row[ch] as f64;
                                let q = (xf * inv_sc + zp).round().clamp(-128.0, 127.0);
                                let dq = (q - zp) * sc;
                                acc[ch] += xf - dq;
                            }
                        }
                    }
                    *dx_cnt.entry(key).or_insert(0) += rows as u64;
                }
            }
        }
    }

    // Apply isolated activation-quantization bias correction in-place to INT32 `b_quantized`.
    let g_mut = qdq_model.graph.as_mut().unwrap();
    let scale_map: HashMap<String, Vec<f32>> = g_mut
        .initializer
        .iter()
        .map(|t| (t.name().to_string(), extract_f32(t)))
        .collect();
    let mut init_idx: HashMap<String, usize> = HashMap::new();
    for (idx, t) in g_mut.initializer.iter().enumerate() {
        init_idx.insert(t.name().to_string(), idx);
    }

    const NNCF_FBC_THRESHOLD: f32 = 2.0;
    let mut updated_count = 0usize;
    for site in &sites {
        let key = (site.in_fp_name.clone(), site.in_scale.to_bits(), site.in_zp);
        let (Some(dxs), Some(&dxc)) = (dx_sum.get(&key), dx_cnt.get(&key)) else {
            continue;
        };
        if dxc == 0 {
            continue;
        }
        let (Some(&wi), Some(w_scales), Some(&bi), Some(b_scales)) = (
            init_idx.get(&site.w_q_name),
            scale_map.get(&site.w_sc_name),
            init_idx.get(&site.b_q_name),
            scale_map.get(&site.b_sc_name),
        ) else {
            continue;
        };
        let w_raw = g_mut.initializer[wi].raw_data().to_vec();
        let w_dims = g_mut.initializer[wi].dims.clone();
        if g_mut.initializer[wi].data_type() != 3 || w_raw.is_empty() {
            continue;
        }
        let b_tp = &mut g_mut.initializer[bi];
        if b_tp.data_type() != 6 || b_tp.raw_data().len() != site.oc * 4 {
            continue;
        }
        let (ic_per_g, oc_per_g, spatial) = if site.op_type == "Conv" && w_dims.len() == 4 {
            (
                w_dims[1] as usize,
                site.oc / site.group.max(1),
                (w_dims[2].max(1) * w_dims[3].max(1)) as usize,
            )
        } else if site.op_type == "Gemm" && w_dims.len() == 2 {
            (w_dims[1] as usize, site.oc, 1usize)
        } else {
            continue;
        };
        if ic_per_g == 0 || oc_per_g == 0 || ic_per_g * site.group != dxs.len() {
            continue;
        }
        if w_raw.len() != site.oc * ic_per_g * spatial {
            continue;
        }

        let mut b_q: Vec<i32> = b_tp
            .raw_data()
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let mut b_cur = vec![0.0f32; site.oc];
        let mut delta = vec![0.0f32; site.oc];
        let mut max_abs_delta = 0.0f32;
        let inv_cnt = 1.0 / (dxc as f64);
        for c in 0..site.oc {
            let bs = b_scales.get(c).copied().unwrap_or(b_scales[0]).max(1e-12);
            b_cur[c] = (b_q[c] as f32) * bs;
            let ws = w_scales.get(c).copied().unwrap_or(w_scales[0]) as f64;
            let g_idx = c / oc_per_g;
            let mut acc = 0.0f64;
            for i in 0..ic_per_g {
                let dx_m = dxs[g_idx * ic_per_g + i] * inv_cnt;
                let base = (c * ic_per_g + i) * spatial;
                let mut w_sum = 0.0f64;
                for k in 0..spatial {
                    w_sum += (w_raw[base + k] as i8 as f64) * ws;
                }
                acc += w_sum * dx_m;
            }
            if acc.is_finite() {
                delta[c] = acc as f32;
                max_abs_delta = max_abs_delta.max(delta[c].abs());
            }
        }
        if max_abs_delta < 1e-5 {
            continue;
        }
        if let Some(&(rmin, rmax)) = calib.ranges.get(&site.out_name) {
            let span = (rmax - rmin).abs();
            if span > 1e-5 && max_abs_delta > 0.25 * span {
                continue;
            }
        }
        let all_nonzero = b_cur.iter().all(|&b| b.abs() > 1e-6);
        if all_nonzero {
            let max_rel = b_cur
                .iter()
                .zip(delta.iter())
                .map(|(&b, &d)| (d / b).abs())
                .fold(0.0f32, f32::max);
            if max_rel >= NNCF_FBC_THRESHOLD {
                continue;
            }
        }
        let mut raw = Vec::with_capacity(site.oc * 4);
        for c in 0..site.oc {
            let bs = b_scales.get(c).copied().unwrap_or(b_scales[0]).max(1e-12);
            b_q[c] = (((b_cur[c] + delta[c]) as f64) / (bs as f64)).round() as i32;
            raw.extend_from_slice(&b_q[c].to_le_bytes());
        }
        b_tp.raw_data = Some(raw);
        updated_count += 1;
    }

    Ok(updated_count)
}

/// Intel OpenVINO NNCF `Ranker._sequential_calculation_ranking_score` (`nncf_ranker.py:201-220`):
/// Reverts each of the top suspect FP16-eligible layers back to floating-point one by one
/// in a cloned QDQ model (bypassing its output Q/DQ pair and restoring its FP32 weights),
/// measures exact end-to-end graph output cosine recovery vs FP32 golden, and updates
/// `calib.layer_sensitivity` so `MixedPrecisionPass` prioritizes layers with the highest
/// verified end-to-end impact.
fn nncf_perturbation_rank_candidates(
    fp32_model: &proto::ModelProto,
    qdq_model: &proto::ModelProto,
    diags: &[LayerQuantDiag],
    calib: &mut CalibResult,
    in_shape: &[usize],
    sample0: &[f32],
) -> Result<()> {
    let fg = fp32_model.graph.as_ref().ok_or_else(|| anyhow!("No FP32 graph"))?;
    let graph_out_names: Vec<String> = fg
        .output
        .iter()
        .map(|v| v.name().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if graph_out_names.is_empty() {
        return Ok(());
    }

    // Compute baseline end-to-end min cosine from `diags`; skip if already near-lossless (>= 0.995).
    let baseline_min_cos = diags
        .iter()
        .filter(|d| d.is_graph_output)
        .map(|d| d.cos)
        .fold(1.0f64, f64::min);
    if baseline_min_cos >= 0.995 {
        return Ok(());
    }

    // Select top 12 suspect FP16-eligible candidates by initial local sensitivity.
    let mut cands: Vec<(f64, &LayerQuantDiag)> = diags
        .iter()
        .filter(|d| matches!(d.op_type.as_str(), "Conv" | "Gemm" | "MatMul" | "Add" | "Mul"))
        .filter(|d| d.self_cos < 0.996 || d.cos < 0.96)
        .map(|d| {
            let score = ((1.0 - d.self_cos).max(0.0) * 4.0 + (1.0 - d.cos).max(0.0))
                * (1.0 + d.euc_dist.min(10.0));
            (score, d)
        })
        .collect();
    if cands.is_empty() {
        return Ok(());
    }
    cands.sort_by(|a, b| b.0.total_cmp(&a.0));
    cands.truncate(12);

    // Evaluate golden FP32 final graph outputs once.
    let mut fp_targets: HashSet<String> = HashSet::new();
    let mut q_targets: HashSet<String> = HashSet::new();
    for name in &graph_out_names {
        fp_targets.insert(name.clone());
        q_targets.insert(name.clone());
        q_targets.insert(format!("{name}_DequantizeLinear_Output"));
    }
    let fp_outs = eval_model_taps(fp32_model, in_shape, sample0, &fp_targets)?;

    let eval_e2e_min_cos = |m: &proto::ModelProto| -> Result<f64> {
        let q_outs = eval_model_taps(m, in_shape, sample0, &q_targets)?;
        let mut min_c = 1.0f64;
        for name in &graph_out_names {
            let Some(fv) = fp_outs.get(name.as_str()) else { continue };
            let qv_opt = q_outs
                .get(&format!("{name}_DequantizeLinear_Output"))
                .or_else(|| q_outs.get(name.as_str()));
            let Some(qv) = qv_opt else { continue };
            if fv.len() != qv.len() || fv.is_empty() {
                continue;
            }
            let (mut dot, mut nf, mut nq) = (0.0f64, 0.0f64, 0.0f64);
            for (&a, &b) in fv.iter().zip(qv.iter()) {
                let (af, bf) = (a as f64, b as f64);
                dot += af * bf;
                nf += af * af;
                nq += bf * bf;
            }
            let c = if nf > 1e-18 && nq > 1e-18 {
                dot / (nf.sqrt() * nq.sqrt())
            } else {
                1.0
            };
            if c < min_c {
                min_c = c;
            }
        }
        Ok(min_c)
    };

    let base_cos = eval_e2e_min_cos(qdq_model)?;
    let mut ranked_gains: Vec<(String, f64)> = Vec::with_capacity(cands.len());

    for &(_, cand) in &cands {
        let mut mod_m = qdq_model.clone();
        let Some(mg) = mod_m.graph.as_mut() else { continue };

        // 1. Bypass output Q/DQ pair for `cand.tensor_name`: redirect consumers of
        //    `<out>_DequantizeLinear_Output` back to raw `<out>`.
        let dq_out = format!("{}_DequantizeLinear_Output", cand.tensor_name);
        let mut touched = false;
        for n in &mut mg.node {
            for inp in &mut n.input {
                if *inp == dq_out {
                    *inp = cand.tensor_name.clone();
                    touched = true;
                }
            }
        }

        // 2. Restore original FP32 weight for this node if its weight input came from a DQ node.
        let mut weight_dq_to_q: HashMap<String, String> = HashMap::new();
        for n in &mg.node {
            if n.op_type() == "DequantizeLinear" && !n.input.is_empty() && !n.output.is_empty() {
                weight_dq_to_q.insert(n.output[0].clone(), n.input[0].clone());
            }
        }
        let mut restored_weight: Option<(String, Vec<i64>, Vec<f32>)> = None;
        for n in &mut mg.node {
            if n.output.first().map(String::as_str) == Some(cand.tensor_name.as_str())
                && n.input.len() >= 2
            {
                if let Some(wq_name) = weight_dq_to_q.get(&n.input[1]) {
                    if let Some(orig_f32) = calib.orig_fp32_consts.get(wq_name) {
                        if let Some(wq_tp) = mg.initializer.iter().find(|t| t.name() == wq_name) {
                            let fp_name = format!("{wq_name}_rank_fp32");
                            restored_weight =
                                Some((fp_name.clone(), wq_tp.dims.clone(), orig_f32.clone()));
                            n.input[1] = fp_name;
                            touched = true;
                        }
                    }
                }
            }
        }
        if let Some((fp_name, dims, vals)) = restored_weight {
            mg.initializer.push(make_f32_tensor(fp_name, dims, &vals));
        }
        if !touched {
            continue;
        }

        if let Ok(rev_cos) = eval_e2e_min_cos(&mod_m) {
            let gain = rev_cos - base_cos;
            ranked_gains.push((cand.tensor_name.clone(), gain));
            if let Some(entry) = calib.layer_sensitivity.get_mut(&cand.tensor_name) {
                if gain > 0.0005 {
                    entry.1 = entry.1.min((1.0 - gain) as f32);
                    entry.2 = entry.2.max((gain * 200.0) as f32);
                } else if gain <= 0.0 {
                    entry.2 *= 0.25;
                }
            }
        }
    }

    if !ranked_gains.is_empty() {
        ranked_gains.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let Some((top_name, top_gain)) = ranked_gains.first() {
            eprintln!(
                "[ranker] NNCF perturbation ranked {} candidates (base_e2e_cos={:.4}; top='{}' gain={:+.4})",
                ranked_gains.len(),
                base_cos,
                top_name,
                top_gain
            );
        }
    }

    Ok(())
}

pub fn write_quant_diag_json(path: &Path, diags: &[LayerQuantDiag]) -> Result<()> {
    // Preserve the diagnostic report's six-decimal metrics and three-decimal ratios.
    let metric = |x: f64| (x * 1e6).round_ties_even() / 1e6;
    let ratio = |x: f64| (x * 1e3).round_ties_even() / 1e3;
    let range = |(lo, hi): (f32, f32)| [metric(lo.into()), metric(hi.into())];
    let rows: Vec<_> = diags.iter().map(|d| {
        serde_json::json!({
            "tensor": d.tensor_name,
            "op": d.op_type,
            "cos": metric(d.cos),
            "self_cos": metric(d.self_cos),
            "euc_dist": metric(d.euc_dist),
            "sqnr_db": ratio(d.sqnr_db),
            "mae": metric(d.mae),
            "obs_range": range(d.obs_range),
            "cal_range": range(d.cal_range),
            "ch_outlier_ratio": ratio(d.ch_outlier_ratio.into()),
            "is_output": d.is_graph_output,
        })
    }).collect();
    std::fs::write(path, serde_json::to_vec_pretty(&rows)?)
        .with_context(|| format!("write diag JSON {}", path.display()))
}

pub fn print_quant_diag_report(diags: &[LayerQuantDiag]) {
    eprintln!("\n=== Offline Quantization Sensitivity Report ({} layers) ===", diags.len());
    let mut worst: Vec<&LayerQuantDiag> = diags.iter().collect();
    worst.sort_by(|a, b| a.cos.total_cmp(&b.cos));
    eprintln!(
        "{:<14} {:>8} {:>8} {:>8} {:>8} {:>9} {:>21} {:>7}  {}",
        "Op", "Cos", "SelfCos", "EucDist", "SQNR(dB)", "MAE", "ObsRange", "ChOutl", "Tensor"
    );
    for d in worst.iter().take(15) {
        let ovf = if d.obs_range.0.abs().max(d.obs_range.1.abs()) > 65_504.0 {
            " [FP16_OVF]"
        } else {
            ""
        };
        let out_tag = if d.is_graph_output { " [OUT]" } else { "" };
        eprintln!(
            "{:<14} {:>8.5} {:>8.5} {:>8.4} {:>8.2} {:>9.5} [{:>8.2}, {:>8.2}] {:>6.1}x  {}{}{}",
            d.op_type,
            d.cos,
            d.self_cos,
            d.euc_dist,
            d.sqnr_db,
            d.mae,
            d.obs_range.0,
            d.obs_range.1,
            d.ch_outlier_ratio,
            d.tensor_name,
            out_tag,
            ovf
        );
    }
    eprintln!("--- Graph Outputs ---");
    for d in diags.iter().filter(|d| d.is_graph_output) {
        eprintln!(
            "  OUT {:<12} cos={:.6}  euc={:.4}  sqnr={:.2}dB  mae={:.6}  obs=[{:.3}, {:.3}]  {}",
            d.op_type, d.cos, d.euc_dist, d.sqnr_db, d.mae, d.obs_range.0, d.obs_range.1, d.tensor_name
        );
    }
    eprintln!("=============================================================\n");
}

/// Static PTQ quantization entry point: takes a float ONNX `ModelProto`,
/// calibrates via `tract-onnx`, and returns a standard QDQ `ModelProto` plus `CalibResult`
/// (optionally saving the QDQ ONNX to disk and/or running per-layer sensitivity diagnostics).
pub fn quantize_float_onnx(
    model: proto::ModelProto,
    cal_npy: Option<&Path>,
    cal_method: CalibMethod,
    in_shape: &[usize],
    override_shape: Option<&[usize]>,
    save_qdq: Option<&Path>,
    diag_quant: bool,
    equalize: bool,
    ibc: bool,
) -> Result<(proto::ModelProto, CalibResult)> {
    quantize_float_onnx_with_diag(
        model,
        cal_npy,
        cal_method,
        in_shape,
        override_shape,
        save_qdq,
        diag_quant,
        None,
        None,
        equalize,
        ibc,
        None,
        false,
    )
}

pub fn quantize_float_onnx_with_diag(
    mut model: proto::ModelProto,
    cal_npy: Option<&Path>,
    cal_method: CalibMethod,
    in_shape: &[usize],
    override_shape: Option<&[usize]>,
    save_qdq: Option<&Path>,
    diag_quant: bool,
    diag_out: Option<&Path>,
    dump_taps: Option<&Path>,
    equalize: bool,
    ibc: bool,
    input_norm: Option<([f32; 3], [f32; 3])>,
    rgb2bgr: bool,
) -> Result<(proto::ModelProto, CalibResult)> {
    prepare_static_onnx(&mut model, override_shape)?;
    let cal_samples =
        load_multi_input_calibration_samples(cal_npy, &model, in_shape, input_norm, rgb2bgr)?;
    let samples: Vec<Vec<f32>> = cal_samples
        .iter()
        .filter_map(|row| match row.first() {
            Some(CalInputTensor::F32(v)) => Some(v.clone()),
            _ => None,
        })
        .collect();
    let mut calib = calibrate_with_tract(&model, in_shape, &cal_samples, cal_method)?;
    if equalize {
        let (cle_n, sq_n) = crate::frontend::equalize::equalize_float_model(
            &mut model,
            Some(&calib.ch_abs_max),
            Some(&calib.ch_min),
        );
        if cle_n > 0 || sq_n > 0 {
            eprintln!(
                "[equalize] applied CLE ({cle_n} updates) + SmoothQuant ({sq_n} sites); re-calibrating..."
            );
            calib = calibrate_with_tract(&model, in_shape, &cal_samples, cal_method)?;
        }
    }
    // Pin IN[0] quantization range to exact full [0..255] normalized range when `--mean`/`--std`
    // is active so hardware `CNA_CVT` maps every uint8 pixel cleanly into INT8 [-128, 127].
    if let Some((mean, std)) = input_norm {
        if let Some(in_name) = model
            .graph
            .as_ref()
            .and_then(|g| g.input.first())
            .and_then(|vi| vi.name.clone())
        {
            let x_min = (0..3)
                .map(|c| (0.0 - mean[c]) / std[c].max(1e-12))
                .fold(f32::INFINITY, f32::min);
            let x_max = (0..3)
                .map(|c| (255.0 - mean[c]) / std[c].max(1e-12))
                .fold(f32::NEG_INFINITY, f32::max);
            calib.ranges.insert(in_name.clone(), (x_min, x_max));
            calib.observed_ranges.insert(in_name.clone(), (x_min, x_max));
            calib.locked_tensors.insert(in_name);
        }
    }
    let run_diag = diag_quant || diag_out.is_some() || dump_taps.is_some();
    let fp32_ref = if run_diag || ibc { Some(model.clone()) } else { None };
    let mut qdq_model = build_qdq_model(model, &mut calib, cal_method, ibc)?;
    if ibc {
        if let Some(fp32_m) = &fp32_ref {
            match apply_empirical_fast_bias_correction(
                fp32_m,
                &mut qdq_model,
                &calib,
                in_shape,
                &samples,
            ) {
                Ok(updated) if updated > 0 => {
                    eprintln!("[ibc] NNCF isolated FastBiasCorrection refined {updated} quantized biases");
                }
                Ok(_) => {}
                Err(e) => eprintln!("[ibc] warning: isolated FastBiasCorrection skipped: {e:#}"),
            }
        }
    }

    if run_diag {
        if let (Some(fp32_m), Some(s0)) = (&fp32_ref, samples.first()) {
            match diagnose_quant_sensitivity(fp32_m, &qdq_model, &calib, in_shape, s0, dump_taps) {
                Ok(diags) => {
                    for d in &diags {
                        calib
                            .layer_sensitivity
                            .insert(d.tensor_name.clone(), (d.cos as f32, d.self_cos as f32, d.euc_dist as f32));
                    }
                    // NNCF AccuracyControl Ranker (`nncf_ranker.py:201-220`):
                    // When baseline end-to-end graph output accuracy has room to improve (< 0.995),
                    // perturb the top suspect FP16-eligible layers one by one back to FP32 and rank
                    // them by true end-to-end output cosine recovery.
                    if let Err(e) = nncf_perturbation_rank_candidates(
                        fp32_m,
                        &qdq_model,
                        &diags,
                        &mut calib,
                        in_shape,
                        s0,
                    ) {
                        eprintln!("[ranker] warning: perturbation ranking skipped: {e:#}");
                    }
                    if diag_quant {
                        print_quant_diag_report(&diags);
                    }
                    if let Some(jp) = diag_out {
                        write_quant_diag_json(jp, &diags)?;
                        eprintln!("[diag-quant] wrote JSON report to {}", jp.display());
                    }
                    if let Some(dir) = dump_taps {
                        eprintln!("[diag-quant] dumped {} FP32/QDQ layer taps to {}", diags.len(), dir.display());
                    }
                }
                Err(e) => eprintln!("[diag-quant] warning: diagnostic failed: {e:#}"),
            }
        }
    }

    if let Some(p) = save_qdq {
        let export_model = prepare_qdq_export_model(&qdq_model);
        let encoded = export_model.encode_to_vec();
        std::fs::write(p, encoded)
            .with_context(|| format!("Failed to save QDQ ONNX to {}", p.display()))?;
    }
    Ok((qdq_model, calib))
}

/// Bind compiler-fused macro-op nodes to their local `FunctionProto` definitions under
/// `LOCAL_FUNC_DOMAIN` (`"rknpu2c"`) for external `--save-qdq` ONNX export, keeping the
/// internal `qdq_model` untouched (`domain = ""`) for `tract-onnx` / compiler passes.
fn prepare_qdq_export_model(qdq_model: &proto::ModelProto) -> proto::ModelProto {
    let local_dom = crate::ir::onnx::LOCAL_FUNC_DOMAIN;
    let has_local_funcs = qdq_model
        .functions
        .iter()
        .any(|f| f.domain() == local_dom);
    if !has_local_funcs {
        return qdq_model.clone();
    }

    let mut export = qdq_model.clone();
    let func_sigs: Vec<(String, usize, usize)> = export
        .functions
        .iter()
        .filter(|f| f.domain() == local_dom)
        .map(|f| (f.name().to_string(), f.input.len(), f.output.len()))
        .collect();

    let mut used_funcs: HashSet<String> = HashSet::new();
    if let Some(g) = export.graph.as_mut() {
        for node in &mut g.node {
            if !node.domain().is_empty() {
                continue;
            }
            let ot = node.op_type().to_string();
            let n_in = node.input.len();
            let n_out = node.output.len();
            let alt = format!("{ot}_{n_in}");
            let matched = func_sigs
                .iter()
                .find(|(name, fi, fo)| *name == ot && *fi == n_in && *fo == n_out)
                .or_else(|| {
                    func_sigs
                        .iter()
                        .find(|(name, fi, fo)| *name == alt && *fi == n_in && *fo == n_out)
                });
            if let Some((fname, _, _)) = matched {
                node.domain = Some(local_dom.to_string());
                node.op_type = Some(fname.clone());
                used_funcs.insert(fname.clone());
            }
        }
    }

    export
        .functions
        .retain(|f| f.domain() != local_dom || used_funcs.contains(f.name()));

    if !used_funcs.is_empty() {
        if !export
            .opset_import
            .iter()
            .any(|op| op.domain() == local_dom)
        {
            export.opset_import.push(proto::OperatorSetIdProto {
                domain: Some(local_dom.to_string()),
                version: Some(1),
            });
        }
        if export.ir_version.unwrap_or(0) < 8 {
            export.ir_version = Some(8);
        }
    }

    export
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

    #[test]
    fn mse_with_tails_preserves_sparse_high_energy_peaks_and_clips_low_energy_outliers() {
        let build_hists = |min_v: f32, max_v: f32, zlo: f32, zhi: f32, samples: &[(f32, u64)]| {
            let mut coarse = vec![0u64; HIST_BINS];
            let mut zoom = vec![0u64; HIST_BINS];
            let mut total = 0u64;
            let mut lt = 0u64;
            let mut rt = 0u64;
            let c_inv = (HIST_BINS as f32) / (max_v - min_v);
            let z_inv = (HIST_BINS as f32) / (zhi - zlo);
            for &(v, cnt) in samples {
                let cb = (((v - min_v) * c_inv) as usize).min(HIST_BINS - 1);
                coarse[cb] += cnt;
                total += cnt;
                if v < zlo {
                    lt += cnt;
                } else if v > zhi {
                    rt += cnt;
                } else {
                    let zb = (((v - zlo) * z_inv) as usize).min(HIST_BINS - 1);
                    zoom[zb] += cnt;
                }
            }
            (coarse, total, zoom, lt, rt)
        };

        // Case 1: Sparse high-energy right tail (100k body in [-2, 0] + 20 peaks at +10.0,
        // zoomed onto [-2.3, +0.3]). Dropping tails clips rmax to ~0.0; exact tail L2 accounting
        // must push rmax out to the zoom boundary (+0.3) instead of over-clipping the body.
        let mut peak_samples = Vec::new();
        for k in 0..200 {
            let v = -2.0 + (k as f32) * (2.0 / 200.0);
            peak_samples.push((v, 500));
        }
        peak_samples.push((10.0, 20));
        let (c_hist, _total, z_hist, lt, rt) = build_hists(-2.0, 10.0, -2.3, 0.3, &peak_samples);
        assert_eq!(lt, 0);
        assert_eq!(rt, 20);
        let in_cnt: u64 = z_hist.iter().sum();
        let (_, rmax_no_tail) = compute_mse_range(-2.3, 0.3, &z_hist, in_cnt);
        let (rmin_p, rmax_p) =
            compute_mse_range_with_tails(-2.0, 10.0, &c_hist, -2.3, 0.3, &z_hist, lt, rt);
        assert!(
            rmax_no_tail < 0.10 && rmax_p > 0.25 && rmax_p > rmax_no_tail + 0.15 && rmin_p <= -1.9,
            "MSE with tails must widen toward high-energy tail (no_tail={rmax_no_tail}, with_tails=[{rmin_p}, {rmax_p}])"
        );

        // Case 2: Extreme Whisper-like attention-sink outlier (500k body in [-5, 5] + 1 outlier at -434.0,
        // zoomed onto [-6.5, +6.5]). Exact tail L2 stays bounded inside the zoom window instead of
        // stretching the scale 40x to -434.0, preserving body resolution.
        let mut whisper_samples = Vec::new();
        for k in 0..200 {
            let v = -5.0 + (k as f32) * (10.0 / 200.0);
            whisper_samples.push((v, 2_500));
        }
        whisper_samples.push((-434.0, 1));
        let (c_hist2, _total2, z_hist2, lt2, rt2) =
            build_hists(-434.0, 5.0, -6.5, 6.5, &whisper_samples);
        assert_eq!(lt2, 1);
        assert_eq!(rt2, 0);
        let (rmin_w, rmax_w) =
            compute_mse_range_with_tails(-434.0, 5.0, &c_hist2, -6.5, 6.5, &z_hist2, lt2, rt2);
        assert!(
            rmin_w >= -6.6 && rmin_w <= -6.0 && rmax_w <= 6.6,
            "MSE with tails must keep extreme sink outlier bounded to zoom window, got [{rmin_w}, {rmax_w}]"
        );

        // Case 3: Low-energy outlier (10M body in [-1, 1] + 1 outlier at +20.0) clips tightly.
        let mut outlier_samples = Vec::new();
        for k in 0..200 {
            let v = -1.0 + (k as f32) * (2.0 / 200.0);
            outlier_samples.push((v, 50_000));
        }
        outlier_samples.push((20.0, 1));
        let (c_hist3, _total3, z_hist3, lt3, rt3) =
            build_hists(-1.0, 20.0, -1.3, 1.3, &outlier_samples);
        let (rmin_o, rmax_o) =
            compute_mse_range_with_tails(-1.0, 20.0, &c_hist3, -1.3, 1.3, &z_hist3, lt3, rt3);
        assert!(
            rmin_o >= -1.4 && rmax_o < 2.0,
            "MSE with tails must clip extreme low-energy outlier tightly, got [{rmin_o}, {rmax_o}]"
        );
    }

    #[test]
    fn quant_optimizer_tightens_bounds_and_aligns_concat_and_matmul() {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 4, 4, 4], 1));
        g.output.push(make_value_info("y".into(), &[1, 8, 4, 4], 1));

        // Relu (with noisy negative calibrated min) -> Resize -> Concat
        g.node.push(proto::NodeProto {
            input: vec!["x".into()],
            output: vec!["r0".into()],
            op_type: Some("Relu".into()),
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            input: vec!["r0".into()],
            output: vec!["r0_up".into()],
            op_type: Some("Resize".into()),
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            input: vec!["x".into()],
            output: vec!["s0".into()],
            op_type: Some("Softmax".into()),
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            input: vec!["r0_up".into(), "s0".into()],
            output: vec!["y".into()],
            op_type: Some("Concat".into()),
            ..Default::default()
        });
        // Dynamic MatMul branch: q_t = Transpose(q) -> MatMul(q_t, k)
        g.node.push(proto::NodeProto {
            input: vec!["q".into()],
            output: vec!["q_t".into()],
            op_type: Some("Transpose".into()),
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            input: vec!["q_t".into(), "k".into()],
            output: vec!["mm_out".into()],
            op_type: Some("MatMul".into()),
            ..Default::default()
        });

        let mut ranges = HashMap::new();
        ranges.insert("x".into(), (-2.0, 2.0));
        ranges.insert("r0".into(), (-0.5, 2.0)); // Relu should tighten lo to 0.0 -> scale ~2/255
        ranges.insert("r0_up".into(), (-0.5, 2.0));
        ranges.insert("s0".into(), (-0.1, 1.3)); // Softmax should tighten to [0, 1]
        ranges.insert("y".into(), (0.0, 3.0)); // Concat output scale = 3/255 (within 4x of r0 & s0)
        ranges.insert("q".into(), (-1.0, 3.0));
        ranges.insert("q_t".into(), (-1.0, 3.0));
        ranges.insert("k".into(), (-2.0, 0.5));
        ranges.insert("mm_out".into(), (-4.0, 4.0));

        let init_map = HashMap::new();
        let qparams = optimize_quant_params(&g, &init_map, &ranges);

        // Concat branch r0 -> r0_up and s0 unified to y's (scale, zp)
        assert_eq!(qparams["r0"], qparams["y"]);
        assert_eq!(qparams["r0_up"], qparams["y"]);
        assert_eq!(qparams["s0"], qparams["y"]);
        assert_eq!(qparams["y"].1, -128); // [0.0, 3.0] -> zp == -128

        // Dynamic MatMul operands forced symmetric (zp == 0)
        assert_eq!(qparams["q"].1, 0);
        assert_eq!(qparams["q_t"], qparams["q"]);
        assert_eq!(qparams["k"].1, 0);
    }

    #[test]
    fn analytical_ibc_eliminates_weight_rounding_drift() {
        // 1x1 Conv with 1 output channel, 2 input channels, weight = [1.0, 0.004] (0.004 rounds to 0
        // under INT8 scale 1/127), input channel means = [0.0, 100.0].
        // Weight rounding error on ch 1 is +0.004 * 100.0 = +0.4 -> IBC should add +0.4 to bias!
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 2, 4, 4], 1));
        g.output.push(make_value_info("y".into(), &[1, 1, 4, 4], 1));
        g.initializer
            .push(make_f32_tensor("w".into(), vec![1, 2, 1, 1], &[1.0, 0.003]));
        g.initializer.push(make_f32_tensor("b".into(), vec![1], &[0.0]));
        g.node.push(proto::NodeProto {
            op_type: Some("Conv".into()),
            input: vec!["x".into(), "w".into(), "b".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        let model = proto::ModelProto {
            graph: Some(g),
            ..Default::default()
        };
        let mut calib = CalibResult {
            ranges: HashMap::from([("x".into(), (-1.0, 100.0)), ("y".into(), (-1.0, 100.0))]),
            observed_ranges: HashMap::from([("x".into(), (-1.0, 100.0)), ("y".into(), (-1.0, 100.0))]),
            ch_abs_max: HashMap::new(),
            ch_min: HashMap::new(),
            ch_mean: HashMap::from([("x".into(), vec![0.0, 100.0])]),
            ln_var_max: HashMap::new(),
            shapes: HashMap::from([("x".into(), vec![1, 2, 4, 4]), ("y".into(), vec![1, 1, 4, 4])]),
            symmetric_tensors: HashSet::new(),
            locked_tensors: HashSet::new(),
            layer_sensitivity: HashMap::new(),
            orig_fp32_consts: HashMap::new(),
        };
        let qdq = build_qdq_model(model, &mut calib, CalibMethod::Kl, true).unwrap();
        let qg = qdq.graph.as_ref().unwrap();
        let bq = qg.initializer.iter().find(|t| t.name() == "b_quantized").unwrap();
        let bsc = qg.initializer.iter().find(|t| t.name() == "b_scale").unwrap();
        let b_q_val = i32::from_le_bytes(bq.raw_data()[..4].try_into().unwrap());
        let b_sc_val = extract_f32(bsc)[0];
        let b_deq = (b_q_val as f32) * b_sc_val;
        assert!(
            (b_deq - 0.3).abs() < 0.02,
            "Analytical IBC expected ~0.3 bias correction, got {b_deq}"
        );
    }

    #[test]
    fn multi_image_u8_npy_and_txt_list_calibration() {
        let dir = std::env::temp_dir().join(format!("rknpu2c_cal_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let write_u8_hwc_npy = |path: &Path, pix: &[u8]| {
            let hdr_str = "{'descr': '|u1', 'fortran_order': False, 'shape': (2, 2, 3), }";
            let pad_len = (16 - ((10 + hdr_str.len() + 1) % 16)) % 16;
            let mut hdr = hdr_str.as_bytes().to_vec();
            hdr.extend(std::iter::repeat(b' ').take(pad_len));
            hdr.push(b'\n');
            let mut buf = Vec::new();
            buf.extend_from_slice(b"\x93NUMPY\x01\x00");
            buf.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
            buf.extend_from_slice(&hdr);
            buf.extend_from_slice(pix);
            std::fs::write(path, &buf).unwrap();
        };

        // 2x2x3 HWC pixels: ch0=0, ch1=127, ch2=255
        let p0 = [0u8, 127, 255, 0, 127, 255, 0, 127, 255, 0, 127, 255];
        let p1 = [255u8, 0, 127, 255, 0, 127, 255, 0, 127, 255, 0, 127];
        write_u8_hwc_npy(&dir.join("a.npy"), &p0);
        write_u8_hwc_npy(&dir.join("b.npy"), &p1);
        std::fs::write(dir.join("list.txt"), "# comment\na.npy\nb.npy\n").unwrap();

        let norm = Some(([127.5, 127.5, 127.5], [127.5, 127.5, 127.5]));
        let samples = load_calibration_samples(Some(&dir.join("list.txt")), &[1, 3, 2, 2], norm, false).unwrap();

        // Also verify direct PNG image decoding + --rgb2bgr channel swap
        let img = image::RgbImage::from_fn(2, 2, |_, _| image::Rgb([10, 127, 240]));
        let png_path = dir.join("c.png");
        img.save(&png_path).unwrap();
        let png_bgr = load_calibration_samples(Some(&png_path), &[1, 3, 2, 2], norm, true).unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(samples.len(), 2);
        assert_eq!(samples[0].len(), 12);
        // NCHW layout: ch0=[0..4] (-1.0), ch1=[4..8] (~0.0), ch2=[8..12] (+1.0)
        assert!((samples[0][0] - (-1.0)).abs() < 1e-4);
        assert!((samples[0][4] - (-0.5 / 127.5)).abs() < 1e-4);
        assert!((samples[0][8] - 1.0).abs() < 1e-4);
        assert!((samples[1][0] - 1.0).abs() < 1e-4);

        // PNG RGB=[10,127,240] -> rgb2bgr=true -> BGR=[240,127,10]
        assert_eq!(png_bgr.len(), 1);
        assert!((png_bgr[0][0] - ((240.0 - 127.5) / 127.5)).abs() < 1e-4);
        assert!((png_bgr[0][4] - ((127.0 - 127.5) / 127.5)).abs() < 1e-4);
        assert!((png_bgr[0][8] - ((10.0 - 127.5) / 127.5)).abs() < 1e-4);
    }

    #[test]
    fn quant_optimizer_prevents_zero_range_relu_scale_collapse() {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("x".into(), &[1, 16, 4, 4], 1));
        g.output.push(make_value_info("y".into(), &[1, 16, 4, 4], 1));
        g.node.push(proto::NodeProto {
            op_type: Some("Relu".into()),
            name: Some("relu0".into()),
            input: vec!["x".into()],
            output: vec!["y".into()],
            ..Default::default()
        });
        let init_map = HashMap::new();
        let ranges = HashMap::from([
            ("x".into(), (-5.0f32, -1.0f32)),
            ("y".into(), (0.0f32, 0.0f32)),
        ]);
        let qparams = optimize_quant_params(&g, &init_map, &ranges);
        let (y_scale, y_zp) = qparams["y"];
        assert!(
            y_scale > 1e-3,
            "zero-range Relu scale collapsed to {y_scale}; expected well-conditioned scale"
        );
        assert_eq!(y_zp, -128, "Relu output zero point should represent exact 0.0 at -128");
    }

    #[test]
    fn quant_optimizer_enforces_symmetric_zp_through_gather_and_scalar_mul_into_matmul() {
        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("qkv".into(), &[1, 7, 192], 1));
        g.output.push(make_value_info("scores".into(), &[1, 4, 7, 7], 1));
        let sc_t = make_f32_tensor("inv_sqrt_d".into(), vec![], &[0.25]);
        let idx0 = proto::TensorProto {
            name: Some("idx0".into()),
            dims: vec![],
            data_type: Some(7),
            int64_data: vec![0],
            ..Default::default()
        };
        let idx1 = proto::TensorProto {
            name: Some("idx1".into()),
            dims: vec![],
            data_type: Some(7),
            int64_data: vec![1],
            ..Default::default()
        };
        let init_map = HashMap::from([
            ("inv_sqrt_d".to_string(), sc_t.clone()),
            ("idx0".to_string(), idx0.clone()),
            ("idx1".to_string(), idx1.clone()),
        ]);
        g.initializer.extend([sc_t, idx0, idx1]);
        g.node.push(proto::NodeProto {
            op_type: Some("Gather".into()),
            name: Some("g_q".into()),
            input: vec!["qkv".into(), "idx0".into()],
            output: vec!["q".into()],
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            op_type: Some("Gather".into()),
            name: Some("g_k".into()),
            input: vec!["qkv".into(), "idx1".into()],
            output: vec!["k".into()],
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            op_type: Some("Mul".into()),
            name: Some("q_scale".into()),
            input: vec!["q".into(), "inv_sqrt_d".into()],
            output: vec!["q_sc".into()],
            ..Default::default()
        });
        g.node.push(proto::NodeProto {
            op_type: Some("MatMul".into()),
            name: Some("mm_qk".into()),
            input: vec!["q_sc".into(), "k".into()],
            output: vec!["scores".into()],
            ..Default::default()
        });
        // Asymmetric activation range on qkv so asymmetric zp would be non-zero (-43).
        let ranges = HashMap::from([
            ("qkv".into(), (-1.0f32, 2.0f32)),
            ("q".into(), (-1.0f32, 2.0f32)),
            ("k".into(), (-1.0f32, 2.0f32)),
            ("q_sc".into(), (-0.25f32, 0.5f32)),
            ("scores".into(), (-1.0f32, 1.0f32)),
        ]);
        let (qparams, sym_set, _) = optimize_quant_params_with_meta(&g, &init_map, &ranges);
        assert_eq!(qparams["qkv"].1, 0, "qkv feeding Gather->MatMul must have symmetric zp=0");
        assert_eq!(qparams["q"].1, 0, "q feeding Mul->MatMul must have symmetric zp=0");
        assert_eq!(qparams["k"].1, 0, "k feeding MatMul must have symmetric zp=0");
        assert!(sym_set.contains("qkv"));
    }

    #[test]
    fn multi_input_txt_list_calibration_loads_all_inputs() {
        let dir = std::env::temp_dir().join(format!(
            "rknpu2c_multi_cal_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let write_npy = |path: &Path, descr: &str, shape: &str, payload: &[u8]| {
            let mut hdr = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape}, }}");
            while (10 + hdr.len() + 1) % 64 != 0 {
                hdr.push(' ');
            }
            hdr.push('\n');
            let mut out = Vec::new();
            out.extend_from_slice(b"\x93NUMPY\x01\x00");
            out.extend_from_slice(&(hdr.len() as u16).to_le_bytes());
            out.extend_from_slice(hdr.as_bytes());
            out.extend_from_slice(payload);
            std::fs::write(path, out).unwrap();
        };

        let mut f32_bytes = Vec::new();
        for v in [1.5f32, -2.5, 3.0, 4.0] {
            f32_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut i64_bytes = Vec::new();
        for v in [7i64, 11] {
            i64_bytes.extend_from_slice(&v.to_le_bytes());
        }
        write_npy(&dir.join("in0.npy"), "<f4", "(1, 4)", &f32_bytes);
        write_npy(&dir.join("in1.npy"), "<i8", "(1, 2)", &i64_bytes);
        std::fs::write(dir.join("cal.txt"), "in0.npy in1.npy\n").unwrap();

        let mut g = proto::GraphProto::default();
        g.input.push(make_value_info("a".into(), &[1, 4], 1));
        g.input.push(make_value_info("b".into(), &[1, 2], 7));
        let model = proto::ModelProto {
            graph: Some(g),
            ..Default::default()
        };

        let samples = load_multi_input_calibration_samples(
            Some(&dir.join("cal.txt")),
            &model,
            &[1, 4],
            None,
            false,
        )
        .unwrap();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].len(), 2);
        match &samples[0][0] {
            CalInputTensor::F32(v) => assert_eq!(v, &[1.5f32, -2.5, 3.0, 4.0]),
            other => panic!("expected F32 for input 0, got {other:?}"),
        }
        match &samples[0][1] {
            CalInputTensor::I64(v) => assert_eq!(v, &[7i64, 11]),
            other => panic!("expected I64 for input 1, got {other:?}"),
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
