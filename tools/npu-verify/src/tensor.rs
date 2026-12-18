// SPDX-License-Identifier: AGPL-3.0-only
#![cfg_attr(not(target_os = "linux"), allow(dead_code))]
//! Tensor layout packing/unpacking (NCHW f32 <-> NPU native) and numerical metrics.

use anyhow::{bail, Result};
use half::f16;
use serde::Serialize;

use crate::model::{TensorDataType, TensorFormat};

/// Lightweight descriptor decoupled from Linux-only `TensorBinding` so layout
/// conversion and unit tests work on all host platforms.
#[derive(Clone, Debug)]
pub struct TensorSpec {
    pub data_type: TensorDataType,
    pub format: TensorFormat,
    pub physical_shape: Vec<u32>,
    pub logical_shape: Vec<u32>,
    pub scale: f32,
    pub zero_point: i32,
    pub byte_size: usize,
}

impl TensorSpec {
    pub fn logical_elems(&self) -> usize {
        self.logical_shape.iter().map(|&d| d as usize).product()
    }
}

fn quant_i8(v: f32, scale: f32, zp: i32) -> i8 {
    ((v / scale).round() as i32 + zp).clamp(-128, 127) as i8
}

fn quant_u8(v: f32, scale: f32, zp: i32) -> u8 {
    ((v / scale).round() as i32 + zp).clamp(0, 255) as u8
}

fn dequant_i8(q: i8, scale: f32, zp: i32) -> f32 {
    ((q as i32) - zp) as f32 * scale
}

fn dequant_u8(q: u8, scale: f32, zp: i32) -> f32 {
    ((q as i32) - zp) as f32 * scale
}

/// Extract `(n, c, h, w)` from a 4D NCHW logical shape (or 2D `[n, c]` -> `(n, c, 1, 1)`).
fn logical_nchw(shape: &[u32]) -> Result<(usize, usize, usize, usize)> {
    match shape {
        [n, c, h, w] => Ok((*n as usize, *c as usize, *h as usize, *w as usize)),
        [n, c, w] => Ok((*n as usize, *c as usize, 1, *w as usize)),
        [n, c] => Ok((*n as usize, *c as usize, 1, 1)),
        [c] => Ok((1, *c as usize, 1, 1)),
        _ => bail!("unsupported logical tensor shape {shape:?}"),
    }
}

/// Pack flat NCHW `f32` values into the NPU native byte buffer described by `spec`.
pub fn pack_nchw_f32_to_native(src: &[f32], spec: &TensorSpec, dst: &mut [u8]) -> Result<()> {
    if dst.len() < spec.byte_size {
        bail!("dst buffer {} < byte_size {}", dst.len(), spec.byte_size);
    }
    let (n, c, h, w) = logical_nchw(&spec.logical_shape)?;
    let expected = n * c * h * w;
    if src.len() != expected {
        bail!(
            "input f32 length {} != logical shape {:?} ({expected})",
            src.len(),
            spec.logical_shape
        );
    }
    dst[..spec.byte_size].fill(0);

    let elem_bytes = match spec.data_type {
        TensorDataType::Int8 | TensorDataType::Uint8 => 1usize,
        TensorDataType::Float16 => 2usize,
        TensorDataType::Float32 => 4usize,
        other => bail!("unsupported input data type {other:?}"),
    };

    let write_elem = |dst: &mut [u8], idx: usize, val: f32| {
        let off = idx * elem_bytes;
        match spec.data_type {
            TensorDataType::Int8 => dst[off] = quant_i8(val, spec.scale, spec.zero_point) as u8,
            TensorDataType::Uint8 => dst[off] = quant_u8(val, spec.scale, spec.zero_point),
            TensorDataType::Float16 => {
                let bits = f16::from_f32(val).to_le_bytes();
                dst[off..off + 2].copy_from_slice(&bits);
            }
            TensorDataType::Float32 => {
                dst[off..off + 4].copy_from_slice(&val.to_le_bytes());
            }
            _ => unreachable!(),
        }
    };

    match spec.format {
        TensorFormat::Nc1hwc2 => {
            if spec.physical_shape.len() != 5 {
                bail!("Nc1hwc2 expects 5D physical_shape, got {:?}", spec.physical_shape);
            }
            let c1 = spec.physical_shape[1] as usize;
            let ph = spec.physical_shape[2] as usize;
            let pw = spec.physical_shape[3] as usize;
            let c2 = spec.physical_shape[4] as usize;
            for bi in 0..n {
                for ch in 0..c {
                    let g = ch / c2;
                    let r = ch % c2;
                    for y in 0..h {
                        for x in 0..w {
                            let src_idx = ((bi * c + ch) * h + y) * w + x;
                            let dst_idx = (((bi * c1 + g) * ph + y) * pw + x) * c2 + r;
                            write_elem(dst, dst_idx, src[src_idx]);
                        }
                    }
                }
            }
        }
        TensorFormat::Nhwc => {
            // Supports both 4D [N, H, W, C] and 5D [N, 1, H, W, C] (tight 3ch RGB).
            let c_stride = *spec.physical_shape.last().unwrap_or(&(c as u32)) as usize;
            for bi in 0..n {
                for y in 0..h {
                    for x in 0..w {
                        for ch in 0..c {
                            let src_idx = ((bi * c + ch) * h + y) * w + x;
                            let dst_idx = ((bi * h + y) * w + x) * c_stride + ch;
                            write_elem(dst, dst_idx, src[src_idx]);
                        }
                    }
                }
            }
        }
        TensorFormat::Nchw | TensorFormat::Undefined => {
            for (i, &v) in src.iter().enumerate() {
                write_elem(dst, i, v);
            }
        }
        other => bail!("unsupported input format {other:?}"),
    }
    Ok(())
}

/// Unpack NPU native output bytes described by `spec` into flat NCHW `f32`.
pub fn unpack_native_to_nchw_f32(src: &[u8], spec: &TensorSpec) -> Result<Vec<f32>> {
    if src.len() < spec.byte_size {
        bail!("src buffer {} < byte_size {}", src.len(), spec.byte_size);
    }
    let (n, c, h, w) = logical_nchw(&spec.logical_shape)?;
    let mut out = vec![0.0f32; n * c * h * w];

    let elem_bytes = match spec.data_type {
        TensorDataType::Int8 | TensorDataType::Uint8 => 1usize,
        TensorDataType::Float16 => 2usize,
        TensorDataType::Float32 => 4usize,
        other => bail!("unsupported output data type {other:?}"),
    };

    let read_elem = |src: &[u8], idx: usize| -> f32 {
        let off = idx * elem_bytes;
        match spec.data_type {
            TensorDataType::Int8 => dequant_i8(src[off] as i8, spec.scale, spec.zero_point),
            TensorDataType::Uint8 => dequant_u8(src[off], spec.scale, spec.zero_point),
            TensorDataType::Float16 => {
                f16::from_le_bytes([src[off], src[off + 1]]).to_f32()
            }
            TensorDataType::Float32 => {
                f32::from_le_bytes(src[off..off + 4].try_into().unwrap())
            }
            _ => unreachable!(),
        }
    };

    match spec.format {
        TensorFormat::Nc1hwc2 => {
            if spec.physical_shape.len() != 5 {
                bail!("Nc1hwc2 expects 5D physical_shape, got {:?}", spec.physical_shape);
            }
            let c1 = spec.physical_shape[1] as usize;
            let ph = spec.physical_shape[2] as usize;
            let pw = spec.physical_shape[3] as usize;
            let c2 = spec.physical_shape[4] as usize;
            for bi in 0..n {
                for ch in 0..c {
                    let g = ch / c2;
                    let r = ch % c2;
                    for y in 0..h {
                        for x in 0..w {
                            let src_idx = (((bi * c1 + g) * ph + y) * pw + x) * c2 + r;
                            let dst_idx = ((bi * c + ch) * h + y) * w + x;
                            out[dst_idx] = read_elem(src, src_idx);
                        }
                    }
                }
            }
        }
        TensorFormat::Nhwc => {
            let c_stride = *spec.physical_shape.last().unwrap_or(&(c as u32)) as usize;
            for bi in 0..n {
                for y in 0..h {
                    for x in 0..w {
                        for ch in 0..c {
                            let src_idx = ((bi * h + y) * w + x) * c_stride + ch;
                            let dst_idx = ((bi * c + ch) * h + y) * w + x;
                            out[dst_idx] = read_elem(src, src_idx);
                        }
                    }
                }
            }
        }
        TensorFormat::Nchw | TensorFormat::Undefined => {
            for (i, slot) in out.iter_mut().enumerate() {
                *slot = read_elem(src, i);
            }
        }
        other => bail!("unsupported output format {other:?}"),
    }
    Ok(out)
}

#[derive(Clone, Debug, Serialize)]
pub struct AccuracyMetrics {
    pub cos: f64,
    pub pearson_r: f64,
    pub mae: f64,
    pub rmse: f64,
    pub max_abs: f64,
}

pub fn compute_metrics(actual: &[f32], reference: &[f32]) -> Result<AccuracyMetrics> {
    if actual.len() != reference.len() || actual.is_empty() {
        bail!(
            "metric length mismatch: actual={} vs ref={}",
            actual.len(),
            reference.len()
        );
    }
    let n = actual.len() as f64;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nr = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut sum_r = 0.0f64;
    let mut sum_abs = 0.0f64;
    let mut sum_sq = 0.0f64;
    let mut max_abs = 0.0f64;

    for (&a32, &r32) in actual.iter().zip(reference.iter()) {
        let a = a32 as f64;
        let r = r32 as f64;
        dot += a * r;
        na += a * a;
        nr += r * r;
        sum_a += a;
        sum_r += r;
        let d = (a - r).abs();
        sum_abs += d;
        sum_sq += d * d;
        if d > max_abs {
            max_abs = d;
        }
    }

    let cos = if na == 0.0 && nr == 0.0 {
        1.0
    } else if na == 0.0 || nr == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nr.sqrt())
    };

    let mean_a = sum_a / n;
    let mean_r = sum_r / n;
    let mut cov = 0.0f64;
    let mut va = 0.0f64;
    let mut vr = 0.0f64;
    for (&a32, &r32) in actual.iter().zip(reference.iter()) {
        let da = a32 as f64 - mean_a;
        let dr = r32 as f64 - mean_r;
        cov += da * dr;
        va += da * da;
        vr += dr * dr;
    }
    let pearson_r = if va == 0.0 && vr == 0.0 {
        1.0
    } else if va == 0.0 || vr == 0.0 {
        0.0
    } else {
        cov / (va.sqrt() * vr.sqrt())
    };

    Ok(AccuracyMetrics {
        cos,
        pearson_r,
        mae: sum_abs / n,
        rmse: (sum_sq / n).sqrt(),
        max_abs,
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct LatencyStats {
    pub iters: usize,
    pub wall_min_ms: f64,
    pub wall_med_ms: f64,
    pub wall_p95_ms: f64,
    pub wall_avg_ms: f64,
    pub hw_min_us: f64,
    pub hw_med_us: f64,
    pub hw_p95_us: f64,
    pub hw_avg_us: f64,
}

pub fn summarize_latency(wall_ms: &[f64], hw_us: &[f64]) -> LatencyStats {
    let mut w = wall_ms.to_vec();
    let mut h = hw_us.to_vec();
    w.sort_by(|a, b| a.total_cmp(b));
    h.sort_by(|a, b| a.total_cmp(b));
    let n = w.len().max(1);
    let med_idx = n / 2;
    let p95_idx = ((n as f64 * 0.95).ceil() as usize).saturating_sub(1).min(n - 1);
    LatencyStats {
        iters: wall_ms.len(),
        wall_min_ms: w.first().copied().unwrap_or(0.0),
        wall_med_ms: w.get(med_idx).copied().unwrap_or(0.0),
        wall_p95_ms: w.get(p95_idx).copied().unwrap_or(0.0),
        wall_avg_ms: w.iter().sum::<f64>() / n as f64,
        hw_min_us: h.first().copied().unwrap_or(0.0),
        hw_med_us: h.get(med_idx).copied().unwrap_or(0.0),
        hw_p95_us: h.get(p95_idx).copied().unwrap_or(0.0),
        hw_avg_us: h.iter().sum::<f64>() / n as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_nc1hwc2_int8() {
        let spec = TensorSpec {
            data_type: TensorDataType::Int8,
            format: TensorFormat::Nc1hwc2,
            physical_shape: vec![1, 2, 4, 4, 16],
            logical_shape: vec![1, 24, 4, 4],
            scale: 0.05,
            zero_point: -3,
            byte_size: 2 * 4 * 4 * 16,
        };
        let src: Vec<f32> = (0..24 * 4 * 4)
            .map(|i| ((i % 41) as f32 - 20.0) * 0.05)
            .collect();
        let mut buf = vec![0u8; spec.byte_size];
        pack_nchw_f32_to_native(&src, &spec, &mut buf).unwrap();
        let out = unpack_native_to_nchw_f32(&buf, &spec).unwrap();
        let m = compute_metrics(&out, &src).unwrap();
        assert!(m.cos > 0.9999 && m.max_abs < 1e-4, "metrics={m:?}");
    }

    #[test]
    fn roundtrip_tight_rgb_nhwc_int8() {
        let spec = TensorSpec {
            data_type: TensorDataType::Int8,
            format: TensorFormat::Nhwc,
            physical_shape: vec![1, 1, 8, 8, 3],
            logical_shape: vec![1, 3, 8, 8],
            scale: 0.02,
            zero_point: 0,
            byte_size: 8 * 8 * 3,
        };
        let src: Vec<f32> = (0..3 * 8 * 8)
            .map(|i| ((i % 25) as f32 - 12.0) * 0.02)
            .collect();
        let mut buf = vec![0u8; spec.byte_size];
        pack_nchw_f32_to_native(&src, &spec, &mut buf).unwrap();
        let out = unpack_native_to_nchw_f32(&buf, &spec).unwrap();
        let m = compute_metrics(&out, &src).unwrap();
        assert!(m.cos > 0.9999 && m.max_abs < 1e-4, "metrics={m:?}");
    }

    #[test]
    fn roundtrip_fp16_linear() {
        let spec = TensorSpec {
            data_type: TensorDataType::Float16,
            format: TensorFormat::Undefined,
            physical_shape: vec![1, 16],
            logical_shape: vec![1, 16],
            scale: 1.0,
            zero_point: 0,
            byte_size: 64,
        };
        let src: Vec<f32> = (0..16).map(|i| (i as f32 - 7.5) * 0.25).collect();
        let mut buf = vec![0u8; spec.byte_size];
        pack_nchw_f32_to_native(&src, &spec, &mut buf).unwrap();
        let out = unpack_native_to_nchw_f32(&buf, &spec).unwrap();
        let m = compute_metrics(&out, &src).unwrap();
        assert!(m.cos > 0.99999 && m.max_abs < 1e-3, "metrics={m:?}");
    }
}
