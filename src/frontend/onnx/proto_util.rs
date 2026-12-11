//! Protobuf decoding and attribute/tensor extraction helpers for ONNX ingestion.

use super::proto;
use anyhow::{Context, Result};
use prost::Message;
use std::path::Path;

pub(super) fn decode_model(path: &Path) -> Result<proto::ModelProto> {
    let bytes = std::fs::read(path).with_context(|| format!("Failed to read {}", path.display()))?;
    proto::ModelProto::decode(bytes.as_slice())
        .with_context(|| format!("Failed to decode ONNX protobuf {}", path.display()))
}

pub(super) fn is_qdq_model(model: &proto::ModelProto) -> bool {
    model.graph.as_ref().map_or(false, |g| {
        g.node
            .iter()
            .any(|n| matches!(n.op_type(), "QuantizeLinear" | "DequantizeLinear"))
    })
}

pub(super) fn extract_floats(t: &proto::TensorProto) -> Vec<f32> {
    if !t.float_data.is_empty() {
        return t.float_data.clone();
    }
    let raw = t.raw_data();
    if !raw.is_empty() && raw.len() % 4 == 0 {
        return raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
    }
    Vec::new()
}

pub(super) fn extract_ints(t: &proto::TensorProto) -> Vec<i32> {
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

pub(super) fn extract_raw_bytes(t: &proto::TensorProto) -> Vec<u8> {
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

pub(super) fn attr_int(n: &proto::NodeProto, name: &str, def: i64) -> i64 {
    n.attribute
        .iter()
        .find(|a| a.name() == name)
        .map_or(def, |a| a.i())
}

pub(super) fn attr_ints(n: &proto::NodeProto, name: &str, def: &[i64]) -> Vec<i64> {
    n.attribute
        .iter()
        .find(|a| a.name() == name)
        .map_or_else(|| def.to_vec(), |a| a.ints.clone())
}

pub(super) fn attr_float(n: &proto::NodeProto, name: &str, def: f32) -> f32 {
    n.attribute
        .iter()
        .find(|a| a.name() == name)
        .map_or(def, |a| a.f())
}

pub(super) fn attr_str<'a>(n: &'a proto::NodeProto, name: &str) -> Option<&'a str> {
    n.attribute
        .iter()
        .find(|a| a.name() == name)
        .and_then(|a| std::str::from_utf8(a.s()).ok())
}

pub(super) fn vi_shape(vi: &proto::ValueInfoProto) -> Option<Vec<usize>> {
    let t = vi.r#type.as_ref()?.value.as_ref()?;
    let proto::type_proto::Value::TensorType(tt) = t else {
        return None;
    };
    let s = tt.shape.as_ref()?;
    let mut dims = Vec::new();
    for d in &s.dim {
        match &d.value {
            Some(proto::tensor_shape_proto::dimension::Value::DimValue(v)) if *v > 0 => {
                dims.push(*v as usize);
            }
            _ => return None,
        }
    }
    Some(dims)
}

pub(super) fn quantize_f32_asym_i8(vals: &[f32]) -> (Vec<u8>, f32, i32) {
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
}
