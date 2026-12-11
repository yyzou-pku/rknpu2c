//! ONNX ingestion & pre-quantization optimization frontend:
//! - `onnx_ir`: lightweight FP32 SSA `OnnxGraph` with lossless `GraphProto` round-trip
//! - `opt`: modular fixed-point `OnnxPassManager` (cleanup, folding, Pad/Conv/layout passes)
//! - `onnx`: pure Rust QDQ ONNX parser via `prost` -> `Graph IR`
//! - `quantize`: pure Rust static PTQ calibrator + `QuantOptimizer`

pub mod onnx;
pub mod onnx_ir;
pub mod opt;
pub mod quantize;
