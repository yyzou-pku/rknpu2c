//! ONNX ingestion & pre-quantization optimization frontend:
//! - `onnx_ir`: lightweight FP32 SSA `OnnxGraph` with lossless `GraphProto` round-trip
//! - `passes`: modular fixed-point `OnnxPassManager` (`cleanup`, `const_fold`, `conv_affine`, `elemwise`, `pad_fusion`, `layout`)
//! - `onnx`: pure Rust QDQ ONNX parser via `prost` -> `Graph IR`
//! - `quantize`: pure Rust static PTQ calibrator + `QuantOptimizer`

pub mod onnx;
pub mod onnx_ir;
pub mod passes;
pub mod quantize;
