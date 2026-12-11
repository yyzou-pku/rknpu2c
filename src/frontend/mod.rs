//! ONNX ingestion & pre-quantization optimization frontend:
//! - `onnx_ir`: lightweight FP32 SSA `OnnxGraph` with lossless `GraphProto` round-trip
//! - `passes`: modular fixed-point `OnnxPassManager` (`cleanup`, `const_fold`, `conv_affine`, `elemwise`, `pad_fusion`, `layout`)
//! - `equalize`: CLE (`Weight_Equalization`) & SmoothQuant (`Act_Equalization`) passes
//! - `onnx`: pure Rust QDQ ONNX parser via `prost` -> `Graph IR`
//! - `quantize`: pure Rust static PTQ calibrator + `QuantOptimizer` + offline sensitivity diagnostic

pub mod equalize;
pub mod onnx;
pub mod onnx_ir;
pub mod passes;
pub mod quantize;
