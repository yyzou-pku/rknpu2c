//! ONNX ingestion & pre-quantization optimization frontend (Level 0 `ir::onnx` -> Level 1 `ir::graph`):
//! - `passes`: modular fixed-point `OnnxPassManager` (`cleanup`, `const_fold`, `conv_affine`, `elemwise`, `fuse_ops`, `pad_fusion`, `layout`)
//! - `equalize`: CLE (`Weight_Equalization`) & SmoothQuant (`Act_Equalization`) passes
//! - `onnx`: pure Rust QDQ ONNX parser via `prost` -> `Graph IR`
//! - `quantize`: pure Rust static PTQ calibrator + `QuantOptimizer` + Analytical IBC + offline sensitivity diagnostic

pub mod equalize;
pub mod onnx;
pub mod passes;
pub mod quantize;
