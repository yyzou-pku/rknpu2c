//! ONNX ingestion frontend:
//! - `onnx`: pure Rust QDQ ONNX parser via `prost` (zero Python when input is already QDQ)
//! - `quantize`: lazy in-process `pyo3` bridge to official `onnxruntime.quantization`

pub mod onnx;
pub mod quantize;
