// SPDX-License-Identifier: AGPL-3.0-only
//! ONNX ingestion, static PTQ quantization, and pre-quantization optimization frontend:
//! - `passes`: modular fixed-point `OnnxPassManager` (`cleanup`, `const_fold`, `conv_affine`, `elemwise`, `fuse_ops`, `pad_fusion`, `layout`)
//! - `equalize`: Cross-Layer Weight Equalization (CLE), High Bias Folding (HBF), and SmoothQuant
//! - `onnx`: QDQ ONNX parser via `prost` -> `Graph IR`
//! - `quantize`: static PTQ calibrator, quantization optimizer, bias correction, and perturbation ranker

pub mod equalize;
pub mod onnx;
pub mod passes;
pub mod quantize;
