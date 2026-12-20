// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! ONNX import, float graph optimization, calibration, static PTQ quantization,
//! equalization, and QDQ export producing `rknpu2c_core::ir::graph::Graph`.

#[cfg(feature = "clap")]
pub mod cli;
pub mod frontend;
pub mod ir;

pub use frontend::{equalize, onnx, passes, quantize};
