// SPDX-License-Identifier: AGPL-3.0-only
//! Multi-level compiler intermediate representations:
//! - Level 0: `onnx` (pre-quantization FP32 SSA `OnnxGraph` with lossless `GraphProto` round-trip)
//! - Level 1: `graph` (hardware-agnostic logical computation graph + `QuantMeta`)
//! - Level 2: `engine` (hardware-aware NPU Engine IR with Layout, MemoryDomain, LUTs)
//! - Level 3: `schedule` (scheduled hardware ops, packed buffers, split tasks, and DDR arena layout)

pub mod engine;
pub mod graph;
pub mod onnx;
pub mod schedule;
