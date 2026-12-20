// SPDX-License-Identifier: AGPL-3.0-only
//! RV1126B (RKNPU F3) hardware codegen backend:
//! - `coefs`: weight, bias, and requantization table packing
//! - `compress`: lossless 2-lane hardware weight compression for CNA DCOMP
//! - `task_split`: CBUF banking and row-window task splitter
//! - `regcmd`: 64-bit hardware register command stream emitter
//! - `rknn_export`: RKNN v1004 FlatBuffer & binary container writer
//! - `emit`: backend emission from `ScheduledProgram` to RKNN v1004 binary

pub mod coefs;
pub mod compress;
pub mod emit;
pub mod profile;
pub mod regcmd;
pub mod rknn_export;
pub mod task_split;
pub mod performance;
pub mod uniform;
