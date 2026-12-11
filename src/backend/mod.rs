#![allow(dead_code)]
//! Pure Rust RV1126B / RK3576 (RKNPU F2/F3) hardware codegen backend:
//! - `coefs`: F2/F3 weight & bias/requant table packing
//! - `task_split`: CBUF banking and row-window task splitter
//! - `regcmd`: 64-bit hardware register command stream emitter
//! - `rknn_export`: RKNN v1004 FlatBuffer & binary container writer
//! - `emit`: pure backend emission from `ScheduledProgram` to RKNN v1004 binary

pub mod coefs;
pub mod emit;
pub mod regcmd;
pub mod rknn_export;
pub mod task_split;
