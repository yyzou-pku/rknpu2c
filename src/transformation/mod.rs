//! Middle-end IR transformations (MLIR-style separation of same-level `passes` and cross-level `lowering`):
//! - `passes`: Graph / Engine / Schedule IR optimization passes and pass managers
//! - `lowering`: cross-level IR dialect conversions (`Graph IR` -> `Engine IR`, etc.)

pub mod lowering;
pub mod passes;
