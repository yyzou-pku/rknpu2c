// SPDX-License-Identifier: AGPL-3.0-only
//! Compiler transformations and their supporting infrastructure.
//! - `analysis` provides read-only queries on the IR.
//! - `lowering` converts between IR levels.
//! - `passes` defines pass managers, transformations and verification.

pub mod analysis;
pub mod lowering;
pub mod passes;
