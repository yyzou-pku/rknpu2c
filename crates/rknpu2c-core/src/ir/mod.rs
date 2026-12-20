// SPDX-License-Identifier: AGPL-3.0-only
//! Multi-level IR modules for `rknpu2c-core`:
//! - `graph`: Level 1 logical computation graph
//! - `engine`: Level 2 hardware engine graph
//! - `schedule`: Level 3 scheduled program, tiles, and memory arena layout

pub mod engine;
pub mod graph;
pub mod schedule;
pub mod shape_prop;
