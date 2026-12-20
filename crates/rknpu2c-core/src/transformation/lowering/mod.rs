// SPDX-License-Identifier: AGPL-3.0-only
//! Cross-level IR lowering conversions (`Graph IR` -> `Engine IR`, etc.).

pub mod graph_to_engine;

pub use graph_to_engine::lower_graph_to_engine;
