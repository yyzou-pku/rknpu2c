//! Multi-level compiler intermediate representations:
//! - Level 1: `graph` (hardware-agnostic logical computation graph)
//! - Level 2: `engine` (hardware-aware NPU Engine IR with first-class Layout, MemoryDomain, and Tiling)

pub mod engine;
pub mod graph;
