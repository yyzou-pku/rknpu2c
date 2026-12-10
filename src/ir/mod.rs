//! Multi-level compiler intermediate representations:
//! - Level 1: `graph` (hardware-agnostic logical computation graph)
//! - Level 2: `engine` (hardware-aware NPU Engine IR with Layout, MemoryDomain, LUTs)
//! - Level 3: `schedule` (scheduled hardware ops, packed buffers, split tasks, and DDR arena layout)

pub mod engine;
pub mod graph;
pub mod schedule;
