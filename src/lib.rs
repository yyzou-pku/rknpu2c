#![forbid(unsafe_code)]
//! rknpu2c-open library: 3-tier MLIR-style ONNX-to-RKNN compiler for Rockchip RKNPU.

pub mod backend;
pub mod frontend;
pub mod ir;
pub mod pass;
pub mod target;

use anyhow::Result;
use std::path::Path;

use crate::backend::emit::emit_rknn_v1004;
use crate::ir::graph::Graph;
use crate::ir::schedule::ScheduledProgram;
use crate::pass::arena_layout::ArenaLayoutPass;
use crate::pass::buffer_alloc::BufferAliasPass;
use crate::pass::canonicalize::{CanonicalizePass, ConvOcSplitPass, StandaloneActPass};
use crate::pass::fusion::ActivationFusionPass;
use crate::pass::layout::LayoutPropagationPass;
use crate::pass::lower_engine::lower_graph_to_engine;
use crate::pass::lut_canonicalize::LutCanonicalizePass;
use crate::pass::pack_coefs::PackCoefsPass;
use crate::pass::task_split::TaskSplitPass;
use crate::pass::{EnginePassManager, GraphPassManager, SchedulePassManager};
use crate::target::TargetSpec;

/// Run the full 3-tier pass pipeline (`Graph IR` -> `Engine IR` -> `Schedule IR` -> `emit_rknn_v1004`).
pub fn compile_graph_to_rknn(
    graph: &mut Graph,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    dump_ir: bool,
) -> Result<()> {
    // Level 1: Graph IR passes
    let mut gpm = GraphPassManager::new();
    gpm.add(CanonicalizePass);
    gpm.add(ActivationFusionPass);
    gpm.add(StandaloneActPass);
    gpm.add(ConvOcSplitPass);
    gpm.run(graph, target, dump_ir)?;

    // Level 2: Engine IR passes
    let mut eng = lower_graph_to_engine(graph, target, fp16_io)?;
    let mut epm = EnginePassManager::new();
    epm.add(LayoutPropagationPass { fp16_io });
    epm.add(LutCanonicalizePass);
    epm.run(&mut eng, target, dump_ir)?;

    // Level 3: Schedule IR passes
    let mut sched = ScheduledProgram::from_engine(&eng, graph)?;
    let mut spm = SchedulePassManager::new();
    spm.add(PackCoefsPass { fp16_io });
    spm.add(BufferAliasPass);
    spm.add(TaskSplitPass);
    spm.add(ArenaLayoutPass { fp16_io });
    spm.run(&mut sched, target, dump_ir)?;

    // Pure Backend Emit
    emit_rknn_v1004(&sched, target, out_rknn, fp16_io)?;
    Ok(())
}
