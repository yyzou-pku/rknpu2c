// SPDX-License-Identifier: AGPL-3.0-only
//! Standard 3-tier AOT compilation pipeline (`Graph -> Engine -> Schedule -> RKNN v1004`).

use anyhow::Result;
use std::path::{Path, PathBuf};

use crate::backend;
use crate::ir::graph::Graph;
use crate::ir::schedule::ScheduledProgram;
use crate::target::TargetSpec;
use crate::transformation::lowering::graph_to_engine::lower_graph_to_engine;
use crate::transformation::passes::mixed_precision::MixedPrecisionPass;
use crate::transformation::passes::sync::Wait;
use crate::transformation::passes::{
    register_command_verify_passes, register_engine_passes, register_graph_passes,
    register_schedule_passes, CommandPassManager, EnginePassManager, GraphPassManager,
    SchedulePassManager,
};

/// Options controlling the standard 3-tier AOT pipeline (`Graph -> Engine -> Schedule -> RKNN`).
#[derive(Clone, Debug)]
pub struct CompileOptions {
    pub fp16_io: bool,
    pub dump_ir: bool,
    pub fp16_layers: Vec<String>,
    pub auto_hybrid: bool,
    pub hybrid_ratio: f32,
    pub compress_weight: bool,
    pub emit_profile_meta: bool,
    pub profile_meta_out: Option<PathBuf>,
    pub perfetto: Option<PathBuf>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            fp16_io: false,
            dump_ir: false,
            fp16_layers: Vec::new(),
            auto_hybrid: false,
            hybrid_ratio: 0.25,
            compress_weight: false,
            emit_profile_meta: false,
            profile_meta_out: None,
            perfetto: None,
        }
    }
}

/// Run the Graph, Engine, Schedule, and command verification passes and export RKNN v1004.
pub fn compile_graph(
    graph: &mut Graph,
    target: &TargetSpec,
    out_rknn: &Path,
    opts: &CompileOptions,
) -> Result<()> {
    // Level 1: Graph IR passes
    let mixed_precision = (!opts.fp16_layers.is_empty() || opts.auto_hybrid).then(|| {
        MixedPrecisionPass::new(
            opts.fp16_layers.iter().cloned(),
            opts.auto_hybrid,
            opts.hybrid_ratio,
            opts.fp16_io,
        )
    });
    let mut gpm = GraphPassManager::new();
    register_graph_passes(&mut gpm, mixed_precision);
    gpm.run(graph, target, opts.dump_ir)?;

    // Level 2: Engine IR passes
    let mut eng = lower_graph_to_engine(graph, target, opts.fp16_io)?;
    let mut epm = EnginePassManager::new();
    register_engine_passes(&mut epm, opts.fp16_io);
    epm.run(&mut eng, target, opts.dump_ir)?;

    // Level 3: Schedule IR passes
    let mut sched = ScheduledProgram::from_engine(&eng, graph)?;
    let mut spm = SchedulePassManager::new();
    register_schedule_passes(&mut spm, opts.fp16_io, opts.compress_weight);
    let analyses = spm.run(&mut sched, target, opts.dump_ir)?;
    let (deps, plan) = analyses.into_commands(sched.scratch_offset)?;

    if let Some(path) = opts.perfetto.as_deref() {
        backend::profile::write_perfetto(&sched, target, out_rknn, path)?;
    }

    // Encode and verify the final command stream.
    if opts.dump_ir {
        deps.dump();
        for (i, wait) in plan.waits.iter().enumerate() {
            if *wait != Wait::None {
                eprintln!("launch {}: PC_SYNC ({wait:?})", i + 1);
            }
        }
    }
    let encoded = backend::emit::encode_commands(&sched, target, opts.fp16_io, &plan)?;
    let mut cpm = CommandPassManager::default();
    register_command_verify_passes(&mut cpm, deps);
    cpm.run(&sched, &encoded, opts.dump_ir)?;

    backend::emit::serialize_rknn(
        &sched,
        &encoded,
        target,
        out_rknn,
        opts.fp16_io,
        opts.emit_profile_meta,
        opts.profile_meta_out.as_deref(),
    )
}
