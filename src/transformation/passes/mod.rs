// SPDX-License-Identifier: AGPL-3.0-only
//! Modular MLIR-style multi-level pass managers:
//! - Level 1 (`GraphPass` / `GraphPassManager`): logical Graph IR rewrites
//! - Level 2 (`EnginePass` / `EnginePassManager`): hardware Engine IR rewrites
//! - Level 3 (`SchedulePass` / `SchedulePassManager`): packing, buffer aliasing, tiling, arena layout

pub mod arena_layout;
pub mod buffer_alloc;
pub mod canonicalize;
pub mod fusion;
pub mod layout;
pub mod lut_canonicalize;
pub mod mixed_precision;
pub mod nbuf_wrb;
pub mod nd_to_4d;
pub mod pack_coefs;
pub mod pattern;
pub mod profile_instrument;
pub mod task_split;
pub mod weight_compress;

use crate::ir::engine::EngineGraph;
use crate::ir::graph::Graph;
use crate::ir::schedule::ScheduledProgram;
use crate::target::TargetSpec;
use anyhow::{Context, Result};

pub trait GraphPass {
    fn name(&self) -> &'static str;
    fn run(&self, graph: &mut Graph, target: &TargetSpec) -> Result<bool>;
}

pub trait EnginePass {
    fn name(&self) -> &'static str;
    fn run(&self, eng: &mut EngineGraph, target: &TargetSpec) -> Result<bool>;
}

pub trait SchedulePass {
    fn name(&self) -> &'static str;
    fn run(&self, prog: &mut ScheduledProgram<'_>, target: &TargetSpec) -> Result<()>;
}

pub struct GraphPassManager {
    passes: Vec<Box<dyn GraphPass>>,
}

impl GraphPassManager {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn add<P: GraphPass + 'static>(&mut self, pass: P) {
        self.passes.push(Box::new(pass));
    }

    pub fn run(&self, graph: &mut Graph, target: &TargetSpec, dump_ir: bool) -> Result<()> {
        graph.verify()?;
        for p in &self.passes {
            let changed = p.run(graph, target)?;
            if changed {
                graph.rebuild_use_def();
                graph.verify()?;
            }
            if dump_ir {
                eprintln!(
                    "--- After GraphPass::{} (changed={}) ---\n{}",
                    p.name(),
                    changed,
                    graph.dump()
                );
            }
        }
        Ok(())
    }
}

pub struct EnginePassManager {
    passes: Vec<Box<dyn EnginePass>>,
}

impl EnginePassManager {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn add<P: EnginePass + 'static>(&mut self, pass: P) {
        self.passes.push(Box::new(pass));
    }

    pub fn run(&self, eng: &mut EngineGraph, target: &TargetSpec, dump_ir: bool) -> Result<()> {
        eng.verify(target)?;
        for p in &self.passes {
            let changed = p.run(eng, target)?;
            if changed {
                eng.verify(target)?;
            }
            if dump_ir {
                eprintln!(
                    "--- After EnginePass::{} (changed={}) ---\n{}",
                    p.name(),
                    changed,
                    eng.dump()
                );
            }
        }
        Ok(())
    }
}

pub struct SchedulePassManager {
    passes: Vec<Box<dyn SchedulePass>>,
}

impl SchedulePassManager {
    pub fn new() -> Self {
        Self { passes: Vec::new() }
    }

    pub fn add<P: SchedulePass + 'static>(&mut self, pass: P) {
        self.passes.push(Box::new(pass));
    }

    pub fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        target: &TargetSpec,
        dump_ir: bool,
    ) -> Result<()> {
        for p in &self.passes {
            p.run(prog, target)
                .with_context(|| format!("SchedulePass::{} failed", p.name()))?;
            if dump_ir {
                eprintln!("--- After SchedulePass::{} ---\n{}", p.name(), prog.dump());
            }
        }
        Ok(())
    }
}
