// SPDX-License-Identifier: AGPL-3.0-only
//! Pass interfaces and managers for Graph, Engine, Schedule and linked commands.

pub mod arena_layout;
pub mod buffer_alloc;
pub mod canonicalize;
pub mod cna_views;
pub mod fusion;
pub mod layout;
pub mod lut_canonicalize;
pub mod mixed_precision;
pub mod nbuf_wrb;
pub mod nd_to_4d;
pub mod pack_coefs;
pub mod pattern;
pub mod sync;
pub mod task_split;
pub mod verify;
pub mod weight_compress;

use crate::backend::emit::EncodedCommands;
use crate::backend::task_split::SplitTask;
use crate::ir::engine::EngineGraph;
use crate::ir::graph::Graph;
use crate::ir::schedule::{ScheduledOp, ScheduledProgram};
use crate::target::TargetSpec;
pub use crate::transformation::analysis::schedule::ScheduleAnalysisManager;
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

    /// Opt in only if launch order, accesses and relative placements stay valid.
    fn preserves_dependencies(&self) -> bool {
        false
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        target: &TargetSpec,
        analyses: &mut ScheduleAnalysisManager,
    ) -> Result<()>;
}

/// A single linked launch shared by the read-only command passes.
pub(crate) struct Command<'a> {
    pub op: &'a ScheduledOp,
    pub tile: &'a SplitTask,
    pub program: &'a ScheduledProgram<'a>,
    pub partner: Option<(&'a ScheduledOp, &'a SplitTask)>,
    pub launch: usize,
    pub descriptor: &'a [u8; 40],
    pub words: &'a [u64],
    pub offset: u32,
    pub next: Option<(u32, u32)>,
}

pub(crate) trait CommandPass {
    fn name(&self) -> &'static str;
    fn run(&mut self, command: &Command<'_>) -> Result<()>;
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
        graph
            .verify()
            .context("Graph::verify() failed before GraphPassManager")?;
        for p in &self.passes {
            let changed = p
                .run(graph, target)
                .with_context(|| format!("GraphPass::{} failed", p.name()))?;
            if changed {
                graph.rebuild_use_def();
            }
            graph
                .verify()
                .with_context(|| format!("Graph::verify() failed after GraphPass::{}", p.name()))?;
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
        for p in &self.passes {
            let changed = p
                .run(eng, target)
                .with_context(|| format!("EnginePass::{} failed", p.name()))?;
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
    ) -> Result<ScheduleAnalysisManager> {
        let mut analyses = ScheduleAnalysisManager::default();
        for pass in &self.passes {
            if !pass.preserves_dependencies() {
                analyses = ScheduleAnalysisManager::default();
            }
            pass.run(prog, target, &mut analyses)
                .with_context(|| format!("SchedulePass::{} failed", pass.name()))?;
            if dump_ir {
                eprintln!("--- After SchedulePass::{} ---\n{}", pass.name(), prog.dump());
            }
        }
        Ok(analyses)
    }
}

#[derive(Default)]
pub(crate) struct CommandPassManager {
    passes: Vec<Box<dyn CommandPass>>,
}

impl CommandPassManager {
    pub fn add(&mut self, pass: impl CommandPass + 'static) {
        self.passes.push(Box::new(pass));
    }

    // Decode each launch once. The schedule supplies the expected boundaries
    // independently of the encoded descriptor and PC links.
    pub fn run(
        &mut self,
        prog: &ScheduledProgram<'_>,
        encoded: &EncodedCommands,
        dump_ir: bool,
    ) -> Result<()> {
        let mut words = Vec::new();
        for (i, ((op_id, k), parallel)) in prog.emit_task_schedule().into_iter().enumerate() {
            let op = &prog.ops[op_id];
            let offset = prog.task_offs[i];
            let start = offset as usize;
            let end = start + prog.task_packed[i] as usize * 8;
            let bytes = encoded
                .registers
                .get(start..end)
                .context("command outside RegCmd arena")?;
            words.clear();
            words.extend(
                bytes
                    .chunks_exact(8)
                    .map(|w| u64::from_le_bytes(w.try_into().unwrap())),
            );
            let command = Command {
                op,
                tile: &op.tasks[k],
                program: prog,
                partner: parallel.map(|(j, t)| (&prog.ops[j], &prog.ops[j].tasks[t])),
                launch: i + 1,
                descriptor: encoded
                    .tasks
                    .get(i * 40..i * 40 + 40)
                    .context("truncated task descriptor")?
                    .try_into()?,
                words: &words,
                offset,
                next: prog
                    .task_offs
                    .get(i + 1)
                    .zip(prog.task_packed.get(i + 1))
                    .map(|(&off, &n)| (off, n)),
            };
            for pass in &mut self.passes {
                pass.run(&command).with_context(|| {
                    format!(
                        "CommandPass::{} failed at task {i}, op {op_id}, tile {k}",
                        pass.name()
                    )
                })?;
            }
        }
        if dump_ir {
            for pass in &mut self.passes {
                eprintln!(
                    "--- After CommandPass::{} ({} tasks) ---",
                    pass.name(),
                    prog.task_packed.len()
                );
            }
        }
        Ok(())
    }
}
