#![allow(dead_code)]
//! Modular Graph and Engine IR pass manager.

pub mod canonicalize;
pub mod fusion;
pub mod layout;
pub mod lower_engine;

use crate::ir::engine::EngineGraph;
use crate::ir::graph::Graph;
use crate::target::TargetSpec;
use anyhow::Result;

pub trait GraphPass {
    fn name(&self) -> &'static str;
    fn run(&self, graph: &mut Graph, target: &TargetSpec) -> Result<bool>;
}

pub trait EnginePass {
    fn name(&self) -> &'static str;
    fn run(&self, eng: &mut EngineGraph, target: &TargetSpec) -> Result<bool>;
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
                    "--- After EnginePass::{} (changed={}) ---
{}",
                    p.name(),
                    changed,
                    eng.dump()
                );
            }
        }
        Ok(())
    }
}
