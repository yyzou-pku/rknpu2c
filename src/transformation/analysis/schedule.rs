// SPDX-License-Identifier: AGPL-3.0-only
//! Analysis results scoped to one execution of a schedule pipeline.
use super::dependency::DependencyGraph;
use anyhow::{Context, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wait {
    None,
    BeforeConfig,
    BeforeLut,
}

pub(crate) struct SyncPlan {
    pub(crate) waits: Vec<Wait>,
}

#[derive(Default)]
pub struct ScheduleAnalysisManager {
    dependencies: Option<DependencyGraph>,
    sync: Option<SyncPlan>,
}

impl ScheduleAnalysisManager {
    pub(crate) fn set_dependencies(&mut self, graph: DependencyGraph) {
        self.dependencies = Some(graph);
        self.sync = None;
    }

    pub(crate) fn dependencies(&self) -> Result<&DependencyGraph> {
        self.dependencies
            .as_ref()
            .context("missing dependency graph, run ScratchLayout first")
    }

    pub(crate) fn set_sync(&mut self, plan: SyncPlan) {
        self.sync = Some(plan);
    }

    pub(crate) fn sync(&self) -> Result<&SyncPlan> {
        self.sync
            .as_ref()
            .context("missing sync plan, run PlanSync first")
    }

    /// Transfer the verified relative placements to the command address space.
    pub(crate) fn into_commands(self, scratch_offset: u32) -> Result<(DependencyGraph, SyncPlan)> {
        let mut graph = self.dependencies.context("missing command dependencies")?;
        let plan = self.sync.context("missing command sync plan")?;
        graph.relocate(scratch_offset);
        Ok((graph, plan))
    }
}
