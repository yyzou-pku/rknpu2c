// SPDX-License-Identifier: AGPL-3.0-only
//! Plan one optional F3 completion wait per launch. The fixed barrier just
//! before GLOBAL_OPERATION_ENABLE belongs to the PC chain format.
use super::{ScheduleAnalysisManager, SchedulePass};
use crate::ir::schedule::ScheduledProgram;
use crate::target::TargetSpec;
use crate::transformation::analysis::dependency::DependencyGraph;
use anyhow::Result;

pub(crate) use crate::transformation::analysis::schedule::SyncPlan;
pub use crate::transformation::analysis::schedule::Wait;

pub(crate) struct PlanSyncPass;

impl PlanSyncPass {
    pub(crate) fn plan(graph: &DependencyGraph) -> SyncPlan {
        let mut drained = 0;
        let waits = graph
            .requirements()
            .enumerate()
            .map(|(i, required)| {
                // An earlier deadline also satisfies all later ones in this launch.
                let wait = if required.before_config || required.latest_cross_lane > drained {
                    Wait::BeforeConfig
                } else if required.before_lut {
                    Wait::BeforeLut
                } else {
                    Wait::None
                };
                if wait != Wait::None {
                    // Launch IDs are one-based. A wait drains all earlier launches.
                    drained = i;
                }
                wait
            })
            .collect();
        SyncPlan { waits }
    }
}

impl SchedulePass for PlanSyncPass {
    fn name(&self) -> &'static str {
        "PlanSync"
    }

    fn preserves_dependencies(&self) -> bool {
        true
    }

    fn run(
        &self,
        _: &mut ScheduledProgram<'_>,
        _: &TargetSpec,
        analyses: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        let plan = Self::plan(analyses.dependencies()?);
        analyses.set_sync(plan);
        Ok(())
    }
}
