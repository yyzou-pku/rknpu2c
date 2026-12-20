// SPDX-License-Identifier: AGPL-3.0-only
use crate::ir::schedule::{ArenaLayoutMode, ScheduledProgram};
use crate::target::TargetSpec;
use crate::transformation::passes::{sync::Wait, ScheduleAnalysisManager, SchedulePass};
use anyhow::{ensure, Result};

pub struct VerifyDependenciesPass;

impl SchedulePass for VerifyDependenciesPass {
    fn name(&self) -> &'static str {
        "VerifyDependencies"
    }

    fn preserves_dependencies(&self) -> bool {
        true
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        _: &TargetSpec,
        analyses: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        let graph = analyses.dependencies()?;
        let plan = analyses.sync()?;
        graph.check_placement(prog, prog.scratch_offset)?;
        let expected_launches = match prog.layout_mode {
            ArenaLayoutMode::Compact => prog.task_packed.len(),
            ArenaLayoutMode::Resident { .. } => prog.emit_task_schedule().len(),
        };
        ensure!(plan.waits.len() == expected_launches, "stale sync plan");
        let mut drained = 0;
        for (i, &wait) in plan.waits.iter().enumerate() {
            graph.verify(
                i + 1,
                wait == Wait::BeforeConfig,
                wait != Wait::None,
                &mut drained,
            )?;
        }
        Ok(())
    }
}
