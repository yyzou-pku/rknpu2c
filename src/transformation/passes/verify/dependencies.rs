// SPDX-License-Identifier: AGPL-3.0-only
use crate::ir::schedule::ScheduledProgram;
use crate::target::TargetSpec;
use crate::transformation::passes::{sync::Wait, ScheduleAnalysisManager, SchedulePass};
use anyhow::{ensure, Result};

pub(crate) struct VerifyDependenciesPass;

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
        ensure!(
            plan.waits.len() == prog.task_packed.len(),
            "stale sync plan"
        );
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
