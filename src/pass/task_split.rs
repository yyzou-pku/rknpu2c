//! Mid-end pass: CBUF row-window hardware task splitting.

use crate::backend::task_split::split_tasks_f3;
use crate::ir::schedule::ScheduledProgram;
use crate::pass::SchedulePass;
use crate::target::TargetSpec;
use anyhow::Result;

pub struct TaskSplitPass {
    pub pytorch_pad: bool,
}

impl SchedulePass for TaskSplitPass {
    fn name(&self) -> &'static str {
        "TaskSplit"
    }

    fn run(&self, prog: &mut ScheduledProgram<'_>, target: &TargetSpec) -> Result<()> {
        for op in &mut prog.ops {
            if op.is_concat_aliased() {
                continue;
            }
            op.tasks = split_tasks_f3(&op.io, &op.kind, target, self.pytorch_pad);
        }
        Ok(())
    }
}
