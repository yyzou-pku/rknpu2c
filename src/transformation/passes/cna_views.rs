// SPDX-License-Identifier: AGPL-3.0-only
//! Resolve CNA reads before packing or planning. Allocation padding is not
//! part of the input channel count. Explicit subviews take precedence.
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use crate::ir::schedule::{ScheduledOpKind, ScheduledProgram};
use crate::target::TargetSpec;
use anyhow::Result;

pub struct ResolveCnaViewsPass;

impl SchedulePass for ResolveCnaViewsPass {
    fn name(&self) -> &'static str {
        "ResolveCnaViews"
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        _: &TargetSpec,
        _: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        // At the lowering boundary the two programs still have the same order.
        anyhow::ensure!(
            prog.ops.len() == prog.eng.nodes.len(),
            "CNA views require a one-to-one engine schedule before task rewrites"
        );
        for (op, node) in prog.ops.iter_mut().zip(&prog.eng.nodes) {
            if let (ScheduledOpKind::Conv(_), Some(core)) = (&op.kind, &node.cna_core) {
                op.io.input_channels = core.in_view_override.map_or_else(
                    || prog.eng.surfaces[op.io.input_index].dims_nhwc[3],
                    |view| view[2],
                );
            }
        }
        Ok(())
    }
}
