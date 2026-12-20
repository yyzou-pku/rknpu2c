// SPDX-License-Identifier: AGPL-3.0-only
//! Check packed coefficients separately so cost estimation needs no weight data.
use crate::ir::schedule::*;
use crate::target::TargetSpec;
use crate::transformation::analysis::cna::fetch_bytes;
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use anyhow::{ensure, Context, Result};
pub struct VerifyWeightsPass;
impl SchedulePass for VerifyWeightsPass {
    fn name(&self) -> &'static str {
        "VerifyWeights"
    }
    fn preserves_dependencies(&self) -> bool {
        true
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        _target: &TargetSpec,
        _: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        for (i, op) in prog.ops.iter().enumerate() {
            let ScheduledOpKind::Conv(c) = &op.kind else {
                continue;
            };
            if c.dynamic_weight.is_some() {
                ensure!(
                    op.packed.dcomp.is_none(),
                    "op {i}: dynamic weight cannot use static DCOMP"
                );
                continue;
            }
            let len = op
                .packed
                .weights
                .as_ref()
                .with_context(|| format!("op {i}: missing static weights"))?
                .len();
            let expected = fetch_bytes(&op.io, c);
            if let Some(d) = op.packed.dcomp {
                let lane = |amount: u32| ((u64::from(amount) + 1) * 16).next_multiple_of(64);
                ensure!(
                    d.ctrl == 5
                        && d.regnum == 5
                        && lane(d.amount0) + lane(d.amount1) == len as u64
                        && (len as u64) < expected,
                    "op {i}: invalid DCOMP configuration or lane lengths"
                );
            } else {
                ensure!(
                    len as u64 == expected,
                    "op {i}: packed weights {len} bytes, CNA fetch {expected}"
                );
            }
        }
        Ok(())
    }
}
