// SPDX-License-Identifier: AGPL-3.0-only
//! Schedule IR pass: lossless RV1126B (RKNPU F3) CNA hardware weight compression.
//!
//! Compresses packed Conv/MatMul weight blobs in-place using the 2-lane DCOMP
//! encoder whenever compression strictly reduces the blob size, recording the
//! resulting `DcompMeta` for backend register emission.

use crate::backend::compress::compress_weights_f3;
use crate::ir::schedule::{ScheduledOpKind, ScheduledProgram};
use crate::target::{SocKind, TargetSpec};
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use anyhow::Result;

pub struct WeightCompressPass;

impl SchedulePass for WeightCompressPass {
    fn name(&self) -> &'static str {
        "WeightCompress"
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        target: &TargetSpec,
        _: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        if !matches!(target.soc, SocKind::Rv1126b) {
            return Ok(());
        }
        for op in &mut prog.ops {
            let is_static_conv = matches!(
                &op.kind,
                ScheduledOpKind::Conv(c) if c.dynamic_weight.is_none()
            );
            if !is_static_conv {
                continue;
            }
            if let Some(raw) = op.packed.weights.as_ref().and_then(|w| w.as_owned()) {
                if let Some(cw) = compress_weights_f3(raw) {
                    op.packed.weights = Some(crate::ir::schedule::ParamBuf::Owned(cw.data));
                    op.packed.dcomp = Some(cw.meta);
                }
            }
        }
        Ok(())
    }
}
