// SPDX-License-Identifier: AGPL-3.0-only
//! Resolve CNA reads before packing or planning. Allocation padding is not
//! part of the input channel count. Explicit subviews take precedence.
use crate::ir::schedule::{ScheduledOpKind, ScheduledProgram};
use crate::target::{SocKind, TargetSpec};
use crate::transformation::analysis::cbuf::{
    cna_entries_per_slice, partition_fits, weight_group_bytes, weight_residency_ok,
    TOTAL_NBUF_BANKS,
};
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use anyhow::Result;

pub struct ResolveCnaViewsPass;

impl SchedulePass for ResolveCnaViewsPass {
    fn name(&self) -> &'static str {
        "ResolveCnaViews"
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        target: &TargetSpec,
        _: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        // At the lowering boundary the two programs still have the same order.
        anyhow::ensure!(
            prog.ops.len() == prog.eng.nodes.len(),
            "CNA views require a one-to-one engine schedule before task rewrites"
        );
        for (op, node) in prog.ops.iter_mut().zip(&prog.eng.nodes) {
            if let (ScheduledOpKind::Conv(conv), Some(core)) = (&op.kind, &node.cna_core) {
                op.io.input_channels = core.in_view_override.map_or_else(
                    || prog.eng.surfaces[op.io.input_index].dims_nhwc[3],
                    |view| view[2],
                );

                // A unit-stride pointwise convolution has no spatial neighbours.
                // Refactor a plane only when the current row cannot share CBUF
                // with the weights. NC1HWC2 surface strides stay unchanged.
                let io = &mut op.io;
                if target.soc != SocKind::Rv1126b
                    || conv.is_deconv
                    || conv.depthwise
                    || [
                        conv.weights_width,
                        conv.weights_height,
                        conv.stride_x,
                        conv.stride_y,
                    ] != [1; 4]
                    || conv.pads != [0; 4]
                    || io.input_width != io.output_width
                    || io.input_height != io.output_height
                    || conv.input_norm.is_some()
                {
                    continue;
                }
                let group = weight_group_bytes(io, conv);
                let bytes = io
                    .input_channels
                    .checked_mul(io.input_dtype.byte_width() as u32)
                    .ok_or_else(|| anyhow::anyhow!("pointwise input channel size overflow"))?;
                let fits = |w| {
                    let entries = cna_entries_per_slice(w, bytes);
                    (4..=6).any(|data| {
                        let weights = TOTAL_NBUF_BANKS - data;
                        partition_fits(entries, 1, group, false, data, weights)
                            && weight_residency_ok(io, conv, weights)
                    })
                };
                if fits(io.input_width) {
                    continue;
                }
                let area = io
                    .input_width
                    .checked_mul(io.input_height)
                    .ok_or_else(|| anyhow::anyhow!("pointwise spatial size overflow"))?;
                if let Some(w) = (1..io.input_width.min(8193))
                    .rev()
                    .find(|&w| area % w == 0 && area / w <= 8192 && fits(w))
                {
                    io.input_width = w;
                    io.output_width = w;
                    io.input_height = area / w;
                    io.output_height = area / w;
                }
            }
        }
        Ok(())
    }
}
