// SPDX-License-Identifier: AGPL-3.0-only
//! Eligibility and physical compatibility for on-chip writeback.

use super::cna::is_tight_rgb_conv;
use crate::ir::engine::SurfaceLayout;
use crate::ir::graph::DType;
use crate::ir::schedule::{ConvDesc, ScheduledOp, ScheduledOpKind};

pub(crate) fn is_eligible_wrb_conv(op: &ScheduledOp) -> Option<&ConvDesc> {
    if op.tasks.len() != 1 {
        return None;
    }
    let ScheduledOpKind::Conv(c) = &op.kind else {
        return None;
    };
    if c.is_deconv
        || c.dynamic_weight.is_some()
        || c.ew_add.is_some()
        || c.in_ch_offset != 0
        || c.in_byte_offset != 0
        || is_tight_rgb_conv(&op.io, c)
    {
        return None;
    }
    if op.io.input_dtype != DType::Int8
        || op.io.output_dtype != DType::Int8
        || op.io.input_layout != (SurfaceLayout::Nc1hwc2 { c2: 16 })
        || op.io.output_layout != (SurfaceLayout::Nc1hwc2 { c2: 16 })
    {
        return None;
    }
    Some(c)
}

// WRB forwards physical surfaces without a layout conversion. Only the
// direct DPU write path is qualified for depthwise CBUF reuse. This is a
// conservative capability restriction, not a diagnosis of A10053.
pub(crate) fn wrb_compatible(writer: &ScheduledOp, reader: &ScheduledOp) -> bool {
    let (ScheduledOpKind::Conv(w), ScheduledOpKind::Conv(r)) = (&writer.kind, &reader.kind) else {
        return false;
    };
    let (a, b) = (&writer.io, &reader.io);
    a.output_dtype == DType::Int8
        && a.output_layout == (SurfaceLayout::Nc1hwc2 { c2: 16 })
        && !w.depthwise
        && !w.is_deconv
        && !r.is_deconv
        && a.output_index == b.input_index
        && a.output_layout == b.input_layout
        && a.output_dtype == b.input_dtype
        && [a.output_width, a.output_height, a.output_channels]
            == [b.input_width, b.input_height, b.input_channels]
        && r.in_byte_offset == 0
        && r.in_ch_offset == 0
        && (!r.depthwise || (w.lut_id.is_none() && a.output_channels <= 16))
}
