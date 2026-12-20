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
