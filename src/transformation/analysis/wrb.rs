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
    let out_atoms = a.output_channels.div_ceil(16);
    // RV1126B NBUF_WRB (`wrb_cfg.bit1`) only supports 1-atom CBUF packing when the
    // entire intermediate tensor has <= 16 channels (`out_atoms == 1`). For tensors
    // with > 16 channels and a trailing 1-atom remainder (`out_atoms % 4 == 1`, e.g.
    // 65..=80 or 129..=144), hardware silently corrupts the trailing 16-channel atom.
    let wrb_tail_ok = out_atoms == 1 || out_atoms % 4 != 1;
    a.output_dtype == DType::Int8
        && a.output_layout == (SurfaceLayout::Nc1hwc2 { c2: 16 })
        && wrb_tail_ok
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::ActKind;
    use crate::ir::schedule::TensorIoMeta;

    fn dummy_conv_op(in_idx: usize, out_idx: usize, in_c: u32, out_c: u32) -> ScheduledOp {
        ScheduledOp::new(
            TensorIoMeta {
                input_index: in_idx,
                output_index: out_idx,
                input_width: 8,
                input_height: 8,
                input_channels: in_c,
                output_width: 8,
                output_height: 8,
                output_channels: out_c,
                input_dtype: DType::Int8,
                output_dtype: DType::Int8,
                input_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
                output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
                input_scale: 0.05,
                input_zp: 0,
                input_signed: true,
                output_scale: 0.05,
                output_zp: 0,
                output_signed: true,
            },
            ScheduledOpKind::Conv(ConvDesc {
                is_deconv: false,
                depthwise: false,
                pads: [1, 1, 1, 1],
                act: ActKind::None,
                weights_width: 3,
                weights_height: 3,
                stride_y: 1,
                stride_x: 1,
                weights_scale: 0.02,
                bn_offset: 0,
                lut_id: None,
                ew_add: None,
                in_ch_offset: 0,
                in_byte_offset: 0,
                dynamic_weight: None,
                wrb_out: None,
                wrb_in: None,
                input_norm: None,
            }),
        )
    }

    #[test]
    fn wrb_rejects_trailing_single_atom_above_16_channels() {
        for c in [1u32, 8, 16, 17, 32, 33, 48, 49, 64, 81, 96, 128, 145] {
            let w = dummy_conv_op(0, 1, 32, c);
            let r = dummy_conv_op(1, 2, c, 32);
            assert!(wrb_compatible(&w, &r), "expected WRB compatible for c={c}");
        }
        for c in [65u32, 66, 68, 80, 129, 130, 144, 193, 208] {
            let w = dummy_conv_op(0, 1, 32, c);
            let r = dummy_conv_op(1, 2, c, 32);
            assert!(
                !wrb_compatible(&w, &r),
                "expected WRB rejected for trailing 1-atom channel count c={c}"
            );
        }
    }
}
