// SPDX-License-Identifier: AGPL-3.0-only
//! CNA input modes and physical weight fetch sizes.

use crate::ir::graph::DType;
use crate::ir::schedule::{self, ConvDesc, TensorIoMeta};

pub(crate) fn is_fc_3x3_rgb(io: &TensorIoMeta, c: &ConvDesc) -> bool {
    io.input_dtype != DType::Fp16 && schedule::is_fc_3x3_rgb(io, c)
}
pub(crate) fn is_fc_4x4_rgb(io: &TensorIoMeta, c: &ConvDesc) -> bool {
    io.input_dtype != DType::Fp16 && schedule::is_fc_4x4_rgb(io, c)
}
pub(crate) fn is_tight_rgb_conv(io: &TensorIoMeta, c: &ConvDesc) -> bool {
    is_fc_3x3_rgb(io, c) || is_fc_4x4_rgb(io, c)
}

pub(crate) fn is_fp16_single_channel_stem(io: &TensorIoMeta, c: &ConvDesc) -> bool {
    io.input_dtype == DType::Fp16
        && io.output_dtype == DType::Fp16
        && !c.is_deconv
        && !c.depthwise
        && io.input_channels == 1
        && io.input_width > 0
        && io.input_width % 8 == 0
        && u64::from(io.input_height) * u64::from(io.input_width / 8) <= 4096
        && [c.weights_width, c.weights_height, c.stride_x, c.stride_y] == [3, 3, 2, 2]
}

pub(crate) fn fetch_bytes(io: &TensorIoMeta, c: &ConvDesc) -> u64 {
    let oc = u64::from(io.output_channels);
    let ic = if io.input_dtype == DType::Fp16 && !c.depthwise {
        crate::backend::coefs::fp16_wt_ic_aligned(io.input_channels as usize) as u64
    } else {
        u64::from(io.input_channels).next_multiple_of(16)
    };
    let k = u64::from(c.weights_height) * u64::from(c.weights_width);
    if is_fc_4x4_rgb(io, c) {
        64 * oc.next_multiple_of(2)
    } else if is_fc_3x3_rgb(io, c) {
        48 * oc.next_multiple_of(32)
    } else if is_fp16_single_channel_stem(io, c) {
        72 * oc.next_multiple_of(16)
    } else if c.depthwise {
        k * ic * 2
    } else {
        k * ic * oc.next_multiple_of(2) * io.input_dtype.byte_width() as u64
    }
}
