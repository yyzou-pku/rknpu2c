// SPDX-License-Identifier: AGPL-3.0-only
//! Fast coefficient packing for constant-weight INT8 depthwise convolutions
//! (in particular, Graph IR average-pool lowering). Every full 16-channel group
//! shares the same 4-byte packed tap pattern `[127, 127, 0, 0]` and bias correction.

use super::coefs::{align_up, coef_table_bytes, scale_table_bytes, ConvCoefParams};

/// Repeating 4-byte F3 packed tap pattern for constant-127 INT8 depthwise filters.
pub const TAPS: [u8; 4] = [127, 127, 0, 0];

/// Pack biases and per-channel scales for a constant-127 INT8 depthwise convolution
/// in O(C) time, returning `None` if `p` does not match the uniform-depthwise pattern.
pub fn uniform_depthwise(p: &ConvCoefParams<'_>) -> Option<Vec<u8>> {
    let c = p.out_ch;
    if !p.depthwise
        || p.fp16_io
        || c == 0
        || c % 16 != 0
        || p.in_ch != c
        || p.wt_ic_g != 1
        || !p.wt_signed
        || p.wt_zp != 0
        || p.wt_scales.len() != c
        || p.biases_i32.len() != c
        || p.weights_oihw.len() != c * p.kw * p.kh
    {
        return None;
    }
    let scale = p.wt_scales[0];
    if !scale.is_finite()
        || scale <= 0.0
        || p.wt_scales.iter().any(|&v| v != scale)
        || p.biases_i32.iter().any(|&v| v != 0)
        || p.weights_oihw.iter().any(|&v| v != 127)
    {
        return None;
    }
    let table = coef_table_bytes(true, c);
    let scales = scale_table_bytes(c);
    let mut bias = vec![0; align_up(table + scales + 64, 64) + 64];
    let zp = if p.in_signed { p.in_zp } else { p.in_zp - 128 };
    let correction = (-(zp as i64) * 127 * (p.kh * p.kw) as i64) as i32;
    let mut block = [0u8; 48];
    for v in block[..32].chunks_exact_mut(4) {
        v.copy_from_slice(&correction.to_le_bytes());
    }
    for v in block[32..].chunks_exact_mut(2) {
        v.copy_from_slice(&16384i16.to_le_bytes());
    }
    for group in bias[..c / 8 * 48].chunks_exact_mut(48) {
        group.copy_from_slice(&block);
    }
    let sc = half::f16::from_f32(scale).to_le_bytes();
    for v in bias[table..table + scales].chunks_exact_mut(2) {
        v.copy_from_slice(&sc);
    }
    bias[table + scales..table + scales + 4].copy_from_slice(&0x0e0eu32.to_le_bytes());
    Some(bias)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::coefs::{pack_biases_f3, pack_weights_f3};

    #[test]
    fn exact_pool_coefficients() {
        for (c, kh, kw, zp) in [
            (16, 1, 1, -128),
            (96, 3, 7, 18),
            (128, 13, 17, 0),
            (384, 1, 29, 127),
        ] {
            let sc = (1.0 / (kh * kw) as f32) / 127.0;
            let p = ConvCoefParams {
                in_ch: c,
                out_ch: c,
                kh,
                kw,
                tight_rgb: false,
                depthwise: true,
                fp16_io: false,
                in_scale: 0.02,
                in_zp: zp,
                in_signed: true,
                out_scale: 0.1,
                wt_scale: sc,
                wt_scales: &vec![sc; c],
                wt_zp: 0,
                wt_signed: true,
                wt_ic_g: 1,
                weights_oihw: &vec![127; c * kw * kh],
                biases_i32: &vec![0; c],
            };
            let w = TAPS.repeat(c * kh * kw / 2);
            let b = uniform_depthwise(&p).unwrap();
            assert_eq!(w, pack_weights_f3(&p));
            assert_eq!(b, pack_biases_f3(&p));
            assert!(uniform_depthwise(&ConvCoefParams {
                weights_oihw: &vec![126; c * kw * kh],
                ..p
            })
            .is_none());
        }
    }
}
