// SPDX-License-Identifier: AGPL-3.0-only
//! Spatial factoring and physical surface footprints.

use super::cbuf::FEATURE_ATOMIC_SIZE;
use crate::ir::graph::DType;

/// Factor a flattened 1D spatial length `L` into `(H, W)` with `H * W == L`,
/// `H <= 8192`, `W <= 8192` (and preferring `W <= 256` for CBUF row-tiling efficiency).
/// In NC1HWC2, `[1, C, H, W]` and `[1, C, 1, H*W]` have identical memory layout `[C1, H*W, 16]`.
pub fn factor_spatial_len(l: usize) -> (u32, u32) {
    if l <= 32 {
        return (1, l.max(1) as u32);
    }
    // RV1126B CNA tiles strictly along H (rows), never along W. Keep W <= 32 so even
    // wide Transformer MLP layers (IC = 2048..4096) never overflow a single CBUF row!
    // Examples: 1000 -> 40x25, 400 -> 20x20, 8400 -> 280x30, 4200 -> 140x30, 256 -> 8x32.
    for w in (1..=32).rev() {
        if l % w == 0 {
            let h = l / w;
            if h <= 4096 {
                return (h as u32, w as u32);
            }
        }
    }
    for w in (33..=256).rev() {
        if l % w == 0 {
            let h = l / w;
            if h <= 4096 {
                return (h as u32, w as u32);
            }
        }
    }
    // Fallback: balanced divisor with h, w <= 8192.
    let mut best = (1usize, l);
    let mut best_max = l;
    let mut w = 2usize;
    while w * w <= l {
        if l % w == 0 {
            let h = l / w;
            if h <= 8192 && w <= 8192 && h.max(w) < best_max {
                best = (h, w);
                best_max = h.max(w);
            }
        }
        w += 1;
    }
    (best.0 as u32, best.1 as u32)
}

#[inline]
pub(crate) fn nc1hwc2_bytes(h: u32, w: u32, c: u32, dtype: DType) -> usize {
    // RV1126B FP16 I8->FP16 / 2-surface FP16 WDMA writes in pairs of 8-ch surfaces
    // (16 channels = 2 FP16 surfaces per INT8 surface), so pad odd FP16 c1 to even
    // to prevent 1-surface scratch buffer overflows into adjacent live tensors.
    let c1 = if dtype == DType::Fp16 {
        (c as usize).div_ceil(8).next_multiple_of(2)
    } else {
        (c as usize).div_ceil(FEATURE_ATOMIC_SIZE as usize)
    };
    (w as usize) * (h as usize) * c1 * (FEATURE_ATOMIC_SIZE as usize)
}
