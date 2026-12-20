// SPDX-License-Identifier: AGPL-3.0-only
//! RV1126B (RKNPU F3) weight, bias, and requantization coefficient packing.
//!
//! Consumes native ONNX `[OC, IC_per_group, KH, KW]` weight buffers directly (zero transpose).

use half::f16;

const FEATURE_ATOMIC_SIZE: usize = 16;
const WEIGHT_ATOMIC_SIZE: usize = 32;

#[inline]
pub fn align_up(x: usize, a: usize) -> usize {
    (x + (a - 1)) & !(a - 1)
}

#[inline]
pub fn coef_table_bytes(depthwise: bool, output_channels: usize) -> usize {
    let groups = output_channels.div_ceil(8);
    if !depthwise {
        groups * 64
    } else {
        groups * 2 * 48
    }
}

#[inline]
pub fn scale_table_bytes(output_channels: usize) -> usize {
    align_up(output_channels, 8) * 2
}

pub struct ConvCoefParams<'a> {
    pub tight_rgb: bool,
    pub in_ch: usize,
    pub out_ch: usize,
    pub kh: usize,
    pub kw: usize,
    pub depthwise: bool,
    pub fp16_io: bool,
    pub in_scale: f32,
    pub in_zp: i32,
    pub in_signed: bool,
    pub out_scale: f32,
    pub wt_scale: f32,
    pub wt_scales: &'a [f32],
    pub wt_zp: i32,
    pub wt_signed: bool,
    pub wt_ic_g: usize,
    pub weights_oihw: &'a [u8],
    pub biases_i32: &'a [i32],
}

impl<'a> ConvCoefParams<'a> {
    #[inline]
    fn w_at(&self, oc: usize, ic: usize, ky: usize, kx: usize) -> u8 {
        self.weights_oihw[((oc * self.wt_ic_g + ic) * self.kh + ky) * self.kw + kx]
    }

    fn weight_sum(&self, oc: usize) -> i32 {
        if self.weights_oihw.is_empty() {
            return 0;
        }
        let mut sum: i32 = 0;
        if self.depthwise {
            for ky in 0..self.kh {
                for kx in 0..self.kw {
                    let b = self.w_at(oc, 0, ky, kx);
                    let wv = if self.wt_signed { (b as i8) as i32 } else { b as i32 };
                    sum += wv - self.wt_zp;
                }
            }
        } else {
            for ky in 0..self.kh {
                for kx in 0..self.kw {
                    for ic in 0..self.in_ch {
                        let b = self.w_at(oc, ic, ky, kx);
                        let wv = if self.wt_signed { (b as i8) as i32 } else { b as i32 };
                        sum += wv - self.wt_zp;
                    }
                }
            }
        }
        sum
    }
}

/// Packs ONNX OIHW weights into the RV1126B (RKNPU F3) CBUF weight layout.
pub fn pack_weights_f3(p: &ConvCoefParams<'_>) -> Vec<u8> {
    let wt_sub: u8 = if p.wt_signed { 0 } else { 0x80 };
    let pad_sub: u8 = if p.wt_signed { 0 } else { 0x80 };

    // 1. 1-channel FP16 first conv
    if p.fp16_io && !p.depthwise && p.in_ch == 1 {
        let oc_pad = align_up(p.out_ch, 16);
        let n_u16 = p.kw * p.kh * oc_pad * 4;
        let mut out = vec![0u8; n_u16 * 2];
        let inv_out_sc = 1.0f32 / p.out_scale;
        for ky in 0..p.kh {
            for kx in 0..p.kw {
                for oc in 0..oc_pad {
                    let v = if oc < p.out_ch {
                        let sc = if !p.wt_scales.is_empty() { p.wt_scales[oc] } else { p.wt_scale };
                        let b = p.w_at(oc, 0, ky, kx);
                        let wv = if p.wt_signed { (b as i8) as i32 } else { b as i32 - p.wt_zp };
                        (wv as f32) * sc * inv_out_sc
                    } else {
                        0.0f32
                    };
                    let idx = ((ky * p.kw + kx) * oc_pad + oc) * 4;
                    let h = f16::from_f32(v).to_le_bytes();
                    out[idx * 2] = h[0];
                    out[idx * 2 + 1] = h[1];
                }
            }
        }
        return out;
    }

    // 2. Depthwise conv (channel groups of 64, 16-aligned channels)
    if p.depthwise {
        let channels = align_up(p.in_ch, FEATURE_ATOMIC_SIZE);
        let npos = p.kw * p.kh;
        let weights_size = channels * 2 * npos;
        let mut out = vec![0u8; weights_size];
        let pad: u8 = if p.wt_signed { 0 } else { (p.wt_zp as u8).wrapping_sub(0x80) };
        let zplane: u8 = if p.wt_signed { 0 } else { (-(pad as i8)) as u8 };
        let group = channels.min(64);

        let mut c0 = 0;
        while c0 < channels {
            let gc = group.min(channels - c0);
            let block = gc.div_ceil(2) * 4;
            let gbase = (c0 * 2) * npos;
            for ky in 0..p.kh {
                for kx in 0..p.kw {
                    let pos = ky * p.kw + kx;
                    let blk = gbase + pos * block;
                    let mut n = 0;
                    for g in 0..gc.div_ceil(2) {
                        for s in 0..2 {
                            let c = c0 + g * 2 + s;
                            out[blk + n] = if c < p.in_ch {
                                p.w_at(c, 0, ky, kx).wrapping_sub(wt_sub)
                            } else {
                                pad
                            };
                            n += 1;
                        }
                        out[blk + n] = zplane;
                        n += 1;
                        out[blk + n] = zplane;
                        n += 1;
                    }
                }
            }
            c0 += group;
        }
        return out;
    }

    // 3. First-conv 3-channel tight RGB (4x4 stride-4 or 3x3 stride-2 stem)
    if p.tight_rgb {
        let is_fc_4x4 = p.kw == 4;
        // RV1126B 3-channel 3x3 stride-2 first-conv pads OC to a multiple of 32 (e.g. 24 -> 32).
        let oc_n = if is_fc_4x4 {
            align_up(p.out_ch, 2)
        } else {
            align_up(p.out_ch, 32)
        };
        let weights_size = if is_fc_4x4 {
            p.kw * p.kh * oc_n * 4
        } else {
            p.kh * oc_n * 16
        };
        let pad: u8 = if p.wt_signed { p.wt_zp as u8 } else { (p.wt_zp as u8).wrapping_sub(0x80) };
        let mut out = vec![pad; weights_size];
        for ky in 0..p.kh {
            for kx in 0..p.kw {
                for oc in 0..p.out_ch {
                    let base = if is_fc_4x4 {
                        let oc1 = oc / WEIGHT_ATOMIC_SIZE;
                        let oc2 = oc % WEIGHT_ATOMIC_SIZE;
                        let ogsz = (oc_n - oc1 * WEIGHT_ATOMIC_SIZE).min(WEIGHT_ATOMIC_SIZE);
                        oc1 * (p.kw * p.kh * WEIGHT_ATOMIC_SIZE * 4)
                            + (ky * p.kw + kx) * (ogsz * 4)
                            + oc2 * 4
                    } else {
                        let oc1 = oc / WEIGHT_ATOMIC_SIZE;
                        let oc2 = oc % WEIGHT_ATOMIC_SIZE;
                        oc1 * (p.kh * WEIGHT_ATOMIC_SIZE * 16)
                            + ky * (WEIGHT_ATOMIC_SIZE * 16)
                            + oc2 * 16
                            + kx * 4
                    };
                    for ic in 0..3 {
                        out[base + ic] = if ic < p.in_ch {
                            let w = p.w_at(oc, ic, ky, kx);
                            if p.wt_signed { w } else { w.wrapping_sub(0x80) }
                        } else {
                            pad
                        };
                    }
                    out[base + 3] = pad;
                }
            }
        }
        return out;
    }

    // 4. Pointwise 1x1 conv: 32x32 tiles [oc/32][ic/32][oc%32][ic%32]
    let is_pointwise = p.kw == 1 && p.kh == 1 && p.in_ch > 4;
    if is_pointwise {
        let ic_n = align_up(p.in_ch, FEATURE_ATOMIC_SIZE);
        let oc_n = align_up(p.out_ch, 2);
        let mut out = vec![0u8; oc_n * ic_n];
        let w_pad: u8 = if p.wt_signed { p.wt_zp as u8 } else { (p.wt_zp as u8).wrapping_sub(0x80) };
        for oc in 0..oc_n {
            let og = oc / WEIGHT_ATOMIC_SIZE;
            let ogsz = (oc_n - og * WEIGHT_ATOMIC_SIZE).min(WEIGHT_ATOMIC_SIZE);
            for ic in 0..ic_n {
                let ig = ic / WEIGHT_ATOMIC_SIZE;
                let igsz = (ic_n - ig * WEIGHT_ATOMIC_SIZE).min(WEIGHT_ATOMIC_SIZE);
                let n = og * WEIGHT_ATOMIC_SIZE * ic_n
                    + ig * WEIGHT_ATOMIC_SIZE * ogsz
                    + (oc % WEIGHT_ATOMIC_SIZE) * igsz
                    + (ic % WEIGHT_ATOMIC_SIZE);
                out[n] = if oc < p.out_ch && ic < p.in_ch {
                    let w = p.w_at(oc, ic, 0, 0);
                    if p.wt_signed { w } else { w.wrapping_sub(0x80) }
                } else {
                    w_pad
                };
            }
        }
        return out;
    }

    // 5. Generic standard conv (k > 1, ic > 4)
    let ic_aligned = align_up(p.in_ch, FEATURE_ATOMIC_SIZE);
    let oc_aligned = align_up(p.out_ch, 2);
    let weights_size = p.kw * p.kh * oc_aligned * ic_aligned;
    let mut out = vec![0u8; weights_size];
    let ic_groups = WEIGHT_ATOMIC_SIZE;
    let ic1_cnt = ic_aligned.div_ceil(ic_groups);
    let oc1_cnt = oc_aligned.div_ceil(WEIGHT_ATOMIC_SIZE);

    let mut n = 0;
    for oc1 in 0..oc1_cnt {
        let oc2_cnt = (oc_aligned - oc1 * WEIGHT_ATOMIC_SIZE).min(WEIGHT_ATOMIC_SIZE);
        for ic1 in 0..ic1_cnt {
            let ic2_cnt = (ic_aligned - ic1 * ic_groups).min(ic_groups);
            for xy in 0..(p.kw * p.kh) {
                let ky = xy / p.kw;
                let kx = xy % p.kw;
                for oc2 in 0..oc2_cnt {
                    let oc = oc1 * WEIGHT_ATOMIC_SIZE + oc2;
                    for ic2 in 0..ic2_cnt {
                        let ic = ic1 * ic_groups + ic2;
                        out[n] = if oc >= p.out_ch {
                            0
                        } else if ic >= p.in_ch {
                            (p.wt_zp as u8).wrapping_sub(pad_sub)
                        } else {
                            p.w_at(oc, ic, ky, kx).wrapping_sub(wt_sub)
                        };
                        n += 1;
                    }
                }
            }
        }
    }
    debug_assert_eq!(n, weights_size);
    out
}

/// Packs biases + per-channel A/B/C 14-bit requant table + FP16 scale table + 0x0E0E op2.
pub fn pack_biases_f3(p: &ConvCoefParams<'_>) -> Vec<u8> {
    // 1. 1-channel FP16 first conv: plain FP32 bias vector
    if p.fp16_io && !p.depthwise && p.in_ch == 1 {
        let oc_pad = align_up(p.out_ch, 16);
        let mut out = vec![0u8; oc_pad * 4];
        let inv_out_sc = 1.0f32 / p.out_scale;
        for oc in 0..p.out_ch {
            let sc = if !p.wt_scales.is_empty() { p.wt_scales[oc] } else { p.wt_scale };
            let fb = (p.biases_i32[oc] as f32) * p.in_scale * sc * inv_out_sc;
            out[oc * 4..oc * 4 + 4].copy_from_slice(&fb.to_le_bytes());
        }
        return out;
    }

    // 2. Standard F2/F3 DPU Misc table: [A/B/C table][fp16 weight scales][0x0E0E op2]
    let table_bytes = coef_table_bytes(p.depthwise, p.out_ch);
    let sc_bytes = scale_table_bytes(p.out_ch);
    let min_needed = align_up(table_bytes + sc_bytes + 64, 64) + 64;
    let bufsize = min_needed.max(align_up(table_bytes + 64, 64));
    let mut b8 = vec![0u8; bufsize];

    let in_zp_hw: i32 = if p.in_signed { p.in_zp } else { p.in_zp - 0x80 };
    let mut max_sc: f32 = 0.0;
    if !p.wt_scales.is_empty() {
        for oc in 0..p.out_ch {
            if p.wt_scales[oc] > max_sc {
                max_sc = p.wt_scales[oc];
            }
        }
    }
    if max_sc <= 0.0 {
        max_sc = 1.0;
    }

    if p.depthwise {
        for oc in 0..p.out_ch {
            let sw = p.weight_sum(oc);
            let g = oc / 8;
            let i = oc % 8;
            let rel = if !p.wt_scales.is_empty() { p.wt_scales[oc] / max_sc } else { 1.0 };
            let c_exact = 16384.0f64 * (rel as f64);
            let c = (c_exact + 0.5).clamp(1.0, 16384.0) as i16;
            // Compensate bias for integer rounding of c so dead/small-scale channels keep exact bias.
            let bias_adj = ((p.biases_i32[oc] as f64) * (c_exact / (c as f64))).round() as i64;
            let a = (bias_adj - (in_zp_hw as i64) * (sw as i64)) as i32;
            let a_off = g * 48 + i * 4;
            let c_off = g * 48 + 32 + i * 2;
            b8[a_off..a_off + 4].copy_from_slice(&a.to_le_bytes());
            b8[c_off..c_off + 2].copy_from_slice(&c.to_le_bytes());
        }
    } else {
        let b_val: i16 = ((if p.wt_signed { 0 } else { 0x80 }) - p.wt_zp) as i16;
        for oc in 0..p.out_ch {
            let sw = p.weight_sum(oc);
            let g = oc / 8;
            let i = oc % 8;
            let rel = if !p.wt_scales.is_empty() { p.wt_scales[oc] / max_sc } else { 1.0 };
            let c_exact = 16384.0f64 * (rel as f64);
            let c = (c_exact + 0.5).clamp(1.0, 16384.0) as i16;
            let bias_adj = ((p.biases_i32[oc] as f64) * (c_exact / (c as f64))).round() as i64;
            let a = (bias_adj - (in_zp_hw as i64) * (sw as i64)) as i32;
            let a_off = g * 64 + i * 4;
            let b_off = g * 64 + 32 + i * 2;
            let c_off = g * 64 + 48 + i * 2;
            b8[a_off..a_off + 4].copy_from_slice(&a.to_le_bytes());
            b8[b_off..b_off + 2].copy_from_slice(&b_val.to_le_bytes());
            b8[c_off..c_off + 2].copy_from_slice(&c.to_le_bytes());
        }
        // Pad partial last group of 8 channels with the last real channel's record.
        if p.out_ch % 8 != 0 {
            let last = p.out_ch - 1;
            let lg = last / 8;
            let li = last % 8;
            let a_last = &b8[lg * 64 + li * 4..lg * 64 + li * 4 + 4].to_vec();
            let b_last = &b8[lg * 64 + 32 + li * 2..lg * 64 + 32 + li * 2 + 2].to_vec();
            let c_last = &b8[lg * 64 + 48 + li * 2..lg * 64 + 48 + li * 2 + 2].to_vec();
            for oc in p.out_ch..align_up(p.out_ch, 8) {
                let g = oc / 8;
                let i = oc % 8;
                b8[g * 64 + i * 4..g * 64 + i * 4 + 4].copy_from_slice(a_last);
                b8[g * 64 + 32 + i * 2..g * 64 + 32 + i * 2 + 2].copy_from_slice(b_last);
                b8[g * 64 + 48 + i * 2..g * 64 + 48 + i * 2 + 2].copy_from_slice(c_last);
            }
        }
    }

    // FP16 weight scale table
    let sc_n = sc_bytes / 2;
    for oc in 0..sc_n {
        let src = oc.min(p.out_ch - 1);
        let w = if !p.wt_scales.is_empty() { p.wt_scales[src] } else { p.wt_scale };
        let h = f16::from_f32(w).to_le_bytes();
        let off = table_bytes + oc * 2;
        b8[off] = h[0];
        b8[off + 1] = h[1];
    }

    // Second operand marker 0x0E0E (14-bit requant shift)
    let op2_off = table_bytes + sc_bytes;
    b8[op2_off..op2_off + 4].copy_from_slice(&0x0e0eu32.to_le_bytes());
    b8
}

/// Effective input-channel stride for RV1126B (F3) FP16 CNA weights.
///
/// FP16 feature surfaces hold 8 channels (`surfs = ceil(in_ch / 8)`). In CBUF,
/// surfaces are grouped in quads of 4 (`32` ch), and the CNA only pads a 3-surface
/// tail (`surfs % 4 == 3`, e.g. `in_ch = 17..=24` -> `32`, `49..=56` -> `64`) up
/// to a full 4-surface quad. A 1-surface tail (`surfs % 4 == 1`, e.g. `in_ch = 33..=40`
/// -> `40`, `65..=72` -> `72`) is NOT padded to 16 channels; padding it to 16 causes
/// every subsequent 16-oc weight group to drift by +4 output channels on silicon.
pub fn fp16_wt_ic_aligned(in_ch: usize) -> usize {
    let surfs = in_ch.div_ceil(8).max(2);
    let eff_surfs = if surfs % 4 == 3 { surfs + 1 } else { surfs };
    eff_surfs * 8
}

/// Pack FP32 OIHW weights into RV1126B (F3) FP16 CBUF layout:
/// - Depthwise: `[oc/32][kh][kw][oc%32]` (`f16`, each group padded to 16 channels)
/// - Normal / 1x1: `[oc/16][ic/32][kh*kw][oc%16][ic%32]`, with `ic` aligned to `fp16_wt_ic_aligned(in_ch)`
pub fn pack_weights_f3_fp16(
    in_ch: usize,
    out_ch: usize,
    kh: usize,
    kw: usize,
    depthwise: bool,
    weights_f32: &[f32],
) -> Vec<u8> {
    if depthwise {
        // Depthwise FP16: [oc/32][kh][kw][oc%32] (each group padded to 16 channels, max 32).
        let oc_aligned = align_up(out_ch, 16);
        let oc_groups = oc_aligned.div_ceil(32);
        let mut out = Vec::with_capacity(align_up(oc_aligned * kh * kw * 2, 64));
        for og in 0..oc_groups {
            let g_sz = (oc_aligned - og * 32).min(32);
            for ky in 0..kh {
                for kx in 0..kw {
                    for o2 in 0..g_sz {
                        let oc = og * 32 + o2;
                        let val = if oc < out_ch {
                            weights_f32[(oc * kh + ky) * kw + kx]
                        } else {
                            0.0f32
                        };
                        out.extend_from_slice(&f16::from_f32(val).to_bits().to_le_bytes());
                    }
                }
            }
        }
        return out;
    }

    // Normal / 1x1 FP16: [oc/16][ic/32][kh*kw][oc%16][ic%32], with ic aligned to fp16_wt_ic_aligned.
    let ic_aligned = fp16_wt_ic_aligned(in_ch);
    let oc_aligned = align_up(out_ch, 2);
    let ic1_cnt = ic_aligned.div_ceil(32);
    let oc1_cnt = oc_aligned.div_ceil(16);
    let mut out = Vec::with_capacity(align_up(oc_aligned * ic_aligned * kh * kw * 2, 64));

    for oc1 in 0..oc1_cnt {
        let oc2_cnt = (oc_aligned - oc1 * 16).min(16);
        for ic1 in 0..ic1_cnt {
            let ic2_cnt = (ic_aligned - ic1 * 32).min(32);
            for xy in 0..(kh * kw) {
                let ky = xy / kw;
                let kx = xy % kw;
                for oc2 in 0..oc2_cnt {
                    let oc = oc1 * 16 + oc2;
                    for ic2 in 0..ic2_cnt {
                        let ic = ic1 * 32 + ic2;
                        let val = if oc < out_ch && ic < in_ch {
                            weights_f32[((oc * in_ch + ic) * kh + ky) * kw + kx]
                        } else {
                            0.0f32
                        };
                        out.extend_from_slice(&f16::from_f32(val).to_bits().to_le_bytes());
                    }
                }
            }
        }
    }
    out
}

/// Pack FP32 biases for RV1126B (F3) FP16 Conv / DWConv.
/// Normal Conv: contiguous `f32[align_up(oc, 16)]`.
/// DWConv: `f32[align_up(oc, 32)]` followed by a 512-byte zeroed BS config table.
pub fn pack_biases_f3_fp16(out_ch: usize, depthwise: bool, biases_f32: &[f32]) -> Vec<u8> {
    let bias_len = if depthwise {
        align_up(out_ch, 32)
    } else {
        align_up(out_ch, 16)
    };
    let bias_bytes = align_up(bias_len * 4, 64);
    let total_bytes = if depthwise { bias_bytes + 512 } else { bias_bytes };
    let mut out = vec![0u8; total_bytes];
    for oc in 0..out_ch {
        let v = biases_f32.get(oc).copied().unwrap_or(0.0f32);
        out[oc * 4..oc * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_weights_f3_odd_oc_partial_last_ic_group_no_oob() {
        // Regression test: odd out_ch combined with in_ch > 16 and 1 <= in_ch % 32 <= 16
        // (where ic_aligned % 32 == 16) previously emitted 32 bytes instead of 16 for the
        // padded oc channel in the final ic1 group, overflowing `out` and panicking.
        for &in_ch in &[33usize, 40, 48, 65] {
            for &out_ch in &[1usize, 3, 5, 17, 31, 33, 35] {
                for &k in &[3usize, 5] {
                    let weights: Vec<u8> = (0..out_ch * in_ch * k * k)
                        .map(|i| ((i * 37 + 11) & 0xff) as u8)
                        .collect();
                    let biases = vec![0i32; out_ch];
                    let p = ConvCoefParams {
                        tight_rgb: false,
                        in_ch,
                        out_ch,
                        kh: k,
                        kw: k,
                        depthwise: false,
                        fp16_io: false,
                        in_scale: 0.01,
                        in_zp: 0,
                        in_signed: true,
                        out_scale: 0.01,
                        wt_scale: 0.01,
                        wt_scales: &[],
                        wt_zp: 0,
                        wt_signed: true,
                        wt_ic_g: in_ch,
                        weights_oihw: &weights,
                        biases_i32: &biases,
                    };
                    let packed = pack_weights_f3(&p);
                    let expected_len = k * k * align_up(out_ch, 2) * align_up(in_ch, 16);
                    assert_eq!(
                        packed.len(),
                        expected_len,
                        "mismatch for in_ch={in_ch} out_ch={out_ch} k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn fp16_wt_ic_aligned_matches_cna_quad_surface_rule() {
        for &(ic, exp) in &[
            (9, 16),
            (16, 16),
            (17, 32),
            (24, 32),
            (32, 32),
            (33, 40),
            (40, 40),
            (41, 48),
            (48, 48),
            (49, 64),
            (56, 64),
            (64, 64),
            (65, 72),
            (72, 72),
        ] {
            assert_eq!(fp16_wt_ic_aligned(ic), exp, "in_ch={ic}");
        }
        // ic=33, oc=57, 1x1 -> oc_aligned=58, ic_aligned=40 -> 58*40*2 = 4640 bytes.
        let w = vec![1.0f32; 57 * 33];
        let packed = pack_weights_f3_fp16(33, 57, 1, 1, false, &w);
        assert_eq!(packed.len(), 58 * 40 * 2);
    }
}
