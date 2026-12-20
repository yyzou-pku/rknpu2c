// SPDX-License-Identifier: AGPL-3.0-only
//! Lossless 2-lane hardware weight compressor for RV1126B (RKNPU F3) CNA DCOMP.
//!
//! Each packed weight buffer is split byte-interleaved into two independent lanes
//! (`raw[0::2]` and `raw[1::2]`). Each lane subtracts its modal byte value, groups
//! residuals into 8-byte blocks with minimal sign-magnitude bit-width `bw in 0..=7`,
//! and packs blocks using a fixed 8-symbol canonical prefix code with a 16-byte
//! lane header and 64-byte lane alignment.

use serde::{Deserialize, Serialize};

/// Hardware DCOMP register parameters for a compressed weight buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DcompMeta {
    pub ctrl: u32,
    pub regnum: u32,
    pub amount0: u32,
    pub amount1: u32,
}

/// Output of RV1126B 2-lane lossless weight compression.
pub struct CompressedWeights {
    pub data: Vec<u8>,
    pub meta: DcompMeta,
}

/// Fixed 8-symbol LSB-first canonical prefix code table `(code, bit_len)` for ranks 0..8.
const PREFIX_CODES: [(u32, u32); 8] = [
    (0b00, 2),    // rank 0
    (0b01, 2),    // rank 1
    (0b111, 3),   // rank 2
    (0b011, 3),   // rank 3
    (0b110, 3),   // rank 4
    (0b1010, 4),  // rank 5
    (0b10010, 5), // rank 6
    (0b00010, 5), // rank 7
];

const HEADER_BYTES: usize = 16;
const BUS_BYTES: usize = 16;
const LANE_ALIGN_WORDS: usize = 16; // 64 bytes

#[inline]
fn write_bits_lsb(buf: &mut [u8], bitpos: &mut usize, val: u32, nbits: u32) {
    if nbits == 0 {
        return;
    }
    let bp = *bitpos;
    let byte_idx = bp >> 3;
    let bit_off = bp & 7;
    let masked = (val as u64) & ((1u64 << nbits) - 1);
    let shifted = masked << bit_off;
    let total_bytes = (bit_off + nbits as usize).div_ceil(8);
    for i in 0..total_bytes {
        buf[byte_idx + i] |= ((shifted >> (i * 8)) & 0xff) as u8;
    }
    *bitpos = bp + nbits as usize;
}

fn encode_lane_f3(lane: &[u8]) -> (Vec<u8>, u32) {
    debug_assert_eq!(lane.len() % 8, 0);

    // 1. Find modal byte value.
    let mut hist = [0u32; 256];
    for &b in lane {
        hist[b as usize] += 1;
    }
    let mut mode: u8 = 0;
    let mut best_cnt = hist[0];
    for (v, &cnt) in hist.iter().enumerate().skip(1) {
        if cnt > best_cnt {
            best_cnt = cnt;
            mode = v as u8;
        }
    }

    // 2. Subtract mode and count 8-byte block bit-widths.
    let mut delta = vec![0i8; lane.len()];
    for (dst, &src) in delta.iter_mut().zip(lane.iter()) {
        *dst = src.wrapping_sub(mode) as i8;
    }

    let mut bw_hist = [0u32; 8];
    for block in delta.chunks_exact(8) {
        let mut or_mag = 0u8;
        for &d in block {
            or_mag |= (d ^ (d >> 7)) as u8;
        }
        let bw = if or_mag == 0 {
            0
        } else {
            (8 - or_mag.leading_zeros()) as usize
        };
        bw_hist[bw] += 1;
    }

    // 3. Rank bit-widths by descending frequency.
    let mut rank_to_bw: [u8; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
    rank_to_bw.sort_by(|&a, &b| bw_hist[b as usize].cmp(&bw_hist[a as usize]));
    let mut bw_to_rank = [0usize; 8];
    for (rank, &bw) in rank_to_bw.iter().enumerate() {
        bw_to_rank[bw as usize] = rank;
    }

    // 4. Compute exact encoded bit length, DCOMP beat count, and 64-byte-aligned stride.
    let mut total_bits: usize = HEADER_BYTES * 8;
    for (bw, &cnt) in bw_hist.iter().enumerate() {
        let (_, code_len) = PREFIX_CODES[bw_to_rank[bw]];
        total_bits += (cnt as usize) * (code_len as usize + 8 + 8 * bw);
    }
    let total_words = total_bits.div_ceil(32);
    let unpadded_bytes = total_words * 4;
    let dcomp_amount = (unpadded_bytes.div_ceil(BUS_BYTES) - 1) as u32;
    let stride_words = total_words.div_ceil(LANE_ALIGN_WORDS) * LANE_ALIGN_WORDS;
    let stride_bytes = stride_words * 4;

    // 5. Write 16-byte header + LSB-first block bitstream.
    let mut out = vec![0u8; stride_bytes];
    let neg_mode = -(mode as i8 as i32);
    out[0..4].copy_from_slice(&neg_mode.to_le_bytes());
    let mut lut_word = 0u32;
    for (rank, &bw) in rank_to_bw.iter().enumerate() {
        lut_word |= ((bw as u32) & 0x0f) << (rank * 4);
    }
    out[4..8].copy_from_slice(&lut_word.to_le_bytes());

    let mut bitpos = HEADER_BYTES * 8;
    for block in delta.chunks_exact(8) {
        let mut mags = [0u8; 8];
        let mut signs: u32 = 0;
        let mut or_mag = 0u8;
        for (i, &d) in block.iter().enumerate() {
            let m = (d ^ (d >> 7)) as u8;
            mags[i] = m;
            or_mag |= m;
            signs |= (((d as u8) >> 7) as u32) << i;
        }
        let bw = if or_mag == 0 {
            0
        } else {
            (8 - or_mag.leading_zeros()) as usize
        };
        let (code, code_len) = PREFIX_CODES[bw_to_rank[bw]];
        write_bits_lsb(&mut out, &mut bitpos, code, code_len);
        write_bits_lsb(&mut out, &mut bitpos, signs, 8);
        if bw > 0 {
            for &m in &mags {
                write_bits_lsb(&mut out, &mut bitpos, m as u32, bw as u32);
            }
        }
    }
    debug_assert_eq!(bitpos, total_bits);
    (out, dcomp_amount)
}

/// Compress a packed RV1126B hardware weight buffer into the 2-lane DCOMP format.
///
/// Returns `None` if the input is empty or compression does not strictly reduce
/// the total byte size.
pub fn compress_weights_f3(raw: &[u8]) -> Option<CompressedWeights> {
    if raw.is_empty() {
        return None;
    }
    let padded_len = raw.len().div_ceil(16) * 16;
    let lane_len = padded_len / 2;
    let mut lane0 = Vec::with_capacity(lane_len);
    let mut lane1 = Vec::with_capacity(lane_len);
    for i in (0..padded_len).step_by(2) {
        lane0.push(if i < raw.len() { raw[i] } else { 0 });
        lane1.push(if i + 1 < raw.len() { raw[i + 1] } else { 0 });
    }

    let (mut data, amount0) = encode_lane_f3(&lane0);
    let (lane1_buf, amount1) = encode_lane_f3(&lane1);
    data.extend_from_slice(&lane1_buf);

    if data.len() >= raw.len() {
        return None;
    }

    Some(CompressedWeights {
        data,
        meta: DcompMeta {
            ctrl: 5,
            regnum: 5,
            amount0,
            amount1,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_bits_lsb(buf: &[u8], bitpos: &mut usize, nbits: u32) -> u32 {
        if nbits == 0 {
            return 0;
        }
        let bp = *bitpos;
        let byte_idx = bp >> 3;
        let bit_off = bp & 7;
        let mut word = 0u64;
        let avail = (buf.len() - byte_idx).min(8);
        for i in 0..avail {
            word |= (buf[byte_idx + i] as u64) << (i * 8);
        }
        *bitpos = bp + nbits as usize;
        ((word >> bit_off) & ((1u64 << nbits) - 1)) as u32
    }

    fn decode_lane_f3(buf: &[u8], out_len: usize) -> Vec<u8> {
        let neg_mode = i32::from_le_bytes(buf[0..4].try_into().unwrap());
        let mode = (-neg_mode) as i8 as u8;
        let lut_word = u32::from_le_bytes(buf[4..8].try_into().unwrap());
        let mut rank_to_bw = [0u32; 8];
        for r in 0..8 {
            rank_to_bw[r] = (lut_word >> (r * 4)) & 0x0f;
        }
        let mut out = Vec::with_capacity(out_len);
        let mut bitpos = HEADER_BYTES * 8;
        while out.len() < out_len {
            let c3 = read_bits_lsb(buf, &mut bitpos, 3);
            let mut signs = [0u32; 8];
            let mut s_start = 0usize;
            let rank = match c3 {
                0 => {
                    signs[0] = 0;
                    s_start = 1;
                    0
                }
                1 => {
                    signs[0] = 0;
                    s_start = 1;
                    1
                }
                4 => {
                    signs[0] = 1;
                    s_start = 1;
                    0
                }
                5 => {
                    signs[0] = 1;
                    s_start = 1;
                    1
                }
                7 => 2,
                3 => 3,
                6 => 4,
                2 => match read_bits_lsb(buf, &mut bitpos, 2) {
                    1 => {
                        signs[0] = 0;
                        s_start = 1;
                        5
                    }
                    3 => {
                        signs[0] = 1;
                        s_start = 1;
                        5
                    }
                    2 => 6,
                    _ => 7,
                },
                _ => unreachable!(),
            };
            let bw = rank_to_bw[rank];
            for s in signs.iter_mut().skip(s_start) {
                *s = read_bits_lsb(buf, &mut bitpos, 1);
            }
            for &s in &signs {
                let mag = read_bits_lsb(buf, &mut bitpos, bw) as u8;
                let d = if s != 0 { !mag } else { mag };
                out.push(d.wrapping_add(mode));
            }
        }
        out.truncate(out_len);
        out
    }

    fn decompress_weights_f3(cw: &CompressedWeights, orig_len: usize) -> Vec<u8> {
        let padded_len = orig_len.div_ceil(16) * 16;
        let lane_len = padded_len / 2;
        let l0_stride = ((cw.meta.amount0 as usize + 1) * BUS_BYTES).div_ceil(64) * 64;
        let l0 = decode_lane_f3(&cw.data[..l0_stride], lane_len);
        let l1 = decode_lane_f3(&cw.data[l0_stride..], lane_len);
        let mut out = vec![0u8; padded_len];
        for i in 0..lane_len {
            out[2 * i] = l0[i];
            out[2 * i + 1] = l1[i];
        }
        out.truncate(orig_len);
        out
    }

    #[test]
    fn roundtrip_sparse_and_peaked_weights() {
        let mut raw = vec![0u8; 4096];
        let mut state: u32 = 0x1234_5678;
        for b in &mut raw {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let r = (state >> 24) as u8;
            *b = if r < 180 {
                0
            } else if r < 230 {
                ((state >> 16) as i8 % 4) as u8
            } else {
                ((state >> 8) as i8 % 32) as u8
            };
        }
        let cw = compress_weights_f3(&raw).expect("peaked weights should compress");
        assert!(cw.data.len() < raw.len());
        assert_eq!(cw.meta.ctrl, 5);
        assert_eq!(cw.meta.regnum, 5);
        let decoded = decompress_weights_f3(&cw, raw.len());
        assert_eq!(decoded, raw);
    }

    #[test]
    fn roundtrip_nonzero_mode_and_all_bitwidths() {
        let mut raw = vec![42u8; 2048];
        for i in (0..raw.len()).step_by(17) {
            raw[i] = (42i16 + ((i % 255) as i16 - 127)) as u8;
        }
        let cw = compress_weights_f3(&raw).expect("modal weights should compress");
        assert!(cw.data.len() < raw.len());
        let decoded = decompress_weights_f3(&cw, raw.len());
        assert_eq!(decoded, raw);
    }

    #[test]
    fn skips_incompressible_random_weights() {
        let mut raw = vec![0u8; 256];
        let mut state: u32 = 0xdead_beef;
        for b in &mut raw {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (state >> 24) as u8;
        }
        assert!(compress_weights_f3(&raw).is_none());
    }
}
