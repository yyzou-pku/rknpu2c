// SPDX-License-Identifier: AGPL-3.0-only
//! RV1126B (RKNPU F3) CBUF banking and row-window task splitter.

use crate::backend::coefs::align_up;
use crate::transformation::analysis::dpu::{needs_channel_windows, CHANNEL_LIMIT};
use crate::transformation::analysis::cbuf::{cna_entries_per_slice, partition_fits, weight_group_bytes, weight_residency_ok};
use crate::transformation::analysis::cna::{is_fc_3x3_rgb, is_fc_4x4_rgb};
use crate::ir::schedule::{
    ConvDesc, ScheduledOpKind, TensorIoMeta,
};
use crate::target::{SocKind, TargetSpec};

pub use crate::transformation::analysis::cbuf::{entries_per_slice, CBUF_ENTRY_SIZE, FEATURE_ATOMIC_SIZE};

#[derive(Debug, Clone, Default)]
pub struct SplitTask {
    pub num: u32,
    pub input_width: u32,
    pub input_height: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub staged_rows: u32,
    pub input_offset: u32,
    pub output_offset: u32,
    pub cbuf_input_row_start: u32,
    pub cbuf_reuse_row: u32,
    pub input_banks: u32,
    pub weights_banks: u32,
    pub pad_top: u32,
    pub pad_bottom: u32,
    pub pad_left: u32,
    pub pad_right: u32,
}

fn calc_explicit_padding(conv: &ConvDesc) -> (u32, u32, u32, u32) {
    // ONNX pads order is [pad_top, pad_left, pad_bottom, pad_right];
    // return (pad_top, pad_bottom, pad_left, pad_right).
    (conv.pads[0], conv.pads[2], conv.pads[1], conv.pads[3])
}

pub fn split_tasks_f3(
    io: &TensorIoMeta,
    kind: &ScheduledOpKind,
    target: &TargetSpec,
) -> Vec<SplitTask> {
    split_with_data_banks(io, kind, target, None)
}

/// Cost-model candidates share all legality checks and window construction with codegen.
/// An empty result for a requested partition means that it is infeasible.
pub(crate) fn split_with_data_banks(
    io: &TensorIoMeta,
    kind: &ScheduledOpKind,
    target: &TargetSpec,
    requested: Option<u32>,
) -> Vec<SplitTask> {
    if let ScheduledOpKind::Conv(c) = kind {
        if [io.input_width, io.input_height, io.input_channels, io.output_width, io.output_height,
            io.output_channels, c.stride_x, c.stride_y, c.weights_width, c.weights_height].contains(&0)
            || io.output_channels > 8192 {
            return Vec::new();
        }
    }
    let conv = match kind {
        ScheduledOpKind::Concat(c) => {
            let is_fp16 = io.output_dtype == crate::ir::graph::DType::Fp16;
            let atom_ch = if is_fp16 { 8usize } else { FEATURE_ATOMIC_SIZE as usize };
            let elem_bytes = if is_fp16 { 2u32 } else { 1u32 };
            let mut tasks = Vec::with_capacity(c.channels.len());
            let mut ch_off = 0u32;
            for (k, &ch) in c.channels.iter().enumerate() {
                if !c.branch_aliased.get(k).copied().unwrap_or(false) {
                    tasks.push(SplitTask {
                        num: k as u32,
                        input_offset: 0,
                        output_offset: ch_off * elem_bytes * io.output_height * io.output_width,
                        input_banks: ch,
                        ..Default::default()
                    });
                }
                ch_off += align_up(ch as usize, atom_ch) as u32;
            }
            return tasks;
        }
        ScheduledOpKind::SpatialConcat(sc) => {
            // 13-bit channel field caps each DPU task at 512 surfaces (8192 INT8 ch / 4096 FP16 ch).
            let is_fp16 = io.output_dtype == crate::ir::graph::DType::Fp16;
            let elem_bytes = if is_fp16 { 2u32 } else { 1u32 };
            let max_ch = if is_fp16 { 4096u32 } else { 8192u32 };
            let mut tasks = Vec::with_capacity(sc.inputs.len());
            let dst_surf = io.output_height * io.output_width;
            let mut elem_off = 0u32;
            for k in 0..sc.inputs.len() {
                let bh = sc.in_heights[k];
                let bw = sc.in_widths[k];
                let src_surf = bh * bw;
                let mut ch0 = 0u32;
                while ch0 < io.output_channels {
                    let ch_chunk = (io.output_channels - ch0).min(max_ch);
                    tasks.push(SplitTask {
                        num: k as u32,
                        input_width: bw,
                        input_height: bh,
                        output_width: bw,
                        output_height: bh,
                        input_offset: ch0 * elem_bytes * src_surf,
                        output_offset: elem_off * FEATURE_ATOMIC_SIZE + ch0 * elem_bytes * dst_surf,
                        input_banks: ch_chunk,
                        ..Default::default()
                    });
                    ch0 += ch_chunk;
                }
                elem_off += src_surf;
            }
            return tasks;
        }
        ScheduledOpKind::SpatialSlice(ss) => {
            if ss.len == 0 || ss.start.checked_add(ss.len).is_none_or(|end| end > ss.src_surf) {
                return Vec::new();
            }
            let bytes = io.output_dtype.byte_width() as u32;
            let chunk = 8192 / bytes;
            let Some(start) = ss.start.checked_mul(FEATURE_ATOMIC_SIZE) else {
                return Vec::new();
            };
            let mut tasks = Vec::new();
            for ch in (0..io.output_channels).step_by(chunk as usize) {
                let Some(offset) = ch.checked_mul(bytes) else { return Vec::new() };
                let Some(input_offset) = offset.checked_mul(ss.src_surf).and_then(|v| v.checked_add(start))
                    else { return Vec::new() };
                let Some(output_offset) = offset.checked_mul(ss.len) else { return Vec::new() };
                tasks.push(SplitTask {
                    num: tasks.len() as u32,
                    input_width: ss.len,
                    input_height: 1,
                    output_width: ss.len,
                    output_height: 1,
                    input_offset,
                    output_offset,
                    input_banks: chunk.min(io.output_channels - ch),
                    ..Default::default()
                });
            }
            return tasks;
        }
        ScheduledOpKind::AtomTranspose(at) => {
            // 13-bit channel field caps each task at 512 surfaces (8192 channels).
            let mut tasks = Vec::new();
            for k in 0..at.inputs.len() {
                let src_pix_off = at.src_pix_offs.get(k).copied().unwrap_or(0);
                let mut p0 = 0u32;
                while p0 < at.p_in {
                    let p_chunk = (at.p_in - p0).min(512);
                    tasks.push(SplitTask {
                        num: k as u32,
                        input_offset: (src_pix_off + p0) * FEATURE_ATOMIC_SIZE,
                        output_offset: p0 * at.dst_surf_atoms * FEATURE_ATOMIC_SIZE,
                        input_banks: p_chunk,
                        ..Default::default()
                    });
                    p0 += p_chunk;
                }
            }
            return tasks;
        }
        ScheduledOpKind::SpatialCrop2D(crop) => {
            // RV1126B PPU 1x1 copy has a 64-atom horizontal line buffer (`strip_w <= 64`).
            let mut tasks = Vec::new();
            let mut x_off = 0u32;
            while x_off < crop.w {
                let sw = 64u32.min(crop.w - x_off);
                tasks.push(SplitTask {
                    num: 0,
                    input_offset: x_off * FEATURE_ATOMIC_SIZE,
                    output_offset: x_off * FEATURE_ATOMIC_SIZE,
                    input_banks: sw,
                    ..Default::default()
                });
                x_off += sw;
            }
            return tasks;
        }
        ScheduledOpKind::SpatialScatter2D(sc) => {
            // RV1126B PPU 1x1 scatter has a 64-atom horizontal line buffer (`strip_w <= 64`).
            let mut tasks = Vec::new();
            for k in 0..sc.inputs.len() {
                let mut x_off = 0u32;
                while x_off < sc.tile_w {
                    let sw = 64u32.min(sc.tile_w - x_off);
                    tasks.push(SplitTask {
                        num: k as u32,
                        input_offset: x_off * FEATURE_ATOMIC_SIZE,
                        output_offset: x_off * FEATURE_ATOMIC_SIZE,
                        input_banks: sw,
                        ..Default::default()
                    });
                    x_off += sw;
                }
            }
            return tasks;
        }
        ScheduledOpKind::Resize => {
            let planes = if io.input_dtype == crate::ir::graph::DType::Fp16 {
                io.input_channels.div_ceil(8)
            } else {
                io.input_channels.div_ceil(FEATURE_ATOMIC_SIZE)
            };
            let in_plane = io.input_height * io.input_width * FEATURE_ATOMIC_SIZE;
            let out_plane = io.output_height * io.output_width * FEATURE_ATOMIC_SIZE;
            let mut tasks: Vec<SplitTask> = (0..planes)
                .map(|p| SplitTask {
                    num: p,
                    input_offset: p * in_plane,
                    output_offset: p * out_plane,
                    ..Default::default()
                })
                .collect();
            if target.soc == SocKind::Rv1126b && planes > 0 {
                // RV1126B silicon erratum: DPU unpooling mode (BS_OW_CFG.size_e_* = rep,
                // SRC_DMA_CFG.unpooling_en = 1) leaves internal BS_OW/WDMA state dirty when
                // followed on the DPU lane by a Conv/DWConv with `size_e_2 != 0` (even output
                // surface count or DWConv > 16ch), causing silent corruption or hardware hangs.
                // Appending an idempotent 1-atom (1x1x16) non-unpooling DPU passthrough copy of
                // pixel (0,0) resets DPU state with <0.5us overhead.
                tasks.push(SplitTask {
                    num: planes,
                    input_banks: 1,
                    input_offset: 0,
                    output_offset: 0,
                    ..Default::default()
                });
            }
            return tasks;
        }
        ScheduledOpKind::Fp16ToI8 { .. } => {
            let oc = io.output_channels;
            let Some(surf) = io.output_height.checked_mul(io.output_width) else {
                return Vec::new();
            };
            let mut tasks = Vec::new();
            let mut ch = 0u32;
            while ch < oc {
                let rem = (oc - ch).min(CHANNEL_LIMIT);
                let fp16_c1 = rem.div_ceil(8);
                let Some(base_elem) = ch.checked_mul(surf) else {
                    return Vec::new();
                };
                let Some(in_base) = base_elem.checked_mul(2) else {
                    return Vec::new();
                };
                let out_base = base_elem;
                // RV1126B dual-surface FP16->I8 (RDMA_FEAT_FLY_FP16_COMB) pairs 2 FP16 surfaces
                // (16 ch) per INT8 surface, and the 13-bit channel register caps each task at
                // CHANNEL_LIMIT (8192) channels. When fp16_c1 >= 3 is odd (e.g. rem=24 -> 3
                // surfaces), split into an even dual-surface prefix + a single-surface (<=8 ch) tail.
                if fp16_c1 >= 3 && fp16_c1 % 2 == 1 {
                    let even_c1 = fp16_c1 - 1;
                    let oc0 = even_c1 * 8;
                    let oc1 = rem - oc0;
                    let Some(in_delta) = even_c1.checked_mul(surf).and_then(|v| v.checked_mul(16))
                    else {
                        return Vec::new();
                    };
                    let Some(out_delta) = (even_c1 / 2)
                        .checked_mul(surf)
                        .and_then(|v| v.checked_mul(16))
                    else {
                        return Vec::new();
                    };
                    let Some(in_tail) = in_base.checked_add(in_delta) else {
                        return Vec::new();
                    };
                    let Some(out_tail) = out_base.checked_add(out_delta) else {
                        return Vec::new();
                    };
                    tasks.push(SplitTask {
                        num: tasks.len() as u32,
                        staged_rows: oc0,
                        input_offset: in_base,
                        output_offset: out_base,
                        ..Default::default()
                    });
                    tasks.push(SplitTask {
                        num: tasks.len() as u32,
                        staged_rows: oc1,
                        input_offset: in_tail,
                        output_offset: out_tail,
                        ..Default::default()
                    });
                } else {
                    tasks.push(SplitTask {
                        num: tasks.len() as u32,
                        staged_rows: if oc > CHANNEL_LIMIT { rem } else { 0 },
                        input_offset: in_base,
                        output_offset: out_base,
                        ..Default::default()
                    });
                }
                ch += rem;
            }
            return tasks;
        }
        _ if needs_channel_windows(io, kind) => {
            // All DMA windows advance by whole channel surfaces. Conversion
            // uses different byte strides on the read and write sides.
            let Some(plane) = io.output_height.checked_mul(io.output_width)
                else { return Vec::new() };
            let mut tasks = Vec::new();
            for ch in (0..io.output_channels).step_by(CHANNEL_LIMIT as usize) {
                let Some(elements) = ch.checked_mul(plane) else { return Vec::new() };
                let Some(input_offset) = elements.checked_mul(io.input_dtype.byte_width() as u32)
                    else { return Vec::new() };
                let Some(output_offset) = elements.checked_mul(io.output_dtype.byte_width() as u32)
                    else { return Vec::new() };
                tasks.push(SplitTask {
                    num: tasks.len() as u32,
                    input_offset,
                    output_offset,
                    input_banks: (io.output_channels - ch).min(CHANNEL_LIMIT),
                    ..Default::default()
                });
            }
            return tasks;
        }
        ScheduledOpKind::Elementwise(ew)
            if ew.broadcast == crate::ir::engine::EwBroadcast::PerChannelByPixel =>
        {
            // RV1126B ERDMA does not broadcast a single `[1, 1, H, W]` surface across multiple
            // C1 groups in one task; split per C1 atom group so every task uses standard PerPixel
            // ERDMA (`erdma_data_mode = 1`) reading the same replicated single-surface mask.
            let is_fp16 = io.output_dtype == crate::ir::graph::DType::Fp16;
            let atom_ch = if is_fp16 { 8u32 } else { 16u32 };
            let elem_bytes = io.output_dtype.byte_width() as u32;
            let Some(plane) = io.output_height.checked_mul(io.output_width) else {
                return Vec::new();
            };
            let mut tasks = Vec::new();
            for ch in (0..io.output_channels).step_by(atom_ch as usize) {
                let Some(off) = ch.checked_mul(elem_bytes).and_then(|v| v.checked_mul(plane)) else {
                    return Vec::new();
                };
                tasks.push(SplitTask {
                    num: tasks.len() as u32,
                    input_offset: off,
                    output_offset: off,
                    input_banks: (io.output_channels - ch).min(atom_ch),
                    ..Default::default()
                });
            }
            return tasks;
        }
        ScheduledOpKind::LutInit { .. }
        | ScheduledOpKind::Elementwise(_)
        | ScheduledOpKind::I8ToFp16 => {
            return vec![SplitTask::default()];
        }
        ScheduledOpKind::MaxPool(pool) => {
            let full_iw = io.input_width;
            let full_ow = io.output_width;
            let (kw, kh, sx) = (pool.kw, pool.kh, pool.stride_x);
            if [full_iw, kh, kw, pool.stride_y, sx].contains(&0) {
                return Vec::new();
            }
            let full_ih = io.input_height;
            let full_oh = io.output_height;
            if full_ih == 0 || full_oh == 0 {
                return Vec::new();
            }
            // Clamp effective input height to the last row actually consumed by the PPU
            // pooling window (mirroring the horizontal `in_x1` clamp below). Leaving an
            // unconsumed trailing input row (e.g. odd `full_ih` with k=2, s=2, pad=0) leaves
            // PPU_RDMA with unread data and hangs or corrupts RV1126B silicon.
            let req_y1 = i64::from(full_oh - 1) * i64::from(pool.stride_y) + i64::from(kh)
                - i64::from(pool.pad_top);
            let eff_ih = req_y1.clamp(1, i64::from(full_ih)) as u32;
            let eff_pad_b = (req_y1 - i64::from(full_ih)).max(0) as u32;
            // RV1126B (F3) PPU performs horizontal pooling first and buffers (kh - 1) rows of
            // horizontally-reduced output atoms in a 64-entry on-chip line buffer:
            //   ow * (kh - 1) <= 64  =>  kh=2: max_ow=64, kh=3: max_ow=32, kh=5: max_ow=16.
            // Distribute `full_ow` evenly across `n_tiles` so trailing tiles never shrink to
            // degenerate 1-column slivers (where `iw < kw`, which hangs RV1126B PPU hardware).
            let buffered_rows = kh.saturating_sub(1).max(1);
            let max_ow = (64 / buffered_rows).max(1);
            let n_tiles = full_ow.div_ceil(max_ow).max(1);
            let tile_ow = full_ow.div_ceil(n_tiles).min(max_ow);
            let mut tasks = Vec::new();
            let mut x0 = 0u32;
            while x0 < full_ow {
                let ow = tile_ow.min(full_ow - x0);
                // Derive per-tile horizontal padding from the exact input span required by
                // `[x0, x0 + ow)`. A penultimate tile can already reach past `full_iw` when
                // `pad_right >= 2` (e.g. k=5, s=1, pad=2 on W=49: tile x0=32..48 needs col 49,
                // i.e. pad_r=1). Hardcoding `pad_r = 0` for non-last tiles starves PPU by 1+
                // output columns and hangs RV1126B silicon.
                let req_x0 = i64::from(x0) * i64::from(sx) - i64::from(pool.pad_left);
                let pad_l = (-req_x0).max(0) as u32;
                let in_x0 = req_x0.clamp(0, i64::from(full_iw)) as u32;
                let req_x1 = i64::from(x0 + ow - 1) * i64::from(sx) + i64::from(kw)
                    - i64::from(pool.pad_left);
                let pad_r = (req_x1 - i64::from(full_iw)).max(0) as u32;
                let in_x1 = req_x1.clamp(1, i64::from(full_iw)) as u32;
                if in_x1 <= in_x0 { return Vec::new(); }
                let iw = in_x1 - in_x0;
                tasks.push(SplitTask {
                    num: tasks.len() as u32,
                    input_height: eff_ih,
                    output_height: full_oh,
                    input_offset: in_x0 * FEATURE_ATOMIC_SIZE,
                    output_offset: x0 * FEATURE_ATOMIC_SIZE,
                    input_banks: iw,
                    weights_banks: ow,
                    pad_left: pad_l,
                    pad_right: pad_r,
                    pad_top: pool.pad_top,
                    pad_bottom: eff_pad_b,
                    ..Default::default()
                });
                x0 += ow;
            }
            return tasks;
        }
        ScheduledOpKind::Conv(c) if c.is_deconv => {
            // Native CNA deconvolution, row-window tiled by CBUF budget.
            let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16
                && io.output_dtype == crate::ir::graph::DType::Fp16;
            let elem_bytes = if is_fp16 { 2u32 } else { 1u32 };
            let cbuf_entries_per_bank = 512u32;
            let cbuf_banks = target.cbuf_banks as u32;
            let wt_bytes = c.weights_width
                * c.weights_height
                * io.input_channels
                * io.output_channels
                * elem_bytes;
            let wt_banks = (wt_bytes.div_ceil(CBUF_ENTRY_SIZE).div_ceil(cbuf_entries_per_bank) + 1).clamp(2, 4);
            let data_banks = if target.soc == SocKind::Rv1126b {
                (cbuf_banks - wt_banks).clamp(4, 6)
            } else {
                5
            };
            let eps = entries_per_slice(io.input_width, io.input_channels * elem_bytes);
            let usable_entries = data_banks * cbuf_entries_per_bank;
            let max_iwin = (usable_entries / eps.max(1)).max(1).min(io.input_height);
            let line_in = io.input_width * FEATURE_ATOMIC_SIZE;
            let line_out = io.output_width * FEATURE_ATOMIC_SIZE;
            let pad_top_full = (c.weights_height - 1).saturating_sub(c.pads[0]);
            let pad_bottom_full = (c.weights_height - 1).saturating_sub(c.pads[2]);
            let pad_left = (c.weights_width - 1).saturating_sub(c.pads[1]);
            let pad_right = (c.weights_width - 1).saturating_sub(c.pads[3]);

            if max_iwin >= io.input_height {
                return vec![SplitTask {
                    num: 0,
                    input_width: io.input_width,
                    input_height: io.input_height,
                    output_width: io.output_width,
                    output_height: io.output_height,
                    staged_rows: io.input_height,
                    input_offset: 0,
                    output_offset: 0,
                    cbuf_input_row_start: 0,
                    cbuf_reuse_row: 0,
                    input_banks: data_banks,
                    weights_banks: wt_banks,
                    pad_top: pad_top_full,
                    pad_bottom: pad_bottom_full,
                    pad_left,
                    pad_right,
                }];
            }

            let sy = c.stride_y.max(1);
            let kh = c.weights_height;
            let mut tasks = Vec::new();
            let mut out_y0 = 0u32;
            let max_owin = (max_iwin.saturating_sub(1) * sy).max(1);
            while out_y0 < io.output_height {
                let mut win_orows = max_owin.min(io.output_height - out_y0);
                let (in_y0, in_y1, t_pad_top, t_pad_bottom) = loop {
                    let out_y1 = out_y0 + win_orows;
                    let u_lo = out_y0 as i32 - pad_top_full as i32;
                    let u_hi = (out_y1 as i32 - 1) - pad_top_full as i32 + kh as i32 - 1;
                    let iy0 = if u_lo <= 0 {
                        0
                    } else {
                        ((u_lo as u32).div_ceil(sy)).min(io.input_height.saturating_sub(1))
                    };
                    let iy1 = if u_hi < 0 {
                        1
                    } else {
                        (((u_hi as u32) / sy) + 1).min(io.input_height).max(iy0 + 1)
                    };
                    if iy1 - iy0 <= max_iwin || win_orows == 1 {
                        let pt = ((iy0 * sy) as i32 - u_lo).max(0) as u32;
                        let pb = (u_hi - ((iy1 - 1) * sy) as i32).max(0) as u32;
                        break (iy0, iy1, pt, pb);
                    }
                    win_orows = (win_orows / 2).max(1);
                };
                let win_irows = in_y1 - in_y0;
                tasks.push(SplitTask {
                    num: tasks.len() as u32,
                    input_width: io.input_width,
                    input_height: win_irows,
                    output_width: io.output_width,
                    output_height: win_orows,
                    staged_rows: win_irows,
                    input_offset: in_y0 * line_in,
                    output_offset: out_y0 * line_out,
                    cbuf_input_row_start: 0,
                    cbuf_reuse_row: 0,
                    input_banks: data_banks,
                    weights_banks: wt_banks,
                    pad_top: t_pad_top,
                    pad_bottom: t_pad_bottom,
                    pad_left,
                    pad_right,
                });
                out_y0 += win_orows;
            }
            return tasks;
        }
        ScheduledOpKind::Conv(c) => c,
    };

    let is_f3 = target.soc == SocKind::Rv1126b;
    // RV1126B (F3) CBUF uses 64B entries (1024 entries per 64 KiB bank), matching `0x103c[29:16]`
    // (`cna_entries_per_slice`).
    let cbuf_entries_per_bank = if is_f3 { 1024u32 } else { 512u32 };
    let cbuf_banks = target.cbuf_banks as u32;
    let is_fp16_conv = io.input_dtype == crate::ir::graph::DType::Fp16
        && io.output_dtype == crate::ir::graph::DType::Fp16;
    let eff_ic = if is_fp16_conv {
        io.input_channels * 2
    } else {
        io.input_channels
    };
    let eps = if is_f3 {
        cna_entries_per_slice(io.input_width, eff_ic)
    } else {
        entries_per_slice(io.input_width, eff_ic)
    };
    let ic_pad = align_up(io.input_channels as usize, 16) as u32;
    let oc_pad = align_up(io.output_channels as usize, if is_fp16_conv { 16 } else { 32 }) as u32;
    let kh = conv.weights_height;
    let kw = conv.weights_width;
    let Some(kernel_bytes) = kw.checked_mul(kh).and_then(|v| v.checked_mul(ic_pad)) else {
        return Vec::new();
    };
    let Some(wt_bytes) = kernel_bytes.checked_mul(if conv.depthwise { 2 }
        else if is_fp16_conv { oc_pad * 2 } else { oc_pad }) else {
        return Vec::new();
    };
    let grp_bytes = weight_group_bytes(io, conv);
    let wt_entries = wt_bytes.div_ceil(CBUF_ENTRY_SIZE);
    let (avail_in_banks, avail_wt_banks) = if target.soc == SocKind::Rv1126b {
        // Choose data_banks in 4..=6 (wt_banks = 8 - data_banks >= 2; RV1126B F3 CNA weight
        // ring-buffer requires >= 2 weight banks, d=7/wb=1 hangs silicon) minimizing total DDR
        // weight reload + tile switch overhead.
        let mut best_d = 4u32;
        let mut best_cost = u64::MAX;
        for d in 4u32..=6u32 {
            if requested.is_some_and(|banks| banks != d) {
                continue;
            }
            let wb = cbuf_banks.saturating_sub(d);
            // RV1126B F3 CNA weight ring-buffer requires 1 spare bank of wrap-around headroom:
            // - With `wb == 2` (1 usable bank = 64 KB), normal Conv double-buffering requires
            //   `2 * grp_bytes <= 64 KB` (`grp_bytes <= 32 KB`; silicon verified: 36 KB in yolov5s/
            //   yolo_world and 40 KB in MobileSAM hang with raw_status=0x20000000 when wb=2).
            // - With `wb >= 3`, `grp_bytes <= (wb - 1) * 64 KB` (max 192 KB at wb=4).
            let usable_wb_bytes = wb.saturating_sub(1) * 64 * 1024;
            // Only restrict `d > 4` to full-weight-fit layers when `d = 4` can actually hold a
            // single input row (`eps <= 4 * cbuf_entries_per_bank`); otherwise (e.g. FP16 `fc2`
            // with `ic=3072, W=50, eps=4800`), we MUST expand `data_banks` to 5 or 6 so CNA does
            // not overflow into weight banks and silently corrupt the output.
            if !weight_residency_ok(io, conv, wb)
                || !partition_fits(eps, kh.min(io.input_height), grp_bytes, conv.depthwise, d, wb)
                || (d > 4 && eps <= 4 * cbuf_entries_per_bank && wt_bytes > usable_wb_bytes)
            {
                continue;
            }
            let total_e = d * cbuf_entries_per_bank;
            let usable_e = total_e;
            let rows_per_tile = (usable_e / eps.max(1)).max(1);
            let n_tiles = if u64::from(eps) * u64::from(io.input_height) <= u64::from(total_e) {
                1u64
            } else {
                io.input_height.div_ceil(rows_per_tile) as u64
            };
            let reuses_wt = n_tiles > 1 && wt_bytes <= wb.saturating_sub(1) * 64 * 1024;
            let ddr_wt = if reuses_wt {
                wt_bytes as u64
            } else {
                (wt_bytes as u64) * n_tiles
            };
            // Weight each extra tile switch at 16 KB DDR-equivalent; slight tie-breaker for
            // larger wt_banks (better double-buffering when tile count & DDR traffic are equal).
            let cost = ddr_wt + n_tiles * 16_384 + (d as u64);
            if cost < best_cost {
                best_cost = cost;
                best_d = d;
            }
        }
        if best_cost == u64::MAX {
            return Vec::new();
        }
        (best_d, cbuf_banks - best_d)
    } else {
        let wt_banks_need = (wt_entries.div_ceil(cbuf_entries_per_bank) + 1).clamp(2, 4);
        if wt_banks_need + 1 < cbuf_banks {
            (cbuf_banks - wt_banks_need, wt_banks_need)
        } else {
            (7, cbuf_banks.saturating_sub(7))
        }
    };

    let (pad_top, pad_bottom, pad_left, pad_right) = calc_explicit_padding(conv);

    if is_fc_4x4_rgb(io, conv) {
        let full_oh = io.output_height;
        let max_orows = (5040u32 / io.output_width.max(1)).max(1);
        let mut tasks = Vec::new();
        let mut out_start = 0u32;
        while out_start < full_oh {
            let orows = max_orows.min(full_oh - out_start);
            let irows = orows * 4;
            tasks.push(SplitTask {
                num: tasks.len() as u32,
                input_width: io.input_width,
                input_height: irows,
                output_width: io.output_width,
                output_height: orows,
                staged_rows: irows,
                input_offset: (out_start * 4) * io.input_width * 3,
                output_offset: out_start * io.output_width * FEATURE_ATOMIC_SIZE,
                ..Default::default()
            });
            out_start += orows;
        }
        return tasks;
    }

    if is_fc_3x3_rgb(io, conv) {
        // Tight 3-channel RGB 3x3 stride-2 first-conv CBUF budget:
        // fc_blocks = in_w / 16 + 1 (64B entries/row), 8 total CBUF banks (1024 entries/bank).
        // First-conv weights are tiny (3 * oc_pad * 16 bytes), so 3 weight banks (128 KiB ring)
        // easily hold the weights and give 5 data banks (5120 entries) to both single-task and
        // multi-task tiles. Fall back to 4/4 only if weights exceed a 3-bank ring.
        let fc_blocks = io.input_width / FEATURE_ATOMIC_SIZE + 1;
        let oc_pad = align_up(io.output_channels as usize, 32) as u32;
        let fc_wt_bytes = 3 * oc_pad * 16;
        let (fc_data_banks, fc_wt_banks) = if fc_wt_bytes <= 2 * 64 * 1024 {
            (5u32, 3u32)
        } else {
            (4u32, 4u32)
        };
        let budget = fc_data_banks * 1024;
        let max_iwin = (budget / fc_blocks.max(1)).max(4);
        let full_oh = io.output_height;
        let in_h = io.input_height;
        let line_in = io.input_width * 3;
        let line_out = io.output_width * FEATURE_ATOMIC_SIZE;

        let mut tasks = Vec::new();
        let mut out_start = 0u32;
        while out_start < full_oh {
            let in_lo = (out_start * 2).saturating_sub(pad_top);
            let max_hi = in_lo + max_iwin - 1;
            let span = max_hi + pad_top + 1;
            let mut out_end = if span >= 3 {
                (span - 3) / 2 + 1
            } else {
                out_start + 1
            };
            out_end = full_oh.min(out_end.max(out_start + 1));
            let win_orows = out_end - out_start;
            let hi = (out_end - 1) * 2 + 2;
            let in_hi = (in_h - 1).min(hi.saturating_sub(pad_top));
            if in_hi < in_lo { return Vec::new(); }
            let win_irows = in_hi - in_lo + 1;
            let last = out_end >= full_oh;

            tasks.push(SplitTask {
                num: tasks.len() as u32,
                input_width: io.input_width,
                input_height: win_irows,
                output_width: io.output_width,
                output_height: win_orows,
                staged_rows: win_irows,
                input_offset: in_lo * line_in,
                output_offset: out_start * line_out,
                cbuf_input_row_start: 0,
                cbuf_reuse_row: 0,
                input_banks: fc_data_banks,
                weights_banks: fc_wt_banks,
                pad_top: if out_start == 0 { pad_top } else { 0 },
                pad_bottom: if last { pad_bottom } else { 0 },
                pad_left,
                pad_right,
            });
            out_start = out_end;
        }
        return tasks;
    }

    let total_data_banks = if target.soc == SocKind::Rv1126b {
        avail_in_banks
    } else {
        10
    };
    let usable_entries = if target.soc == SocKind::Rv1126b {
        // Weight-ring headroom has already been accounted for during selection.
        total_data_banks * cbuf_entries_per_bank
    } else {
        5 * cbuf_entries_per_bank
    };
    let over_budget = u64::from(eps) * u64::from(io.input_height) > u64::from(usable_entries);
    if over_budget {
        let full_oh = io.output_height;
        let in_h = io.input_height;
        let max_iwin = (usable_entries / eps).max(1);
        let stride = conv.stride_y;
        let kh = conv.weights_height;
        let line_in = io.input_width * FEATURE_ATOMIC_SIZE;
        let line_out = io.output_width * FEATURE_ATOMIC_SIZE;

        let mut tasks = Vec::new();
        let mut out_start = 0u32;
        let mut cbuf_rows = 0u32;
        let mut staged_end = 0u32;
        let mut cbuf_base = 0u32;

        while out_start < full_oh {
            let base = out_start * stride;
            let in_lo = base.saturating_sub(pad_top);
            let max_hi = in_lo + max_iwin - 1;
            let span = max_hi + pad_top + 1;
            let mut out_end = if span >= kh {
                (span - kh) / stride + 1
            } else {
                out_start + 1
            };
            out_end = full_oh.min(out_end.max(out_start + 1));
            let win_orows = out_end - out_start;
            let hi = (out_end - 1) * stride + kh - 1;
            let in_hi = (in_h - 1).min(hi.saturating_sub(pad_top));
            if in_hi < in_lo { return Vec::new(); }
            let win_irows = in_hi - in_lo + 1;
            let last = out_end >= full_oh;

            let mut new_lo = in_lo.max(staged_end);
            let mut staged = if in_hi >= new_lo { in_hi - new_lo + 1 } else { 0 };
            // A zero staged_rows field encodes a full input window. Reset the
            // CBUF cursor when there is no overlap with previously staged rows
            // (`in_lo >= staged_end`, e.g. `stride > kh` leaving a row gap),
            // when every row is already resident (`staged == 0`), or when
            // appending would overflow the CBUF data banks.
            if kh <= 1
                || in_lo >= staged_end
                || staged == 0
                || (cbuf_rows + staged) * eps > usable_entries
            {
                cbuf_base = in_lo;
                cbuf_rows = 0;
                new_lo = in_lo;
                staged = win_irows;
            }

            tasks.push(SplitTask {
                num: tasks.len() as u32,
                input_width: io.input_width,
                input_height: win_irows,
                output_width: io.output_width,
                output_height: win_orows,
                staged_rows: staged,
                input_offset: new_lo * line_in,
                output_offset: out_start * line_out,
                cbuf_input_row_start: cbuf_rows,
                cbuf_reuse_row: in_lo - cbuf_base,
                input_banks: avail_in_banks,
                weights_banks: avail_wt_banks,
                pad_top: if out_start == 0 { pad_top } else { 0 },
                pad_bottom: if last { pad_bottom } else { 0 },
                pad_left,
                pad_right,
            });
            cbuf_rows += staged;
            staged_end = in_hi + 1;
            out_start = out_end;
        }
        return tasks;
    }

    // Single-task full input + full weights
    vec![SplitTask {
        num: 0,
        input_width: io.input_width,
        input_height: io.input_height,
        output_width: io.output_width,
        output_height: io.output_height,
        staged_rows: 0,
        input_offset: 0,
        output_offset: 0,
        cbuf_input_row_start: 0,
        cbuf_reuse_row: 0,
        input_banks: avail_in_banks,
        weights_banks: avail_wt_banks,
        pad_top,
        pad_bottom,
        pad_left,
        pad_right,
    }]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::engine::SurfaceLayout;
    use crate::ir::graph::{ActKind, DType};

    fn make_rgb_3x3_s2(h: u32, w: u32, oc: u32) -> (TensorIoMeta, ScheduledOpKind) {
        let io = TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_width: w,
            input_height: h,
            input_channels: 3,
            output_width: w / 2,
            output_height: h / 2,
            output_channels: oc,
            input_dtype: DType::Int8,
            output_dtype: DType::Int8,
            input_layout: SurfaceLayout::Nhwc,
            output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            input_signed: true,
            output_signed: true,
            input_scale: 1.0 / 128.0,
            input_zp: 0,
            output_scale: 1.0 / 128.0,
            output_zp: 0,
        };
        let kind = ScheduledOpKind::Conv(ConvDesc {
            is_deconv: false,
            depthwise: false,
            pads: [1, 1, 1, 1],
            act: ActKind::None,
            weights_width: 3,
            weights_height: 3,
            stride_y: 2,
            stride_x: 2,
            weights_scale: 0.01,
            bn_offset: 0,
            lut_id: None,
            ew_add: None,
            in_ch_offset: 0,
            in_byte_offset: 0,
            dynamic_weight: None,
            wrb_out: None,
            wrb_in: None,
            input_norm: None,
        });
        (io, kind)
    }

    #[test]
    fn fc_3x3_rgb_uses_schedule_data_banks_across_full_grid() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        // Shapes in [4097..=5120] entries (e.g. 96x672, 256x256, 64x1248) fit in a single
        // task using 5 data banks + 3 weight banks; shapes above 5120 split cleanly.
        for (h, w, split) in [
            (96, 640, false),
            (96, 672, false),
            (256, 256, false),
            (64, 1248, false),
            (64, 1280, true),
            (640, 640, true),
        ] {
            let (io, kind) = make_rgb_3x3_s2(h, w, 24);
            let tasks = split_tasks_f3(&io, &kind, &target);
            assert_eq!(tasks.len() > 1, split, "{w}x{h}");
            assert_eq!(tasks.iter().map(|t| t.output_height).sum::<u32>(), h / 2);
            for t in tasks {
                assert_eq!(t.input_banks + t.weights_banks, 8, "{w}x{h}");
                assert!(t.input_height * (w / 16 + 1) <= t.input_banks * 1024);
            }
        }
        // Full DET grid (W=32..=1920, H=32..=1088, step 32 -> 2,040 shapes).
        for w in (32..=1920).step_by(32) {
            for h in (32..=1088).step_by(32) {
                let (io, kind) = make_rgb_3x3_s2(h, w, 24);
                let tasks = split_tasks_f3(&io, &kind, &target);
                assert!(!tasks.is_empty(), "{w}x{h} produced no tasks");
                assert_eq!(tasks.iter().map(|t| t.output_height).sum::<u32>(), h / 2);
                for t in tasks {
                    assert_eq!(t.input_banks + t.weights_banks, 8, "{w}x{h}");
                    assert!(
                        t.input_height * (w / 16 + 1) <= t.input_banks * 1024,
                        "{w}x{h} tile exceeded {} banks",
                        t.input_banks
                    );
                }
            }
        }
    }

    #[test]
    fn fc_3x3_rgb_splits_640_and_keeps_320_single() {
        let target = TargetSpec::from_name("rv1126b").unwrap();

        let (io_rec, kind_rec) = make_rgb_3x3_s2(48, 320, 24);
        let tasks_rec = split_tasks_f3(&io_rec, &kind_rec, &target);
        assert_eq!(tasks_rec.len(), 1);
        assert_eq!(tasks_rec[0].input_height, 48);
        assert_eq!(tasks_rec[0].output_height, 24);

        let (io_det, kind_det) = make_rgb_3x3_s2(640, 640, 24);
        let tasks_det = split_tasks_f3(&io_det, &kind_det, &target);
        assert!(tasks_det.len() > 1);
        assert_eq!(tasks_det[0].output_height, 62);
        assert_eq!(tasks_det[0].input_height, 124);
        assert_eq!(tasks_det[0].pad_top, 1);
        assert_eq!(tasks_det[1].input_offset, 123 * 640 * 3);
        assert_eq!(tasks_det[1].pad_top, 0);
        let total_orows: u32 = tasks_det.iter().map(|t| t.output_height).sum();
        assert_eq!(total_orows, 320);
    }

    #[test]
    fn stride_gt_kh_resets_cbuf_cursor_across_row_gap() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        // Forced d=4 (4096 entries) via wt_bytes = 3*3*64*256 = 147456 B > 128 KiB.
        // eps = 292, max_iwin = 14, in_h = 15 > 14 -> 2 tiles with a 1-row gap (row 11)
        // between tile 0's staged_end=11 and tile 1's in_lo=12.
        let io = TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_width: 292,
            input_height: 15,
            input_channels: 64,
            output_width: 73,
            output_height: 4,
            output_channels: 256,
            input_dtype: DType::Int8,
            output_dtype: DType::Int8,
            input_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            input_signed: true,
            output_signed: true,
            input_scale: 1.0 / 128.0,
            input_zp: 0,
            output_scale: 1.0 / 128.0,
            output_zp: 0,
        };
        let kind = ScheduledOpKind::Conv(ConvDesc {
            is_deconv: false,
            depthwise: false,
            pads: [0, 0, 0, 0],
            act: ActKind::None,
            weights_width: 3,
            weights_height: 3,
            stride_y: 4,
            stride_x: 4,
            weights_scale: 0.01,
            bn_offset: 0,
            lut_id: None,
            ew_add: None,
            in_ch_offset: 0,
            in_byte_offset: 0,
            dynamic_weight: None,
            wrb_out: None,
            wrb_in: None,
            input_norm: None,
        });
        let tasks = split_tasks_f3(&io, &kind, &target);
        assert_eq!(tasks.len(), 2);
        assert_eq!(tasks[0].input_height, 11);
        assert_eq!(tasks[0].staged_rows, 11);
        assert_eq!(tasks[1].input_height, 3);
        assert_eq!(tasks[1].staged_rows, 3);
        // Tile 1 must reset its CBUF cursor instead of setting cbuf_reuse_row=12 > cbuf_input_row_start=11.
        assert_eq!(tasks[1].cbuf_input_row_start, 0);
        assert_eq!(tasks[1].cbuf_reuse_row, 0);
        for t in &tasks {
            assert!(t.cbuf_reuse_row <= t.cbuf_input_row_start);
            assert!(t.cbuf_reuse_row + t.input_height <= t.cbuf_input_row_start + t.staged_rows);
        }
    }

    #[test]
    fn maxpool_clamps_effective_input_height_for_odd_dims() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let (mut io, _) = make_rgb_3x3_s2(23, 33, 64);
        io.input_channels = 64;
        io.input_layout = SurfaceLayout::Nc1hwc2 { c2: 16 };
        io.output_height = 11;
        io.output_width = 16;
        let kind = ScheduledOpKind::MaxPool(crate::ir::schedule::PoolDesc {
            kw: 2,
            kh: 2,
            stride_x: 2,
            stride_y: 2,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            pad_val: -128,
        });
        let tasks = split_tasks_f3(&io, &kind, &target);
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].input_height, 22);
        assert_eq!(tasks[0].output_height, 11);
        assert_eq!(tasks[0].input_banks, 32);
        assert_eq!(tasks[0].weights_banks, 16);
    }

    #[test]
    fn deconv_odd_output_height_and_multitile_cover_all_output_rows() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        // Single-tile ConvTranspose k=3, s=2, p=0 on ih=7 -> oh=15 (odd)
        let io_single = TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_width: 16,
            input_height: 7,
            input_channels: 32,
            output_width: 33,
            output_height: 15,
            output_channels: 24,
            input_dtype: DType::Int8,
            output_dtype: DType::Int8,
            input_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            input_signed: true,
            output_signed: true,
            input_scale: 0.01,
            input_zp: 0,
            output_scale: 0.01,
            output_zp: 0,
        };
        let kind = ScheduledOpKind::Conv(ConvDesc {
            is_deconv: true,
            depthwise: false,
            pads: [0, 0, 0, 0],
            act: ActKind::None,
            weights_width: 3,
            weights_height: 3,
            stride_y: 2,
            stride_x: 2,
            weights_scale: 0.01,
            bn_offset: 0,
            lut_id: None,
            ew_add: None,
            in_ch_offset: 0,
            in_byte_offset: 0,
            dynamic_weight: None,
            wrb_out: None,
            wrb_in: None,
            input_norm: None,
        });
        let tasks_single = split_tasks_f3(&io_single, &kind, &target);
        assert_eq!(tasks_single.len(), 1);
        assert_eq!(tasks_single[0].output_height, 15);
        assert_eq!(tasks_single[0].pad_top, 2);
        assert_eq!(tasks_single[0].pad_bottom, 2);

        // Multi-tile ConvTranspose k=3, s=2, p=0 on ih=64, iw=128, ic=64 -> oh=129 (odd)
        let mut io_multi = io_single;
        io_multi.input_width = 128;
        io_multi.input_height = 64;
        io_multi.input_channels = 64;
        io_multi.output_width = 257;
        io_multi.output_height = 129;
        io_multi.output_channels = 32;
        let tasks_multi = split_tasks_f3(&io_multi, &kind, &target);
        assert!(tasks_multi.len() > 1);
        let mut y = 0u32;
        for t in &tasks_multi {
            assert_eq!(t.output_offset, y * io_multi.output_width * 16);
            y += t.output_height;
        }
        assert_eq!(y, 129);
    }

    #[test]
    fn maxpool_balanced_width_tiling_and_exact_tile_padding() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let (mut io, _) = make_rgb_3x3_s2(47, 49, 16);
        io.input_channels = 16;
        io.input_layout = SurfaceLayout::Nc1hwc2 { c2: 16 };
        io.output_height = 47;
        io.output_width = 49;
        let kind = ScheduledOpKind::MaxPool(crate::ir::schedule::PoolDesc {
            kw: 5,
            kh: 5,
            stride_x: 1,
            stride_y: 1,
            pad_top: 2,
            pad_bottom: 2,
            pad_left: 2,
            pad_right: 2,
            pad_val: -128,
        });
        let tasks = split_tasks_f3(&io, &kind, &target);
        assert_eq!(tasks.len(), 4);
        let ows: Vec<u32> = tasks.iter().map(|t| t.weights_banks).collect();
        assert_eq!(ows, vec![13, 13, 13, 10]);
        for t in &tasks {
            let iw = t.input_banks;
            let ow = t.weights_banks;
            assert!(iw >= 5, "trailing MaxPool tile must not shrink below kw");
            assert_eq!(iw + t.pad_left + t.pad_right - 5 + 1, ow);
            assert_eq!(t.input_height + t.pad_top + t.pad_bottom - 5 + 1, t.output_height);
        }
    }

    #[test]
    fn resize_appends_dpu_unpool_state_flush_task_on_rv1126b() {
        let io = TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_width: 4,
            input_height: 2,
            input_channels: 24,
            output_width: 8,
            output_height: 4,
            output_channels: 24,
            input_scale: 0.05,
            input_zp: 0,
            input_signed: true,
            input_dtype: crate::ir::graph::DType::Int8,
            input_layout: crate::ir::engine::SurfaceLayout::Nc1hwc2 { c2: 16 },
            output_scale: 0.05,
            output_zp: 0,
            output_signed: true,
            output_dtype: crate::ir::graph::DType::Int8,
            output_layout: crate::ir::engine::SurfaceLayout::Nc1hwc2 { c2: 16 },
        };
        let tasks = split_tasks_f3(&io, &ScheduledOpKind::Resize, &TargetSpec::rv1126b());
        // 2 planes (24ch / 16) + 1 trailing 1-atom flush task
        assert_eq!(tasks.len(), 3);
        assert_eq!(tasks[0].input_banks, 0);
        assert_eq!(tasks[1].input_banks, 0);
        assert_eq!(tasks[2].num, 2);
        assert_eq!(tasks[2].input_banks, 1);
        assert_eq!(tasks[2].input_offset, 0);
        assert_eq!(tasks[2].output_offset, 0);
    }

    #[test]
    fn fp16_to_i8_splits_channels_exceeding_channel_limit() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let make_io = |oc: u32| TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_height: 1,
            input_width: 40,
            input_channels: oc,
            output_height: 1,
            output_width: 40,
            output_channels: oc,
            input_dtype: DType::Fp16,
            output_dtype: DType::Int8,
            input_layout: SurfaceLayout::Nc1hwc2 { c2: 8 },
            output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            input_signed: true,
            output_signed: true,
            input_scale: 1.0,
            input_zp: 0,
            output_scale: 0.01,
            output_zp: 0,
        };
        let kind = ScheduledOpKind::Fp16ToI8 { quantize: true };

        // 18710 channels (PP-OCRv6_small_rec Softmax): splits into 8192 + 8192 + 2320 + 6.
        let io = make_io(18_710);
        let tasks = split_tasks_f3(&io, &kind, &target);
        assert_eq!(tasks.len(), 4);
        let counts: Vec<u32> = tasks.iter().map(|t| t.staged_rows).collect();
        assert_eq!(counts, vec![8192, 8192, 2320, 6]);
        let mut ch = 0u32;
        for (i, t) in tasks.iter().enumerate() {
            assert_eq!(t.num as usize, i);
            assert!((1..=CHANNEL_LIMIT).contains(&t.staged_rows));
            assert_eq!(t.input_offset, ch * 40 * 2);
            assert_eq!(t.output_offset, ch * 40);
            ch += t.staged_rows;
        }
        assert_eq!(ch, 18_710);

        // Exact CHANNEL_LIMIT (8192) remains a single task with default staged_rows = 0.
        let t_exact = split_tasks_f3(&make_io(8192), &kind, &target);
        assert_eq!(t_exact.len(), 1);
        assert_eq!(t_exact[0].staged_rows, 0);

        // Odd FP16 surface count within CHANNEL_LIMIT (24 -> 16 + 8) still splits cleanly.
        let t_odd = split_tasks_f3(&make_io(24), &kind, &target);
        assert_eq!(t_odd.len(), 2);
        assert_eq!(t_odd[0].staged_rows, 16);
        assert_eq!(t_odd[1].staged_rows, 8);
    }
}
