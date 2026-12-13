//! RV1126B (`RKNPU F3`) NBUF_WRB (`SUB_2800`) on-chip Conv-to-Conv write-back pass.
//!
//! Eliminates intermediate DDR write + read round-trips for adjacent single-task INT8
//! regular `Conv -> Conv` pairs whose intermediate feature map fits inside RV1126B's
//! 8-bank (512 KiB) on-chip CBUF/NBUF without overlapping producer input, producer
//! weights, or consumer weights:
//!   - Producer writes directly to NBUF via `SUB_2800` (`0x2804..0x2820`, `0x400c[2:1]=1`,
//!     `GLOBAL_OP_EN |= 0x02`).
//!   - Consumer reads directly from NBUF via `CNA_CBUF_CON0[30]=1` (`data_reuse`) with
//!     zero CNA Feature DMA DDR traffic.
//!   - Supports multi-hop ping-pong bank allocation across consecutive `Conv` chains.

use std::collections::{HashMap, HashSet};

use anyhow::Result;

use crate::backend::coefs::align_up;
use crate::backend::regcmd::cna_entries_per_slice;
use crate::ir::engine::SurfaceLayout;
use crate::ir::graph::{DType, TensorId};
use crate::ir::schedule::{
    is_tight_rgb_conv, ConvDesc, ScheduledOp, ScheduledOpKind, ScheduledProgram, WrbInSpec,
    WrbOutSpec,
};
use crate::target::{SocKind, TargetSpec};
use crate::transformation::passes::SchedulePass;

const TOTAL_NBUF_BANKS: u32 = 8;
const ENTRIES_PER_BANK_64B: u32 = 1024; // 64 KiB / 64 B
const BYTES_PER_BANK: u32 = 64 * 1024;
const MIN_WT_BANKS: u32 = 2;

pub struct NbufWrbPass;

fn is_eligible_wrb_conv(op: &ScheduledOp) -> Option<&ConvDesc> {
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

fn conv_wt_banks(op: &ScheduledOp, c: &ConvDesc) -> Option<u32> {
    let ic = align_up(op.io.input_channels as usize, 16) as u32;
    let oc = align_up(op.io.output_channels as usize, 2) as u32;
    let wt_bytes = if c.depthwise {
        ic.checked_mul(c.weights_height)?
            .checked_mul(c.weights_width)?
            .checked_mul(2)?
    } else {
        ic.checked_mul(oc)?
            .checked_mul(c.weights_height)?
            .checked_mul(c.weights_width)?
    };
    // RV1126B CNA weight ring buffer requires 1 extra wrap-around headroom bank
    // (wt_bytes <= (wt_banks - 1) * 64 KiB) and at least MIN_WT_BANKS (2).
    let banks = (wt_bytes.div_ceil(BYTES_PER_BANK) + 1).max(MIN_WT_BANKS);
    if banks > TOTAL_NBUF_BANKS - 2 {
        return None;
    }
    Some(banks)
}

fn feature_banks_64b(w: u32, h: u32, c: u32) -> u32 {
    let eps = cna_entries_per_slice(w, c);
    (h * eps).div_ceil(ENTRIES_PER_BANK_64B).max(1)
}

/// Choose a linear (non-wrapping) bank range `[out_start, out_start + out_banks)` that is
/// disjoint from `[in_start, in_end)` and fits strictly below `upper_limit` (the lowest
/// weight bank needed by either producer or consumer).
fn pick_linear_out_bank(
    in_start: u32,
    in_end: u32,
    out_banks: u32,
    upper_limit: u32,
) -> Option<u32> {
    if out_banks == 0 || out_banks > upper_limit {
        return None;
    }
    // Prefer ping-ponging back to bank 0 when input sits at a higher bank.
    if out_banks <= in_start {
        return Some(0);
    }
    // Otherwise place immediately after the input bank range.
    if in_end + out_banks <= upper_limit {
        return Some(in_end);
    }
    None
}

impl SchedulePass for NbufWrbPass {
    fn name(&self) -> &'static str {
        "NbufWrb"
    }

    fn run(&self, prog: &mut ScheduledProgram<'_>, target: &TargetSpec) -> Result<()> {
        if target.soc != SocKind::Rv1126b || prog.ops.len() < 2 {
            return Ok(());
        }

        // Count how many scheduled ops read each tensor surface.
        let mut read_count: HashMap<usize, usize> = HashMap::new();
        for op in &prog.ops {
            match &op.kind {
                ScheduledOpKind::LutInit { .. } => continue,
                ScheduledOpKind::Concat(c) => {
                    for &inp in &c.inputs {
                        *read_count.entry(inp).or_insert(0) += 1;
                    }
                }
                ScheduledOpKind::SpatialConcat(sc) => {
                    for &inp in &sc.inputs {
                        *read_count.entry(inp).or_insert(0) += 1;
                    }
                }
                ScheduledOpKind::AtomTranspose(at) => {
                    for &inp in &at.inputs {
                        *read_count.entry(inp).or_insert(0) += 1;
                    }
                }
                ScheduledOpKind::SpatialScatter2D(sc) => {
                    for &inp in &sc.inputs {
                        *read_count.entry(inp).or_insert(0) += 1;
                    }
                }
                ScheduledOpKind::Elementwise(ew) => {
                    *read_count.entry(op.io.input_index).or_insert(0) += 1;
                    if !ew.input_b_is_const {
                        *read_count.entry(ew.input_b_index).or_insert(0) += 1;
                    }
                }
                ScheduledOpKind::Conv(c) => {
                    *read_count.entry(op.io.input_index).or_insert(0) += 1;
                    if let Some((ew_idx, _, _)) = c.ew_add {
                        *read_count.entry(ew_idx).or_insert(0) += 1;
                    }
                    if let Some((dw_idx, _)) = c.dynamic_weight {
                        *read_count.entry(dw_idx).or_insert(0) += 1;
                    }
                }
                _ => {
                    *read_count.entry(op.io.input_index).or_insert(0) += 1;
                }
            }
        }

        let graph_outputs: HashSet<usize> =
            prog.graph.outputs.iter().map(|&TensorId(id)| id).collect();
        // Exclude tensors aliased into a shared Concat scratch buffer.
        let mut buf_refcount: HashMap<usize, usize> = HashMap::new();
        for b in prog.tensor_buf.iter().flatten() {
            *buf_refcount.entry(*b).or_insert(0) += 1;
        }

        let mut linked = 0usize;
        let mut saved_scratch_bytes = 0usize;
        let num_ops = prog.ops.len();
        for i in 0..(num_ops - 1) {
            let out_idx = prog.ops[i].io.output_index;
            if graph_outputs.contains(&out_idx) {
                continue;
            }
            if read_count.get(&out_idx).copied().unwrap_or(0) != 1 {
                continue;
            }
            // Allow bridging across pure-DPU LutInit ops (they do not touch CNA/CBUF).
            let mut next_i = i + 1;
            while next_i < num_ops
                && matches!(prog.ops[next_i].kind, ScheduledOpKind::LutInit { .. })
            {
                next_i += 1;
            }
            if next_i >= num_ops || prog.ops[next_i].io.input_index != out_idx {
                continue;
            }
            if let Some(bid) = prog.tensor_buf.get(out_idx).and_then(|&b| b) {
                if buf_refcount.get(&bid).copied().unwrap_or(0) > 1 {
                    continue;
                }
            }

            let Some(prod_c) = is_eligible_wrb_conv(&prog.ops[i]) else {
                continue;
            };
            if prod_c.depthwise {
                continue;
            }
            let Some(cons_c) = is_eligible_wrb_conv(&prog.ops[next_i]) else {
                continue;
            };
            // Guard against Conv+LUT (e.g. GELU/SiLU) -> DWConv WRB hangs on RV1126B.
            if prod_c.lut_id.is_some() && cons_c.depthwise {
                continue;
            }
            let Some(prod_wt_banks) = conv_wt_banks(&prog.ops[i], prod_c) else {
                continue;
            };
            let Some(cons_wt_banks) = conv_wt_banks(&prog.ops[next_i], cons_c) else {
                continue;
            };

            let prod_wt_start = TOTAL_NBUF_BANKS - prod_wt_banks;
            let cons_wt_start = TOTAL_NBUF_BANKS - cons_wt_banks;
            let upper_limit = prod_wt_start.min(cons_wt_start);

            let (in_start, in_end) = if let Some(wi) = prod_c.wrb_in {
                (wi.start_bank, wi.start_bank + wi.bank_num)
            } else {
                let in_banks = feature_banks_64b(
                    prog.ops[i].io.input_width,
                    prog.ops[i].io.input_height,
                    prog.ops[i].io.input_channels,
                );
                (0, in_banks)
            };
            if in_end > prod_wt_start {
                continue;
            }

            let out_banks = feature_banks_64b(
                prog.ops[i].io.output_width,
                prog.ops[i].io.output_height,
                prog.ops[i].io.output_channels,
            );
            let Some(out_start) = pick_linear_out_bank(in_start, in_end, out_banks, upper_limit)
            else {
                continue;
            };

            if let ScheduledOpKind::Conv(c) = &mut prog.ops[i].kind {
                c.wrb_out = Some(WrbOutSpec {
                    start_bank: out_start,
                    bank_num: out_banks,
                    wt_start_bank: prod_wt_start,
                });
                if let Some(wi) = &mut c.wrb_in {
                    wi.wt_start_bank = prod_wt_start;
                }
            }
            if let ScheduledOpKind::Conv(c) = &mut prog.ops[next_i].kind {
                c.wrb_in = Some(WrbInSpec {
                    start_bank: out_start,
                    bank_num: out_banks,
                    wt_start_bank: cons_wt_start,
                });
            }
            // The intermediate tensor never touches DDR (written to NBUF, read from NBUF):
            // zero its scratch buffer size so ArenaLayoutPass allocates 0 bytes for it.
            if let Some(bid) = prog.tensor_buf.get(out_idx).and_then(|&b| b) {
                saved_scratch_bytes += prog.scratch_bufs[bid].size;
                prog.scratch_bufs[bid].size = 0;
            }
            linked += 1;
        }

        // Pass 2: Multi-Task Strip-Fused NBUF_WRB (`Prod[k] -> NBUF -> Cons[k]`)
        // for adjacent `Conv(stride=1, !ew_add) -> Conv/DWConv(kh<=3, stride=1)` pairs whose full
        // intermediate feature map exceeds NBUF, eliminating 100% of intermediate DDR write+read
        // traffic and zeroing its scratch buffer.
        // Also hoists an intervening `LutInit` before `Prod` when `Prod` does not use LUT.
        let mut strip_linked = 0usize;
        let mut i = 0usize;
        while i + 1 < num_ops {
            let mut j = i + 1;
            let mut hoisted_lut = false;
            if j + 1 < num_ops
                && matches!(prog.ops[j].kind, ScheduledOpKind::LutInit { .. })
                && matches!(&prog.ops[i].kind, ScheduledOpKind::Conv(c) if c.lut_id.is_none())
            {
                j = i + 2;
                hoisted_lut = true;
            }
            let out_idx = prog.ops[i].io.output_index;
            if graph_outputs.contains(&out_idx)
                || read_count.get(&out_idx).copied().unwrap_or(0) != 1
                || prog.ops[j].io.input_index != out_idx
                || (prog.ops[i].tasks.len() <= 1 && prog.ops[j].tasks.len() <= 1)
            {
                i += 1;
                continue;
            }
            if let Some(bid) = prog.tensor_buf.get(out_idx).and_then(|&b| b) {
                if buf_refcount.get(&bid).copied().unwrap_or(0) > 1 {
                    i += 1;
                    continue;
                }
            }
            let (prod_ok, prod_kh, prod_pads, prod_lut, prod_wt_banks) = match &prog.ops[i].kind {
                ScheduledOpKind::Conv(c)
                    if !c.is_deconv
                        && !c.depthwise
                        && c.dynamic_weight.is_none()
                        && c.ew_add.is_none()
                        && c.in_ch_offset == 0
                        && c.in_byte_offset == 0
                        && c.stride_x == 1
                        && c.stride_y == 1
                        && c.wrb_out.is_none()
                        && c.wrb_in.is_none()
                        && !is_tight_rgb_conv(&prog.ops[i].io, c)
                        && prog.ops[i].io.input_dtype == DType::Int8
                        && prog.ops[i].io.output_dtype == DType::Int8
                        && prog.ops[i].io.input_layout == (SurfaceLayout::Nc1hwc2 { c2: 16 })
                        && prog.ops[i].io.output_layout == (SurfaceLayout::Nc1hwc2 { c2: 16 }) =>
                {
                    match conv_wt_banks(&prog.ops[i], c) {
                        Some(wb) => (true, c.weights_height, c.pads, c.lut_id, wb),
                        None => (false, 1, [0; 4], None, 0),
                    }
                }
                _ => (false, 1, [0; 4], None, 0),
            };
            let (cons_ok, cons_kh, cons_pads, cons_lut, cons_wt_banks) =
                match &prog.ops[j].kind {
                    ScheduledOpKind::Conv(c)
                        if !c.is_deconv
                            && !c.depthwise
                            && c.weights_height <= 3
                            && c.weights_width <= 3
                            && c.stride_x == 1
                            && c.stride_y == 1
                            && c.dynamic_weight.is_none()
                            && c.in_ch_offset == 0
                            && c.in_byte_offset == 0
                            && c.wrb_in.is_none()
                            && c.wrb_out.is_none()
                            && prog.ops[j].io.input_dtype == DType::Int8
                            && prog.ops[j].io.output_dtype == DType::Int8
                            && prog.ops[j].io.input_layout
                                == (SurfaceLayout::Nc1hwc2 { c2: 16 })
                            && prog.ops[j].io.output_layout
                                == (SurfaceLayout::Nc1hwc2 { c2: 16 }) =>
                    {
                        match conv_wt_banks(&prog.ops[j], c) {
                            Some(wb) => (true, c.weights_height, c.pads, c.lut_id, wb),
                            None => (false, 1, [0; 4], None, 0),
                        }
                    }
                    _ => (false, 1, [0; 4], None, 0),
                };
            // Guard: don't clobber different LUTs between Prod and Cons.
            let lut_conflict = prod_lut.is_some() && cons_lut.is_some() && prod_lut != cons_lut;
            if !prod_ok || !cons_ok || lut_conflict {
                i += 1;
                continue;
            }
            let prod_wt_start = TOTAL_NBUF_BANKS - prod_wt_banks;
            let cons_wt_start = TOTAL_NBUF_BANKS - cons_wt_banks;
            let upper_limit = prod_wt_start.min(cons_wt_start);
            let mid_h = prog.ops[i].io.output_height;
            let full_oh = prog.ops[j].io.output_height;
            let in_h = prog.ops[i].io.input_height;
            let in_w = prog.ops[i].io.input_width;
            let in_c = prog.ops[i].io.input_channels;
            let out_w = prog.ops[i].io.output_width;
            let out_c = prog.ops[i].io.output_channels;
            if full_oh <= 2 || in_h != mid_h || mid_h != full_oh || in_w != out_w {
                i += 1;
                continue;
            }
            // Pick largest strip height `strip_orows` such that producer input + intermediate
            // output (including consumer halo rows `cons_kh - 1`) fit disjointly below `upper_limit`.
            let min_strip = if cons_kh > 1 {
                (cons_kh * 3).max(prod_kh).max(4)
            } else {
                prod_kh.max(2)
            };
            let mut best_strip = 0u32;
            let mut best_in_b = 0u32;
            let mut best_out_b = 0u32;
            for r in (min_strip..full_oh).rev() {
                let mid_rows = (r + cons_kh - 1).min(mid_h);
                let prod_irows = (mid_rows + prod_kh - 1).min(in_h);
                let ib = feature_banks_64b(in_w, prod_irows, in_c);
                let ob = feature_banks_64b(out_w, mid_rows, out_c);
                if ib + ob <= upper_limit {
                    best_strip = r;
                    best_in_b = ib;
                    best_out_b = ob;
                    break;
                }
            }
            if best_strip == 0 {
                i += 1;
                continue;
            }
            let n_strips = full_oh.div_ceil(best_strip) as usize;
            let orig_tasks = prog.ops[i].tasks.len() + prog.ops[j].tasks.len();
            if n_strips > orig_tasks * 2 {
                i += 1;
                continue;
            }
            // If we bridged an intervening `LutInit`, hoist it right before `Prod` so `Prod` and
            // `Cons` become strictly adjacent (`prod_idx = i + 1`, `cons_idx = i + 2`).
            let (prod_idx, cons_idx) = if hoisted_lut {
                prog.ops.swap(i, i + 1);
                (i + 1, i + 2)
            } else {
                (i, i + 1)
            };
            let [prod_pad_top, prod_pad_left, prod_pad_bottom, prod_pad_right] = prod_pads;
            let [cons_pad_top, cons_pad_left, cons_pad_bottom, cons_pad_right] = cons_pads;
            let line_in = in_w * crate::backend::task_split::FEATURE_ATOMIC_SIZE;
            let line_out = prog.ops[cons_idx].io.output_width
                * crate::backend::task_split::FEATURE_ATOMIC_SIZE;
            let mut prod_tasks = Vec::with_capacity(n_strips);
            let mut cons_tasks = Vec::with_capacity(n_strips);
            let mut out_start = 0u32;
            while out_start < full_oh {
                let out_end = (out_start + best_strip).min(full_oh);
                let win_orows = out_end - out_start;
                let last_cons = out_end >= full_oh;

                // Consumer strip reads `mid_lo..=mid_hi` from NBUF (written by Producer).
                let mid_lo = out_start.saturating_sub(cons_pad_top);
                let cons_hi_raw = (out_end - 1) + cons_kh - 1;
                let mid_hi = (mid_h - 1).min(cons_hi_raw.saturating_sub(cons_pad_top));
                let mid_rows = mid_hi - mid_lo + 1;

                // Producer strip computes `mid_lo..=mid_hi` from DDR `in_lo..=in_hi`.
                let in_lo = mid_lo.saturating_sub(prod_pad_top);
                let prod_hi_raw = mid_hi + prod_kh - 1;
                let in_hi = (in_h - 1).min(prod_hi_raw.saturating_sub(prod_pad_top));
                let win_irows = in_hi - in_lo + 1;
                let last_prod = mid_hi + 1 >= mid_h;

                // num = 0 on every interleaved strip so weights reload cleanly without
                // clobbering across producer/consumer alternation.
                prod_tasks.push(crate::backend::task_split::SplitTask {
                    num: 0,
                    input_width: in_w,
                    input_height: win_irows,
                    output_width: out_w,
                    output_height: mid_rows,
                    staged_rows: win_irows,
                    input_offset: in_lo * line_in,
                    output_offset: 0,
                    cbuf_input_row_start: 0,
                    cbuf_reuse_row: 0,
                    input_banks: best_in_b.max(1),
                    weights_banks: prod_wt_banks,
                    pad_top: if mid_lo == 0 { prod_pad_top } else { 0 },
                    pad_bottom: if last_prod { prod_pad_bottom } else { 0 },
                    pad_left: prod_pad_left,
                    pad_right: prod_pad_right,
                });
                cons_tasks.push(crate::backend::task_split::SplitTask {
                    num: 0,
                    input_width: out_w,
                    input_height: mid_rows,
                    output_width: prog.ops[cons_idx].io.output_width,
                    output_height: win_orows,
                    staged_rows: mid_rows,
                    input_offset: 0,
                    output_offset: out_start * line_out,
                    cbuf_input_row_start: 0,
                    cbuf_reuse_row: 0,
                    input_banks: best_out_b.max(1),
                    weights_banks: cons_wt_banks,
                    pad_top: if out_start == 0 { cons_pad_top } else { 0 },
                    pad_bottom: if last_cons { cons_pad_bottom } else { 0 },
                    pad_left: cons_pad_left,
                    pad_right: cons_pad_right,
                });
                out_start = out_end;
            }
            prog.ops[prod_idx].tasks = prod_tasks;
            prog.ops[cons_idx].tasks = cons_tasks;
            prog.ops[prod_idx].wrb_strip_partner = Some(cons_idx);
            if let ScheduledOpKind::Conv(c) = &mut prog.ops[prod_idx].kind {
                c.wrb_out = Some(WrbOutSpec {
                    start_bank: best_in_b,
                    bank_num: best_out_b,
                    wt_start_bank: prod_wt_start,
                });
            }
            if let ScheduledOpKind::Conv(c) = &mut prog.ops[cons_idx].kind {
                c.wrb_in = Some(WrbInSpec {
                    start_bank: best_in_b,
                    bank_num: best_out_b,
                    wt_start_bank: cons_wt_start,
                });
            }
            if let Some(bid) = prog.tensor_buf.get(out_idx).and_then(|&b| b) {
                saved_scratch_bytes += prog.scratch_bufs[bid].size;
                prog.scratch_bufs[bid].size = 0;
            }
            strip_linked += 1;
            i = cons_idx + 1;
        }

        if linked > 0 || strip_linked > 0 {
            eprintln!(
                "[nbuf_wrb] Linked {linked} single-task + {strip_linked} strip-fused Conv->Conv edge(s) via RV1126B NBUF_WRB (saved {} KiB scratch)",
                saved_scratch_bytes / 1024
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_bank_ping_pong_and_conflict_guard() {
        // Op 0: input at [0, 1), out needs 1 bank, upper_limit = 6 -> out at bank 1.
        assert_eq!(pick_linear_out_bank(0, 1, 1, 6), Some(1));
        // Op 1: input at [1, 2), out needs 1 bank, upper_limit = 6 -> ping-pong back to bank 0!
        assert_eq!(pick_linear_out_bank(1, 2, 1, 6), Some(0));
        // Op 2: input at [0, 2), out needs 2 banks, upper_limit = 5 -> out at bank 2..4.
        assert_eq!(pick_linear_out_bank(0, 2, 2, 5), Some(2));
        // Conflict: input at [0, 3), out needs 3 banks, upper_limit = 5 -> cannot fit.
        assert_eq!(pick_linear_out_bank(0, 3, 3, 5), None);
    }
}
