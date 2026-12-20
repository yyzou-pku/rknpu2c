// SPDX-License-Identifier: AGPL-3.0-only
//! Mid-end pass: contiguous 4-arena DDR layout (RegCmd, Misc, Weights, Scratch)
//! with linear-scan best-fit liveness reuse for Scratch buffers > 16 MB.

use crate::backend::coefs::{align_up, coef_table_bytes, scale_table_bytes};
use crate::backend::regcmd::{emit_regcmd_f3, EmitCtx, RegCmdAddrs};
use crate::ir::schedule::{ScheduledOpKind, ScheduledProgram, ALIGN_ARENA};
use crate::transformation::passes::SchedulePass;
use crate::target::TargetSpec;
use anyhow::{Context, Result};

pub struct ArenaLayoutPass {
    pub fp16_io: bool,
}

impl SchedulePass for ArenaLayoutPass {
    fn name(&self) -> &'static str {
        "ArenaLayout"
    }

    fn run(&self, prog: &mut ScheduledProgram<'_>, _target: &TargetSpec) -> Result<()> {
        let num_ops = prog.ops.len();

        // 1. Measure per-task packed RegCmd lengths & offsets
        let mut total_u64: u32 = 0;
        let dummy_addrs = RegCmdAddrs {
            input_addr: 0,
            input_b_addr: 0,
            output_addr: 0,
            weight_addr: 0,
            bias_addr: 0,
            dcomp: None,
        };
        let mut prev_was_resize = false;
        for ((op_i, task_k), coissue) in prog.emit_task_schedule() {
            let op = &prog.ops[op_i];
            let task = &op.tasks[task_k];
            let is_resize = matches!(op.kind, ScheduledOpKind::Resize);
            let ctx = EmitCtx {
                luts: &prog.eng.luts,
                fp16_io: self.fp16_io,
                is_last_op: op_i + 1 == num_ops,
                sync_before: prev_was_resize && !is_resize,
            };
            prev_was_resize = is_resize;
            let mut raw_u64 =
                emit_regcmd_f3(&op.io, &op.kind, task, &dummy_addrs, &ctx)
                    .with_context(|| format!("RegCmd op {op_i}, tile {task_k}"))?
                    .len() as u32;
            if let Some((mp_i, mp_k)) = coissue {
                let mp_op = &prog.ops[mp_i];
                let mp_task = &mp_op.tasks[mp_k];
                let mp_ctx = EmitCtx {
                    luts: &prog.eng.luts,
                    fp16_io: self.fp16_io,
                    is_last_op: false,
                    sync_before: false,
                };
                let mp_u64 =
                    emit_regcmd_f3(&mp_op.io, &mp_op.kind, mp_task, &dummy_addrs, &mp_ctx)
                        .with_context(|| format!("RegCmd op {mp_i}, tile {mp_k}"))?
                        .len() as u32;
                // Co-issued PPU drops its own GLOBAL_OP_EN (combined into primary's)
                raw_u64 += mp_u64.saturating_sub(1);
            }
            let need = raw_u64 + 3;
            let packed = ((need + 1) / 2) * 2;
            prog.task_offs.push(total_u64 * 8);
            prog.task_packed.push(packed);
            total_u64 += packed;
        }
        prog.regcmd_size = align_up((total_u64 as usize) * 8, ALIGN_ARENA) as u32;

        // 2. Misc (biases / scalar BRDMA records) arena
        let mut misc_cursor: u32 = 0;
        for op in &mut prog.ops {
            if let Some(bm) = &op.packed.biases {
                let (has_bn, is_dw) = match &op.kind {
                    ScheduledOpKind::Conv(c) => (
                        c.bn_offset > 0
                            || (op.io.input_dtype == crate::ir::graph::DType::Fp16
                                && op.io.output_dtype == crate::ir::graph::DType::Fp16),
                        c.depthwise,
                    ),
                    ScheduledOpKind::I8ToFp16 | ScheduledOpKind::Fp16ToI8 { .. } => (true, false),
                    _ => (false, false),
                };
                let msz = if has_bn {
                    bm.len()
                } else {
                    let used_misc = align_up(
                        coef_table_bytes(is_dw, op.io.output_channels as usize)
                            + scale_table_bytes(op.io.output_channels as usize)
                            + 64,
                        64,
                    ) + 64;
                    used_misc.min(bm.len())
                };
                op.packed.bias_arena_off = prog.regcmd_size + misc_cursor;
                prog.misc_slices.push((op.packed.bias_arena_off, msz));
                misc_cursor += align_up(msz, ALIGN_ARENA) as u32;
            }
        }
        prog.misc_size = align_up(misc_cursor as usize, ALIGN_ARENA) as u32;

        // 3. Weights arena (64-byte aligned per op, deduplicating identical constant blobs
        // such as shared 64 KB BlockTranspose4x4 permutation tables and broadcast weights).
        let mut wt_cursor: u32 = 0;
        let mut wt_dedup: std::collections::HashMap<u64, Vec<(usize, u32)>> =
            std::collections::HashMap::new();
        for op_i in 0..prog.ops.len() {
            let found = if let Some(wm) = prog.ops[op_i].packed.weights.as_ref() {
                let mut h: u64 = 0xcbf2_9ce4_8422_2325;
                for &b in wm.iter() {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                }
                let mut reused_off = None;
                if let Some(bucket) = wt_dedup.get(&h) {
                    for &(prev_i, prev_off) in bucket {
                        if prog.ops[prev_i].packed.weights.as_deref() == Some(wm.as_slice()) {
                            reused_off = Some(prev_off);
                            break;
                        }
                    }
                }
                Some((h, wm.len(), reused_off))
            } else {
                None
            };
            if let Some((h, wm_len, reused_off)) = found {
                if let Some(off) = reused_off {
                    prog.ops[op_i].packed.weight_arena_off = off;
                } else {
                    let off = prog.regcmd_size + prog.misc_size + wt_cursor;
                    prog.ops[op_i].packed.weight_arena_off = off;
                    wt_dedup.entry(h).or_default().push((op_i, off));
                    wt_cursor += align_up(wm_len, ALIGN_ARENA) as u32;
                }
            }
        }
        prog.weight_size = align_up(wt_cursor as usize, ALIGN_ARENA) as u32;
        prog.scratch_offset = prog.regcmd_size + prog.misc_size + prog.weight_size;

        // 4. Scratch arena (linear-scan best-fit liveness reuse when raw > 16 MB)
        let num_surfaces = prog.eng.surfaces.len();
        let mut raw_scr_total: usize = 0;
        {
            let mut seen = vec![false; prog.scratch_bufs.len()];
            for idx in 0..num_surfaces {
                if let Some(buf_id) = prog.tensor_buf[idx] {
                    if !seen[buf_id] {
                        seen[buf_id] = true;
                        raw_scr_total += align_up(prog.scratch_bufs[buf_id].size, ALIGN_ARENA);
                    }
                }
            }
        }

        prog.internal_size = if raw_scr_total <= 1024 * 1024 {
            let mut scr_cursor: u32 = 0;
            for idx in 0..num_surfaces {
                if let Some(buf_id) = prog.tensor_buf[idx] {
                    if prog.scratch_bufs[buf_id].arena_off.is_none() {
                        prog.scratch_bufs[buf_id].arena_off =
                            Some(prog.scratch_offset + scr_cursor);
                        scr_cursor +=
                            align_up(prog.scratch_bufs[buf_id].size, ALIGN_ARENA) as u32;
                    }
                }
            }
            align_up(scr_cursor as usize, ALIGN_ARENA) as u32
        } else {
            let n_bufs = prog.scratch_bufs.len();
            let mut first_use = vec![usize::MAX; n_bufs];
            let mut last_use = vec![0usize; n_bufs];
            let mut mark = |tidx: usize, step: usize| {
                if let Some(bid) = prog.tensor_buf[tidx] {
                    first_use[bid] = first_use[bid].min(step);
                    last_use[bid] = last_use[bid].max(step);
                }
            };
            let end_step = prog.ops.len() + 1;
            // Pin graph inputs for the entire execution lifetime so intermediate ops
            // never overwrite the caller's input buffer across repeated inferences.
            for &inp in &prog.eng.inputs {
                mark(inp.0, 0);
                mark(inp.0, end_step);
            }
            for (op_i, op) in prog.ops.iter().enumerate() {
                match &op.kind {
                    ScheduledOpKind::LutInit { .. } => continue,
                    ScheduledOpKind::Concat(c) => {
                        for &ci in &c.inputs {
                            mark(ci, op_i);
                        }
                    }
                    ScheduledOpKind::SpatialConcat(sc) => {
                        for &ci in &sc.inputs {
                            mark(ci, op_i);
                        }
                    }
                    ScheduledOpKind::AtomTranspose(at) => {
                        for &ci in &at.inputs {
                            mark(ci, op_i);
                        }
                    }
                    ScheduledOpKind::SpatialScatter2D(sc) => {
                        for &ci in &sc.inputs {
                            mark(ci, op_i);
                        }
                    }
                    ScheduledOpKind::Elementwise(ew) => {
                        mark(op.io.input_index, op_i);
                        if !ew.input_b_is_const {
                            mark(ew.input_b_index, op_i);
                        }
                    }
                    ScheduledOpKind::Conv(c) => {
                        mark(op.io.input_index, op_i);
                        if let Some((wt_idx, _)) = c.dynamic_weight {
                            mark(wt_idx, op_i);
                        }
                        if let Some((b_idx, _, _)) = c.ew_add {
                            mark(b_idx, op_i);
                        }
                    }
                    _ => mark(op.io.input_index, op_i),
                }
                mark(op.io.output_index, op_i);
                if let Some(mp_i) = op.ppu_coissue_partner {
                    mark(prog.ops[mp_i].io.input_index, op_i);
                    mark(prog.ops[mp_i].io.output_index, op_i);
                }
            }
            for &out in &prog.eng.outputs {
                mark(out.0, end_step);
            }

            let active_bufs: Vec<usize> = (0..n_bufs)
                .filter(|&bid| first_use[bid] != usize::MAX)
                .collect();

            // Evaluate both Greedy-by-Size (TFLite/TVM style, minimizes fragmentation) and
            // Greedy-by-Birth-Time, and pick whichever yields the lower peak scratch arena.
            let pack = |order: &[usize]| -> (Vec<(usize, u32)>, u32) {
                let mut placed: Vec<(u32, u32, usize, usize)> = Vec::with_capacity(order.len());
                let mut offsets: Vec<(usize, u32)> = Vec::with_capacity(order.len());
                let mut peak: u32 = 0;
                for &bid in order {
                    let start_t = first_use[bid];
                    let end_t = last_use[bid];
                    let sz = align_up(prog.scratch_bufs[bid].size, ALIGN_ARENA) as u32;
                    let mut busy: Vec<(u32, u32)> = placed
                        .iter()
                        .filter(|&&(_, _, fu, lu)| fu <= end_t && lu >= start_t)
                        .map(|&(off, s, _, _)| (off, off + s))
                        .collect();
                    busy.sort_by_key(|&(s, _)| s);
                    let mut cand: u32 = 0;
                    for (bs, be) in busy {
                        if cand + sz <= bs {
                            break;
                        }
                        if be > cand {
                            cand = be;
                        }
                    }
                    offsets.push((bid, cand));
                    placed.push((cand, sz, start_t, end_t));
                    peak = peak.max(cand + sz);
                }
                (offsets, peak)
            };

            let mut by_size = active_bufs.clone();
            by_size.sort_by(|&a, &b| {
                prog.scratch_bufs[b]
                    .size
                    .cmp(&prog.scratch_bufs[a].size)
                    .then_with(|| first_use[a].cmp(&first_use[b]))
            });
            let mut by_birth = active_bufs;
            by_birth.sort_by(|&a, &b| {
                first_use[a]
                    .cmp(&first_use[b])
                    .then_with(|| prog.scratch_bufs[b].size.cmp(&prog.scratch_bufs[a].size))
            });

            let (offs_sz, peak_sz) = pack(&by_size);
            let (offs_bt, peak_bt) = pack(&by_birth);
            let (best_offs, peak) = if peak_sz <= peak_bt {
                (offs_sz, peak_sz)
            } else {
                (offs_bt, peak_bt)
            };
            for (bid, cand) in best_offs {
                prog.scratch_bufs[bid].arena_off = Some(prog.scratch_offset + cand);
            }
            align_up(peak as usize, ALIGN_ARENA) as u32
        };

        Ok(())
    }
}
