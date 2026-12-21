// SPDX-License-Identifier: AGPL-3.0-only
//! Verify placement of immutable payloads and scratch bindings.
use crate::ir::schedule::*;
use crate::target::TargetSpec;
use crate::transformation::passes::pack_coefs::conv_bias_table_bytes;
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use anyhow::{ensure, Context, Result};
pub struct VerifyArenaPass;
impl SchedulePass for VerifyArenaPass {
    fn name(&self) -> &'static str {
        "VerifyArena"
    }
    fn preserves_dependencies(&self) -> bool {
        true
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        _target: &TargetSpec,
        _: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        let end = u64::from(prog.scratch_offset) + u64::from(prog.internal_size);
        ensure!(end <= u64::from(u32::MAX), "arena exceeds F3 address range");
        let has_lut = prog
            .ops
            .iter()
            .any(|op| matches!(op.kind, ScheduledOpKind::LutInit { .. }));
        let reserved = if has_lut { ALIGN_ARENA as u64 } else { 0 };
        ensure!(
            u64::from(prog.internal_size) >= reserved,
            "missing LUT DMA scratch"
        );
        for &bid in prog.tensor_buf.iter().flatten() {
            let buf = &prog.scratch_bufs[bid];
            let start = buf.arena_off.context("missing arena placement")?;
            ensure!(
                start >= prog.scratch_offset
                    && u64::from(start) + buf.size as u64 <= end - reserved,
                "buffer {bid} outside scratch"
            );
        }

        let misc = match prog.layout_mode {
            ArenaLayoutMode::Compact => u64::from(prog.regcmd_size),
            ArenaLayoutMode::Resident { .. } => {
                ensure!(
                    u64::from(prog.misc_offset) == u64::from(prog.resident_size),
                    "dynamic misc must start immediately after resident bank"
                );
                ensure!(
                    u64::from(prog.regcmd_offset) >= end,
                    "tail RegCmd arena overlaps scratch"
                );
                u64::from(prog.misc_offset)
            }
        };
        let weights = misc + u64::from(prog.misc_size);
        ensure!(
            weights + u64::from(prog.weight_size) == u64::from(prog.scratch_offset),
            "immutable arenas overlap scratch or overflow the address space"
        );
        let mut previous = misc;
        let mut slices = prog.misc_slices.iter();
        let mut blobs = Vec::new();
        for (i, op) in prog.ops.iter().enumerate() {
            if let Some(data) = &op.packed.biases {
                ensure!(
                    op.packed.resident_bias.is_none(),
                    "op {i}: cannot have both owned and resident biases"
                );
                let &(addr, len) = slices.next().context("missing coefficient slice")?;
                let start = u64::from(addr);
                ensure!(
                    addr == op.packed.bias_arena_off
                        && len <= data.len()
                        && start >= previous
                        && start + len as u64 <= weights,
                    "op {i}: invalid coefficient region"
                );
                previous = start + len as u64;
            } else if let Some((offset, len)) = op.packed.resident_bias {
                ensure!(
                    matches!(prog.layout_mode, ArenaLayoutMode::Resident { .. }),
                    "op {i}: resident bias outside Resident layout mode"
                );
                ensure!(
                    offset == op.packed.bias_arena_off,
                    "op {i}: resident bias offset {offset} differs from bias_arena_off {}",
                    op.packed.bias_arena_off
                );
                ensure!(
                    (offset as usize) % ALIGN_ARENA == 0,
                    "op {i}: resident bias offset {offset} is not {ALIGN_ARENA}-byte aligned"
                );
                let required = match &op.kind {
                    ScheduledOpKind::Conv(c) => conv_bias_table_bytes(&op.io, c),
                    _ => 0,
                };
                let eff_len = len.max(required);
                ensure!(eff_len > 0, "op {i}: empty resident bias");
                let eff_len_u32 = u32::try_from(eff_len)
                    .ok()
                    .context("resident bias length overflows u32")?;
                let end = offset
                    .checked_add(eff_len_u32)
                    .context("resident bias address overflow")?;
                ensure!(
                    end <= prog.resident_size,
                    "op {i}: resident bias [{offset}..{end}) outside resident bank {}",
                    prog.resident_size
                );
                if let ScheduledOpKind::Conv(c) = &op.kind {
                    if c.bn_offset > 0 {
                        ensure!(
                            (c.bn_offset as usize) % ALIGN_ARENA == 0,
                            "op {i}: resident BN offset {} is not {ALIGN_ARENA}-byte aligned",
                            c.bn_offset
                        );
                        let bn_start = offset
                            .checked_add(c.bn_offset)
                            .context("resident BN start address overflow")?;
                        let n_groups = (op.io.output_channels as usize).div_ceil(8).max(1);
                        let bn_bytes = u32::try_from(n_groups * 64)
                            .ok()
                            .context("resident BN length overflows u32")?;
                        let bn_end = bn_start
                            .checked_add(bn_bytes)
                            .context("resident BN end address overflow")?;
                        ensure!(
                            bn_end <= prog.resident_size,
                            "op {i}: resident BN [{bn_start}..{bn_end}) outside resident bank {}",
                            prog.resident_size
                        );
                    }
                }
            }
            match op.packed.weights.as_ref() {
                Some(ParamBuf::Owned(data)) => {
                    let start = u64::from(op.packed.weight_arena_off);
                    let end = start + data.len() as u64;
                    ensure!(
                        start >= weights && end <= u64::from(prog.scratch_offset),
                        "op {i}: invalid weight region"
                    );
                    blobs.push((start, end, data));
                }
                Some(ParamBuf::Resident { offset, len }) => {
                    ensure!(
                        matches!(prog.layout_mode, ArenaLayoutMode::Resident { .. }),
                        "op {i}: resident weight outside Resident layout mode"
                    );
                    let start = u64::from(*offset);
                    let end = start + *len as u64;
                    ensure!(
                        *offset == op.packed.weight_arena_off
                            && end <= u64::from(prog.resident_size),
                        "op {i}: resident weight [{start}..{end}) outside resident bank"
                    );
                }
                None => {}
            }
        }
        ensure!(slices.next().is_none(), "unused coefficient slice");
        blobs.sort_unstable_by_key(|v| v.0);
        for pair in blobs.windows(2) {
            ensure!(
                pair[0].1 <= pair[1].0 || pair[0] == pair[1],
                "overlapping weight payloads at {}",
                pair[1].0
            );
        }
        Ok(())
    }
}

/// Validate contiguous reservations. The emitter checks individual PC counts.
pub struct VerifyCommandLayoutPass;
impl SchedulePass for VerifyCommandLayoutPass {
    fn name(&self) -> &'static str {
        "VerifyCommandLayout"
    }
    fn preserves_dependencies(&self) -> bool {
        true
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        _: &TargetSpec,
        _: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        let total_tasks = prog.task_packed.len();
        if matches!(prog.layout_mode, ArenaLayoutMode::Resident { .. }) && total_tasks == 0 {
            // Resident mode populates task_offs/task_packed during single-pass encode_commands_resident.
            return Ok(());
        }
        let steps = prog.emit_task_schedule();
        ensure!(
            steps.len() == total_tasks && total_tasks == prog.task_offs.len() && total_tasks > 0,
            "inconsistent task table"
        );
        let mut offset = 0u64;
        for (&off, &count) in prog.task_offs.iter().zip(&prog.task_packed) {
            ensure!(
                u64::from(off) == offset,
                "PC chain offset {off} differs from reserved offset {offset}"
            );
            offset += u64::from(count) * 8;
        }
        ensure!(
            offset <= u64::from(prog.regcmd_size),
            "PC chain exceeds command buffer"
        );

        Ok(())
    }
}
