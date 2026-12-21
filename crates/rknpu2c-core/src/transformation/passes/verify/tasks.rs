// SPDX-License-Identifier: AGPL-3.0-only
//! Validate resource use and DMA windows after each tiling transformation.
use crate::backend::task_split::SplitTask;
use crate::ir::graph::DType;
use crate::ir::schedule::*;
use crate::target::TargetSpec;
use crate::transformation::analysis::cbuf::verify_weight_ring;
use crate::transformation::analysis::cna::{
    is_fc_3x3_rgb, is_fc_4x4_rgb, is_fp16_single_channel_stem,
};
use crate::transformation::analysis::dpu::{needs_channel_windows, paired_read, CHANNEL_LIMIT};
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use anyhow::{ensure, Context, Result};
fn conv_window(io: &TensorIoMeta, c: &ConvDesc, t: &SplitTask) -> Result<()> {
    ensure!(
        t.input_width == io.input_width && t.output_width == io.output_width,
        "invalid CNA tile geometry"
    );
    let rows = u64::from(t.input_height);
    if is_fc_4x4_rgb(io, c) {
        ensure!(
            u64::from(t.output_width) * u64::from(t.output_height) <= 5040,
            "RGB output window exceeds 5040 entries"
        );
        return Ok(());
    }
    if is_fc_3x3_rgb(io, c) {
        ensure!(
            t.input_banks.checked_add(t.weights_banks) == Some(8)
                && t.input_banks >= 4
                && t.weights_banks >= 2,
            "invalid RGB FirstConv CBUF split {}/{}",
            t.input_banks,
            t.weights_banks
        );
        verify_weight_ring(io, c, t.weights_banks)?;
        ensure!(
            rows * u64::from(t.input_width / 16 + 1) <= u64::from(t.input_banks) * 1024,
            "RGB input window exceeds {} banks",
            t.input_banks
        );
        return Ok(());
    }
    if is_fp16_single_channel_stem(io, c) {
        ensure!(
            t.input_width % 8 == 0 && rows * u64::from(t.input_width / 8) <= 4096,
            "invalid FP16 FirstConv input window"
        );
        return Ok(());
    }
    let (db, wb) = if let Some(wi) = c.wrb_in {
        ensure!(
            wi.start_bank
                .checked_add(wi.bank_num)
                .is_some_and(|end| end <= wi.wt_start_bank),
            "WRB input overlaps weights"
        );
        (
            wi.bank_num,
            8u32.checked_sub(wi.wt_start_bank)
                .context("WRB weight bank outside CBUF")?,
        )
    } else if let Some(wo) = c.wrb_out {
        (
            t.input_banks,
            8u32.checked_sub(wo.wt_start_bank)
                .context("WRB weight bank outside CBUF")?,
        )
    } else {
        ensure!(
            t.input_banks.checked_add(t.weights_banks) == Some(8),
            "invalid CBUF split {}/{}",
            t.input_banks,
            t.weights_banks
        );
        (t.input_banks, t.weights_banks)
    };
    verify_weight_ring(io, c, wb)?;
    let row = |w: u32, ch: u32, dt: DType| {
        let atoms = (u64::from(ch) * dt.byte_width() as u64).div_ceil(16);
        let width = u64::from(w);
        (atoms / 4) * width
            + if atoms % 4 == 3 {
                width
            } else {
                (atoms % 4 * width).div_ceil(4)
            }
    };
    let entries = row(t.input_width, io.input_channels, io.input_dtype);
    let staged = u64::from(t.cbuf_input_row_start)
        + u64::from(if t.staged_rows == 0 {
            t.input_height
        } else {
            t.staged_rows
        });
    ensure!(
        t.cbuf_reuse_row <= t.cbuf_input_row_start
            && u64::from(t.cbuf_reuse_row) + u64::from(t.input_height) <= staged,
        "CNA reuse window {}..{} outside staged CBUF rows 0..{staged} (stage start {})",
        t.cbuf_reuse_row,
        u64::from(t.cbuf_reuse_row) + u64::from(t.input_height),
        t.cbuf_input_row_start
    );
    let used = entries * rows.max(staged);
    ensure!(
        used <= u64::from(db) * 1024,
        "CNA input needs {used} entries in {db} banks"
    );
    if let Some(wo) = c.wrb_out {
        let start = c.wrb_in.map_or(0, |v| v.start_bank);
        let end = wo
            .start_bank
            .checked_add(wo.bank_num)
            .context("WRB bank overflow")?;
        ensure!(
            end <= wo.wt_start_bank
                && wo.wt_start_bank == 8 - wb
                && (end <= start || wo.start_bank >= start + used.div_ceil(1024) as u32),
            "WRB output overlaps input or weights"
        );
        ensure!(
            row(t.output_width, io.output_channels, io.output_dtype) * u64::from(t.output_height)
                <= u64::from(wo.bank_num) * 1024,
            "WRB output exceeds assigned banks"
        );
    }
    Ok(())
}

fn check_range(prog: &ScheduledProgram<'_>, id: usize, end: u64) -> Result<()> {
    let bid = prog
        .tensor_buf
        .get(id)
        .copied()
        .flatten()
        .context("missing scratch binding")?;
    let buf = prog
        .scratch_bufs
        .get(bid)
        .context("missing scratch buffer")?;
    let last = u64::from(prog.tensor_offsets[id]) + end;
    ensure!(
        last <= buf.size as u64,
        "surface {id} ends at byte {last} in {}-byte buffer {bid}",
        buf.size
    );
    Ok(())
}

pub struct VerifyTasksPass;
impl SchedulePass for VerifyTasksPass {
    fn name(&self) -> &'static str {
        "VerifyTasks"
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
        for (i, op) in prog.ops.iter().enumerate() {
            verify_op(prog, op)
                .with_context(|| format!("F3 schedule op #{i} output s{}", op.io.output_index))?;
        }
        Ok(())
    }
}
fn verify_op(prog: &ScheduledProgram<'_>, op: &ScheduledOp) -> Result<()> {
    let io = &op.io;
    if matches!(op.kind, ScheduledOpKind::LutInit { .. }) {
        return Ok(());
    }
    ensure!(
            !op.tasks.is_empty() || op.is_concat_aliased(),
            "no legal F3 task partition for {}x{}x{} -> {}x{}x{} (check CBUF row window, weight ring and field limits)",
            io.input_width,io.input_height,io.input_channels,io.output_width,io.output_height,io.output_channels
        );
    ensure!(
        ![
            io.input_height,
            io.input_width,
            io.input_channels,
            io.output_height,
            io.output_width,
            io.output_channels
        ]
        .contains(&0),
        "zero hardware extent"
    );
    let plane = u64::from(io.output_width) * u64::from(io.output_height) * 16;
    let lanes = if io.output_dtype == DType::Fp16 {
        8
    } else {
        16
    };
    if !matches!(&op.kind,ScheduledOpKind::Conv(c) if c.wrb_out.is_some()) {
        check_range(
            prog,
            io.output_index,
            plane * u64::from(io.output_channels.div_ceil(lanes)),
        )?;
    }
    match &op.kind {
        ScheduledOpKind::Conv(c) => {
            if c.ew_add.is_some() {
                ensure!(
                    paired_read(io.output_channels, io.output_dtype),
                    "partial paired ERDMA read"
                );
            }
            let mut y = 0u64;
            for (i, t) in op.tasks.iter().enumerate() {
                conv_window(io, c, t).with_context(|| format!("tile {i}"))?;
                if c.wrb_out.is_none() {
                    ensure!(
                        u64::from(t.output_offset) == y * u64::from(io.output_width) * 16,
                        "noncontiguous CNA output tile {i}"
                    );
                    y += u64::from(t.output_height);
                }
            }
            ensure!(
                c.wrb_out.is_some() || y == u64::from(io.output_height),
                "CNA tiles cover {y} output rows, expected {}",
                io.output_height
            );
        }
        kind if needs_channel_windows(io, kind) => {
            let pixels = u64::from(io.output_width) * u64::from(io.output_height);
            let mut channel = 0u32;
            let in_bytes = io.input_dtype.byte_width() as u64;
            let out_bytes = io.output_dtype.byte_width() as u64;
            // A window must begin on a complete surface in both layouts.
            for t in &op.tasks {
                let elements = u64::from(channel)
                    .checked_mul(pixels)
                    .context("DPU plane overflow")?;
                let count = t.input_banks;
                ensure!(
                    (1..=CHANNEL_LIMIT).contains(&count)
                        && count <= io.output_channels - channel
                        && u64::from(channel) * in_bytes % 16 == 0
                        && u64::from(channel) * out_bytes % 16 == 0
                        && elements.checked_mul(in_bytes) == Some(u64::from(t.input_offset))
                        && elements.checked_mul(out_bytes) == Some(u64::from(t.output_offset)),
                    "invalid DPU channel window at channel {channel}"
                );
                channel += count;
            }
            ensure!(
                channel == io.output_channels,
                "incomplete DPU channel coverage"
            );
        }
        ScheduledOpKind::MaxPool(p) => {
            let (mut x, mut y, mut band) = (0u64, 0u64, 0u64);
            let (iw, ih) = (u64::from(io.input_width), u64::from(io.input_height));
            let (ow, oh) = (u64::from(io.output_width), u64::from(io.output_height));
            for t in &op.tasks {
                ensure!(
                    t.weights_banks > 0 && t.weights_banks <= 64 / p.kh.saturating_sub(1).max(1),
                    "PPU strip width {} exceeds line buffer at kh={}",
                    t.weights_banks,
                    p.kh
                );
                ensure!(t.input_banks > 0, "empty PPU strip input");
                let h = if t.output_height == 0 {
                    oh
                } else {
                    u64::from(t.output_height)
                };
                let input_h = if t.input_height == 0 {
                    ih
                } else {
                    u64::from(t.input_height)
                };
                if x == 0 {
                    band = h;
                }
                ensure!(
                    h == band && u64::from(t.output_offset) == (y * ow + x) * 16,
                    "PPU output strips overlap or leave a gap at ({x},{y})"
                );
                let src = u64::from(t.input_offset) / 16;
                ensure!(
                    t.input_offset % 16 == 0
                        && src % iw + u64::from(t.input_banks) <= iw
                        && src / iw + input_h <= ih,
                    "PPU read outside input plane at byte {}",
                    t.input_offset
                );
                x += u64::from(t.weights_banks);
                ensure!(x <= ow && y + h <= oh, "PPU write outside output plane");
                if x == ow {
                    x = 0;
                    y += h;
                }
            }
            ensure!(x == 0 && y == oh, "incomplete PPU output plane");
        }
        ScheduledOpKind::Resize => {
            let input_plane = u64::from(io.input_width) * u64::from(io.input_height) * 16;
            ensure!(
                u64::from(io.input_height) * u64::from(io.output_width)
                    == u64::from(io.input_width) * u64::from(io.output_height)
                    && io.input_channels == io.output_channels,
                "unsupported unpool geometry"
            );
            let planes = io.output_channels.div_ceil(lanes) as usize;
            let has_flush = op.tasks.len() == planes + 1
                && op.tasks.last().is_some_and(|t| {
                    t.num as usize == planes
                        && t.input_banks == 1
                        && t.input_offset == 0
                        && t.output_offset == 0
                });
            ensure!(
                op.tasks.len() == planes || has_flush,
                "incomplete unpool planes"
            );
            for (i, t) in op.tasks.iter().take(planes).enumerate() {
                ensure!(
                    t.num as usize == i
                        && t.input_banks == 0
                        && u64::from(t.output_offset) == plane * i as u64
                        && u64::from(t.input_offset) == input_plane * i as u64,
                    "invalid unpool plane {i}"
                );
            }
        }
        ScheduledOpKind::Concat(c) => {
            ensure!(
                c.inputs.len() == c.channels.len() && c.inputs.len() == c.branch_aliased.len(),
                "inconsistent Concat bindings"
            );
            let mut off = 0;
            let mut tasks = op.tasks.iter();
            for (i, &ch) in c.channels.iter().enumerate() {
                let len = plane * u64::from(ch.div_ceil(lanes));
                if c.branch_aliased.get(i) == Some(&true) {
                    let src = c.inputs[i];
                    ensure!(
                        prog.tensor_buf[src] == prog.tensor_buf[io.output_index]
                            && u64::from(prog.tensor_offsets[src])
                                == u64::from(prog.tensor_offsets[io.output_index]) + off,
                        "incorrect Concat alias {i}"
                    );
                } else {
                    let t = tasks.next().context("missing Concat copy")?;
                    ensure!(
                        t.num as usize == i && u64::from(t.output_offset) == off,
                        "incorrect Concat copy {i}"
                    );
                }
                off += len;
                check_range(prog, io.output_index, off)?;
            }
            ensure!(tasks.next().is_none(), "extra Concat copies");
        }
        ScheduledOpKind::Fp16ToI8 { .. } => {
            let pixels = u64::from(io.output_width) * u64::from(io.output_height);
            let mut channel = 0u32;
            for t in &op.tasks {
                let count = if t.staged_rows > 0 {
                    t.staged_rows
                } else {
                    io.output_channels
                };
                let elements = u64::from(channel)
                    .checked_mul(pixels)
                    .context("Fp16ToI8 plane overflow")?;
                ensure!(
                    (1..=CHANNEL_LIMIT).contains(&count)
                        && count <= io.output_channels - channel
                        && channel % 16 == 0
                        && elements.checked_mul(2) == Some(u64::from(t.input_offset))
                        && Some(elements) == Some(u64::from(t.output_offset)),
                    "invalid Fp16ToI8 channel window at channel {channel} (count={count})"
                );
                channel += count;
            }
            ensure!(
                channel == io.output_channels,
                "incomplete Fp16ToI8 channel coverage ({channel} != {})",
                io.output_channels
            );
        }
        _ => {}
    }
    Ok(())
}
