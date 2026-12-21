// SPDX-License-Identifier: AGPL-3.0-only
use crate::ir::schedule::ScheduledOpKind;
use crate::transformation::analysis::cbuf::{
    resident_capacity, verify_weight_ring, TOTAL_NBUF_BANKS,
};
use crate::transformation::analysis::cna::{
    fetch_bytes, is_fc_3x3_rgb, is_fc_4x4_rgb, is_fp16_single_channel_stem,
};
use crate::transformation::passes::{Command, CommandPass};
use anyhow::{ensure, Context, Result};
use rknpu_pac::f3::{self as pac, cna};

pub struct VerifyCommandBindingsPass;

impl CommandPass for VerifyCommandBindingsPass {
    fn name(&self) -> &'static str {
        "VerifyCommandBindings"
    }

    fn run(&mut self, cmd: &Command<'_>) -> Result<()> {
        verify_dma(cmd, cmd.op, cmd.tile)?;
        if let Some((partner, tile)) = cmd.partner {
            verify_dma(cmd, partner, tile)?;
        }
        let op = cmd.op;
        let t = cmd.tile;
        let regs = cmd.words;
        let ScheduledOpKind::Conv(c) = &op.kind else {
            return Ok(());
        };
        let read = |addr| {
            regs.iter()
                .rev()
                .find_map(|&w| {
                    let (t, r, v) = pac::unpack_word(w);
                    (t == pac::TARGET_CNA && r == addr).then_some(v)
                })
                .ok_or_else(|| anyhow::anyhow!("missing CNA write at {addr:#x}"))
        };
        let io = &op.io;
        let dpu = |addr| {
            regs.iter()
                .rev()
                .find_map(|&w| {
                    let (t, r, v) = pac::unpack_word(w);
                    (t == pac::TARGET_DPU && r == addr).then_some(v)
                })
                .ok_or_else(|| anyhow::anyhow!("missing DPU write at {addr:#x}"))
        };
        let wdma = pac::dpu::wdma_size_0::R::new(dpu(pac::dpu::wdma_size_0::ADDR)?);
        ensure!(
            wdma.size_c_wdma() + 1 == io.output_channels,
            "WDMA channel count differs from scheduled output"
        );
        let bytes = read(cna::weight_size0::ADDR)?;
        ensure!(
            u64::from(bytes) == fetch_bytes(io, c),
            "CNA fetch length mismatch"
        );
        let banks = cna::cbuf_bank_cfg::R::new(read(cna::cbuf_bank_cfg::ADDR)?);
        let weight_start =
            cna::cbuf_wt_addr::R::new(read(cna::cbuf_wt_addr::ADDR)?).wt_start_bank();
        // Reconstruct capacity from the final writes even when the schedule
        // and the encoder agree on an unsafe partition.
        let wb = TOTAL_NBUF_BANKS
            .checked_sub(weight_start)
            .context("weight start outside CBUF")?;
        let con = cna::cbuf_con0::R::new(read(cna::cbuf_con0::ADDR)?);
        if con.weight_reuse() {
            ensure!(
                t.num > 0
                    && op
                        .tasks
                        .get(t.num as usize)
                        .is_some_and(|tile| std::ptr::eq(tile, t))
                    && u64::from(bytes) <= resident_capacity(wb),
                "CBUF weight reuse requires a previous tile and resident weights"
            );
        }
        use cna::conv_con1::{ConvMode, Precision};
        let mode = cna::conv_con1::R::new(read(cna::conv_con1::ADDR)?);
        let precision = if io.input_dtype == crate::ir::graph::DType::Fp16 {
            Precision::Fp16
        } else {
            Precision::Int8
        };
        let kind = if is_fc_3x3_rgb(io, c) {
            ConvMode::FirstConvRgbF3
        } else if is_fc_4x4_rgb(io, c) || is_fp16_single_channel_stem(io, c) {
            ConvMode::FirstConvF3
        } else if c.depthwise {
            ConvMode::DepthwiseF3
        } else {
            ConvMode::Direct
        };
        ensure!(
            mode.conv_mode() == kind as u32
                && mode.proc_precision() == precision as u32
                && mode.weight_precision() == precision as u32
                && mode.in_precision() == precision as u32,
            "CNA mode or precision differs from scheduled weight layout"
        );
        verify_weight_ring(io, c, wb)?;
        // FirstConvF3 (4x4 RGB / 1ch FP16 stem) selects a dedicated partition at emission.
        // Direct, DepthwiseF3, and FirstConvRgbF3 tiles bind their exact CBUF split in the schedule.
        if matches!(
            kind,
            ConvMode::Direct | ConvMode::DepthwiseF3 | ConvMode::FirstConvRgbF3
        ) {
            let data = c.wrb_in.map_or(t.input_banks, |wi| wi.bank_num);
            let weight_matches = if let Some(wi) = c.wrb_in {
                weight_start == wi.wt_start_bank
            } else if let Some(wo) = c.wrb_out {
                weight_start == wo.wt_start_bank
            } else {
                wb == t.weights_banks && weight_start == data
            };
            ensure!(
                banks.bits7_0() == data && banks.bits15_8() == data && weight_matches,
                "encoded CNA banks differ from schedule"
            );
        }
        ensure!(
            con.data_reuse() == c.wrb_in.is_some(),
            "CBUF input ownership mismatch"
        );
        let mut expected = [0; 4];
        if !con.weight_reuse() {
            if let Some(d) = op.packed.dcomp {
                expected = [d.ctrl, d.regnum, d.amount0, d.amount1];
            }
        }
        let actual = [
            read(cna::dcomp_ctrl::ADDR)?,
            read(cna::dcomp_regnum::ADDR)?,
            read(cna::dcomp_amount0::ADDR)?,
            read(cna::dcomp_amount1::ADDR)?,
        ];
        ensure!(
            actual == expected,
            "DCOMP control or amounts inconsistent with weight residency"
        );

        Ok(())
    }
}

// Bind decoded addresses back to the graph's owners. A valid fence is
// insufficient if a later register write redirected a DMA to a different view.
fn verify_dma(
    cmd: &Command<'_>,
    op: &crate::ir::schedule::ScheduledOp,
    t: &crate::backend::task_split::SplitTask,
) -> Result<()> {
    use crate::ir::engine::EwBroadcast;
    use crate::ir::schedule::{ScheduledOpKind::*, ALIGN_ARENA};
    let prog = cmd.program;
    let base = |s| u64::from(prog.tensor_addr(s));
    let check = |target, register, expected: u64| -> Result<()> {
        let actual = cmd.words.iter().rev().find_map(|&w| {
            let (id, addr, value) = pac::unpack_word(w);
            (id == target && addr == register).then_some(u64::from(value))
        });
        ensure!(
            actual == Some(expected),
            "DMA binding {target:#x}/{register:#x}: expected {expected:#x}, decoded {actual:?}"
        );
        Ok(())
    };
    let io = &op.io;
    let k = t.num as usize;
    let x = match &op.kind {
        Concat(c) => c.inputs[k],
        SpatialConcat(c) => c.inputs[k],
        AtomTranspose(c) => c.inputs[k],
        SpatialScatter2D(c) => c.inputs[k],
        _ => io.input_index,
    };
    let mut src = base(x) + u64::from(t.input_offset);
    let mut dst = base(io.output_index) + u64::from(t.output_offset);
    let elem = io.input_dtype.byte_width() as u64;
    let plane = u64::from(io.output_width) * u64::from(io.output_height);
    let ew = |addr| {
        check(
            pac::TARGET_DPU_RDMA,
            pac::dpu_rdma::ew_base_addr::ADDR,
            addr,
        )
    };
    match &op.kind {
        LutInit { .. } => {
            dst =
                u64::from(prog.scratch_offset) + u64::from(prog.internal_size) - ALIGN_ARENA as u64;
            src = dst;
        }
        Conv(c) => {
            src += u64::from(c.in_byte_offset)
                + u64::from(c.in_ch_offset)
                    * elem
                    * u64::from(t.input_width)
                    * u64::from(io.input_height);
            check(pac::TARGET_CNA, cna::feature_data_addr::ADDR, src)?;
            if let Some((w, off)) = c.dynamic_weight {
                check(
                    pac::TARGET_CNA,
                    cna::dcomp_addr::ADDR,
                    base(w) + u64::from(off),
                )?;
            }
            if let Some((r, _, _)) = c.ew_add {
                ew(base(r) + u64::from(t.output_offset))?;
            }
        }
        Elementwise(e) => {
            src += u64::from(e.a_ch_offset) * elem * plane;
            let b = if e.input_b_is_const {
                u64::from(op.packed.weight_arena_off)
            } else {
                base(e.input_b_index)
            };
            let off = u64::from(e.b_ch_offset) * elem;
            ew(b + match e.broadcast {
                EwBroadcast::PerChannel => off,
                EwBroadcast::PerChannelByPixel => off * plane,
                EwBroadcast::PerPixel => off * plane + u64::from(t.input_offset),
            })?;
        }
        AtomTranspose(c) => dst += u64::from(c.dst_pix_offs[k]) * 16,
        SpatialCrop2D(c) => {
            src += (u64::from(c.y0) * u64::from(io.input_width) + u64::from(c.x0)) * 16
        }
        SpatialScatter2D(c) => {
            dst += (u64::from(t.num / c.grid_w) * u64::from(c.tile_h) * u64::from(io.output_width)
                + u64::from(t.num % c.grid_w) * u64::from(c.tile_w))
                * 16
        }
        Fp16ToI8 { quantize } => {
            let channels = if t.staged_rows > 0 {
                t.staged_rows
            } else {
                io.output_channels
            };
            if channels > 8 {
                ew(src + plane * 16)?;
            } else if *quantize {
                ew(src)?;
            }
        }
        _ => {}
    }
    if matches!(op.kind, MaxPool(_) | SpatialCrop2D(_) | SpatialScatter2D(_)) {
        check(
            pac::TARGET_PPU_RDMA,
            pac::ppu_rdma::src_base_addr::ADDR,
            src,
        )?;
        check(pac::TARGET_PPU, pac::ppu::dst_base_addr::ADDR, dst)
    } else {
        if !matches!(op.kind, Conv(_)) {
            check(
                pac::TARGET_DPU_RDMA,
                pac::dpu_rdma::src_base_addr::ADDR,
                src,
            )?;
        }
        check(pac::TARGET_DPU, pac::dpu::dst_base_addr::ADDR, dst)
    }
}
