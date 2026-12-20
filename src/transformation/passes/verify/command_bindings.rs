// SPDX-License-Identifier: AGPL-3.0-only
use crate::ir::schedule::ScheduledOpKind;
use crate::transformation::analysis::cna::fetch_bytes;
use crate::transformation::analysis::cna::{is_fp16_single_channel_stem, is_tight_rgb_conv};
use crate::transformation::passes::{Command, CommandPass};
use anyhow::{ensure, Result};
use rknpu_pac::f3::{self as pac, cna};

pub(crate) struct VerifyCommandBindingsPass;

impl CommandPass for VerifyCommandBindingsPass {
    fn name(&self) -> &'static str {
        "VerifyCommandBindings"
    }

    fn run(&self, cmd: &Command<'_>) -> Result<()> {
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
        // FirstConv selects a dedicated partition at emission. Only ordinary
        // and WRB tiles carry a binding for the partition in the schedule.
        if !is_tight_rgb_conv(io, c) && !is_fp16_single_channel_stem(io, c) {
            let data = c.wrb_in.map_or(t.input_banks, |wi| wi.bank_num);
            let weight_matches = if let Some(wi) = c.wrb_in {
                weight_start == wi.wt_start_bank
            } else if let Some(wo) = c.wrb_out {
                weight_start == wo.wt_start_bank
            } else {
                weight_start.checked_add(t.weights_banks) == Some(8)
            };
            ensure!(
                banks.bits7_0() == data && banks.bits15_8() == data && weight_matches,
                "encoded CNA banks differ from schedule"
            );
        }
        let con = cna::cbuf_con0::R::new(read(cna::cbuf_con0::ADDR)?);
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
