// SPDX-License-Identifier: AGPL-3.0-only
use crate::ir::schedule::ScheduledOpKind;
use crate::transformation::passes::{Command, CommandPass};
use anyhow::{ensure, Result};
use rknpu_pac::f3 as pac;

pub(crate) struct VerifyCommandChainPass;

impl CommandPass for VerifyCommandChainPass {
    fn name(&self) -> &'static str {
        "VerifyCommandChain"
    }

    fn run(&mut self, cmd: &Command<'_>) -> Result<()> {
        let td = cmd.descriptor;
        let op = cmd.op;
        let field = |p| u32::from_le_bytes(td[p..p + 4].try_into().unwrap());
        let mask = field(8);
        let enabled = pac::global::operation_enable::R::new(mask);
        let ppu = matches!(
            op.kind,
            ScheduledOpKind::MaxPool(_)
                | ScheduledOpKind::SpatialCrop2D(_)
                | ScheduledOpKind::SpatialScatter2D(_)
        );
        let irq = match (ppu, cmd.partner.is_some()) {
            (true, false) => 0xc00,
            (false, false) => 0x300,
            (false, true) => 0xf00,
            (true, true) => anyhow::bail!("duplicate PPU launch"),
        };
        ensure!(
            field(12) == irq
                && enabled.dpu_en() == !ppu
                && enabled.ppu_en() == (ppu || cmd.partner.is_some()),
            "invalid engines or completion mask"
        );

        ensure!(
            field(24).checked_add(4) == Some(cmd.words.len() as u32)
                && field(32) == cmd.offset
                && field(36) == 0,
            "inconsistent descriptor length or location"
        );
        let (next, amount) = cmd.next.map_or((0, 0), |(off, count)| (off, count / 2 - 1));
        verify_chain(cmd.words, next, amount, mask)
    }
}

use crate::transformation::analysis::dependency::DependencyGraph;
pub(crate) struct VerifyCommandFencesPass {
    graph: DependencyGraph,
    drained: usize,
}

impl VerifyCommandFencesPass {
    pub(crate) fn new(graph: DependencyGraph) -> Self {
        Self { graph, drained: 0 }
    }
}

impl CommandPass for VerifyCommandFencesPass {
    fn name(&self) -> &'static str {
        "VerifyCommandFences"
    }

    fn run(&mut self, cmd: &Command<'_>) -> Result<()> {
        let op = cmd.op;
        let regs = cmd.words;
        if cmd.launch == 1 {
            self.drained = 0;
        }
        let sync = |word: u64| pac::unpack_word(word) == (pac::TARGET_PC_SYNC, 8, 1);
        let leading = regs.first().copied().is_some_and(sync);
        let before_lut = if matches!(op.kind, ScheduledOpKind::LutInit { .. }) {
            let first = regs
                .iter()
                .position(|&word| {
                    let (target, addr, _) = pac::unpack_word(word);
                    target == pac::TARGET_DPU
                        && (pac::dpu::lut_access_cfg::ADDR..=pac::dpu::lut_oflow_y1_23::ADDR)
                            .contains(&addr)
                })
                .ok_or_else(|| anyhow::anyhow!("missing LUT programming"))?;
            regs[..first].iter().copied().any(sync)
        } else {
            false
        };
        self.graph
            .verify(cmd.launch, leading, before_lut, &mut self.drained)
    }
}

fn verify_chain(regs: &[u64], next: u32, amount: u32, mask: u32) -> Result<()> {
    let mut words = regs
        .iter()
        .rev()
        .skip_while(|&&w| w == 0)
        .map(|&w| pac::unpack_word(w));
    for expected in [
        (
            pac::TARGET_GLOBAL,
            pac::global::operation_enable::ADDR,
            mask,
        ),
        (pac::TARGET_PC_SYNC, 0, 0),
        (pac::TARGET_PC, pac::pc::register_amounts::ADDR, amount),
        (pac::TARGET_PC, pac::pc::base_address::ADDR, next),
    ] {
        ensure!(
            words.next() == Some(expected),
            "incorrect PC chain, launch mask or missing launch barrier"
        );
    }
    ensure!(
        !words.any(|(t, r, _)| t == pac::TARGET_GLOBAL && r == pac::global::operation_enable::ADDR),
        "multiple launches per task"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_barrier_is_distinct_from_an_early_fence() {
        let mut stream = [
            pac::pack_word(pac::TARGET_PC, pac::pc::base_address::ADDR, 256),
            pac::pack_word(pac::TARGET_PC, pac::pc::register_amounts::ADDR, 31),
            pac::pack_word(pac::TARGET_PC_SYNC, 0, 0),
            pac::pack_word(pac::TARGET_GLOBAL, pac::global::operation_enable::ADDR, 1),
            0,
        ];
        verify_chain(&stream, 256, 31, 1).unwrap();
        assert!(verify_chain(&stream, 128, 31, 1).is_err());
        assert!(verify_chain(&stream, 256, 30, 1).is_err());
        stream[2] = pac::pack_word(pac::TARGET_PC_SYNC, 8, 1);
        assert!(verify_chain(&stream, 256, 31, 1).is_err());
        stream.swap(2, 3);
        assert!(verify_chain(&stream, 256, 31, 1).is_err());
    }
}
