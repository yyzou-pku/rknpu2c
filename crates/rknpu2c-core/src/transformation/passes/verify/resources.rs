// SPDX-License-Identifier: AGPL-3.0-only
//! Check LUT and CBUF residency and engine conflicts in actual issue order.
use crate::ir::schedule::*;
use crate::target::TargetSpec;
use crate::transformation::analysis::access::{independent, reads};
use crate::transformation::analysis::wrb::wrb_compatible;
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use anyhow::{ensure, Result};
pub struct VerifyScheduleResourcesPass;
impl SchedulePass for VerifyScheduleResourcesPass {
    fn name(&self) -> &'static str {
        "VerifyScheduleResources"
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
        let mut producers = vec![None; prog.tensor_buf.len()];
        for (i, op) in prog.ops.iter().enumerate() {
            if !matches!(op.kind, ScheduledOpKind::LutInit { .. }) {
                producers[op.io.output_index] = Some(i);
            }
            let mut last = i;
            let mut slots = op.tasks.len();
            if let Some(j) = op.wrb_strip_partner {
                ensure!(
                    j == i + 1
                        && j < prog.ops.len()
                        && prog.ops[j].tasks.len() == slots
                        && matches!(&op.kind,ScheduledOpKind::Conv(c) if c.wrb_out.is_some()),
                    "op {i}: invalid WRB strip pairing"
                );
                last = j;
                slots *= 2;
            }
            if let Some(j) = op.ppu_coissue_partner {
                ensure!(
                    j == last + 1
                        && j < prog.ops.len()
                        && matches!(prog.ops[j].kind, ScheduledOpKind::MaxPool(_))
                        && (1..=slots).contains(&prog.ops[j].tasks.len())
                        && prog.ops[j + 1..].iter().any(|o| !o.tasks.is_empty()),
                    "op {i}: invalid co-issue slots or no trailing completion task"
                );
                for k in i..=last {
                    ensure!(
                        independent(prog, k, j),
                        "ops {k}/{j}: concurrent DMA read/write or write/write conflict"
                    );
                }
            }
        }
        for (i, op) in prog.ops.iter().enumerate() {
            for r in reads(op) {
                ensure!(
                    producers[r].is_none_or(|p| p < i),
                    "op {i} reads s{r} before its producer"
                );
            }
        }

        let mut lut = None;
        let mut resident: Option<(usize, usize, WrbOutSpec)> = None;
        let mut previous_cna = None;
        let mut issued = vec![0; prog.ops.len()];
        for ((i, k), partner) in prog.emit_task_schedule() {
            let op = &prog.ops[i];
            ensure!(issued[i] == k, "op {i}: skipped or repeated tile {k}");
            issued[i] += 1;
            if let Some((j, t)) = partner {
                ensure!(issued[j] == t, "op {j}: out-of-order PPU tile {t}");
                issued[j] += 1;
            }
            match &op.kind {
                ScheduledOpKind::LutInit { lut_id, .. } => {
                    ensure!(lut_id.0 < prog.eng.luts.len(), "op {i}: invalid LUT load");
                    lut = Some(*lut_id);
                }
                ScheduledOpKind::Conv(c) => {
                    ensure!(
                        c.lut_id.is_none() || c.lut_id == lut,
                        "op {i}: requested LUT is not resident"
                    );
                    if op.tasks[k].num != 0 {
                        ensure!(
                            k > 0 && previous_cna == Some((i, k - 1)),
                            "op {i}: CNA reuse after intervening owner"
                        );
                    }
                    previous_cna = Some((i, k));
                    match (resident.take(), c.wrb_in) {
                        (Some((p, t, wo)), Some(wi)) => {
                            let writer = &prog.ops[p];
                            let tile = &writer.tasks[t];
                            ensure!(
                                wrb_compatible(writer, op)
                                    && (wi.start_bank, wi.bank_num) == (wo.start_bank, wo.bank_num)
                                    && tile.output_height == op.tasks[k].input_height,
                                "op {i} tile {k}: WRB view or bank owner mismatch"
                            );
                        }
                        (None, None) => {}
                        _ => anyhow::bail!("op {i} tile {k}: missing or overwritten WRB handoff"),
                    }
                    resident = c.wrb_out.map(|wo| (i, k, wo));
                }
                _ => {}
            }
        }
        ensure!(resident.is_none(), "unconsumed WRB output");
        ensure!(
            prog.ops.iter().zip(issued).all(|(o, n)| o.tasks.len() == n),
            "incomplete task schedule"
        );
        Ok(())
    }
}
