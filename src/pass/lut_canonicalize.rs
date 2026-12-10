//! Engine-level LUT canonicalization pass:
//! - Eliminates redundant LutLoad nodes when the hardware DPU EW LUT SRAM already holds
//!   the requested LutId.
//! - Sets `sync_prev` on surviving LutLoad nodes whenever any prior DPU task exists
//!   (non-ping-ponged 0x4100/0x4104 SRAM requires PC_SYNC before mid-graph reloads).

use crate::ir::engine::{DpuOp, EngineGraph, LutId};
use crate::pass::EnginePass;
use crate::target::TargetSpec;
use anyhow::Result;

pub struct LutCanonicalizePass;

impl EnginePass for LutCanonicalizePass {
    fn name(&self) -> &'static str {
        "LutCanonicalize"
    }

    fn run(&self, eng: &mut EngineGraph, _target: &TargetSpec) -> Result<bool> {
        let mut active_lut: Option<LutId> = None;
        let mut seen_prior_dpu = false;
        let mut sync_changed = false;

        let removed = eng.retain_nodes(|node| {
            match node.dpu.as_mut() {
                Some(DpuOp::LutInit { lut_id, sync_prev }) => {
                    if active_lut == Some(*lut_id) {
                        return false;
                    }
                    if *sync_prev != seen_prior_dpu {
                        *sync_prev = seen_prior_dpu;
                        sync_changed = true;
                    }
                    active_lut = Some(*lut_id);
                    seen_prior_dpu = true;
                }
                Some(_) => {
                    seen_prior_dpu = true;
                }
                None => {}
            }
            true
        });

        Ok(removed || sync_changed)
    }
}
