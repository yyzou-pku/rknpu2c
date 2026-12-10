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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::engine::{EngineNode, EngineNodeId, LutSpec, TilePlan};
    use crate::ir::graph::ActKind;

    fn make_lut_node(id: usize, lut_id: LutId) -> EngineNode {
        EngineNode {
            id: EngineNodeId(id),
            name: format!("lut_{id}"),
            cna_core: None,
            dpu: Some(DpuOp::LutInit {
                lut_id,
                sync_prev: true,
            }),
            ppu: None,
            inputs: vec![],
            outputs: vec![],
            tile_plan: TilePlan::Full,
        }
    }

    fn make_conv_node(id: usize, act: ActKind, lut_id: LutId) -> EngineNode {
        EngineNode {
            id: EngineNodeId(id),
            name: format!("conv_{id}"),
            cna_core: None,
            dpu: Some(DpuOp::ConvPost {
                act,
                lut_id: Some(lut_id),
                out_fp16: false,
                ew_add: None,
            }),
            ppu: None,
            inputs: vec![],
            outputs: vec![],
            tile_plan: TilePlan::Full,
        }
    }

    #[test]
    fn eliminates_redundant_lut_and_sets_sync_prev() {
        let mut eng = EngineGraph::default();
        let lut_a = eng.intern_lut(LutSpec::from_act(ActKind::Silu).unwrap());
        let lut_b = eng.intern_lut(LutSpec::from_act(ActKind::Gelu).unwrap());
        eng.nodes = vec![
            make_lut_node(0, lut_a),
            make_conv_node(1, ActKind::Silu, lut_a),
            make_lut_node(2, lut_a), // redundant!
            make_conv_node(3, ActKind::Silu, lut_a),
            make_lut_node(4, lut_b), // switch -> needs sync_prev = true
            make_conv_node(5, ActKind::Gelu, lut_b),
        ];

        let target = TargetSpec::from_name("rv1126b").unwrap();
        let changed = LutCanonicalizePass.run(&mut eng, &target).unwrap();
        assert!(changed);
        assert_eq!(eng.nodes.len(), 5);
        assert!(matches!(
            eng.nodes[0].dpu,
            Some(DpuOp::LutInit { lut_id, sync_prev: false }) if lut_id == lut_a
        ));
        assert!(matches!(
            eng.nodes[3].dpu,
            Some(DpuOp::LutInit { lut_id, sync_prev: true }) if lut_id == lut_b
        ));
    }
}
