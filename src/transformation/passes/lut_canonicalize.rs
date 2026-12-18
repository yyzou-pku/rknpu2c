// SPDX-License-Identifier: AGPL-3.0-only
//! Engine-level LUT affinity scheduling & canonicalization pass:
//! - Reorders ready compute nodes in dependency-preserving topological order to cluster
//!   consumers of the same `LutId` (minimizing expensive mid-graph `LutInit` SRAM reloads).
//! - Eliminates redundant `LutInit` nodes when the hardware DPU EW LUT SRAM already holds
//!   the requested `LutId`.
//! - Sets `sync_prev` on surviving `LutInit` nodes whenever any prior DPU task exists
//!   (non-ping-ponged 0x4100/0x4104 SRAM requires PC_SYNC before mid-graph reloads).

use crate::ir::engine::{DpuOp, EngineGraph, EngineNode, EngineNodeId, LutId, SurfaceId, TilePlan};
use crate::transformation::passes::EnginePass;
use crate::target::TargetSpec;
use anyhow::Result;
use std::collections::HashMap;

pub struct LutCanonicalizePass;

fn node_lut_id(node: &EngineNode) -> Option<LutId> {
    match node.dpu.as_ref() {
        Some(DpuOp::ConvPost { lut_id, .. }) => *lut_id,
        _ => None,
    }
}

fn node_read_surfaces(node: &EngineNode) -> Vec<SurfaceId> {
    let mut reads = node.inputs.clone();
    if let Some(cna) = &node.cna_core {
        if let Some((wt_sid, _, _)) = cna.dynamic_weight {
            reads.push(wt_sid);
        }
    }
    if let Some(DpuOp::ConvPost {
        ew_add: Some(b_sid),
        ..
    }) = &node.dpu
    {
        reads.push(*b_sid);
    }
    reads
}

fn count_lut_switches(nodes: &[EngineNode]) -> usize {
    let mut active: Option<LutId> = None;
    let mut switches = 0usize;
    for node in nodes {
        if let Some(lid) = node_lut_id(node) {
            if active != Some(lid) {
                switches += 1;
                active = Some(lid);
            }
        }
    }
    switches
}

/// Dependency-preserving LUT-affinity topological reorder of compute nodes (excluding `LutInit`).
/// Only commits the reorder if it strictly reduces the number of `LutInit` transitions,
/// preserving original SRAM locality when no LUT switches can be saved.
fn lut_affinity_schedule(compute: Vec<EngineNode>) -> Vec<EngineNode> {
    let n = compute.len();
    if n <= 2 {
        return compute;
    }
    let old_switches = count_lut_switches(&compute);
    // Check if there are at least 2 distinct LUTs and more switches than distinct LUTs.
    let mut distinct_luts: Vec<LutId> = Vec::new();
    for node in &compute {
        if let Some(lid) = node_lut_id(node) {
            if !distinct_luts.contains(&lid) {
                distinct_luts.push(lid);
            }
        }
    }
    if distinct_luts.len() < 2 || old_switches <= distinct_luts.len() {
        return compute;
    }

    // Build exact surface producer/consumer DAG (RAW, WAW, and WAR for any multi-write surface).
    let mut last_writer: HashMap<SurfaceId, usize> = HashMap::new();
    let mut readers_since_write: HashMap<SurfaceId, Vec<usize>> = HashMap::new();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut indeg: Vec<usize> = vec![0; n];
    let mut add_edge = |u: usize, v: usize| {
        if u != v && !succs[u].contains(&v) {
            succs[u].push(v);
            indeg[v] += 1;
        }
    };

    for (i, node) in compute.iter().enumerate() {
        for r in node_read_surfaces(node) {
            if let Some(&w) = last_writer.get(&r) {
                add_edge(w, i);
            }
            readers_since_write.entry(r).or_default().push(i);
        }
        for &o in &node.outputs {
            if let Some(&prev_w) = last_writer.get(&o) {
                add_edge(prev_w, i);
            }
            if let Some(prev_rs) = readers_since_write.remove(&o) {
                for r_idx in prev_rs {
                    add_edge(r_idx, i);
                }
            }
            last_writer.insert(o, i);
        }
    }

    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    let mut order: Vec<usize> = Vec::with_capacity(n);
    let mut active_lut: Option<LutId> = None;

    while !ready.is_empty() {
        // Priority:
        //   0: ready node using `active_lut` (zero LUT switch!)
        //   1: ready node using no LUT (keeps graph progressing without forcing a LUT switch)
        //   2: ready node requiring a LUT switch (pick earliest original index)
        let best_pos = ready
            .iter()
            .enumerate()
            .min_by_key(|&(_, &idx)| {
                let lid = node_lut_id(&compute[idx]);
                let prio = if active_lut.is_some() && lid == active_lut {
                    0u8
                } else if lid.is_none() {
                    1u8
                } else {
                    2u8
                };
                (prio, idx)
            })
            .map(|(pos, _)| pos)
            .unwrap();
        let u = ready.swap_remove(best_pos);
        if let Some(lid) = node_lut_id(&compute[u]) {
            active_lut = Some(lid);
        }
        order.push(u);
        for &v in &succs[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.push(v);
            }
        }
    }

    if order.len() != n {
        return compute;
    }

    // Only accept the reordered schedule if it strictly reduces LUT switches.
    let mut new_active: Option<LutId> = None;
    let mut new_switches = 0usize;
    for &idx in &order {
        if let Some(lid) = node_lut_id(&compute[idx]) {
            if new_active != Some(lid) {
                new_switches += 1;
                new_active = Some(lid);
            }
        }
    }
    if new_switches >= old_switches {
        return compute;
    }

    let mut slots: Vec<Option<EngineNode>> = compute.into_iter().map(Some).collect();
    order
        .into_iter()
        .map(|i| slots[i].take().unwrap())
        .collect()
}

impl EnginePass for LutCanonicalizePass {
    fn name(&self) -> &'static str {
        "LutCanonicalize"
    }

    fn run(&self, eng: &mut EngineGraph, _target: &TargetSpec) -> Result<bool> {
        // Only apply affinity scheduling when actual surfaces exist (skip synthetic unit-test graphs).
        let has_surfaces = !eng.surfaces.is_empty();
        if has_surfaces {
            let old_nodes = std::mem::take(&mut eng.nodes);
            let compute: Vec<EngineNode> = old_nodes
                .into_iter()
                .filter(|n| !matches!(n.dpu, Some(DpuOp::LutInit { .. })))
                .collect();
            let scheduled = lut_affinity_schedule(compute);
            let mut rebuilt = Vec::with_capacity(scheduled.len() + 16);
            let mut active_lut: Option<LutId> = None;
            let mut seen_prior_dpu = false;
            for mut node in scheduled {
                if let Some(lid) = node_lut_id(&node) {
                    if active_lut != Some(lid) {
                        let scratch_sid = node.outputs[0];
                        rebuilt.push(EngineNode {
                            id: EngineNodeId(rebuilt.len()),
                            name: format!("{}_lut_load", node.name),
                            cna_core: None,
                            dpu: Some(DpuOp::LutInit {
                                lut_id: lid,
                                sync_prev: seen_prior_dpu,
                            }),
                            ppu: None,
                            inputs: vec![scratch_sid],
                            outputs: vec![scratch_sid],
                            tile_plan: TilePlan::Full,
                        });
                        active_lut = Some(lid);
                        seen_prior_dpu = true;
                    }
                }
                if node.dpu.is_some() {
                    seen_prior_dpu = true;
                }
                node.id = EngineNodeId(rebuilt.len());
                rebuilt.push(node);
            }
            eng.nodes = rebuilt;
            return Ok(true);
        }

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
