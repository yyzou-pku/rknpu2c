// SPDX-License-Identifier: AGPL-3.0-only
//! Engine-level LUT synthesis & materialization pass:
//! - Fits (or looks up in an optional precomputed cache) RV1126B DPU EW 513-point
//!   piecewise-linear `LutSpec` tables for `DpuOp::ConvPost` activations.
//! - Interns each `LutSpec` into `EngineGraph::luts`, fills `ConvPost::lut_id`,
//!   and inserts the preceding `DpuOp::LutInit` node for `LutCanonicalizePass` to schedule.

use std::collections::HashMap;

use anyhow::Result;
use serde::{Deserialize, Serialize};

use crate::ir::engine::{DpuOp, EngineGraph, EngineNode, EngineNodeId, LutSpec, TilePlan};
use crate::ir::graph::{ActKind, ValueRange};
use crate::target::TargetSpec;
use crate::transformation::passes::EnginePass;

/// Exact lookup key for caching fitted [`LutSpec`] tables across compilations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LutCacheKey {
    pub act: ActKind,
    pub x_range: Option<(u32, u32)>,
    pub y_range: Option<(u32, u32)>,
}

impl LutCacheKey {
    pub fn new(act: ActKind, x_range: Option<ValueRange>, y_range: Option<ValueRange>) -> Self {
        Self {
            act,
            x_range: x_range.map(|r| (r.min.to_bits(), r.max.to_bits())),
            y_range: y_range.map(|r| (r.min.to_bits(), r.max.to_bits())),
        }
    }
}

/// Materializes DPU LUT specs and `LutInit` nodes for `DpuOp::ConvPost` operations.
#[derive(Debug, Default, Clone)]
pub struct LutMaterializePass {
    cache: HashMap<LutCacheKey, LutSpec>,
}

impl LutMaterializePass {
    /// Create a pass that reuses precomputed [`LutSpec`] entries on cache hit and
    /// falls back to on-the-fly fitting on cache miss.
    pub fn with_cache(cache: HashMap<LutCacheKey, LutSpec>) -> Self {
        Self { cache }
    }

    fn resolve_lut(
        &self,
        act: ActKind,
        x_range: Option<ValueRange>,
        y_range: Option<ValueRange>,
    ) -> Option<LutSpec> {
        if !self.cache.is_empty() {
            let key = LutCacheKey::new(act, x_range, y_range);
            if let Some(spec) = self.cache.get(&key) {
                return Some(spec.clone());
            }
        }
        LutSpec::from_act_with_ranges(act, x_range, y_range)
    }
}

impl EnginePass for LutMaterializePass {
    fn name(&self) -> &'static str {
        "LutMaterialize"
    }

    fn run(&self, eng: &mut EngineGraph, _target: &TargetSpec) -> Result<bool> {
        let mut changed = false;
        let old_nodes = std::mem::take(&mut eng.nodes);
        let mut new_nodes = Vec::with_capacity(old_nodes.len());

        for mut node in old_nodes {
            let synth = match &node.dpu {
                Some(DpuOp::ConvPost {
                    act,
                    lut_id: None,
                    lut_x_range,
                    lut_y_range,
                    ..
                }) => self.resolve_lut(*act, *lut_x_range, *lut_y_range),
                _ => None,
            };
            if let Some(spec) = synth {
                let lid = eng.intern_lut(spec);
                let out_sid = node.outputs[0];
                new_nodes.push(EngineNode {
                    id: EngineNodeId(new_nodes.len()),
                    name: format!("{}_lut_load", node.name),
                    cna_core: None,
                    dpu: Some(DpuOp::LutInit {
                        lut_id: lid,
                        sync_prev: false,
                    }),
                    ppu: None,
                    inputs: vec![out_sid],
                    outputs: vec![out_sid],
                    tile_plan: TilePlan::Full,
                });
                if let Some(DpuOp::ConvPost { lut_id, .. }) = &mut node.dpu {
                    *lut_id = Some(lid);
                }
                changed = true;
            }
            node.id = EngineNodeId(new_nodes.len());
            new_nodes.push(node);
        }

        eng.nodes = new_nodes;
        Ok(changed)
    }
}

/// Extract all materialized `(LutCacheKey, LutSpec)` entries from an [`EngineGraph`]
/// so downstream dynamic specializers can populate [`LutMaterializePass::with_cache`]
/// without inspecting individual `DpuOp` variants.
pub fn collect_lut_cache(eng: &EngineGraph) -> Vec<(LutCacheKey, LutSpec)> {
    let mut map: HashMap<LutCacheKey, LutSpec> = HashMap::new();
    for node in &eng.nodes {
        if let Some(DpuOp::ConvPost {
            act,
            lut_id: Some(lid),
            lut_x_range,
            lut_y_range,
            ..
        }) = &node.dpu
        {
            let key = LutCacheKey::new(*act, *lut_x_range, *lut_y_range);
            map.entry(key).or_insert_with(|| eng.lut(*lid).clone());
        }
    }
    map.into_iter().collect()
}
