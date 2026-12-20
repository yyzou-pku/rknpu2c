// SPDX-License-Identifier: AGPL-3.0-only
//! Hardware bindings, physical views and F3 resource limits.
use crate::ir::engine::{DpuOp, EngineGraph, TilePlan};
use crate::target::TargetSpec;
use crate::transformation::analysis::dpu::{infer_broadcast, paired_read};
use crate::transformation::passes::EnginePass;
use anyhow::{bail, Result};

pub struct VerifyEnginePass;
impl EnginePass for VerifyEnginePass {
    fn name(&self) -> &'static str {
        "VerifyEngine"
    }
    fn run(&self, eng: &mut EngineGraph, target: &TargetSpec) -> Result<bool> {
        for s in &eng.surfaces {
            if s.layout.c2() == 0 {
                bail!("Surface {} has zero channel blocking", s.name);
            }
            if s.parent.is_some() && s.ch_offset % s.layout.c2() != 0 {
                bail!(
                    "Surface {} has ch_offset={} not aligned to layout c2={}",
                    s.name,
                    s.ch_offset,
                    s.layout.c2()
                );
            }
        }
        for n in &eng.nodes {
            for &sid in n.inputs.iter().chain(&n.outputs) {
                anyhow::ensure!(
                    sid.0 < eng.surfaces.len(),
                    "{}: missing surface {sid:?}",
                    n.name
                );
            }
            if let Some(DpuOp::Elementwise {
                input_b,
                broadcast,
                a_ch_offset,
                b_ch_offset,
                ..
            }) = &n.dpu
            {
                anyhow::ensure!(
                    n.inputs.len() == 2 && n.inputs[1] == *input_b && n.outputs.len() == 1,
                    "{}: invalid DPU bindings",
                    n.name
                );
                let mode = infer_broadcast(
                    eng.surface(n.inputs[0]).dims_nhwc,
                    eng.surface(*input_b).dims_nhwc,
                    eng.surface(n.outputs[0]).dims_nhwc,
                    [*a_ch_offset, *b_ch_offset],
                )?;
                anyhow::ensure!(mode == *broadcast, "{}: DPU broadcast mismatch", n.name);
            }
            if let Some(core) = &n.cna_core {
                if let Some((id, _, _)) = core.dynamic_weight {
                    anyhow::ensure!(
                        id.0 < eng.surfaces.len(),
                        "{}: missing dynamic weight",
                        n.name
                    );
                } else {
                    anyhow::ensure!(
                        core.weight_surface.0 < eng.surfaces.len()
                            && core.bias_surface.0 < eng.surfaces.len(),
                        "{}: missing static coefficients",
                        n.name
                    );
                }
                anyhow::ensure!(
                    n.outputs.len() == 1 && !n.inputs.is_empty(),
                    "{}: invalid CNA bindings",
                    n.name
                );
                let y = eng.surface(n.outputs[0]);
                if let Some(DpuOp::ConvPost {
                    ew_add: Some(b), ..
                }) = &n.dpu
                {
                    anyhow::ensure!(
                        n.inputs.contains(b)
                            && eng.surface(*b).dims_nhwc == y.dims_nhwc
                            && paired_read(y.dims_nhwc[3], y.dtype),
                        "{}: invalid paired ERDMA read",
                        n.name
                    );
                }
            }
            if let TilePlan::SplitH {
                data_banks,
                weight_banks,
                ..
            } = &n.tile_plan
            {
                if *data_banks == 0
                    || *weight_banks < 2
                    || u16::from(*data_banks) + u16::from(*weight_banks)
                        > u16::from(target.cbuf_banks)
                {
                    bail!(
                        "EngineNode {} exceeds CBUF banks: {} + {} > {}",
                        n.name,
                        data_banks,
                        weight_banks,
                        target.cbuf_banks
                    );
                }
            }
        }
        Ok(false)
    }
}
