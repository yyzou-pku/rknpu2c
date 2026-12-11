//! LayoutPropagationPass: assigns first-class `SurfaceLayout` to all Engine IR surfaces
//! and computes deterministic line_stride, surf_stride, and byte_size.

use crate::ir::engine::{EngineGraph, MemoryDomain, SurfaceLayout};
use crate::ir::graph::DType;
use crate::transformation::passes::EnginePass;
use crate::target::TargetSpec;
use anyhow::Result;

pub struct LayoutPropagationPass {
    pub fp16_io: bool,
}

impl EnginePass for LayoutPropagationPass {
    fn name(&self) -> &'static str {
        "LayoutPropagation"
    }

    fn run(&self, eng: &mut EngineGraph, target: &TargetSpec) -> Result<bool> {
        // Assign exact boundary layouts for external I/O.
        if self.fp16_io {
            for &in_sid in &eng.inputs {
                let sf = &mut eng.surfaces[in_sid.0];
                sf.dtype = DType::Fp16;
                sf.layout = if sf.dims_nhwc[3] == 1 {
                    SurfaceLayout::Nc1hwc2 { c2: 1 }
                } else {
                    SurfaceLayout::Nc1hwc2 {
                        c2: target.atomic_bytes / 2,
                    }
                };
            }
            for &out_sid in &eng.outputs {
                let sf = &mut eng.surfaces[out_sid.0];
                sf.dtype = DType::Fp16;
                sf.layout = if sf.dims_nhwc[1] == 1 && sf.dims_nhwc[2] == 1 {
                    SurfaceLayout::Linear
                } else {
                    SurfaceLayout::Nc1hwc2 {
                        c2: target.atomic_bytes / 2,
                    }
                };
            }
        } else {
            for &in_sid in &eng.inputs {
                let sf = &mut eng.surfaces[in_sid.0];
                if sf.dims_nhwc[3] == 3 {
                    sf.layout = SurfaceLayout::Nhwc;
                }
            }
        }

        // Recompute geometry (line_stride, surf_stride, byte_size) from layout as single source of truth.
        for sf in &mut eng.surfaces {
            if matches!(sf.domain, MemoryDomain::DdrWeight | MemoryDomain::DdrMisc) {
                continue;
            }
            if sf.dtype == DType::Fp16 && matches!(sf.layout, SurfaceLayout::Nc1hwc2 { c2: 16 }) {
                sf.layout = SurfaceLayout::Nc1hwc2 {
                    c2: target.atomic_bytes / 2,
                };
            }
            let (ls, ss, bsz) = sf.layout.compute_geometry(sf.dims_nhwc, sf.dtype);
            sf.line_stride = ls;
            sf.surf_stride = ss;
            sf.byte_size = bsz;
        }
        Ok(true)
    }
}
