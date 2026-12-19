// SPDX-License-Identifier: AGPL-3.0-only
//! Level 2 `LayoutPropagationPass`: assigns first-class `SurfaceLayout` to all Engine IR surfaces,
//! computes deterministic `(line_stride, surf_stride, byte_size)` as the single source of truth,
//! and verifies layout/dtype invariants across every `EngineNode` edge before Schedule lowering.

use crate::ir::engine::{DpuOp, EngineGraph, MemoryDomain, SurfaceLayout};
use crate::ir::graph::DType;
use crate::target::TargetSpec;
use crate::transformation::passes::EnginePass;
use anyhow::{bail, Result};

pub struct LayoutPropagationPass {
    pub fp16_io: bool,
}

impl EnginePass for LayoutPropagationPass {
    fn name(&self) -> &'static str {
        "LayoutPropagation"
    }

    fn run(&self, eng: &mut EngineGraph, target: &TargetSpec) -> Result<bool> {
        let fp16_c2 = target.atomic_bytes / 2;
        let i8_c2 = target.atomic_bytes;

        // 1. Assign exact boundary layouts for external I/O.
        if self.fp16_io {
            for &in_sid in &eng.inputs {
                let consumed_by_i8_to_fp16 = eng.nodes.iter().any(|n| {
                    n.inputs.contains(&in_sid) && matches!(n.dpu, Some(DpuOp::I8ToFp16))
                });
                let sf = &mut eng.surfaces[in_sid.0];
                if sf.dims_nhwc[3] == 3 && sf.dtype != DType::Fp16 {
                    sf.layout = SurfaceLayout::Nhwc;
                } else if !consumed_by_i8_to_fp16 && (sf.dtype == DType::Fp16 || sf.dims_nhwc[3] == 1) {
                    sf.dtype = DType::Fp16;
                    sf.layout = if sf.dims_nhwc[3] == 1 {
                        SurfaceLayout::Nc1hwc2 { c2: 1 }
                    } else {
                        SurfaceLayout::Nc1hwc2 { c2: fp16_c2 }
                    };
                }
            }
            for &out_sid in &eng.outputs {
                let prod_out_fp16 = eng.nodes.iter().any(|n| {
                    n.outputs.contains(&out_sid)
                        && matches!(
                            n.dpu,
                            Some(DpuOp::ConvPost { out_fp16: true, .. })
                                | Some(DpuOp::Elementwise { out_fp16: true, .. })
                        )
                });
                let sf = &mut eng.surfaces[out_sid.0];
                if sf.dtype == DType::Fp16 || prod_out_fp16 {
                    sf.dtype = DType::Fp16;
                    sf.layout = if sf.dims_nhwc[1] == 1 && sf.dims_nhwc[2] == 1 {
                        SurfaceLayout::Linear
                    } else {
                        SurfaceLayout::Nc1hwc2 { c2: fp16_c2 }
                    };
                }
            }
        } else {
            for &in_sid in &eng.inputs {
                let sf = &mut eng.surfaces[in_sid.0];
                if sf.dims_nhwc[3] == 3 {
                    sf.layout = SurfaceLayout::Nhwc;
                }
            }
        }

        // 2. Canonicalize c2 atom width to match surface dtype and recompute geometry
        //    (line_stride, surf_stride, byte_size) as the single source of truth.
        for sf in &mut eng.surfaces {
            if matches!(sf.domain, MemoryDomain::DdrWeight | MemoryDomain::DdrMisc) {
                continue;
            }
            match (sf.dtype, sf.layout) {
                (DType::Fp16 | DType::Int16, SurfaceLayout::Nc1hwc2 { c2 }) if c2 == i8_c2 => {
                    sf.layout = SurfaceLayout::Nc1hwc2 { c2: fp16_c2 };
                }
                (DType::Int8 | DType::UInt8, SurfaceLayout::Nc1hwc2 { c2 }) if c2 == fp16_c2 => {
                    sf.layout = SurfaceLayout::Nc1hwc2 { c2: i8_c2 };
                }
                _ => {}
            }
            let (ls, ss, bsz) = sf.layout.compute_geometry(sf.dims_nhwc, sf.dtype);
            sf.line_stride = ls;
            sf.surf_stride = ss;
            sf.byte_size = bsz;
        }

        // 3. Verify physical layout contracts across EngineNode edges.
        //    Catching incompatible Nc1hwc2 atom widths or mismatched non-converting op layouts here
        //    prevents silent hardware corruption in RegCmd emission.
        for node in &eng.nodes {
            if matches!(
                node.dpu,
                Some(DpuOp::LutInit { .. } | DpuOp::Fp16ToI8 { .. } | DpuOp::I8ToFp16)
            ) {
                continue;
            }
            // Non-Conv data-movement / pooling ops (Concat, Resize) require all activation
            // inputs to share the same physical c2 atom width.
            if node.cna_core.is_none()
                && matches!(node.dpu, Some(DpuOp::Concat | DpuOp::Resize { .. }))
            {
                if let Some(&first_in) = node.inputs.first() {
                    let expected = eng.surfaces[first_in.0].layout;
                    for &inp in node.inputs.iter().skip(1) {
                        let got = eng.surfaces[inp.0].layout;
                        if got != expected {
                            bail!(
                                "LayoutPropagation contract violation on node '{}': input '{}' has {:?}, expected {:?}",
                                node.name,
                                eng.surfaces[inp.0].name,
                                got,
                                expected
                            );
                        }
                    }
                }
            }
            // Verify every non-constant Nc1hwc2 surface has valid c2 for its dtype.
            for &sid in node.inputs.iter().chain(node.outputs.iter()) {
                let sf = &eng.surfaces[sid.0];
                if matches!(sf.domain, MemoryDomain::DdrWeight | MemoryDomain::DdrMisc) {
                    continue;
                }
                if let SurfaceLayout::Nc1hwc2 { c2 } = sf.layout {
                    let expected_c2 = target.atomic_bytes / (sf.dtype.byte_width() as u32);
                    let valid_1ch_fp16 = sf.dtype == DType::Fp16 && c2 == 1 && sf.dims_nhwc[3] == 1;
                    if c2 != expected_c2 && !valid_1ch_fp16 {
                        bail!(
                            "LayoutPropagation invariant violation on surface '{}' (dtype={:?}): c2={}, expected {}",
                            sf.name,
                            sf.dtype,
                            c2,
                            expected_c2
                        );
                    }
                }
            }
        }

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::engine::{EngineNode, EngineNodeId, SurfaceId, SurfaceTensor, TilePlan};
    use crate::ir::graph::QuantParam;

    fn make_surface(id: usize, dims: [u32; 4], dtype: DType, layout: SurfaceLayout) -> SurfaceTensor {
        SurfaceTensor {
            id: SurfaceId(id),
            name: format!("s{id}"),
            dims_nhwc: dims,
            dtype,
            layout,
            quant: QuantParam::PerTensor { scale: 0.01, zp: 0 },
            domain: MemoryDomain::DdrScratch,
            line_stride: 0,
            surf_stride: 0,
            ch_offset: 0,
            parent: None,
            byte_size: 0,
            live_range: (0, 0),
            offset: 0,
        }
    }

    #[test]
    fn layout_propagation_assigns_nhwc_rgb_and_fp16_c2() {
        let mut eng = EngineGraph::default();
        eng.surfaces.push(make_surface(0, [1, 8, 8, 3], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        eng.surfaces.push(make_surface(1, [1, 8, 8, 16], DType::Fp16, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        eng.inputs.push(SurfaceId(0));
        eng.outputs.push(SurfaceId(1));

        let target = TargetSpec::from_name("rv1126b").unwrap();
        LayoutPropagationPass { fp16_io: false }.run(&mut eng, &target).unwrap();
        assert_eq!(eng.surfaces[0].layout, SurfaceLayout::Nhwc);
        assert_eq!(eng.surfaces[0].byte_size, 8 * 8 * 3);
        // Fp16 surface c2 automatically normalized from 16 -> 8 (16B / 2B)
        assert_eq!(eng.surfaces[1].layout, SurfaceLayout::Nc1hwc2 { c2: 8 });
        assert_eq!(eng.surfaces[1].byte_size, 2 * 8 * 8 * 8 * 2);
    }

    #[test]
    fn layout_propagation_rejects_mismatched_concat_layouts() {
        let mut eng = EngineGraph::default();
        eng.surfaces.push(make_surface(0, [1, 4, 4, 3], DType::Int8, SurfaceLayout::Nhwc));
        eng.surfaces.push(make_surface(1, [1, 4, 4, 16], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        eng.surfaces.push(make_surface(2, [1, 4, 4, 19], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        eng.nodes.push(EngineNode {
            id: EngineNodeId(0),
            name: "bad_concat".into(),
            cna_core: None,
            dpu: Some(DpuOp::Concat),
            ppu: None,
            inputs: vec![SurfaceId(0), SurfaceId(1)],
            outputs: vec![SurfaceId(2)],
            tile_plan: TilePlan::Full,
        });
        let target = TargetSpec::from_name("rv1126b").unwrap();
        assert!(LayoutPropagationPass { fp16_io: false }.run(&mut eng, &target).is_err());
    }
}
