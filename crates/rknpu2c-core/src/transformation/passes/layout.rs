// SPDX-License-Identifier: AGPL-3.0-only
//! Level 2 `LayoutPropagationPass`: assigns first-class `SurfaceLayout` to all Engine IR surfaces,
//! computes deterministic `(line_stride, surf_stride, byte_size)` as the single source of truth,
//! and verifies layout/dtype invariants across every `EngineNode` edge before Schedule lowering.

use crate::ir::engine::{DpuOp, EngineGraph, EngineNode, MemoryDomain, SurfaceId, SurfaceLayout};
use crate::ir::graph::DType;
use crate::target::TargetSpec;
use crate::transformation::passes::EnginePass;
use anyhow::{bail, Result};

fn node_uses_surface(node: &EngineNode, sid: SurfaceId) -> bool {
    if node.inputs.contains(&sid) {
        return true;
    }
    matches!(
        &node.dpu,
        Some(DpuOp::ConvPost { ew_add: Some(b), .. }) if *b == sid
    ) || matches!(
        &node.dpu,
        Some(DpuOp::Elementwise { input_b, .. }) if *input_b == sid
    )
}

/// Returns true iff `node` consumes `in_sid` as a tight 3-channel RGB first-conv
/// (`3x3 s=2` or `4x4 s=4`, matching `schedule::is_fc_3x3_rgb` / `is_fc_4x4_rgb`).
fn is_tight_rgb_consumer(eng: &EngineGraph, in_sid: SurfaceId, node: &EngineNode) -> bool {
    if node.inputs.first() != Some(&in_sid) {
        return false;
    }
    if matches!(
        &node.dpu,
        Some(DpuOp::ConvPost { ew_add: Some(ew_sid), .. }) if *ew_sid == in_sid
    ) {
        return false;
    }
    let Some(cna) = &node.cna_core else {
        return false;
    };
    if cna.is_deconv
        || cna.depthwise
        || cna.in_view_override.is_some()
        || cna.in_ch_offset != 0
        || cna.in_byte_offset != 0
        || cna.dynamic_weight.is_some()
    {
        return false;
    }
    let sf = &eng.surfaces[in_sid.0];
    let (in_h, in_w, in_c) = (sf.dims_nhwc[1], sf.dims_nhwc[2], sf.dims_nhwc[3]);
    if sf.dtype == DType::Fp16 || in_c != 3 {
        return false;
    }
    let w_sf = &eng.surfaces[cna.weight_surface.0];
    // Weight surfaces store [OC, IC, KH, KW] in `dims_nhwc`.
    let (kh, kw) = (w_sf.dims_nhwc[2], w_sf.dims_nhwc[3]);
    let (sy, sx) = (cna.stride[0], cna.stride[1]);
    let is_4x4 = kw == 4 && kh == 4 && sx == 4 && sy == 4 && in_w % 16 == 0 && in_h % 4 == 0;
    let is_3x3 = kw == 3 && kh == 3 && sx == 2 && sy == 2 && in_w % 16 == 0 && in_h % 2 == 0;
    is_4x4 || is_3x3
}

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

        // 1. Assign exact boundary layouts strictly from each surface's IR `DType`
        //    (never mutating `sf.dtype` here; dtype is owned by Graph/Engine IR).
        let inputs = eng.inputs.clone();
        for in_sid in inputs {
            let (dtype, in_c) = {
                let sf = &eng.surfaces[in_sid.0];
                (sf.dtype, sf.dims_nhwc[3])
            };
            if dtype == DType::Fp16 {
                eng.surfaces[in_sid.0].layout = if in_c == 1 {
                    SurfaceLayout::Nc1hwc2 { c2: 1 }
                } else {
                    SurfaceLayout::Nc1hwc2 { c2: fp16_c2 }
                };
            } else if in_c == 3 {
                // Only assign tight NHWC to 3-ch inputs when there are no consumers (nodeless
                // graph) or every consumer is a tight-RGB first-conv. Otherwise keep NC1HWC2
                // so Concat / 1x1 Conv / residual branches share one consistent physical layout.
                let mut has_consumer = false;
                let mut all_tight_rgb = true;
                for node in &eng.nodes {
                    if node_uses_surface(node, in_sid) {
                        has_consumer = true;
                        if !is_tight_rgb_consumer(eng, in_sid, node) {
                            all_tight_rgb = false;
                            break;
                        }
                    }
                }
                eng.surfaces[in_sid.0].layout = if !has_consumer || all_tight_rgb {
                    SurfaceLayout::Nhwc
                } else {
                    SurfaceLayout::Nc1hwc2 { c2: i8_c2 }
                };
            }
        }
        for &out_sid in &eng.outputs {
            let sf = &mut eng.surfaces[out_sid.0];
            if sf.dtype == DType::Fp16 {
                sf.layout = if sf.dims_nhwc[1] == 1 && sf.dims_nhwc[2] == 1 {
                    SurfaceLayout::Linear
                } else {
                    SurfaceLayout::Nc1hwc2 { c2: fp16_c2 }
                };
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

    #[test]
    fn layout_propagation_uses_nc1hwc2_for_3ch_input_feeding_concat_and_conv() {
        use crate::ir::engine::{CnaCoreDesc, WeightLayout};
        use crate::ir::graph::ActKind;

        let mut eng = EngineGraph::default();
        // s0: 3-ch INT8 model input [1, 16, 16, 3]
        eng.surfaces.push(make_surface(0, [1, 16, 16, 3], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        // s1: 3x3 s=2 conv weight [16, 3, 3, 3]
        let mut w = make_surface(1, [16, 3, 3, 3], DType::Int8, SurfaceLayout::Linear);
        w.domain = MemoryDomain::DdrWeight;
        eng.surfaces.push(w);
        // s2: bias
        let mut b = make_surface(2, [16, 1, 1, 1], DType::Int32, SurfaceLayout::Linear);
        b.domain = MemoryDomain::DdrWeight;
        eng.surfaces.push(b);
        // s3: conv output [1, 16, 16, 16] (stride 1 here so spatial matches x for concat)
        eng.surfaces.push(make_surface(3, [1, 16, 16, 16], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        // s4: concat output [1, 16, 16, 19]
        eng.surfaces.push(make_surface(4, [1, 16, 16, 19], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        eng.inputs.push(SurfaceId(0));
        eng.outputs.push(SurfaceId(4));

        eng.nodes.push(EngineNode {
            id: EngineNodeId(0),
            name: "conv".into(),
            cna_core: Some(CnaCoreDesc {
                weight_surface: SurfaceId(1),
                bias_surface: SurfaceId(2),
                weight_layout: WeightLayout::CbufStandard,
                stride: [1, 1],
                pads: [1, 1, 1, 1],
                is_deconv: false,
                depthwise: false,
                pointwise: false,
                in_ch_offset: 0,
                in_byte_offset: 0,
                in_view_override: None,
                dynamic_weight: None,
            }),
            dpu: Some(DpuOp::ConvPost { act: ActKind::None, lut_id: None, ew_add: None, lut_x_range: None, lut_y_range: None }),
            ppu: None,
            inputs: vec![SurfaceId(0)],
            outputs: vec![SurfaceId(3)],
            tile_plan: TilePlan::Full,
        });
        eng.nodes.push(EngineNode {
            id: EngineNodeId(1),
            name: "concat".into(),
            cna_core: None,
            dpu: Some(DpuOp::Concat),
            ppu: None,
            inputs: vec![SurfaceId(3), SurfaceId(0)],
            outputs: vec![SurfaceId(4)],
            tile_plan: TilePlan::Full,
        });

        let target = TargetSpec::from_name("rv1126b").unwrap();
        LayoutPropagationPass { fp16_io: false }.run(&mut eng, &target).unwrap();
        assert_eq!(eng.surfaces[0].layout, SurfaceLayout::Nc1hwc2 { c2: 16 });
    }

    #[test]
    fn layout_propagation_uses_nhwc_only_when_all_consumers_are_tight_rgb() {
        use crate::ir::engine::{CnaCoreDesc, WeightLayout};
        use crate::ir::graph::ActKind;

        let mut eng = EngineGraph::default();
        eng.surfaces.push(make_surface(0, [1, 16, 16, 3], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        let mut w = make_surface(1, [16, 3, 3, 3], DType::Int8, SurfaceLayout::Linear);
        w.domain = MemoryDomain::DdrWeight;
        eng.surfaces.push(w);
        let mut b = make_surface(2, [16, 1, 1, 1], DType::Int32, SurfaceLayout::Linear);
        b.domain = MemoryDomain::DdrWeight;
        eng.surfaces.push(b);
        eng.surfaces.push(make_surface(3, [1, 8, 8, 16], DType::Int8, SurfaceLayout::Nc1hwc2 { c2: 16 }));
        eng.inputs.push(SurfaceId(0));
        eng.outputs.push(SurfaceId(3));

        eng.nodes.push(EngineNode {
            id: EngineNodeId(0),
            name: "stem_3x3_s2".into(),
            cna_core: Some(CnaCoreDesc {
                weight_surface: SurfaceId(1),
                bias_surface: SurfaceId(2),
                weight_layout: WeightLayout::CbufStandard,
                stride: [2, 2],
                pads: [1, 1, 1, 1],
                is_deconv: false,
                depthwise: false,
                pointwise: false,
                in_ch_offset: 0,
                in_byte_offset: 0,
                in_view_override: None,
                dynamic_weight: None,
            }),
            dpu: Some(DpuOp::ConvPost { act: ActKind::None, lut_id: None, ew_add: None, lut_x_range: None, lut_y_range: None }),
            ppu: None,
            inputs: vec![SurfaceId(0)],
            outputs: vec![SurfaceId(3)],
            tile_plan: TilePlan::Full,
        });

        let target = TargetSpec::from_name("rv1126b").unwrap();
        LayoutPropagationPass { fp16_io: false }.run(&mut eng, &target).unwrap();
        assert_eq!(eng.surfaces[0].layout, SurfaceLayout::Nhwc);

        // Changing kernel to 1x1 must demote the 3-ch input to NC1HWC2.
        eng.surfaces[1].dims_nhwc = [16, 3, 1, 1];
        eng.nodes[0].cna_core.as_mut().unwrap().stride = [1, 1];
        LayoutPropagationPass { fp16_io: false }.run(&mut eng, &target).unwrap();
        assert_eq!(eng.surfaces[0].layout, SurfaceLayout::Nc1hwc2 { c2: 16 });
    }
}
