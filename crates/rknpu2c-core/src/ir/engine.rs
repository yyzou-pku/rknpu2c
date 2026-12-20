// SPDX-License-Identifier: AGPL-3.0-only
//! Level 2 IR (Mid-Level Engine IR): Hardware-aware NPU execution graph.

use crate::ir::graph::{ActKind, DType, QuantParam, ValueRange};
use serde::{Deserialize, Serialize};

mod serde_i16_513 {
    use serde::{de, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(v: &[i16; 513], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(v.iter().copied())
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<[i16; 513], D::Error> {
        let vec: Vec<i16> = serde::Deserialize::deserialize(d)?;
        vec.try_into()
            .map_err(|v: Vec<i16>| de::Error::invalid_length(v.len(), &"513 i16 entries"))
    }
}
use crate::target::TargetSpec;
use anyhow::{bail, Result};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfaceId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngineNodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LutId(pub usize);

/// Hardware-level DPU EW 2-table (LE + LO, 513 entries each) piecewise-linear LUT specification.
/// On RV1126B (F3, `lut_mode=2`, `lut_le_function=0`):
/// - `le_table[0..=512]` covers `[lo_start, le_start]` with step `1 << le_shift` (`le_start - lo_start == 512 << le_shift`).
/// - `lo_table[0..=512]` covers `[le_end, lo_end]` with step `1 << lo_shift` (`lo_end - le_end == 512 << lo_shift`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LutSpec {
    pub x_max_bits: u64,
    pub y_max_bits: u64,
    #[serde(with = "serde_i16_513")]
    pub le_table: [i16; 513],
    #[serde(with = "serde_i16_513")]
    pub lo_table: [i16; 513],
    pub lo_start: i32,
    pub le_start: i32,
    pub le_end: i32,
    pub lo_end: i32,
    pub le_shift: u8,
    pub lo_shift: u8,
    pub oflow_scale: u16,
    pub oflow_shift: u8,
    pub uflow_scale: u16,
    pub uflow_shift: u8,
    pub uflow_val: i16,
    pub oflow_val: i16,
}

impl LutSpec {
    #[inline]
    pub fn x_max(&self) -> f64 {
        f64::from_bits(self.x_max_bits)
    }

    #[inline]
    pub fn y_max(&self) -> f64 {
        f64::from_bits(self.y_max_bits)
    }

    /// Derive RV1126B DPU EW LUT tables and overflow/underflow extrapolation
    /// parameters analytically from an ActKind's mathematical definition and tensor ranges.
    pub fn from_act(act: ActKind) -> Option<Self> {
        Self::from_act_with_ranges(act, None, None)
    }

    pub fn from_act_with_ranges(
        act: ActKind,
        in_range: Option<ValueRange>,
        out_range: Option<ValueRange>,
    ) -> Option<Self> {
        let (x_max, y_max, slope_pos, slope_neg) = act.lut_domain_for(in_range, out_range)?;
        let s_in = 16384.0f64 / x_max;
        let s_out = 32767.0f64 / y_max;
        let mut le_table = [0i16; 513];
        let mut lo_table = [0i16; 513];

        // One-sided high-curvature functions use RV1126B silicon-verified dual-density LE+LO split:
        // - Non-negative (`Rsqrt`/`Recip`/`Inv`/`Sqrt`/`Log`): 32x finer near zero
        //   (`LE = [0, 512]` shift=0 step=1; `LO = [512, 16896]` shift=5 step=32).
        // - Non-positive (`Exp` for Softmax over `[-12, 0]`): 8x finer on `[-1.5, 0]` where >90%
        //   of attention mass sits (`LE = [-18432, -2048]` shift=5 step=32; `LO = [-2048, 0]` shift=2 step=4).
        let (lo_start, le_start, le_end, lo_end, le_shift, lo_shift) = match act {
            ActKind::Rsqrt { .. }
            | ActKind::Recip { .. }
            | ActKind::Inv
            | ActKind::Sqrt
            | ActKind::Log => {
                for i in 0..=512 {
                    let xr_le = (i as f64) / s_in;
                    let v_le = (s_out * act.eval_clamped(xr_le, y_max)).round() as i32;
                    le_table[i] = v_le.clamp(-32768, 32767) as i16;

                    let xr_lo = (512.0 + (i as f64) * 32.0) / s_in;
                    let v_lo = (s_out * act.eval_clamped(xr_lo, y_max)).round() as i32;
                    lo_table[i] = v_lo.clamp(-32768, 32767) as i16;
                }
                (0i32, 512i32, 512i32, 16896i32, 0u8, 5u8)
            }
            ActKind::Exp if y_max <= 1.0 + 1e-4 => {
                for i in 0..=512 {
                    let xr_le = (-18432.0 + (i as f64) * 32.0) / s_in;
                    let v_le = (s_out * act.eval_clamped(xr_le, y_max)).round() as i32;
                    le_table[i] = v_le.clamp(-32768, 32767) as i16;

                    let xr_lo = (-2048.0 + (i as f64) * 4.0) / s_in;
                    let v_lo = (s_out * act.eval_clamped(xr_lo, y_max)).round() as i32;
                    lo_table[i] = v_lo.clamp(-32768, 32767) as i16;
                }
                (-18432i32, -2048i32, -2048i32, 0i32, 5u8, 2u8)
            }
            _ => {
                for i in 0..=512 {
                    let xr_le = (-16384.0 + (i as f64) * 32.0) / s_in;
                    let v_le = (s_out * act.eval_clamped(xr_le, y_max)).round() as i32;
                    le_table[i] = v_le.clamp(-32768, 32767) as i16;

                    let xr_lo = ((i as f64) * 32.0) / s_in;
                    let v_lo = (s_out * act.eval_clamped(xr_lo, y_max)).round() as i32;
                    lo_table[i] = v_lo.clamp(-32768, 32767) as i16;
                }
                (-16384i32, 0i32, 0i32, 16384i32, 5u8, 5u8)
            }
        };

        // Extrapolation slope in hardware fixed-point:
        //   y_q = bound_val + ((x_q - bound_x) * slope_scale) >> slope_shift
        // Uses shift=13 (2^13 = 8192) when slope != 0.
        let (oflow_scale, oflow_shift) = if slope_pos.abs() > 1e-9 {
            let sc = (slope_pos * (s_out / s_in) * 8192.0).round() as i32;
            (sc.clamp(0, 0x7fff) as u16, 13u8)
        } else {
            (0u16, 0u8)
        };
        let (uflow_scale, uflow_shift) = if slope_neg.abs() > 1e-9 {
            let sc = (slope_neg * (s_out / s_in) * 8192.0).round() as i32;
            (sc.clamp(0, 0x7fff) as u16, 13u8)
        } else {
            (0u16, 0u8)
        };

        let uflow_val = le_table[0];
        let oflow_val = lo_table[512];

        Some(Self {
            x_max_bits: x_max.to_bits(),
            y_max_bits: y_max.to_bits(),
            le_table,
            lo_table,
            lo_start,
            le_start,
            le_end,
            lo_end,
            le_shift,
            lo_shift,
            oflow_scale,
            oflow_shift,
            uflow_scale,
            uflow_shift,
            uflow_val,
            oflow_val,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SurfaceLayout {
    /// Hardware channel-blocked format [N, C1, H, W, C2], C1 = ceil(C / c2).
    Nc1hwc2 { c2: u32 },
    /// Flat linear output (e.g. classification logits, RKNN fmt=Undefined).
    Linear,
    /// NHWC boundary layout.
    Nhwc,
}

impl SurfaceLayout {
    pub fn c2(self) -> u32 {
        match self {
            SurfaceLayout::Nc1hwc2 { c2 } => c2,
            SurfaceLayout::Linear | SurfaceLayout::Nhwc => 1,
        }
    }

    pub fn compute_geometry(self, dims_nhwc: [u32; 4], dtype: DType) -> (u32, u32, u32) {
        let [n, h, w, c] = dims_nhwc;
        let elem_bytes = dtype.byte_width() as u32;
        match self {
            SurfaceLayout::Nc1hwc2 { c2 } => {
                let c1 = c.div_ceil(c2);
                let line_stride = w * c2 * elem_bytes;
                let surf_stride = h * w;
                let byte_size = n * c1 * h * w * c2 * elem_bytes;
                (line_stride, surf_stride, byte_size)
            }
            SurfaceLayout::Linear | SurfaceLayout::Nhwc => {
                let line_stride = w * c * elem_bytes;
                let surf_stride = h * w;
                let byte_size = n * h * w * c * elem_bytes;
                (line_stride, surf_stride, byte_size)
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightLayout {
    OnnxOihw,
    CbufStandard,
    CbufPointwise,
    CbufDepthwise16,
    CbufFirstConvFp16,
    MiscRequantInterleaved,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoryDomain {
    DdrScratch,
    OnChipSram,
    Flying,
    PersistentState,
    DdrWeight,
    DdrMisc,
}

#[derive(Debug, Clone)]
pub struct SurfaceTensor {
    pub id: SurfaceId,
    pub name: String,
    pub dims_nhwc: [u32; 4],
    pub dtype: DType,
    pub layout: SurfaceLayout,
    pub quant: QuantParam,
    pub domain: MemoryDomain,
    pub line_stride: u32,
    pub surf_stride: u32,
    pub ch_offset: u32,
    pub parent: Option<SurfaceId>,
    pub byte_size: u32,
    pub live_range: (usize, usize),
    pub offset: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct RowWindow {
    pub in_y0: u32,
    pub in_y1: u32,
    pub out_y0: u32,
    pub out_y1: u32,
    pub pad_top: u8,
    pub pad_bottom: u8,
}

#[derive(Debug, Clone)]
pub enum TilePlan {
    Full,
    SplitH {
        windows: Vec<RowWindow>,
        data_banks: u8,
        weight_banks: u8,
    },
    BatchHeight {
        n_samples: u32,
        windows: Vec<RowWindow>,
    },
}

#[derive(Debug, Clone)]
pub struct CnaCoreDesc {
    pub weight_surface: SurfaceId,
    pub bias_surface: SurfaceId,
    pub weight_layout: WeightLayout,
    pub stride: [u32; 2],
    /// Explicit ONNX `[pad_top, pad_left, pad_bottom, pad_right]`.
    pub pads: [u32; 4],
    pub is_deconv: bool,
    pub depthwise: bool,
    pub pointwise: bool,
    /// Optional 16-aligned channel offset into `inputs[0]` (for 16-ch sliced Convs).
    pub in_ch_offset: u32,
    /// Optional raw byte offset into `inputs[0]` (for batched multi-surface `BlockTranspose4x4`).
    pub in_byte_offset: u32,
    /// Optional `[in_h, in_w, in_c]` view override (for 4x4 block transpose & 16-ch dynamic MatMul).
    pub in_view_override: Option<[u32; 3]>,
    /// Optional dynamic weight in Scratch arena: `(wt_surface, byte_offset, extra_scale_mul)`.
    pub dynamic_weight: Option<(SurfaceId, u32, f32)>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EwOpKind {
    Add,
    Sub,
    Mul,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EwBroadcast {
    /// Element-by-element `[1, C, H, W]` op `[1, C, H, W]`.
    PerPixel,
    /// Per-channel broadcast `[1, C, H, W]` op `[1, C, 1, 1]`.
    PerChannel,
    /// Spatial broadcast across channels `[1, C, H, W]` op `[1, 1, H, W]`.
    PerChannelByPixel,
}

#[derive(Debug, Clone)]
pub enum DpuOp {
    ConvPost {
        act: ActKind,
        lut_id: Option<LutId>,
        ew_add: Option<SurfaceId>,
        lut_x_range: Option<ValueRange>,
        lut_y_range: Option<ValueRange>,
    },
    Elementwise {
        op: EwOpKind,
        input_b: SurfaceId,
        broadcast: EwBroadcast,
        a_ch_offset: u32,
        b_ch_offset: u32,
    },
    Concat,
    SpatialConcat,
    SpatialSlice {
        start: u32,
        len: u32,
    },
    AtomTranspose {
        s_in: Vec<u32>,
        p_in: u32,
        dst_surf_atoms: u32,
        dst_pix_offs: Vec<u32>,
        src_surf_atoms: Vec<u32>,
        src_pix_offs: Vec<u32>,
    },
    SpatialCrop2D {
        y0: u32,
        x0: u32,
        h: u32,
        w: u32,
    },
    SpatialScatter2D {
        grid_h: u32,
        grid_w: u32,
        tile_h: u32,
        tile_w: u32,
    },
    Resize,
    LutInit {
        lut_id: LutId,
        sync_prev: bool,
    },
    /// Convert `NC1HWC2(c2=8)` FP16 surface to `NC1HWC2(c2=16)` INT8 surface.
    /// When `quantize` is true, applies `round(x / out_scale + out_zp)` via BS+BN;
    /// when false (pre-scaled `fc_fp16_1ch`), only adds `out_zp` via `0x40ac`.
    Fp16ToI8 {
        quantize: bool,
    },
    /// Convert `NC1HWC2(c2=16)` INT8 surface to `NC1HWC2(c2=8)` FP16 surface:
    /// computes `(x - in_zp) * in_scale` via BN(`-in_zp`) + OUT_CVT(`in_scale`).
    I8ToFp16,
}

#[derive(Debug, Clone)]
pub struct PpuDesc {
    pub kernel: [u32; 2],
    pub stride: [u32; 2],
    /// Explicit ONNX `[pad_top, pad_left, pad_bottom, pad_right]`.
    pub pads: [u32; 4],
    pub flying_from_dpu: bool,
}

#[derive(Debug, Clone)]
pub struct EngineNode {
    pub id: EngineNodeId,
    pub name: String,
    pub cna_core: Option<CnaCoreDesc>,
    pub dpu: Option<DpuOp>,
    pub ppu: Option<PpuDesc>,
    pub inputs: Vec<SurfaceId>,
    pub outputs: Vec<SurfaceId>,
    pub tile_plan: TilePlan,
}

#[derive(Debug, Clone)]
pub struct TileGroup {
    pub id: usize,
    pub nodes: Vec<EngineNodeId>,
    pub strip_h: u32,
    pub split_as_jobs: bool,
}

#[derive(Debug, Default, Clone)]
pub struct EngineGraph {
    pub surfaces: Vec<SurfaceTensor>,
    pub nodes: Vec<EngineNode>,
    pub luts: Vec<LutSpec>,
    pub tile_groups: Vec<TileGroup>,
    pub inputs: Vec<SurfaceId>,
    pub outputs: Vec<SurfaceId>,
    /// Optional per-channel `(mean, std)` propagated from `Graph::input_norm` for `CNA_CVT`.
    pub input_norm: Option<([f32; 3], [f32; 3])>,
}

impl EngineGraph {
    pub fn intern_lut(&mut self, spec: LutSpec) -> LutId {
        if let Some(pos) = self.luts.iter().position(|x| x == &spec) {
            return LutId(pos);
        }
        let id = LutId(self.luts.len());
        self.luts.push(spec);
        id
    }

    // -----------------------------------------------------------------------
    // MLIR-style accessors, use-def queries, walkers, and in-place rewrites
    // -----------------------------------------------------------------------

    #[inline]
    pub fn node(&self, id: EngineNodeId) -> &EngineNode {
        &self.nodes[id.0]
    }

    #[inline]
    pub fn node_mut(&mut self, id: EngineNodeId) -> &mut EngineNode {
        &mut self.nodes[id.0]
    }

    #[inline]
    pub fn surface(&self, id: SurfaceId) -> &SurfaceTensor {
        &self.surfaces[id.0]
    }

    #[inline]
    pub fn surface_mut(&mut self, id: SurfaceId) -> &mut SurfaceTensor {
        &mut self.surfaces[id.0]
    }

    #[inline]
    pub fn lut(&self, id: LutId) -> &LutSpec {
        &self.luts[id.0]
    }

    /// MLIR `Value::getDefiningOp` for surfaces (ignores dummy `LutInit` scratch references).
    pub fn defining_op(&self, sid: SurfaceId) -> Option<EngineNodeId> {
        self.nodes
            .iter()
            .find(|n| !matches!(n.dpu, Some(DpuOp::LutInit { .. })) && n.outputs.contains(&sid))
            .map(|n| n.id)
    }

    /// MLIR `Value::getUsers` for surfaces (ignores dummy `LutInit` scratch references).
    pub fn users(&self, sid: SurfaceId) -> impl Iterator<Item = EngineNodeId> + '_ {
        self.nodes
            .iter()
            .filter(move |n| {
                !matches!(n.dpu, Some(DpuOp::LutInit { .. })) && n.inputs.contains(&sid)
            })
            .map(|n| n.id)
    }

    /// MLIR `Operation::walk`: visits every `(EngineNodeId, &EngineNode)` in program order.
    pub fn walk<F: FnMut(EngineNodeId, &EngineNode)>(&self, mut f: F) {
        for n in &self.nodes {
            f(n.id, n);
        }
    }

    /// Visits every `(EngineNodeId, &mut EngineNode)` in program order.
    pub fn walk_mut<F: FnMut(EngineNodeId, &mut EngineNode)>(&mut self, mut f: F) {
        for n in &mut self.nodes {
            let id = n.id;
            f(id, n);
        }
    }

    /// In-place node filter + automatic `EngineNodeId` re-indexing.
    /// Returns `true` if any node was removed.
    pub fn retain_nodes<F: FnMut(&mut EngineNode) -> bool>(&mut self, mut keep: F) -> bool {
        let old_len = self.nodes.len();
        self.nodes.retain_mut(|n| keep(n));
        let removed = self.nodes.len() != old_len;
        if removed {
            for (idx, n) in self.nodes.iter_mut().enumerate() {
                n.id = EngineNodeId(idx);
            }
        }
        removed
    }
    pub fn verify(&self, target: &TargetSpec) -> Result<()> {
        for s in &self.surfaces {
            if s.parent.is_some() && s.ch_offset % s.layout.c2() != 0 {
                bail!(
                    "Surface {} has ch_offset={} not aligned to layout c2={}",
                    s.name,
                    s.ch_offset,
                    s.layout.c2()
                );
            }
        }
        for n in &self.nodes {
            if let TilePlan::SplitH {
                data_banks,
                weight_banks,
                ..
            } = &n.tile_plan
            {
                if data_banks + weight_banks > target.cbuf_banks {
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
        Ok(())
    }

    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "=== Engine IR (surfaces={}, nodes={}, luts={}, tile_groups={}) ===",
            self.surfaces.len(),
            self.nodes.len(),
            self.luts.len(),
            self.tile_groups.len()
        );
        for n in &self.nodes {
            let mut units = Vec::new();
            if n.cna_core.is_some() { units.push("CNA+CORE"); }
            let dpu_tag: String;
            if let Some(dpu) = &n.dpu {
                match dpu {
                    DpuOp::LutInit { lut_id, sync_prev } => {
                        dpu_tag = format!("LUT_LOAD#{}(sync={})", lut_id.0, sync_prev);
                        units.push(&dpu_tag);
                    }
                    DpuOp::ConvPost { lut_id: Some(lid), .. } => {
                        dpu_tag = format!("DPU(LUT#{})", lid.0);
                        units.push(&dpu_tag);
                    }
                    _ => units.push("DPU"),
                }
            }
            if n.ppu.is_some() { units.push("PPU"); }
            let ins: Vec<String> = n.inputs.iter().map(|i| format!("s{}", i.0)).collect();
            let outs: Vec<String> = n
                .outputs
                .iter()
                .map(|o| {
                    let sf = &self.surfaces[o.0];
                    format!("s{}:{:?}@{:?}", o.0, sf.layout, sf.domain)
                })
                .collect();
            let _ = writeln!(
                s,
                "  [e{:03}] ({}) {} <- ({})",
                n.id.0,
                units.join("+"),
                outs.join(", "),
                ins.join(", ")
            );
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{ActKind, ValueRange};

    #[test]
    fn exp_lut_preserves_softmax_domain_and_supports_positive_inputs() {
        // Softmax non-positive domain: x <= 0, y <= 1 -> negative-only dual-density LUT
        let sm_lut = LutSpec::from_act_with_ranges(
            ActKind::Exp,
            Some(ValueRange::new(-12.0, 0.0)),
            Some(ValueRange::new(0.0, 1.0)),
        )
        .unwrap();
        assert_eq!(sm_lut.lo_start, -18432);
        assert_eq!(sm_lut.lo_end, 0);
        assert!((sm_lut.y_max() - 1.0).abs() < 1e-6);

        // General Exp with positive inputs: x in [-1, 1], y in [0.36, 2.72] -> symmetric two-sided LUT
        let pos_lut = LutSpec::from_act_with_ranges(
            ActKind::Exp,
            Some(ValueRange::new(-1.0, 1.0)),
            Some(ValueRange::new(0.36, 2.72)),
        )
        .unwrap();
        assert_eq!(pos_lut.lo_start, -16384);
        assert_eq!(pos_lut.lo_end, 16384);
        assert!(pos_lut.y_max() >= 2.71);
        // At x = +1.0 (end of LO table, index 512), exp(1.0) / y_max * 32767 should be near 32767
        let expected_top = ((1.0f64.exp() / pos_lut.y_max()) * 32767.0).round() as i16;
        assert!((pos_lut.lo_table[512] - expected_top).abs() <= 2);
    }
}
