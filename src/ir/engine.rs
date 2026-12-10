#![allow(dead_code)]
//! Level 2 IR (Mid-Level Engine IR): Hardware-aware NPU execution graph.

use crate::ir::graph::{ActKind, DType, QuantParam};
use crate::target::TargetSpec;
use anyhow::{bail, Result};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfaceId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EngineNodeId(pub usize);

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
    pub padding_same: bool,
    pub depthwise: bool,
    pub pointwise: bool,
}

#[derive(Debug, Clone)]
pub struct DpuDesc {
    pub act: ActKind,
    pub ew_add_input: Option<SurfaceId>,
    pub is_lut_init: bool,
    pub is_concat: bool,
    pub is_resize: bool,
    pub is_fp16_to_i8: bool,
    pub out_fp16: bool,
}

#[derive(Debug, Clone)]
pub struct PpuDesc {
    pub kernel: [u32; 2],
    pub stride: [u32; 2],
    pub padding_same: bool,
    pub flying_from_dpu: bool,
}

#[derive(Debug, Clone)]
pub struct EngineNode {
    pub id: EngineNodeId,
    pub name: String,
    pub cna_core: Option<CnaCoreDesc>,
    pub dpu: Option<DpuDesc>,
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
    pub tile_groups: Vec<TileGroup>,
    pub inputs: Vec<SurfaceId>,
    pub outputs: Vec<SurfaceId>,
}

impl EngineGraph {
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
            "=== Engine IR (surfaces={}, nodes={}, tile_groups={}) ===",
            self.surfaces.len(),
            self.nodes.len(),
            self.tile_groups.len()
        );
        for n in &self.nodes {
            let mut units = Vec::new();
            if n.cna_core.is_some() { units.push("CNA+CORE"); }
            if n.dpu.is_some() { units.push("DPU"); }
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
