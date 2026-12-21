// SPDX-License-Identifier: AGPL-3.0-only
//! Level 3 IR (Schedule IR): Scheduled hardware ops, packed coefficient buffers,
//! split CBUF tasks, and 4-arena DDR layout built 1-to-1 from `EngineGraph`.

use crate::backend::coefs::align_up;
use crate::backend::compress::DcompMeta;
use crate::backend::task_split::{SplitTask, FEATURE_ATOMIC_SIZE};
use crate::ir::engine::{DpuOp, EngineGraph, EngineNode, EwBroadcast, EwOpKind, LutId, SurfaceLayout};
use crate::ir::graph::{ActKind, DType, Graph, QuantParam};
use anyhow::{bail, Context, Result};
use std::fmt::Write;

pub const ALIGN_ARENA: usize = 64;

/// Shared input/output tensor metadata for any scheduled hardware op.
#[derive(Clone, Copy)]
pub struct TensorIoMeta {
    pub input_index: usize,
    pub output_index: usize,
    pub input_width: u32,
    pub input_height: u32,
    pub input_channels: u32,
    pub output_width: u32,
    pub output_height: u32,
    pub output_channels: u32,
    pub input_dtype: DType,
    pub output_dtype: DType,
    pub input_layout: SurfaceLayout,
    pub output_layout: SurfaceLayout,
    pub input_signed: bool,
    pub output_signed: bool,
    pub input_scale: f32,
    pub input_zp: i32,
    pub output_scale: f32,
    pub output_zp: i32,
}

/// NBUF_WRB (`SUB_2800`) on-chip CBUF write-back specification for a producer Conv.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrbOutSpec {
    /// First NBUF bank (`0..6`) where output 64B entries are written (`start_entry = start_bank * 1024`).
    pub start_bank: u32,
    /// Number of contiguous NBUF banks allocated for output (`1..=5`).
    pub bank_num: u32,
    /// High-end CBUF weight start bank (`0x1040[29:26]`), keeping weights disjoint from input & output.
    pub wt_start_bank: u32,
}

/// NBUF_WRB on-chip CBUF read specification for a consumer Conv (`CNA_CBUF_CON0[30] = data_reuse`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WrbInSpec {
    /// First NBUF bank (`0..6`) holding the producer's output (`start_entry = start_bank * 1024`).
    pub start_bank: u32,
    /// Number of contiguous NBUF banks occupied by the input (`0x1018` `data_banks`).
    pub bank_num: u32,
    /// High-end CBUF weight start bank (`0x1040[29:26]`).
    pub wt_start_bank: u32,
}

/// Conv2d / ConvTranspose hardware parameters.
pub struct ConvDesc {
    pub is_deconv: bool,
    pub depthwise: bool,
    /// Explicit ONNX `[pad_top, pad_left, pad_bottom, pad_right]`.
    pub pads: [u32; 4],
    pub act: ActKind,
    pub weights_width: u32,
    pub weights_height: u32,
    pub stride_y: u32,
    pub stride_x: u32,
    pub weights_scale: f32,
    pub bn_offset: u32,
    pub lut_id: Option<LutId>,
    /// Optional fused residual Add input `(surface_idx, b_scale, b_zp)`.
    pub ew_add: Option<(usize, f32, i32)>,
    /// Optional 16-aligned channel offset into `input_index` (byte offset = `in_ch_offset * full_in_h * full_in_w`).
    pub in_ch_offset: u32,
    /// Optional raw byte offset into `input_index` (for batched multi-surface `BlockTranspose4x4`).
    pub in_byte_offset: u32,
    /// Optional dynamic weight in Scratch arena `(wt_surface_idx, byte_offset)`.
    pub dynamic_weight: Option<(usize, u32)>,
    /// Optional RV1126B NBUF_WRB (`SUB_2800`) on-chip output write-back spec.
    pub wrb_out: Option<WrbOutSpec>,
    /// Optional RV1126B NBUF_WRB on-chip input reuse spec.
    pub wrb_in: Option<WrbInSpec>,
    /// Optional per-channel `(mean, std)` for 3-channel `uint8` hardware `CNA_CVT` (`0x1048..0x105c`).
    pub input_norm: Option<([f32; 3], [f32; 3])>,
}

/// Elementwise Add / Sub / Mul / Max hardware parameters.
pub struct EwDesc {
    pub op: EwOpKind,
    pub input_b_index: usize,
    pub b_scale: f32,
    pub b_zp: i32,
    pub broadcast: EwBroadcast,
    pub a_ch_offset: u32,
    pub b_ch_offset: u32,
    pub input_b_is_const: bool,
    pub aliased: bool,
}

/// MaxPool (PPU) hardware parameters.
pub struct PoolDesc {
    pub kw: u32,
    pub kh: u32,
    pub stride_y: u32,
    pub stride_x: u32,
    pub pad_top: u32,
    pub pad_bottom: u32,
    pub pad_left: u32,
    pub pad_right: u32,
    pub pad_val: i32,
}

/// Concat hardware parameters.
pub struct ConcatDesc {
    pub inputs: Vec<usize>,
    pub channels: Vec<u32>,
    pub scales: Vec<f32>,
    pub zps: Vec<i32>,
    pub branch_aliased: Vec<bool>,
    pub aliased: bool,
}

/// Spatial Concat hardware parameters (concatenating NC1HWC2 planes along spatial H*W).
pub struct SpatialConcatDesc {
    pub inputs: Vec<usize>,
    pub in_heights: Vec<u32>,
    pub in_widths: Vec<u32>,
    pub scales: Vec<f32>,
    pub zps: Vec<i32>,
}

/// DPU hardware atom-level transpose parameters.
pub struct AtomTransposeDesc {
    pub inputs: Vec<usize>,
    pub s_in: Vec<u32>,
    pub p_in: u32,
    pub dst_surf_atoms: u32,
    pub dst_pix_offs: Vec<u32>,
    pub src_surf_atoms: Vec<u32>,
    pub src_pix_offs: Vec<u32>,
}

/// PPU 2D spatial window crop parameters.
pub struct SpatialCrop2DDesc {
    pub y0: u32,
    pub x0: u32,
    pub h: u32,
    pub w: u32,
}

/// PPU 2D spatial window scatter parameters.
pub struct SpatialScatter2DDesc {
    pub inputs: Vec<usize>,
    pub grid_h: u32,
    pub grid_w: u32,
    pub tile_h: u32,
    pub tile_w: u32,
}

/// Spatial Slice hardware parameters (extracting `len` atoms at offset `start` per surface).
pub struct SpatialSliceDesc {
    pub start: u32,
    pub len: u32,
    pub src_surf: u32,
}

/// Strongly-typed per-operator hardware descriptor in Level 3 Schedule IR.
pub enum ScheduledOpKind {
    Conv(ConvDesc),
    Elementwise(EwDesc),
    MaxPool(PoolDesc),
    Concat(ConcatDesc),
    SpatialConcat(SpatialConcatDesc),
    SpatialSlice(SpatialSliceDesc),
    AtomTranspose(AtomTransposeDesc),
    SpatialCrop2D(SpatialCrop2DDesc),
    SpatialScatter2D(SpatialScatter2DDesc),
    Resize,
    LutInit { lut_id: LutId, sync_prev: bool },
    Fp16ToI8 { quantize: bool },
    I8ToFp16,
}

pub fn tensor_scale_zp(q: &QuantParam) -> (f32, i32) {
    match q {
        QuantParam::None => (0.0, 0),
        QuantParam::PerTensor { scale, zp } => (*scale, *zp),
        QuantParam::PerChannel { scales, zps, .. } => (
            if scales.len() == 1 { scales[0] } else { 0.0 },
            if zps.len() == 1 { zps[0] } else { 0 },
        ),
    }
}

/// Returns true if this Conv qualifies for tight 3-channel RGB 4x4 stride-4 first-conv.
#[inline]
pub fn is_fc_4x4_rgb(io: &TensorIoMeta, conv: &ConvDesc) -> bool {
    io.input_layout == SurfaceLayout::Nhwc
        && !conv.is_deconv
        && !conv.depthwise
        && io.input_channels == 3
        && conv.weights_width == 4
        && conv.weights_height == 4
        && conv.stride_x == 4
        && conv.stride_y == 4
        && io.input_width % 16 == 0
        && io.input_height % 4 == 0
}

/// Returns true if this Conv qualifies for tight 3-channel RGB 3x3 stride-2 first-conv.
#[inline]
pub fn is_fc_3x3_rgb(io: &TensorIoMeta, conv: &ConvDesc) -> bool {
    io.input_layout == SurfaceLayout::Nhwc
        && !conv.is_deconv
        && !conv.depthwise
        && io.input_channels == 3
        && conv.weights_width == 3
        && conv.weights_height == 3
        && conv.stride_x == 2
        && conv.stride_y == 2
        && io.input_width % 16 == 0
        && io.input_height % 2 == 0
}

/// Returns true if this Conv uses tight 3-channel RGB input (no 16-ch zero-padding).
#[inline]
pub fn is_tight_rgb_conv(io: &TensorIoMeta, conv: &ConvDesc) -> bool {
    is_fc_4x4_rgb(io, conv) || is_fc_3x3_rgb(io, conv)
}

pub fn calc_raw_output_size(io: &TensorIoMeta) -> usize {
    let c2 = if io.output_dtype == DType::Fp16 {
        8
    } else {
        FEATURE_ATOMIC_SIZE as usize
    };
    let c1 = (io.output_channels as usize).div_ceil(c2);
    (io.output_width as usize) * (io.output_height as usize) * c1 * (FEATURE_ATOMIC_SIZE as usize)
}

/// Packed parameter payload: either owned by this schedule or pre-placed in a
/// read-only resident DMA bank (`[0 .. resident_size)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParamBuf {
    Owned(Vec<u8>),
    Resident { offset: u32, len: usize },
}

impl ParamBuf {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Owned(v) => v.len(),
            Self::Resident { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_owned(&self) -> Option<&[u8]> {
        match self {
            Self::Owned(v) => Some(v.as_slice()),
            Self::Resident { .. } => None,
        }
    }

    #[inline]
    pub fn resident_offset(&self) -> Option<u32> {
        match self {
            Self::Owned(_) => None,
            Self::Resident { offset, .. } => Some(*offset),
        }
    }
}

impl From<Vec<u8>> for ParamBuf {
    fn from(v: Vec<u8>) -> Self {
        Self::Owned(v)
    }
}

/// Arena layout policy selected by `ArenaLayoutPass`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ArenaLayoutMode {
    /// Standard RKNN v1004 compact layout: `RegCmd @ 0 -> Misc -> Weights -> Scratch`.
    #[default]
    Compact,
    /// Dynamic/resident layout: `Resident Weights [0..resident_size) -> Dynamic Misc -> Dynamic Weights -> Scratch -> RegCmd @ tail`.
    Resident { resident_size: u32 },
}

#[derive(Default)]
pub struct PackedBufs {
    pub weights: Option<ParamBuf>,
    pub biases: Option<Vec<u8>>,
    /// Resident bias/BN/scale table `(offset, len)` inside `[0 .. resident_size)` when `biases` is `None`.
    pub resident_bias: Option<(u32, usize)>,
    pub weight_arena_off: u32,
    pub bias_arena_off: u32,
    pub dcomp: Option<DcompMeta>,
}

pub struct ScheduledOp {
    pub io: TensorIoMeta,
    pub kind: ScheduledOpKind,
    pub packed: PackedBufs,
    pub tasks: Vec<SplitTask>,
    /// When `Some(j)` (`j == i + 1`), tasks of `ops[i]` and `ops[j]` are emitted interleaved
    /// strip-by-strip (`ops[i].tasks[k]` -> NBUF_WRB -> `ops[j].tasks[k]`) with zero DDR traffic.
    pub wrb_strip_partner: Option<usize>,
    /// When `Some(mp_i)`, an independent immediately-following `MaxPool` (PPU) op is co-issued
    /// in parallel inside this Conv's (or strip-fused Conv pair's) tasks via combined
    /// `GLOBAL_OP_EN` (`CNA+CORE+DPU | PPU+PPU_RDMA`) and `IRQ_MASK_DPU | IRQ_MASK_PPU`.
    pub ppu_coissue_partner: Option<usize>,
}

impl ScheduledOp {
    pub fn new(io: TensorIoMeta, kind: ScheduledOpKind) -> Self {
        Self {
            io,
            kind,
            packed: PackedBufs::default(),
            tasks: Vec::new(),
            wrb_strip_partner: None,
            ppu_coissue_partner: None,
        }
    }

    pub fn is_concat_aliased(&self) -> bool {
        matches!(&self.kind, ScheduledOpKind::Concat(c) if c.aliased)
            || matches!(&self.kind, ScheduledOpKind::Elementwise(ew) if ew.aliased)
    }
}

pub struct ScratchBuf {
    pub size: usize,
    pub arena_off: Option<u32>,
}

/// Level 3 Schedule IR mutated in-place by `SchedulePass`es.
/// `ops` is strictly 1-to-1 with `eng.nodes` — no pass reconstructs or reorders nodes.
pub struct ScheduledProgram<'a> {
    pub eng: &'a EngineGraph,
    pub graph: &'a Graph,
    pub ops: Vec<ScheduledOp>,
    pub scratch_bufs: Vec<ScratchBuf>,
    pub tensor_buf: Vec<Option<usize>>,
    pub tensor_offsets: Vec<u32>,
    pub task_packed: Vec<u32>,
    pub task_offs: Vec<u32>,
    pub layout_mode: ArenaLayoutMode,
    pub resident_size: u32,
    pub regcmd_offset: u32,
    pub regcmd_size: u32,
    pub misc_offset: u32,
    pub misc_size: u32,
    pub misc_slices: Vec<(u32, usize)>,
    pub weight_offset: u32,
    pub weight_size: u32,
    pub scratch_offset: u32,
    pub internal_size: u32,
}

impl<'a> ScheduledProgram<'a> {
    /// Build initial `ScheduledProgram` 1-to-1 from a canonicalized `EngineGraph`.
    pub fn from_engine(eng: &'a EngineGraph, graph: &'a Graph) -> Result<Self> {
        let mut ops: Vec<ScheduledOp> = Vec::with_capacity(eng.nodes.len());
        for node in &eng.nodes {
            ops.push(lower_engine_node(node, eng, &ops)?);
        }
        let num_surfaces = eng.surfaces.len();
        Ok(Self {
            eng,
            graph,
            ops,
            scratch_bufs: Vec::new(),
            tensor_buf: vec![None; num_surfaces],
            tensor_offsets: vec![0; num_surfaces],
            task_packed: Vec::new(),
            task_offs: Vec::new(),
            layout_mode: ArenaLayoutMode::Compact,
            resident_size: 0,
            regcmd_offset: 0,
            regcmd_size: 0,
            misc_offset: 0,
            misc_size: 0,
            misc_slices: Vec::new(),
            weight_offset: 0,
            weight_size: 0,
            scratch_offset: 0,
            internal_size: 0,
        })
    }

    pub fn find_producer(&self, surface_idx: usize) -> Option<usize> {
        self.ops.iter().position(|op| {
            !matches!(op.kind, ScheduledOpKind::LutInit { .. }) && op.io.output_index == surface_idx
        })
    }

    pub fn tensor_addr(&self, idx: usize) -> u32 {
        let buf_id = self.tensor_buf[idx].expect("surface must have allocated scratch buffer");
        self.scratch_bufs[buf_id]
            .arena_off
            .expect("scratch buffer must have arena_off")
            + self.tensor_offsets[idx]
    }

    /// Returns `((op_idx, task_idx), Option<(ppu_op_idx, ppu_task_idx)>)` in exact hardware
    /// execution order, interleaving strip-fused `NBUF_WRB` producer/consumer pairs and
    /// co-issuing independent `MaxPool` (PPU) tasks in parallel with `Conv` tasks.
    pub fn emit_task_schedule(&self) -> Vec<((usize, usize), Option<(usize, usize)>)> {
        let mut out = Vec::new();
        let mut i = 0usize;
        while i < self.ops.len() {
            let mut group: Vec<(usize, usize)> = if let Some(j) = self.ops[i].wrb_strip_partner {
                debug_assert_eq!(j, i + 1);
                debug_assert_eq!(self.ops[i].tasks.len(), self.ops[j].tasks.len());
                let mut v = Vec::with_capacity(self.ops[i].tasks.len() * 2);
                for k in 0..self.ops[i].tasks.len() {
                    v.push((i, k));
                    v.push((j, k));
                }
                v
            } else {
                (0..self.ops[i].tasks.len()).map(|k| (i, k)).collect()
            };
            let next_i = if let Some(mp_i) = self.ops[i].ppu_coissue_partner {
                let mp_n = self.ops[mp_i].tasks.len();
                let g_n = group.len();
                let mut ppu_slots = vec![None; g_n];
                for mp_k in 0..mp_n {
                    let slot = (mp_k * g_n) / mp_n;
                    ppu_slots[slot] = Some((mp_i, mp_k));
                }
                for (primary, co) in group.drain(..).zip(ppu_slots) {
                    out.push((primary, co));
                }
                mp_i + 1
            } else {
                for primary in group.drain(..) {
                    out.push((primary, None));
                }
                if self.ops[i].wrb_strip_partner.is_some() {
                    i + 2
                } else {
                    i + 1
                }
            };
            i = next_i;
        }
        out
    }

    pub fn dump(&self) -> String {
        let mut s = String::new();
        let total_tasks: usize = self.ops.iter().map(|o| o.tasks.len()).sum();
        let _ = writeln!(
            s,
            "=== Schedule IR (ops={}, tasks={}, scratch_bufs={}, regcmd={}B, misc={}B, weights={}B, scratch={}B) ===",
            self.ops.len(),
            total_tasks,
            self.scratch_bufs.len(),
            self.regcmd_size,
            self.misc_size,
            self.weight_size,
            self.internal_size
        );
        s
    }
}

fn surface_io_meta(eng: &EngineGraph, in_sid: usize, out_sid: usize) -> TensorIoMeta {
    let in_s = &eng.surfaces[in_sid];
    let out_s = &eng.surfaces[out_sid];
    let (in_scale, in_zp) = tensor_scale_zp(&in_s.quant);
    let (out_scale, out_zp) = tensor_scale_zp(&out_s.quant);
    TensorIoMeta {
        input_index: in_sid,
        output_index: out_sid,
        input_height: in_s.dims_nhwc[1],
        input_width: in_s.dims_nhwc[2],
        input_channels: in_s.dims_nhwc[3],
        output_height: out_s.dims_nhwc[1],
        output_width: out_s.dims_nhwc[2],
        output_channels: out_s.dims_nhwc[3],
        input_dtype: in_s.dtype,
        output_dtype: out_s.dtype,
        input_layout: in_s.layout,
        output_layout: out_s.layout,
        input_signed: in_s.dtype.is_signed(),
        output_signed: out_s.dtype.is_signed(),
        input_scale: in_scale,
        input_zp: in_zp,
        output_scale: out_scale,
        output_zp: out_zp,
    }
}

/// Returns `true` iff `eng.inputs[0]` can safely fold `eng.input_norm` into hardware
/// `CNA_CVT` (`uint8 [0..255]` input buffer).
///
/// Because `emit.rs` exports `IN[0]` as raw `Uint8 (scale=1, zp=0)` whenever any Conv
/// enables `CNA_CVT`, **every** consumer of `IN[0]` must be an INT8 `Conv` reading
/// `IN[0]` solely as its primary CNA activation input. If any consumer is a PPU op
/// (e.g. `MaxPool`), DPU op (`Add`, `Concat`, `I8ToFp16`), fused `ew_add` residual,
/// dynamic weight, FP16 Conv, or `Deconv`, folding `CNA_CVT` would cause those
/// consumers to misinterpret raw `uint8` pixels as pre-normalized `int8`.
fn can_fold_cna_input_norm(eng: &EngineGraph) -> bool {
    if eng.input_norm.is_none() {
        return false;
    }
    let Some(&in0_sid) = eng.inputs.first() else {
        return false;
    };
    let in0 = &eng.surfaces[in0_sid.0];
    if in0.dims_nhwc[3] != 3 || in0.dtype == DType::Fp16 || eng.outputs.contains(&in0_sid) {
        return false;
    }
    let mut has_consumer = false;
    for node in &eng.nodes {
        let ew_add_sid = match &node.dpu {
            Some(DpuOp::ConvPost { ew_add, .. }) => *ew_add,
            _ => None,
        };
        let dyn_wt_sid = node
            .cna_core
            .as_ref()
            .and_then(|c| c.dynamic_weight)
            .map(|(sid, _, _)| sid);
        let reads_in0 = node.inputs.contains(&in0_sid)
            || ew_add_sid == Some(in0_sid)
            || dyn_wt_sid == Some(in0_sid);
        if !reads_in0 {
            continue;
        }
        has_consumer = true;
        let Some(cna) = &node.cna_core else {
            return false;
        };
        if !matches!(node.dpu, Some(DpuOp::ConvPost { .. })) {
            return false;
        }
        if node.inputs.first() != Some(&in0_sid)
            || node.inputs[1..].contains(&in0_sid)
            || ew_add_sid == Some(in0_sid)
            || dyn_wt_sid == Some(in0_sid)
            || cna.is_deconv
            || cna.in_ch_offset != 0
            || cna.in_byte_offset != 0
        {
            return false;
        }
    }
    has_consumer
}

fn lower_engine_node(
    node: &EngineNode,
    eng: &EngineGraph,
    prior_ops: &[ScheduledOp],
) -> Result<ScheduledOp> {
    if let Some(dpu) = &node.dpu {
        match dpu {
            DpuOp::LutInit { lut_id, sync_prev } => {
                let scratch_idx = node.outputs[0].0;
                let io = TensorIoMeta {
                    input_index: scratch_idx,
                    output_index: scratch_idx,
                    input_width: 1,
                    input_height: 1,
                    input_channels: 16,
                    output_width: 1,
                    output_height: 1,
                    output_channels: 16,
                    input_dtype: DType::Int8,
                    output_dtype: DType::Int8,
                    input_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
                    output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
                    input_signed: true,
                    output_signed: true,
                    input_scale: 0.0,
                    input_zp: 0,
                    output_scale: 0.0,
                    output_zp: 0,
                };
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::LutInit {
                        lut_id: *lut_id,
                        sync_prev: *sync_prev,
                    },
                ));
            }
            DpuOp::Fp16ToI8 { quantize } => {
                let in_sid = node.inputs[0].0;
                let out_sid = node.outputs[0].0;
                let in_s = &eng.surfaces[in_sid];
                let out_s = &eng.surfaces[out_sid];
                let (out_scale, out_zp) = tensor_scale_zp(&out_s.quant);
                let io = TensorIoMeta {
                    input_index: in_sid,
                    output_index: out_sid,
                    input_height: out_s.dims_nhwc[1],
                    input_width: out_s.dims_nhwc[2],
                    input_channels: out_s.dims_nhwc[3],
                    output_height: out_s.dims_nhwc[1],
                    output_width: out_s.dims_nhwc[2],
                    output_channels: out_s.dims_nhwc[3],
                    input_dtype: in_s.dtype,
                    output_dtype: out_s.dtype,
                    input_layout: in_s.layout,
                    output_layout: out_s.layout,
                    input_signed: true,
                    output_signed: out_s.dtype.is_signed(),
                    input_scale: 0.0,
                    input_zp: 0,
                    output_scale: out_scale,
                    output_zp: out_zp,
                };
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::Fp16ToI8 {
                        quantize: *quantize,
                    },
                ));
            }
            DpuOp::I8ToFp16 => {
                let in_sid = node.inputs[0].0;
                let out_sid = node.outputs[0].0;
                let in_s = &eng.surfaces[in_sid];
                let out_s = &eng.surfaces[out_sid];
                let (in_scale, in_zp) = tensor_scale_zp(&in_s.quant);
                let io = TensorIoMeta {
                    input_index: in_sid,
                    output_index: out_sid,
                    input_height: out_s.dims_nhwc[1],
                    input_width: out_s.dims_nhwc[2],
                    input_channels: out_s.dims_nhwc[3],
                    output_height: out_s.dims_nhwc[1],
                    output_width: out_s.dims_nhwc[2],
                    output_channels: out_s.dims_nhwc[3],
                    input_dtype: in_s.dtype,
                    output_dtype: out_s.dtype,
                    input_layout: in_s.layout,
                    output_layout: out_s.layout,
                    input_signed: in_s.dtype.is_signed(),
                    output_signed: true,
                    input_scale: in_scale,
                    input_zp: in_zp,
                    output_scale: 0.0,
                    output_zp: 0,
                };
                return Ok(ScheduledOp::new(io, ScheduledOpKind::I8ToFp16));
            }
            DpuOp::Concat => {
                let out_sid = node.outputs[0].0;
                let mut io = surface_io_meta(eng, node.inputs[0].0, out_sid);
                let mut inputs = Vec::with_capacity(node.inputs.len());
                let mut channels = Vec::with_capacity(node.inputs.len());
                let mut scales = Vec::with_capacity(node.inputs.len());
                let mut zps = Vec::with_capacity(node.inputs.len());
                let mut total_phys_ch = 0u32;
                for &sid in &node.inputs {
                    let s = &eng.surfaces[sid.0];
                    let (cs, cz) = tensor_scale_zp(&s.quant);
                    inputs.push(sid.0);
                    channels.push(s.dims_nhwc[3]);
                    scales.push(cs);
                    zps.push(cz);
                    total_phys_ch +=
                        align_up(s.dims_nhwc[3] as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
                }
                io.output_channels = total_phys_ch;
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::Concat(ConcatDesc {
                        branch_aliased: vec![false; inputs.len()],
                        inputs,
                        channels,
                        scales,
                        zps,
                        aliased: false,
                    }),
                ));
            }
            DpuOp::SpatialConcat => {
                let out_sid = node.outputs[0].0;
                let io = surface_io_meta(eng, node.inputs[0].0, out_sid);
                let mut inputs = Vec::with_capacity(node.inputs.len());
                let mut in_heights = Vec::with_capacity(node.inputs.len());
                let mut in_widths = Vec::with_capacity(node.inputs.len());
                let mut scales = Vec::with_capacity(node.inputs.len());
                let mut zps = Vec::with_capacity(node.inputs.len());
                for &sid in &node.inputs {
                    let s = &eng.surfaces[sid.0];
                    let (cs, cz) = tensor_scale_zp(&s.quant);
                    inputs.push(sid.0);
                    in_heights.push(s.dims_nhwc[1]);
                    in_widths.push(s.dims_nhwc[2]);
                    scales.push(cs);
                    zps.push(cz);
                }
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::SpatialConcat(SpatialConcatDesc {
                        inputs,
                        in_heights,
                        in_widths,
                        scales,
                        zps,
                    }),
                ));
            }
            DpuOp::SpatialSlice { start, len } => {
                let io = surface_io_meta(eng, node.inputs[0].0, node.outputs[0].0);
                let src_surf = io.input_height * io.input_width;
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::SpatialSlice(SpatialSliceDesc {
                        start: *start,
                        len: *len,
                        src_surf,
                    }),
                ));
            }
            DpuOp::AtomTranspose {
                s_in,
                p_in,
                dst_surf_atoms,
                dst_pix_offs,
                src_surf_atoms,
                src_pix_offs,
            } => {
                let io = surface_io_meta(eng, node.inputs[0].0, node.outputs[0].0);
                let inputs: Vec<usize> = node.inputs.iter().map(|s| s.0).collect();
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::AtomTranspose(AtomTransposeDesc {
                        inputs,
                        s_in: s_in.clone(),
                        p_in: *p_in,
                        dst_surf_atoms: *dst_surf_atoms,
                        dst_pix_offs: dst_pix_offs.clone(),
                        src_surf_atoms: src_surf_atoms.clone(),
                        src_pix_offs: src_pix_offs.clone(),
                    }),
                ));
            }
            DpuOp::SpatialCrop2D { y0, x0, h, w } => {
                let io = surface_io_meta(eng, node.inputs[0].0, node.outputs[0].0);
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::SpatialCrop2D(SpatialCrop2DDesc {
                        y0: *y0,
                        x0: *x0,
                        h: *h,
                        w: *w,
                    }),
                ));
            }
            DpuOp::SpatialScatter2D {
                grid_h,
                grid_w,
                tile_h,
                tile_w,
            } => {
                let io = surface_io_meta(eng, node.inputs[0].0, node.outputs[0].0);
                let inputs: Vec<usize> = node.inputs.iter().map(|s| s.0).collect();
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::SpatialScatter2D(SpatialScatter2DDesc {
                        inputs,
                        grid_h: *grid_h,
                        grid_w: *grid_w,
                        tile_h: *tile_h,
                        tile_w: *tile_w,
                    }),
                ));
            }
            DpuOp::Resize => {
                let io = surface_io_meta(eng, node.inputs[0].0, node.outputs[0].0);
                return Ok(ScheduledOp::new(io, ScheduledOpKind::Resize));
            }
            DpuOp::ConvPost { act, lut_id, ew_add, .. } => {
                let cna = node
                    .cna_core
                    .as_ref()
                    .context("DpuOp::ConvPost node missing cna_core")?;
                let mut io = surface_io_meta(eng, node.inputs[0].0, node.outputs[0].0);
                if let Some([vh, vw, vc]) = cna.in_view_override {
                    io.input_height = vh;
                    io.input_width = vw;
                    io.input_channels = vc;
                }
                let (wt_scale_max, kh, kw, dyn_wt) = if let Some((wsid, woff, extra_mul)) =
                    cna.dynamic_weight
                {
                    let (wsc, _) = tensor_scale_zp(&eng.surfaces[wsid.0].quant);
                    (wsc * extra_mul, 1u32, 1u32, Some((wsid.0, woff)))
                } else {
                    let w_s = &eng.surfaces[cna.weight_surface.0];
                    let (wt_scale_scalar, _) = tensor_scale_zp(&w_s.quant);
                    let wsm = match &w_s.quant {
                        QuantParam::PerChannel { scales, .. } if !scales.is_empty() => {
                            scales.iter().copied().fold(scales[0], f32::max)
                        }
                        _ => wt_scale_scalar,
                    };
                    (wsm, w_s.dims_nhwc[2], w_s.dims_nhwc[3], None)
                };

                if !cna.is_deconv
                    && cna.in_view_override.is_none()
                    && kw == 1
                    && kh == 1
                    && cna.stride == [1, 1]
                    && cna.pads == [0, 0, 0, 0]
                    && io.input_height * io.input_width == io.output_height * io.output_width
                {
                    // Zero-copy spatial reshape before 1x1 Conv (e.g. [1, C, 4, 8] -> [1, C, 1, 32]):
                    // NC1HWC2 memory layout is identical, so match CNA input H/W to output H/W.
                    io.input_height = io.output_height;
                    io.input_width = io.output_width;
                } else if !cna.is_deconv
                    && cna.in_view_override.is_none()
                    && io.input_width == 1
                    && kw == 1
                    && cna.stride[1] == 1
                    && cna.pads[1] == 0
                    && cna.pads[3] == 0
                    && io.output_width > 1
                {
                    // 1D Conv along H whose 3D output [1, C, L] was folded to 2D [1, C, oh, ow]
                    // (e.g. Whisper Conv2 [1, 512, 2000, 1] -> [1, 512, 40, 25]):
                    // NC1HWC2 [1, C, L, 1] is byte-identical to [1, C, oh, ow], so emit 1D (L, 1).
                    let expected_oh =
                        (io.input_height + cna.pads[0] + cna.pads[2]).saturating_sub(kh)
                            / cna.stride[0].max(1)
                            + 1;
                    if io.output_height * io.output_width == expected_oh {
                        io.output_height = expected_oh;
                        io.output_width = 1;
                    }
                }
                if !cna.is_deconv && cna.in_view_override.is_none() && kw == 1 && kh == 1 {
                    if let Some(prod) = prior_ops.iter().find(|op| {
                        !matches!(op.kind, ScheduledOpKind::LutInit { .. })
                            && op.io.output_index == io.input_index
                    }) {
                        if matches!(prod.kind, ScheduledOpKind::Concat(_)) {
                            io.input_channels = prod.io.output_channels;
                        }
                    }
                }

                let ew_add_desc = ew_add.map(|b_sid| {
                    let (b_scale, b_zp) = tensor_scale_zp(&eng.surfaces[b_sid.0].quant);
                    (b_sid.0, b_scale, b_zp)
                });
                let conv_input_norm = if eng.inputs.first() == Some(&node.inputs[0])
                    && io.input_channels == 3
                    && can_fold_cna_input_norm(eng)
                {
                    eng.input_norm
                } else {
                    None
                };
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::Conv(ConvDesc {
                        is_deconv: cna.is_deconv,
                        depthwise: cna.depthwise,
                        pads: cna.pads,
                        act: *act,
                        weights_height: kh,
                        weights_width: kw,
                        stride_y: cna.stride[0],
                        stride_x: cna.stride[1],
                        weights_scale: wt_scale_max,
                        bn_offset: 0,
                        lut_id: *lut_id,
                        ew_add: ew_add_desc,
                        in_ch_offset: cna.in_ch_offset,
                        in_byte_offset: cna.in_byte_offset,
                        dynamic_weight: dyn_wt,
                        wrb_out: None,
                        wrb_in: None,
                        input_norm: conv_input_norm,
                    }),
                ));
            }
            DpuOp::Elementwise {
                op,
                broadcast,
                a_ch_offset,
                b_ch_offset,
                ..
            } => {
                let s0_id = node.inputs[0].0;
                let s1_id = node.inputs[1].0;
                let out_id = node.outputs[0].0;
                let s0 = &eng.surfaces[s0_id];
                let s1 = &eng.surfaces[s1_id];
                let (sc0, zp0) = tensor_scale_zp(&s0.quant);
                let (sc1, zp1) = tensor_scale_zp(&s1.quant);
                let s0_const = matches!(s0.domain, crate::ir::engine::MemoryDomain::DdrWeight);
                let s1_const = matches!(s1.domain, crate::ir::engine::MemoryDomain::DdrWeight);

                let (a_id, b_id, b_scale, b_zp, b_const, a_off, b_off) = if *op == EwOpKind::Sub {
                    // Sub(A, B) is non-commutative: preserve A and B order.
                    (s0_id, s1_id, sc1, zp1, s1_const, *a_ch_offset, *b_ch_offset)
                } else if s1_const {
                    (s0_id, s1_id, sc1, zp1, true, *a_ch_offset, *b_ch_offset)
                } else if s0_const {
                    (s1_id, s0_id, sc0, zp0, true, *b_ch_offset, *a_ch_offset)
                } else if *broadcast == EwBroadcast::PerChannel {
                    if s0.dims_nhwc[1] * s0.dims_nhwc[2] >= s1.dims_nhwc[1] * s1.dims_nhwc[2] {
                        (s0_id, s1_id, sc1, zp1, false, *a_ch_offset, *b_ch_offset)
                    } else {
                        (s1_id, s0_id, sc0, zp0, false, *b_ch_offset, *a_ch_offset)
                    }
                } else if *broadcast == EwBroadcast::PerChannelByPixel {
                    if s0.dims_nhwc[3] >= s1.dims_nhwc[3] {
                        (s0_id, s1_id, sc1, zp1, false, *a_ch_offset, *b_ch_offset)
                    } else {
                        (s1_id, s0_id, sc0, zp0, false, *b_ch_offset, *a_ch_offset)
                    }
                } else if *op == EwOpKind::Mul {
                    (s0_id, s1_id, sc1, zp1, false, *a_ch_offset, *b_ch_offset)
                } else if sc0 > sc1 {
                    (s1_id, s0_id, sc0, zp0, false, *b_ch_offset, *a_ch_offset)
                } else {
                    (s0_id, s1_id, sc1, zp1, false, *a_ch_offset, *b_ch_offset)
                };
                let io = surface_io_meta(eng, a_id, out_id);
                return Ok(ScheduledOp::new(
                    io,
                    ScheduledOpKind::Elementwise(EwDesc {
                        op: *op,
                        input_b_index: b_id,
                        b_scale,
                        b_zp,
                        broadcast: *broadcast,
                        a_ch_offset: a_off,
                        b_ch_offset: b_off,
                        input_b_is_const: b_const,
                        aliased: false,
                    }),
                ));
            }
        }
    }

    if let Some(ppu) = &node.ppu {
        let io = surface_io_meta(eng, node.inputs[0].0, node.outputs[0].0);
        let pool_kh = ppu.kernel[0];
        let pool_kw = ppu.kernel[1];
        let pool_sy = ppu.stride[0];
        let pool_sx = ppu.stride[1];
        let [pad_t, pad_l, pad_b, pad_r] = ppu.pads;
        return Ok(ScheduledOp::new(
            io,
            ScheduledOpKind::MaxPool(PoolDesc {
                kw: pool_kw,
                kh: pool_kh,
                stride_y: pool_sy,
                stride_x: pool_sx,
                pad_top: pad_t,
                pad_bottom: pad_b,
                pad_left: pad_l,
                pad_right: pad_r,
                pad_val: 0x7ff80,
            }),
        ));
    }

    bail!("Unsupported EngineNode '{}' during schedule lowering", node.name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tight_rgb_conv_requires_nhwc_input_layout() {
        let mut io = TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_width: 32,
            input_height: 48,
            input_channels: 3,
            output_width: 16,
            output_height: 24,
            output_channels: 13,
            input_dtype: DType::Int8,
            output_dtype: DType::Int8,
            input_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            input_signed: true,
            output_signed: true,
            input_scale: 1.0,
            input_zp: 0,
            output_scale: 1.0,
            output_zp: 0,
        };
        let conv3x3 = ConvDesc {
            is_deconv: false,
            depthwise: false,
            pads: [1, 1, 1, 1],
            act: ActKind::None,
            weights_width: 3,
            weights_height: 3,
            stride_y: 2,
            stride_x: 2,
            weights_scale: 1.0,
            bn_offset: 0,
            lut_id: None,
            ew_add: None,
            in_ch_offset: 0,
            in_byte_offset: 0,
            dynamic_weight: None,
            wrb_out: None,
            wrb_in: None,
            input_norm: None,
        };
        let conv4x4 = ConvDesc {
            weights_width: 4,
            weights_height: 4,
            stride_x: 4,
            stride_y: 4,
            ..conv3x3
        };
        let conv3x3 = ConvDesc {
            is_deconv: false,
            depthwise: false,
            pads: [1, 1, 1, 1],
            act: ActKind::None,
            weights_width: 3,
            weights_height: 3,
            stride_y: 2,
            stride_x: 2,
            weights_scale: 1.0,
            bn_offset: 0,
            lut_id: None,
            ew_add: None,
            in_ch_offset: 0,
            in_byte_offset: 0,
            dynamic_weight: None,
            wrb_out: None,
            wrb_in: None,
            input_norm: None,
        };

        // Internal 3-channel NC1HWC2 tensors must NOT be treated as tight NHWC RGB first-conv.
        assert!(!is_fc_3x3_rgb(&io, &conv3x3));
        assert!(!is_fc_4x4_rgb(&io, &conv4x4));
        assert!(!is_tight_rgb_conv(&io, &conv3x3));

        // Graph-input 3-channel NHWC tensors still qualify.
        io.input_layout = SurfaceLayout::Nhwc;
        assert!(is_fc_3x3_rgb(&io, &conv3x3));
        assert!(is_fc_4x4_rgb(&io, &conv4x4));
        assert!(is_tight_rgb_conv(&io, &conv3x3));
    }

    #[test]
    fn cna_input_norm_requires_all_in0_consumers_to_be_eligible_convs() {
        use crate::ir::engine::{
            CnaCoreDesc, EngineNode, EngineNodeId, MemoryDomain, PpuDesc, SurfaceId, SurfaceTensor,
            TilePlan, WeightLayout,
        };
        use crate::ir::graph::QuantParam;

        let make_surf = |id: usize, dims_nhwc: [u32; 4], dtype: DType| SurfaceTensor {
            id: SurfaceId(id),
            name: format!("s{id}"),
            dims_nhwc,
            dtype,
            layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            domain: MemoryDomain::DdrScratch,
            quant: QuantParam::PerTensor { scale: 0.02, zp: 0 },
            byte_size: 16 * dims_nhwc[1] * dims_nhwc[2],
            line_stride: dims_nhwc[2] * 16,
            surf_stride: dims_nhwc[1] * dims_nhwc[2] * 16,
            ch_offset: 0,
            parent: None,
            live_range: (0, 1),
            offset: 0,
        };
        let make_conv = |id: usize, in_s: SurfaceId, out_s: SurfaceId, ew_add: Option<SurfaceId>| {
            EngineNode {
                id: EngineNodeId(id),
                name: format!("conv_{id}"),
                cna_core: Some(CnaCoreDesc {
                    weight_surface: SurfaceId(1),
                    bias_surface: SurfaceId(1),
                    weight_layout: WeightLayout::CbufStandard,
                    stride: [1, 1],
                    pads: [1, 1, 1, 1],
                    depthwise: false,
                    is_deconv: false,
                    pointwise: false,
                    in_ch_offset: 0,
                    in_byte_offset: 0,
                    in_view_override: None,
                    dynamic_weight: None,
                }),
                dpu: Some(DpuOp::ConvPost {
                    act: ActKind::None,
                    lut_id: None,
                    ew_add,
                    lut_x_range: None,
                    lut_y_range: None,
                }),
                ppu: None,
                inputs: vec![in_s],
                outputs: vec![out_s],
                tile_plan: TilePlan::Full,
            }
        };

        let mut eng = EngineGraph::default();
        eng.input_norm = Some(([123.675, 116.28, 103.53], [58.395, 57.12, 57.375]));
        eng.surfaces.push(make_surf(0, [1, 16, 16, 3], DType::Int8));
        eng.surfaces.push(make_surf(1, [16, 3, 3, 3], DType::Int8));
        eng.surfaces.push(make_surf(2, [1, 16, 16, 16], DType::Int8));
        eng.surfaces.push(make_surf(3, [1, 8, 8, 3], DType::Int8));
        eng.inputs.push(SurfaceId(0));
        eng.outputs.push(SurfaceId(2));

        // 1. Single eligible Conv consumer -> allowed
        eng.nodes.push(make_conv(0, SurfaceId(0), SurfaceId(2), None));
        assert!(can_fold_cna_input_norm(&eng));

        // 2. Two eligible Conv consumers -> allowed
        eng.nodes.push(make_conv(1, SurfaceId(0), SurfaceId(3), None));
        assert!(can_fold_cna_input_norm(&eng));

        // 3. Adding a PPU MaxPool consumer on IN[0] -> must disable CNA_CVT folding
        eng.nodes[1] = EngineNode {
            id: EngineNodeId(1),
            name: "in_maxpool".into(),
            cna_core: None,
            dpu: None,
            ppu: Some(PpuDesc {
                kernel: [2, 2],
                stride: [2, 2],
                pads: [0, 0, 0, 0],
                flying_from_dpu: false,
            }),
            inputs: vec![SurfaceId(0)],
            outputs: vec![SurfaceId(3)],
            tile_plan: TilePlan::Full,
        };
        assert!(!can_fold_cna_input_norm(&eng));

        // 4. Adding a DPU Concat consumer on IN[0] -> must disable CNA_CVT folding
        eng.nodes[1] = EngineNode {
            id: EngineNodeId(1),
            name: "in_concat".into(),
            cna_core: None,
            dpu: Some(DpuOp::Concat),
            ppu: None,
            inputs: vec![SurfaceId(2), SurfaceId(0)],
            outputs: vec![SurfaceId(3)],
            tile_plan: TilePlan::Full,
        };
        assert!(!can_fold_cna_input_norm(&eng));

        // 5. Fused residual ew_add reading IN[0] -> must disable CNA_CVT folding
        eng.nodes.pop();
        eng.nodes[0] = make_conv(0, SurfaceId(0), SurfaceId(2), Some(SurfaceId(0)));
        assert!(!can_fold_cna_input_norm(&eng));

        // 6. IN[0] also a graph output -> must disable CNA_CVT folding
        eng.nodes[0] = make_conv(0, SurfaceId(0), SurfaceId(2), None);
        eng.outputs.push(SurfaceId(0));
        assert!(!can_fold_cna_input_norm(&eng));
    }
}
