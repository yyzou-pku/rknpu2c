#![allow(dead_code)]
//! Level 1 IR: Hardware-agnostic logical computation graph with arena-indexed use-def chains.

use anyhow::{bail, Result};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    Int8,
    UInt8,
    Int16,
    Int32,
    Fp16,
    Fp32,
}

impl DType {
    pub fn byte_width(self) -> usize {
        match self {
            DType::Int8 | DType::UInt8 => 1,
            DType::Int16 | DType::Fp16 => 2,
            DType::Int32 | DType::Fp32 => 4,
        }
    }

    pub fn is_signed(self) -> bool {
        !matches!(self, DType::UInt8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ValueRange {
    pub min: f32,
    pub max: f32,
}

impl ValueRange {
    #[inline]
    pub const fn new(min: f32, max: f32) -> Self {
        Self { min, max }
    }

    #[inline]
    pub fn abs_max(self) -> f32 {
        self.min.abs().max(self.max.abs())
    }

    #[inline]
    pub fn span(self) -> f32 {
        (self.max - self.min).max(0.0)
    }

    #[inline]
    pub fn may_overflow_fp16(self) -> bool {
        self.abs_max() > 65_504.0
    }
}

/// First-class quantization metadata attached to a `GraphTensor`:
/// - `calib_range`: calibrated (potentially tail-clipped) activation value range
/// - `observed_range`: exact observed FP32 min/max (used for overflow & outlier detection)
/// - `symmetric`: hardware requires zero-point == 0 (e.g. dynamic MatMul / Einsum inputs)
/// - `locked`: quantization parameters are pinned (e.g. graph I/O, QAT, sparse Sigmoid [0, 1])
#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct QuantMeta {
    pub calib_range: Option<ValueRange>,
    pub observed_range: Option<ValueRange>,
    pub symmetric: bool,
    pub locked: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum QuantParam {
    None,
    PerTensor {
        scale: f32,
        zp: i32,
    },
    PerChannel {
        axis: usize,
        scales: Vec<f32>,
        zps: Vec<i32>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    Input,
    Output,
    Intermediate,
    Constant,
    PersistentState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActKind {
    None,
    Relu,
    Silu,
    Gelu,
    /// Parameterized HardSigmoid: clamp(alpha * x + beta, 0, 1).
    /// Stored as f32::to_bits() so ActKind remains Copy + Eq + Hash.
    HardSigmoid { alpha_bits: u32, beta_bits: u32 },
    HardSwish,
    Sigmoid,
    /// Clamped activation: clamp(x, min, max) (e.g. ReLU6 = Clip(0, 6)).
    Clip { min_bits: u32, max_bits: u32 },
    /// LeakyReLU: x if x >= 0 else alpha * x.
    LeakyRelu { alpha_bits: u32 },
    /// Exponential for Softmax: exp(min(x, 0)) over [-12, 0] -> [0, 1].
    Exp,
    /// Reciprocal for Softmax normalization: 1 / max(x * factor, 1) over [0, x_max] -> [0, 1].
    Recip { x_max_bits: u32, factor_bits: u32 },
    /// Inverse square root for LayerNorm: 1 / sqrt(max(x, 0) + eps) over [0, x_max] -> [0, y_max].
    Rsqrt { x_max_bits: u32, y_max_bits: u32, eps_bits: u32 },
    /// High-range square excess `max(x^2 - thresh, 0)` LUT for split-range LayerNorm variance.
    SquareExcess { x_max_bits: u32, thresh_bits: u32, y_max_bits: u32 },
    /// Hyperbolic tangent over [-5, 5] -> [-1, 1].
    Tanh,
    /// General positive reciprocal: min(1 / max(x, 1/y_max), y_max) over [0, x_max] -> [0, y_max].
    Inv { x_max_bits: u32, y_max_bits: u32 },
    /// Square root: sqrt(max(x, 0)) over [0, x_max] -> [0, y_max].
    Sqrt { x_max_bits: u32, y_max_bits: u32 },
    /// Natural logarithm: ln(max(x, 1e-4)) clamped to [-y_max, +y_max] over [0, x_max].
    Log { x_max_bits: u32, y_max_bits: u32 },
}

fn erf_approx(x: f64) -> f64 {
    // Abramowitz & Stegun 7.1.26 (max error < 1.5e-7)
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-ax * ax).exp();
    sign * y
}

impl ActKind {
    #[inline]
    pub fn hard_sigmoid(alpha: f32, beta: f32) -> Self {
        Self::HardSigmoid {
            alpha_bits: alpha.to_bits(),
            beta_bits: beta.to_bits(),
        }
    }

    #[inline]
    pub fn clip(min: f32, max: f32) -> Self {
        Self::Clip {
            min_bits: min.to_bits(),
            max_bits: max.to_bits(),
        }
    }

    #[inline]
    pub fn leaky_relu(alpha: f32) -> Self {
        Self::LeakyRelu {
            alpha_bits: alpha.to_bits(),
        }
    }

    #[inline]
    pub fn recip(x_max: f32, factor: f32) -> Self {
        Self::Recip {
            x_max_bits: x_max.to_bits(),
            factor_bits: factor.to_bits(),
        }
    }

    #[inline]
    pub fn rsqrt(x_max: f32, y_max: f32, eps: f32) -> Self {
        Self::Rsqrt {
            x_max_bits: x_max.to_bits(),
            y_max_bits: y_max.to_bits(),
            eps_bits: eps.to_bits(),
        }
    }

    #[inline]
    pub fn square_excess(x_max: f32, thresh: f32, y_max: f32) -> Self {
        Self::SquareExcess {
            x_max_bits: x_max.to_bits(),
            thresh_bits: thresh.to_bits(),
            y_max_bits: y_max.to_bits(),
        }
    }

    #[inline]
    pub fn inv(x_max: f32, y_max: f32) -> Self {
        Self::Inv {
            x_max_bits: x_max.to_bits(),
            y_max_bits: y_max.to_bits(),
        }
    }

    #[inline]
    pub fn sqrt(x_max: f32, y_max: f32) -> Self {
        Self::Sqrt {
            x_max_bits: x_max.to_bits(),
            y_max_bits: y_max.to_bits(),
        }
    }

    #[inline]
    pub fn log(x_max: f32, y_max: f32) -> Self {
        Self::Log {
            x_max_bits: x_max.to_bits(),
            y_max_bits: y_max.to_bits(),
        }
    }

    pub fn eval(self, x: f64) -> f64 {
        match self {
            ActKind::Silu => x / (1.0 + (-x).exp()),
            ActKind::Gelu => 0.5 * x * (1.0 + erf_approx(x / std::f64::consts::SQRT_2)),
            ActKind::HardSigmoid { alpha_bits, beta_bits } => {
                let a = f32::from_bits(alpha_bits) as f64;
                let b = f32::from_bits(beta_bits) as f64;
                (a * x + b).clamp(0.0, 1.0)
            }
            ActKind::HardSwish => x * (x / 6.0 + 0.5).clamp(0.0, 1.0),
            ActKind::Sigmoid => 1.0 / (1.0 + (-x).exp()),
            ActKind::Clip { min_bits, max_bits } => {
                let lo = f32::from_bits(min_bits) as f64;
                let hi = f32::from_bits(max_bits) as f64;
                x.clamp(lo, hi)
            }
            ActKind::LeakyRelu { alpha_bits } => {
                let a = f32::from_bits(alpha_bits) as f64;
                if x >= 0.0 { x } else { a * x }
            }
            ActKind::Exp => {
                if x >= 0.0 {
                    1.0
                } else {
                    x.exp()
                }
            }
            ActKind::Recip {
                x_max_bits: _,
                factor_bits,
            } => {
                let f = f32::from_bits(factor_bits) as f64;
                1.0 / (x * f).max(1.0)
            }
            ActKind::Rsqrt {
                y_max_bits,
                eps_bits,
                ..
            } => {
                let ym = f32::from_bits(y_max_bits) as f64;
                let eps = (f32::from_bits(eps_bits) as f64).max(1e-12);
                (1.0 / (x.max(0.0) + eps).sqrt()).min(ym)
            }
            ActKind::SquareExcess {
                thresh_bits,
                y_max_bits,
                ..
            } => {
                let th = f32::from_bits(thresh_bits) as f64;
                let ym = f32::from_bits(y_max_bits) as f64;
                (x * x - th).max(0.0).min(ym)
            }
            ActKind::Tanh => x.tanh(),
            ActKind::Inv { y_max_bits, .. } => {
                let ym = (f32::from_bits(y_max_bits) as f64).max(1e-6);
                (1.0 / x.max(1.0 / ym)).min(ym)
            }
            ActKind::Sqrt { y_max_bits, .. } => {
                let ym = (f32::from_bits(y_max_bits) as f64).max(1e-6);
                x.max(0.0).sqrt().min(ym)
            }
            ActKind::Log { y_max_bits, .. } => {
                let ym = (f32::from_bits(y_max_bits) as f64).max(1e-6);
                x.max(1e-4).ln().clamp(-ym, ym)
            }
            ActKind::Relu => x.max(0.0),
            ActKind::None => x,
        }
    }

    /// Returns `(x_max, y_max, slope_pos, slope_neg)` for activations lowered to DPU EW LUT.
    /// `slope_pos` / `slope_neg` are asymptotic real-valued slopes f'(+x_max) / f'(-x_max).
    pub fn lut_domain(self) -> Option<(f64, f64, f64, f64)> {
        match self {
            ActKind::Silu => Some((5.80, self.eval(5.80), 1.0, 0.0)),
            ActKind::Gelu => Some((3.50, self.eval(3.50), 1.0, 0.0)),
            ActKind::HardSigmoid { alpha_bits, beta_bits } => {
                let a = (f32::from_bits(alpha_bits) as f64).abs().max(1e-6);
                let b = f32::from_bits(beta_bits) as f64;
                let x_hi = ((1.0 - b) / a).abs();
                let x_lo = (b / a).abs();
                let x_max = x_hi.max(x_lo).clamp(1.0, 5.80);
                Some((x_max, 1.0, 0.0, 0.0))
            }
            ActKind::HardSwish => Some((3.50, self.eval(3.50), 1.0, 0.0)),
            ActKind::Sigmoid => Some((12.00, 1.0, 0.0, 0.0)),
            ActKind::Clip { min_bits, max_bits } => {
                let lo = f32::from_bits(min_bits) as f64;
                let hi = f32::from_bits(max_bits) as f64;
                let bound = lo.abs().max(hi.abs()).max(1.0);
                Some((bound, bound, 0.0, 0.0))
            }
            ActKind::LeakyRelu { alpha_bits } => {
                let a = f32::from_bits(alpha_bits) as f64;
                Some((8.0, 8.0, 1.0, a))
            }
            ActKind::Exp => Some((12.0, 1.0, 0.0, 0.0)),
            ActKind::Recip { x_max_bits, .. } => {
                let xm = (f32::from_bits(x_max_bits) as f64).max(1.0);
                Some((xm, 1.0, 0.0, 0.0))
            }
            ActKind::Rsqrt {
                x_max_bits,
                y_max_bits,
                ..
            } => {
                let xm = (f32::from_bits(x_max_bits) as f64).max(1e-6);
                let ym = (f32::from_bits(y_max_bits) as f64).max(1e-6);
                Some((xm, ym, 0.0, 0.0))
            }
            ActKind::SquareExcess {
                x_max_bits,
                y_max_bits,
                ..
            } => {
                let xm = (f32::from_bits(x_max_bits) as f64).max(1e-6);
                let ym = (f32::from_bits(y_max_bits) as f64).max(1e-6);
                Some((xm, ym, 0.0, 0.0))
            }
            ActKind::Tanh => Some((5.0, 1.0, 0.0, 0.0)),
            ActKind::Inv {
                x_max_bits,
                y_max_bits,
            }
            | ActKind::Sqrt {
                x_max_bits,
                y_max_bits,
            }
            | ActKind::Log {
                x_max_bits,
                y_max_bits,
            } => {
                let xm = (f32::from_bits(x_max_bits) as f64).max(1e-6);
                let ym = (f32::from_bits(y_max_bits) as f64).max(1e-6);
                Some((xm, ym, 0.0, 0.0))
            }
            ActKind::None | ActKind::Relu => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GraphTensor {
    pub id: TensorId,
    pub name: String,
    /// Logical NCHW shape (or [M, K] for 2D, [C] for 1D bias).
    pub shape: Vec<usize>,
    pub dtype: DType,
    pub quant: QuantParam,
    pub qmeta: QuantMeta,
    pub role: TensorRole,
    pub const_data: Option<Vec<u8>>,
    pub producer: Option<NodeId>,
    pub users: Vec<NodeId>,
}

impl GraphTensor {
    /// Returns the calibrated range if available, otherwise derives `[qmin, qmax]` from `PerTensor`.
    pub fn effective_range(&self) -> Option<ValueRange> {
        if let Some(r) = self.qmeta.calib_range {
            return Some(r);
        }
        match self.quant {
            QuantParam::PerTensor { scale, zp } => {
                let (qmin, qmax) = match self.dtype {
                    DType::Int8 => (-128.0f32, 127.0f32),
                    DType::UInt8 => (0.0f32, 255.0f32),
                    DType::Int16 => (-32768.0f32, 32767.0f32),
                    _ => return None,
                };
                Some(ValueRange::new(
                    (qmin - zp as f32) * scale,
                    (qmax - zp as f32) * scale,
                ))
            }
            _ => None,
        }
    }

    pub fn may_overflow_fp16(&self) -> bool {
        self.qmeta
            .observed_range
            .or(self.qmeta.calib_range)
            .map_or(false, ValueRange::may_overflow_fp16)
    }
}

#[derive(Debug, Clone)]
pub enum GraphOp {
    Conv {
        stride: [u32; 2],
        pads: [u32; 4],
        group: u32,
        dilation: [u32; 2],
        act: ActKind,
    },
    Gemm {
        trans_b: bool,
    },
    Add,
    Sub,
    Mul,
    Div,
    Max {
        a_ch_offset: u32,
        b_ch_offset: u32,
    },
    Sigmoid,
    Relu,
    Gelu,
    HardSwish,
    Tanh,
    UnaryAct {
        act: ActKind,
    },
    HardSigmoid {
        alpha: f32,
        beta: f32,
    },
    Clip {
        min: f32,
        max: f32,
    },
    LeakyRelu {
        alpha: f32,
    },
    Split {
        axis: i32,
        splits: Vec<usize>,
    },
    ReduceSum {
        axis: i32,
    },
    ReduceMean {
        axis: i32,
    },
    ReduceMax {
        axis: i32,
    },
    /// Channel-axis LayerNorm: inputs = [x, gamma_const, beta_const], output = [y].
    /// Optional `var_max` carries the calibrated upper bound of `var = mean((x - mean)^2)` from the
    /// decomposed ONNX `ReduceMean(xc^2)` QDQ node so `var` INT8 quantization and `Rsqrt` LUT stay tight.
    LayerNorm {
        eps: f32,
        var_max: Option<f32>,
    },
    ConvTranspose {
        stride: [u32; 2],
        pads: [u32; 4],
        group: u32,
        dilation: [u32; 2],
        act: ActKind,
    },
    AvgPool {
        kernel: [u32; 2],
        stride: [u32; 2],
        pads: [u32; 4],
    },
    MaxPool {
        kernel: [u32; 2],
        stride: [u32; 2],
        pads: [u32; 4],
    },
    GlobalAvgPool,
    Concat {
        axis: i32,
    },
    ResizeNearest {
        scale_h: u32,
        scale_w: u32,
    },
    Cast {
        to: DType,
    },
    /// Softmax along normalized axis (channel axis=1 or spatial axis=2/3).
    Softmax {
        axis: i32,
    },
    /// General tensor permutation (lowered to 4x4 block transpose + DPU AtomTranspose).
    Transpose {
        perm: Vec<usize>,
    },
    /// Activation x Activation (or static weight) matrix multiplication.
    /// When `trans_a` is true, computes `A^T @ B` where `A` is `[1, K, M]` and `B` is `[1, K, N]`.
    MatMul {
        trans_a: bool,
        trans_b: bool,
        scale_mul: f32,
    },
    /// 16-channel chunk of dynamic 1x1 pointwise Conv (`X` in `[1, K, H, W]`, `W` in `[1, K, M_h, M_w]`),
    /// where `W`'s surface `wt_ch_offset/16` in Scratch arena is consumed directly as CNA weights.
    DynamicConv1x1 {
        in_ch_offset: u32,
        wt_ch_offset: u32,
        oc: usize,
        scale_mul: f32,
    },
    /// 16-channel 4x4 stride-4 block transpose Conv reading surface(s) starting at `in_byte_offset`
    /// as `[1, 16, in_h_rows, 4]`.
    BlockTranspose4x4 {
        in_byte_offset: u32,
        b_blocks: u32,
        in_h_rows: u32,
    },
    /// DPU hardware atom-level transpose: swaps `[s_in surfaces, p_in pixels, 16]` -> `[p_in surfaces, s_in pixels, 16]`,
    /// writing each input branch `k` at pixel offset `dst_pix_offs[k]` within `dst_surf_atoms` per surface.
    /// Optional `src_surf_atoms` / `src_pix_offs` (empty => defaults to `p_in` / `0`) allow slicing
    /// a sub-block from a batched `BlockTranspose4x4` output.
    AtomTranspose {
        s_in: Vec<u32>,
        p_in: u32,
        dst_surf_atoms: u32,
        dst_pix_offs: Vec<u32>,
        src_surf_atoms: Vec<u32>,
        src_pix_offs: Vec<u32>,
    },
    /// PPU 1x1 2D spatial window crop from `[1, C, H, W]` -> `[1, C, h, w]` at `(y0, x0)`.
    SpatialCrop2D {
        y0: u32,
        x0: u32,
        h: u32,
        w: u32,
    },
    /// PPU 1x1 2D spatial window scatter from `grid_h * grid_w` tiles `[1, C, tile_h, tile_w]`
    /// into `[1, C, grid_h * tile_h, grid_w * tile_w]`.
    SpatialScatter2D {
        grid_h: u32,
        grid_w: u32,
        tile_h: u32,
        tile_w: u32,
    },
    /// DPU spatial slice along flattened H*W atoms: extracts `len` contiguous atoms starting at
    /// `start` from each 16-channel NC1HWC2 surface (`[1, C, 1, W_in]` -> `[1, C, 1, len]`).
    SpatialSlice {
        start: u32,
        len: u32,
    },
}

#[derive(Debug, Clone)]
pub struct GraphNode {
    pub id: NodeId,
    pub name: String,
    pub op: GraphOp,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub dead: bool,
}

#[derive(Debug, Default, Clone)]
pub struct Graph {
    pub tensors: Vec<GraphTensor>,
    pub nodes: Vec<GraphNode>,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
}

impl Graph {
    pub fn add_tensor(
        &mut self,
        name: String,
        shape: Vec<usize>,
        dtype: DType,
        quant: QuantParam,
        role: TensorRole,
        const_data: Option<Vec<u8>>,
    ) -> TensorId {
        let id = TensorId(self.tensors.len());
        self.tensors.push(GraphTensor {
            id,
            name,
            shape,
            dtype,
            quant,
            qmeta: QuantMeta::default(),
            role,
            const_data,
            producer: None,
            users: Vec::new(),
        });
        id
    }

    pub fn add_node(
        &mut self,
        name: String,
        op: GraphOp,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
    ) -> NodeId {
        let id = NodeId(self.nodes.len());
        for &inp in &inputs {
            self.tensors[inp.0].users.push(id);
        }
        for &out in &outputs {
            self.tensors[out.0].producer = Some(id);
        }
        self.nodes.push(GraphNode {
            id,
            name,
            op,
            inputs,
            outputs,
            dead: false,
        });
        id
    }

    pub fn rebuild_use_def(&mut self) {
        for t in &mut self.tensors {
            t.producer = None;
            t.users.clear();
        }
        for n in &self.nodes {
            if n.dead {
                continue;
            }
            for &inp in &n.inputs {
                self.tensors[inp.0].users.push(n.id);
            }
            for &out in &n.outputs {
                self.tensors[out.0].producer = Some(n.id);
            }
        }
    }

    // -----------------------------------------------------------------------
    // MLIR-style accessors, use-def queries, walkers, and rewrite primitives
    // -----------------------------------------------------------------------

    #[inline]
    pub fn node(&self, id: NodeId) -> &GraphNode {
        &self.nodes[id.0]
    }

    #[inline]
    pub fn node_mut(&mut self, id: NodeId) -> &mut GraphNode {
        &mut self.nodes[id.0]
    }

    #[inline]
    pub fn tensor(&self, id: TensorId) -> &GraphTensor {
        &self.tensors[id.0]
    }

    #[inline]
    pub fn tensor_mut(&mut self, id: TensorId) -> &mut GraphTensor {
        &mut self.tensors[id.0]
    }

    /// MLIR `Value::getDefiningOp`: returns the live producing node, if any.
    #[inline]
    pub fn defining_op(&self, tid: TensorId) -> Option<NodeId> {
        self.tensors[tid.0].producer.filter(|&nid| !self.nodes[nid.0].dead)
    }

    /// MLIR `Value::getUsers`: iterates over all live nodes consuming `tid`.
    pub fn users(&self, tid: TensorId) -> impl Iterator<Item = NodeId> + '_ {
        self.tensors[tid.0]
            .users
            .iter()
            .copied()
            .filter(|&nid| !self.nodes[nid.0].dead)
    }

    pub fn user_count(&self, tid: TensorId) -> usize {
        self.users(tid).count()
    }

    /// MLIR `Value::hasOneUse`: true iff `tid` has exactly one live user.
    pub fn has_one_use(&self, tid: TensorId) -> bool {
        self.single_user(tid).is_some()
    }

    /// Returns `Some(uid)` iff `tid` has exactly one live user.
    pub fn single_user(&self, tid: TensorId) -> Option<NodeId> {
        let mut it = self.users(tid);
        let first = it.next()?;
        if it.next().is_some() { None } else { Some(first) }
    }

    /// Iterates over all live nodes in program order.
    pub fn live_nodes(&self) -> impl Iterator<Item = &GraphNode> {
        self.nodes.iter().filter(|n| !n.dead)
    }

    /// Snapshot of live `NodeId`s in program order (safe to iterate while mutating `Graph`).
    pub fn live_node_ids(&self) -> Vec<NodeId> {
        self.nodes.iter().filter(|n| !n.dead).map(|n| n.id).collect()
    }

    /// MLIR `Operation::walk`: visits every live `(NodeId, &GraphNode)` in program order.
    pub fn walk<F: FnMut(NodeId, &GraphNode)>(&self, mut f: F) {
        for n in &self.nodes {
            if !n.dead {
                f(n.id, n);
            }
        }
    }

    /// Visits every live `(NodeId, &GraphOp)` in program order.
    pub fn walk_ops<F: FnMut(NodeId, &GraphOp)>(&self, mut f: F) {
        for n in &self.nodes {
            if !n.dead {
                f(n.id, &n.op);
            }
        }
    }

    /// MLIR `Value::replaceAllUsesWith` (RAUW): rewrites every live consumer of `old`
    /// (and graph outputs) to reference `new`, keeping use-def lists up to date.
    pub fn replace_all_uses_with(&mut self, old: TensorId, new: TensorId) {
        if old == new {
            return;
        }
        let old_users = std::mem::take(&mut self.tensors[old.0].users);
        for uid in old_users {
            if self.nodes[uid.0].dead {
                continue;
            }
            let mut replaced = false;
            for inp in &mut self.nodes[uid.0].inputs {
                if *inp == old {
                    *inp = new;
                    replaced = true;
                }
            }
            if replaced {
                self.tensors[new.0].users.push(uid);
            }
        }
        for out in &mut self.outputs {
            if *out == old {
                *out = new;
            }
        }
    }

    /// Redirects `node.outputs[out_idx]` to `new_tid` and updates tensor producer links.
    pub fn replace_op_output(&mut self, id: NodeId, out_idx: usize, new_tid: TensorId) {
        let old_tid = self.nodes[id.0].outputs[out_idx];
        if self.tensors[old_tid.0].producer == Some(id) {
            self.tensors[old_tid.0].producer = None;
        }
        self.nodes[id.0].outputs[out_idx] = new_tid;
        self.tensors[new_tid.0].producer = Some(id);
    }

    /// MLIR `Rewriter::eraseOp`: marks `id` dead and detaches its producer/user edges.
    pub fn erase_node(&mut self, id: NodeId) {
        if self.nodes[id.0].dead {
            return;
        }
        self.nodes[id.0].dead = true;
        let inputs = self.nodes[id.0].inputs.clone();
        let outputs = self.nodes[id.0].outputs.clone();
        for inp in inputs {
            self.tensors[inp.0].users.retain(|&u| u != id);
        }
        for out in outputs {
            if self.tensors[out.0].producer == Some(id) {
                self.tensors[out.0].producer = None;
            }
        }
    }

    pub fn verify(&self) -> Result<()> {
        if self.inputs.is_empty() {
            bail!("Graph has no inputs");
        }
        if self.outputs.is_empty() {
            bail!("Graph has no outputs");
        }
        for n in &self.nodes {
            if n.dead {
                continue;
            }
            for &tid in &n.inputs {
                if tid.0 >= self.tensors.len() {
                    bail!("Node {} references out-of-range input TensorId({})", n.name, tid.0);
                }
            }
            for &tid in &n.outputs {
                if tid.0 >= self.tensors.len() {
                    bail!("Node {} references out-of-range output TensorId({})", n.name, tid.0);
                }
            }
        }
        Ok(())
    }

    pub fn dump(&self) -> String {
        let mut s = String::new();
        let _ = writeln!(
            s,
            "=== Graph IR (tensors={}, live_nodes={}) ===",
            self.tensors.len(),
            self.nodes.iter().filter(|n| !n.dead).count()
        );
        for &inp in &self.inputs {
            let t = &self.tensors[inp.0];
            let _ = writeln!(s, "  input  %{} ({}) {:?} {:?}", t.id.0, t.name, t.dtype, t.shape);
        }
        for n in &self.nodes {
            if n.dead {
                continue;
            }
            let ins: Vec<String> = n.inputs.iter().map(|i| format!("%{}", i.0)).collect();
            let outs: Vec<String> = n
                .outputs
                .iter()
                .map(|o| {
                    let t = &self.tensors[o.0];
                    format!("%{}:{:?}{:?}", o.0, t.dtype, t.shape)
                })
                .collect();
            let _ = writeln!(s, "  [n{:03}] {} = {:?}({})", n.id.0, outs.join(", "), n.op, ins.join(", "));
        }
        for &out in &self.outputs {
            let t = &self.tensors[out.0];
            let _ = writeln!(s, "  output %{} ({}) {:?} {:?}", t.id.0, t.name, t.dtype, t.shape);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mlir_style_use_def_and_rauw() {
        let mut g = Graph::default();
        let t0 = g.add_tensor("x".into(), vec![1, 16, 4, 4], DType::Int8, QuantParam::None, TensorRole::Input, None);
        let t1 = g.add_tensor("y1".into(), vec![1, 16, 4, 4], DType::Int8, QuantParam::None, TensorRole::Intermediate, None);
        let t2 = g.add_tensor("y2".into(), vec![1, 16, 4, 4], DType::Int8, QuantParam::None, TensorRole::Output, None);
        g.inputs.push(t0);
        g.outputs.push(t2);

        let n0 = g.add_node("relu0".into(), GraphOp::Relu, vec![t0], vec![t1]);
        let n1 = g.add_node("relu1".into(), GraphOp::Relu, vec![t1], vec![t2]);

        assert_eq!(g.defining_op(t1), Some(n0));
        assert_eq!(g.single_user(t1), Some(n1));
        assert!(g.has_one_use(t1));

        // Erase n0 and RAUW t1 -> t0
        g.replace_all_uses_with(t1, t0);
        g.erase_node(n0);
        assert_eq!(g.defining_op(t1), None);
        assert_eq!(g.node(n1).inputs, vec![t0]);
        assert_eq!(g.single_user(t0), Some(n1));

        let mut visited = Vec::new();
        g.walk(|id, _| visited.push(id));
        assert_eq!(visited, vec![n1]);
    }
}
