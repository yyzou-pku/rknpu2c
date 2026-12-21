// SPDX-License-Identifier: AGPL-3.0-only
//! Level 1 IR: Hardware-agnostic logical computation graph with arena-indexed use-def chains.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::fmt::Write;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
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
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuantMeta {
    pub calib_range: Option<ValueRange>,
    pub observed_range: Option<ValueRange>,
    /// Pre-activation value range for fused `Conv/ConvTranspose + Act` outputs (used by LUT lowering
    /// to derive input table bounds without hardcoding `x_max` inside `ActKind`).
    pub pre_act_range: Option<ValueRange>,
    /// Cumulative FP32 vs QDQ cosine similarity at this tensor (`1.0` = lossless).
    pub cum_cos: Option<f32>,
    /// Isolated per-layer activation quantization cosine similarity (`1.0` = lossless),
    /// populated when sensitivity diagnostics or `--auto-hybrid` is enabled.
    pub self_cos: Option<f32>,
    /// Per-layer FP32 vs QDQ Euclidean distance, populated alongside `self_cos`.
    pub euc_dist: Option<f32>,
    pub symmetric: bool,
    pub locked: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TensorRole {
    Input,
    Output,
    Intermediate,
    Constant,
    PersistentState,
}

/// Coordinate transformation mode for bilinear `Resize` lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResizeCoordMode {
    HalfPixel,
    Asymmetric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActKind {
    None,
    Relu,
    Silu,
    Gelu,
    QuickGelu,
    /// Parameterized HardSigmoid: clamp(alpha * x + beta, 0, 1).
    /// Stored as f32::to_bits() so ActKind remains Copy + Eq + Hash.
    HardSigmoid { alpha_bits: u32, beta_bits: u32 },
    /// Shifted HardSigmoid for algebraic SE-residual fusion `x + x*hs(z) = x*(1 + hs(z))`:
    /// `1.0 + clamp(alpha * x + beta, 0, 1)` in `[1, 2]`.
    HardSigmoidPlusOne { alpha_bits: u32, beta_bits: u32 },
    HardSwish,
    Sigmoid,
    /// Clamped activation: clamp(x, min, max) (e.g. ReLU6 = Clip(0, 6)).
    Clip { min_bits: u32, max_bits: u32 },
    /// LeakyReLU: x if x >= 0 else alpha * x.
    LeakyRelu { alpha_bits: u32 },
    /// Exponential for Softmax: exp(min(x, 0)) over [-12, 0] -> [0, 1].
    Exp,
    /// Reciprocal for Softmax normalization: 1 / max(x * factor, 1).
    /// Input/output LUT bounds are derived from `GraphTensor.qmeta`.
    Recip { factor_bits: u32 },
    /// Inverse square root for LayerNorm: 1 / sqrt(max(x, 0) + eps).
    /// Input/output LUT bounds are derived from `GraphTensor.qmeta`.
    Rsqrt { eps_bits: u32 },
    /// High-range square excess `max(x^2 - thresh, 0)` for split-range LayerNorm variance.
    /// Input/output LUT bounds are derived from `GraphTensor.qmeta`.
    SquareExcess { thresh_bits: u32 },
    /// Hyperbolic tangent over [-5, 5] -> [-1, 1].
    Tanh,
    /// General positive reciprocal: 1 / x (clamped by output tensor range at LUT lowering).
    Inv,
    /// Square root: sqrt(max(x, 0)).
    Sqrt,
    /// Natural logarithm: ln(max(x, 1e-4)).
    Log,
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
    pub fn recip(factor: f32) -> Self {
        Self::Recip {
            factor_bits: factor.to_bits(),
        }
    }

    #[inline]
    pub fn rsqrt(eps: f32) -> Self {
        Self::Rsqrt {
            eps_bits: eps.to_bits(),
        }
    }

    #[inline]
    pub fn square_excess(thresh: f32) -> Self {
        Self::SquareExcess {
            thresh_bits: thresh.to_bits(),
        }
    }

    pub fn eval_clamped(self, x: f64, y_max: f64) -> f64 {
        let ym = y_max.max(1e-6);
        match self {
            ActKind::Silu => x / (1.0 + (-x).exp()),
            ActKind::Gelu => 0.5 * x * (1.0 + erf_approx(x / std::f64::consts::SQRT_2)),
            ActKind::QuickGelu => x / (1.0 + (-1.702 * x).exp()),
            ActKind::HardSigmoid { alpha_bits, beta_bits } => {
                let a = f32::from_bits(alpha_bits) as f64;
                let b = f32::from_bits(beta_bits) as f64;
                (a * x + b).clamp(0.0, 1.0)
            }
            ActKind::HardSigmoidPlusOne { alpha_bits, beta_bits } => {
                let a = f32::from_bits(alpha_bits) as f64;
                let b = f32::from_bits(beta_bits) as f64;
                (a * x + b).clamp(0.0, 1.0) + 1.0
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
            ActKind::Exp => x.exp().min(ym),
            ActKind::Recip { factor_bits } => {
                let f = f32::from_bits(factor_bits) as f64;
                1.0 / (x * f).max(1.0)
            }
            ActKind::Rsqrt { eps_bits } => {
                let eps = (f32::from_bits(eps_bits) as f64).max(1e-12);
                (1.0 / (x.max(0.0) + eps).sqrt()).min(ym)
            }
            ActKind::SquareExcess { thresh_bits } => {
                let th = f32::from_bits(thresh_bits) as f64;
                (x * x - th).max(0.0).min(ym)
            }
            ActKind::Tanh => x.tanh(),
            ActKind::Inv => (1.0 / x.max(1.0 / ym)).min(ym),
            ActKind::Sqrt => x.max(0.0).sqrt().min(ym),
            ActKind::Log => x.max(1e-4).ln().clamp(-ym, ym),
            ActKind::Relu => x.max(0.0),
            ActKind::None => x,
        }
    }

    pub fn eval(self, x: f64) -> f64 {
        self.eval_clamped(x, 1e6)
    }

    /// Returns `(x_max, y_max, slope_pos, slope_neg)` for activations lowered to DPU EW LUT.
    /// Bounded/asymptotic ops (`Silu`/`Gelu`/`Sigmoid`/`Tanh`/`Exp`/...) use canonical domains so
    /// all layers share a single hardware `LutInit`; unbounded math ops (`Recip`/`Rsqrt`/
    /// `SquareExcess`/`Inv`/`Sqrt`/`Log`) derive `(x_max, y_max)` from tensor `ValueRange`s.
    pub fn lut_domain_for(
        self,
        in_range: Option<ValueRange>,
        out_range: Option<ValueRange>,
    ) -> Option<(f64, f64, f64, f64)> {
        let in_abs = in_range.map(|r| r.abs_max() as f64).unwrap_or(1.0).max(1e-6);
        let out_abs = out_range.map(|r| r.abs_max() as f64).unwrap_or(1.0).max(1e-6);
        match self {
            ActKind::Silu => Some((5.80, self.eval(5.80), 1.0, 0.0)),
            ActKind::Gelu => Some((3.50, self.eval(3.50), 1.0, 0.0)),
            ActKind::QuickGelu => Some((3.50, self.eval(3.50), 1.0, 0.0)),
            ActKind::HardSigmoid { alpha_bits, beta_bits } => {
                let a = (f32::from_bits(alpha_bits) as f64).abs().max(1e-6);
                let b = f32::from_bits(beta_bits) as f64;
                let x_hi = ((1.0 - b) / a).abs();
                let x_lo = (b / a).abs();
                let x_max = x_hi.max(x_lo).clamp(1.0, 5.80);
                Some((x_max, 1.0, 0.0, 0.0))
            }
            ActKind::HardSigmoidPlusOne { alpha_bits, beta_bits } => {
                let a = (f32::from_bits(alpha_bits) as f64).abs().max(1e-6);
                let b = f32::from_bits(beta_bits) as f64;
                let x_hi = ((1.0 - b) / a).abs();
                let x_lo = (b / a).abs();
                let x_max = x_hi.max(x_lo).clamp(1.0, 5.80);
                Some((x_max, 2.0, 0.0, 0.0))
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
            ActKind::Exp => {
                let has_pos = in_range.is_some_and(|r| r.max > 1e-6)
                    || out_range.is_some_and(|r| r.max > 1.0 + 1e-4);
                if has_pos {
                    let xm = in_abs.max(1.0);
                    let ym = out_abs.max(xm.exp().min(1e4)).max(1.0);
                    Some((xm, ym, 0.0, 0.0))
                } else {
                    Some((12.0, 1.0, 0.0, 0.0))
                }
            }
            ActKind::Recip { .. } => Some((in_abs.max(1.0), 1.0, 0.0, 0.0)),
            ActKind::Rsqrt { .. } => Some((in_abs, out_abs, 0.0, 0.0)),
            ActKind::SquareExcess { .. } => Some((in_abs, out_abs, 0.0, 0.0)),
            ActKind::Tanh => Some((5.0, 1.0, 0.0, 0.0)),
            ActKind::Inv | ActKind::Sqrt | ActKind::Log => Some((in_abs, out_abs, 0.0, 0.0)),
            ActKind::None | ActKind::Relu => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LogicalLayout {
    /// Standard 4D NCHW (`[N, C, H, W]`) or 1D/2D/3D channel-first (`[1, C, L]`, `[1, C]`).
    Nchw,
    /// Sequence/token channels-last (`[1, L, C]`), common in Transformer / ViT models.
    Nlc,
    /// General N-D logical tensor (prior to `NdTo4dPass` rank canonicalization).
    Nd,
}

impl Default for LogicalLayout {
    fn default() -> Self {
        Self::Nchw
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphTensor {
    pub id: TensorId,
    pub name: String,
    /// Logical shape (arbitrary N-D prior to `NdTo4dPass`, canonical 4D/3D/2D thereafter).
    pub shape: Vec<usize>,
    pub logical_layout: LogicalLayout,
    pub dtype: DType,
    pub quant: QuantParam,
    pub qmeta: QuantMeta,
    pub role: TensorRole,
    pub const_data: Option<Vec<u8>>,
    /// Original unquantized FP32 constant values (weights/biases) preserved for W16A16 FP16 promotion.
    pub fp32_const: Option<Vec<f32>>,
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
            .or_else(|| self.effective_range())
            .map_or(false, ValueRange::may_overflow_fp16)
    }
}

/// Declarative ODS-style macro that generates `enum GraphOp`, its trait/metadata methods
/// (`op_name`, `is_layout_preserving`, `is_elemwise`), and typed `Graph::emit_<op>(...)` builders
/// with compile-time checked input/output arity — with zero proc-macro dependencies.
macro_rules! define_graph_ops {
    (
        $(
            $(#[$meta:meta])*
            $variant:ident $( { $( $field:ident : $fty:ty ),* $(,)? } )?
                => $builder:ident ( $( $in_spec:tt )* ) -> $out_spec:tt
                [ layout_preserving: $lp:expr, elemwise: $ew:expr ]
        ),* $(,)?
    ) => {
        #[derive(Debug, Clone, Serialize, Deserialize)]
        pub enum GraphOp {
            $(
                $(#[$meta])*
                $variant $( { $( $field : $fty ),* } )?,
            )*
        }

        impl GraphOp {
            pub fn op_name(&self) -> &'static str {
                match self {
                    $(
                        Self::$variant { .. } => stringify!($variant),
                    )*
                }
            }

            pub fn is_layout_preserving(&self) -> bool {
                match self {
                    $(
                        Self::$variant { .. } => $lp,
                    )*
                }
            }

            pub fn is_elemwise(&self) -> bool {
                match self {
                    $(
                        Self::$variant { .. } => $ew,
                    )*
                }
            }
        }

        impl Graph {
            $(
                define_graph_ops!(@builder $variant $( { $( $field : $fty ),* } )? => $builder ( $( $in_spec )* ) -> $out_spec);
            )*
        }
    };

    // Single output, fixed inputs: (a, b, ...) -> y
    (@builder $variant:ident $( { $( $field:ident : $fty:ty ),* } )? => $builder:ident ( $( $in_arg:ident ),* ) -> $out_arg:ident) => {
        #[allow(dead_code, clippy::too_many_arguments)]
        pub fn $builder(
            &mut self,
            name: impl Into<String>,
            $( $in_arg: TensorId, )*
            $out_arg: TensorId,
            $( $( $field: $fty, )* )?
        ) -> NodeId {
            self.add_node(
                name.into(),
                GraphOp::$variant $( { $( $field ),* } )?,
                vec![ $( $in_arg ),* ],
                vec![ $out_arg ],
            )
        }
    };

    // Single output, variadic inputs: ([ins]) -> y
    (@builder $variant:ident $( { $( $field:ident : $fty:ty ),* } )? => $builder:ident ( [$in_vec:ident] ) -> $out_arg:ident) => {
        #[allow(dead_code, clippy::too_many_arguments)]
        pub fn $builder(
            &mut self,
            name: impl Into<String>,
            $in_vec: Vec<TensorId>,
            $out_arg: TensorId,
            $( $( $field: $fty, )* )?
        ) -> NodeId {
            self.add_node(
                name.into(),
                GraphOp::$variant $( { $( $field ),* } )?,
                $in_vec,
                vec![ $out_arg ],
            )
        }
    };

    // Variadic outputs, fixed inputs: (x) -> [outs]
    (@builder $variant:ident $( { $( $field:ident : $fty:ty ),* } )? => $builder:ident ( $( $in_arg:ident ),* ) -> [$out_vec:ident]) => {
        #[allow(dead_code, clippy::too_many_arguments)]
        pub fn $builder(
            &mut self,
            name: impl Into<String>,
            $( $in_arg: TensorId, )*
            $out_vec: Vec<TensorId>,
            $( $( $field: $fty, )* )?
        ) -> NodeId {
            self.add_node(
                name.into(),
                GraphOp::$variant $( { $( $field ),* } )?,
                vec![ $( $in_arg ),* ],
                $out_vec,
            )
        }
    };
}

define_graph_ops! {
    Conv { stride: [u32; 2], pads: [u32; 4], group: u32, dilation: [u32; 2], act: ActKind }
        => emit_conv(x, w, b) -> y [layout_preserving: false, elemwise: false],
    Gemm { trans_b: bool }
        => emit_gemm(x, w, b) -> y [layout_preserving: false, elemwise: false],
    Add => emit_add(a, b) -> y [layout_preserving: true, elemwise: true],
    Sub => emit_sub(a, b) -> y [layout_preserving: true, elemwise: true],
    Mul => emit_mul(a, b) -> y [layout_preserving: true, elemwise: true],
    Div => emit_div(a, b) -> y [layout_preserving: true, elemwise: true],
    Max { a_ch_offset: u32, b_ch_offset: u32 }
        => emit_max(a, b) -> y [layout_preserving: true, elemwise: true],
    Sigmoid => emit_sigmoid(x) -> y [layout_preserving: true, elemwise: true],
    Relu => emit_relu(x) -> y [layout_preserving: true, elemwise: true],
    Gelu => emit_gelu(x) -> y [layout_preserving: true, elemwise: true],
    QuickGelu => emit_quick_gelu(x) -> y [layout_preserving: true, elemwise: true],
    HardSwish => emit_hard_swish(x) -> y [layout_preserving: true, elemwise: true],
    Tanh => emit_tanh(x) -> y [layout_preserving: true, elemwise: true],
    Log => emit_log(x) -> y [layout_preserving: true, elemwise: true],
    Sqrt => emit_sqrt(x) -> y [layout_preserving: true, elemwise: true],
    UnaryAct { act: ActKind }
        => emit_unary_act(x) -> y [layout_preserving: true, elemwise: true],
    HardSigmoid { alpha: f32, beta: f32 }
        => emit_hard_sigmoid(x) -> y [layout_preserving: true, elemwise: true],
    Clip { min: f32, max: f32 }
        => emit_clip(x) -> y [layout_preserving: true, elemwise: true],
    LeakyRelu { alpha: f32 }
        => emit_leaky_relu(x) -> y [layout_preserving: true, elemwise: true],
    Split { axis: i32, splits: Vec<usize> }
        => emit_split(x) -> [outs] [layout_preserving: true, elemwise: false],
    /// General N-D slice (lowered to channel/spatial ops in `NdTo4dPass`).
    Slice { starts: Vec<i64>, ends: Vec<i64>, axes: Vec<i64>, steps: Vec<i64> }
        => emit_slice(x) -> y [layout_preserving: false, elemwise: false],
    /// General N-D gather with static indices (lowered in `NdTo4dPass`).
    Gather { axis: i32, indices: Vec<i64>, idx_shape: Vec<usize> }
        => emit_gather(x) -> y [layout_preserving: false, elemwise: false],
    ReduceSum { axis: i32 }
        => emit_reduce_sum(x) -> y [layout_preserving: false, elemwise: false],
    ReduceMean { axis: i32 }
        => emit_reduce_mean(x) -> y [layout_preserving: false, elemwise: false],
    ReduceMax { axis: i32 }
        => emit_reduce_max(x) -> y [layout_preserving: false, elemwise: false],
    ReduceL2 { axis: i32 }
        => emit_reduce_l2(x) -> y [layout_preserving: false, elemwise: false],
    Einsum { equation: String }
        => emit_einsum(a, b) -> y [layout_preserving: false, elemwise: false],
    /// Channel-axis LayerNorm: inputs = [x, gamma_const, beta_const], output = [y].
    /// Optional `var_max` carries the calibrated upper bound of `var = mean((x - mean)^2)` from the
    /// decomposed ONNX `ReduceMean(xc^2)` QDQ node so `var` INT8 quantization and `Rsqrt` LUT stay tight.
    LayerNorm { eps: f32, var_max: Option<f32> }
        => emit_layer_norm(x, gamma, beta) -> y [layout_preserving: true, elemwise: false],
    /// Channel-axis L2 normalization: `y = x / sqrt(sum_c(x^2) + eps)`.
    L2Norm => emit_l2_norm(x) -> y [layout_preserving: true, elemwise: false],
    /// Strided channel subsampling (`out[c] = in[c * stride_c]`, e.g. PyTorch MaxPool3d channel stride).
    ChannelSubsample { stride_c: usize }
        => emit_channel_subsample(x) -> y [layout_preserving: true, elemwise: false],
    /// Multi-head Max-Sigmoid cross-attention block (e.g. YOLO-World):
    /// inputs = [feat, guide], output = [y].
    MaxSigmoidAttn { m_heads: usize, c_head: usize, n_text: usize, h: usize, w: usize }
        => emit_max_sigmoid_attn(feat, guide) -> y [layout_preserving: false, elemwise: false],
    /// Distribution Focal Loss (DFL) head (`Split -> Softmax -> 1x1 Proj -> Concat`).
    DflHead { n_groups: usize, n_bins: usize, w_vals: Vec<f32>, h: usize, w: usize }
        => emit_dfl_head(x) -> y [layout_preserving: false, elemwise: false],
    /// 1D audio STFT -> linear ComplexAbs -> Mel filterbank -> Log LUT macro-op (e.g. YamNet).
    /// inputs = [x, rfft_const_fp32, hann_const_fp32, mel_w_i8, mel_b_i32], output = [y].
    StftMelLog {
        frame_len: usize,
        win_steps: usize,
        hop_steps: usize,
        n_frames: usize,
        mag_scale: f32,
        mag_zp: i32,
        mel_scale: f32,
    } => emit_stft_mel_log(x, rfft, hann, mel_w, mel_b) -> y [layout_preserving: false, elemwise: false],
    /// General N-D padding (fused or lowered before Engine IR).
    Pad { pads: Vec<i64> }
        => emit_pad(x) -> y [layout_preserving: false, elemwise: false],
    ConvTranspose { stride: [u32; 2], pads: [u32; 4], group: u32, dilation: [u32; 2], act: ActKind }
        => emit_conv_transpose(x, w, b) -> y [layout_preserving: false, elemwise: false],
    AvgPool { kernel: [u32; 2], stride: [u32; 2], pads: [u32; 4] }
        => emit_avg_pool(x) -> y [layout_preserving: true, elemwise: false],
    MaxPool { kernel: [u32; 2], stride: [u32; 2], pads: [u32; 4] }
        => emit_max_pool(x) -> y [layout_preserving: true, elemwise: false],
    GlobalAvgPool => emit_global_avg_pool(x) -> y [layout_preserving: true, elemwise: false],
    Concat { axis: i32 }
        => emit_concat([ins]) -> y [layout_preserving: true, elemwise: false],
    ResizeNearest { scale_h: u32, scale_w: u32 }
        => emit_resize_nearest(x) -> y [layout_preserving: true, elemwise: false],
    /// Exact 2x/4x bilinear resize, lowered by `LowerResizeBilinearPattern` to
    /// `ResizeNearest` + depthwise separable smoothing `Conv` + border-correction `Mul`.
    ResizeBilinear { scale_h: u32, scale_w: u32, coord_mode: ResizeCoordMode }
        => emit_resize_bilinear(x) -> y [layout_preserving: true, elemwise: false],
    /// Zero-copy logical view reshape (`input` -> `output` with `target_shape`).
    /// Resolved and canonicalized to 4D NCHW by `NdTo4dPass` before `CanonicalizePass`.
    Reshape { target_shape: Vec<usize> }
        => emit_reshape(x) -> y [layout_preserving: false, elemwise: false],
    Cast { to: DType }
        => emit_cast(x) -> y [layout_preserving: true, elemwise: true],
    /// Softmax along normalized axis (channel axis=1 or spatial axis=2/3).
    Softmax { axis: i32 }
        => emit_softmax(x) -> y [layout_preserving: true, elemwise: false],
    /// General tensor permutation (lowered to 4x4 block transpose + DPU AtomTranspose).
    Transpose { perm: Vec<usize> }
        => emit_transpose(x) -> y [layout_preserving: false, elemwise: false],
    /// Activation x Activation (or static weight) matrix multiplication.
    /// When `trans_a` is true, computes `A^T @ B` where `A` is `[1, K, M]` and `B` is `[1, K, N]`.
    MatMul { trans_a: bool, trans_b: bool, scale_mul: f32 }
        => emit_matmul(a, b) -> y [layout_preserving: false, elemwise: false],
    /// 16-channel chunk of dynamic 1x1 pointwise Conv (`X` in `[1, K, H, W]`, `W` in `[1, K, M_h, M_w]`),
    /// where `W`'s surface `wt_ch_offset/16` in Scratch arena is consumed directly as CNA weights.
    DynamicConv1x1 { in_ch_offset: u32, wt_ch_offset: u32, oc: usize, scale_mul: f32 }
        => emit_dynamic_conv1x1(x, w) -> y [layout_preserving: false, elemwise: false],
    /// 16-channel 4x4 stride-4 block transpose Conv reading surface(s) starting at `in_byte_offset`
    /// as `[1, 16, in_h_rows, 4]`.
    BlockTranspose4x4 { in_byte_offset: u32, b_blocks: u32, in_h_rows: u32 }
        => emit_block_transpose_4x4(x) -> y [layout_preserving: false, elemwise: false],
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
    } => emit_atom_transpose([ins]) -> y [layout_preserving: false, elemwise: false],
    /// PPU 1x1 2D spatial window crop from `[1, C, H, W]` -> `[1, C, h, w]` at `(y0, x0)`.
    SpatialCrop2D { y0: u32, x0: u32, h: u32, w: u32 }
        => emit_spatial_crop_2d(x) -> y [layout_preserving: true, elemwise: false],
    /// PPU 1x1 2D spatial window scatter from `grid_h * grid_w` tiles `[1, C, tile_h, tile_w]`
    /// into `[1, C, grid_h * tile_h, grid_w * tile_w]`.
    SpatialScatter2D { grid_h: u32, grid_w: u32, tile_h: u32, tile_w: u32 }
        => emit_spatial_scatter_2d([ins]) -> y [layout_preserving: true, elemwise: false],
    /// DPU spatial slice along flattened H*W atoms: extracts `len` contiguous atoms starting at
    /// `start` from each 16-channel NC1HWC2 surface (`[1, C, 1, W_in]` -> `[1, C, 1, len]`).
    SpatialSlice { start: u32, len: u32 }
        => emit_spatial_slice(x) -> y [layout_preserving: true, elemwise: false],
    /// Explicit precision conversion (`Int8 <-> Fp16`) inserted at mixed-precision boundaries.
    DataConvert { dst_dtype: DType }
        => emit_data_convert(x) -> y [layout_preserving: true, elemwise: true],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphNode {
    pub id: NodeId,
    pub name: String,
    pub op: GraphOp,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub dead: bool,
}

/// Symbolic dimension expression for dynamic `Reshape` re-specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReshapeDim {
    /// Fixed positive dimension size.
    Const(usize),
    /// Copy dimension `axis` from the `Reshape` node's input tensor.
    InputDim(usize),
    /// Infer this single dimension from the total input element count (ONNX `-1`).
    Infer,
}

/// Symbolic target shape specification preserved for a `GraphOp::Reshape` node
/// during ONNX import so dynamic shape propagation can re-specialize it cleanly.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReshapeSpec {
    /// Standard ONNX `Reshape` target shape (`> 0` fixed, `0` copy same-index input dim,
    /// `-1` infer single dim from total element count).
    Target(Vec<i64>),
    /// Symbolic output dimensions referencing input axes, constants, or a single inferred dim.
    Dims(Vec<ReshapeDim>),
    /// ONNX `Squeeze` removing the specified singleton axes (empty = remove all size-1 axes).
    Squeeze { axes: Vec<i64> },
    /// ONNX `Unsqueeze` inserting singleton dimensions at the specified axes.
    Unsqueeze { axes: Vec<i64> },
    /// ONNX `Flatten` collapsing dimensions before and from `axis`.
    Flatten { axis: i32 },
}

#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct Graph {
    pub tensors: Vec<GraphTensor>,
    pub nodes: Vec<GraphNode>,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    /// Optional per-channel `(mean, std)` for 3-channel RGB/BGR `uint8` hardware `CNA_CVT` normalization.
    pub input_norm: Option<([f32; 3], [f32; 3])>,
    /// Preserved symbolic target shape specifications for `GraphOp::Reshape` nodes (keyed by node name),
    /// populated by ONNX import so `rewrite_input_shapes` can re-specialize dynamic reshapes without
    /// guessing from static numeric dimensions.
    #[serde(default)]
    pub reshape_specs: std::collections::HashMap<String, ReshapeSpec>,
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
            logical_layout: LogicalLayout::Nchw,
            dtype,
            quant,
            qmeta: QuantMeta::default(),
            role,
            const_data,
            fp32_const: None,
            producer: None,
            users: Vec::new(),
        });
        id
    }

    #[inline]
    pub fn tensor_scale_zp(&self, tid: TensorId) -> (f32, i32) {
        match self.tensors[tid.0].quant {
            QuantParam::PerTensor { scale, zp } => (scale, zp),
            _ => (1.0, 0),
        }
    }

    #[inline]
    pub fn tensor_scale(&self, tid: TensorId) -> f32 {
        self.tensor_scale_zp(tid).0
    }

    pub fn add_intermediate(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        dtype: DType,
        quant: QuantParam,
    ) -> TensorId {
        self.add_tensor(name.into(), shape, dtype, quant, TensorRole::Intermediate, None)
    }

    pub fn add_intermediate_like(
        &mut self,
        name: impl Into<String>,
        like: TensorId,
        shape: Vec<usize>,
    ) -> TensorId {
        let dtype = self.tensors[like.0].dtype;
        let quant = self.tensors[like.0].quant.clone();
        self.add_intermediate(name, shape, dtype, quant)
    }

    pub fn add_weight_i8(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        scales: Vec<f32>,
        data: Vec<u8>,
    ) -> TensorId {
        let oc = scales.len();
        self.add_tensor(
            name.into(),
            shape,
            DType::Int8,
            QuantParam::PerChannel {
                axis: 0,
                scales,
                zps: vec![0; oc],
            },
            TensorRole::Constant,
            Some(data),
        )
    }

    pub fn add_zero_bias(
        &mut self,
        name: impl Into<String>,
        in_scale: f32,
        w_scales: &[f32],
    ) -> TensorId {
        let oc = w_scales.len();
        self.add_bias_i32(
            name,
            w_scales.iter().map(|&s| s * in_scale).collect(),
            vec![0u8; oc * 4],
        )
    }

    pub fn add_bias_i32(
        &mut self,
        name: impl Into<String>,
        scales: Vec<f32>,
        data: Vec<u8>,
    ) -> TensorId {
        let oc = scales.len();
        self.add_tensor(
            name.into(),
            vec![oc],
            DType::Int32,
            QuantParam::PerChannel {
                axis: 0,
                scales,
                zps: vec![0; oc],
            },
            TensorRole::Constant,
            Some(data),
        )
    }

    pub fn add_const_f32(&mut self, name: impl Into<String>, vals: &[f32]) -> TensorId {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.add_tensor(
            name.into(),
            vec![vals.len()],
            DType::Fp32,
            QuantParam::None,
            TensorRole::Constant,
            Some(bytes),
        )
    }

    pub fn add_const_i8_per_tensor(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        scale: f32,
        zp: i32,
        data: Vec<u8>,
    ) -> TensorId {
        self.add_tensor(
            name.into(),
            shape,
            DType::Int8,
            QuantParam::PerTensor { scale, zp },
            TensorRole::Constant,
            Some(data),
        )
    }

    pub fn add_conv1x1(
        &mut self,
        name: impl Into<String>,
        x: TensorId,
        w: TensorId,
        b: TensorId,
        y: TensorId,
        group: u32,
        act: ActKind,
    ) -> NodeId {
        self.add_node(
            name.into(),
            GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group,
                dilation: [1, 1],
                act,
            },
            vec![x, w, b],
            vec![y],
        )
    }

    /// Emit a 1x1 channel-routing Conv with uniform `1/127` weight scale and zero bias.
    pub fn add_selector_conv1x1(
        &mut self,
        name: impl Into<String>,
        x: TensorId,
        y: TensorId,
        c_out: usize,
        c_in: usize,
        w_data: Vec<u8>,
    ) -> NodeId {
        let name = name.into();
        let ws = 1.0f32 / 127.0f32;
        let in_sc = self.tensor_scale(x);
        let w_scales = vec![ws; c_out];
        let w_tid = self.add_weight_i8(format!("{name}_w"), vec![c_out, c_in, 1, 1], w_scales.clone(), w_data);
        let b_tid = self.add_zero_bias(format!("{name}_b"), in_sc, &w_scales);
        self.add_conv1x1(name, x, w_tid, b_tid, y, 1, ActKind::None)
    }

    /// Build a per-channel affine 1x1 depthwise Conv: `y[c] = w_f[c] * x[c] + b_f[c]`.
    pub fn add_affine_dwconv1x1(
        &mut self,
        name: impl Into<String>,
        x: TensorId,
        y: TensorId,
        w_f: &[f32],
        b_f: &[f32],
    ) -> NodeId {
        let name = name.into();
        let c = w_f.len();
        let in_sc = self.tensor_scale(x);
        let mut w_q = Vec::with_capacity(c);
        let mut w_scales = Vec::with_capacity(c);
        let mut b_scales = Vec::with_capacity(c);
        let mut b_bytes = Vec::with_capacity(c * 4);
        for ch in 0..c {
            let wf = w_f[ch];
            let bf = b_f.get(ch).copied().unwrap_or(0.0);
            let ws = (wf.abs() / 127.0).max(1e-8);
            let wq = (wf / ws).round().clamp(-127.0, 127.0) as i8 as u8;
            let bs = (in_sc * ws).max(1e-12);
            let bq = ((bf as f64) / (bs as f64)).round() as i32;
            w_q.push(wq);
            w_scales.push(ws);
            b_scales.push(bs);
            b_bytes.extend_from_slice(&bq.to_le_bytes());
        }
        let w_tid = self.add_weight_i8(format!("{name}_w"), vec![c, 1, 1, 1], w_scales, w_q);
        let b_tid = self.add_bias_i32(format!("{name}_b"), b_scales, b_bytes);
        self.add_conv1x1(name, x, w_tid, b_tid, y, c as u32, ActKind::None)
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
        for &tid in &self.inputs {
            if tid.0 >= self.tensors.len() {
                bail!("Graph input references out-of-range TensorId({})", tid.0);
            }
        }
        for &tid in &self.outputs {
            if tid.0 >= self.tensors.len() {
                bail!("Graph output references out-of-range TensorId({})", tid.0);
            }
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
            self.verify_node(n)?;
        }
        Ok(())
    }

    fn verify_node(&self, n: &GraphNode) -> Result<()> {
        let op_name = n.op.op_name();
        if n.outputs.is_empty() {
            bail!("Node {} ({op_name}): has no outputs", n.name);
        }

        let in_shape = |idx: usize| -> &[usize] { &self.tensors[n.inputs[idx].0].shape };
        let out_shape = |idx: usize| -> &[usize] { &self.tensors[n.outputs[idx].0].shape };

        let check_arity = |min_in: usize, max_in: usize, exact_out: usize| -> Result<()> {
            if n.inputs.len() < min_in || n.inputs.len() > max_in {
                bail!(
                    "Node {} ({op_name}): expected {min_in}..={max_in} inputs, got {}",
                    n.name,
                    n.inputs.len()
                );
            }
            if n.outputs.len() != exact_out {
                bail!(
                    "Node {} ({op_name}): expected {exact_out} outputs, got {}",
                    n.name,
                    n.outputs.len()
                );
            }
            Ok(())
        };

        let norm_axis = |axis: i32, rank: usize| -> Result<usize> {
            let ax = if axis < 0 { axis + rank as i32 } else { axis };
            if ax < 0 || ax as usize >= rank {
                bail!(
                    "Node {} ({op_name}): axis {axis} out of range for rank {rank}",
                    n.name
                );
            }
            Ok(ax as usize)
        };

        match &n.op {
            GraphOp::Conv { stride, pads, group, dilation, .. } => {
                check_arity(2, 3, 1)?;
                let x = in_shape(0);
                let w = in_shape(1);
                let y = out_shape(0);
                if *group == 0 || stride.contains(&0) || dilation.contains(&0) {
                    bail!(
                        "Node {} (Conv): invalid zero attribute (group={group}, stride={stride:?}, dilation={dilation:?})",
                        n.name
                    );
                }
                if w.len() != 4 || w.contains(&0) {
                    bail!("Node {} (Conv): weight must be non-empty 4D OIHW, got {w:?}", n.name);
                }
                let (oc, w_ic, kh, kw) = (w[0], w[1], w[2], w[3]);
                let g = *group as usize;
                if n.inputs.len() == 3 {
                    let b = in_shape(2);
                    if b != [oc] {
                        bail!(
                            "Node {} (Conv): bias shape {b:?} does not match expected [{oc}]",
                            n.name
                        );
                    }
                }
                let is_pointwise_1x1 = kh == 1
                    && kw == 1
                    && *stride == [1, 1]
                    && *pads == [0, 0, 0, 0]
                    && *dilation == [1, 1];
                if x.len() == 4 && y.len() == 4 && !is_pointwise_1x1 {
                    let (batch, ic, ih, iw) = (x[0], x[1], x[2], x[3]);
                    if ic % g != 0 || w_ic != ic / g {
                        bail!(
                            "Node {} (Conv): input channels {ic} / group {g} incompatible with weight shape {w:?}",
                            n.name
                        );
                    }
                    let eff_kh = (kh - 1) * dilation[0] as usize + 1;
                    let eff_kw = (kw - 1) * dilation[1] as usize + 1;
                    let pad_h = ih + pads[0] as usize + pads[2] as usize;
                    let pad_w = iw + pads[1] as usize + pads[3] as usize;
                    if pad_h < eff_kh || pad_w < eff_kw {
                        bail!(
                            "Node {} (Conv): padded input ({pad_h}, {pad_w}) smaller than effective kernel ({eff_kh}, {eff_kw})",
                            n.name
                        );
                    }
                    let exp_oh = (pad_h - eff_kh) / stride[0] as usize + 1;
                    let exp_ow = (pad_w - eff_kw) / stride[1] as usize + 1;
                    let expected = [batch, oc, exp_oh, exp_ow];
                    if y != expected {
                        bail!(
                            "Node {} (Conv): output shape {y:?} != expected {expected:?} (in={x:?}, w={w:?}, stride={stride:?}, pads={pads:?}, dilation={dilation:?}, group={group})",
                            n.name
                        );
                    }
                } else if is_pointwise_1x1 && x.len() >= 2 && y.len() >= 2 {
                    let ic = x[1];
                    let x_sp: usize = x[2..].iter().product();
                    let y_sp: usize = y[2..].iter().product();
                    if ic % g != 0 || w_ic != ic / g || y[0] != x[0] || y[1] != oc || x_sp != y_sp {
                        bail!(
                            "Node {} (Conv 1x1): incompatible shapes in={x:?}, w={w:?}, out={y:?}, group={group}",
                            n.name
                        );
                    }
                } else {
                    bail!(
                        "Node {} (Conv): expected 4D input and output, got in={x:?}, out={y:?}",
                        n.name
                    );
                }
            }

            GraphOp::ConvTranspose { stride, pads, group, dilation, .. } => {
                check_arity(2, 3, 1)?;
                let x = in_shape(0);
                let w = in_shape(1);
                let y = out_shape(0);
                if *group == 0 || stride.contains(&0) || dilation.contains(&0) {
                    bail!(
                        "Node {} (ConvTranspose): invalid zero attribute (group={group}, stride={stride:?}, dilation={dilation:?})",
                        n.name
                    );
                }
                if x.len() != 4 || w.len() != 4 || y.len() != 4 || w.contains(&0) {
                    bail!(
                        "Node {} (ConvTranspose): expected 4D in/w/out, got in={x:?}, w={w:?}, out={y:?}",
                        n.name
                    );
                }
                let (batch, ic, ih, iw) = (x[0], x[1], x[2], x[3]);
                let (w_ic, w_oc_per_g, kh, kw) = (w[0], w[1], w[2], w[3]);
                let g = *group as usize;
                let oc = w_oc_per_g * g;
                if w_ic != ic {
                    bail!(
                        "Node {} (ConvTranspose): input channels {ic} != weight[0] {w_ic} (w={w:?})",
                        n.name
                    );
                }
                if n.inputs.len() == 3 {
                    let b = in_shape(2);
                    if b != [oc] {
                        bail!(
                            "Node {} (ConvTranspose): bias shape {b:?} != expected [{oc}]",
                            n.name
                        );
                    }
                }
                if y[0] != batch || y[1] != oc {
                    bail!(
                        "Node {} (ConvTranspose): output batch/channels [{}, {}] != expected [{batch}, {oc}]",
                        n.name,
                        y[0],
                        y[1]
                    );
                }
                let sy = stride[0] as usize;
                let sx = stride[1] as usize;
                let dy = dilation[0] as usize;
                let dx = dilation[1] as usize;
                let base_oh = ((ih - 1) * sy + (kh - 1) * dy + 1)
                    .saturating_sub(pads[0] as usize + pads[2] as usize);
                let base_ow = ((iw - 1) * sx + (kw - 1) * dx + 1)
                    .saturating_sub(pads[1] as usize + pads[3] as usize);
                // Allow ONNX output_padding in [0, stride).
                if y[2] < base_oh || y[2] >= base_oh + sy || y[3] < base_ow || y[3] >= base_ow + sx {
                    bail!(
                        "Node {} (ConvTranspose): output spatial [{}, {}] outside expected [{base_oh}..{}, {base_ow}..{}] (in={x:?}, w={w:?}, stride={stride:?}, pads={pads:?})",
                        n.name,
                        y[2],
                        y[3],
                        base_oh + sy,
                        base_ow + sx
                    );
                }
            }

            GraphOp::MaxPool { kernel, stride, pads } | GraphOp::AvgPool { kernel, stride, pads } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if kernel.contains(&0) || stride.contains(&0) {
                    bail!(
                        "Node {} ({op_name}): zero kernel {kernel:?} or stride {stride:?}",
                        n.name
                    );
                }
                if x.len() != 4 || y.len() != 4 {
                    bail!(
                        "Node {} ({op_name}): expected 4D input/output, got in={x:?}, out={y:?}",
                        n.name
                    );
                }
                if x[0] != y[0] || x[1] != y[1] {
                    bail!(
                        "Node {} ({op_name}): batch/channel mismatch in={x:?}, out={y:?}",
                        n.name
                    );
                }
                let pad_h = x[2] + pads[0] as usize + pads[2] as usize;
                let pad_w = x[3] + pads[1] as usize + pads[3] as usize;
                let (kh, kw) = (kernel[0] as usize, kernel[1] as usize);
                let (sy, sx) = (stride[0] as usize, stride[1] as usize);
                let oh_floor = pad_h.saturating_sub(kh) / sy + 1;
                let oh_ceil = pad_h.saturating_sub(kh).div_ceil(sy) + 1;
                let ow_floor = pad_w.saturating_sub(kw) / sx + 1;
                let ow_ceil = pad_w.saturating_sub(kw).div_ceil(sx) + 1;
                if y[2] < oh_floor || y[2] > oh_ceil || y[3] < ow_floor || y[3] > ow_ceil {
                    bail!(
                        "Node {} ({op_name}): output spatial [{}, {}] outside valid range [{oh_floor}..={oh_ceil}, {ow_floor}..={ow_ceil}] (in={x:?}, k={kernel:?}, s={stride:?}, p={pads:?})",
                        n.name,
                        y[2],
                        y[3]
                    );
                }
            }

            GraphOp::GlobalAvgPool => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if x.len() < 2 || y.len() < 2 || x[0] != y[0] || x[1] != y[1] {
                    bail!(
                        "Node {} (GlobalAvgPool): incompatible shapes in={x:?}, out={y:?}",
                        n.name
                    );
                }
                if !y[2..].iter().all(|&d| d == 1) {
                    bail!(
                        "Node {} (GlobalAvgPool): trailing spatial dims must be 1, got out={y:?}",
                        n.name
                    );
                }
            }

            GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Div => {
                check_arity(2, 2, 1)?;
                let a = in_shape(0);
                let b = in_shape(1);
                let y = out_shape(0);
                let bcast_ok = broadcast_shapes(a, b).as_deref() == Some(y);
                let nchw_3d4d_ok = !bcast_ok
                    && (2..=4).contains(&a.len())
                    && (2..=4).contains(&b.len())
                    && (2..=4).contains(&y.len())
                    && a.len() != b.len()
                    && a[0] == y[0]
                    && b[0] == y[0]
                    && (a[1] == y[1] || a[1] == 1)
                    && (b[1] == y[1] || b[1] == 1)
                    && (a[1] == y[1] || b[1] == y[1])
                    && {
                        let a_sp: usize = a[2..].iter().product();
                        let b_sp: usize = b[2..].iter().product();
                        let y_sp: usize = y[2..].iter().product();
                        (a_sp == y_sp || a_sp == 1)
                            && (b_sp == y_sp || b_sp == 1)
                            && (a_sp == y_sp || b_sp == y_sp)
                    };
                if !bcast_ok && !nchw_3d4d_ok {
                    match broadcast_shapes(a, b) {
                        Some(expected) => bail!(
                            "Node {} ({op_name}): broadcast({a:?}, {b:?}) = {expected:?}, but output shape is {y:?}",
                            n.name
                        ),
                        None => bail!(
                            "Node {} ({op_name}): incompatible broadcast inputs {a:?} and {b:?} (out={y:?})",
                            n.name
                        ),
                    }
                }
            }

            GraphOp::Max { a_ch_offset, b_ch_offset } => {
                check_arity(2, 2, 1)?;
                let a = in_shape(0);
                let b = in_shape(1);
                let y = out_shape(0);
                let standard_ok = *a_ch_offset == 0
                    && *b_ch_offset == 0
                    && broadcast_shapes(a, b).as_deref() == Some(y);
                if !standard_ok {
                    // Channel-sliced DPU Max (e.g. ReduceMax / Split / Concat lowering),
                    // matching `dpu::infer_broadcast` spatial pixel extent semantics.
                    let sliced_ok = a.len() >= 2
                        && b.len() >= 2
                        && y.len() >= 2
                        && a[0] == y[0]
                        && b[0] == y[0]
                        && ((*a_ch_offset == 0 && a[1] == 1)
                            || a[1] >= *a_ch_offset as usize + y[1])
                        && ((*b_ch_offset == 0 && b[1] == 1)
                            || b[1] >= *b_ch_offset as usize + y[1])
                        && {
                            let a_sp: usize = a[2..].iter().product();
                            let b_sp: usize = b[2..].iter().product();
                            let y_sp: usize = y[2..].iter().product();
                            (a_sp == y_sp || (*a_ch_offset == 0 && a_sp == 1))
                                && (b_sp == y_sp || (*b_ch_offset == 0 && b_sp == 1))
                        };
                    if !sliced_ok {
                        bail!(
                            "Node {} (Max): incompatible inputs a={a:?} (off={a_ch_offset}), b={b:?} (off={b_ch_offset}) for output {y:?}",
                            n.name
                        );
                    }
                }
            }

            GraphOp::Sigmoid
            | GraphOp::Relu
            | GraphOp::Gelu
            | GraphOp::QuickGelu
            | GraphOp::HardSwish
            | GraphOp::Tanh
            | GraphOp::Log
            | GraphOp::Sqrt
            | GraphOp::UnaryAct { .. }
            | GraphOp::HardSigmoid { .. }
            | GraphOp::Clip { .. }
            | GraphOp::LeakyRelu { .. }
            | GraphOp::Cast { .. }
            | GraphOp::L2Norm => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if x != y && trim_trailing_ones(x) != trim_trailing_ones(y) {
                    bail!(
                        "Node {} ({op_name}): output shape {y:?} != input shape {x:?}",
                        n.name
                    );
                }
            }

            GraphOp::DataConvert { dst_dtype } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                let x_elems: usize = x.iter().product();
                let y_elems: usize = y.iter().product();
                if x_elems != y_elems {
                    bail!(
                        "Node {} (DataConvert): element count mismatch in={x:?} ({x_elems}) != out={y:?} ({y_elems})",
                        n.name
                    );
                }
                let out_dtype = self.tensors[n.outputs[0].0].dtype;
                if out_dtype != *dst_dtype {
                    bail!(
                        "Node {} (DataConvert): output dtype {out_dtype:?} != dst_dtype {dst_dtype:?}",
                        n.name
                    );
                }
            }

            GraphOp::Softmax { axis } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if x.is_empty() {
                    bail!("Node {} (Softmax): empty input shape", n.name);
                }
                let _ = norm_axis(*axis, x.len())?;
                if x != y && trim_trailing_ones(x) != trim_trailing_ones(y) {
                    bail!(
                        "Node {} (Softmax): output shape {y:?} != input shape {x:?}",
                        n.name
                    );
                }
            }

            GraphOp::LayerNorm { .. } => {
                check_arity(3, 3, 1)?;
                let x = in_shape(0);
                let gamma = in_shape(1);
                let beta = in_shape(2);
                let y = out_shape(0);
                if x != y && trim_trailing_ones(x) != trim_trailing_ones(y) {
                    bail!(
                        "Node {} (LayerNorm): output shape {y:?} != input shape {x:?}",
                        n.name
                    );
                }
                if gamma != beta {
                    bail!(
                        "Node {} (LayerNorm): gamma shape {gamma:?} != beta shape {beta:?}",
                        n.name
                    );
                }
                if gamma.len() == 1 && !x.is_empty() {
                    let g = gamma[0];
                    let matches_ch = x.get(1).copied() == Some(g);
                    let matches_last = x.last().copied() == Some(g);
                    if !matches_ch && !matches_last {
                        bail!(
                            "Node {} (LayerNorm): gamma/beta len {g} does not match channel or last dim of x={x:?}",
                            n.name
                        );
                    }
                }
            }

            GraphOp::Concat { axis } => {
                if n.inputs.is_empty() || n.outputs.len() != 1 {
                    bail!(
                        "Node {} (Concat): expected >=1 inputs and 1 output, got {} inputs, {} outputs",
                        n.name,
                        n.inputs.len(),
                        n.outputs.len()
                    );
                }
                let y = out_shape(0);
                if y.is_empty() {
                    bail!("Node {} (Concat): empty output shape", n.name);
                }
                // Flattened spatial Concat (`axis >= 2` on 3D/4D NCHW tensors):
                // e.g. YOLO multi-scale head `[1, C, 80, 80] + [1, C, 40, 40] + [1, C, 20, 20] -> [1, C, 8400]`,
                // or CLIP `[1, 768, 1, 1] + [1, 768, 7, 7] -> [1, 768, 1, 50]`.
                let flat_spatial_ok = *axis >= 2
                    && (3..=4).contains(&y.len())
                    && n.inputs.iter().all(|&tid| {
                        let sh = &self.tensors[tid.0].shape;
                        (2..=4).contains(&sh.len()) && sh[0] == y[0] && sh[1] == y[1]
                    })
                    && {
                        let sum_sp: usize = n
                            .inputs
                            .iter()
                            .map(|&tid| self.tensors[tid.0].shape[2..].iter().product::<usize>())
                            .sum();
                        sum_sp == y[2..].iter().product::<usize>()
                    };
                if !flat_spatial_ok {
                    let ax = norm_axis(*axis, y.len())?;
                    let mut sum_ax = 0usize;
                    let mut sum_ch16_padded = 0usize;
                    for (i, &tid) in n.inputs.iter().enumerate() {
                        let sh = &self.tensors[tid.0].shape;
                        if sh.len() != y.len() {
                            bail!(
                                "Node {} (Concat): input[{i}] rank {} ({sh:?}) != output rank {} ({y:?})",
                                n.name,
                                sh.len(),
                                y.len()
                            );
                        }
                        for d in 0..y.len() {
                            if d != ax && sh[d] != y[d] {
                                bail!(
                                    "Node {} (Concat): input[{i}] shape {sh:?} mismatches output {y:?} on non-concat axis {d} (concat axis={ax})",
                                    n.name
                                );
                            }
                        }
                        sum_ax += sh[ax];
                        if i + 1 < n.inputs.len() {
                            sum_ch16_padded += sh[ax].next_multiple_of(16);
                        } else {
                            sum_ch16_padded += sh[ax];
                        }
                    }
                    // Allow native NC1HWC2 16-channel-aligned channel-axis Concat
                    // (produced by `LowerConcatSplitPass` when consumers are group=1 Convs).
                    let ch_padded_ok = ax == 1 && sum_ch16_padded == y[ax];
                    if sum_ax != y[ax] && !ch_padded_ok {
                        bail!(
                            "Node {} (Concat): sum of input dims along axis {ax} is {sum_ax}, expected output dim {} (out={y:?})",
                            n.name,
                            y[ax]
                        );
                    }
                }
            }

            GraphOp::Split { axis, splits } => {
                if n.inputs.len() != 1 || n.outputs.is_empty() {
                    bail!(
                        "Node {} (Split): expected 1 input and >=1 outputs, got {} inputs, {} outputs",
                        n.name,
                        n.inputs.len(),
                        n.outputs.len()
                    );
                }
                let x = in_shape(0);
                if x.is_empty() {
                    bail!("Node {} (Split): empty input shape", n.name);
                }
                let ax = norm_axis(*axis, x.len())?;
                if !splits.is_empty() && splits.len() != n.outputs.len() {
                    bail!(
                        "Node {} (Split): splits len {} != outputs len {}",
                        n.name,
                        splits.len(),
                        n.outputs.len()
                    );
                }
                let mut sum_ax = 0usize;
                for (i, &tid) in n.outputs.iter().enumerate() {
                    let sh = &self.tensors[tid.0].shape;
                    // Allow channel-axis Split (`axis == 1`) between 3D `[N, C, L]` and 4D `[N, C, H, W]`
                    // with matching flattened spatial extent (`H * W == L`).
                    let ch_split_3d4d = ax == 1
                        && (3..=4).contains(&x.len())
                        && (3..=4).contains(&sh.len())
                        && sh[0] == x[0]
                        && sh[2..].iter().product::<usize>() == x[2..].iter().product::<usize>();
                    if !ch_split_3d4d {
                        if sh.len() != x.len() {
                            bail!(
                                "Node {} (Split): output[{i}] rank {} ({sh:?}) != input rank {} ({x:?})",
                                n.name,
                                sh.len(),
                                x.len()
                            );
                        }
                        for d in 0..x.len() {
                            if d != ax && sh[d] != x[d] {
                                bail!(
                                    "Node {} (Split): output[{i}] shape {sh:?} mismatches input {x:?} on non-split axis {d} (split axis={ax})",
                                    n.name
                                );
                            }
                        }
                    }
                    if let Some(&sp) = splits.get(i) {
                        if sh[ax] != sp {
                            bail!(
                                "Node {} (Split): output[{i}] dim {} along axis {ax} != declared split {sp}",
                                n.name,
                                sh[ax]
                            );
                        }
                    }
                    sum_ax += sh[ax];
                }
                if sum_ax != x[ax] {
                    bail!(
                        "Node {} (Split): sum of output dims along axis {ax} is {sum_ax}, expected input dim {} (in={x:?})",
                        n.name,
                        x[ax]
                    );
                }
            }

            GraphOp::ResizeNearest { scale_h, scale_w }
            | GraphOp::ResizeBilinear { scale_h, scale_w, .. } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if *scale_h == 0 || *scale_w == 0 {
                    bail!(
                        "Node {} ({op_name}): zero scale [{scale_h}, {scale_w}]",
                        n.name
                    );
                }
                if x.len() != 4 || y.len() != 4 {
                    bail!(
                        "Node {} ({op_name}): expected 4D input/output, got in={x:?}, out={y:?}",
                        n.name
                    );
                }
                let expected = [x[0], x[1], x[2] * *scale_h as usize, x[3] * *scale_w as usize];
                if y != expected {
                    bail!(
                        "Node {} ({op_name}): output shape {y:?} != expected {expected:?} (in={x:?}, scale=[{scale_h}, {scale_w}])",
                        n.name
                    );
                }
            }

            GraphOp::MaxSigmoidAttn { m_heads, c_head, n_text, h, w } => {
                check_arity(2, 2, 1)?;
                let feat = in_shape(0);
                let guide = in_shape(1);
                let y = out_shape(0);
                if *m_heads == 0 || *c_head == 0 || *n_text == 0 || *h == 0 || *w == 0 {
                    bail!(
                        "Node {} (MaxSigmoidAttn): zero dimension in attributes (m_heads={m_heads}, c_head={c_head}, n_text={n_text}, h={h}, w={w})",
                        n.name
                    );
                }
                let c_total = *m_heads * *c_head;
                let exp_feat = [1, c_total, *h, *w];
                if feat != exp_feat {
                    bail!(
                        "Node {} (MaxSigmoidAttn): feat shape {feat:?} != expected {exp_feat:?}",
                        n.name
                    );
                }
                let guide_ok = guide == [1, c_total, *n_text] || guide == [1, c_total, 1, *n_text];
                if !guide_ok {
                    bail!(
                        "Node {} (MaxSigmoidAttn): guide shape {guide:?} != expected [1, {c_total}, {n_text}] or [1, {c_total}, 1, {n_text}]",
                        n.name
                    );
                }
                let exp_out = [1, *m_heads, *h, *w];
                if y != exp_out {
                    bail!(
                        "Node {} (MaxSigmoidAttn): output shape {y:?} != expected {exp_out:?}",
                        n.name
                    );
                }
            }

            GraphOp::DflHead { n_groups, n_bins, w_vals, h, w } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if *n_groups == 0 || *n_bins == 0 || *h == 0 || *w == 0 || w_vals.len() != *n_bins {
                    bail!(
                        "Node {} (DflHead): invalid attributes (n_groups={n_groups}, n_bins={n_bins}, w_vals.len={}, h={h}, w={w})",
                        n.name,
                        w_vals.len()
                    );
                }
                let exp_in = [1, *n_groups * *n_bins, *h, *w];
                let exp_out = [1, *n_groups, *h, *w];
                if x != exp_in || y != exp_out {
                    bail!(
                        "Node {} (DflHead): shapes in={x:?}, out={y:?} != expected in={exp_in:?}, out={exp_out:?}",
                        n.name
                    );
                }
            }

            GraphOp::ChannelSubsample { stride_c } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if *stride_c == 0 || x.len() != y.len() || x.len() < 2 {
                    bail!(
                        "Node {} (ChannelSubsample): invalid stride_c={stride_c} or shapes in={x:?}, out={y:?}",
                        n.name
                    );
                }
                let exp_c = x[1].div_ceil(*stride_c);
                if y[0] != x[0] || y[1] != exp_c || y[2..] != x[2..] {
                    bail!(
                        "Node {} (ChannelSubsample): output shape {y:?} incompatible with input {x:?} and stride_c={stride_c}",
                        n.name
                    );
                }
            }

            GraphOp::DynamicConv1x1 { in_ch_offset, wt_ch_offset, oc, .. } => {
                check_arity(2, 2, 1)?;
                let x = in_shape(0);
                let w = in_shape(1);
                let y = out_shape(0);
                if *oc == 0 {
                    bail!("Node {} (DynamicConv1x1): oc must be > 0", n.name);
                }
                if !(3..=4).contains(&x.len()) || !(3..=4).contains(&w.len()) || !(3..=4).contains(&y.len()) {
                    bail!(
                        "Node {} (DynamicConv1x1): expected 3D/4D shapes, got x={x:?}, w={w:?}, y={y:?}",
                        n.name
                    );
                }
                if x[1] <= *in_ch_offset as usize {
                    bail!(
                        "Node {} (DynamicConv1x1): in_ch_offset {in_ch_offset} >= input channels {} (x={x:?})",
                        n.name,
                        x[1]
                    );
                }
                if w[1] <= *wt_ch_offset as usize {
                    bail!(
                        "Node {} (DynamicConv1x1): wt_ch_offset {wt_ch_offset} >= weight channels {} (w={w:?})",
                        n.name,
                        w[1]
                    );
                }
                let w_pitch: usize = w[2..].iter().product();
                let exp_pitch = oc.next_multiple_of(2);
                if w_pitch != exp_pitch {
                    bail!(
                        "Node {} (DynamicConv1x1): weight spatial pitch {w_pitch} != expected {exp_pitch} for oc={oc} (w={w:?})",
                        n.name
                    );
                }
                let x_spatial: usize = x[2..].iter().product();
                let y_spatial: usize = y[2..].iter().product();
                if y[0] != x[0] || y[1] != *oc || y_spatial != x_spatial {
                    bail!(
                        "Node {} (DynamicConv1x1): output shape {y:?} incompatible with x={x:?}, oc={oc}",
                        n.name
                    );
                }
            }

            GraphOp::MatMul { trans_a, trans_b, .. } => {
                check_arity(2, 2, 1)?;
                let a = in_shape(0);
                let b = in_shape(1);
                let y = out_shape(0);
                if a.len() < 2 || b.len() < 2 || y.len() < 2 {
                    bail!(
                        "Node {} (MatMul): expected rank >= 2, got a={a:?}, b={b:?}, y={y:?}",
                        n.name
                    );
                }
                let nd_ok = {
                    let (a_r, a_c) = (a[a.len() - 2], a[a.len() - 1]);
                    let (b_r, b_c) = (b[b.len() - 2], b[b.len() - 1]);
                    let (m, ka) = if *trans_a { (a_c, a_r) } else { (a_r, a_c) };
                    let (kb, n_dim) = if *trans_b { (b_c, b_r) } else { (b_r, b_c) };
                    ka == kb
                        && y[y.len() - 2] == m
                        && y[y.len() - 1] == n_dim
                        && broadcast_shapes(&a[..a.len() - 2], &b[..b.len() - 2]).as_deref()
                            == Some(&y[..y.len() - 2])
                };
                // Also allow flattened 4D spatial MatMul emitted by `NdTo4d` / `MaxSigmoidAttn`:
                // e.g. `[1, K, M]^T @ [1, K, H, W] -> [1, M, H, W]`.
                let flat_ok = {
                    let mat_dims = |sh: &[usize]| -> (usize, usize) {
                        match sh.len() {
                            4 => (sh[1], sh[2] * sh[3]),
                            3 => (sh[1], sh[2]),
                            _ => (sh[0], *sh.last().unwrap_or(&1)),
                        }
                    };
                    let (a0, a1) = mat_dims(a);
                    let (b0, b1) = mat_dims(b);
                    let (y0, y1) = mat_dims(y);
                    let (m, ka) = if *trans_a { (a1, a0) } else { (a0, a1) };
                    let (kb, n_dim) = if *trans_b { (b1, b0) } else { (b0, b1) };
                    a[0] == 1 && b[0] == 1 && y[0] == 1 && ka == kb && y0 == m && y1 == n_dim
                };
                if !nd_ok && !flat_ok {
                    bail!(
                        "Node {} (MatMul): incompatible shapes a={a:?} (trans_a={trans_a}), b={b:?} (trans_b={trans_b}) -> y={y:?}",
                        n.name
                    );
                }
            }

            GraphOp::Gemm { trans_b } => {
                check_arity(2, 3, 1)?;
                let x = in_shape(0);
                let w = in_shape(1);
                let y = out_shape(0);
                if w.len() != 2 || x.len() < 2 || y.len() < 2 {
                    bail!(
                        "Node {} (Gemm): invalid ranks x={x:?}, w={w:?}, y={y:?}",
                        n.name
                    );
                }
                let (k, n_dim) = if *trans_b { (w[1], w[0]) } else { (w[0], w[1]) };
                let x_k_ok = x.last() == Some(&k)
                    || (x.len() == 4 && x[1] * x[2] * x[3] == k);
                let y_n_ok = y.last() == Some(&n_dim)
                    || (y.len() == 4 && y[1] == n_dim && y[2] == 1 && y[3] == 1);
                if !x_k_ok || !y_n_ok || x[0] != y[0] {
                    bail!(
                        "Node {} (Gemm): incompatible shapes x={x:?}, w={w:?} (trans_b={trans_b}), y={y:?}",
                        n.name
                    );
                }
                if n.inputs.len() == 3 {
                    let b = in_shape(2);
                    if b.len() != 1 || (b[0] != n_dim && b[0] != 1) {
                        bail!(
                            "Node {} (Gemm): bias shape {b:?} incompatible with output features {n_dim}",
                            n.name
                        );
                    }
                }
            }

            GraphOp::Transpose { perm } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                let r = x.len();
                if y.len() != r || perm.len() != r {
                    bail!(
                        "Node {} (Transpose): rank mismatch x={x:?}, y={y:?}, perm={perm:?}",
                        n.name
                    );
                }
                let mut seen = vec![false; r];
                for (i, &p) in perm.iter().enumerate() {
                    if p >= r || seen[p] {
                        bail!(
                            "Node {} (Transpose): invalid permutation {perm:?} for rank {r}",
                            n.name
                        );
                    }
                    seen[p] = true;
                    if y[i] != x[p] {
                        bail!(
                            "Node {} (Transpose): output shape {y:?} != transposed x={x:?} with perm={perm:?}",
                            n.name
                        );
                    }
                }
            }

            GraphOp::Reshape { .. } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                let x_elems: usize = x.iter().product();
                let y_elems: usize = y.iter().product();
                if x_elems != y_elems {
                    bail!(
                        "Node {} (Reshape): element count mismatch in={x:?} ({x_elems}) != out={y:?} ({y_elems})",
                        n.name
                    );
                }
            }

            GraphOp::Slice { starts, ends, axes, steps } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if x.len() != y.len() {
                    bail!(
                        "Node {} (Slice): rank mismatch in={x:?}, out={y:?}",
                        n.name
                    );
                }
                if starts.len() != ends.len()
                    || (!axes.is_empty() && axes.len() != starts.len())
                    || (!steps.is_empty() && steps.len() != starts.len())
                {
                    bail!(
                        "Node {} (Slice): mismatched slice spec lengths (starts={}, ends={}, axes={}, steps={})",
                        n.name,
                        starts.len(),
                        ends.len(),
                        axes.len(),
                        steps.len()
                    );
                }
                let mut expected = x.to_vec();
                for i in 0..starts.len() {
                    let ax_raw = axes.get(i).copied().unwrap_or(i as i64) as i32;
                    let ax = norm_axis(ax_raw, x.len())?;
                    let step = steps.get(i).copied().unwrap_or(1);
                    if step == 0 {
                        bail!("Node {} (Slice): zero step on axis {ax}", n.name);
                    }
                    let dim = x[ax] as i64;
                    let mut s = starts[i];
                    let mut e = ends[i];
                    if s < 0 { s += dim; }
                    if e < 0 { e += dim; }
                    let len = if step > 0 {
                        let s = s.clamp(0, dim);
                        let e = e.clamp(0, dim);
                        if e > s { ((e - s - 1) / step + 1) as usize } else { 0 }
                    } else {
                        let s = s.clamp(0, dim - 1);
                        let e = e.clamp(-1, dim - 1);
                        if s > e { ((s - e - 1) / (-step) + 1) as usize } else { 0 }
                    };
                    expected[ax] = len;
                }
                if y != expected.as_slice() {
                    bail!(
                        "Node {} (Slice): output shape {y:?} != expected {expected:?} (in={x:?}, starts={starts:?}, ends={ends:?}, axes={axes:?}, steps={steps:?})",
                        n.name
                    );
                }
            }

            GraphOp::ReduceSum { axis }
            | GraphOp::ReduceMean { axis }
            | GraphOp::ReduceMax { axis }
            | GraphOp::ReduceL2 { axis } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if x.is_empty() {
                    bail!("Node {} ({op_name}): empty input shape", n.name);
                }
                let ax = norm_axis(*axis, x.len())?;
                let mut exp_keep = x.to_vec();
                exp_keep[ax] = 1;
                let mut exp_drop = x.to_vec();
                exp_drop.remove(ax);
                if y != exp_keep.as_slice() && y != exp_drop.as_slice() {
                    bail!(
                        "Node {} ({op_name}): output shape {y:?} != expected {exp_keep:?} (keepdims) or {exp_drop:?} (in={x:?}, axis={axis})",
                        n.name
                    );
                }
            }

            GraphOp::Pad { pads } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                let r = x.len();
                if y.len() != r || pads.len() != 2 * r {
                    bail!(
                        "Node {} (Pad): rank/pads mismatch in={x:?}, out={y:?}, pads={pads:?}",
                        n.name
                    );
                }
                for d in 0..r {
                    let exp = x[d] as i64 + pads[d] + pads[d + r];
                    if exp < 0 || exp as usize != y[d] {
                        bail!(
                            "Node {} (Pad): output shape {y:?} incompatible with in={x:?}, pads={pads:?} on axis {d}",
                            n.name
                        );
                    }
                }
            }

            GraphOp::SpatialCrop2D { y0, x0, h, w } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if x.len() != 4 || y.len() != 4 {
                    bail!(
                        "Node {} (SpatialCrop2D): expected 4D input/output, got in={x:?}, out={y:?}",
                        n.name
                    );
                }
                if y[0] != x[0]
                    || y[1] != x[1]
                    || y[2] != *h as usize
                    || y[3] != *w as usize
                    || *y0 as usize + *h as usize > x[2]
                    || *x0 as usize + *w as usize > x[3]
                {
                    bail!(
                        "Node {} (SpatialCrop2D): crop ({y0}, {x0}, {h}, {w}) incompatible with in={x:?}, out={y:?}",
                        n.name
                    );
                }
            }

            GraphOp::SpatialScatter2D { grid_h, grid_w, tile_h, tile_w } => {
                let n_tiles = (*grid_h as usize) * (*grid_w as usize);
                check_arity(n_tiles, n_tiles, 1)?;
                let y = out_shape(0);
                if y.len() != 4
                    || y[2] != (*grid_h * *tile_h) as usize
                    || y[3] != (*grid_w * *tile_w) as usize
                {
                    bail!(
                        "Node {} (SpatialScatter2D): output shape {y:?} incompatible with grid=[{grid_h}, {grid_w}], tile=[{tile_h}, {tile_w}]",
                        n.name
                    );
                }
                for (i, &tid) in n.inputs.iter().enumerate() {
                    let sh = &self.tensors[tid.0].shape;
                    let exp = [y[0], y[1], *tile_h as usize, *tile_w as usize];
                    if sh.as_slice() != exp {
                        bail!(
                            "Node {} (SpatialScatter2D): input[{i}] shape {sh:?} != expected {exp:?}",
                            n.name
                        );
                    }
                }
            }

            GraphOp::SpatialSlice { start, len } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                let y = out_shape(0);
                if x.len() < 3 || y.len() < 3 || x[0] != y[0] || x[1] != y[1] {
                    bail!(
                        "Node {} (SpatialSlice): incompatible shapes in={x:?}, out={y:?}",
                        n.name
                    );
                }
                let in_sp: usize = x[2..].iter().product();
                let out_sp: usize = y[2..].iter().product();
                if out_sp != *len as usize || *start as usize + *len as usize > in_sp {
                    bail!(
                        "Node {} (SpatialSlice): slice start={start}, len={len} out of bounds for in={x:?} (sp={in_sp}), out={y:?} (sp={out_sp})",
                        n.name
                    );
                }
            }

            GraphOp::Gather { axis, .. } => {
                check_arity(1, 1, 1)?;
                let x = in_shape(0);
                if x.is_empty() {
                    bail!("Node {} (Gather): empty input shape", n.name);
                }
                let _ = norm_axis(*axis, x.len())?;
            }

            GraphOp::Einsum { .. } => {
                check_arity(2, 2, 1)?;
            }

            GraphOp::StftMelLog { .. } => {
                check_arity(5, 5, 1)?;
            }

            GraphOp::BlockTranspose4x4 { .. } => {
                check_arity(3, 3, 1)?;
            }

            GraphOp::AtomTranspose { s_in, dst_pix_offs, .. } => {
                if n.inputs.is_empty() || n.outputs.len() != 1 {
                    bail!(
                        "Node {} (AtomTranspose): expected >=1 inputs and 1 output, got {} inputs, {} outputs",
                        n.name,
                        n.inputs.len(),
                        n.outputs.len()
                    );
                }
                if s_in.len() != n.inputs.len() || dst_pix_offs.len() != n.inputs.len() {
                    bail!(
                        "Node {} (AtomTranspose): s_in.len={} / dst_pix_offs.len={} != inputs.len={}",
                        n.name,
                        s_in.len(),
                        dst_pix_offs.len(),
                        n.inputs.len()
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

fn trim_trailing_ones(s: &[usize]) -> &[usize] {
    let mut end = s.len();
    while end > 2 && s[end - 1] == 1 {
        end -= 1;
    }
    &s[..end]
}

fn broadcast_shapes(a: &[usize], b: &[usize]) -> Option<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![0; rank];
    for i in 0..rank {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        if da == db {
            out[rank - 1 - i] = da;
        } else if da == 1 {
            out[rank - 1 - i] = db;
        } else if db == 1 {
            out[rank - 1 - i] = da;
        } else {
            return None;
        }
    }
    Some(out)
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

    #[test]
    fn define_graph_ops_builders_and_metadata() {
        let mut g = Graph::default();
        let x = g.add_intermediate("x", vec![1, 16, 4, 4], DType::Int8, QuantParam::None);
        let y = g.add_intermediate("y", vec![1, 16, 4, 4], DType::Int8, QuantParam::None);
        let z = g.add_intermediate("z", vec![1, 16, 4, 4], DType::Int8, QuantParam::None);

        let n_relu = g.emit_relu("r0", x, y);
        let n_add = g.emit_add("a0", x, y, z);

        assert_eq!(g.node(n_relu).op.op_name(), "Relu");
        assert!(g.node(n_relu).op.is_elemwise());
        assert!(g.node(n_relu).op.is_layout_preserving());
        assert_eq!(g.node(n_add).op.op_name(), "Add");
        assert_eq!(g.node(n_add).inputs, vec![x, y]);
        assert_eq!(g.node(n_add).outputs, vec![z]);
    }

    fn make_single_op_graph(
        in_shapes: &[Vec<usize>],
        out_shapes: &[Vec<usize>],
        op: GraphOp,
    ) -> Graph {
        let mut g = Graph::default();
        let mut ins = Vec::new();
        for (i, sh) in in_shapes.iter().enumerate() {
            let tid = g.add_tensor(
                format!("in{i}"),
                sh.clone(),
                DType::Int8,
                QuantParam::None,
                TensorRole::Input,
                None,
            );
            g.inputs.push(tid);
            ins.push(tid);
        }
        let mut outs = Vec::new();
        for (i, sh) in out_shapes.iter().enumerate() {
            let tid = g.add_tensor(
                format!("out{i}"),
                sh.clone(),
                DType::Int8,
                QuantParam::None,
                TensorRole::Output,
                None,
            );
            g.outputs.push(tid);
            outs.push(tid);
        }
        g.add_node("test_node".into(), op, ins, outs);
        g
    }

    #[test]
    fn verify_catches_transposed_max_sigmoid_attn_guide_and_accepts_valid() {
        let op = GraphOp::MaxSigmoidAttn {
            m_heads: 4,
            c_head: 32,
            n_text: 80,
            h: 8,
            w: 8,
        };
        // Valid 3D guide [1, 128, 80] and 4D guide [1, 128, 1, 80]
        let g_ok3 = make_single_op_graph(
            &[vec![1, 128, 8, 8], vec![1, 128, 80]],
            &[vec![1, 4, 8, 8]],
            op.clone(),
        );
        assert!(g_ok3.verify().is_ok());

        let g_ok4 = make_single_op_graph(
            &[vec![1, 128, 8, 8], vec![1, 128, 1, 80]],
            &[vec![1, 4, 8, 8]],
            op.clone(),
        );
        assert!(g_ok4.verify().is_ok());

        // Regression case: transposed guide [1, 80, 128] instead of [1, 128, 80]
        let g_bad_guide = make_single_op_graph(
            &[vec![1, 128, 8, 8], vec![1, 80, 128]],
            &[vec![1, 4, 8, 8]],
            op.clone(),
        );
        let err = g_bad_guide.verify().unwrap_err().to_string();
        assert!(err.contains("MaxSigmoidAttn") && err.contains("[1, 80, 128]"), "got: {err}");

        // Bad output channels ([1, 128, 8, 8] instead of [1, 4, 8, 8])
        let g_bad_out = make_single_op_graph(
            &[vec![1, 128, 8, 8], vec![1, 128, 80]],
            &[vec![1, 128, 8, 8]],
            op,
        );
        assert!(g_bad_out.verify().is_err());
    }

    #[test]
    fn verify_conv_and_conv_transpose_shapes() {
        let conv_op = GraphOp::Conv {
            stride: [2, 2],
            pads: [1, 1, 1, 1],
            group: 1,
            dilation: [1, 1],
            act: ActKind::None,
        };
        // Valid 3x3 stride 2 pad 1: [1, 16, 8, 8] -> [1, 32, 4, 4]
        let g_ok = make_single_op_graph(
            &[vec![1, 16, 8, 8], vec![32, 16, 3, 3], vec![32]],
            &[vec![1, 32, 4, 4]],
            conv_op.clone(),
        );
        assert!(g_ok.verify().is_ok());

        // Bad output H/W ([1, 32, 8, 8] instead of [1, 32, 4, 4])
        let g_bad_hw = make_single_op_graph(
            &[vec![1, 16, 8, 8], vec![32, 16, 3, 3], vec![32]],
            &[vec![1, 32, 8, 8]],
            conv_op.clone(),
        );
        assert!(g_bad_hw.verify().is_err());

        // Bad bias shape
        let g_bad_bias = make_single_op_graph(
            &[vec![1, 16, 8, 8], vec![32, 16, 3, 3], vec![16]],
            &[vec![1, 32, 4, 4]],
            conv_op,
        );
        assert!(g_bad_bias.verify().is_err());

        // Valid ConvTranspose 4x4 stride 2 pad 1: [1, 16, 4, 4] -> [1, 8, 8, 8]
        let deconv_op = GraphOp::ConvTranspose {
            stride: [2, 2],
            pads: [1, 1, 1, 1],
            group: 1,
            dilation: [1, 1],
            act: ActKind::None,
        };
        let g_deconv_ok = make_single_op_graph(
            &[vec![1, 16, 4, 4], vec![16, 8, 4, 4], vec![8]],
            &[vec![1, 8, 8, 8]],
            deconv_op.clone(),
        );
        assert!(g_deconv_ok.verify().is_ok());

        let g_deconv_bad = make_single_op_graph(
            &[vec![1, 16, 4, 4], vec![16, 8, 4, 4], vec![8]],
            &[vec![1, 8, 12, 12]],
            deconv_op,
        );
        assert!(g_deconv_bad.verify().is_err());
    }

    #[test]
    fn verify_elemwise_broadcast_concat_split_and_resize() {
        // Valid broadcast Add: [1, 16, 8, 8] + [1, 16, 1, 1] -> [1, 16, 8, 8]
        let g_add_ok = make_single_op_graph(
            &[vec![1, 16, 8, 8], vec![1, 16, 1, 1]],
            &[vec![1, 16, 8, 8]],
            GraphOp::Add,
        );
        assert!(g_add_ok.verify().is_ok());

        // Bad broadcast Add: [1, 16, 8, 8] + [1, 32, 8, 8] -> [1, 16, 8, 8]
        let g_add_bad = make_single_op_graph(
            &[vec![1, 16, 8, 8], vec![1, 32, 8, 8]],
            &[vec![1, 16, 8, 8]],
            GraphOp::Add,
        );
        assert!(g_add_bad.verify().is_err());

        // Bad Concat: sum along axis 1 is 24 != 32 (and 16-aligned sum is 16+16=32 only if non-last is unaligned,
        // so test [1, 16, 8, 8] + [1, 16, 8, 8] -> [1, 48, 8, 8])
        let g_cat_bad = make_single_op_graph(
            &[vec![1, 16, 8, 8], vec![1, 16, 8, 8]],
            &[vec![1, 48, 8, 8]],
            GraphOp::Concat { axis: 1 },
        );
        assert!(g_cat_bad.verify().is_err());

        // Valid Split & bad Split
        let g_split_ok = make_single_op_graph(
            &[vec![1, 32, 8, 8]],
            &[vec![1, 16, 8, 8], vec![1, 16, 8, 8]],
            GraphOp::Split { axis: 1, splits: vec![16, 16] },
        );
        assert!(g_split_ok.verify().is_ok());

        let g_split_bad = make_single_op_graph(
            &[vec![1, 32, 8, 8]],
            &[vec![1, 16, 8, 8], vec![1, 8, 8, 8]],
            GraphOp::Split { axis: 1, splits: vec![16, 8] },
        );
        assert!(g_split_bad.verify().is_err());

        // ResizeNearest valid vs bad
        let g_rsz_ok = make_single_op_graph(
            &[vec![1, 16, 4, 4]],
            &[vec![1, 16, 8, 8]],
            GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 },
        );
        assert!(g_rsz_ok.verify().is_ok());

        let g_rsz_bad = make_single_op_graph(
            &[vec![1, 16, 4, 4]],
            &[vec![1, 16, 16, 8]],
            GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 },
        );
        assert!(g_rsz_bad.verify().is_err());

        // Unary activation bad output shape
        let g_relu_bad = make_single_op_graph(
            &[vec![1, 16, 8, 8]],
            &[vec![1, 16, 4, 4]],
            GraphOp::Relu,
        );
        assert!(g_relu_bad.verify().is_err());

        // Transpose valid vs bad
        let g_tr_ok = make_single_op_graph(
            &[vec![1, 80, 128]],
            &[vec![1, 128, 80]],
            GraphOp::Transpose { perm: vec![0, 2, 1] },
        );
        assert!(g_tr_ok.verify().is_ok());

        let g_tr_bad = make_single_op_graph(
            &[vec![1, 80, 128]],
            &[vec![1, 80, 128]],
            GraphOp::Transpose { perm: vec![0, 2, 1] },
        );
        assert!(g_tr_bad.verify().is_err());
    }

    #[test]
    fn pass_manager_reports_pass_name_when_pass_corrupts_shape() {
        use crate::target::TargetSpec;
        use crate::transformation::passes::{GraphPass, GraphPassManager};

        struct CorruptShapePass;
        impl GraphPass for CorruptShapePass {
            fn name(&self) -> &'static str {
                "CorruptShapePass"
            }
            fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
                let out_tid = graph.outputs[0];
                graph.tensors[out_tid.0].shape = vec![1, 99, 4, 4];
                Ok(true)
            }
        }

        let mut g = make_single_op_graph(
            &[vec![1, 16, 8, 8]],
            &[vec![1, 16, 8, 8]],
            GraphOp::Relu,
        );
        let mut pm = GraphPassManager::new();
        pm.add(CorruptShapePass);
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let err = pm.run(&mut g, &target, false).unwrap_err();
        let msg = format!("{err:#}");
        assert!(
            msg.contains("CorruptShapePass") && msg.contains("[1, 99, 4, 4]"),
            "unexpected error: {msg}"
        );
    }
}
