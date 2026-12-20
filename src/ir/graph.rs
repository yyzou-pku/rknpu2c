// SPDX-License-Identifier: AGPL-3.0-only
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

/// Coordinate transformation mode for bilinear `Resize` lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ResizeCoordMode {
    HalfPixel,
    Asymmetric,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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

#[derive(Debug, Clone)]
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
        #[derive(Debug, Clone)]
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
    /// Optional per-channel `(mean, std)` for 3-channel RGB/BGR `uint8` hardware `CNA_CVT` normalization.
    pub input_norm: Option<([f32; 3], [f32; 3])>,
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
}
