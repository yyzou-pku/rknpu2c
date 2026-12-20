// SPDX-License-Identifier: AGPL-3.0-only
//! Reusable Clap CLI argument groups for ONNX loading, quantization, precision,
//! profiling, and diagnostics shared across `rknpu2c` and downstream compiler CLIs.

use anyhow::{bail, ensure, Result};
use clap::{Args, ValueEnum};
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

use rknpu2c_core::pipeline::CompileOptions;
use rknpu2c_core::target::TargetSpec;

use crate::onnx::LoadOptions;
use crate::quantize::CalibMethod;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub enum PrecisionMode {
    /// Full INT8 quantization (default)
    #[default]
    Int8,
    /// Full-graph FP16 with native FP16 outputs (no calibration required)
    Fp16,
    /// Automatic INT8/FP16 mixed precision using quantization sensitivity
    Hybrid,
}

#[derive(Args, Debug, Clone)]
pub struct CommonCompileArgs {
    /// Target Rockchip SoC (currently supported: rv1126b)
    #[arg(long, default_value = "rv1126b")]
    pub soc: String,

    /// Static/reference input shape override for dynamic ONNX models (e.g. 1,3,640,640)
    #[arg(long, value_name = "N,C,H,W")]
    pub input_shape: Option<String>,

    /// Enable lossless RV1126B hardware weight compression (CNA DCOMP)
    #[arg(long)]
    pub compress_weight: bool,

    #[command(flatten)]
    pub preprocess: PreprocessArgs,

    #[command(flatten)]
    pub precision: PrecisionArgs,

    #[command(flatten)]
    pub quant: QuantArgs,

    #[command(flatten)]
    pub debug: DebugArgs,
}

#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Input Preprocessing")]
pub struct PreprocessArgs {
    /// Per-channel input mean for 3-channel uint8 hardware CNA_CVT normalization (e.g. 123.675,116.28,103.53 or 127.5)
    #[arg(long, value_name = "R,G,B")]
    pub mean: Option<String>,

    /// Per-channel input std for 3-channel uint8 hardware CNA_CVT normalization (e.g. 58.395,57.12,57.375 or 127.5)
    #[arg(long, value_name = "R,G,B")]
    pub std: Option<String>,

    /// Swap RGB -> BGR when decoding image calibration inputs (for OpenCV/PaddleOCR BGR models)
    #[arg(long)]
    pub rgb2bgr: bool,

    /// Keep INT8 normalized input (disable hardware uint8 CNA_CVT while still using --mean/--std for calibration)
    #[arg(long)]
    pub int8_input: bool,
}

#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Precision")]
pub struct PrecisionArgs {
    /// Target compute precision mode
    #[arg(long, value_enum, default_value_t = PrecisionMode::Int8)]
    pub precision: PrecisionMode,

    /// Comma-separated node or output tensor names to force into FP16 mixed precision
    #[arg(long, value_name = "NAMES")]
    pub fp16_layers: Option<String>,

    /// Fraction of eligible layers promoted to FP16 when `--precision hybrid` is enabled (0.0..=1.0)
    #[arg(long, default_value_t = 0.25, value_name = "RATIO")]
    pub hybrid_ratio: f32,
}

#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Quantization & Calibration")]
pub struct QuantArgs {
    /// Calibration source: .npy (f32/u8), .png/.jpg/.bmp, .raw/.bin, directory, or .txt path list
    #[arg(long, value_name = "PATH")]
    pub cal: Option<PathBuf>,

    /// Activation calibration method for float ONNX inputs
    #[arg(long, value_enum, default_value_t = CalibMethod::Percentile)]
    pub cal_method: CalibMethod,

    /// Apply pre-quantization CLE + SmoothQuant channel equalization
    #[arg(long)]
    pub equalize: bool,

    /// Apply Iterative Bias Correction (IBC) on Conv/ConvTranspose/Gemm layers
    #[arg(long)]
    pub ibc: bool,
}

#[derive(Args, Debug, Clone, Default)]
#[command(next_help_heading = "Profiling & Performance Model")]
pub struct ProfileArgs {
    /// Emit zero-instrumentation profiling metadata JSON (defaults to <output>.profile.json)
    #[arg(long, value_name = "PATH")]
    pub profile: Option<Option<PathBuf>>,

    /// Predict performance at this NPU frequency in MHz (implies `--profile`); does not change board clocks
    #[arg(long, value_name = "MHZ")]
    pub npu_mhz: Option<NonZeroU16>,

    /// Write predicted F3 kernel and resource timeline as Perfetto trace JSON
    #[arg(long, value_name = "PATH")]
    pub perfetto: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
#[command(next_help_heading = "Diagnostics & Debug")]
pub struct DebugArgs {
    /// Dump Graph / Engine / Schedule IR after every pass to stderr
    #[arg(long, hide_short_help = true)]
    pub dump_ir: bool,

    /// Save intermediate QDQ ONNX model
    #[arg(long, value_name = "PATH", hide_short_help = true)]
    pub save_qdq: Option<PathBuf>,

    /// Run offline per-layer FP32 vs QDQ sensitivity diagnostic (optionally write JSON report to PATH)
    #[arg(long, value_name = "PATH", hide_short_help = true)]
    pub diag_quant: Option<Option<PathBuf>>,

    /// Dump per-layer FP32 & QDQ `.f32` taps into DIR for `npu-verify --compare-ops`
    #[arg(long, value_name = "DIR", hide_short_help = true)]
    pub dump_taps: Option<PathBuf>,
}

pub fn parse_norm3(s: &str, flag: &str) -> Result<[f32; 3]> {
    let vals: Vec<f32> = s
        .split(',')
        .map(|d| d.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    match vals.as_slice() {
        [v] => Ok([*v, *v, *v]),
        [v0, v1, v2] => Ok([*v0, *v1, *v2]),
        _ => bail!(
            "{flag} expects 1 or 3 comma-separated floats, got {}",
            vals.len()
        ),
    }
}

pub fn parse_shape(s: &str) -> Result<Vec<usize>> {
    s.split(',')
        .map(|d| d.trim().parse::<usize>().map_err(Into::into))
        .collect()
}

pub fn unpack_opt_path(opt: &Option<Option<PathBuf>>) -> (bool, Option<PathBuf>) {
    match opt {
        None => (false, None),
        Some(inner) => (true, inner.clone()),
    }
}

/// Resolve [`CommonCompileArgs`] + optional [`ProfileArgs`] into `(TargetSpec, LoadOptions, CompileOptions)`.
pub fn build_compile_options(
    input: &Path,
    output: &Path,
    common: &CommonCompileArgs,
    profile: Option<&ProfileArgs>,
) -> Result<(TargetSpec, LoadOptions, CompileOptions)> {
    ensure!(
        common.precision.hybrid_ratio > 0.0 && common.precision.hybrid_ratio <= 1.0,
        "--hybrid-ratio must be in (0.0, 1.0], got {}",
        common.precision.hybrid_ratio
    );
    if common.precision.precision == PrecisionMode::Fp16 && common.precision.fp16_layers.is_some() {
        bail!("--fp16-layers cannot be combined with `--precision fp16` (already promotes all eligible ops)");
    }

    let (profile_flag, profile_meta_out) =
        profile.map_or((false, None), |p| unpack_opt_path(&p.profile));
    let npu_mhz = profile.and_then(|p| p.npu_mhz);
    let perfetto = profile.and_then(|p| p.perfetto.clone());
    let emit_profile_meta = profile_flag || npu_mhz.is_some();

    if let Some(path) = &perfetto {
        let mut default_meta = output.as_os_str().to_owned();
        default_meta.push(".profile.json");
        let meta = profile_meta_out
            .as_deref()
            .unwrap_or_else(|| Path::new(&default_meta));
        ensure!(
            path != input && path != output && path != meta,
            "Use a separate Perfetto output path"
        );
    }

    let mut target = TargetSpec::from_name(&common.soc)?;
    if let Some(mhz) = npu_mhz {
        target.npu_mhz = mhz;
    }

    let input_shape = common.input_shape.as_deref().map(parse_shape).transpose()?;
    let input_norm = match (common.preprocess.mean.as_deref(), common.preprocess.std.as_deref()) {
        (None, None) => None,
        (m, s) => {
            let mean = m.map(|x| parse_norm3(x, "--mean")).transpose()?.unwrap_or([0.0; 3]);
            let std = s.map(|x| parse_norm3(x, "--std")).transpose()?.unwrap_or([1.0; 3]);
            Some((mean, std))
        }
    };

    let (diag_flag, diag_out) = unpack_opt_path(&common.debug.diag_quant);
    let auto_hybrid = common.precision.precision == PrecisionMode::Hybrid;

    let load_opts = LoadOptions {
        cal: common.quant.cal.clone(),
        cal_method: common.quant.cal_method,
        save_qdq: common.debug.save_qdq.clone(),
        input_shape,
        diag_quant: diag_flag || auto_hybrid,
        diag_out,
        dump_taps: common.debug.dump_taps.clone(),
        equalize: common.quant.equalize,
        ibc: common.quant.ibc,
        input_norm,
        rgb2bgr: common.preprocess.rgb2bgr,
    };

    let fp16_layers = if common.precision.precision == PrecisionMode::Fp16 {
        vec!["*".to_string()]
    } else {
        common
            .precision
            .fp16_layers
            .as_deref()
            .map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };

    let compile_opts = CompileOptions {
        fp16_io: common.precision.precision == PrecisionMode::Fp16,
        dump_ir: common.debug.dump_ir,
        fp16_layers,
        auto_hybrid,
        hybrid_ratio: common.precision.hybrid_ratio,
        compress_weight: common.compress_weight,
        emit_profile_meta,
        profile_meta_out,
        perfetto,
    };

    Ok((target, load_opts, compile_opts))
}
