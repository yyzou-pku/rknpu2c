// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! CLI entry point for the open-source Rockchip NPU compiler (`rknpu2c`).

use anyhow::{bail, ensure, Result};
use clap::{Args, Parser, ValueEnum};
use std::num::NonZeroU16;
use std::path::{Path, PathBuf};

use rknpu2c::frontend::onnx::{load_onnx, LoadOptions};
use rknpu2c::frontend::quantize::CalibMethod;
use rknpu2c::target::TargetSpec;
use rknpu2c::{compile_graph, CompileOptions};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
enum PrecisionMode {
    /// Full INT8 quantization (default)
    #[default]
    Int8,
    /// Full-graph FP16 with native FP16 outputs (no calibration required)
    Fp16,
    /// Automatic INT8/FP16 mixed precision using quantization sensitivity
    Hybrid,
}

#[derive(Parser, Debug)]
#[command(
    name = "rknpu2c",
    version,
    about = "Open-source ONNX-to-RKNN compiler for Rockchip NPU"
)]
struct Cli {
    /// Input ONNX model (float or pre-quantized QDQ)
    input: PathBuf,

    /// Output RKNN v1004 model path
    output: PathBuf,

    /// Target Rockchip SoC (currently supported: rv1126b)
    #[arg(long, default_value = "rv1126b")]
    soc: String,

    /// Static input shape override for dynamic ONNX models (e.g. 1,3,640,640)
    #[arg(long, value_name = "N,C,H,W")]
    input_shape: Option<String>,

    /// Enable lossless RV1126B hardware weight compression (CNA DCOMP)
    #[arg(long)]
    compress_weight: bool,

    #[command(flatten)]
    preprocess: PreprocessArgs,

    #[command(flatten)]
    precision: PrecisionArgs,

    #[command(flatten)]
    quant: QuantArgs,

    #[command(flatten)]
    profile: ProfileArgs,

    #[command(flatten)]
    debug: DebugArgs,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Input Preprocessing")]
struct PreprocessArgs {
    /// Per-channel input mean for 3-channel uint8 hardware CNA_CVT normalization (e.g. 123.675,116.28,103.53 or 127.5)
    #[arg(long, value_name = "R,G,B")]
    mean: Option<String>,

    /// Per-channel input std for 3-channel uint8 hardware CNA_CVT normalization (e.g. 58.395,57.12,57.375 or 127.5)
    #[arg(long, value_name = "R,G,B")]
    std: Option<String>,

    /// Swap RGB -> BGR when decoding image calibration inputs (for OpenCV/PaddleOCR BGR models)
    #[arg(long)]
    rgb2bgr: bool,

    /// Keep INT8 normalized input (disable hardware uint8 CNA_CVT while still using --mean/--std for calibration)
    #[arg(long)]
    int8_input: bool,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Precision")]
struct PrecisionArgs {
    /// Target compute precision mode
    #[arg(long, value_enum, default_value_t = PrecisionMode::Int8)]
    precision: PrecisionMode,

    /// Comma-separated node or output tensor names to force into FP16 mixed precision
    #[arg(long, value_name = "NAMES")]
    fp16_layers: Option<String>,

    /// Fraction of eligible layers promoted to FP16 when `--precision hybrid` is enabled (0.0..=1.0)
    #[arg(long, default_value_t = 0.25, value_name = "RATIO")]
    hybrid_ratio: f32,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Quantization & Calibration")]
struct QuantArgs {
    /// Calibration source: .npy (f32/u8), .png/.jpg/.bmp, .raw/.bin, directory, or .txt path list
    #[arg(long, value_name = "PATH")]
    cal: Option<PathBuf>,

    /// Activation calibration method for float ONNX inputs
    #[arg(long, value_enum, default_value_t = CalibMethod::Percentile)]
    cal_method: CalibMethod,

    /// Apply pre-quantization CLE + SmoothQuant channel equalization
    #[arg(long)]
    equalize: bool,

    /// Apply Iterative Bias Correction (IBC) on Conv/ConvTranspose/Gemm layers
    #[arg(long)]
    ibc: bool,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Profiling & Performance Model")]
struct ProfileArgs {
    /// Emit zero-instrumentation profiling metadata JSON (defaults to <output>.profile.json)
    #[arg(long, value_name = "PATH")]
    profile: Option<Option<PathBuf>>,

    /// Predict performance at this NPU frequency in MHz (implies `--profile`); does not change board clocks
    #[arg(long, value_name = "MHZ")]
    npu_mhz: Option<NonZeroU16>,

    /// Write predicted F3 kernel and resource timeline as Perfetto trace JSON
    #[arg(long, value_name = "PATH")]
    perfetto: Option<PathBuf>,
}

#[derive(Args, Debug)]
#[command(next_help_heading = "Diagnostics & Debug")]
struct DebugArgs {
    /// Dump Graph / Engine / Schedule IR after every pass to stderr
    #[arg(long, hide_short_help = true)]
    dump_ir: bool,

    /// Save intermediate QDQ ONNX model
    #[arg(long, value_name = "PATH", hide_short_help = true)]
    save_qdq: Option<PathBuf>,

    /// Run offline per-layer FP32 vs QDQ sensitivity diagnostic (optionally write JSON report to PATH)
    #[arg(long, value_name = "PATH", hide_short_help = true)]
    diag_quant: Option<Option<PathBuf>>,

    /// Dump per-layer FP32 & QDQ `.f32` taps into DIR for `npu-verify --compare-ops`
    #[arg(long, value_name = "DIR", hide_short_help = true)]
    dump_taps: Option<PathBuf>,
}

fn parse_norm3(s: &str, flag: &str) -> Result<[f32; 3]> {
    let vals: Vec<f32> = s
        .split(',')
        .map(|d| d.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    match vals.as_slice() {
        [v] => Ok([*v, *v, *v]),
        [v0, v1, v2] => Ok([*v0, *v1, *v2]),
        _ => bail!("{flag} expects 1 or 3 comma-separated floats, got {}", vals.len()),
    }
}

fn parse_shape(s: &str) -> Result<Vec<usize>> {
    s.split(',')
        .map(|d| d.trim().parse::<usize>().map_err(Into::into))
        .collect()
}

fn unpack_opt_path(opt: &Option<Option<PathBuf>>) -> (bool, Option<PathBuf>) {
    match opt {
        None => (false, None),
        Some(inner) => (true, inner.clone()),
    }
}

fn build_options(cli: &Cli) -> Result<(TargetSpec, LoadOptions, CompileOptions)> {
    ensure!(
        cli.precision.hybrid_ratio > 0.0 && cli.precision.hybrid_ratio <= 1.0,
        "--hybrid-ratio must be in (0.0, 1.0], got {}",
        cli.precision.hybrid_ratio
    );
    if cli.precision.precision == PrecisionMode::Fp16 && cli.precision.fp16_layers.is_some() {
        bail!("--fp16-layers cannot be combined with `--precision fp16` (already promotes all eligible ops)");
    }

    let (profile_flag, profile_meta_out) = unpack_opt_path(&cli.profile.profile);
    let emit_profile_meta = profile_flag || cli.profile.npu_mhz.is_some();

    if let Some(path) = &cli.profile.perfetto {
        let mut default_meta = cli.output.as_os_str().to_owned();
        default_meta.push(".profile.json");
        let meta = profile_meta_out
            .as_deref()
            .unwrap_or_else(|| Path::new(&default_meta));
        ensure!(
            path != &cli.input && path != &cli.output && path != meta,
            "Use a separate Perfetto output path"
        );
    }

    let mut target = TargetSpec::from_name(&cli.soc)?;
    if let Some(mhz) = cli.profile.npu_mhz {
        target.npu_mhz = mhz;
    }

    let input_shape = cli.input_shape.as_deref().map(parse_shape).transpose()?;
    let input_norm = match (cli.preprocess.mean.as_deref(), cli.preprocess.std.as_deref()) {
        (None, None) => None,
        (m, s) => {
            let mean = m.map(|x| parse_norm3(x, "--mean")).transpose()?.unwrap_or([0.0; 3]);
            let std = s.map(|x| parse_norm3(x, "--std")).transpose()?.unwrap_or([1.0; 3]);
            Some((mean, std))
        }
    };

    let (diag_flag, diag_out) = unpack_opt_path(&cli.debug.diag_quant);
    let auto_hybrid = cli.precision.precision == PrecisionMode::Hybrid;

    let load_opts = LoadOptions {
        cal: cli.quant.cal.clone(),
        cal_method: cli.quant.cal_method,
        save_qdq: cli.debug.save_qdq.clone(),
        input_shape,
        diag_quant: diag_flag || auto_hybrid,
        diag_out,
        dump_taps: cli.debug.dump_taps.clone(),
        equalize: cli.quant.equalize,
        ibc: cli.quant.ibc,
        input_norm,
        rgb2bgr: cli.preprocess.rgb2bgr,
    };

    let fp16_layers = if cli.precision.precision == PrecisionMode::Fp16 {
        vec!["*".to_string()]
    } else {
        cli.precision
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
        fp16_io: cli.precision.precision == PrecisionMode::Fp16,
        dump_ir: cli.debug.dump_ir,
        fp16_layers,
        auto_hybrid,
        hybrid_ratio: cli.precision.hybrid_ratio,
        compress_weight: cli.compress_weight,
        emit_profile_meta,
        profile_meta_out,
        perfetto: cli.profile.perfetto.clone(),
    };

    Ok((target, load_opts, compile_opts))
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (target, load_opts, compile_opts) = build_options(&cli)?;

    let mut graph = load_onnx(&cli.input, &load_opts)?;
    if cli.preprocess.int8_input {
        graph.input_norm = None;
    }

    if compile_opts.dump_ir {
        eprintln!("--- Initial Graph IR ---\n{}", graph.dump());
    }

    compile_graph(&mut graph, &target, &cli.output, &compile_opts)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_precision_and_optional_path_flags() {
        let cli = Cli::try_parse_from([
            "rknpu2c",
            "in.onnx",
            "out.rknn",
            "--precision",
            "fp16",
            "--profile",
        ])
        .unwrap();
        let (_, load, comp) = build_options(&cli).unwrap();
        assert!(comp.fp16_io);
        assert_eq!(comp.fp16_layers, vec!["*"]);
        assert!(!comp.auto_hybrid);
        assert!(comp.emit_profile_meta);
        assert!(comp.profile_meta_out.is_none());
        assert!(!load.diag_quant);

        let cli = Cli::try_parse_from([
            "rknpu2c",
            "in.onnx",
            "out.rknn",
            "--precision",
            "hybrid",
            "--hybrid-ratio",
            "0.15",
            "--profile",
            "custom.json",
            "--diag-quant",
            "diag.json",
        ])
        .unwrap();
        let (_, load, comp) = build_options(&cli).unwrap();
        assert!(comp.auto_hybrid);
        assert!((comp.hybrid_ratio - 0.15).abs() < 1e-6);
        assert_eq!(comp.profile_meta_out.as_deref(), Some(Path::new("custom.json")));
        assert!(load.diag_quant);
        assert_eq!(load.diag_out.as_deref(), Some(Path::new("diag.json")));
    }

    #[test]
    fn cli_rejects_conflicting_fp16_layers_and_bad_ratio() {
        let cli = Cli::try_parse_from([
            "rknpu2c",
            "in.onnx",
            "out.rknn",
            "--precision",
            "fp16",
            "--fp16-layers",
            "conv0",
        ])
        .unwrap();
        assert!(build_options(&cli).is_err());

        let cli = Cli::try_parse_from([
            "rknpu2c",
            "in.onnx",
            "out.rknn",
            "--precision",
            "hybrid",
            "--hybrid-ratio",
            "1.5",
        ])
        .unwrap();
        assert!(build_options(&cli).is_err());
    }
}
