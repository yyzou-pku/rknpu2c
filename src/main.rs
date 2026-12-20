// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! CLI entry point for the open-source Rockchip NPU compiler (`rknpu2c`).

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

use rknpu2c::compile_graph_with_outputs;
use rknpu2c::frontend::onnx::load_onnx_to_graph_with_diag;
use rknpu2c::frontend::quantize::CalibMethod;
use rknpu2c::target::TargetSpec;

#[derive(Parser, Debug)]
#[command(name = "rknpu2c", version, about = "Open-source ONNX-to-RKNN compiler for Rockchip NPU")]
struct Cli {
    /// Input ONNX model (float or pre-quantized QDQ)
    input: PathBuf,

    /// Output RKNN v1004 model path
    output: PathBuf,

    /// Target Rockchip SoC (currently supported: rv1126b)
    #[arg(long, default_value = "rv1126b")]
    soc: String,

    /// Compile full model in FP16 precision (promotes all eligible ops to FP16 with native FP16 outputs; no `--cal` required)
    #[arg(long)]
    fp16: bool,

    /// Emit exact FP16 I/O
    #[arg(long)]
    fp16_io: bool,

    /// Optional calibration source: .npy (f32/u8), .png/.jpg/.bmp, .raw/.bin, directory, or .txt path list
    #[arg(long)]
    cal: Option<PathBuf>,

    /// Swap RGB -> BGR when decoding .png/.jpg/.bmp calibration images (for OpenCV/PaddleOCR BGR models)
    #[arg(long)]
    rgb2bgr: bool,

    /// Per-channel input mean for 3-channel uint8 hardware CNA_CVT normalization (e.g. 123.675,116.28,103.53 or 127.5)
    #[arg(long)]
    mean: Option<String>,

    /// Per-channel input std for 3-channel uint8 hardware CNA_CVT normalization (e.g. 58.395,57.12,57.375 or 127.5)
    #[arg(long)]
    std: Option<String>,

    /// Keep INT8 normalized input (disable hardware uint8 CNA_CVT while still using --mean/--std for calibration)
    #[arg(long)]
    int8_input: bool,

    /// Activation calibration method for float ONNX inputs (percentile, kl, mse, minmax)
    #[arg(long, value_enum, default_value_t = CalibMethod::Percentile)]
    cal_method: CalibMethod,

    /// Save intermediate QDQ ONNX model
    #[arg(long)]
    save_qdq: Option<PathBuf>,

    /// Static input shape override for dynamic ONNX models (e.g. 1,3,640,640)
    #[arg(long)]
    input_shape: Option<String>,

    /// Dump IR after each pass to stderr
    #[arg(long)]
    dump_ir: bool,

    /// Run offline per-layer FP32 vs QDQ quantization sensitivity diagnostic
    #[arg(long)]
    diag_quant: bool,

    /// Optional JSON output path for per-layer quantization sensitivity report
    #[arg(long)]
    diag_out: Option<PathBuf>,

    /// Optional directory to dump per-layer FP32 & QDQ `.f32` taps for `npu-verify --compare-ops`
    #[arg(long)]
    dump_taps: Option<PathBuf>,

    /// Apply pre-quantization CLE + SmoothQuant channel equalization
    #[arg(long)]
    equalize: bool,

    /// Apply Iterative Bias Correction (IBC) on Conv/ConvTranspose/Gemm layers
    #[arg(long)]
    ibc: bool,

    /// Comma-separated list of node or output tensor names to run in FP16 mixed precision
    #[arg(long)]
    fp16_layers: Option<String>,

    /// Automatically promote the most quantization-sensitive layers to FP16
    #[arg(long)]
    auto_hybrid: bool,

    /// Fraction of eligible layers promoted by `--auto-hybrid` (default: 0.25)
    #[arg(long, default_value_t = 0.25)]
    hybrid_ratio: f32,

    /// Enable lossless RV1126B hardware weight compression (CNA DCOMP)
    #[arg(long)]
    compress_weight: bool,

    /// Emit zero-instrumentation profiling metadata JSON (<output>.profile.json) alongside the unmodified RKNN model
    #[arg(long)]
    profile: bool,

    /// Predict at this NPU frequency in MHz and emit a profile sidecar. Does not change board clocks.
    #[arg(long)]
    npu_mhz: Option<std::num::NonZeroU16>,

    /// Optional path for the profiling sidecar JSON (defaults to <output>.profile.json)
    #[arg(long)]
    profile_meta: Option<PathBuf>,

    /// Write the predicted F3 kernel and resource timeline as Perfetto trace JSON.
    #[arg(long, value_name = "PATH")]
    perfetto: Option<PathBuf>,
}

fn parse_norm3(s: &str, flag: &str) -> Result<[f32; 3]> {
    let vals: Vec<f32> = s
        .split(',')
        .map(|d| d.trim().parse::<f32>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    match vals.as_slice() {
        [v] => Ok([*v, *v, *v]),
        [v0, v1, v2] => Ok([*v0, *v1, *v2]),
        _ => anyhow::bail!("{flag} expects 1 or 3 comma-separated floats, got {}", vals.len()),
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(path) = &cli.perfetto {
        let mut default_meta = cli.output.as_os_str().to_owned();
        default_meta.push(".profile.json");
        let meta = cli.profile_meta.as_deref().unwrap_or(std::path::Path::new(&default_meta));
        anyhow::ensure!(path != &cli.input && path != &cli.output && path != meta,
            "Use a separate Perfetto output path");
    }
    let mut target = TargetSpec::from_name(&cli.soc)?;
    if let Some(mhz) = cli.npu_mhz {
        target.npu_mhz = mhz;
    }

    let in_shape: Option<Vec<usize>> = cli
        .input_shape
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(|d| d.trim().parse::<usize>())
                .collect::<std::result::Result<Vec<_>, _>>()
        })
        .transpose()?;

    let input_norm = match (cli.mean.as_deref(), cli.std.as_deref()) {
        (None, None) => None,
        (m, s) => {
            let mean = m.map(|x| parse_norm3(x, "--mean")).transpose()?.unwrap_or([0.0; 3]);
            let std = s.map(|x| parse_norm3(x, "--std")).transpose()?.unwrap_or([1.0; 3]);
            Some((mean, std))
        }
    };

    let mut graph = load_onnx_to_graph_with_diag(
        &cli.input,
        cli.cal.as_deref(),
        cli.cal_method,
        cli.save_qdq.as_deref(),
        in_shape.as_deref(),
        cli.diag_quant || cli.auto_hybrid,
        cli.diag_out.as_deref(),
        cli.dump_taps.as_deref(),
        cli.equalize,
        cli.ibc,
        input_norm,
        cli.rgb2bgr,
    )?;
    if cli.int8_input {
        graph.input_norm = None;
    }

    if cli.dump_ir {
        eprintln!("--- Initial Graph IR ---\n{}", graph.dump());
    }

    let fp16_layers: Vec<String> = if cli.fp16 {
        vec!["*".to_string()]
    } else {
        cli.fp16_layers
            .as_deref()
            .map(|s| {
                s.split(',')
                    .map(|x| x.trim().to_string())
                    .filter(|x| !x.is_empty())
                    .collect()
            })
            .unwrap_or_default()
    };
    let fp16_io = cli.fp16_io || cli.fp16;

    compile_graph_with_outputs(
        &mut graph,
        &target,
        &cli.output,
        fp16_io,
        cli.dump_ir,
        &fp16_layers,
        cli.auto_hybrid,
        cli.hybrid_ratio,
        cli.compress_weight,
        cli.profile || cli.npu_mhz.is_some(),
        cli.profile_meta.as_deref(),
        cli.perfetto.as_deref(),
    )?;
    Ok(())
}
