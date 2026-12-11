#![forbid(unsafe_code)]
//! rknpu2c-open CLI: Offline ONNX-to-RKNN compiler for Rockchip RKNPU.

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

use rknpu2c_open::compile_graph_to_rknn_mixed;
use rknpu2c_open::frontend::onnx::load_onnx_to_graph_with_diag;
use rknpu2c_open::frontend::quantize::CalibMethod;
use rknpu2c_open::target::TargetSpec;

#[derive(Parser, Debug)]
#[command(name = "rknpu2c-open", version, about = "Offline ONNX-to-RKNN compiler for Rockchip RKNPU")]
struct Cli {
    /// Input ONNX model (float or pre-quantized QDQ)
    input: PathBuf,

    /// Output RKNN v1004 model path
    output: PathBuf,

    /// Target Rockchip SoC (rv1126b, rk3576, rk3588)
    #[arg(long, default_value = "rv1126b")]
    soc: String,

    /// Emit exact FP16 I/O
    #[arg(long)]
    fp16_io: bool,

    /// Optional calibration NCHW float32 .npy file
    #[arg(long)]
    cal: Option<PathBuf>,

    /// Activation calibration method for float ONNX inputs (percentile, kl, minmax)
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

    /// Automatically promote the most quantization-sensitive layers to FP16 (`Auto_Hybrid`)
    #[arg(long)]
    auto_hybrid: bool,

    /// Fraction of eligible layers promoted by `--auto-hybrid` (default: 0.25)
    #[arg(long, default_value_t = 0.25)]
    hybrid_ratio: f32,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let target = TargetSpec::from_name(&cli.soc)?;

    let in_shape: Option<Vec<usize>> = cli
        .input_shape
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(|d| d.trim().parse::<usize>())
                .collect::<std::result::Result<Vec<_>, _>>()
        })
        .transpose()?;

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
    )?;

    if cli.dump_ir {
        eprintln!("--- Initial Graph IR ---\n{}", graph.dump());
    }

    let fp16_layers: Vec<String> = cli
        .fp16_layers
        .as_deref()
        .map(|s| {
            s.split(',')
                .map(|x| x.trim().to_string())
                .filter(|x| !x.is_empty())
                .collect()
        })
        .unwrap_or_default();

    compile_graph_to_rknn_mixed(
        &mut graph,
        &target,
        &cli.output,
        cli.fp16_io,
        cli.dump_ir,
        &fp16_layers,
        cli.auto_hybrid,
        cli.hybrid_ratio,
    )?;
    Ok(())
}
