//! rknpu2c-open: Offline ONNX-to-RKNN compiler for Rockchip RKNPU.

mod backend;
mod frontend;
mod ir;
mod pass;
mod target;

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

use crate::backend::compile::compile_graph_pure_rust;
use crate::frontend::onnx::load_onnx_to_graph;
use crate::pass::canonicalize::CanonicalizePass;
use crate::pass::fusion::ActivationFusionPass;
use crate::pass::layout::LayoutPropagationPass;
use crate::pass::lower_engine::lower_graph_to_engine;
use crate::pass::{EnginePassManager, GraphPassManager};
use crate::target::TargetSpec;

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

    /// Save intermediate QDQ ONNX model
    #[arg(long)]
    save_qdq: Option<PathBuf>,

    /// Static input shape override for dynamic ONNX models (e.g. 1,3,640,640)
    #[arg(long)]
    input_shape: Option<String>,

    /// Dump Graph IR after each pass to stderr
    #[arg(long)]
    dump_ir: bool,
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

    let mut graph = load_onnx_to_graph(
        &cli.input,
        cli.cal.as_deref(),
        cli.save_qdq.as_deref(),
        in_shape.as_deref(),
    )?;

    if cli.dump_ir {
        eprintln!("--- Initial Graph IR ---\n{}", graph.dump());
    }

    let mut gpm = GraphPassManager::new();
    gpm.add(CanonicalizePass);
    gpm.add(ActivationFusionPass);
    gpm.run(&mut graph, &target, cli.dump_ir)?;

    let mut eng = lower_graph_to_engine(&graph, &target, cli.fp16_io)?;
    let mut epm = EnginePassManager::new();
    epm.add(LayoutPropagationPass { fp16_io: cli.fp16_io });
    epm.run(&mut eng, &target, cli.dump_ir)?;

    compile_graph_pure_rust(&graph, &target, &cli.output, cli.fp16_io, true)?;
    Ok(())
}
