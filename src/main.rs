// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! CLI entry point for the open-source Rockchip NPU compiler (`rknpu2c`).

use anyhow::Result;
use clap::Parser;
use std::path::PathBuf;

use rknpu2c_core::pipeline::compile_graph;
use rknpu2c_quant::cli::{build_compile_options, CommonCompileArgs, ProfileArgs};
use rknpu2c_quant::onnx::load_onnx;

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

    #[command(flatten)]
    common: CommonCompileArgs,

    #[command(flatten)]
    profile: ProfileArgs,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let (target, load_opts, compile_opts) =
        build_compile_options(&cli.input, &cli.output, &cli.common, Some(&cli.profile))?;

    let mut graph = load_onnx(&cli.input, &load_opts)?;
    if cli.common.preprocess.int8_input {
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
    use std::path::Path;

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
        let (_, load, comp) =
            build_compile_options(&cli.input, &cli.output, &cli.common, Some(&cli.profile))
                .unwrap();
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
        let (_, load, comp) =
            build_compile_options(&cli.input, &cli.output, &cli.common, Some(&cli.profile))
                .unwrap();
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
        assert!(
            build_compile_options(&cli.input, &cli.output, &cli.common, Some(&cli.profile))
                .is_err()
        );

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
        assert!(
            build_compile_options(&cli.input, &cli.output, &cli.common, Some(&cli.profile))
                .is_err()
        );
    }
}
