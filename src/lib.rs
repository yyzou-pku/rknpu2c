// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! Open-source ONNX-to-RKNN compiler library for Rockchip NPU.

pub mod backend;
pub mod frontend;
pub mod ir;
pub mod target;
pub mod transformation;

use anyhow::Result;
use std::path::{Path, PathBuf};

use crate::ir::graph::Graph;
use crate::ir::schedule::ScheduledProgram;
use crate::transformation::analysis::dependency::DependencyGraph;
use crate::transformation::passes::arena_layout::{ArenaLayoutPass, ScratchLayoutPass};
use crate::transformation::passes::sync::{PlanSyncPass, Wait};
use crate::transformation::passes::buffer_alloc::BufferAliasPass;
use crate::transformation::passes::canonicalize::{
    register_canonicalize_passes, register_post_fusion_passes, register_post_precision_passes,
};
use crate::transformation::passes::cna_views::ResolveCnaViewsPass;
use crate::transformation::passes::verify::{
    VerifyArenaPass, VerifyCommandBindingsPass, VerifyCommandChainPass, VerifyCommandFencesPass,
    VerifyCommandLayoutPass, VerifyEnginePass, VerifyGraphInputsPass, VerifyDependenciesPass,
    VerifyLowerableGraphPass, VerifyScheduleResourcesPass, VerifyTasksPass, VerifyWeightsPass,
};
use crate::transformation::passes::fusion::ActivationFusionPass;
use crate::transformation::passes::layout::LayoutPropagationPass;
use crate::transformation::lowering::graph_to_engine::lower_graph_to_engine;
use crate::transformation::passes::lut_canonicalize::LutCanonicalizePass;
use crate::transformation::passes::mixed_precision::MixedPrecisionPass;
use crate::transformation::passes::nbuf_wrb::NbufWrbPass;
use crate::transformation::passes::nd_to_4d::NdTo4dPass;
use crate::transformation::passes::pack_coefs::PackCoefsPass;
use crate::transformation::passes::task_split::TaskSplitPass;
use crate::transformation::passes::weight_compress::WeightCompressPass;
use crate::transformation::passes::{
    CommandPassManager, EnginePassManager, GraphPassManager, SchedulePassManager,
};
use crate::target::TargetSpec;

/// Options controlling the 3-tier compilation pipeline (`Graph IR` -> `Engine IR` -> `Schedule IR` -> RKNN).
#[derive(Clone, Debug)]
pub struct CompileOptions {
    pub fp16_io: bool,
    pub dump_ir: bool,
    pub fp16_layers: Vec<String>,
    pub auto_hybrid: bool,
    pub hybrid_ratio: f32,
    pub compress_weight: bool,
    pub emit_profile_meta: bool,
    pub profile_meta_out: Option<PathBuf>,
    pub perfetto: Option<PathBuf>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            fp16_io: false,
            dump_ir: false,
            fp16_layers: Vec::new(),
            auto_hybrid: false,
            hybrid_ratio: 0.25,
            compress_weight: false,
            emit_profile_meta: false,
            profile_meta_out: None,
            perfetto: None,
        }
    }
}

/// Convenience wrapper for the default 3-tier pass pipeline.
pub fn compile_graph_to_rknn(
    graph: &mut Graph,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    dump_ir: bool,
) -> Result<()> {
    compile_graph(
        graph,
        target,
        out_rknn,
        &CompileOptions {
            fp16_io,
            dump_ir,
            ..Default::default()
        },
    )
}

/// Run the Graph, Engine, Schedule and command passes and export RKNN v1004.
pub fn compile_graph(
    graph: &mut Graph,
    target: &TargetSpec,
    out_rknn: &Path,
    opts: &CompileOptions,
) -> Result<()> {
    // Level 1: Graph IR passes
    let mut gpm = GraphPassManager::new();
    gpm.add(VerifyGraphInputsPass);
    gpm.add(NdTo4dPass);
    register_canonicalize_passes(&mut gpm);
    gpm.add(ActivationFusionPass);
    register_post_fusion_passes(&mut gpm);
    if !opts.fp16_layers.is_empty() || opts.auto_hybrid {
        gpm.add(MixedPrecisionPass::new(
            opts.fp16_layers.iter().cloned(),
            opts.auto_hybrid,
            opts.hybrid_ratio,
            opts.fp16_io,
        ));
    }
    register_post_precision_passes(&mut gpm);
    gpm.add(VerifyLowerableGraphPass);
    gpm.run(graph, target, opts.dump_ir)?;

    // Level 2: Engine IR passes
    let mut eng = lower_graph_to_engine(graph, target, opts.fp16_io)?;
    let mut epm = EnginePassManager::new();
    epm.add(VerifyEnginePass);
    epm.add(LayoutPropagationPass { fp16_io: opts.fp16_io });
    epm.add(VerifyEnginePass);
    epm.add(LutCanonicalizePass);
    epm.add(VerifyEnginePass);
    epm.run(&mut eng, target, opts.dump_ir)?;

    // Level 3: Schedule IR passes
    let mut sched = ScheduledProgram::from_engine(&eng, graph)?;
    let mut spm = SchedulePassManager::new();
    spm.add(ResolveCnaViewsPass);
    spm.add(PackCoefsPass { fp16_io: opts.fp16_io });
    spm.add(VerifyWeightsPass);
    spm.add(BufferAliasPass { fp16_io: opts.fp16_io });
    spm.add(TaskSplitPass);
    spm.add(VerifyTasksPass);
    spm.add(NbufWrbPass);
    spm.add(VerifyTasksPass);
    spm.add(VerifyScheduleResourcesPass);
    if opts.compress_weight {
        spm.add(WeightCompressPass);
        spm.add(VerifyWeightsPass);
    }
    spm.add(ScratchLayoutPass);
    spm.add(PlanSyncPass);
    spm.add(ArenaLayoutPass { fp16_io: opts.fp16_io });
    spm.add(VerifyCommandLayoutPass);
    spm.add(VerifyArenaPass);
    spm.add(VerifyDependenciesPass);
    let analyses = spm.run(&mut sched, target, opts.dump_ir)?;
    let (deps, plan) = analyses.into_commands(sched.scratch_offset)?;

    if let Some(path) = opts.perfetto.as_deref() {
        backend::profile::write_perfetto(&sched, target, out_rknn, path)?;
    }

    // Encode and verify the final command stream.
    if opts.dump_ir {
        deps.dump();
        for (i, wait) in plan.waits.iter().enumerate() {
            if *wait != Wait::None {
                eprintln!("launch {}: PC_SYNC ({wait:?})", i + 1);
            }
        }
    }
    let encoded = backend::emit::encode_commands(&sched, target, opts.fp16_io, &plan)?;
    let mut cpm = CommandPassManager::default();
    cpm.add(VerifyCommandChainPass);
    cpm.add(VerifyCommandFencesPass::new(deps));
    cpm.add(VerifyCommandBindingsPass);
    cpm.run(&sched, &encoded, opts.dump_ir)?;

    backend::emit::serialize_rknn(
        &sched,
        &encoded,
        target,
        out_rknn,
        opts.fp16_io,
        opts.emit_profile_meta,
        opts.profile_meta_out.as_deref(),
    )
}

/// Encode and export an already scheduled program.
pub fn emit_rknn_v1004(
    prog: &ScheduledProgram<'_>,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    emit_profile_meta: bool,
    profile_meta_out: Option<&Path>,
) -> Result<()> {
    // External callers provide final placements without pipeline analysis results.
    let graph = DependencyGraph::build(prog)?.bind(prog)?;
    let plan = PlanSyncPass::plan(&graph);
    let encoded = backend::emit::encode_commands(prog, target, fp16_io, &plan)?;
    let mut cpm = CommandPassManager::default();
    cpm.add(VerifyCommandChainPass);
    cpm.add(VerifyCommandFencesPass::new(graph));
    cpm.add(VerifyCommandBindingsPass);
    cpm.run(prog, &encoded, false)?;

    backend::emit::serialize_rknn(
        prog, &encoded, target, out_rknn, fp16_io, emit_profile_meta, profile_meta_out,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, GraphOp, QuantParam, TensorRole};

    #[test]
    #[ignore]
    fn emit_spatial_slice_silicon_test() {
        let mut g = Graph::default();
        let q = QuantParam::PerTensor {
            scale: 1.0 / 127.0,
            zp: 0,
        };
        let x = g.add_tensor("x".to_string(), vec![1, 48, 1, 320], DType::Int8, q.clone(), TensorRole::Input, None);
        let y = g.add_tensor("y".to_string(), vec![1, 48, 1, 40], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "slice_h3".to_string(),
            GraphOp::SpatialSlice { start: 120, len: 40 },
            vec![x],
            vec![y],
        );
        let target = TargetSpec::from_name("rv1126b").unwrap();
        compile_graph_to_rknn(&mut g, &target, Path::new("/tmp/test_slice.rknn"), false, false).unwrap();
    }

    #[test]
    #[ignore]
    fn emit_i8_fp16_roundtrip_silicon_test() {
        let c: usize = std::env::var("M1_C").ok().and_then(|s| s.parse().ok()).unwrap_or(16);
        let h: usize = std::env::var("M1_H").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let w: usize = std::env::var("M1_W").ok().and_then(|s| s.parse().ok()).unwrap_or(8);
        let mut g = Graph::default();
        let q_in = QuantParam::PerTensor {
            scale: 0.00658898,
            zp: 62,
        };
        let q_out = QuantParam::PerTensor {
            scale: 0.0283294,
            zp: 87,
        };
        let x = g.add_tensor("x".to_string(), vec![1, c, h, w], DType::Int8, q_in, TensorRole::Input, None);
        let mid = g.add_tensor("x_fp16".to_string(), vec![1, c, h, w], DType::Fp16, QuantParam::None, TensorRole::Intermediate, None);
        let y = g.add_tensor("y".to_string(), vec![1, c, h, w], DType::Int8, q_out, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.emit_data_convert("i8_to_fp16", x, mid, DType::Fp16);
        g.emit_data_convert("fp16_to_i8", mid, y, DType::Int8);
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let out_path = std::env::var("M1_OUT_RKNN")
            .expect("set M1_OUT_RKNN to output .rknn path");
        compile_graph_to_rknn(&mut g, &target, Path::new(&out_path), false, false).unwrap();
    }

    #[test]
    #[ignore]
    fn probe_rv1126b_le_lut_silicon_test() {
        use crate::ir::graph::{ActKind, GraphOp, ValueRange};
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 16, 1, 16], DType::Fp16, QuantParam::None, TensorRole::Input, None);
        let mut w_vals = vec![0.0f32; 16 * 16];
        for c in 0..16 {
            w_vals[c * 16 + c] = 1.0;
        }
        let w_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = vec![0.0f32; 16].iter().flat_map(|v| v.to_le_bytes()).collect();
        let wt = g.add_tensor("w".into(), vec![16, 16, 1, 1], DType::Fp32, QuantParam::None, TensorRole::Constant, Some(w_bytes));
        let bt = g.add_tensor("b".into(), vec![16], DType::Fp32, QuantParam::None, TensorRole::Constant, Some(b_bytes));
        let y = g.add_tensor("y".into(), vec![1, 16, 1, 16], DType::Fp16, QuantParam::None, TensorRole::Output, None);
        g.tensors[y.0].qmeta.pre_act_range = Some(ValueRange::new(0.0, 100.0));
        g.tensors[y.0].qmeta.calib_range = Some(ValueRange::new(0.0, 32.0));
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "rsqrt_probe".into(),
            GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                dilation: [1, 1],
                group: 1,
                act: ActKind::rsqrt(1e-5),
            },
            vec![x, wt, bt],
            vec![y],
        );
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let out_path = std::env::var("LE_OUT_RKNN").expect("set LE_OUT_RKNN");
        compile_graph_to_rknn(&mut g, &target, Path::new(&out_path), true, false).unwrap();
    }
}
