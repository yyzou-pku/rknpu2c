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

    #[test]
    #[ignore]
    fn emit_fp16_outcvt_silicon_suite() {
        use crate::ir::graph::{ActKind, GraphOp};
        let suite_dir = PathBuf::from(
            std::env::var("FP16_SUITE_DIR").unwrap_or_else(|_| "/tmp/fp16_outcvt_suite".into()),
        );
        std::fs::create_dir_all(&suite_dir).unwrap();
        let target = TargetSpec::from_name("rv1126b").unwrap();

        struct CaseSpec {
            name: &'static str,
            ic: usize,
            oc: usize,
            h: usize,
            w: usize,
            in_scale: f32,
            in_zp: i32,
            wt_scale: f32,
            out_scale: f32,
            out_zp: i32,
            act: ActKind,
            in_q_fn: Box<dyn Fn(usize, usize, usize) -> i8>,
            wt_q_fn: Box<dyn Fn(usize, usize) -> i8>,
            bias_i32_fn: Box<dyn Fn(usize) -> i32>,
        }

        let cases: Vec<CaseSpec> = vec![
            // 1. Exact zeros: all-zero input (x_q == in_zp)
            CaseSpec {
                name: "zero_input_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.05, in_zp: 0, wt_scale: 0.05, out_scale: 0.05, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|_, _, _| 0),
                wt_q_fn: Box::new(|oc, ic| (((oc * 7 + ic * 3) % 19) as i8) - 9),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 2. Exact zeros: all-zero input with non-zero in_zp, oc=16
            CaseSpec {
                name: "zero_input_c16",
                ic: 16, oc: 16, h: 4, w: 4,
                in_scale: 0.02, in_zp: -17, wt_scale: 0.03, out_scale: 0.05, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|_, _, _| -17),
                wt_q_fn: Box::new(|oc, ic| (((oc * 5 + ic * 11) % 21) as i8) - 10),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 3. Exact zeros: all-zero weights
            CaseSpec {
                name: "zero_weights_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.05, in_zp: 0, wt_scale: 0.05, out_scale: 0.05, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| (((ic * 13 + y * 7 + x * 5) % 80) as i8) - 40),
                wt_q_fn: Box::new(|_, _| 0),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 4. ReLU-clamped zeros + positive normal values
            CaseSpec {
                name: "relu_zeros_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.05, in_zp: 0, wt_scale: 0.05, out_scale: 0.4, out_zp: -128,
                act: ActKind::Relu,
                in_q_fn: Box::new(|ic, y, x| if (y + x) % 2 == 0 { 40 } else { -40 + (ic as i8) }),
                wt_q_fn: Box::new(|oc, ic| if (oc + ic) % 3 == 0 { 30 } else { 20 }),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 5. ReLU-clamped zeros + large positive values (~2000), oc=16
            CaseSpec {
                name: "relu_zeros_large_c16",
                ic: 16, oc: 16, h: 4, w: 4,
                in_scale: 0.5, in_zp: 0, wt_scale: 0.25, out_scale: 16.0, out_zp: -128,
                act: ActKind::Relu,
                in_q_fn: Box::new(|_, y, x| if (y + x) % 2 == 0 { 50 } else { -50 }),
                wt_q_fn: Box::new(|oc, _| 10 + (oc as i8)),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 6. Exact zero channels mixed with large +/-500 channels (no ReLU)
            CaseSpec {
                name: "exact_zero_mixed_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.25, in_zp: 0, wt_scale: 0.25, out_scale: 5.0, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|_, y, x| if x == 0 { 0 } else if (y + x) % 2 == 0 { 40 } else { -40 }),
                wt_q_fn: Box::new(|oc, _| if oc % 3 == 0 { 0 } else { 15 }),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 7. Tiny values (~1e-2..8e-2)
            CaseSpec {
                name: "tiny_values_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.002, in_zp: 0, wt_scale: 0.002, out_scale: 0.001, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| (((ic * 7 + y * 13 + x * 19) % 100) as i8) - 50),
                wt_q_fn: Box::new(|oc, ic| (((oc * 11 + ic * 5) % 80) as i8) - 40),
                bias_i32_fn: Box::new(|oc| (oc as i32 - 3) * 100),
            },
            // 8. Very tiny values (~1e-3..5e-3, tot_sh > 25)
            CaseSpec {
                name: "very_tiny_values_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.0004, in_zp: 0, wt_scale: 0.0004, out_scale: 0.0001, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| (((ic * 9 + y * 17 + x * 23) % 120) as i8) - 60),
                wt_q_fn: Box::new(|oc, ic| (((oc * 13 + ic * 7) % 100) as i8) - 50),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 9. Normal values ([-10, 10]), oc=8
            CaseSpec {
                name: "normal_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.03, in_zp: -5, wt_scale: 0.02, out_scale: 0.1, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| (((ic * 17 + y * 29 + x * 11) % 120) as i8) - 60),
                wt_q_fn: Box::new(|oc, ic| (((oc * 23 + ic * 13) % 90) as i8) - 45),
                bias_i32_fn: Box::new(|oc| (oc as i32 - 4) * 50),
            },
            // 10. Normal values ([-10, 10]), oc=16
            CaseSpec {
                name: "normal_c16",
                ic: 16, oc: 16, h: 4, w: 4,
                in_scale: 0.03, in_zp: 10, wt_scale: 0.02, out_scale: 0.1, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| (((ic * 19 + y * 31 + x * 7) % 120) as i8) - 60),
                wt_q_fn: Box::new(|oc, ic| (((oc * 17 + ic * 11) % 90) as i8) - 45),
                bias_i32_fn: Box::new(|oc| (oc as i32 - 8) * 30),
            },
            // 11. Normal values ([-10, 10]), oc=24 (> 16)
            CaseSpec {
                name: "normal_c24",
                ic: 16, oc: 24, h: 4, w: 4,
                in_scale: 0.03, in_zp: 0, wt_scale: 0.02, out_scale: 0.1, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| (((ic * 19 + y * 31 + x * 7) % 120) as i8) - 60),
                wt_q_fn: Box::new(|oc, ic| (((oc * 17 + ic * 11) % 90) as i8) - 45),
                bias_i32_fn: Box::new(|oc| (oc as i32 - 12) * 30),
            },
            // 12. Large values [35, 120] (Wave 1 Example 2)
            CaseSpec {
                name: "large_35_120_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.05, in_zp: 0, wt_scale: 0.05, out_scale: 1.0, out_zp: -128,
                act: ActKind::None,
                in_q_fn: Box::new(|_, y, x| 35 + ((y * 4 + x) as i8) * 5),
                wt_q_fn: Box::new(|oc, _| 25 + (oc as i8) * 2),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 13. Large values [634, 5392] (Wave 1 Example 1)
            CaseSpec {
                name: "large_634_5392_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.4, in_zp: 0, wt_scale: 0.2, out_scale: 25.0, out_zp: -128,
                act: ActKind::None,
                in_q_fn: Box::new(|_, y, x| 20 + ((y * 4 + x) as i8) * 6),
                wt_q_fn: Box::new(|oc, _| 25 + (oc as i8) * 5),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 14. Large negative & positive values [-5000, 5000], oc=16
            CaseSpec {
                name: "large_neg_pos_5000_c16",
                ic: 16, oc: 16, h: 4, w: 4,
                in_scale: 0.4, in_zp: 0, wt_scale: 0.2, out_scale: 40.0, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|_, y, x| {
                    let v = 25 + ((y * 4 + x) as i8) * 5;
                    if (y + x) % 2 == 0 { v } else { -v }
                }),
                wt_q_fn: Box::new(|oc, _| 20 + (oc as i8) * 3),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 15. Large negative & positive values [-5000, 5000], oc=24 (> 16)
            CaseSpec {
                name: "large_neg_pos_5000_c24",
                ic: 16, oc: 24, h: 4, w: 4,
                in_scale: 0.4, in_zp: 0, wt_scale: 0.2, out_scale: 70.0, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|_, y, x| {
                    let v = 25 + ((y * 4 + x) as i8) * 5;
                    if (y + x) % 2 == 0 { v } else { -v }
                }),
                wt_q_fn: Box::new(|oc, _| 20 + ((oc % 16) as i8) * 3),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 16. Small fp_ratio (~6e-4) with large acc -> outputs ~[-300, 300]
            CaseSpec {
                name: "large_small_scale_c8",
                ic: 32, oc: 8, h: 4, w: 4,
                in_scale: 0.025, in_zp: 0, wt_scale: 0.025, out_scale: 3.0, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|_, y, x| if (y + x) % 2 == 0 { 100 } else { -100 }),
                wt_q_fn: Box::new(|oc, _| 80 + (oc as i8) * 5),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 17. Edge case: acc in {-1, 0, +1} with small fp_ratio (verifies acc=-1 never cancels offset=1 -> +Inf)
            CaseSpec {
                name: "neg1_acc_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.025, in_zp: 0, wt_scale: 0.025, out_scale: 0.01, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| {
                    if ic == 0 {
                        match (y * 4 + x) % 3 {
                            0 => -1,
                            1 => 0,
                            _ => 1,
                        }
                    } else {
                        0
                    }
                }),
                wt_q_fn: Box::new(|_, ic| if ic == 0 { 1 } else { 0 }),
                bias_i32_fn: Box::new(|_| 0),
            },
            // 18. Very tiny values (~1e-3) mixed with exact zeros and acc = -1 (tot_sh = 37)
            CaseSpec {
                name: "very_tiny_zeros_c8",
                ic: 16, oc: 8, h: 4, w: 4,
                in_scale: 0.0004, in_zp: 0, wt_scale: 0.0004, out_scale: 0.0001, out_zp: 0,
                act: ActKind::None,
                in_q_fn: Box::new(|ic, y, x| {
                    if x == 0 {
                        0
                    } else if x == 1 {
                        if ic == 0 { -1 } else { 0 }
                    } else {
                        (((ic * 9 + y * 17 + x * 23) % 120) as i8) - 60
                    }
                }),
                wt_q_fn: Box::new(|oc, ic| if ic == 0 { 1 } else { (((oc * 13 + ic * 7) % 100) as i8) - 50 }),
                bias_i32_fn: Box::new(|_| 0),
            },
        ];

        let mut manifest_entries = Vec::new();
        for c in &cases {
            let mut g = Graph::default();
            let q_in = QuantParam::PerTensor { scale: c.in_scale, zp: c.in_zp };
            let q_wt = QuantParam::PerTensor { scale: c.wt_scale, zp: 0 };
            let q_out = QuantParam::PerTensor { scale: c.out_scale, zp: c.out_zp };

            let mut wt_bytes = vec![0u8; c.oc * c.ic];
            for oc in 0..c.oc {
                for ic in 0..c.ic {
                    wt_bytes[oc * c.ic + ic] = (c.wt_q_fn)(oc, ic) as u8;
                }
            }
            let mut bias_bytes = Vec::with_capacity(c.oc * 4);
            let mut biases = Vec::with_capacity(c.oc);
            for oc in 0..c.oc {
                let b = (c.bias_i32_fn)(oc);
                biases.push(b);
                bias_bytes.extend_from_slice(&b.to_le_bytes());
            }

            let x = g.add_tensor("x".into(), vec![1, c.ic, c.h, c.w], DType::Int8, q_in, TensorRole::Input, None);
            let w = g.add_tensor("w".into(), vec![c.oc, c.ic, 1, 1], DType::Int8, q_wt, TensorRole::Constant, Some(wt_bytes.clone()));
            let b = g.add_tensor("b".into(), vec![c.oc], DType::Int32, QuantParam::PerTensor { scale: c.in_scale * c.wt_scale, zp: 0 }, TensorRole::Constant, Some(bias_bytes));
            let y = g.add_tensor("y".into(), vec![1, c.oc, c.h, c.w], DType::Int8, q_out, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "conv".into(),
                GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], dilation: [1, 1], group: 1, act: c.act },
                vec![x, w, b],
                vec![y],
            );

            let rknn_path = suite_dir.join(format!("{}.rknn", c.name));
            compile_graph_to_rknn(&mut g, &target, &rknn_path, true, false).unwrap();

            // Generate input f32 (exact quantized grid points) and QDQ golden f32
            let mut in_f32 = vec![0.0f32; c.ic * c.h * c.w];
            let mut in_q = vec![0i32; c.ic * c.h * c.w];
            for ic in 0..c.ic {
                for y_i in 0..c.h {
                    for x_i in 0..c.w {
                        let q = (c.in_q_fn)(ic, y_i, x_i) as i32;
                        let idx = (ic * c.h + y_i) * c.w + x_i;
                        in_q[idx] = q;
                        in_f32[idx] = (q - c.in_zp) as f32 * c.in_scale;
                    }
                }
            }
            let mut out_f32 = vec![0.0f32; c.oc * c.h * c.w];
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let mut zero_cnt = 0usize;
            for oc in 0..c.oc {
                for y_i in 0..c.h {
                    for x_i in 0..c.w {
                        let mut acc: i64 = biases[oc] as i64;
                        for ic in 0..c.ic {
                            let xq = in_q[(ic * c.h + y_i) * c.w + x_i] - c.in_zp;
                            let wq = (wt_bytes[oc * c.ic + ic] as i8) as i32;
                            acc += (xq as i64) * (wq as i64);
                        }
                        let mut v = (acc as f64 * c.in_scale as f64 * c.wt_scale as f64) as f32;
                        if c.act == ActKind::Relu && v < 0.0 {
                            v = 0.0;
                        }
                        if v == 0.0 {
                            zero_cnt += 1;
                        }
                        min_v = min_v.min(v);
                        max_v = max_v.max(v);
                        out_f32[(oc * c.h + y_i) * c.w + x_i] = v;
                    }
                }
            }
            let fp_ratio = (c.in_scale as f64) * (c.wt_scale as f64);
            eprintln!(
                "  {:<26} oc={:>2} fp_ratio={:.6e} range=[{:.4}, {:.4}] zeros={}",
                c.name, c.oc, fp_ratio, min_v, max_v, zero_cnt
            );

            let write_f32 = |p: PathBuf, data: &[f32]| {
                let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(p, bytes).unwrap();
            };
            write_f32(suite_dir.join(format!("{}.in.f32", c.name)), &in_f32);
            write_f32(suite_dir.join(format!("{}.qdq.f32", c.name)), &out_f32);
            write_f32(suite_dir.join(format!("{}.fp32.f32", c.name)), &out_f32);

            manifest_entries.push(format!(
                r#"    {{
      "name": "{}",
      "category": "fp16_outcvt",
      "rknn": "{}.rknn",
      "input": "{}.in.f32",
      "fp32_golden": "{}.fp32.f32",
      "qdq_golden": "{}.qdq.f32",
      "in_shape": [1, {}, {}, {}],
      "out_shape": [1, {}, {}, {}],
      "fp16_io": true,
      "min_cos_qdq": 0.995,
      "min_cos_fp32": 0.995
    }}"#,
                c.name, c.name, c.name, c.name, c.name,
                c.ic, c.h, c.w, c.oc, c.h, c.w
            ));
        }

        let manifest = format!("{{\n  \"cases\": [\n{}\n  ]\n}}\n", manifest_entries.join(",\n"));
        std::fs::write(suite_dir.join("manifest.json"), manifest).unwrap();
    }

    #[test]
    fn compile_e2e_open_lowering_regressions() {
        use crate::ir::graph::{ActKind, GraphOp};
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let tmp = std::env::temp_dir().join("rknpu2c_test_open_lowering");
        std::fs::create_dir_all(&tmp).unwrap();

        // 1. 3-ch input feeding both Conv(3x3 s=1) and Concat(Conv(x), x)
        {
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
            let x = g.add_tensor("x".into(), vec![1, 3, 16, 16], DType::Int8, q.clone(), TensorRole::Input, None);
            let w = g.add_weight_i8("w", vec![16, 3, 3, 3], vec![0.02; 16], vec![10u8; 16 * 3 * 9]);
            let b = g.add_zero_bias("b", 0.05, &vec![0.02; 16]);
            let c_out = g.add_tensor("c_out".into(), vec![1, 16, 16, 16], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let y = g.add_tensor("y".into(), vec![1, 19, 16, 16], DType::Int8, q, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "conv".into(),
                GraphOp::Conv { stride: [1, 1], pads: [1, 1, 1, 1], dilation: [1, 1], group: 1, act: ActKind::None },
                vec![x, w, b],
                vec![c_out],
            );
            g.add_node("concat".into(), GraphOp::Concat { axis: 1 }, vec![c_out, x], vec![y]);
            compile_graph_to_rknn(&mut g, &target, &tmp.join("concat_rgb.rknn"), false, false)
                .expect("Concat(Conv(x), x) on 3-ch input should compile cleanly");
        }

        // 2. Zero-range Relu with collapsed out_scale = 1e-7 (triggers conv_scale > 32767)
        {
            let mut g = Graph::default();
            let q_in = QuantParam::PerTensor { scale: 0.5, zp: 0 };
            let q_out = QuantParam::PerTensor { scale: 1e-7, zp: -128 };
            let x = g.add_tensor("x".into(), vec![1, 16, 4, 4], DType::Int8, q_in, TensorRole::Input, None);
            let w = g.add_weight_i8("w", vec![16, 16, 1, 1], vec![0.02; 16], vec![10u8; 16 * 16]);
            let b = g.add_zero_bias("b", 0.5, &vec![0.02; 16]);
            let y = g.add_tensor("y".into(), vec![1, 16, 4, 4], DType::Int8, q_out, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "conv_relu".into(),
                GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], dilation: [1, 1], group: 1, act: ActKind::Relu },
                vec![x, w, b],
                vec![y],
            );
            compile_graph_to_rknn(&mut g, &target, &tmp.join("zero_relu.rknn"), false, false)
                .expect("Collapsed zero-range Relu should compile cleanly");
        }

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore]
    fn emit_open_lowering_silicon_suite() {
        use crate::ir::graph::{ActKind, GraphOp};
        let suite_dir = PathBuf::from(
            std::env::var("OPEN_LOWERING_SUITE_DIR")
                .unwrap_or_else(|_| "/tmp/open_lowering_suite".into()),
        );
        std::fs::create_dir_all(&suite_dir).unwrap();
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let write_f32 = |p: PathBuf, data: &[f32]| {
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(p, bytes).unwrap();
        };
        let mut manifest_entries = Vec::new();

        // 1. Prime-dim GlobalAveragePool cases: 47x51, 37x41, 43x1
        for &(name, c, h, w, in_zp) in &[
            ("gap_47x51_c16", 16usize, 47usize, 51usize, 0i32),
            ("gap_37x41_c16", 16, 37, 41, -15),
            ("gap_43x1_c16", 16, 43, 1, 10),
        ] {
            let in_scale = 0.04f32;
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: in_scale, zp: in_zp };
            let x = g.add_tensor("x".into(), vec![1, c, h, w], DType::Int8, q.clone(), TensorRole::Input, None);
            let y = g.add_tensor("y".into(), vec![1, c, 1, 1], DType::Int8, q, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node("gap".into(), GraphOp::GlobalAvgPool, vec![x], vec![y]);
            compile_graph_to_rknn(&mut g, &target, &suite_dir.join(format!("{name}.rknn")), false, false).unwrap();

            let mut in_f32 = vec![0.0f32; c * h * w];
            let mut out_f32 = vec![0.0f32; c];
            for ch in 0..c {
                let mut sum = 0.0f64;
                for yi in 0..h {
                    for xi in 0..w {
                        // Vary per-channel mean + spatial pattern so cosine is meaningful
                        let qv = (((ch * 13 + yi * 7 + xi * 5) % 100) as i32 - 50 + (ch as i32 - 8) * 4)
                            .clamp(-120, 120);
                        let v = (qv - in_zp) as f32 * in_scale;
                        in_f32[(ch * h + yi) * w + xi] = v;
                        sum += v as f64;
                    }
                }
                out_f32[ch] = (sum / ((h * w) as f64)) as f32;
            }
            write_f32(suite_dir.join(format!("{name}.in.f32")), &in_f32);
            write_f32(suite_dir.join(format!("{name}.qdq.f32")), &out_f32);
            write_f32(suite_dir.join(format!("{name}.fp32.f32")), &out_f32);
            manifest_entries.push(format!(
                r#"    {{
      "name": "{name}",
      "category": "prime_gap",
      "rknn": "{name}.rknn",
      "input": "{name}.in.f32",
      "fp32_golden": "{name}.fp32.f32",
      "qdq_golden": "{name}.qdq.f32",
      "in_shape": [1, {c}, {h}, {w}],
      "out_shape": [1, {c}, 1, 1],
      "fp16_io": false,
      "min_cos_qdq": 0.995,
      "min_cos_fp32": 0.995
    }}"#
            ));
        }

        // 2. 3-channel input Concat(Conv(x), x)
        {
            let name = "concat_conv_rgb_3ch";
            let (ic, oc, h, w) = (3usize, 16usize, 16usize, 16usize);
            let in_scale = 0.04f32;
            let wt_scale = 0.02f32;
            let out_scale = 0.04f32;
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: in_scale, zp: 0 };
            let mut wt_bytes = vec![0u8; oc * ic * 9];
            for o in 0..oc {
                for i in 0..ic {
                    for k in 0..9 {
                        let v = (((o * 11 + i * 7 + k * 5) % 41) as i8) - 20;
                        wt_bytes[(o * ic + i) * 9 + k] = v as u8;
                    }
                }
            }
            let x = g.add_tensor("x".into(), vec![1, ic, h, w], DType::Int8, q.clone(), TensorRole::Input, None);
            let w_tid = g.add_weight_i8("w", vec![oc, ic, 3, 3], vec![wt_scale; oc], wt_bytes.clone());
            let b_tid = g.add_zero_bias("b", in_scale, &vec![wt_scale; oc]);
            let c_out = g.add_tensor("c_out".into(), vec![1, oc, h, w], DType::Int8, q.clone(), TensorRole::Intermediate, None);
            let y = g.add_tensor("y".into(), vec![1, oc + ic, h, w], DType::Int8, q, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "conv".into(),
                GraphOp::Conv { stride: [1, 1], pads: [1, 1, 1, 1], dilation: [1, 1], group: 1, act: ActKind::None },
                vec![x, w_tid, b_tid],
                vec![c_out],
            );
            g.add_node("concat".into(), GraphOp::Concat { axis: 1 }, vec![c_out, x], vec![y]);
            compile_graph_to_rknn(&mut g, &target, &suite_dir.join(format!("{name}.rknn")), false, false).unwrap();

            let mut in_q = vec![0i32; ic * h * w];
            let mut in_f32 = vec![0.0f32; ic * h * w];
            for i in 0..ic {
                for yi in 0..h {
                    for xi in 0..w {
                        let qv = (((i * 29 + yi * 11 + xi * 7) % 81) as i32) - 40;
                        let idx = (i * h + yi) * w + xi;
                        in_q[idx] = qv;
                        in_f32[idx] = qv as f32 * in_scale;
                    }
                }
            }
            let mut out_f32 = vec![0.0f32; (oc + ic) * h * w];
            for o in 0..oc {
                for yi in 0..h {
                    for xi in 0..w {
                        let mut acc = 0i64;
                        for i in 0..ic {
                            for ky in 0..3isize {
                                for kx in 0..3isize {
                                    let sy = yi as isize + ky - 1;
                                    let sx = xi as isize + kx - 1;
                                    if sy >= 0 && sy < h as isize && sx >= 0 && sx < w as isize {
                                        let xq = in_q[(i * h + sy as usize) * w + sx as usize];
                                        let wq = (wt_bytes[(o * ic + i) * 9 + (ky as usize) * 3 + kx as usize] as i8) as i32;
                                        acc += (xq as i64) * (wq as i64);
                                    }
                                }
                            }
                        }
                        let v = (acc as f64 * in_scale as f64 * wt_scale as f64) as f32;
                        let qv = (v / out_scale).round().clamp(-128.0, 127.0);
                        out_f32[(o * h + yi) * w + xi] = qv * out_scale;
                    }
                }
            }
            for i in 0..ic {
                for yi in 0..h {
                    for xi in 0..w {
                        out_f32[((oc + i) * h + yi) * w + xi] = in_f32[(i * h + yi) * w + xi];
                    }
                }
            }
            write_f32(suite_dir.join(format!("{name}.in.f32")), &in_f32);
            write_f32(suite_dir.join(format!("{name}.qdq.f32")), &out_f32);
            write_f32(suite_dir.join(format!("{name}.fp32.f32")), &out_f32);
            manifest_entries.push(format!(
                r#"    {{
      "name": "{name}",
      "category": "concat_3ch_rgb",
      "rknn": "{name}.rknn",
      "input": "{name}.in.f32",
      "fp32_golden": "{name}.fp32.f32",
      "qdq_golden": "{name}.qdq.f32",
      "in_shape": [1, {ic}, {h}, {w}],
      "out_shape": [1, {}, {h}, {w}],
      "fp16_io": false,
      "min_cos_qdq": 0.995,
      "min_cos_fp32": 0.995
    }}"#,
                oc + ic
            ));
        }

        // 3. Zero-range Relu (strictly negative Conv output into Relu, both collapsed 1e-7 scale and PTQ-quantized)
        {
            let name = "zero_range_relu_collapsed_scale";
            let (ic, oc, h, w) = (16usize, 16usize, 4usize, 4usize);
            let in_scale = 0.5f32;
            let wt_scale = 0.02f32;
            let out_scale = 1e-7f32;
            let mut g = Graph::default();
            let q_in = QuantParam::PerTensor { scale: in_scale, zp: 0 };
            let q_out = QuantParam::PerTensor { scale: out_scale, zp: -128 };
            let x = g.add_tensor("x".into(), vec![1, ic, h, w], DType::Int8, q_in, TensorRole::Input, None);
            // Positive weights + strictly negative input => strictly negative pre-Relu => exact 0.0 output
            let w_tid = g.add_weight_i8("w", vec![oc, ic, 1, 1], vec![wt_scale; oc], vec![10u8; oc * ic]);
            let b_tid = g.add_zero_bias("b", in_scale, &vec![wt_scale; oc]);
            let y = g.add_tensor("y".into(), vec![1, oc, h, w], DType::Int8, q_out, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "conv_relu".into(),
                GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], dilation: [1, 1], group: 1, act: ActKind::Relu },
                vec![x, w_tid, b_tid],
                vec![y],
            );
            compile_graph_to_rknn(&mut g, &target, &suite_dir.join(format!("{name}.rknn")), false, false).unwrap();

            let in_f32: Vec<f32> = (0..ic * h * w).map(|i| -((i % 20 + 5) as f32) * in_scale).collect();
            let out_f32 = vec![0.0f32; oc * h * w];
            write_f32(suite_dir.join(format!("{name}.in.f32")), &in_f32);
            write_f32(suite_dir.join(format!("{name}.qdq.f32")), &out_f32);
            write_f32(suite_dir.join(format!("{name}.fp32.f32")), &out_f32);
            manifest_entries.push(format!(
                r#"    {{
      "name": "{name}",
      "category": "zero_range_relu",
      "rknn": "{name}.rknn",
      "input": "{name}.in.f32",
      "fp32_golden": "{name}.fp32.f32",
      "qdq_golden": "{name}.qdq.f32",
      "in_shape": [1, {ic}, {h}, {w}],
      "out_shape": [1, {oc}, {h}, {w}],
      "fp16_io": false,
      "min_cos_qdq": 0.995,
      "min_cos_fp32": 0.995
    }}"#
            ));
        }

        let manifest = format!("{{\n  \"cases\": [\n{}\n  ]\n}}\n", manifest_entries.join(",\n"));
        std::fs::write(suite_dir.join("manifest.json"), manifest).unwrap();
    }
}
