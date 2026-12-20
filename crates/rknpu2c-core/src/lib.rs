// SPDX-License-Identifier: AGPL-3.0-only
#![forbid(unsafe_code)]
//! Core IR, hardware target specs, transformation passes, verifiers, and RV1126B F3
//! backend primitives for `rknpu2c`.
//!
//! This crate intentionally contains **only** standalone building blocks (IRs, passes,
//! analyses, verifiers, and command encoders). End-to-end compilation pipelines live
//! in consumer crates such as the `rknpu2c` CLI binary or `rknpu2c-plan`.

pub mod backend;
pub mod ir;
pub mod pipeline;
pub mod target;
pub mod transformation;

pub use pipeline::{compile_graph, CompileOptions};

use anyhow::Result;
use std::path::Path;

use crate::ir::schedule::ScheduledProgram;
use crate::target::TargetSpec;
use crate::transformation::analysis::dependency::DependencyGraph;
use crate::transformation::passes::sync::PlanSyncPass;
use crate::transformation::passes::verify::{
    VerifyCommandBindingsPass, VerifyCommandChainPass, VerifyCommandFencesPass,
};
use crate::transformation::passes::CommandPassManager;

/// Encode, verify, and export an already-scheduled program directly to an RKNN v1004 file.
pub fn emit_rknn_v1004(
    prog: &ScheduledProgram<'_>,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    emit_profile_meta: bool,
    profile_meta_out: Option<&Path>,
) -> Result<()> {
    let graph = DependencyGraph::build(prog)?.bind(prog)?;
    let plan = PlanSyncPass::plan(&graph);
    let encoded = backend::emit::encode_commands(prog, target, fp16_io, &plan)?;
    let mut cpm = CommandPassManager::default();
    cpm.add(VerifyCommandChainPass);
    cpm.add(VerifyCommandFencesPass::new(graph));
    cpm.add(VerifyCommandBindingsPass);
    cpm.run(prog, &encoded, false)?;

    backend::emit::serialize_rknn(
        prog,
        &encoded,
        target,
        out_rknn,
        fp16_io,
        emit_profile_meta,
        profile_meta_out,
    )
}

#[cfg(test)]
pub(crate) fn compile_graph_to_rknn(
    graph: &mut crate::ir::graph::Graph,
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

#[cfg(test)]
mod resident_tests {
    use super::*;
    use crate::backend::coefs::align_up;
    use crate::backend::emit::encode_commands_resident;
    use crate::ir::graph::{ActKind, DType, Graph, GraphOp, QuantParam, TensorRole};
    use crate::ir::schedule::{ParamBuf, ALIGN_ARENA};
    use crate::transformation::lowering::graph_to_engine::lower_graph_to_engine;
    use crate::transformation::passes::pack_coefs::{PrepackedCoefs, PrepackedWeight};
    use crate::transformation::passes::{
        register_command_verify_passes, register_engine_passes, register_graph_passes,
        register_resident_schedule_passes, EnginePassManager, GraphPassManager,
        SchedulePassManager,
    };

    #[test]
    fn resident_layout_with_prepacked_weights_and_single_pass_emit_passes_all_verifiers() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let q = QuantParam::PerTensor { scale: 1.0 / 64.0, zp: 0 };
        let wq = QuantParam::PerChannel {
            axis: 0,
            scales: vec![1.0 / 64.0; 16],
            zps: vec![0; 16],
        };
        let bq = QuantParam::PerChannel {
            axis: 0,
            scales: vec![1.0 / 4096.0; 16],
            zps: vec![0; 16],
        };

        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 16, 16, 16], DType::Int8, q.clone(), TensorRole::Input, None);
        let w = g.add_tensor("conv0_w".into(), vec![16, 16, 1, 1], DType::Int8, wq, TensorRole::Constant, Some(vec![1u8; 256]));
        let b = g.add_tensor("conv0_b".into(), vec![16], DType::Int32, bq, TensorRole::Constant, Some(vec![0u8; 64]));
        let mid = g.add_tensor("mid".into(), vec![1, 16, 16, 16], DType::Int8, q.clone(), TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![1, 16, 1, 1], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "conv0".into(),
            GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::Relu },
            vec![x, w, b],
            vec![mid],
        );
        g.add_node("gap".into(), GraphOp::GlobalAvgPool, vec![mid], vec![y]);

        let mut gpm = GraphPassManager::new();
        register_graph_passes(&mut gpm, None);
        gpm.run(&mut g, &target, false).unwrap();

        let mut eng = lower_graph_to_engine(&g, &target, false).unwrap();
        let mut epm = EnginePassManager::new();
        register_engine_passes(&mut epm, false);
        epm.run(&mut eng, &target, false).unwrap();

        // Resident bank: [0..256) = prepacked 16x16 1x1 conv0_w (256B), [256..65792) = uniform pool.
        let conv0_len = 256usize; // 16*16*1*1 = 256B on F3 CNA fetch_bytes
        let uniform_off = align_up(conv0_len, ALIGN_ARENA) as u32;
        let uniform_cap = 64 * 1024usize;
        let resident_size = uniform_off + uniform_cap as u32;

        let mut prepacked = PrepackedCoefs {
            weights: Default::default(),
            uniform_pool: Some((uniform_off, uniform_cap)),
        };
        prepacked.weights.insert(
            "conv0_w".into(),
            PrepackedWeight {
                offset: 0,
                len: conv0_len,
                dcomp: None,
                bias_offset: None,
                bn_offset: 0,
            },
        );

        let mut sched = ScheduledProgram::from_engine(&eng, &g).unwrap();
        let mut spm = SchedulePassManager::new();
        register_resident_schedule_passes(&mut spm, false, prepacked, resident_size);
        let analyses = spm.run(&mut sched, &target, false).unwrap();
        let (deps, sync_plan) = analyses.into_commands(sched.scratch_offset).unwrap();

        // Both conv0 and lowered GlobalAveragePool DWConvs must be served from the resident bank.
        assert_eq!(sched.weight_size, 0, "all weights should be resident");
        assert!(sched.ops.iter().any(|op| matches!(op.packed.weights, Some(ParamBuf::Resident { offset: 0, .. }))));
        assert!(sched.ops.iter().any(|op| matches!(op.packed.weights, Some(ParamBuf::Resident { offset, .. }) if offset == uniform_off)));
        assert!(sched.regcmd_offset >= sched.scratch_offset + sched.internal_size);

        // Single-pass encode + all 3 CommandPassManager verifiers must pass.
        let encoded = encode_commands_resident(&mut sched, &target, false, &sync_plan).unwrap();
        assert!(!sched.task_offs.is_empty());
        assert_eq!(sched.task_offs[0], sched.regcmd_offset);
        assert_eq!(sched.task_offs.len(), sched.task_packed.len());
        assert!(sched.regcmd_size > 0);

        let mut cpm = CommandPassManager::default();
        register_command_verify_passes(&mut cpm, deps);
        cpm.run(&sched, &encoded, false).unwrap();
    }
}
