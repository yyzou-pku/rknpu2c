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
                bias_len: 0,
                bn_offset: 0,
                bias_key: None,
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

    fn build_shared_conv_graph(
        same_bias_name: bool,
        second_input_zp: i32,
    ) -> (Graph, crate::ir::engine::EngineGraph, TargetSpec) {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let q0 = QuantParam::PerTensor { scale: 1.0 / 64.0, zp: 0 };
        let q1 = QuantParam::PerTensor { scale: 1.0 / 64.0, zp: second_input_zp };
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
        let x0 = g.add_tensor("x0".into(), vec![1, 16, 16, 16], DType::Int8, q0.clone(), TensorRole::Input, None);
        g.inputs.push(x0);
        let x1 = if second_input_zp == 0 {
            x0
        } else {
            let t = g.add_tensor("x1".into(), vec![1, 16, 16, 16], DType::Int8, q1, TensorRole::Input, None);
            g.inputs.push(t);
            t
        };
        let w = g.add_tensor(
            "weight".into(),
            vec![16, 16, 1, 1],
            DType::Int8,
            wq,
            TensorRole::Constant,
            Some(vec![1u8; 256]),
        );
        let b0 = g.add_tensor(
            "bias0".into(),
            vec![16],
            DType::Int32,
            bq.clone(),
            TensorRole::Constant,
            Some(0i32.to_le_bytes().repeat(16)),
        );
        let b1 = if same_bias_name {
            b0
        } else {
            g.add_tensor(
                "bias1".into(),
                vec![16],
                DType::Int32,
                bq,
                TensorRole::Constant,
                Some(128i32.to_le_bytes().repeat(16)),
            )
        };
        for (i, (xi, bi)) in [(x0, b0), (x1, b1)].into_iter().enumerate() {
            let y = g.add_tensor(
                format!("y{i}"),
                vec![1, 16, 16, 16],
                DType::Int8,
                q0.clone(),
                TensorRole::Output,
                None,
            );
            g.outputs.push(y);
            g.add_node(
                format!("conv{i}"),
                GraphOp::Conv {
                    stride: [1, 1],
                    pads: [0; 4],
                    dilation: [1, 1],
                    group: 1,
                    act: ActKind::None,
                },
                vec![xi, w, bi],
                vec![y],
            );
        }
        let mut gm = GraphPassManager::new();
        register_graph_passes(&mut gm, None);
        gm.run(&mut g, &target, false).unwrap();
        let mut eng = lower_graph_to_engine(&g, &target, false).unwrap();
        let mut em = EnginePassManager::new();
        register_engine_passes(&mut em, false);
        em.run(&mut eng, &target, false).unwrap();
        (g, eng, target)
    }

    #[test]
    fn shared_weight_different_bias_keeps_exact_per_op_biases() {
        use crate::transformation::passes::{
            pack_coefs::extract_resident_bank, register_schedule_passes,
        };
        use std::collections::HashSet;

        for (same_bias_name, second_zp) in [(false, 0), (true, 7)] {
            let (g, eng, target) = build_shared_conv_graph(same_bias_name, second_zp);
            let mut reference = ScheduledProgram::from_engine(&eng, &g).unwrap();
            let mut sm = SchedulePassManager::new();
            register_schedule_passes(&mut sm, false, false);
            sm.run(&mut reference, &target, false).unwrap();

            let names: HashSet<String> = ["weight".to_string()].into_iter().collect();
            let (pp, bank, strippable) = extract_resident_bank(&reference, &names, 0).unwrap();
            assert!(
                !strippable.contains("weight"),
                "shared weight with distinct bias/quant must not be stripped"
            );

            let mut sched = ScheduledProgram::from_engine(&eng, &g).unwrap();
            let mut rsm = SchedulePassManager::new();
            register_resident_schedule_passes(&mut rsm, false, pp, bank.len() as u32);
            let analyses = rsm.run(&mut sched, &target, false).unwrap();
            let (deps, sync) = analyses.into_commands(sched.scratch_offset).unwrap();
            let enc = encode_commands_resident(&mut sched, &target, false, &sync).unwrap();
            let mut cpm = CommandPassManager::default();
            register_command_verify_passes(&mut cpm, deps);
            cpm.run(&sched, &enc, false).unwrap();

            assert_eq!(sched.weight_size, 0, "both ops must share the resident weight");
            assert!(sched.ops[0].packed.biases.is_none());
            assert!(sched.ops[1].packed.biases.is_some());

            let expected0 = reference.ops[0].packed.biases.as_ref().unwrap();
            let expected1 = reference.ops[1].packed.biases.as_ref().unwrap();
            assert_ne!(expected0, expected1);
            for (i, op) in sched.ops.iter().enumerate() {
                let start = op.packed.bias_arena_off as usize;
                let len = reference.misc_slices[i].1;
                let actual = match &op.packed.biases {
                    Some(b) => &b[..len],
                    None => &bank[start..start + len],
                };
                let expected = &reference.ops[i].packed.biases.as_ref().unwrap()[..len];
                assert_eq!(actual, expected, "conv{i} bias mismatch");
            }
        }
    }

    #[test]
    fn verify_arena_rejects_invalid_resident_bias_offsets() {
        use crate::transformation::passes::{
            pack_coefs::extract_resident_bank, register_schedule_passes,
        };
        use std::collections::HashSet;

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
        let w = g.add_tensor("weight".into(), vec![16, 16, 1, 1], DType::Int8, wq, TensorRole::Constant, Some(vec![1u8; 256]));
        let b = g.add_tensor("bias".into(), vec![16], DType::Int32, bq, TensorRole::Constant, Some(vec![0u8; 64]));
        let y = g.add_tensor("y".into(), vec![1, 16, 16, 16], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "conv0".into(),
            GraphOp::Conv { stride: [1, 1], pads: [0; 4], dilation: [1, 1], group: 1, act: ActKind::None },
            vec![x, w, b],
            vec![y],
        );
        let mut gm = GraphPassManager::new();
        register_graph_passes(&mut gm, None);
        gm.run(&mut g, &target, false).unwrap();
        let mut eng = lower_graph_to_engine(&g, &target, false).unwrap();
        let mut em = EnginePassManager::new();
        register_engine_passes(&mut em, false);
        em.run(&mut eng, &target, false).unwrap();

        let mut reference = ScheduledProgram::from_engine(&eng, &g).unwrap();
        let mut sm = SchedulePassManager::new();
        register_schedule_passes(&mut sm, false, false);
        sm.run(&mut reference, &target, false).unwrap();

        let names: HashSet<String> = ["weight".to_string()].into_iter().collect();
        let (base_pp, bank, _) = extract_resident_bank(&reference, &names, 0).unwrap();
        let size = bank.len() as u32;

        // Valid resident bias passes.
        let mut ok_sched = ScheduledProgram::from_engine(&eng, &g).unwrap();
        let mut ok_sm = SchedulePassManager::new();
        register_resident_schedule_passes(&mut ok_sm, false, base_pp.clone(), size);
        ok_sm.run(&mut ok_sched, &target, false).unwrap();

        // Out-of-bank start, start-in-bounds tail overflow, misaligned, and u32 overflow must all fail.
        for (label, bad_off) in [
            ("out_of_bank_start", size + 64),
            ("tail_overflow", size - 64),
            ("misaligned", 256 + 16),
            ("u32_overflow", u32::MAX - 63),
        ] {
            let mut pp = base_pp.clone();
            pp.weights.get_mut("weight").unwrap().bias_offset = Some(bad_off);
            let mut sched = ScheduledProgram::from_engine(&eng, &g).unwrap();
            let mut rsm = SchedulePassManager::new();
            register_resident_schedule_passes(&mut rsm, false, pp, size);
            assert!(
                rsm.run(&mut sched, &target, false).is_err(),
                "{label} (bias_offset={bad_off}, resident_size={size}) must be rejected"
            );
        }
    }
}
