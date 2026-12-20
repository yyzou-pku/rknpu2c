// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use crate::backend::task_split::{split_tasks_f3, SplitTask};
use crate::ir::{
    engine::{EngineGraph, SurfaceLayout},
    graph::{ActKind, DType, Graph},
    schedule::*,
};
use crate::target::TargetSpec;
use crate::transformation::passes::SchedulePass;
fn conv() -> ConvDesc {
    ConvDesc {
        is_deconv: false,
        depthwise: false,
        pads: [0; 4],
        act: ActKind::None,
        weights_width: 1,
        weights_height: 1,
        stride_y: 1,
        stride_x: 1,
        weights_scale: 1.0,
        bn_offset: 0,
        lut_id: None,
        ew_add: None,
        in_ch_offset: 0,
        in_byte_offset: 0,
        dynamic_weight: None,
        wrb_out: None,
        wrb_in: None,
        input_norm: None,
    }
}
fn io() -> TensorIoMeta {
    TensorIoMeta {
        input_index: 0,
        output_index: 1,
        input_width: 8,
        input_height: 8,
        input_channels: 16,
        output_width: 8,
        output_height: 8,
        output_channels: 16,
        input_dtype: DType::Fp16,
        output_dtype: DType::Fp16,
        input_layout: SurfaceLayout::Nc1hwc2 { c2: 8 },
        output_layout: SurfaceLayout::Nc1hwc2 { c2: 8 },
        input_signed: true,
        output_signed: true,
        input_scale: 1.0,
        input_zp: 0,
        output_scale: 1.0,
        output_zp: 0,
    }
}

#[test]
fn row_window_and_weight_ring_must_fit_together() {
    let mut x = io();
    x.input_channels = 3072;
    x.input_height = 1;
    x.output_height = 1;
    for (w, expected) in [(50, Some(5)), (53, Some(5)), (54, None), (60, None)] {
        x.input_width = w;
        x.output_width = w;
        let tasks = split_tasks_f3(&x, &ScheduledOpKind::Conv(conv()), &TargetSpec::rv1126b());
        assert_eq!(tasks.first().map(|t| t.input_banks), expected);
    }
    // The row alone fits, but a complete three-row receptive field cannot.
    let mut c = conv();
    c.weights_height = 3;
    x.input_channels = 1024;
    x.input_width = 64;
    x.input_height = 3;
    assert!(split_tasks_f3(&x, &ScheduledOpKind::Conv(c), &TargetSpec::rv1126b()).is_empty());
}

#[test]
fn strip_capacity() {
    for kh in [1, 3, 5, 7, 8] {
        let mut x = io();
        x.output_width = 65;
        x.input_width = 131;
        let p = PoolDesc {
            kw: 3,
            kh,
            stride_y: 1,
            stride_x: 2,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            pad_val: 0,
        };
        let tasks = split_tasks_f3(&x, &ScheduledOpKind::MaxPool(p), &TargetSpec::rv1126b());
        assert_eq!(tasks.iter().map(|t| t.weights_banks).sum::<u32>(), 65);
        for t in tasks {
            assert!(t.weights_banks * (kh - 1).max(1) <= 64);
        }
    }
}

fn program<'a>(e: &'a EngineGraph, g: &'a Graph) -> ScheduledProgram<'a> {
    let mut p = ScheduledProgram::from_engine(e, g).unwrap();
    p.tensor_buf = (0..5).map(Some).collect();
    p.tensor_offsets = vec![0; 5];
    p.scratch_bufs = (0..5)
        .map(|i| ScratchBuf {
            size: 16384,
            arena_off: Some(i * 16384),
        })
        .collect();
    p
}

fn task(a: usize, b: usize, kind: ScheduledOpKind) -> ScheduledOp {
    let mut op = ScheduledOp::new(
        TensorIoMeta {
            input_index: a,
            output_index: b,
            ..io()
        },
        kind,
    );
    op.tasks.push(SplitTask::default());
    op
}

#[test]
fn concat_tail_is_checked_against_allocation() {
    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    let mut op = task(
        0,
        3,
        ScheduledOpKind::Concat(ConcatDesc {
            inputs: vec![0, 1, 2],
            channels: vec![51; 3],
            scales: vec![1.; 3],
            zps: vec![0; 3],
            branch_aliased: vec![false; 3],
            aliased: false,
        }),
    );
    op.io.input_dtype = DType::Int8;
    op.io.output_dtype = DType::Int8;
    op.io.output_channels = 153;
    op.tasks = split_tasks_f3(&op.io, &op.kind, &TargetSpec::rv1126b());
    p.ops.push(op);
    p.scratch_bufs[3].size = 160 * 64;
    assert!(VerifyTasksPass.run(&mut p, &TargetSpec::rv1126b()).is_err());
    p.scratch_bufs[3].size = 192 * 64;
    VerifyTasksPass.run(&mut p, &TargetSpec::rv1126b()).unwrap();
    p.tensor_offsets[3] = 1;
    assert!(VerifyTasksPass.run(&mut p, &TargetSpec::rv1126b()).is_err());
}

#[test]
fn shared_immutable_weights_must_be_exact_duplicates() {
    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    p.tensor_buf.fill(None);
    p.weight_size = 256;
    p.scratch_offset = 256;
    for _ in 0..2 {
        let mut op = task(0, 1, ScheduledOpKind::Conv(conv()));
        op.packed.weights = Some(vec![7; 128]);
        p.ops.push(op);
    }
    VerifyArenaPass.run(&mut p, &TargetSpec::rv1126b()).unwrap();
    p.ops[1].packed.weight_arena_off = 64;
    assert!(VerifyArenaPass.run(&mut p, &TargetSpec::rv1126b()).is_err());
    p.ops[1].packed.weight_arena_off = 128;
    VerifyArenaPass.run(&mut p, &TargetSpec::rv1126b()).unwrap();
    p.ops[1].packed.weight_arena_off = 129;
    assert!(VerifyArenaPass.run(&mut p, &TargetSpec::rv1126b()).is_err());
}

#[test]
fn register_limits_are_deferred_until_emission() {
    use crate::ir::graph::{GraphOp, QuantParam};
    use crate::transformation::lowering::graph_to_engine::lower_graph_to_engine;
    use crate::transformation::passes::{EnginePassManager, GraphPassManager};

    let target = TargetSpec::rv1126b();
    let mut graph = Graph::default();
    let input = graph.add_intermediate("x", vec![1, 16, 8, 8], DType::Int8, QuantParam::None);
    let output = graph.add_intermediate_like("y", input, vec![1, 16, 8, 8]);
    graph.inputs.push(input);
    graph.outputs.push(output);
    graph.add_node(
        "wide".into(),
        GraphOp::MaxPool {
            kernel: [9, 9],
            stride: [1, 1],
            pads: [4; 4],
        },
        vec![input],
        vec![output],
    );

    // Register encoding is deferred until the PPU task is emitted.
    let mut passes = GraphPassManager::new();
    passes.add(VerifyGraphInputsPass);
    passes.add(VerifyLowerableGraphPass);
    passes.run(&mut graph, &target, false).unwrap();
    let mut engine = lower_graph_to_engine(&graph, &target, false).unwrap();
    let mut passes = EnginePassManager::new();
    passes.add(VerifyEnginePass);
    passes.run(&mut engine, &target, false).unwrap();
}
