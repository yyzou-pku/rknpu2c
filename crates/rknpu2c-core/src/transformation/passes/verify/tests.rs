// SPDX-License-Identifier: AGPL-3.0-only
use super::*;
use crate::backend::task_split::{split_tasks_f3, SplitTask};
use crate::ir::{
    engine::{EngineGraph, EwBroadcast, LutId, SurfaceLayout},
    graph::{ActKind, DType, Graph},
    schedule::*,
};
use crate::target::TargetSpec;
use crate::transformation::analysis::dependency::DependencyGraph;
use crate::transformation::passes::arena_layout::{ArenaLayoutPass, ScratchLayoutPass};
use crate::transformation::passes::sync::{PlanSyncPass, Wait};
use crate::transformation::passes::{CommandPassManager, SchedulePass, SchedulePassManager};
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
fn coissue_checks_auxiliary_reads_aliases_and_final_irq() {
    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    let mut c = conv();
    c.dynamic_weight = Some((4, 0));
    p.ops.push(task(0, 1, ScheduledOpKind::Conv(c)));
    p.ops.push(task(
        0,
        2,
        ScheduledOpKind::MaxPool(PoolDesc {
            kw: 1,
            kh: 1,
            stride_y: 1,
            stride_x: 1,
            pad_left: 0,
            pad_right: 0,
            pad_top: 0,
            pad_bottom: 0,
            pad_val: 0,
        }),
    ));
    p.ops[0].ppu_coissue_partner = Some(1);
    assert!(VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
    p.ops.push(task(2, 3, ScheduledOpKind::Resize));
    VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .unwrap();
    p.tensor_buf[2] = Some(4);
    assert!(VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
    p.tensor_buf[2] = Some(2);
    p.scratch_bufs[2].arena_off = Some(16384 - 1);
    assert!(VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
}

#[test]
fn no_reuse_without_owner_or_lut_load() {
    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    let mut c = conv();
    c.lut_id = Some(LutId(0));
    p.ops.push(task(0, 1, ScheduledOpKind::Conv(c)));
    assert!(VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
    p.ops[0].kind = ScheduledOpKind::Conv(conv());
    p.ops[0].tasks[0].num = 1;
    assert!(VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
    p.ops[0].tasks[0].num = 0;
    VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .unwrap();
    let mut c = conv();
    c.wrb_in = Some(WrbInSpec {
        start_bank: 0,
        bank_num: 1,
        wt_start_bank: 6,
    });
    p.ops.push(task(1, 2, ScheduledOpKind::Conv(c)));
    assert!(VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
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
    assert!(VerifyTasksPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
    p.scratch_bufs[3].size = 192 * 64;
    VerifyTasksPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .unwrap();
    p.tensor_offsets[3] = 1;
    assert!(VerifyTasksPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
}

#[test]
fn alias_keeps_the_original_writer_alive_until_the_read_completes() {
    use crate::ir::engine::{EwOpKind, SurfaceId};
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(SurfaceId(0));
    e.outputs.push(SurfaceId(4));
    let mut p = program(&e, &g);
    p.ops.push(task(0, 1, ScheduledOpKind::Resize));
    let mut alias = task(
        1,
        2,
        ScheduledOpKind::Elementwise(EwDesc {
            op: EwOpKind::Max,
            input_b_index: 1,
            b_scale: 1.,
            b_zp: 0,
            broadcast: EwBroadcast::PerPixel,
            a_ch_offset: 8,
            b_ch_offset: 8,
            input_b_is_const: false,
            aliased: true,
        }),
    );
    alias.io.output_channels = 8;
    alias.tasks.clear();
    p.ops.push(alias);
    p.tensor_buf[2] = Some(1);
    p.tensor_offsets[2] = 1024;
    p.ops.push(task(0, 3, ScheduledOpKind::Resize));
    p.ops.push(task(2, 4, ScheduledOpKind::Resize));
    DependencyGraph::build(&p).unwrap().bind(&p).unwrap();
    let base = p.scratch_bufs[1].arena_off.unwrap();
    p.scratch_bufs[3].arena_off = Some(base + 2047);
    assert!(DependencyGraph::build(&p).unwrap().bind(&p).is_err());
    p.scratch_bufs[3].arena_off = Some(base + 2048);
    DependencyGraph::build(&p).unwrap().bind(&p).unwrap();
    // A separate write to the caller's input remains forbidden after its last use.
    p.scratch_bufs[4].arena_off = Some(0);
    assert!(DependencyGraph::build(&p).unwrap().bind(&p).is_err());
}

#[test]
fn coissued_read_and_write_need_a_completion_boundary() {
    use crate::ir::engine::SurfaceId;
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(SurfaceId(0));
    let mut p = program(&e, &g);
    p.ops.push(task(0, 1, ScheduledOpKind::Resize));
    p.ops.push(task(1, 2, ScheduledOpKind::Conv(conv())));
    p.ops.push(task(
        0,
        3,
        ScheduledOpKind::MaxPool(PoolDesc {
            kw: 1,
            kh: 1,
            stride_y: 1,
            stride_x: 1,
            pad_left: 0,
            pad_right: 0,
            pad_top: 0,
            pad_bottom: 0,
            pad_val: 0,
        }),
    ));
    p.ops.push(task(2, 4, ScheduledOpKind::Resize));
    p.scratch_bufs[3].arena_off = p.scratch_bufs[1].arena_off;
    DependencyGraph::build(&p).unwrap().bind(&p).unwrap();
    p.ops[1].ppu_coissue_partner = Some(2);
    assert!(DependencyGraph::build(&p).unwrap().bind(&p).is_err());
    p.scratch_bufs[3].arena_off = Some(3 * 16384);
    DependencyGraph::build(&p).unwrap().bind(&p).unwrap();
}

#[test]
fn lut_reload_requires_a_fence_and_matching_consumer() {
    use crate::ir::engine::LutSpec;
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(crate::ir::engine::SurfaceId(0));
    let id = e.intern_lut(LutSpec::from_act(ActKind::Silu).unwrap());
    let mut p = program(&e, &g);
    p.ops.push(task(0, 1, ScheduledOpKind::Conv(conv())));
    p.ops.push(task(
        2,
        2,
        ScheduledOpKind::LutInit {
            lut_id: id,
            sync_prev: false,
        },
    ));
    let mut c = conv();
    c.lut_id = Some(id);
    p.ops.push(task(1, 2, ScheduledOpKind::Conv(c)));
    let graph = crate::transformation::analysis::dependency::DependencyGraph::build(&p)
        .unwrap()
        .bind(&p)
        .unwrap();
    assert_eq!(
        PlanSyncPass::plan(&graph).waits,
        [Wait::None, Wait::BeforeLut, Wait::None]
    );
    assert!(graph.verify(2, false, false, &mut 0).is_err());
    p.ops[1].kind = ScheduledOpKind::LutInit {
        lut_id: id,
        sync_prev: true,
    };
    VerifyScheduleResourcesPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .unwrap();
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
        op.packed.weights = Some(ParamBuf::Owned(vec![7; 128]));
        p.ops.push(op);
    }
    VerifyArenaPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .unwrap();
    p.ops[1].packed.weight_arena_off = 64;
    assert!(VerifyArenaPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
    p.ops[1].packed.weight_arena_off = 128;
    VerifyArenaPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .unwrap();
    p.ops[1].packed.weight_arena_off = 129;
    assert!(VerifyArenaPass
        .run(&mut p, &TargetSpec::rv1126b(), &mut Default::default())
        .is_err());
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

#[test]
fn linked_commands_report_the_failing_pass() {
    use crate::backend::emit::EncodedCommands;
    use rknpu_pac::f3 as pac;

    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(crate::ir::engine::SurfaceId(0));
    let mut p = program(&e, &g);
    p.ops.push(task(0, 1, ScheduledOpKind::Resize));
    p.task_offs = vec![0];
    p.task_packed = vec![6];

    let mut encoded = EncodedCommands::default();
    encoded.tasks.resize(40, 0);
    let mask = pac::global::operation_enable::W::reset()
        .dpu_en(true)
        .raw()
        .unwrap();
    encoded.tasks[8..12].copy_from_slice(&mask.to_le_bytes());
    encoded.tasks[12..16].copy_from_slice(&0x300u32.to_le_bytes());
    encoded.tasks[24..28].copy_from_slice(&2u32.to_le_bytes());
    encoded.registers = [
        pac::pack_word(pac::TARGET_PC_SYNC, 8, 1),
        pac::pack_word(pac::TARGET_PC, pac::pc::base_address::ADDR, 0),
        pac::pack_word(pac::TARGET_PC, pac::pc::register_amounts::ADDR, 0),
        pac::pack_word(pac::TARGET_PC_SYNC, 0, 0),
        pac::pack_word(
            pac::TARGET_GLOBAL,
            pac::global::operation_enable::ADDR,
            mask,
        ),
        0,
    ]
    .into_iter()
    .flat_map(u64::to_le_bytes)
    .collect();

    let mut passes = CommandPassManager::default();
    passes.add(VerifyCommandChainPass);
    passes.add(VerifyCommandFencesPass::new(
        DependencyGraph::build(&p).unwrap().bind(&p).unwrap(),
    ));
    passes.run(&p, &encoded, false).unwrap();
    encoded.tasks[12] = 1;
    let err = passes.run(&p, &encoded, false).unwrap_err();
    assert!(err.to_string().contains("CommandPass::VerifyCommandChain"));
    encoded.tasks[12] = 0;
    encoded.registers[..8].fill(0);
    let err = passes.run(&p, &encoded, false).unwrap_err();
    assert!(err.to_string().contains("CommandPass::VerifyCommandFences"));
}

fn pool() -> ScheduledOpKind {
    ScheduledOpKind::MaxPool(PoolDesc {
        kw: 1,
        kh: 1,
        stride_y: 1,
        stride_x: 1,
        pad_left: 0,
        pad_right: 0,
        pad_top: 0,
        pad_bottom: 0,
        pad_val: 0,
    })
}

fn pointwise(x: usize) -> ScheduledOpKind {
    ScheduledOpKind::Elementwise(EwDesc {
        op: crate::ir::engine::EwOpKind::Max,
        input_b_index: x,
        b_scale: 1.,
        b_zp: 0,
        broadcast: EwBroadcast::PerPixel,
        a_ch_offset: 0,
        b_ch_offset: 0,
        input_b_is_const: false,
        aliased: false,
    })
}

#[test]
fn reuse_waits_for_the_last_reader_and_decoded_dma_must_match() {
    use rknpu_pac::f3 as pac;
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(crate::ir::engine::SurfaceId(0));
    let mut p = program(&e, &g);
    p.ops = vec![
        task(0, 1, pointwise(0)),
        task(1, 2, pool()),
        task(0, 3, pointwise(0)),
    ];
    let plan = |p: &ScheduledProgram<'_>| {
        PlanSyncPass::plan(&DependencyGraph::build(p).unwrap().bind(p).unwrap()).waits
    };
    let base = p.scratch_bufs[1].arena_off.unwrap();
    p.scratch_bufs[3].arena_off = Some(base + 2048);
    assert_eq!(plan(&p), [Wait::None, Wait::BeforeConfig, Wait::None]);
    p.scratch_bufs[3].arena_off = Some(base + 2047);
    assert_eq!(
        plan(&p),
        [Wait::None, Wait::BeforeConfig, Wait::BeforeConfig]
    );
    p.ops[2].kind = pool();
    assert_eq!(plan(&p), [Wait::None, Wait::BeforeConfig, Wait::None]);
    p.ops[2].kind = pointwise(0);
    for buf in &mut p.scratch_bufs {
        buf.arena_off = None;
        buf.size = 512 * 1024;
    }
    let target = TargetSpec::rv1126b();
    let mut spm = SchedulePassManager::new();
    spm.add(ScratchLayoutPass);
    spm.add(PlanSyncPass);
    spm.add(ArenaLayoutPass::compact(false));
    spm.add(VerifyCommandLayoutPass);
    spm.add(VerifyArenaPass);
    spm.add(VerifyDependenciesPass);
    let analyses = spm.run(&mut p, &target, false).unwrap();
    let (graph, plan) = analyses.into_commands(p.scratch_offset).unwrap();
    assert_eq!(p.tensor_addr(1), p.tensor_addr(3));
    let mut encoded = crate::backend::emit::encode_commands(&p, &target, false, &plan).unwrap();
    let mut checks = CommandPassManager::default();
    checks.add(VerifyCommandChainPass);
    checks.add(VerifyCommandFencesPass::new(graph));
    checks.add(VerifyCommandBindingsPass);
    checks.run(&p, &encoded, false).unwrap();
    let mut passes = CommandPassManager::default();
    passes.add(VerifyCommandChainPass);
    passes.add(VerifyCommandFencesPass::new(
        DependencyGraph::build(&p).unwrap().bind(&p).unwrap(),
    ));
    passes.add(VerifyCommandBindingsPass);
    let off = p.task_offs[2] as usize;
    let sync = pac::pack_word(pac::TARGET_PC_SYNC, 8, 1).to_le_bytes();
    assert_eq!(encoded.registers[off..off + 8], sync);
    encoded.registers[off..off + 8].fill(0);
    let err = passes.run(&p, &encoded, false).unwrap_err();
    assert!(format!("{err:#}").contains("War"), "{err:#}");
    encoded.registers[off..off + 8].copy_from_slice(&sync);
    let dst = encoded.registers[off..]
        .chunks_exact_mut(8)
        .find(|w| {
            let (t, r, _) = pac::unpack_word(u64::from_le_bytes(w[..].try_into().unwrap()));
            t == pac::TARGET_DPU && r == pac::dpu::dst_base_addr::ADDR
        })
        .unwrap();
    dst.copy_from_slice(
        &pac::pack_word(
            pac::TARGET_DPU,
            pac::dpu::dst_base_addr::ADDR,
            p.tensor_addr(0),
        )
        .to_le_bytes(),
    );
    let err = passes.run(&p, &encoded, false).unwrap_err();
    assert!(format!("{err:#}").contains("DMA binding"), "{err:#}");
}

#[test]
fn one_wait_covers_prior_writes_but_not_a_later_producer() {
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(crate::ir::engine::SurfaceId(0));
    let mut p = program(&e, &g);
    p.ops = vec![
        task(0, 1, pool()),
        task(1, 2, pointwise(1)),
        task(1, 3, pointwise(1)),
        task(3, 4, pool()),
    ];
    let graph = DependencyGraph::build(&p).unwrap().bind(&p).unwrap();
    assert_eq!(
        PlanSyncPass::plan(&graph).waits,
        [
            Wait::None,
            Wait::BeforeConfig,
            Wait::None,
            Wait::BeforeConfig
        ]
    );
    let mut drained = 0;
    graph.verify(2, true, false, &mut drained).unwrap();
    graph.verify(3, false, false, &mut drained).unwrap();
    assert!(graph.verify(4, false, false, &mut drained).is_err());
}

#[test]
fn a_partial_overwrite_preserves_the_other_writer_ranges() {
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(crate::ir::engine::SurfaceId(0));
    let mut p = program(&e, &g);
    p.ops = vec![
        task(0, 1, pool()),
        task(0, 2, pool()),
        task(0, 3, pointwise(0)),
    ];
    // Leave a gap after the pinned graph input.
    p.scratch_bufs[1].arena_off = Some(32768);
    // Replace the middle 1024 bytes, then touch both surviving fragments.
    p.ops[1].io.output_channels = 8;
    let base = p.scratch_bufs[1].arena_off.unwrap();
    p.scratch_bufs[2].arena_off = Some(base + 512);
    for address in [base - 2047, base + 2047] {
        p.scratch_bufs[3].arena_off = Some(address);
        let graph = DependencyGraph::build(&p).unwrap().bind(&p).unwrap();
        assert_eq!(
            PlanSyncPass::plan(&graph).waits,
            [Wait::None, Wait::None, Wait::BeforeConfig]
        );
        let err = graph.verify(3, false, false, &mut 0).unwrap_err();
        assert!(err.to_string().contains("Waw s1"), "{err:#}");
    }
}

#[test]
fn unpool_exit_and_lut_reload_share_one_early_wait() {
    use crate::ir::engine::{LutSpec, SurfaceId};
    use rknpu_pac::f3 as pac;
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(SurfaceId(0));
    let id = e.intern_lut(LutSpec::from_act(ActKind::Silu).unwrap());
    let mut p = program(&e, &g);
    let mut resize = task(0, 1, ScheduledOpKind::Resize);
    resize.io.output_width *= 2;
    resize.io.output_height *= 2;
    p.ops = vec![
        resize,
        task(
            2,
            2,
            ScheduledOpKind::LutInit {
                lut_id: id,
                sync_prev: true,
            },
        ),
    ];
    for buf in &mut p.scratch_bufs {
        buf.arena_off = None;
    }
    let target = TargetSpec::rv1126b();
    let mut spm = SchedulePassManager::new();
    spm.add(ScratchLayoutPass);
    spm.add(PlanSyncPass);
    spm.add(ArenaLayoutPass::compact(false));
    spm.add(VerifyCommandLayoutPass);
    spm.add(VerifyArenaPass);
    spm.add(VerifyDependenciesPass);
    let analyses = spm.run(&mut p, &target, false).unwrap();
    let (graph, plan) = analyses.into_commands(p.scratch_offset).unwrap();
    assert_eq!(plan.waits, [Wait::BeforeConfig, Wait::BeforeConfig]);
    let encoded = crate::backend::emit::encode_commands(&p, &target, false, &plan).unwrap();
    let mut checks = CommandPassManager::default();
    checks.add(VerifyCommandChainPass);
    checks.add(VerifyCommandFencesPass::new(graph));
    checks.add(VerifyCommandBindingsPass);
    checks.run(&p, &encoded, false).unwrap();
    let wait = pac::pack_word(pac::TARGET_PC_SYNC, 8, 1).to_le_bytes();
    for (&off, &count) in p.task_offs.iter().zip(&p.task_packed) {
        let start = off as usize;
        let words = &encoded.registers[start..start + count as usize * 8];
        assert_eq!(words[..8], wait);
        assert_eq!(words.chunks_exact(8).filter(|w| *w == wait).count(), 1);
    }
}

#[test]
fn first_lut_load_ignores_legacy_sync_hint() {
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    let id = e.intern_lut(crate::ir::engine::LutSpec::from_act(ActKind::Silu).unwrap());
    let mut p = program(&e, &g);
    p.ops.push(task(
        0,
        0,
        ScheduledOpKind::LutInit {
            lut_id: id,
            sync_prev: true,
        },
    ));
    let graph = DependencyGraph::build(&p).unwrap().bind(&p).unwrap();
    assert_eq!(PlanSyncPass::plan(&graph).waits, [Wait::None]);
}

#[test]
fn fully_reused_bottom_window_reloads_at_the_input_base() {
    let mut x = io();
    x.input_width = 56;
    x.output_width = 56;
    x.input_height = 56;
    x.output_height = 56;
    x.input_channels = 144;
    x.output_channels = 144;
    let mut c = conv();
    c.depthwise = true;
    c.weights_width = 3;
    c.weights_height = 3;
    c.pads = [1; 4];
    let tasks = split_tasks_f3(&x, &ScheduledOpKind::Conv(c), &TargetSpec::rv1126b());
    let t = tasks.last().unwrap();
    assert_eq!(t.input_height, 2);
    assert_eq!(t.staged_rows, t.input_height);
    assert_eq!(t.input_offset, 54 * 56 * 16);
    assert_eq!(t.cbuf_input_row_start, 0);
    assert_eq!(t.cbuf_reuse_row, 0);
}

#[test]
fn partial_kernel_group_uses_the_packed_pair_count() {
    use crate::transformation::analysis::cbuf::{ring_fits, weight_group_bytes};
    let mut x = io();
    x.input_dtype = DType::Int8;
    x.output_dtype = DType::Int8;
    x.input_channels = 1024;
    let mut c = conv();
    c.weights_width = 3;
    c.weights_height = 3;
    for (oc, kernels, fits) in [
        (15, 16, true),
        (16, 16, true),
        (21, 22, false),
        (33, 32, false),
    ] {
        x.output_channels = oc;
        let group = weight_group_bytes(&x, &c);
        assert_eq!(group, kernels * 1024 * 9);
        assert_eq!(ring_fits(group, false, 4), fits);
    }
}

#[test]
fn spatial_slice_chunks_use_independent_source_and_destination_pitches() {
    let mut x = io();
    x.input_channels = 8193;
    x.output_channels = 8193;
    let kind = ScheduledOpKind::SpatialSlice(SpatialSliceDesc {
        start: 3,
        len: 4,
        src_surf: 64,
    });
    let tasks = split_tasks_f3(&x, &kind, &TargetSpec::rv1126b());
    assert_eq!(tasks.len(), 3);
    for (i, tile) in tasks.iter().enumerate() {
        assert_eq!(tile.input_offset, i as u32 * 8192 * 64 + 3 * 16);
        assert_eq!(tile.output_offset, i as u32 * 8192 * 4);
    }
    assert_eq!(tasks[2].input_banks, 1);
    let invalid = ScheduledOpKind::SpatialSlice(SpatialSliceDesc {
        start: 61,
        len: 4,
        src_surf: 64,
    });
    assert!(split_tasks_f3(&x, &invalid, &TargetSpec::rv1126b()).is_empty());
}

#[test]
fn per_pixel_tasks_advance_both_operands_and_output_by_whole_surfaces() {
    let kind = ScheduledOpKind::Elementwise(EwDesc {
        op: crate::ir::engine::EwOpKind::Sub,
        input_b_index: 1,
        b_scale: 1.0,
        b_zp: 0,
        broadcast: EwBroadcast::PerPixel,
        a_ch_offset: 0,
        b_ch_offset: 0,
        input_b_is_const: false,
        aliased: false,
    });
    let mut x = io();
    x.input_channels = 18710;
    x.output_channels = x.input_channels;
    for dtype in [DType::Int8, DType::Fp16] {
        x.input_dtype = dtype;
        x.output_dtype = dtype;
        let tasks = split_tasks_f3(&x, &kind, &TargetSpec::rv1126b());
        let stride = x.output_width * x.output_height * dtype.byte_width() as u32;
        assert_eq!(tasks.len(), 3);
        for (i, task) in tasks.iter().enumerate() {
            assert_eq!(task.input_offset, i as u32 * 8192 * stride);
            assert_eq!(task.output_offset, task.input_offset);
            assert_eq!(task.input_banks, [8192, 8192, 2326][i]);
        }
    }
}

#[test]
fn schedule_pipeline_reports_missing_prerequisites() {
    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    let target = TargetSpec::rv1126b();
    let mut spm = SchedulePassManager::new();
    spm.add(PlanSyncPass);
    let err = spm.run(&mut p, &target, false).err().unwrap();
    assert!(format!("{err:#}").contains("run ScratchLayout first"));

    let mut spm = SchedulePassManager::new();
    spm.add(ScratchLayoutPass);
    spm.add(ArenaLayoutPass::compact(false));
    let err = spm.run(&mut p, &target, false).err().unwrap();
    assert!(format!("{err:#}").contains("run PlanSync first"));
}

#[test]
fn resplitting_invalidates_dependencies_and_sync_together() {
    use crate::transformation::passes::task_split::TaskSplitPass;
    let (mut e, g) = (EngineGraph::default(), Graph::default());
    e.inputs.push(crate::ir::engine::SurfaceId(0));
    let mut p = program(&e, &g);
    p.ops.push(task(0, 1, pointwise(0)));
    let target = TargetSpec::rv1126b();
    let mut spm = SchedulePassManager::new();
    spm.add(ScratchLayoutPass);
    spm.add(PlanSyncPass);
    spm.add(TaskSplitPass);
    let analyses = spm.run(&mut p, &target, false).unwrap();
    assert!(analyses.dependencies().is_err());
    assert!(analyses.sync().is_err());

    spm.add(ScratchLayoutPass);
    spm.add(PlanSyncPass);
    let analyses = spm.run(&mut p, &target, false).unwrap();
    assert!(analyses.dependencies().is_ok());
    assert_eq!(analyses.sync().unwrap().waits, [Wait::None]);
}

#[test]
fn wide_conversion_preserves_independent_dma_strides() {
    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    let mut op = task(0, 1, ScheduledOpKind::I8ToFp16);
    let target = TargetSpec::rv1126b();
    op.io.input_dtype = DType::Int8;
    op.io.input_layout = SurfaceLayout::Nc1hwc2 { c2: 16 };
    op.io.input_channels = 18710;
    op.io.output_channels = 18710;
    op.tasks = split_tasks_f3(&op.io, &op.kind, &target);
    assert_eq!(op.tasks.len(), 3);
    assert_eq!(op.tasks[1].input_offset, 8192 * 64);
    assert_eq!(op.tasks[1].output_offset, 8192 * 64 * 2);
    assert_eq!(op.tasks[2].input_banks, 2326);
    for buf in &mut p.scratch_bufs {
        buf.size = 4 * 1024 * 1024;
    }
    p.ops.push(op);
    VerifyTasksPass
        .run(&mut p, &target, &mut Default::default())
        .unwrap();
    p.ops[0].tasks[1].output_offset /= 2;
    let err = VerifyTasksPass
        .run(&mut p, &target, &mut Default::default())
        .unwrap_err();
    assert!(format!("{err:#}").contains("DPU channel window"));
}

#[test]
fn cbuf_legalization_preserves_fp16_constants_and_spatial_extent() -> anyhow::Result<()> {
    use crate::ir::graph::{GraphOp, QuantParam, TensorRole};
    use crate::transformation::lowering::lower_graph_to_engine;
    use crate::transformation::passes::{
        canonicalize::register_post_precision_passes, cna_views::ResolveCnaViewsPass,
        task_split::TaskSplitPass, GraphPassManager,
    };
    let target = TargetSpec::rv1126b();
    for (ic, oc, groups, h, w, k, branches) in [
        (384, 384, 384, 3, 170, 3, 1),
        (384, 384, 384, 3, 171, 3, 2),
        (384, 384, 384, 3, 240, 3, 2),
        (18710, 1, 1, 4, 30, 1, 1),
        (768, 384, 1, 3, 240, 1, 1),
    ] {
        let mut g = Graph::default();
        let x = g.add_intermediate("x", vec![1, ic, h, w], DType::Fp16, QuantParam::None);
        let y = g.add_intermediate_like("y", x, vec![1, oc, h, w]);
        g.inputs.push(x);
        g.outputs.push(y);
        let weights: Vec<u8> = (0..oc * ic / groups * k * k)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        let biases: Vec<u8> = (0..oc).flat_map(|i| (-(i as f32)).to_le_bytes()).collect();
        let wt = g.add_tensor(
            "w".into(),
            vec![oc, ic / groups, k, k],
            DType::Fp32,
            QuantParam::None,
            TensorRole::Constant,
            Some(weights.clone()),
        );
        let bias = g.add_tensor(
            "b".into(),
            vec![oc],
            DType::Fp32,
            QuantParam::None,
            TensorRole::Constant,
            Some(biases.clone()),
        );
        g.add_node(
            "conv".into(),
            GraphOp::Conv {
                group: groups as u32,
                pads: [(k / 2) as u32; 4],
                stride: [1; 2],
                dilation: [1; 2],
                act: ActKind::None,
            },
            vec![x, wt, bias],
            vec![y],
        );
        g.rebuild_use_def();
        let mut gpm = GraphPassManager::new();
        register_post_precision_passes(&mut gpm);
        gpm.run(&mut g, &target, false)?;
        let convs: Vec<_> = g
            .live_nodes()
            .filter(|n| matches!(n.op, GraphOp::Conv { .. }))
            .collect();
        assert_eq!(convs.len(), branches);
        for (index, expected) in [(1usize, weights), (2, biases)] {
            let actual: Vec<_> = convs
                .iter()
                .flat_map(|n| {
                    g.tensors[n.inputs[index].0]
                        .const_data
                        .as_deref()
                        .unwrap()
                        .iter()
                        .copied()
                })
                .collect();
            assert_eq!(actual, expected);
        }
        let engine = lower_graph_to_engine(&g, &target, true)?;
        let mut p = ScheduledProgram::from_engine(&engine, &g)?;
        let mut spm = SchedulePassManager::new();
        spm.add(ResolveCnaViewsPass);
        spm.add(TaskSplitPass);
        spm.run(&mut p, &target, false)?;
        for op in &p.ops {
            if matches!(op.kind, ScheduledOpKind::Conv(_)) {
                assert!(!op.tasks.is_empty());
                assert_eq!(op.io.input_width * op.io.input_height, (h * w) as u32);
                assert_eq!(op.io.output_width * op.io.output_height, (h * w) as u32);
                if k == 1 {
                    assert!(op.io.input_width < w as u32);
                    assert!(op.tasks.iter().all(|t| t.weights_banks >= 3));
                } else {
                    assert_eq!(op.io.input_width, w as u32);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn minimum_fp16_ring_requires_resident_weights_even_when_a_group_fits() {
    use crate::backend::task_split::split_with_data_banks;
    let mut x = io();
    x.input_channels = 768;
    x.output_channels = 384;
    x.input_width = 240;
    x.output_width = 240;
    x.input_height = 3;
    x.output_height = 3;
    let kind = ScheduledOpKind::Conv(conv());
    let target = TargetSpec::rv1126b();
    assert!(split_with_data_banks(&x, &kind, &target, Some(6)).is_empty());
    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    let mut op = task(0, 1, kind);
    op.io = x;
    op.tasks[0] = SplitTask {
        input_width: 240,
        output_width: 240,
        input_height: 1,
        output_height: 1,
        input_banks: 6,
        weights_banks: 2,
        ..Default::default()
    };
    p.scratch_bufs[1].size = 1024 * 1024;
    p.ops.push(op);
    let err = VerifyTasksPass
        .run(&mut p, &target, &mut Default::default())
        .unwrap_err();
    assert!(
        format!("{err:#}").contains("FP16 weight streaming"),
        "{err:#}"
    );
    x.output_channels = 32;
    assert!(!split_with_data_banks(&x, &p.ops[0].kind, &target, Some(6)).is_empty());
}

#[test]
fn command_checks_ring_even_when_schedule_agrees() -> anyhow::Result<()> {
    use crate::backend::regcmd::{emit_regcmd_f3, EmitCtx, RegCmdAddrs};
    use crate::transformation::passes::{Command, CommandPass};
    use rknpu_pac::f3::{self as pac, cna};

    let (e, g) = (EngineGraph::default(), Graph::default());
    let mut p = program(&e, &g);
    let check = |p: &ScheduledProgram<'_>, words: &[u64]| {
        VerifyCommandBindingsPass.run(&Command {
            op: &p.ops[0],
            tile: p.ops[0].tasks.last().unwrap(),
            program: p,
            partner: None,
            launch: p.ops[0].tasks.len(),
            descriptor: &[0; 40],
            words,
            offset: 0,
            next: None,
        })
    };
    for (ic, oc, width, data, valid) in [
        (768, 384, 240, 6, false),
        (768, 384, 180, 5, true),
        (512, 64, 336, 6, true),  // Exactly 64 KiB.
        (512, 65, 336, 6, false), // Packed as 66 kernels.
    ] {
        let mut op = task(0, 1, ScheduledOpKind::Conv(conv()));
        op.io = TensorIoMeta {
            input_channels: ic,
            output_channels: oc,
            input_width: width,
            output_width: width,
            input_height: 1,
            output_height: 1,
            ..io()
        };
        op.tasks[0] = SplitTask {
            input_width: width,
            output_width: width,
            input_height: 1,
            output_height: 1,
            staged_rows: 1,
            input_banks: data,
            weights_banks: 8 - data,
            ..Default::default()
        };
        let mut words = emit_regcmd_f3(
            &op.io,
            &op.kind,
            &op.tasks[0],
            &RegCmdAddrs {
                input_addr: p.tensor_addr(0),
                output_addr: p.tensor_addr(1),
                weight_addr: 0,
                bias_addr: 0,
                input_b_addr: 0,
                dcomp: None,
            },
            &EmitCtx {
                luts: &[],
                fp16_io: true,
                is_last_op: true,
                wait: Wait::None,
            },
        )?;
        p.ops = vec![op];
        if !valid {
            let err = check(&p, &words).unwrap_err();
            assert!(err.to_string().contains("FP16 weight streaming"), "{err:#}");
            continue;
        }
        check(&p, &words)?;
        // A late register write must override the earlier valid configuration.
        words.push(pac::pack_word(pac::TARGET_CNA, cna::conv_con1::ADDR, 0));
        let err = check(&p, &words).unwrap_err();
        assert!(err.to_string().contains("precision"), "{err:#}");
        words.pop();
        let reuse = cna::cbuf_con0::W::reset()
            .data_bank(7)
            .weight_reuse(true)
            .raw()?;
        words.push(pac::pack_word(pac::TARGET_CNA, cna::cbuf_con0::ADDR, reuse));
        let err = check(&p, &words).unwrap_err();
        assert!(err.to_string().contains("weight reuse"), "{err:#}");

        // A second tile may reuse only the resident payload.
        let mut second = p.ops[0].tasks[0].clone();
        second.num = 1;
        p.ops[0].tasks.push(second);
        if oc == 64 {
            check(&p, &words)?;
        } else {
            let err = check(&p, &words).unwrap_err();
            assert!(err.to_string().contains("weight reuse"), "{err:#}");
        }
    }
    Ok(())
}
