// SPDX-License-Identifier: AGPL-3.0-only
//! Backend codegen emitter: serializes a scheduled `ScheduledProgram` into RegCmd
//! streams, task descriptors, memory arenas, and the output RKNN v1004 container.

use crate::backend::coefs::align_up;
use crate::backend::profile::write_schedule_profile_json_for_target;
use crate::backend::regcmd::{emit_regcmd_f3, EmitCtx, RegCmdAddrs};
use rknpu_pac::f3 as pac;
use crate::backend::rknn_export::{write_rknn_v1004, RknnIoFfi, RknnOpMeta};
use crate::backend::task_split::FEATURE_ATOMIC_SIZE;
use crate::ir::graph::{ActKind, GraphOp, TensorRole};
use crate::transformation::analysis::cna::is_tight_rgb_conv;
use crate::ir::schedule::{
    tensor_scale_zp, ScheduledOpKind, ScheduledProgram, ALIGN_ARENA,
};
use crate::target::{SocKind, TargetSpec};
use anyhow::{bail, Context, Result};
use std::path::Path;

// Keep the existing public entry point. Pass orchestration lives in the pipeline.
pub use crate::emit_rknn_v1004;

#[derive(Default)]
pub struct EncodedCommands {
    pub tasks: Vec<u8>,
    pub registers: Vec<u8>,
    pub op_metas: Vec<RknnOpMeta>,
}

pub fn encode_commands(
    prog: &ScheduledProgram<'_>,
    target: &TargetSpec,
    fp16_io: bool,
    plan: &crate::transformation::passes::sync::SyncPlan,
) -> Result<EncodedCommands> {
    if !matches!(target.soc, SocKind::Rv1126b) {
        bail!(
            "Backend currently targets RV1126B (RKNPU F3); got {}",
            target.name
        );
    }

    let total_tasks = prog.task_packed.len();
    let steps = prog.emit_task_schedule();
    let num_ops = prog.ops.len();
    let mut regcmd_buf = vec![0u8; prog.regcmd_size as usize];
    let task_size = align_up(total_tasks * 40, ALIGN_ARENA);
    let mut tasks_buf = vec![0u8; task_size];

    let mut g = 0usize;
    anyhow::ensure!(plan.waits.len() == total_tasks && steps.len() == total_tasks, "launch count differs from the command reservation");
    let mut op_metas: Vec<RknnOpMeta> = Vec::with_capacity(num_ops);
    let mut op_i = 0usize;
    while op_i < num_ops {
        let op = &prog.ops[op_i];
        if op.tasks.is_empty() {
            op_i += 1;
            continue;
        }
        let strip_partner = op.wrb_strip_partner;
        let ppu_partner = op.ppu_coissue_partner;
        let meta_op_i = strip_partner.unwrap_or(op_i);
        let meta_op = &prog.ops[meta_op_i];
        let emitted_op_idx = op_metas.len();
        let format_op_type = |k: &ScheduledOpKind| -> String {
            match k {
                ScheduledOpKind::Conv(c) => {
                    let base = if c.is_deconv {
                        "ConvTranspose"
                    } else if c.depthwise {
                        "DWConv"
                    } else {
                        "Conv"
                    };
                    let mut s = match c.act {
                        ActKind::None => base.to_string(),
                        ActKind::Relu => format!("{base}+ReLU"),
                        ActKind::Silu => format!("{base}+SiLU"),
                        ActKind::Gelu => format!("{base}+GELU"),
                        ActKind::QuickGelu => format!("{base}+QuickGELU"),
                        ActKind::HardSigmoid { .. } => format!("{base}+HardSigmoid"),
                        ActKind::HardSigmoidPlusOne { .. } => format!("{base}+HardSigmoid1p"),
                        ActKind::HardSwish => format!("{base}+HardSwish"),
                        ActKind::Sigmoid => format!("{base}+Sigmoid"),
                        ActKind::Clip { .. } => format!("{base}+Clip"),
                        ActKind::LeakyRelu { .. } => format!("{base}+LeakyRelu"),
                        ActKind::Exp => format!("{base}+Exp"),
                        ActKind::Recip { .. } => format!("{base}+Recip"),
                        ActKind::Rsqrt { .. } => format!("{base}+Rsqrt"),
                        ActKind::SquareExcess { .. } => format!("{base}+SqExcess"),
                        ActKind::Tanh => format!("{base}+Tanh"),
                        ActKind::Inv => format!("{base}+Inv"),
                        ActKind::Sqrt => format!("{base}+Sqrt"),
                        ActKind::Log => format!("{base}+Log"),
                    };
                    if c.ew_add.is_some() {
                        s.push_str("+Add");
                    }
                    s
                }
                ScheduledOpKind::Elementwise(e) => match e.op {
                    crate::ir::engine::EwOpKind::Add => "Add".to_string(),
                    crate::ir::engine::EwOpKind::Sub => "Sub".to_string(),
                    crate::ir::engine::EwOpKind::Mul => "Mul".to_string(),
                    crate::ir::engine::EwOpKind::Max => "Max".to_string(),
                },
                ScheduledOpKind::MaxPool(_) => "MaxPool".to_string(),
                ScheduledOpKind::Concat(_) => "Concat".to_string(),
                ScheduledOpKind::SpatialConcat(_) => "SpatialConcat".to_string(),
                ScheduledOpKind::SpatialSlice(_) => "SpatialSlice".to_string(),
                ScheduledOpKind::AtomTranspose(_) => "AtomTranspose".to_string(),
                ScheduledOpKind::SpatialCrop2D(_) => "SpatialCrop2D".to_string(),
                ScheduledOpKind::SpatialScatter2D(_) => "SpatialScatter2D".to_string(),
                ScheduledOpKind::Resize => "Resize".to_string(),
                ScheduledOpKind::LutInit { .. } => "LutInit".to_string(),
                ScheduledOpKind::Fp16ToI8 { .. } => "FP16ToI8".to_string(),
                ScheduledOpKind::I8ToFp16 => "I8ToFP16".to_string(),
            }
        };
        let op_type = if let Some(j) = strip_partner {
            format!(
                "{}->WRB->{}",
                format_op_type(&op.kind),
                format_op_type(&prog.ops[j].kind)
            )
        } else {
            format_op_type(&op.kind)
        };
        let op_name = match &meta_op.kind {
            ScheduledOpKind::LutInit { lut_id, .. } => format!("lut_init_{}", lut_id.0),
            _ => prog
                .graph
                .tensors
                .get(meta_op.io.output_index)
                .map(|t| t.name.clone())
                .unwrap_or_else(|| format!("op_{emitted_op_idx}")),
        };
        let out_tensor = match &meta_op.kind {
            ScheduledOpKind::LutInit { .. } => None,
            _ => prog.eng.surfaces.get(meta_op.io.output_index).and_then(|s| {
                let abs_off = prog.tensor_addr(meta_op.io.output_index);
                if abs_off < prog.scratch_offset {
                    return None;
                }
                let dims = s.dims_nhwc;
                let (scale, zp) = tensor_scale_zp(&s.quant);
                let is_fp16 = s.dtype == crate::ir::graph::DType::Fp16;
                let byte_size = if is_fp16 {
                    dims[3].div_ceil(8) * dims[1] * dims[2] * 16
                } else {
                    dims[3].div_ceil(FEATURE_ATOMIC_SIZE)
                        * dims[1]
                        * dims[2]
                        * FEATURE_ATOMIC_SIZE
                };
                Some(RknnIoFfi {
                    dims,
                    scale,
                    zero_point: zp,
                    is_signed: i32::from(s.dtype.is_signed()),
                    is_input: 0,
                    is_tight_rgb: 0,
                    is_fp16: i32::from(is_fp16),
                    scratch_off: abs_off - prog.scratch_offset,
                    byte_size,
                })
            }),
        };
        let op_type = if ppu_partner.is_some() {
            format!("{op_type}||MaxPool")
        } else {
            op_type
        };
        let meta_task_count = if let Some(j) = strip_partner {
            (op.tasks.len() + prog.ops[j].tasks.len()) as u32
        } else {
            op.tasks.len() as u32
        };
        op_metas.push(RknnOpMeta {
            op_type,
            name: op_name,
            task_count: meta_task_count,
            out_tensor,
        });

        for &step in &steps[g..g + meta_task_count as usize] {
            let (mut regs, en_mask, imask) = emit_step_regs(prog, step, fp16_io, plan.waits[g])?;
            let raw_u64 = regs.len();
            let packed = prog.task_packed[g] as usize;
            anyhow::ensure!(packed == (raw_u64 + 3).next_multiple_of(2), "task {g}: command length mismatch");
            regs.resize(packed, 0);

            let next_addr: u32 = if g + 1 < total_tasks {
                prog.task_offs[g + 1]
            } else {
                0
            };
            let next_amt: u32 = if g + 1 < total_tasks {
                let count = prog.task_packed[g + 1];
                anyhow::ensure!(count >= 4 && count % 2 == 0, "invalid PC command length {count}");
                pac::pc::register_amounts::W::reset().bits15_0(count / 2 - 1).raw()
                    .with_context(|| format!("task {g}: next PC command length"))?
            } else {
                0
            };

            patch_pc_tail(&mut regs, raw_u64, g, next_addr, next_amt, en_mask)?;

            let dst_off = prog.task_offs[g] as usize;
            for (k, &w) in regs.iter().enumerate() {
                regcmd_buf[dst_off + k * 8..dst_off + k * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }

            write_task_descriptor(
                &mut tasks_buf[g * 40..(g + 1) * 40],
                emitted_op_idx as u32,
                en_mask,
                imask,
                packed,
                prog.task_offs[g],
            );
            g += 1;
        }
        op_i = if let Some(mp_i) = ppu_partner {
            mp_i + 1
        } else if strip_partner.is_some() {
            op_i + 2
        } else {
            op_i + 1
        };
    }

    Ok(EncodedCommands { tasks: tasks_buf, registers: regcmd_buf, op_metas })
}

/// Emit one scheduled step's raw F3 register words (including optional Conv||MaxPool co-issue
/// merging), returning `(regs, en_mask, imask)`.
fn emit_step_regs(
    prog: &ScheduledProgram<'_>,
    ((cur_op_i, task_k), coissue): ((usize, usize), Option<(usize, usize)>),
    fp16_io: bool,
    wait: crate::transformation::passes::sync::Wait,
) -> Result<(Vec<u64>, u32, u32)> {
    let num_ops = prog.ops.len();
    let cur_op = &prog.ops[cur_op_i];
    let task = &cur_op.tasks[task_k];
    let ctx = EmitCtx {
        luts: &prog.eng.luts,
        fp16_io,
        is_last_op: cur_op_i + 1 == num_ops,
        wait,
    };

    let input_b_addr = match &cur_op.kind {
        ScheduledOpKind::Elementwise(ew) => {
            if ew.input_b_is_const {
                cur_op.packed.weight_arena_off
            } else {
                prog.tensor_addr(ew.input_b_index)
            }
        }
        ScheduledOpKind::Conv(c) => c.ew_add.map_or(0, |(b_idx, _, _)| prog.tensor_addr(b_idx)),
        _ => 0,
    };
    let weight_addr = match &cur_op.kind {
        ScheduledOpKind::Conv(c) => {
            if let Some((wt_idx, wt_off)) = c.dynamic_weight {
                prog.tensor_addr(wt_idx) + wt_off
            } else {
                cur_op.packed.weight_arena_off
            }
        }
        _ => cur_op.packed.weight_arena_off,
    };
    let addrs = RegCmdAddrs {
        input_addr: prog.tensor_addr(cur_op.io.input_index),
        input_b_addr,
        output_addr: prog.tensor_addr(cur_op.io.output_index),
        weight_addr,
        bias_addr: cur_op.packed.bias_arena_off,
        dcomp: cur_op.packed.dcomp,
    };
    let task_addrs = if matches!(cur_op.kind, ScheduledOpKind::LutInit { .. }) {
        let addr = prog.scratch_offset + (prog.internal_size - ALIGN_ARENA as u32);
        RegCmdAddrs { input_addr: addr, output_addr: addr, ..addrs }
    } else if let ScheduledOpKind::Concat(c) = &cur_op.kind {
        RegCmdAddrs { input_addr: prog.tensor_addr(c.inputs[task.num as usize]), ..addrs }
    } else if let ScheduledOpKind::SpatialConcat(sc) = &cur_op.kind {
        RegCmdAddrs { input_addr: prog.tensor_addr(sc.inputs[task.num as usize]), ..addrs }
    } else if let ScheduledOpKind::AtomTranspose(at) = &cur_op.kind {
        RegCmdAddrs { input_addr: prog.tensor_addr(at.inputs[task.num as usize]), ..addrs }
    } else if let ScheduledOpKind::SpatialScatter2D(sc) = &cur_op.kind {
        RegCmdAddrs { input_addr: prog.tensor_addr(sc.inputs[task.num as usize]), ..addrs }
    } else {
        addrs
    };

    let mut regs = emit_regcmd_f3(&cur_op.io, &cur_op.kind, task, &task_addrs, &ctx)
        .with_context(|| format!("RegCmd op {cur_op_i}, tile {task_k}"))?;
    let read_open_mask = |v: &[u64]| -> u32 {
        v.last()
            .and_then(|&w| {
                let (tgt, reg, val) = pac::unpack_word(w);
                (tgt == pac::TARGET_GLOBAL && reg == pac::global::operation_enable::ADDR)
                    .then_some(val)
            })
            .unwrap_or(0)
    };
    let mut en_mask = read_open_mask(&regs);
    if let Some((mp_i, mp_k)) = coissue {
        let mp_op = &prog.ops[mp_i];
        let mp_task = &mp_op.tasks[mp_k];
        let mp_addrs = RegCmdAddrs {
            input_addr: prog.tensor_addr(mp_op.io.input_index),
            input_b_addr: 0,
            output_addr: prog.tensor_addr(mp_op.io.output_index),
            weight_addr: 0,
            bias_addr: 0,
            dcomp: None,
        };
        let mp_ctx = EmitCtx {
            luts: &prog.eng.luts,
            fp16_io,
            is_last_op: false,
            wait: crate::transformation::passes::sync::Wait::None,
        };
        let mut mp_regs = emit_regcmd_f3(&mp_op.io, &mp_op.kind, mp_task, &mp_addrs, &mp_ctx)
            .with_context(|| format!("RegCmd op {mp_i}, tile {mp_k}"))?;
        if read_open_mask(&regs) != 0 {
            regs.pop();
        }
        en_mask |= read_open_mask(&mp_regs);
        regs.append(&mut mp_regs);
    }
    let en_r = pac::global::operation_enable::R::new(en_mask);
    let imask: u32 =
        (if en_r.dpu_en() { 0x0300 } else { 0 }) | (if en_r.ppu_en() { 0x0C00 } else { 0 });
    Ok((regs, en_mask, imask))
}

/// Replace the trailing `GLOBAL_OP_EN` placeholder with the 4-word F3 PC chain framing
/// (`PC.base_address`, `PC.register_amounts`, `PC_SYNC`, `GLOBAL_OP_EN`), returning the
/// word index of `PC.base_address`.
fn patch_pc_tail(
    regs: &mut [u64],
    raw_u64: usize,
    g: usize,
    next_addr: u32,
    next_amt: u32,
    en_mask: u32,
) -> Result<Option<usize>> {
    let packed = regs.len();
    for e in 0..raw_u64 {
        let (etgt, ereg, _) = pac::unpack_word(regs[e]);
        if etgt == pac::TARGET_GLOBAL && ereg == pac::global::operation_enable::ADDR {
            anyhow::ensure!(
                e + 3 < packed,
                "task {g} regcmd buffer too small for PC chaining (e={e}, packed={packed})"
            );
            regs[e] = pac::pack_word(pac::TARGET_PC, pac::pc::base_address::ADDR, next_addr);
            regs[e + 1] =
                pac::pack_word(pac::TARGET_PC, pac::pc::register_amounts::ADDR, next_amt);
            // Mandatory F3 launch framing. This word never replaces an early wait.
            regs[e + 2] = pac::pack_word(pac::TARGET_PC_SYNC, 0, 0);
            regs[e + 3] =
                pac::pack_word(pac::TARGET_GLOBAL, pac::global::operation_enable::ADDR, en_mask);
            return Ok(Some(e));
        }
    }
    Ok(None)
}

fn write_task_descriptor(
    td: &mut [u8],
    op_idx: u32,
    en_mask: u32,
    imask: u32,
    packed: usize,
    arena_off: u32,
) {
    let regcfg_amount = if packed > 4 { (packed - 4) as u32 } else { packed as u32 };
    td[0..4].copy_from_slice(&0u32.to_le_bytes());
    td[4..8].copy_from_slice(&op_idx.to_le_bytes());
    td[8..12].copy_from_slice(&en_mask.to_le_bytes());
    td[12..16].copy_from_slice(&imask.to_le_bytes());
    td[16..20].copy_from_slice(&0x1_FFFFu32.to_le_bytes());
    td[20..24].copy_from_slice(&0u32.to_le_bytes());
    td[24..28].copy_from_slice(&regcfg_amount.to_le_bytes());
    td[28..32].copy_from_slice(&0u32.to_le_bytes());
    td[32..40].copy_from_slice(&(arena_off as u64).to_le_bytes());
}

/// Single-pass F3 command encoder for [`ArenaLayoutMode::Resident`] schedules:
/// emits each task's RegCmd once with real DMA addresses, populates `prog.task_offs`,
/// `prog.task_packed`, and `prog.regcmd_size`, and backpatches each prior task's PC
/// chain words (`base_address`, `register_amounts`) so `CommandPassManager` can run
/// all standard verifiers without a prior `measure_registers()` pass.
pub fn encode_commands_resident(
    prog: &mut ScheduledProgram<'_>,
    target: &TargetSpec,
    fp16_io: bool,
    plan: &crate::transformation::passes::sync::SyncPlan,
) -> Result<EncodedCommands> {
    if !matches!(target.soc, SocKind::Rv1126b) {
        bail!(
            "Backend currently targets RV1126B (RKNPU F3); got {}",
            target.name
        );
    }

    let steps = prog.emit_task_schedule();
    let total_tasks = steps.len();
    anyhow::ensure!(
        plan.waits.len() == total_tasks,
        "sync plan length {} differs from scheduled launches {}",
        plan.waits.len(),
        total_tasks
    );

    let num_ops = prog.ops.len();
    let mut regcmd_buf: Vec<u8> = Vec::with_capacity(total_tasks * 1024);
    let task_size = align_up(total_tasks * 40, ALIGN_ARENA);
    let mut tasks_buf = vec![0u8; task_size];
    let mut task_offs: Vec<u32> = Vec::with_capacity(total_tasks);
    let mut task_packed: Vec<u32> = Vec::with_capacity(total_tasks);
    let mut prev_pc_byte_off: Option<usize> = None;

    let mut g = 0usize;
    let mut op_i = 0usize;
    let mut emitted_op_idx = 0usize;
    while op_i < num_ops {
        let op = &prog.ops[op_i];
        if op.tasks.is_empty() {
            op_i += 1;
            continue;
        }
        let strip_partner = op.wrb_strip_partner;
        let ppu_partner = op.ppu_coissue_partner;
        let meta_task_count = if let Some(j) = strip_partner {
            (op.tasks.len() + prog.ops[j].tasks.len()) as u32
        } else {
            op.tasks.len() as u32
        };

        for &step in &steps[g..g + meta_task_count as usize] {
            let (mut regs, en_mask, imask) = emit_step_regs(prog, step, fp16_io, plan.waits[g])?;
            let raw_u64 = regs.len();
            let packed = (raw_u64 + 3).next_multiple_of(2);
            regs.resize(packed, 0);

            let cur_buf_off = regcmd_buf.len() as u32;
            let cur_arena_off = prog
                .regcmd_offset
                .checked_add(cur_buf_off)
                .context("RegCmd arena offset overflow")?;
            if let Some(pc_off) = prev_pc_byte_off {
                let amt = pac::pc::register_amounts::W::reset()
                    .bits15_0((packed as u32) / 2 - 1)
                    .raw()
                    .with_context(|| format!("task {}: next PC command length", g - 1))?;
                let w_addr =
                    pac::pack_word(pac::TARGET_PC, pac::pc::base_address::ADDR, cur_arena_off);
                let w_amt = pac::pack_word(pac::TARGET_PC, pac::pc::register_amounts::ADDR, amt);
                regcmd_buf[pc_off..pc_off + 8].copy_from_slice(&w_addr.to_le_bytes());
                regcmd_buf[pc_off + 8..pc_off + 16].copy_from_slice(&w_amt.to_le_bytes());
            }

            let pc_word = patch_pc_tail(&mut regs, raw_u64, g, 0, 0, en_mask)?;
            prev_pc_byte_off = pc_word.map(|e| cur_buf_off as usize + e * 8);

            for &w in &regs {
                regcmd_buf.extend_from_slice(&w.to_le_bytes());
            }
            task_offs.push(cur_arena_off);
            task_packed.push(packed as u32);

            write_task_descriptor(
                &mut tasks_buf[g * 40..(g + 1) * 40],
                emitted_op_idx as u32,
                en_mask,
                imask,
                packed,
                cur_arena_off,
            );
            g += 1;
        }
        emitted_op_idx += 1;
        op_i = if let Some(mp_i) = ppu_partner {
            mp_i + 1
        } else if strip_partner.is_some() {
            op_i + 2
        } else {
            op_i + 1
        };
    }

    let aligned_regcmd = align_up(regcmd_buf.len(), ALIGN_ARENA);
    regcmd_buf.resize(aligned_regcmd, 0);
    prog.task_offs = task_offs;
    prog.task_packed = task_packed;
    prog.regcmd_size = aligned_regcmd as u32;

    Ok(EncodedCommands {
        tasks: tasks_buf,
        registers: regcmd_buf,
        op_metas: Vec::new(),
    })
}

/// Collect external input/output descriptors and cleaned tensor names in graph order.
pub fn collect_io_metadata(prog: &ScheduledProgram<'_>) -> (Vec<RknnIoFfi>, Vec<String>) {
    let mut is_produced = vec![false; prog.graph.tensors.len()];
    let mut is_consumed = vec![false; prog.graph.tensors.len()];
    for node in prog.graph.live_nodes() {
        for &inp in &node.inputs {
            if prog.graph.tensor(inp).role != TensorRole::Constant {
                is_consumed[inp.0] = true;
            }
        }
        if matches!(node.op, GraphOp::Conv { .. }) {
            is_consumed[node.inputs[0].0] = true;
        }
        is_produced[node.outputs[0].0] = true;
    }

    let mut io_list: Vec<RknnIoFfi> = Vec::new();
    let mut io_names: Vec<String> = Vec::new();
    let push_io = |io_list: &mut Vec<RknnIoFfi>, io_names: &mut Vec<String>, idx: usize, is_in: bool| {
        let s = &prog.eng.surfaces[idx];
        let dims = s.dims_nhwc;
        let (scale, zp) = tensor_scale_zp(&s.quant);
        let is_tight_rgb = is_in
            && prog.ops.iter().any(|op| {
                matches!(
                    &op.kind,
                    ScheduledOpKind::Conv(c) if op.io.input_index == idx && is_tight_rgb_conv(&op.io, c)
                )
            });
        let abs_off = prog.tensor_addr(idx);
        let scratch_off = abs_off - prog.scratch_offset;
        let is_fp16 = s.dtype == crate::ir::graph::DType::Fp16;
        let byte_size = if is_tight_rgb {
            dims[1] * dims[2] * 3
        } else if is_fp16 {
            let c1 = dims[3].div_ceil(8);
            c1 * dims[1] * dims[2] * 16
        } else {
            let c1 = dims[3].div_ceil(FEATURE_ATOMIC_SIZE);
            c1 * dims[1] * dims[2] * FEATURE_ATOMIC_SIZE
        };
        let uses_u8_cvt = is_in
            && prog.ops.iter().any(|op| {
                op.io.input_index == idx
                    && matches!(&op.kind, ScheduledOpKind::Conv(c) if c.input_norm.is_some())
            });
        io_list.push(RknnIoFfi {
            dims,
            scale: if uses_u8_cvt { 1.0 } else { scale },
            zero_point: if uses_u8_cvt { 0 } else { zp },
            is_signed: if uses_u8_cvt { 0 } else { i32::from(s.dtype.is_signed()) },
            is_input: i32::from(is_in),
            is_tight_rgb: i32::from(is_tight_rgb),
            is_fp16: i32::from(is_fp16),
            scratch_off,
            byte_size,
        });
        let raw_name = prog.graph.tensors[idx].name.as_str();
        let clean_name = raw_name
            .strip_suffix("_DequantizeLinear_Output")
            .or_else(|| raw_name.strip_suffix("_QuantizeLinear_Output"))
            .unwrap_or(raw_name);
        io_names.push(clean_name.to_string());
    };
    if !prog.graph.inputs.is_empty() {
        for &in_tid in &prog.graph.inputs {
            if is_consumed[in_tid.0] && !is_produced[in_tid.0] {
                push_io(&mut io_list, &mut io_names, in_tid.0, true);
            }
        }
    } else {
        for idx in 0..prog.graph.tensors.len() {
            if is_consumed[idx] && !is_produced[idx] {
                push_io(&mut io_list, &mut io_names, idx, true);
            }
        }
    }
    if !prog.graph.outputs.is_empty() {
        for &out_tid in &prog.graph.outputs {
            push_io(&mut io_list, &mut io_names, out_tid.0, false);
        }
    } else {
        for idx in 0..prog.graph.tensors.len() {
            if is_produced[idx] && !is_consumed[idx] {
                push_io(&mut io_list, &mut io_names, idx, false);
            }
        }
    }
    (io_list, io_names)
}

pub fn serialize_rknn(
    prog: &ScheduledProgram<'_>,
    encoded: &EncodedCommands,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    emit_profile_meta: bool,
    profile_meta_out: Option<&Path>,
) -> Result<()> {

    // Assemble contiguous Misc and Weights buffers
    let mut misc_buf = vec![0u8; (prog.misc_size as usize).max(64)];
    let mut m_idx = 0usize;
    for op in &prog.ops {
        if let Some(bm) = &op.packed.biases {
            let (arena_off, msz) = prog.misc_slices[m_idx];
            let dst_off = (arena_off - prog.regcmd_size) as usize;
            misc_buf[dst_off..dst_off + msz].copy_from_slice(&bm[..msz]);
            m_idx += 1;
        }
    }
    let misc_slice = &misc_buf[..prog.misc_size as usize];

    let mut wt_buf = vec![0u8; (prog.weight_size as usize).max(64)];
    for op in &prog.ops {
        if let Some(wm) = op.packed.weights.as_ref().and_then(|w| w.as_owned()) {
            let dst_off = (op.packed.weight_arena_off - prog.regcmd_size - prog.misc_size) as usize;
            wt_buf[dst_off..dst_off + wm.len()].copy_from_slice(wm);
        }
    }
    let wt_slice = &wt_buf[..prog.weight_size as usize];

    let (io_list, io_names) = collect_io_metadata(prog);

    if emit_profile_meta || profile_meta_out.is_some() {
        let default_meta_path = {
            let mut os = out_rknn.as_os_str().to_os_string();
            os.push(".profile.json");
            std::path::PathBuf::from(os)
        };
        let meta_path = profile_meta_out.unwrap_or(&default_meta_path);
        write_schedule_profile_json_for_target(prog, out_rknn, meta_path, fp16_io, target)?;
    }

    write_rknn_v1004(
        out_rknn,
        &encoded.tasks,
        prog.task_packed.len() as u32,
        &encoded.registers,
        misc_slice,
        wt_slice,
        prog.internal_size,
        &io_list,
        &io_names,
        &encoded.op_metas,
        fp16_io,
    )?;
    Ok(())
}
