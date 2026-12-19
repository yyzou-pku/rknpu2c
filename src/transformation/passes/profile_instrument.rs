// SPDX-License-Identifier: AGPL-3.0-only
//! Schedule IR pass: plans hardware-timestamp profiling markers (`--profile full|safe`),
//! reserves exact RegCmd and DDR timestamp slot space in the arena layout, and attaches
//! a `ProfilePlan` to `ScheduledProgram` for backend emission.

use crate::backend::coefs::align_up;
use crate::backend::profile::{
    plan_markers, ProfileMode, TaskProfileInfo, MARKER_REGCMD_BYTES, SLOT_DST_STRIDE,
};
use crate::backend::regcmd::{emit_regcmd_f3, EmitCtx, RegCmdAddrs};
use crate::ir::graph::{ActKind, DType};
use crate::ir::schedule::{ScheduledOpKind, ScheduledProgram, ALIGN_ARENA};
use crate::target::TargetSpec;
use crate::transformation::passes::SchedulePass;
use anyhow::Result;
use rknpu_pac::f3 as pac;

/// Planned profiling instrumentation produced by `ProfileInstrumentPass` and
/// consumed by `emit_rknn_v1004`.
#[derive(Clone, Debug)]
pub struct ProfilePlan {
    pub mode: ProfileMode,
    pub marker_after: Vec<usize>,
    pub skipped_reuse: usize,
    pub skipped_dpu_noraw: usize,
    pub marker_reg_base: u32,
    pub slot_src_off: u32,
    pub slot_dst_off: u32,
    pub task_infos: Vec<TaskProfileInfo>,
}

pub struct ProfileInstrumentPass {
    pub mode: ProfileMode,
    pub fp16_io: bool,
}

fn format_op_type(k: &ScheduledOpKind) -> String {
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
}

impl SchedulePass for ProfileInstrumentPass {
    fn name(&self) -> &'static str {
        "ProfileInstrument"
    }

    fn run(&self, prog: &mut ScheduledProgram<'_>, _target: &TargetSpec) -> Result<()> {
        if self.mode == ProfileMode::None || prog.task_packed.is_empty() {
            return Ok(());
        }

        let num_ops = prog.ops.len();
        let total_tasks = prog.task_packed.len();
        let mut task_infos = Vec::with_capacity(total_tasks);
        let mut g = 0usize;
        let mut emitted_op_idx = 0u32;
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

            let mut op_type = if let Some(j) = strip_partner {
                format!(
                    "{}->WRB->{}",
                    format_op_type(&op.kind),
                    format_op_type(&prog.ops[j].kind)
                )
            } else {
                format_op_type(&op.kind)
            };
            if ppu_partner.is_some() {
                op_type.push_str("||MaxPool");
            }
            let op_name = match &meta_op.kind {
                ScheduledOpKind::LutInit { lut_id, .. } => format!("lut_init_{}", lut_id.0),
                _ => prog
                    .graph
                    .tensors
                    .get(meta_op.io.output_index)
                    .map(|t| t.name.clone())
                    .unwrap_or_else(|| format!("op_{emitted_op_idx}")),
            };

            let base_tasks: Vec<(usize, usize)> = if let Some(j) = strip_partner {
                let mut v = Vec::with_capacity(op.tasks.len() * 2);
                for k in 0..op.tasks.len() {
                    v.push((op_i, k));
                    v.push((j, k));
                }
                v
            } else {
                (0..op.tasks.len()).map(|k| (op_i, k)).collect()
            };
            let mut step_tasks: Vec<((usize, usize), Option<(usize, usize)>)> =
                base_tasks.into_iter().map(|t| (t, None)).collect();
            if let Some(mp_i) = ppu_partner {
                let mp_n = prog.ops[mp_i].tasks.len();
                let g_n = step_tasks.len();
                for mp_k in 0..mp_n {
                    let slot = (mp_k * g_n) / mp_n;
                    step_tasks[slot].1 = Some((mp_i, mp_k));
                }
            }

            for ((cur_op_i, task_k), coissue) in step_tasks {
                let cur_op = &prog.ops[cur_op_i];
                let task = &cur_op.tasks[task_k];
                let ctx = EmitCtx {
                    luts: &prog.eng.luts,
                    fp16_io: self.fp16_io,
                    is_last_op: cur_op_i + 1 == num_ops,
                };
                let input_b_addr = match &cur_op.kind {
                    ScheduledOpKind::Elementwise(ew) => {
                        if ew.input_b_is_const {
                            cur_op.packed.weight_arena_off
                        } else {
                            prog.tensor_addr(ew.input_b_index)
                        }
                    }
                    ScheduledOpKind::Conv(c) => {
                        c.ew_add.map_or(0, |(b_idx, _, _)| prog.tensor_addr(b_idx))
                    }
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
                let task_addrs = match &cur_op.kind {
                    ScheduledOpKind::Concat(c) => RegCmdAddrs {
                        input_addr: prog.tensor_addr(c.inputs[task.num as usize]),
                        ..addrs
                    },
                    ScheduledOpKind::SpatialConcat(sc) => RegCmdAddrs {
                        input_addr: prog.tensor_addr(sc.inputs[task.num as usize]),
                        ..addrs
                    },
                    ScheduledOpKind::AtomTranspose(at) => RegCmdAddrs {
                        input_addr: prog.tensor_addr(at.inputs[task.num as usize]),
                        ..addrs
                    },
                    ScheduledOpKind::SpatialScatter2D(sc) => RegCmdAddrs {
                        input_addr: prog.tensor_addr(sc.inputs[task.num as usize]),
                        ..addrs
                    },
                    _ => addrs,
                };
                let mut regs = emit_regcmd_f3(&cur_op.io, &cur_op.kind, task, &task_addrs, &ctx);
                let read_en = |v: &[u64]| -> u32 {
                    v.last()
                        .map(|&w| {
                            let (tgt, reg, val) = pac::unpack_word(w);
                            if tgt == pac::TARGET_GLOBAL
                                && reg == pac::global::operation_enable::ADDR
                            {
                                val
                            } else {
                                0
                            }
                        })
                        .unwrap_or(0)
                };
                let mut en_mask = read_en(&regs);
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
                        fp16_io: self.fp16_io,
                        is_last_op: false,
                    };
                    let mut mp_regs =
                        emit_regcmd_f3(&mp_op.io, &mp_op.kind, mp_task, &mp_addrs, &mp_ctx);
                    en_mask |= read_en(&mp_regs);
                    regs.append(&mut mp_regs);
                }

                let mut wt_reuse = false;
                let mut data_reuse = false;
                let mut dst_addrs = [0u32; 2];
                let mut src_addrs = [0u32; 4];
                for &w in &regs {
                    let (_, reg, val) = pac::unpack_word(w);
                    match reg {
                        0x1038 => {
                            data_reuse = ((val >> 30) & 1) != 0;
                            wt_reuse = ((val >> 31) & 1) != 0;
                        }
                        0x1088 => src_addrs[0] = val,
                        0x4018 => dst_addrs[0] = val,
                        0x5018 => src_addrs[1] = val,
                        0x5038 => src_addrs[2] = val,
                        0x6070 => dst_addrs[1] = val,
                        0x701c => src_addrs[3] = val,
                        _ => {}
                    }
                }
                let n_op_tasks = cur_op.tasks.len().max(1) as u64;
                let macs = match &cur_op.kind {
                    ScheduledOpKind::Conv(c) => {
                        let oc = cur_op.io.output_channels as u64;
                        let ic_per_grp = if c.depthwise {
                            1u64
                        } else {
                            cur_op.io.input_channels as u64
                        };
                        let oh = cur_op.io.output_height as u64;
                        let ow = cur_op.io.output_width as u64;
                        (2 * oh
                            * ow
                            * oc
                            * ic_per_grp
                            * c.weights_height as u64
                            * c.weights_width as u64)
                            / n_op_tasks
                    }
                    _ => 0,
                };
                let weight_bytes = cur_op
                    .packed
                    .weights
                    .as_ref()
                    .map(|w| w.len() as u64 / n_op_tasks)
                    .unwrap_or(0);
                let extra_rd_elems: u64 = match &cur_op.kind {
                    ScheduledOpKind::Conv(c) if c.ew_add.is_some() => {
                        cur_op.io.output_height as u64
                            * cur_op.io.output_width as u64
                            * cur_op.io.output_channels as u64
                    }
                    ScheduledOpKind::Elementwise(ew) if !ew.input_b_is_const => {
                        cur_op.io.input_height as u64
                            * cur_op.io.input_width as u64
                            * cur_op.io.input_channels as u64
                    }
                    _ => 0,
                };
                let act_bytes = ((cur_op.io.input_height as u64
                    * cur_op.io.input_width as u64
                    * cur_op.io.input_channels as u64
                    + extra_rd_elems
                    + cur_op.io.output_height as u64
                        * cur_op.io.output_width as u64
                        * cur_op.io.output_channels as u64)
                    * if cur_op.io.output_dtype == DType::Fp16 {
                        2
                    } else {
                        1
                    })
                    / n_op_tasks;

                task_infos.push(TaskProfileInfo {
                    orig_task_idx: g as u32,
                    op_idx: emitted_op_idx,
                    op_type: op_type.clone(),
                    op_name: op_name.clone(),
                    en_mask,
                    is_lut_init: matches!(cur_op.kind, ScheduledOpKind::LutInit { .. }),
                    wt_reuse,
                    data_reuse,
                    dst_addrs,
                    src_addrs,
                    macs,
                    weight_bytes,
                    act_bytes,
                });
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

        let (marker_after, skipped_reuse, skipped_dpu_noraw) = plan_markers(self.mode, &task_infos);
        let n_markers = marker_after.len() as u32;

        // Reserve exact marker RegCmd space at the end of regcmd arena and shift
        // downstream arenas (misc, weights, scratch) by `delta_regcmd`.
        let marker_reg_base = prog.regcmd_size;
        let new_regcmd_size = align_up(
            marker_reg_base as usize + (n_markers * MARKER_REGCMD_BYTES) as usize,
            ALIGN_ARENA,
        ) as u32;
        let delta_regcmd = new_regcmd_size - prog.regcmd_size;
        prog.regcmd_size = new_regcmd_size;

        for (off, _) in &mut prog.misc_slices {
            *off += delta_regcmd;
        }
        for op in &mut prog.ops {
            if op.packed.biases.is_some() {
                op.packed.bias_arena_off += delta_regcmd;
            }
            if op.packed.weights.is_some() {
                op.packed.weight_arena_off += delta_regcmd;
            }
        }
        prog.scratch_offset += delta_regcmd;
        for buf in &mut prog.scratch_bufs {
            if let Some(ref mut off) = buf.arena_off {
                *off += delta_regcmd;
            }
        }

        // Reserve exact 4KB-aligned timer source slot and marker output slots at the end of scratch.
        let slot_src_off =
            align_up((prog.scratch_offset + prog.internal_size) as usize, 4096) as u32;
        let slot_dst_off = slot_src_off + 4096;
        let slot_dst_bytes =
            align_up(n_markers as usize * SLOT_DST_STRIDE as usize, 4096) as u32;
        prog.internal_size = (slot_dst_off + slot_dst_bytes) - prog.scratch_offset;

        prog.profile_plan = Some(ProfilePlan {
            mode: self.mode,
            marker_after,
            skipped_reuse,
            skipped_dpu_noraw,
            marker_reg_base,
            slot_src_off,
            slot_dst_off,
            task_infos,
        });
        Ok(())
    }
}
