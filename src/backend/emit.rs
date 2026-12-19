// SPDX-License-Identifier: AGPL-3.0-only
//! Backend codegen emitter: serializes a scheduled `ScheduledProgram` into RegCmd
//! streams, task descriptors, memory arenas, and the output RKNN v1004 container.

use crate::backend::coefs::align_up;
use crate::backend::profile::{
    emit_marker_regcmd_f3, write_profile_json, ProfileMeta, ProfileSpanMeta, SpanOpEntry,
    MARKER_PACKED_WORDS, MARKER_PC_AMT, MARKER_REGCMD_BYTES, SLOT_DST_STRIDE,
};
use crate::backend::regcmd::{emit_regcmd_f3, validate_op_dtypes_f3, EmitCtx, RegCmdAddrs};
use rknpu_pac::f3 as pac;
use crate::backend::rknn_export::{write_rknn_v1004, RknnIoFfi, RknnOpMeta};
use crate::backend::task_split::FEATURE_ATOMIC_SIZE;
use crate::ir::graph::{ActKind, GraphOp, TensorRole};
use crate::ir::schedule::{
    is_tight_rgb_conv, tensor_scale_zp, ScheduledOpKind, ScheduledProgram, ALIGN_ARENA,
};
use crate::target::{SocKind, TargetSpec};
use anyhow::{bail, Result};
use std::path::Path;

pub fn emit_rknn_v1004(
    prog: &ScheduledProgram<'_>,
    target: &TargetSpec,
    out_rknn: &Path,
    fp16_io: bool,
    profile_meta_out: Option<&Path>,
) -> Result<()> {
    if !matches!(target.soc, SocKind::Rv1126b) {
        bail!(
            "Backend currently targets RV1126B (RKNPU F3); got {}",
            target.name
        );
    }

    let total_tasks = prog.task_packed.len();
    for (op_i, op) in prog.ops.iter().enumerate() {
        validate_op_dtypes_f3(&op.io, &op.kind).map_err(|e| {
            let out_name = prog
                .graph
                .tensors
                .get(op.io.output_index)
                .map(|t| t.name.as_str())
                .unwrap_or("<unknown>");
            anyhow::anyhow!("Op #{op_i} (out='{out_name}'): {e}")
        })?;
    }

    let num_ops = prog.ops.len();
    let mut regcmd_buf = vec![0u8; prog.regcmd_size as usize];
    let task_size = align_up(total_tasks * 40, ALIGN_ARENA);
    let mut tasks_buf = vec![0u8; task_size];

    let mut g = 0usize;
    let mut op_metas: Vec<RknnOpMeta> = Vec::with_capacity(num_ops);
    let mut task_pc_link_byte_off: Vec<usize> = vec![0; total_tasks];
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
                fp16_io,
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
            let task_addrs = if let ScheduledOpKind::Concat(c) = &cur_op.kind {
                RegCmdAddrs {
                    input_addr: prog.tensor_addr(c.inputs[task.num as usize]),
                    ..addrs
                }
            } else if let ScheduledOpKind::SpatialConcat(sc) = &cur_op.kind {
                RegCmdAddrs {
                    input_addr: prog.tensor_addr(sc.inputs[task.num as usize]),
                    ..addrs
                }
            } else if let ScheduledOpKind::AtomTranspose(at) = &cur_op.kind {
                RegCmdAddrs {
                    input_addr: prog.tensor_addr(at.inputs[task.num as usize]),
                    ..addrs
                }
            } else if let ScheduledOpKind::SpatialScatter2D(sc) = &cur_op.kind {
                RegCmdAddrs {
                    input_addr: prog.tensor_addr(sc.inputs[task.num as usize]),
                    ..addrs
                }
            } else {
                addrs
            };
            let mut regs = emit_regcmd_f3(&cur_op.io, &cur_op.kind, task, &task_addrs, &ctx);
            let read_open_mask = |v: &[u64]| -> u32 {
                v.last()
                    .map(|&w| {
                        let (tgt, reg, val) = pac::unpack_word(w);
                        if tgt == pac::TARGET_GLOBAL && reg == pac::global::operation_enable::ADDR {
                            val
                        } else {
                            0
                        }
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
                };
                let mut mp_regs =
                    emit_regcmd_f3(&mp_op.io, &mp_op.kind, mp_task, &mp_addrs, &mp_ctx);
                // Strip primary trailing GLOBAL_OP_EN, append PPU regs (keeping its trailing
                // GLOBAL_OP_EN placeholder which the loop below rewrites with combined en_mask).
                if read_open_mask(&regs) != 0 {
                    regs.pop();
                }
                en_mask |= read_open_mask(&mp_regs);
                regs.append(&mut mp_regs);
            }
            let en_r = pac::global::operation_enable::R::new(en_mask);
            let imask: u32 =
                (if en_r.dpu_en() { 0x0300 } else { 0 }) | (if en_r.ppu_en() { 0x0C00 } else { 0 });
            let raw_u64 = regs.len();
            let packed = prog.task_packed[g] as usize;
            regs.resize(packed, 0);

            let next_addr: u32 = if g + 1 < total_tasks {
                prog.task_offs[g + 1]
            } else {
                0
            };
            let next_amt: u32 = if g + 1 < total_tasks {
                prog.task_packed[g + 1] / 2 - 1
            } else {
                0
            };

            for e in 0..raw_u64 {
                let (etgt, ereg, _) = pac::unpack_word(regs[e]);
                let is_open =
                    etgt == pac::TARGET_GLOBAL && ereg == pac::global::operation_enable::ADDR;
                if !is_open {
                    continue;
                }
                assert!(
                    e + 3 < packed,
                    "task {g} regcmd buffer too small for PC chaining (e={e}, packed={packed})"
                );
                regs[e] =
                    pac::pack_word(pac::TARGET_PC, pac::pc::base_address::ADDR, next_addr);
                regs[e + 1] =
                    pac::pack_word(pac::TARGET_PC, pac::pc::register_amounts::ADDR, next_amt);
                regs[e + 2] = pac::pack_word(pac::TARGET_PC_SYNC, 0, 0);
                regs[e + 3] = pac::pack_word(
                    pac::TARGET_GLOBAL,
                    pac::global::operation_enable::ADDR,
                    en_mask,
                );
                task_pc_link_byte_off[g] = prog.task_offs[g] as usize + e * 8;
                break;
            }

            let dst_off = prog.task_offs[g] as usize;
            for (k, &w) in regs.iter().enumerate() {
                regcmd_buf[dst_off + k * 8..dst_off + k * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }

            let td = &mut tasks_buf[g * 40..(g + 1) * 40];
            let regcfg_amount = if packed > 4 { (packed - 4) as u32 } else { packed as u32 };
            td[0..4].copy_from_slice(&0u32.to_le_bytes());
            td[4..8].copy_from_slice(&(emitted_op_idx as u32).to_le_bytes());
            td[8..12].copy_from_slice(&en_mask.to_le_bytes());
            td[12..16].copy_from_slice(&imask.to_le_bytes());
            td[16..20].copy_from_slice(&0x1_FFFFu32.to_le_bytes());
            td[20..24].copy_from_slice(&0u32.to_le_bytes());
            td[24..28].copy_from_slice(&regcfg_amount.to_le_bytes());
            td[28..32].copy_from_slice(&0u32.to_le_bytes());
            td[32..40].copy_from_slice(&(prog.task_offs[g] as u64).to_le_bytes());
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
        if let Some(wm) = &op.packed.weights {
            let dst_off = (op.packed.weight_arena_off - prog.regcmd_size - prog.misc_size) as usize;
            wt_buf[dst_off..dst_off + wm.len()].copy_from_slice(wm);
        }
    }
    let wt_slice = &wt_buf[..prog.weight_size as usize];

    // Build I/O metadata list (external inputs and outputs in graph tensor order)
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

    // Apply ProfilePlan produced by `ProfileInstrumentPass`, if enabled
    let (final_tasks_buf, final_task_count) = if let Some(plan) = &prog.profile_plan {
        let marker_after = &plan.marker_after;
        let task_infos = &plan.task_infos;
        let n_markers = marker_after.len();
        let new_total = total_tasks + n_markers;
        let new_task_size = align_up(new_total * 40, ALIGN_ARENA);
        let mut new_tasks_buf = vec![0u8; new_task_size];

        let mut out_t = 0usize;
        let mut mk_i = 0usize;
        let mut spans: Vec<ProfileSpanMeta> = Vec::with_capacity(n_markers);
        let mut prev_end: isize = -1;

        for g_idx in 0..total_tasks {
            let src_td = &tasks_buf[g_idx * 40..(g_idx + 1) * 40];
            new_tasks_buf[out_t * 40..(out_t + 1) * 40].copy_from_slice(src_td);
            out_t += 1;

            if mk_i < n_markers && marker_after[mk_i] == g_idx {
                let mk_reg_off = plan.marker_reg_base + (mk_i as u32) * MARKER_REGCMD_BYTES;
                let mk_dst_off = plan.slot_dst_off + (mk_i as u32) * SLOT_DST_STRIDE;

                let link_off = task_pc_link_byte_off[g_idx];
                let w_addr =
                    pac::pack_word(pac::TARGET_PC, pac::pc::base_address::ADDR, mk_reg_off);
                let w_amt = pac::pack_word(
                    pac::TARGET_PC,
                    pac::pc::register_amounts::ADDR,
                    MARKER_PC_AMT,
                );
                regcmd_buf[link_off..link_off + 8].copy_from_slice(&w_addr.to_le_bytes());
                regcmd_buf[link_off + 8..link_off + 16].copy_from_slice(&w_amt.to_le_bytes());

                let next_addr = if g_idx + 1 < total_tasks {
                    prog.task_offs[g_idx + 1]
                } else {
                    0
                };
                let next_amt = if g_idx + 1 < total_tasks {
                    prog.task_packed[g_idx + 1] / 2 - 1
                } else {
                    0
                };
                let mk_words =
                    emit_marker_regcmd_f3(plan.slot_src_off, mk_dst_off, next_addr, next_amt);
                for (k, &w) in mk_words.iter().enumerate() {
                    let off = mk_reg_off as usize + k * 8;
                    regcmd_buf[off..off + 8].copy_from_slice(&w.to_le_bytes());
                }

                let attached_op_idx = task_infos[g_idx].op_idx;
                op_metas[attached_op_idx as usize].task_count += 1;
                let td = &mut new_tasks_buf[out_t * 40..(out_t + 1) * 40];
                let regcfg_amount = MARKER_PACKED_WORDS - 4;
                td[0..4].copy_from_slice(&0u32.to_le_bytes());
                td[4..8].copy_from_slice(&attached_op_idx.to_le_bytes());
                td[8..12].copy_from_slice(&0x18u32.to_le_bytes());
                td[12..16].copy_from_slice(&0x0300u32.to_le_bytes());
                td[16..20].copy_from_slice(&0x1_FFFFu32.to_le_bytes());
                td[20..24].copy_from_slice(&0u32.to_le_bytes());
                td[24..28].copy_from_slice(&regcfg_amount.to_le_bytes());
                td[28..32].copy_from_slice(&0u32.to_le_bytes());
                td[32..40].copy_from_slice(&(mk_reg_off as u64).to_le_bytes());
                out_t += 1;

                let t_start = (prev_end + 1) as usize;
                let t_end = g_idx;
                let mut ops_in_span: Vec<SpanOpEntry> = Vec::new();
                let mut span_macs = 0u64;
                let mut span_wt = 0u64;
                let mut span_act = 0u64;
                for ti in &task_infos[t_start..=t_end] {
                    span_macs += ti.macs;
                    span_wt += ti.weight_bytes;
                    span_act += ti.act_bytes;
                    if let Some(last) = ops_in_span.last_mut().filter(|e| e.op_idx == ti.op_idx) {
                        last.tasks += 1;
                        last.macs += ti.macs;
                        last.weight_bytes += ti.weight_bytes;
                        last.act_bytes += ti.act_bytes;
                    } else {
                        ops_in_span.push(SpanOpEntry {
                            op_idx: ti.op_idx,
                            op_type: ti.op_type.clone(),
                            op_name: ti.op_name.clone(),
                            tasks: 1,
                            macs: ti.macs,
                            weight_bytes: ti.weight_bytes,
                            act_bytes: ti.act_bytes,
                        });
                    }
                }
                spans.push(ProfileSpanMeta {
                    span_idx: mk_i,
                    marker_idx: mk_i,
                    task_start: t_start,
                    task_end: t_end,
                    task_count: t_end - t_start + 1,
                    macs: span_macs,
                    weight_bytes: span_wt,
                    act_bytes: span_act,
                    ops: ops_in_span,
                });
                prev_end = g_idx as isize;
                mk_i += 1;
            }
        }
        assert_eq!(out_t, new_total);

        let default_meta_path = {
            let mut os = out_rknn.as_os_str().to_os_string();
            os.push(".profile.json");
            std::path::PathBuf::from(os)
        };
        let meta_path = profile_meta_out.unwrap_or(&default_meta_path);
        let model_name = out_rknn
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.rknn")
            .to_string();
        let meta = ProfileMeta {
            mode: plan.mode,
            model_name,
            total_orig_tasks: total_tasks,
            total_emitted_tasks: new_total,
            marker_count: n_markers,
            skipped_reuse: plan.skipped_reuse,
            skipped_dpu_noraw: plan.skipped_dpu_noraw,
            slot_src_offset: plan.slot_src_off,
            slot_dst_offset: plan.slot_dst_off,
            slot_dst_stride: SLOT_DST_STRIDE,
            spans,
        };
        write_profile_json(meta_path, &meta)?;
        eprintln!(
            "[profile:{}] emitted {} markers (skipped: reuse={}, dpu_noraw={}), metadata -> {}",
            plan.mode.as_str(),
            n_markers,
            plan.skipped_reuse,
            plan.skipped_dpu_noraw,
            meta_path.display()
        );
        (new_tasks_buf, new_total as u32)
    } else {
        (tasks_buf, total_tasks as u32)
    };

    write_rknn_v1004(
        out_rknn,
        &final_tasks_buf,
        final_task_count,
        &regcmd_buf,
        misc_slice,
        wt_slice,
        prog.internal_size,
        &io_list,
        &io_names,
        &op_metas,
        fp16_io,
    )?;
    Ok(())
}
