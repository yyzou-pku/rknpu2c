//! Pure backend codegen emitter: serializes a fully scheduled `ScheduledProgram`
//! into chained 64-bit RegCmd streams, 40-byte task descriptors, contiguous Misc/Weights
//! arenas, I/O FFI metadata, and writes the final RKNN v1004 binary container.

use crate::backend::coefs::align_up;
use crate::backend::regcmd::{
    emit_regcmd_f3, validate_op_dtypes_f3, EmitCtx, RegCmdAddrs, GLOBAL_OP_CONV_ALL,
    GLOBAL_OP_DPU_RDMA, GLOBAL_OP_NBUF_WRB, GLOBAL_OP_PPU_RDMA, IRQ_MASK_DPU, IRQ_MASK_PPU,
    PC_INT_CLEAR_ALL, REG_GLOBAL_OP_EN, REG_PC_BASE_ADDR, REG_PC_REG_AMOUNTS, TARGET_GLOBAL,
    TARGET_PC, TARGET_PC_SYNC,
};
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
) -> Result<()> {
    if !matches!(target.soc, SocKind::Rv1126b | SocKind::Rk3576) {
        bail!(
            "Pure Rust backend currently targets RKNPU F2/F3 (rv1126b, rk3576); got {}",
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
                let byte_size = dims[3].div_ceil(FEATURE_ATOMIC_SIZE)
                    * dims[1]
                    * dims[2]
                    * FEATURE_ATOMIC_SIZE;
                Some(RknnIoFfi {
                    dims,
                    scale,
                    zero_point: zp,
                    is_signed: i32::from(s.dtype.is_signed()),
                    is_input: 0,
                    is_tight_rgb: 0,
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
            };
            let mut en_mask: u32 = match &cur_op.kind {
                ScheduledOpKind::MaxPool(_)
                | ScheduledOpKind::SpatialCrop2D(_)
                | ScheduledOpKind::SpatialScatter2D(_) => GLOBAL_OP_PPU_RDMA,
                ScheduledOpKind::Conv(c) if c.wrb_out.is_some() => {
                    GLOBAL_OP_CONV_ALL | GLOBAL_OP_NBUF_WRB
                }
                ScheduledOpKind::Conv(_) => GLOBAL_OP_CONV_ALL,
                _ => GLOBAL_OP_DPU_RDMA,
            };
            let mut imask: u32 = if matches!(
                cur_op.kind,
                ScheduledOpKind::MaxPool(_)
                    | ScheduledOpKind::SpatialCrop2D(_)
                    | ScheduledOpKind::SpatialScatter2D(_)
            ) {
                IRQ_MASK_PPU
            } else {
                IRQ_MASK_DPU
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
            if let Some((mp_i, mp_k)) = coissue {
                let mp_op = &prog.ops[mp_i];
                let mp_task = &mp_op.tasks[mp_k];
                let mp_addrs = RegCmdAddrs {
                    input_addr: prog.tensor_addr(mp_op.io.input_index),
                    input_b_addr: 0,
                    output_addr: prog.tensor_addr(mp_op.io.output_index),
                    weight_addr: 0,
                    bias_addr: 0,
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
                let pop_open = |v: &mut Vec<u64>| {
                    if let Some(&last) = v.last() {
                        let tgt = ((last >> 48) & 0xffff) as u32;
                        let reg = (last & 0xffff) as u32;
                        if tgt == TARGET_GLOBAL && reg == REG_GLOBAL_OP_EN {
                            v.pop();
                        }
                    }
                };
                pop_open(&mut regs);
                regs.append(&mut mp_regs);
                en_mask |= GLOBAL_OP_PPU_RDMA;
                imask |= IRQ_MASK_PPU;
            }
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
                let etgt = ((regs[e] >> 48) & 0xffff) as u32;
                let ereg = (regs[e] & 0xffff) as u32;
                let is_open = etgt == TARGET_GLOBAL && ereg == REG_GLOBAL_OP_EN;
                if !is_open {
                    continue;
                }
                assert!(
                    e + 3 < packed,
                    "task {g} regcmd buffer too small for PC chaining (e={e}, packed={packed})"
                );
                regs[e] = ((TARGET_PC as u64) << 48) | ((next_addr as u64) << 16) | (REG_PC_BASE_ADDR as u64);
                regs[e + 1] = ((TARGET_PC as u64) << 48) | ((next_amt as u64) << 16) | (REG_PC_REG_AMOUNTS as u64);
                regs[e + 2] = (TARGET_PC_SYNC as u64) << 48;
                regs[e + 3] = ((TARGET_GLOBAL as u64) << 48) | ((en_mask as u64) << 16) | (REG_GLOBAL_OP_EN as u64);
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
            td[16..20].copy_from_slice(&PC_INT_CLEAR_ALL.to_le_bytes());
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
        let byte_size = if is_tight_rgb {
            dims[1] * dims[2] * 3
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

    write_rknn_v1004(
        out_rknn,
        &tasks_buf,
        total_tasks as u32,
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
