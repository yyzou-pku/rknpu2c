// SPDX-License-Identifier: AGPL-3.0-only
//! Zero-instrumentation profiling metadata (`*.profile.json`) sidecar generator.
//!
//! Emits per-operator task ranges, MACs, theoretical memory traffic, and dtype
//! metadata alongside an unmodified `.rknn` binary so `npu-verify --profile`
//! (via hardware `PC_TASK_STATUS` + AXI bandwidth counters) and
//! `tools/profile_analyze.py` can perform exact operator-level Roofline analysis
//! with zero RegCmd perturbation.

use crate::ir::graph::{ActKind, DType};
use crate::ir::schedule::{ScheduledOpKind, ScheduledProgram};
use anyhow::Result;
use std::fmt::Write as _;
use std::path::Path;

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

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

struct OpSpanMeta {
    schedule_idx: usize,
    span_idx: usize,
    task_start: usize,
    task_end: usize,
    task_count: usize,
    op_idx: u32,
    op_type: String,
    op_name: String,
    dtype: &'static str,
    is_depthwise: bool,
    out_pixels: u64,
    out_channels: u64,
    macs: u64,
    weight_bytes: u64,
    act_bytes: u64,
}

fn op_cost(op: &crate::ir::schedule::ScheduledOp) -> (u64, u64, u64, &'static str, bool, u64, u64) {
    let is_fp16 = op.io.input_dtype == DType::Fp16 || op.io.output_dtype == DType::Fp16;
    let dtype = if is_fp16 { "fp16" } else { "int8" };
    let oh = op.io.output_height as u64;
    let ow = op.io.output_width as u64;
    let oc = op.io.output_channels as u64;
    let (macs, is_dw) = match &op.kind {
        ScheduledOpKind::Conv(c) => {
            let ic_per_grp = if c.depthwise {
                1u64
            } else {
                op.io.input_channels as u64
            };
            (
                2 * oh
                    * ow
                    * oc
                    * ic_per_grp
                    * c.weights_height as u64
                    * c.weights_width as u64,
                c.depthwise,
            )
        }
        _ => (0, false),
    };
    let weight_bytes = op
        .packed
        .weights
        .as_ref()
        .map(|w| w.len() as u64)
        .unwrap_or(0);
    let extra_rd_elems: u64 = match &op.kind {
        ScheduledOpKind::Conv(c) if c.ew_add.is_some() => oh * ow * oc,
        ScheduledOpKind::Elementwise(ew) if !ew.input_b_is_const => {
            op.io.input_height as u64 * op.io.input_width as u64 * op.io.input_channels as u64
        }
        _ => 0,
    };
    let elem_bytes = if op.io.output_dtype == DType::Fp16 { 2 } else { 1 };
    let act_bytes = (op.io.input_height as u64
        * op.io.input_width as u64
        * op.io.input_channels as u64
        + extra_rd_elems
        + oh * ow * oc)
        * elem_bytes;
    (macs, weight_bytes, act_bytes, dtype, is_dw, oh * ow, oc)
}

/// Serialize zero-instrumentation per-operator profiling metadata (`*.profile.json`)
/// directly from `ScheduledProgram` without modifying a single byte of the `.rknn`.
pub fn write_schedule_profile_json(
    prog: &ScheduledProgram<'_>,
    out_rknn: &Path,
    meta_path: &Path,
    fp16_io: bool,
) -> Result<()> {
    write_schedule_profile_json_for_target(
        prog,
        out_rknn,
        meta_path,
        fp16_io,
        &crate::target::TargetSpec::rv1126b(),
    )
}

pub(crate) fn write_schedule_profile_json_for_target(
    prog: &ScheduledProgram<'_>,
    out_rknn: &Path,
    meta_path: &Path,
    fp16_io: bool,
    target: &crate::target::TargetSpec,
) -> Result<()> {
    let num_ops = prog.ops.len();
    let total_tasks = prog.task_packed.len();
    let mut spans: Vec<OpSpanMeta> = Vec::new();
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

        let task_count = if strip_partner.is_some() {
            op.tasks.len() * 2
        } else {
            op.tasks.len()
        };
        let task_start = g;
        let task_end = g + task_count - 1;
        g += task_count;

        let (mut macs, mut wt, mut act, dtype, is_dw, out_px, out_ch) = op_cost(op);
        if let Some(j) = strip_partner {
            let (m2, w2, a2, _, _, _, _) = op_cost(&prog.ops[j]);
            macs += m2;
            wt += w2;
            act += a2;
        }
        if let Some(mp_i) = ppu_partner {
            let (m2, w2, a2, _, _, _, _) = op_cost(&prog.ops[mp_i]);
            macs += m2;
            wt += w2;
            act += a2;
        }

        spans.push(OpSpanMeta {
            schedule_idx: op_i,
            span_idx: spans.len(),
            task_start,
            task_end,
            task_count,
            op_idx: emitted_op_idx,
            op_type,
            op_name,
            dtype,
            is_depthwise: is_dw,
            out_pixels: out_px,
            out_channels: out_ch,
            macs,
            weight_bytes: wt,
            act_bytes: act,
        });

        emitted_op_idx += 1;
        op_i = if let Some(mp_i) = ppu_partner {
            mp_i + 1
        } else if strip_partner.is_some() {
            op_i + 2
        } else {
            op_i + 1
        };
    }

    let model_name = out_rknn
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.rknn")
        .to_string();

    let mut s = String::with_capacity(spans.len() * 256 + 512);
    writeln!(s, "{{").unwrap();
    writeln!(s, "  \"schema_version\": 2,").unwrap();
    writeln!(s, "  \"mode\": \"pc_status\",").unwrap();
    writeln!(s, "  \"model\": {},", json_escape(&model_name)).unwrap();
    writeln!(s, "  \"total_tasks\": {},", total_tasks).unwrap();
    crate::backend::performance::write_profile(&mut s, prog, fp16_io, target);
    writeln!(s, "  \"spans\": [").unwrap();
    for (si, sp) in spans.iter().enumerate() {
        writeln!(s, "    {{").unwrap();
        writeln!(s, "      \"span_idx\": {},", sp.span_idx).unwrap();
        writeln!(s, "      \"task_start\": {},", sp.task_start).unwrap();
        writeln!(s, "      \"task_end\": {},", sp.task_end).unwrap();
        writeln!(s, "      \"task_count\": {},", sp.task_count).unwrap();
        writeln!(s, "      \"dtype\": {},", json_escape(sp.dtype)).unwrap();
        writeln!(s, "      \"is_depthwise\": {},", sp.is_depthwise).unwrap();
        // Geometry belongs to the leading scheduled op of a composite span.
        let op = &prog.ops[sp.schedule_idx];
        let io = &op.io;
        writeln!(
            s,
            "      \"input_chw\": [{}, {}, {}],",
            io.input_channels, io.input_height, io.input_width
        )
        .unwrap();
        match &op.kind {
            ScheduledOpKind::Conv(c) => {
                writeln!(
                    s,
                    "      \"kernel\": [{}, {}],",
                    c.weights_height, c.weights_width
                )
                .unwrap();
                writeln!(s, "      \"stride\": [{}, {}],", c.stride_y, c.stride_x).unwrap();
                writeln!(
                    s,
                    "      \"static_uncompressed_weights\": {},",
                    c.dynamic_weight.is_none() && op.packed.dcomp.is_none()
                )
                .unwrap();
                writeln!(s, "      \"pads\": {:?},", c.pads).unwrap();
                writeln!(
                    s,
                    "      \"uses_wrb\": {},",
                    c.wrb_in.is_some() || c.wrb_out.is_some()
                )
                .unwrap();
            }
            ScheduledOpKind::MaxPool(p) => {
                writeln!(s, "      \"kernel\": [{}, {}],", p.kh, p.kw).unwrap();
                writeln!(s, "      \"stride\": [{}, {}],", p.stride_y, p.stride_x).unwrap();
                writeln!(
                    s,
                    "      \"pads\": [{}, {}, {}, {}],",
                    p.pad_top, p.pad_left, p.pad_bottom, p.pad_right
                )
                .unwrap();
            }
            ScheduledOpKind::Elementwise(e) => {
                writeln!(
                    s,
                    "      \"same_input\": {},",
                    !e.input_b_is_const && e.input_b_index == io.input_index
                )
                .unwrap();
            }
            _ => {}
        }
        writeln!(s, "      \"out_pixels\": {},", sp.out_pixels).unwrap();
        writeln!(s, "      \"out_channels\": {},", sp.out_channels).unwrap();
        writeln!(s, "      \"macs\": {},", sp.macs).unwrap();
        writeln!(s, "      \"weight_bytes\": {},", sp.weight_bytes).unwrap();
        writeln!(s, "      \"act_bytes\": {},", sp.act_bytes).unwrap();
        writeln!(
            s,
            "      \"ops\": [{{\"op_idx\": {}, \"op_type\": {}, \"name\": {}, \"tasks\": {}, \"macs\": {}, \"weight_bytes\": {}, \"act_bytes\": {}}}]",
            sp.op_idx,
            json_escape(&sp.op_type),
            json_escape(&sp.op_name),
            sp.task_count,
            sp.macs,
            sp.weight_bytes,
            sp.act_bytes
        )
        .unwrap();
        if si + 1 < spans.len() {
            writeln!(s, "    }},").unwrap();
        } else {
            writeln!(s, "    }}").unwrap();
        }
    }
    writeln!(s, "  ]").unwrap();
    writeln!(s, "}}").unwrap();
    std::fs::write(meta_path, s)?;
    eprintln!(
        "[profile:meta] wrote {} operator spans ({} tasks, zero instrumentation) -> {}",
        spans.len(),
        total_tasks,
        meta_path.display()
    );
    Ok(())
}
