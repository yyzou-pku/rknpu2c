// SPDX-License-Identifier: AGPL-3.0-only
//! Mid-end pass: scratch buffer sizing and zero-copy Concat buffer aliasing.

use crate::backend::coefs::align_up;
use crate::backend::task_split::FEATURE_ATOMIC_SIZE;
use crate::ir::graph::DType;
use crate::ir::schedule::{
    calc_raw_output_size, is_tight_rgb_conv, ScheduledOpKind, ScheduledProgram, ScratchBuf,
};
use crate::transformation::passes::SchedulePass;
use crate::target::TargetSpec;
use anyhow::Result;

#[inline]
fn nc1hwc2_bytes(h: u32, w: u32, c: u32, dtype: DType) -> usize {
    // RV1126B FP16 I8->FP16 / 2-surface FP16 WDMA writes in pairs of 8-ch surfaces
    // (16 channels = 2 FP16 surfaces per INT8 surface), so pad odd FP16 c1 to even
    // to prevent 1-surface scratch buffer overflows into adjacent live tensors.
    let c1 = if dtype == DType::Fp16 {
        align_up((c as usize).div_ceil(8), 2)
    } else {
        (c as usize).div_ceil(FEATURE_ATOMIC_SIZE as usize)
    };
    (w as usize) * (h as usize) * c1 * (FEATURE_ATOMIC_SIZE as usize)
}

pub struct BufferAliasPass {
    pub fp16_io: bool,
}

impl SchedulePass for BufferAliasPass {
    fn name(&self) -> &'static str {
        "BufferAlias"
    }

    fn run(&self, prog: &mut ScheduledProgram<'_>, _target: &TargetSpec) -> Result<()> {
        let mut create_tensor = |idx: usize, size: usize| {
            if let Some(id) = prog.tensor_buf[idx] {
                prog.scratch_bufs[id].size = prog.scratch_bufs[id].size.max(size);
            } else {
                let id = prog.scratch_bufs.len();
                prog.scratch_bufs.push(ScratchBuf { size, arena_off: None });
                prog.tensor_buf[idx] = Some(id);
            }
        };

        // Input surfaces
        for op in &prog.ops {
            match &op.kind {
                ScheduledOpKind::LutInit { .. } => continue,
                ScheduledOpKind::Concat(c) => {
                    for k in 0..c.inputs.len() {
                        let s = &prog.eng.surfaces[c.inputs[k]];
                        let sz = nc1hwc2_bytes(
                            op.io.input_height,
                            op.io.input_width,
                            c.channels[k],
                            s.dtype,
                        );
                        create_tensor(c.inputs[k], sz);
                    }
                }
                ScheduledOpKind::SpatialConcat(sc) => {
                    for k in 0..sc.inputs.len() {
                        let s = &prog.eng.surfaces[sc.inputs[k]];
                        let sz = nc1hwc2_bytes(
                            sc.in_heights[k],
                            sc.in_widths[k],
                            op.io.output_channels,
                            s.dtype,
                        );
                        create_tensor(sc.inputs[k], sz);
                    }
                }
                ScheduledOpKind::Elementwise(ew) => {
                    let input_size = nc1hwc2_bytes(
                        op.io.input_height,
                        op.io.input_width,
                        op.io.input_channels,
                        op.io.input_dtype,
                    );
                    create_tensor(op.io.input_index, input_size);
                    if !ew.input_b_is_const {
                        let sb = &prog.eng.surfaces[ew.input_b_index];
                        let b_sz = nc1hwc2_bytes(
                            sb.dims_nhwc[1],
                            sb.dims_nhwc[2],
                            sb.dims_nhwc[3],
                            sb.dtype,
                        );
                        create_tensor(ew.input_b_index, b_sz);
                    }
                }
                ScheduledOpKind::AtomTranspose(at) => {
                    for &in_idx in &at.inputs {
                        let s = &prog.eng.surfaces[in_idx];
                        let sz = nc1hwc2_bytes(
                            s.dims_nhwc[1],
                            s.dims_nhwc[2],
                            s.dims_nhwc[3],
                            s.dtype,
                        );
                        create_tensor(in_idx, sz);
                    }
                }
                ScheduledOpKind::SpatialScatter2D(sc) => {
                    for &in_idx in &sc.inputs {
                        let s = &prog.eng.surfaces[in_idx];
                        let sz = nc1hwc2_bytes(
                            s.dims_nhwc[1],
                            s.dims_nhwc[2],
                            s.dims_nhwc[3],
                            s.dtype,
                        );
                        create_tensor(in_idx, sz);
                    }
                }
                ScheduledOpKind::Conv(conv) => {
                    let input_size = if is_tight_rgb_conv(&op.io, conv) {
                        (op.io.input_width as usize) * (op.io.input_height as usize) * 3
                    } else {
                        let s = &prog.eng.surfaces[op.io.input_index];
                        nc1hwc2_bytes(
                            s.dims_nhwc[1],
                            s.dims_nhwc[2],
                            s.dims_nhwc[3],
                            s.dtype,
                        )
                    };
                    create_tensor(op.io.input_index, input_size);
                    if let Some((wt_idx, _)) = conv.dynamic_weight {
                        let sw = &prog.eng.surfaces[wt_idx];
                        let w_sz = nc1hwc2_bytes(
                            sw.dims_nhwc[1],
                            sw.dims_nhwc[2],
                            sw.dims_nhwc[3],
                            sw.dtype,
                        );
                        create_tensor(wt_idx, w_sz);
                    }
                    if let Some((b_idx, _, _)) = conv.ew_add {
                        create_tensor(b_idx, calc_raw_output_size(&op.io));
                    }
                }
                _ => {
                    let input_size = nc1hwc2_bytes(
                        op.io.input_height,
                        op.io.input_width,
                        op.io.input_channels,
                        op.io.input_dtype,
                    );
                    create_tensor(op.io.input_index, input_size);
                }
            }
        }

        // Output surfaces
        for op in &prog.ops {
            if matches!(op.kind, ScheduledOpKind::LutInit { .. }) {
                continue;
            }
            let is_graph_out = prog.eng.outputs.iter().any(|s| s.0 == op.io.output_index);
            let out_sz = if self.fp16_io && is_graph_out {
                nc1hwc2_bytes(
                    op.io.output_height,
                    op.io.output_width,
                    op.io.output_channels,
                    DType::Fp16,
                )
            } else if let ScheduledOpKind::Concat(c) = &op.kind {
                // Each Concat branch writes at a 16-ch aligned `ch_off` stride, so when
                // branches have non-16-aligned channels (e.g. 51+51+51 -> 64+64+64=192 > 160),
                // the total physical footprint is sum(align_up(ch_k, 16)), not align_up(sum(ch_k), 16).
                let total_ch_aligned: u32 = c
                    .channels
                    .iter()
                    .map(|&ch| align_up(ch as usize, FEATURE_ATOMIC_SIZE as usize) as u32)
                    .sum();
                nc1hwc2_bytes(
                    op.io.output_height,
                    op.io.output_width,
                    total_ch_aligned.max(op.io.output_channels),
                    op.io.output_dtype,
                )
            } else {
                calc_raw_output_size(&op.io)
            };
            create_tensor(op.io.output_index, out_sz);
        }

        // 1. Zero-copy 16-aligned channel-slice aliasing FIRST: self-Max copies emitted by
        // `Split` / head-aligned QKV slicing (`Max(x, x, ch_off=16*k)`) directly alias a
        // 64-byte-aligned surface slice of the input buffer (0 hardware tasks).
        // Running this before Concat aliasing lets C2f/C3k2 `cv1 -> Split -> Concat(s0, s1, ...)`
        // recognize `[s0, s1]` as a contiguous span of `cv1` and redirect `cv1` directly into
        // `Concat`'s output buffer with zero copies.
        for idx in 0..prog.ops.len() {
            let (in_idx, out_idx, in_sc, in_zp, out_sc, out_zp, in_dt, out_dt, oh, ow, ch_off) = {
                let op = &prog.ops[idx];
                let ScheduledOpKind::Elementwise(ew) = &op.kind else {
                    continue;
                };
                let is_fp16 = op.io.input_dtype == DType::Fp16 && op.io.output_dtype == DType::Fp16;
                let atom_ch = if is_fp16 { 8u32 } else { FEATURE_ATOMIC_SIZE as u32 };
                if ew.op != crate::ir::engine::EwOpKind::Max
                    || ew.input_b_is_const
                    || ew.input_b_index != op.io.input_index
                    || ew.a_ch_offset != ew.b_ch_offset
                    || ew.a_ch_offset % atom_ch != 0
                {
                    continue;
                }
                (
                    op.io.input_index,
                    op.io.output_index,
                    op.io.input_scale,
                    op.io.input_zp,
                    op.io.output_scale,
                    op.io.output_zp,
                    op.io.input_dtype,
                    op.io.output_dtype,
                    op.io.output_height,
                    op.io.output_width,
                    ew.a_ch_offset,
                )
            };
            let is_graph_out = prog.eng.outputs.iter().any(|s| s.0 == out_idx);
            let is_fp16 = in_dt == DType::Fp16 && out_dt == DType::Fp16;
            let is_i8 = in_dt == DType::Int8 && out_dt == DType::Int8;
            let same_q = is_fp16 || ((in_sc - out_sc).abs() <= 1e-6 && in_zp == out_zp);
            let elem_bytes = if is_fp16 { 2u32 } else { 1u32 };
            let byte_off = ch_off * elem_bytes * oh * ow;
            if !is_graph_out
                && same_q
                && (is_i8 || is_fp16)
                && prog.tensor_offsets[out_idx] == 0
                && prog.tensor_buf[in_idx].is_some()
                && byte_off % 64 == 0
            {
                prog.tensor_buf[out_idx] = prog.tensor_buf[in_idx];
                prog.tensor_offsets[out_idx] = prog.tensor_offsets[in_idx] + byte_off;
                if let ScheduledOpKind::Elementwise(ew) = &mut prog.ops[idx].kind {
                    ew.aliased = true;
                }
            }
        }

        // 2. Per-branch zero-copy Concat buffer aliasing (including contiguous Split runs):
        // any branch (or contiguous Split run covering an entire producer buffer) whose
        // (scale, zp) matches Concat's output writes directly into its channel slice inside
        // Concat's output buffer.
        let mut redirected_bufs = std::collections::HashSet::<usize>::new();
        let mut concat_target_bufs = std::collections::HashSet::<usize>::new();
        for idx in 0..prog.ops.len() {
            let out_idx = prog.ops[idx].io.output_index;
            let out_dt = prog.ops[idx].io.output_dtype;
            if prog.tensor_offsets[out_idx] != 0 || !matches!(out_dt, DType::Int8 | DType::Fp16) {
                continue;
            }
            let is_fp16 = out_dt == DType::Fp16;
            let atom_ch = if is_fp16 { 8usize } else { FEATURE_ATOMIC_SIZE as usize };
            let elem_bytes = if is_fp16 { 2u32 } else { 1u32 };
            let Some(out_buf) = prog.tensor_buf[out_idx] else {
                continue;
            };
            let (out_scale, out_zp, oh, ow) = (
                prog.ops[idx].io.output_scale,
                prog.ops[idx].io.output_zp,
                prog.ops[idx].io.output_height,
                prog.ops[idx].io.output_width,
            );
            let (inputs, channels, scales, zps) = match &prog.ops[idx].kind {
                ScheduledOpKind::Concat(c) => (
                    c.inputs.clone(),
                    c.channels.clone(),
                    c.scales.clone(),
                    c.zps.clone(),
                ),
                _ => continue,
            };
            let hw = oh * ow;
            let mut ch_offs = Vec::with_capacity(inputs.len());
            let mut acc_ch = 0u32;
            for &ch in &channels {
                ch_offs.push(acc_ch);
                acc_ch += align_up(ch as usize, atom_ch) as u32;
            }

            let mut aliased_flags = vec![false; inputs.len()];
            let mut k = 0usize;
            while k < inputs.len() {
                let in_idx = inputs[k];
                let Some(src_buf) = prog.tensor_buf[in_idx] else {
                    k += 1;
                    continue;
                };
                let is_graph_io_buf = prog
                    .eng
                    .inputs
                    .iter()
                    .chain(prog.eng.outputs.iter())
                    .any(|s| prog.tensor_buf[s.0] == Some(src_buf));
                let buf_has_valid_producer = (0..idx).any(|pi| {
                    let po = prog.ops[pi].io.output_index;
                    prog.tensor_buf[po] == Some(src_buf)
                        && prog.tensor_offsets[po] == 0
                        && !prog.ops[pi].is_concat_aliased()
                        && !matches!(
                            prog.ops[pi].kind,
                            ScheduledOpKind::Concat(_) | ScheduledOpKind::LutInit { .. }
                        )
                });
                if src_buf == out_buf
                    || redirected_bufs.contains(&src_buf)
                    || concat_target_bufs.contains(&src_buf)
                    || is_graph_io_buf
                    || !buf_has_valid_producer
                    || prog.eng.surfaces[in_idx].dtype != out_dt
                {
                    k += 1;
                    continue;
                }
                let dst_byte_off = ch_offs[k] * elem_bytes * hw;
                if dst_byte_off % 64 != 0 {
                    k += 1;
                    continue;
                }

                // Check for a contiguous Split run starting at `k` covering all of `src_buf`
                // (e.g. `cv1 -> Split -> [s0, s1]` feeding `Concat(s0, s1, ...)`).
                let mut run_end = k;
                let mut exp_off = 0u32;
                let mut run_ok = true;
                while run_end < inputs.len() {
                    let r_idx = inputs[run_end];
                    if prog.tensor_buf[r_idx] != Some(src_buf) {
                        break;
                    }
                    let same_q = is_fp16
                        || ((scales[run_end] - out_scale).abs() <= 1e-6 && zps[run_end] == out_zp);
                    if !same_q || prog.tensor_offsets[r_idx] != exp_off {
                        run_ok = false;
                        break;
                    }
                    let ch_al = align_up(channels[run_end] as usize, atom_ch) as u32;
                    exp_off += ch_al * elem_bytes * hw;
                    run_end += 1;
                }
                let src_used_later = inputs[run_end..]
                    .iter()
                    .any(|&later| prog.tensor_buf[later] == Some(src_buf));
                if run_ok
                    && run_end > k
                    && !src_used_later
                    && (exp_off as usize) == prog.scratch_bufs[src_buf].size
                {
                    // Redirect `src_buf` (the producer and all its Split aliases) into `out_buf`.
                    for t in 0..prog.tensor_buf.len() {
                        if prog.tensor_buf[t] == Some(src_buf) {
                            prog.tensor_buf[t] = Some(out_buf);
                            prog.tensor_offsets[t] += dst_byte_off;
                        }
                    }
                    redirected_bufs.insert(src_buf);
                    for flag in &mut aliased_flags[k..run_end] {
                        *flag = true;
                    }
                    k = run_end;
                    continue;
                }
                k += 1;
            }

            if aliased_flags.iter().any(|&a| a) {
                concat_target_bufs.insert(out_buf);
                if let ScheduledOpKind::Concat(c) = &mut prog.ops[idx].kind {
                    c.branch_aliased = aliased_flags;
                    c.aliased = c.branch_aliased.iter().all(|&a| a);
                }
            }
        }
        Ok(())
    }
}
