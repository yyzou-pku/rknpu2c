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

        // Per-branch zero-copy Concat buffer aliasing: any branch whose (scale, zp) matches
        // Concat's output writes directly into its channel slice inside Concat's output buffer.
        for idx in 0..prog.ops.len() {
            let out_idx = prog.ops[idx].io.output_index;
            if prog.tensor_offsets[out_idx] != 0 {
                continue;
            }
            let (out_scale, out_zp, oh, ow) = (
                prog.ops[idx].io.output_scale,
                prog.ops[idx].io.output_zp,
                prog.ops[idx].io.output_height,
                prog.ops[idx].io.output_width,
            );
            let branch_ok: Vec<bool> = if let ScheduledOpKind::Concat(c) = &prog.ops[idx].kind {
                (0..c.inputs.len())
                    .map(|k| {
                        let in_idx = c.inputs[k];
                        let same_q =
                            (c.scales[k] - out_scale).abs() <= 1e-6 && c.zps[k] == out_zp;
                        let is_graph_io = prog.eng.inputs.iter().any(|s| s.0 == in_idx)
                            || prog.eng.outputs.iter().any(|s| s.0 == in_idx);
                        let prod_ok = prog.find_producer(in_idx).is_some_and(|pi| {
                            pi < idx && !matches!(prog.ops[pi].kind, ScheduledOpKind::Concat(_))
                        });
                        same_q
                            && !is_graph_io
                            && prod_ok
                            && prog.tensor_offsets[in_idx] == 0
                            && !c.inputs[..k].contains(&in_idx)
                    })
                    .collect()
            } else {
                continue;
            };
            if !branch_ok.iter().any(|&ok| ok) {
                continue;
            }
            let out_buf = prog.tensor_buf[out_idx];
            if let ScheduledOpKind::Concat(c) = &mut prog.ops[idx].kind {
                let mut ch_off = 0u32;
                for k in 0..c.inputs.len() {
                    if branch_ok[k] {
                        let in_idx = c.inputs[k];
                        prog.tensor_buf[in_idx] = out_buf;
                        prog.tensor_offsets[in_idx] = ch_off * oh * ow;
                        c.branch_aliased[k] = true;
                    }
                    ch_off += align_up(c.channels[k] as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
                }
                c.aliased = c.branch_aliased.iter().all(|&a| a);
            }
        }

        // Zero-copy 16-aligned channel-slice aliasing: self-Max copies emitted by `Split` /
        // head-aligned QKV slicing (`Max(x, x, ch_off=16*k)`) directly alias a 64-byte-aligned
        // surface slice of the input buffer (0 hardware tasks).
        for idx in 0..prog.ops.len() {
            let (in_idx, out_idx, in_sc, in_zp, out_sc, out_zp, in_dt, out_dt, oh, ow, ch_off) = {
                let op = &prog.ops[idx];
                let ScheduledOpKind::Elementwise(ew) = &op.kind else {
                    continue;
                };
                if ew.op != crate::ir::engine::EwOpKind::Max
                    || ew.input_b_is_const
                    || ew.input_b_index != op.io.input_index
                    || ew.a_ch_offset != ew.b_ch_offset
                    || ew.a_ch_offset % FEATURE_ATOMIC_SIZE as u32 != 0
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
            let same_q = (in_sc - out_sc).abs() <= 1e-6 && in_zp == out_zp;
            let byte_off = ch_off * oh * ow;
            if !is_graph_out
                && same_q
                && in_dt == DType::Int8
                && out_dt == DType::Int8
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
        Ok(())
    }
}
