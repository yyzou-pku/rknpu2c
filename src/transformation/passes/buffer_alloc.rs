//! Mid-end pass: scratch buffer sizing and zero-copy Concat buffer aliasing.

use crate::backend::coefs::align_up;
use crate::backend::task_split::FEATURE_ATOMIC_SIZE;
use crate::ir::schedule::{
    calc_raw_output_size, is_tight_rgb_conv, ScheduledOpKind, ScheduledProgram, ScratchBuf,
};
use crate::transformation::passes::SchedulePass;
use crate::target::TargetSpec;
use anyhow::Result;

pub struct BufferAliasPass;

impl SchedulePass for BufferAliasPass {
    fn name(&self) -> &'static str {
        "BufferAlias"
    }

    fn run(&self, prog: &mut ScheduledProgram<'_>, _target: &TargetSpec) -> Result<()> {
        let mut create_tensor = |idx: usize, size: usize| {
            if prog.tensor_buf[idx].is_none() {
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
                        let c1 =
                            (c.channels[k] as usize).div_ceil(FEATURE_ATOMIC_SIZE as usize) * 2;
                        let sz = (op.io.input_width as usize)
                            * (op.io.input_height as usize)
                            * c1
                            * (FEATURE_ATOMIC_SIZE as usize);
                        create_tensor(c.inputs[k], sz);
                    }
                }
                ScheduledOpKind::SpatialConcat(sc) => {
                    let c1 = (op.io.output_channels as usize)
                        .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                        * 2;
                    for k in 0..sc.inputs.len() {
                        let sz = (sc.in_widths[k] as usize)
                            * (sc.in_heights[k] as usize)
                            * c1
                            * (FEATURE_ATOMIC_SIZE as usize);
                        create_tensor(sc.inputs[k], sz);
                    }
                }
                ScheduledOpKind::Elementwise(ew) => {
                    let c1 = (op.io.input_channels as usize)
                        .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                        * 2;
                    let input_size = (op.io.input_width as usize)
                        * (op.io.input_height as usize)
                        * c1
                        * (FEATURE_ATOMIC_SIZE as usize);
                    create_tensor(op.io.input_index, input_size);
                    if !ew.input_b_is_const {
                        let sb = &prog.eng.surfaces[ew.input_b_index];
                        let bc1 = (sb.dims_nhwc[3] as usize)
                            .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                            * 2;
                        let b_sz = (sb.dims_nhwc[2] as usize)
                            * (sb.dims_nhwc[1] as usize)
                            * bc1
                            * (FEATURE_ATOMIC_SIZE as usize);
                        create_tensor(ew.input_b_index, b_sz);
                    }
                }
                ScheduledOpKind::AtomTranspose(at) => {
                    for &in_idx in &at.inputs {
                        let s = &prog.eng.surfaces[in_idx];
                        let c1 = (s.dims_nhwc[3] as usize)
                            .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                            * 2;
                        let sz = (s.dims_nhwc[2] as usize)
                            * (s.dims_nhwc[1] as usize)
                            * c1
                            * (FEATURE_ATOMIC_SIZE as usize);
                        create_tensor(in_idx, sz);
                    }
                }
                ScheduledOpKind::SpatialScatter2D(sc) => {
                    for &in_idx in &sc.inputs {
                        let s = &prog.eng.surfaces[in_idx];
                        let c1 = (s.dims_nhwc[3] as usize)
                            .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                            * 2;
                        let sz = (s.dims_nhwc[2] as usize)
                            * (s.dims_nhwc[1] as usize)
                            * c1
                            * (FEATURE_ATOMIC_SIZE as usize);
                        create_tensor(in_idx, sz);
                    }
                }
                ScheduledOpKind::Conv(conv) => {
                    let input_size = if is_tight_rgb_conv(&op.io, conv) {
                        (op.io.input_width as usize) * (op.io.input_height as usize) * 3
                    } else {
                        let s = &prog.eng.surfaces[op.io.input_index];
                        let c1 = (s.dims_nhwc[3] as usize)
                            .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                            * 2;
                        (s.dims_nhwc[2] as usize)
                            * (s.dims_nhwc[1] as usize)
                            * c1
                            * (FEATURE_ATOMIC_SIZE as usize)
                    };
                    create_tensor(op.io.input_index, input_size);
                    if let Some((wt_idx, _)) = conv.dynamic_weight {
                        let sw = &prog.eng.surfaces[wt_idx];
                        let wc1 = (sw.dims_nhwc[3] as usize)
                            .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                            * 2;
                        let w_sz = (sw.dims_nhwc[2] as usize)
                            * (sw.dims_nhwc[1] as usize)
                            * wc1
                            * (FEATURE_ATOMIC_SIZE as usize);
                        create_tensor(wt_idx, w_sz);
                    }
                    if let Some((b_idx, _, _)) = conv.ew_add {
                        create_tensor(b_idx, calc_raw_output_size(&op.io));
                    }
                }
                _ => {
                    let c1 = (op.io.input_channels as usize)
                        .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                        * 2;
                    let input_size = (op.io.input_width as usize)
                        * (op.io.input_height as usize)
                        * c1
                        * (FEATURE_ATOMIC_SIZE as usize);
                    create_tensor(op.io.input_index, input_size);
                }
            }
        }

        // Output surfaces
        for op in &prog.ops {
            if matches!(op.kind, ScheduledOpKind::LutInit { .. }) {
                continue;
            }
            create_tensor(op.io.output_index, calc_raw_output_size(&op.io));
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
        Ok(())
    }
}
