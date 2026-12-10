//! Mid-end pass: scratch buffer sizing and zero-copy Concat buffer aliasing.

use crate::backend::coefs::align_up;
use crate::backend::task_split::FEATURE_ATOMIC_SIZE;
use crate::ir::schedule::{calc_raw_output_size, ScheduledOpKind, ScheduledProgram, ScratchBuf};
use crate::pass::SchedulePass;
use crate::target::TargetSpec;
use anyhow::Result;

pub struct BufferAliasPass;

fn fc_width(w: u32) -> u32 {
    if w == 224 { 232 } else { w }
}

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
                ScheduledOpKind::Conv(conv) => {
                    let input_size = if !conv.depthwise
                        && op.io.input_channels == 3
                        && conv.weights_width == 4
                        && conv.weights_height == 4
                        && conv.stride_x == 4
                        && conv.stride_y == 4
                        && (op.io.input_width % 16 == 0)
                        && (op.io.input_height % 4 == 0)
                    {
                        (op.io.input_width as usize) * (op.io.input_height as usize) * 3
                    } else if !conv.depthwise
                        && op.io.input_channels <= 4
                        && conv.weights_width == 3
                        && conv.weights_height == 3
                        && conv.stride_x == 2
                        && conv.stride_y == 2
                        && op.io.input_width == 224
                        && op.io.input_height == 224
                    {
                        (fc_width(op.io.input_width) as usize)
                            * (op.io.input_height as usize)
                            * (op.io.input_channels as usize)
                    } else {
                        let c1 = (op.io.input_channels as usize)
                            .div_ceil(FEATURE_ATOMIC_SIZE as usize)
                            * 2;
                        (op.io.input_width as usize)
                            * (op.io.input_height as usize)
                            * c1
                            * (FEATURE_ATOMIC_SIZE as usize)
                    };
                    create_tensor(op.io.input_index, input_size);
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

        // Zero-copy Concat buffer aliasing
        for idx in 0..prog.ops.len() {
            let can_alias = if let ScheduledOpKind::Concat(c) = &prog.ops[idx].kind {
                let mut ok = true;
                for k in 0..c.inputs.len() {
                    let in_idx = c.inputs[k];
                    let same_q = (c.scales[k] - prog.ops[idx].io.output_scale).abs() <= 1e-6
                        && c.zps[k] == prog.ops[idx].io.output_zp;
                    if !same_q
                        || prog.find_producer(in_idx).is_none()
                        || prog.tensor_offsets[in_idx] != 0
                        || c.inputs[..k].contains(&in_idx)
                    {
                        ok = false;
                        break;
                    }
                }
                ok
            } else {
                false
            };
            if !can_alias {
                continue;
            }
            let out_buf = prog.tensor_buf[prog.ops[idx].io.output_index];
            let oh = prog.ops[idx].io.output_height;
            let ow = prog.ops[idx].io.output_width;
            if let ScheduledOpKind::Concat(c) = &mut prog.ops[idx].kind {
                let mut ch_off = 0u32;
                for k in 0..c.inputs.len() {
                    let in_idx = c.inputs[k];
                    prog.tensor_buf[in_idx] = out_buf;
                    prog.tensor_offsets[in_idx] = ch_off * oh * ow;
                    ch_off += align_up(c.channels[k] as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
                }
                c.aliased = true;
            }
        }
        Ok(())
    }
}
