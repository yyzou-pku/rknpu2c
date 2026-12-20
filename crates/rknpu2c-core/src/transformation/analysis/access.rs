// SPDX-License-Identifier: AGPL-3.0-only
//! Shared surface access analysis for scheduling, placement and verification.
use crate::ir::schedule::{ScheduledOp, ScheduledOpKind, ScheduledProgram};
/// Include auxiliary DMA operands, even when they are absent from TensorIoMeta.
pub(crate) fn reads(op: &ScheduledOp) -> Vec<usize> {
    let a = op.io.input_index;
    match &op.kind {
        ScheduledOpKind::LutInit { .. } => vec![],
        ScheduledOpKind::Concat(c) => c.inputs.clone(),
        ScheduledOpKind::SpatialConcat(c) => c.inputs.clone(),
        ScheduledOpKind::AtomTranspose(c) => c.inputs.clone(),
        ScheduledOpKind::SpatialScatter2D(c) => c.inputs.clone(),
        ScheduledOpKind::Conv(c) => std::iter::once(a)
            .chain(c.dynamic_weight.map(|v| v.0))
            .chain(c.ew_add.map(|v| v.0))
            .collect(),
        ScheduledOpKind::Elementwise(e) if !e.input_b_is_const => vec![a, e.input_b_index],
        _ => vec![a],
    }
}

/// At selection time compare alias sets. After placement also compare actual
/// allocations, since the arena can recycle storage between unrelated views.
pub(crate) fn independent(prog: &ScheduledProgram<'_>, a: usize, b: usize) -> bool {
    let overlap = |x: usize, y: usize| {
        let (Some(i), Some(j)) = (prog.tensor_buf[x], prog.tensor_buf[y]) else {
            return true;
        };
        if i == j {
            return true;
        }
        let (u, v) = (&prog.scratch_bufs[i], &prog.scratch_bufs[j]);
        match (u.arena_off, v.arena_off) {
            (Some(p), Some(q)) => {
                u.size > 0
                    && v.size > 0
                    && u64::from(p) < u64::from(q) + v.size as u64
                    && u64::from(q) < u64::from(p) + u.size as u64
            }
            _ => false,
        }
    };
    let (x, y) = (&prog.ops[a], &prog.ops[b]);
    let (wx, wy) = (x.io.output_index, y.io.output_index);
    !overlap(wx, wy)
        && !reads(x).into_iter().any(|r| overlap(r, wy))
        && !reads(y).into_iter().any(|r| overlap(r, wx))
}
