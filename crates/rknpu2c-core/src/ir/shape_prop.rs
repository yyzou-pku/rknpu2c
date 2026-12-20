// SPDX-License-Identifier: AGPL-3.0-only
//! General NCHW shape propagation for dynamic-shape Graph IR specialization.

use anyhow::{bail, ensure, Context, Result};
use crate::ir::graph::{Graph, GraphOp, TensorRole};

/// Rewrite external input shapes and propagate tensor shapes through all live
/// nodes in topological order.
///
/// Constants retain their static shapes; non-constant intermediates and outputs
/// have their shapes recomputed from their producer ops.
pub fn rewrite_input_shapes(graph: &mut Graph, input_shapes: &[Vec<usize>]) -> Result<()> {
    ensure!(
        input_shapes.len() == graph.inputs.len(),
        "expected {} input shape(s), got {}",
        graph.inputs.len(),
        input_shapes.len()
    );
    let inputs = graph.inputs.clone();
    for (&tid, new_shape) in inputs.iter().zip(input_shapes) {
        let t = graph.tensor_mut(tid);
        ensure!(
            new_shape.len() == t.shape.len(),
            "input '{}' rank mismatch: expected {}, got {}",
            t.name,
            t.shape.len(),
            new_shape.len()
        );
        ensure!(
            new_shape.iter().all(|&d| d > 0),
            "input '{}' has zero dimension in {:?}",
            t.name,
            new_shape
        );
        t.shape = new_shape.clone();
    }

    let node_count = graph.nodes.len();
    for nid in 0..node_count {
        if graph.nodes[nid].dead {
            continue;
        }
        let op = graph.nodes[nid].op.clone();
        let node_name = graph.nodes[nid].name.clone();
        let in_shapes: Vec<Vec<usize>> = graph.nodes[nid]
            .inputs
            .iter()
            .map(|&tid| graph.tensor(tid).shape.clone())
            .collect();
        let out_ids = graph.nodes[nid].outputs.clone();

        let out_shapes = infer_op_shapes(&op, &node_name, &in_shapes, out_ids.len())
            .with_context(|| format!("shape propagation failed at node '{node_name}' ({})", op.op_name()))?;

        ensure!(
            out_shapes.len() == out_ids.len(),
            "node '{node_name}': inferred {} output shape(s), expected {}",
            out_shapes.len(),
            out_ids.len()
        );
        for (&oid, shape) in out_ids.iter().zip(out_shapes) {
            let t = graph.tensor_mut(oid);
            if t.role != TensorRole::Constant {
                t.shape = shape;
            }
        }
    }

    Ok(())
}

fn infer_op_shapes(
    op: &GraphOp,
    node_name: &str,
    ins: &[Vec<usize>],
    num_outs: usize,
) -> Result<Vec<Vec<usize>>> {
    match op {
        GraphOp::Conv {
            stride,
            pads,
            dilation,
            ..
        } => {
            ensure!(ins.len() >= 2 && ins[0].len() == 4 && ins[1].len() == 4, "Conv expects 4D NCHW input and OIHW weight");
            let [n, _ic, ih, iw] = [ins[0][0], ins[0][1], ins[0][2], ins[0][3]];
            let [oc, _wic, kh, kw] = [ins[1][0], ins[1][1], ins[1][2], ins[1][3]];
            let oh = conv_out_dim(ih, kh, pads[0], pads[2], stride[0], dilation[0])?;
            let ow = conv_out_dim(iw, kw, pads[1], pads[3], stride[1], dilation[1])?;
            Ok(vec![vec![n, oc, oh, ow]])
        }
        GraphOp::ConvTranspose {
            stride,
            pads,
            group,
            dilation,
            ..
        } => {
            ensure!(ins.len() >= 2 && ins[0].len() == 4 && ins[1].len() == 4, "ConvTranspose expects 4D input and weight");
            let [n, _ic, ih, iw] = [ins[0][0], ins[0][1], ins[0][2], ins[0][3]];
            let [_wic, oc_per_group, kh, kw] = [ins[1][0], ins[1][1], ins[1][2], ins[1][3]];
            let oc = oc_per_group * (*group as usize);
            let oh = conv_transpose_out_dim(ih, kh, pads[0], pads[2], stride[0], dilation[0])?;
            let ow = conv_transpose_out_dim(iw, kw, pads[1], pads[3], stride[1], dilation[1])?;
            Ok(vec![vec![n, oc, oh, ow]])
        }
        GraphOp::AvgPool {
            kernel,
            stride,
            pads,
        }
        | GraphOp::MaxPool {
            kernel,
            stride,
            pads,
        } => {
            ensure!(!ins.is_empty() && ins[0].len() == 4, "Pool expects 4D NCHW input");
            let [n, c, ih, iw] = [ins[0][0], ins[0][1], ins[0][2], ins[0][3]];
            let oh = conv_out_dim(ih, kernel[0] as usize, pads[0], pads[2], stride[0], 1)?;
            let ow = conv_out_dim(iw, kernel[1] as usize, pads[1], pads[3], stride[1], 1)?;
            Ok(vec![vec![n, c, oh, ow]])
        }
        GraphOp::GlobalAvgPool => {
            ensure!(!ins.is_empty() && ins[0].len() == 4, "GlobalAvgPool expects 4D NCHW input");
            Ok(vec![vec![ins[0][0], ins[0][1], 1, 1]])
        }
        GraphOp::ResizeNearest { scale_h, scale_w }
        | GraphOp::ResizeBilinear {
            scale_h, scale_w, ..
        } => {
            ensure!(!ins.is_empty() && ins[0].len() == 4, "Resize expects 4D NCHW input");
            Ok(vec![vec![
                ins[0][0],
                ins[0][1],
                ins[0][2] * (*scale_h as usize),
                ins[0][3] * (*scale_w as usize),
            ]])
        }
        GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Div | GraphOp::Max { .. } => {
            ensure!(ins.len() == 2, "binary elementwise op expects 2 inputs");
            Ok(vec![broadcast_shape(&ins[0], &ins[1])?])
        }
        GraphOp::Sigmoid
        | GraphOp::Relu
        | GraphOp::Gelu
        | GraphOp::QuickGelu
        | GraphOp::HardSwish
        | GraphOp::Tanh
        | GraphOp::Log
        | GraphOp::Sqrt
        | GraphOp::UnaryAct { .. }
        | GraphOp::HardSigmoid { .. }
        | GraphOp::Clip { .. }
        | GraphOp::LeakyRelu { .. }
        | GraphOp::Cast { .. }
        | GraphOp::DataConvert { .. }
        | GraphOp::Softmax { .. }
        | GraphOp::LayerNorm { .. }
        | GraphOp::L2Norm => {
            ensure!(!ins.is_empty(), "unary op expects at least 1 input");
            Ok(vec![ins[0].clone()])
        }
        GraphOp::Concat { axis } => {
            ensure!(!ins.is_empty(), "Concat expects at least 1 input");
            let rank = ins[0].len();
            let ax = norm_axis(*axis, rank)?;
            let mut out = ins[0].clone();
            for s in &ins[1..] {
                ensure!(s.len() == rank, "Concat input rank mismatch");
                for d in 0..rank {
                    if d == ax {
                        out[d] += s[d];
                    } else {
                        ensure!(
                            s[d] == out[d],
                            "Concat non-axis dim {d} mismatch: {} vs {}",
                            s[d],
                            out[d]
                        );
                    }
                }
            }
            Ok(vec![out])
        }
        GraphOp::Split { axis, splits } => {
            ensure!(!ins.is_empty(), "Split expects 1 input");
            let rank = ins[0].len();
            let ax = norm_axis(*axis, rank)?;
            ensure!(splits.len() == num_outs, "Split output count mismatch");
            let sum: usize = splits.iter().sum();
            ensure!(sum == ins[0][ax], "Split sizes sum {sum} != dim {}", ins[0][ax]);
            let mut outs = Vec::with_capacity(splits.len());
            for &sz in splits {
                let mut s = ins[0].clone();
                s[ax] = sz;
                outs.push(s);
            }
            Ok(outs)
        }
        GraphOp::Pad { pads } => {
            ensure!(!ins.is_empty(), "Pad expects 1 input");
            let rank = ins[0].len();
            ensure!(pads.len() == rank * 2, "Pad expects 2*rank pads");
            let mut out = ins[0].clone();
            for d in 0..rank {
                let new_d = out[d] as i64 + pads[d] + pads[d + rank];
                ensure!(new_d > 0, "Pad resulted in non-positive dim {new_d} at axis {d}");
                out[d] = new_d as usize;
            }
            Ok(vec![out])
        }
        GraphOp::Slice {
            starts,
            ends,
            axes,
            steps,
        } => {
            ensure!(!ins.is_empty(), "Slice expects 1 input");
            let mut out = ins[0].clone();
            let rank = out.len();
            for i in 0..axes.len() {
                let ax = norm_axis(axes[i] as i32, rank)?;
                let dim = out[ax] as i64;
                let step = *steps.get(i).unwrap_or(&1);
                ensure!(step > 0, "Slice step must be positive, got {step}");
                let mut st = starts[i];
                let mut en = ends[i];
                if st < 0 {
                    st += dim;
                }
                if en < 0 {
                    en += dim;
                }
                st = st.clamp(0, dim);
                en = en.clamp(0, dim);
                let len = if en > st { (en - st + step - 1) / step } else { 0 };
                ensure!(len > 0, "Slice produced empty dim at axis {ax}");
                out[ax] = len as usize;
            }
            Ok(vec![out])
        }
        GraphOp::ReduceSum { axis }
        | GraphOp::ReduceMean { axis }
        | GraphOp::ReduceMax { axis }
        | GraphOp::ReduceL2 { axis } => {
            ensure!(!ins.is_empty(), "Reduce expects 1 input");
            let ax = norm_axis(*axis, ins[0].len())?;
            let mut out = ins[0].clone();
            out[ax] = 1;
            Ok(vec![out])
        }
        GraphOp::Transpose { perm } => {
            ensure!(!ins.is_empty() && perm.len() == ins[0].len(), "Transpose perm rank mismatch");
            let out = perm.iter().map(|&p| ins[0][p]).collect();
            Ok(vec![out])
        }
        GraphOp::ChannelSubsample { stride_c } => {
            ensure!(!ins.is_empty() && ins[0].len() == 4 && *stride_c > 0);
            let mut out = ins[0].clone();
            out[1] = out[1].div_ceil(*stride_c);
            Ok(vec![out])
        }
        GraphOp::SpatialCrop2D { h, w, .. } => {
            ensure!(!ins.is_empty() && ins[0].len() == 4);
            Ok(vec![vec![ins[0][0], ins[0][1], *h as usize, *w as usize]])
        }
        GraphOp::SpatialScatter2D {
            grid_h,
            grid_w,
            tile_h,
            tile_w,
        } => {
            ensure!(!ins.is_empty() && ins[0].len() == 4);
            Ok(vec![vec![
                ins[0][0],
                ins[0][1],
                (*grid_h * *tile_h) as usize,
                (*grid_w * *tile_w) as usize,
            ]])
        }
        GraphOp::SpatialSlice { len, .. } => {
            ensure!(!ins.is_empty() && ins[0].len() == 4);
            Ok(vec![vec![ins[0][0], ins[0][1], 1, *len as usize]])
        }
        GraphOp::Reshape { target_shape } => {
            ensure!(!ins.is_empty(), "Reshape expects 1 input");
            let in_elems: usize = ins[0].iter().product();
            let out_elems: usize = target_shape.iter().product();
            ensure!(
                in_elems == out_elems,
                "Reshape node '{node_name}' has static target_shape {target_shape:?} ({out_elems} elems) incompatible with dynamic input {:?} ({in_elems} elems)",
                ins[0]
            );
            Ok(vec![target_shape.clone()])
        }
        GraphOp::Gemm { trans_b } => {
            ensure!(ins.len() >= 2 && ins[0].len() >= 2 && ins[1].len() == 2);
            let m = ins[0][0];
            let n = if *trans_b { ins[1][0] } else { ins[1][1] };
            Ok(vec![vec![m, n]])
        }
        other => bail!(
            "unsupported op '{}' for dynamic shape propagation at node '{node_name}'",
            other.op_name()
        ),
    }
}

fn conv_out_dim(
    in_dim: usize,
    k: usize,
    pad_lo: u32,
    pad_hi: u32,
    stride: u32,
    dilation: u32,
) -> Result<usize> {
    let eff_k = (dilation as usize) * (k - 1) + 1;
    let padded = in_dim + pad_lo as usize + pad_hi as usize;
    ensure!(
        padded >= eff_k && stride > 0,
        "invalid conv/pool dim: in={in_dim}, k={k}, pads=({pad_lo},{pad_hi}), stride={stride}, dil={dilation}"
    );
    Ok((padded - eff_k) / stride as usize + 1)
}

fn conv_transpose_out_dim(
    in_dim: usize,
    k: usize,
    pad_lo: u32,
    pad_hi: u32,
    stride: u32,
    dilation: u32,
) -> Result<usize> {
    let eff_k = (dilation as usize) * (k - 1) + 1;
    let total = (in_dim - 1) * stride as usize + eff_k;
    let pad = pad_lo as usize + pad_hi as usize;
    ensure!(total > pad, "invalid ConvTranspose output dim");
    Ok(total - pad)
}

fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for i in 0..rank {
        let da = if i < a.len() { a[a.len() - 1 - i] } else { 1 };
        let db = if i < b.len() { b[b.len() - 1 - i] } else { 1 };
        ensure!(
            da == db || da == 1 || db == 1,
            "cannot broadcast shapes {a:?} and {b:?}"
        );
        out[rank - 1 - i] = da.max(db);
    }
    Ok(out)
}

fn norm_axis(axis: i32, rank: usize) -> Result<usize> {
    let r = rank as i32;
    let ax = if axis < 0 { axis + r } else { axis };
    ensure!(ax >= 0 && ax < r, "axis {axis} out of range for rank {rank}");
    Ok(ax as usize)
}
