// SPDX-License-Identifier: AGPL-3.0-only
//! General NCHW shape propagation for dynamic-shape Graph IR specialization.

use anyhow::{bail, ensure, Context, Result};
use std::collections::HashMap;
use crate::ir::graph::{Graph, GraphOp, ReshapeDim, ReshapeSpec, TensorRole};

/// Options controlling dynamic shape rewriting in [`rewrite_input_shapes_with_options`].
#[derive(Debug, Default, Clone)]
pub struct ShapeRewriteOptions {
    /// Explicit per-node target shape bindings for `GraphOp::Reshape` nodes, keyed by node name.
    ///
    /// Each target shape uses standard ONNX `Reshape` semantics:
    /// - `> 0`: fixed dimension size
    /// - `0`: copy the corresponding dimension from the node's input tensor
    /// - `-1`: infer a single dimension from the total input element count
    pub reshape_bindings: HashMap<String, Vec<i64>>,
}

/// Rewrite external input shapes and propagate tensor shapes through all live
/// nodes in topological order.
///
/// Constants retain their static shapes; non-constant intermediates and outputs
/// have their shapes recomputed from their producer ops.
pub fn rewrite_input_shapes(graph: &mut Graph, input_shapes: &[Vec<usize>]) -> Result<()> {
    rewrite_input_shapes_with_bindings(graph, input_shapes, &HashMap::new())
}

/// Rewrite external input shapes and propagate tensor shapes through all live
/// nodes using [`ShapeRewriteOptions`].
pub fn rewrite_input_shapes_with_options(
    graph: &mut Graph,
    input_shapes: &[Vec<usize>],
    options: &ShapeRewriteOptions,
) -> Result<()> {
    rewrite_input_shapes_with_bindings(graph, input_shapes, &options.reshape_bindings)
}

/// Rewrite external input shapes and propagate tensor shapes through all live
/// nodes, applying explicit per-node `Reshape` target shape bindings (`0` = copy
/// input dim, `-1` = infer single dim).
pub fn rewrite_input_shapes_with_bindings(
    graph: &mut Graph,
    input_shapes: &[Vec<usize>],
    reshape_bindings: &HashMap<String, Vec<i64>>,
) -> Result<()> {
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

        let out_shapes = if let GraphOp::Reshape { target_shape } = &op {
            let resolved = infer_reshape_shape(
                &node_name,
                &in_shapes,
                target_shape,
                reshape_bindings.get(&node_name).map(|v| v.as_slice()),
                graph.reshape_specs.get(&node_name),
            )
            .with_context(|| {
                format!(
                    "shape propagation failed at node '{node_name}' ({})",
                    op.op_name()
                )
            })?;
            if *target_shape != resolved {
                graph.nodes[nid].op = GraphOp::Reshape {
                    target_shape: resolved.clone(),
                };
            }
            vec![resolved]
        } else {
            infer_op_shapes(&op, &node_name, &in_shapes, out_ids.len()).with_context(|| {
                format!(
                    "shape propagation failed at node '{node_name}' ({})",
                    op.op_name()
                )
            })?
        };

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
            Ok(vec![infer_reshape_shape(
                node_name,
                ins,
                target_shape,
                None,
                None,
            )?])
        }
        GraphOp::MatMul {
            trans_a, trans_b, ..
        } => {
            ensure!(
                ins.len() == 2 && ins[0].len() >= 2 && ins[1].len() >= 2,
                "MatMul expects 2 inputs of rank >= 2, got {:?}",
                ins
            );
            let a = &ins[0];
            let b = &ins[1];
            let (a_r, a_c) = (a[a.len() - 2], a[a.len() - 1]);
            let (b_r, b_c) = (b[b.len() - 2], b[b.len() - 1]);
            let (m, ka) = if *trans_a { (a_c, a_r) } else { (a_r, a_c) };
            let (kb, n_dim) = if *trans_b { (b_c, b_r) } else { (b_r, b_c) };
            ensure!(
                ka == kb,
                "MatMul inner dimension mismatch at node '{node_name}': a={a:?} (trans_a={trans_a}, K={ka}) vs b={b:?} (trans_b={trans_b}, K={kb})"
            );
            let mut out = broadcast_shape(&a[..a.len() - 2], &b[..b.len() - 2])?;
            out.push(m);
            out.push(n_dim);
            Ok(vec![out])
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

fn infer_reshape_shape(
    node_name: &str,
    ins: &[Vec<usize>],
    static_target: &[usize],
    explicit_binding: Option<&[i64]>,
    preserved_spec: Option<&ReshapeSpec>,
) -> Result<Vec<usize>> {
    ensure!(!ins.is_empty(), "Reshape expects 1 input");
    let in_shape = &ins[0];
    if let Some(binding) = explicit_binding {
        return resolve_onnx_reshape_target(in_shape, binding, node_name);
    }
    if let Some(spec) = preserved_spec {
        return resolve_reshape_spec(in_shape, spec, node_name);
    }
    if static_target.contains(&0) {
        let as_i64: Vec<i64> = static_target.iter().map(|&d| d as i64).collect();
        return resolve_onnx_reshape_target(in_shape, &as_i64, node_name);
    }
    let in_elems: usize = in_shape.iter().product();
    let out_elems: usize = static_target.iter().product();
    ensure!(
        in_elems == out_elems,
        "Reshape node '{node_name}' has static target_shape {static_target:?} ({out_elems} elems) incompatible with dynamic input {in_shape:?} ({in_elems} elems)"
    );
    Ok(static_target.to_vec())
}

fn resolve_onnx_reshape_target(
    in_shape: &[usize],
    target: &[i64],
    node_name: &str,
) -> Result<Vec<usize>> {
    let in_elems: usize = in_shape.iter().product();
    let mut out = Vec::with_capacity(target.len());
    let mut infer_idx: Option<usize> = None;
    let mut known_prod: usize = 1;

    for (i, &d) in target.iter().enumerate() {
        if d == -1 {
            ensure!(
                infer_idx.is_none(),
                "Reshape node '{node_name}' target {target:?} has multiple -1 dimensions"
            );
            infer_idx = Some(i);
            out.push(1);
        } else if d == 0 {
            let copied = *in_shape.get(i).ok_or_else(|| {
                anyhow::anyhow!(
                    "Reshape node '{node_name}' target {target:?} uses 0 at axis {i}, out of range for input {in_shape:?}"
                )
            })?;
            ensure!(
                copied > 0,
                "Reshape node '{node_name}' copied non-positive dim {copied} at axis {i}"
            );
            known_prod = known_prod
                .checked_mul(copied)
                .ok_or_else(|| anyhow::anyhow!("Reshape element count overflow at '{node_name}'"))?;
            out.push(copied);
        } else if d > 0 {
            let dim = d as usize;
            known_prod = known_prod
                .checked_mul(dim)
                .ok_or_else(|| anyhow::anyhow!("Reshape element count overflow at '{node_name}'"))?;
            out.push(dim);
        } else {
            bail!(
                "Reshape node '{node_name}' has invalid dimension {d} at axis {i} in target {target:?}"
            );
        }
    }

    if let Some(ni) = infer_idx {
        ensure!(
            known_prod > 0 && in_elems % known_prod == 0,
            "Reshape node '{node_name}' target {target:?} cannot infer -1 dim: input {in_shape:?} ({in_elems} elems) not divisible by {known_prod}"
        );
        let inferred = in_elems / known_prod;
        ensure!(
            inferred > 0,
            "Reshape node '{node_name}' inferred zero dim for target {target:?} on input {in_shape:?}"
        );
        out[ni] = inferred;
    } else {
        ensure!(
            known_prod == in_elems,
            "Reshape node '{node_name}' target {target:?} ({known_prod} elems) incompatible with dynamic input {in_shape:?} ({in_elems} elems)"
        );
    }

    Ok(out)
}

fn resolve_reshape_spec(
    in_shape: &[usize],
    spec: &ReshapeSpec,
    node_name: &str,
) -> Result<Vec<usize>> {
    match spec {
        ReshapeSpec::Target(target) => resolve_onnx_reshape_target(in_shape, target, node_name),
        ReshapeSpec::Dims(dims) => {
            let in_elems: usize = in_shape.iter().product();
            let mut out = Vec::with_capacity(dims.len());
            let mut infer_idx: Option<usize> = None;
            let mut known_prod: usize = 1;
            for (i, &dim) in dims.iter().enumerate() {
                match dim {
                    ReshapeDim::Const(v) => {
                        ensure!(
                            v > 0,
                            "Reshape node '{node_name}' has zero Const dim at axis {i}"
                        );
                        known_prod = known_prod.checked_mul(v).ok_or_else(|| {
                            anyhow::anyhow!("Reshape element count overflow at '{node_name}'")
                        })?;
                        out.push(v);
                    }
                    ReshapeDim::InputDim(ax) => {
                        let copied = *in_shape.get(ax).ok_or_else(|| {
                            anyhow::anyhow!(
                                "Reshape node '{node_name}' references input axis {ax}, out of range for {in_shape:?}"
                            )
                        })?;
                        known_prod = known_prod.checked_mul(copied).ok_or_else(|| {
                            anyhow::anyhow!("Reshape element count overflow at '{node_name}'")
                        })?;
                        out.push(copied);
                    }
                    ReshapeDim::Infer => {
                        ensure!(
                            infer_idx.is_none(),
                            "Reshape node '{node_name}' has multiple inferred dimensions"
                        );
                        infer_idx = Some(i);
                        out.push(1);
                    }
                }
            }
            if let Some(ni) = infer_idx {
                ensure!(
                    known_prod > 0 && in_elems % known_prod == 0,
                    "Reshape node '{node_name}' cannot infer dim: input {in_shape:?} ({in_elems} elems) not divisible by {known_prod}"
                );
                let inferred = in_elems / known_prod;
                ensure!(inferred > 0, "Reshape node '{node_name}' inferred zero dim");
                out[ni] = inferred;
            } else {
                ensure!(
                    known_prod == in_elems,
                    "Reshape node '{node_name}' resolved shape {out:?} ({known_prod} elems) incompatible with input {in_shape:?} ({in_elems} elems)"
                );
            }
            Ok(out)
        }
        ReshapeSpec::Squeeze { axes } => {
            if axes.is_empty() {
                return Ok(in_shape.iter().copied().filter(|&d| d != 1).collect());
            }
            let rank = in_shape.len();
            let mut drop = vec![false; rank];
            for &a in axes {
                let ax = norm_axis(a as i32, rank)?;
                ensure!(
                    !drop[ax],
                    "Squeeze node '{node_name}' has duplicate axis {a}"
                );
                ensure!(
                    in_shape[ax] == 1,
                    "Squeeze node '{node_name}' cannot squeeze non-singleton dim {} at axis {ax} of {in_shape:?}",
                    in_shape[ax]
                );
                drop[ax] = true;
            }
            Ok(in_shape
                .iter()
                .enumerate()
                .filter(|&(i, _)| !drop[i])
                .map(|(_, &d)| d)
                .collect())
        }
        ReshapeSpec::Unsqueeze { axes } => {
            let new_rank = in_shape.len() + axes.len();
            let mut norm = Vec::with_capacity(axes.len());
            for &a in axes {
                let ax = norm_axis(a as i32, new_rank)?;
                norm.push(ax);
            }
            norm.sort_unstable();
            norm.dedup();
            ensure!(
                norm.len() == axes.len(),
                "Unsqueeze node '{node_name}' has duplicate axes in {axes:?}"
            );
            let mut out = Vec::with_capacity(new_rank);
            let mut src = 0usize;
            for i in 0..new_rank {
                if norm.binary_search(&i).is_ok() {
                    out.push(1);
                } else {
                    out.push(in_shape[src]);
                    src += 1;
                }
            }
            Ok(out)
        }
        ReshapeSpec::Flatten { axis } => {
            let r = in_shape.len() as i32;
            let ax = if *axis < 0 { *axis + r } else { *axis };
            ensure!(
                ax >= 0 && ax <= r,
                "Flatten node '{node_name}' axis {axis} out of range for rank {r}"
            );
            let ax = ax as usize;
            let d0: usize = in_shape[..ax].iter().product();
            let d1: usize = in_shape[ax..].iter().product();
            Ok(vec![d0, d1])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{DType, QuantParam};

    fn q() -> QuantParam {
        QuantParam::PerTensor {
            scale: 1.0 / 64.0,
            zp: 0,
        }
    }

    fn make_matmul_graph(
        a_sh: Vec<usize>,
        b_sh: Vec<usize>,
        y_sh: Vec<usize>,
        trans_a: bool,
        trans_b: bool,
    ) -> (Graph, crate::ir::graph::TensorId) {
        let mut g = Graph::default();
        let a = g.add_tensor("a".into(), a_sh, DType::Int8, q(), TensorRole::Input, None);
        let b = g.add_tensor("b".into(), b_sh, DType::Int8, q(), TensorRole::Input, None);
        let y = g.add_tensor("y".into(), y_sh, DType::Int8, q(), TensorRole::Output, None);
        g.inputs = vec![a, b];
        g.outputs = vec![y];
        g.add_node(
            "MatMul.0".into(),
            GraphOp::MatMul {
                trans_a,
                trans_b,
                scale_mul: 1.0,
            },
            vec![a, b],
            vec![y],
        );
        (g, y)
    }

    #[test]
    fn rec_matmul_dynamic_shape_propagation() {
        let (mut g, y) = make_matmul_graph(
            vec![1, 120, 32],
            vec![1, 32, 120],
            vec![1, 120, 120],
            false,
            false,
        );
        g.verify().unwrap();
        rewrite_input_shapes(&mut g, &[vec![1, 120, 32], vec![1, 32, 120]]).unwrap();
        assert_eq!(g.tensor(y).shape, [1, 120, 120]);
        rewrite_input_shapes(&mut g, &[vec![1, 80, 32], vec![1, 32, 80]]).unwrap();
        assert_eq!(g.tensor(y).shape, [1, 80, 80]);
        g.verify().unwrap();
    }

    #[test]
    fn matmul_2d_3d_4d_broadcast_and_transposes() {
        // 2D MatMul
        let (mut g, y) = make_matmul_graph(vec![16, 32], vec![32, 64], vec![16, 64], false, false);
        rewrite_input_shapes(&mut g, &[vec![24, 32], vec![32, 48]]).unwrap();
        assert_eq!(g.tensor(y).shape, [24, 48]);

        // 3D x 2D broadcast (linear projection)
        let (mut g, y) = make_matmul_graph(
            vec![1, 120, 120],
            vec![120, 360],
            vec![1, 120, 360],
            false,
            false,
        );
        rewrite_input_shapes(&mut g, &[vec![1, 80, 120], vec![120, 360]]).unwrap();
        assert_eq!(g.tensor(y).shape, [1, 80, 360]);

        // 4D batch broadcast with trans_a and trans_b
        let (mut g, y) = make_matmul_graph(
            vec![2, 1, 16, 80],
            vec![1, 8, 64, 16],
            vec![2, 8, 80, 64],
            true,
            true,
        );
        rewrite_input_shapes(&mut g, &[vec![2, 1, 16, 40], vec![1, 8, 32, 16]]).unwrap();
        assert_eq!(g.tensor(y).shape, [2, 8, 40, 32]);
        g.verify().unwrap();
    }

    #[test]
    fn matmul_rejects_mismatched_inner_k() {
        let (mut g, _) = make_matmul_graph(
            vec![1, 120, 32],
            vec![1, 32, 120],
            vec![1, 120, 120],
            false,
            false,
        );
        let err = rewrite_input_shapes(&mut g, &[vec![1, 80, 32], vec![1, 16, 80]]).unwrap_err();
        let msg = format!("{err:#}");
        assert!(msg.contains("inner dimension mismatch"), "unexpected error: {msg}");
    }

    #[test]
    fn rec_reshape_static_target_rejects_mismatch() {
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 120, 1, 120], DType::Int8, q(), TensorRole::Input, None);
        let y = g.add_tensor("y".into(), vec![1, 120, 120], DType::Int8, q(), TensorRole::Output, None);
        g.inputs = vec![x];
        g.outputs = vec![y];
        g.add_node(
            "Reshape.54".into(),
            GraphOp::Reshape {
                target_shape: vec![1, 120, 120],
            },
            vec![x],
            vec![y],
        );
        g.verify().unwrap();
        for steps in [80usize, 40] {
            let err = rewrite_input_shapes(&mut g.clone(), &[vec![1, 120, 1, steps]]).unwrap_err();
            let msg = format!("{err:#}");
            assert!(msg.contains("incompatible with dynamic input"), "unexpected error: {msg}");
        }
    }

    #[test]
    fn reshape_explicit_bindings_zero_and_neg_one() {
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 120, 1, 120], DType::Int8, q(), TensorRole::Input, None);
        let y = g.add_tensor("y".into(), vec![1, 120, 120], DType::Int8, q(), TensorRole::Output, None);
        g.inputs = vec![x];
        g.outputs = vec![y];
        g.add_node(
            "Reshape.54".into(),
            GraphOp::Reshape {
                target_shape: vec![1, 120, 120],
            },
            vec![x],
            vec![y],
        );

        let mut bindings = HashMap::new();
        bindings.insert("Reshape.54".to_string(), vec![0, 0, -1]);

        for steps in [80usize, 40] {
            let mut cloned = g.clone();
            rewrite_input_shapes_with_bindings(&mut cloned, &[vec![1, 120, 1, steps]], &bindings)
                .unwrap();
            assert_eq!(cloned.tensor(y).shape, [1, 120, steps]);
            assert!(matches!(
                &cloned.nodes[0].op,
                GraphOp::Reshape { target_shape } if target_shape == &[1, 120, steps]
            ));
            cloned.verify().unwrap();
        }

        // Reject multiple -1 dims and non-divisible dims.
        let mut bad_multi = HashMap::new();
        bad_multi.insert("Reshape.54".to_string(), vec![1, -1, -1]);
        assert!(rewrite_input_shapes_with_bindings(&mut g.clone(), &[vec![1, 120, 1, 80]], &bad_multi).is_err());

        let mut bad_div = HashMap::new();
        bad_div.insert("Reshape.54".to_string(), vec![1, 7, -1]);
        assert!(rewrite_input_shapes_with_bindings(&mut g.clone(), &[vec![1, 120, 1, 80]], &bad_div).is_err());
    }

    #[test]
    fn reshape_preserved_specs_all_variants() {
        // Target([0, 1, -1, 120])
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 120, 120], DType::Int8, q(), TensorRole::Input, None);
        let y = g.add_tensor("y".into(), vec![1, 1, 120, 120], DType::Int8, q(), TensorRole::Output, None);
        g.inputs = vec![x];
        g.outputs = vec![y];
        g.add_node("r73".into(), GraphOp::Reshape { target_shape: vec![1, 1, 120, 120] }, vec![x], vec![y]);
        g.reshape_specs.insert("r73".into(), ReshapeSpec::Target(vec![0, 1, -1, 120]));
        rewrite_input_shapes(&mut g, &[vec![1, 80, 120]]).unwrap();
        assert_eq!(g.tensor(y).shape, [1, 1, 80, 120]);
        rewrite_input_shapes(&mut g, &[vec![1, 40, 120]]).unwrap();
        assert_eq!(g.tensor(y).shape, [1, 1, 40, 120]);

        // Dims([InputDim(0), InputDim(1), InputDim(3)])
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 120, 1, 120], DType::Int8, q(), TensorRole::Input, None);
        let y = g.add_tensor("y".into(), vec![1, 120, 120], DType::Int8, q(), TensorRole::Output, None);
        g.inputs = vec![x];
        g.outputs = vec![y];
        g.add_node("rd".into(), GraphOp::Reshape { target_shape: vec![1, 120, 120] }, vec![x], vec![y]);
        g.reshape_specs.insert(
            "rd".into(),
            ReshapeSpec::Dims(vec![
                ReshapeDim::InputDim(0),
                ReshapeDim::InputDim(1),
                ReshapeDim::InputDim(3),
            ]),
        );
        rewrite_input_shapes(&mut g, &[vec![1, 120, 1, 40]]).unwrap();
        assert_eq!(g.tensor(y).shape, [1, 120, 40]);

        // Squeeze / Unsqueeze / Flatten
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 1, 8, 120, 15], DType::Int8, q(), TensorRole::Input, None);
        let s = g.add_tensor("s".into(), vec![1, 8, 120, 15], DType::Int8, q(), TensorRole::Intermediate, None);
        let u = g.add_tensor("u".into(), vec![1, 8, 1, 120, 15], DType::Int8, q(), TensorRole::Intermediate, None);
        let y = g.add_tensor("y".into(), vec![8, 1800], DType::Int8, q(), TensorRole::Output, None);
        g.inputs = vec![x];
        g.outputs = vec![y];
        g.add_node("sq".into(), GraphOp::Reshape { target_shape: vec![1, 8, 120, 15] }, vec![x], vec![s]);
        g.add_node("usq".into(), GraphOp::Reshape { target_shape: vec![1, 8, 1, 120, 15] }, vec![s], vec![u]);
        g.add_node("fl".into(), GraphOp::Reshape { target_shape: vec![8, 1800] }, vec![u], vec![y]);
        g.reshape_specs.insert("sq".into(), ReshapeSpec::Squeeze { axes: vec![0] });
        g.reshape_specs.insert("usq".into(), ReshapeSpec::Unsqueeze { axes: vec![2] });
        g.reshape_specs.insert("fl".into(), ReshapeSpec::Flatten { axis: 2 });
        rewrite_input_shapes(&mut g, &[vec![1, 1, 8, 40, 15]]).unwrap();
        assert_eq!(g.tensor(s).shape, [1, 8, 40, 15]);
        assert_eq!(g.tensor(u).shape, [1, 8, 1, 40, 15]);
        assert_eq!(g.tensor(y).shape, [8, 600]);
        g.verify().unwrap();
    }
}
