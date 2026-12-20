// SPDX-License-Identifier: AGPL-3.0-only
//! Channel-axis `Concat` and `Split` canonicalization patterns:
//! - `LowerConcatPattern` (`WholeGraph`):
//!   1. Pad consumer `Conv(group=1)` weights for unaligned channel `Concat` (zero-copy NC1HWC2).
//!   2. Absorb mismatched single-use passthrough (`MaxPool`/`ResizeNearest`) branch scales into consumer Conv.
//!   3. Lower remaining unaligned channel `Concat` into 1x1 scatter Convs + `Add` chain.
//! - `LowerSplitPattern` (`Ops(&["Split"])`):
//!   16-aligned slices -> zero-weight DPU self-`Max` copy; unaligned slices -> 1x1 identity Conv.

use crate::ir::graph::{
    ActKind, DType, Graph, GraphNode, GraphOp, NodeId, QuantParam, TensorRole,
};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;
use std::collections::HashSet;

pub struct AbsorbConcatScalePattern;

impl RewritePattern for AbsorbConcatScalePattern {
    fn name(&self) -> &'static str {
        "AbsorbConcatScale"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::WholeGraph
    }

    fn rewrite_graph(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let graph_outs: HashSet<usize> = graph.outputs.iter().map(|t| t.0).collect();
        let graph_ins: HashSet<usize> = graph.inputs.iter().map(|t| t.0).collect();
        let mut absorbed_any = false;

        // Absorb mismatched single-use INT8 passthrough Concat branch scales
        // (`MaxPool`/`ResizeNearest`) into downstream INT8 `Conv(group=1)` weights & biases.
        // Runs AFTER `MixedPrecisionPass` so FP16 branches are never rescaled by INT8 ratios.
        for i in 0..graph.nodes.len() {
            if graph.nodes[i].dead || !matches!(graph.nodes[i].op, GraphOp::Concat { axis: 1 }) {
                continue;
            }
            let y_tid = graph.nodes[i].outputs[0];
            if graph_outs.contains(&y_tid.0) || graph.tensors[y_tid.0].dtype != DType::Int8 {
                continue;
            }
            let QuantParam::PerTensor { scale: out_sc, zp: out_zp } = graph.tensors[y_tid.0].quant
            else {
                continue;
            };
            if out_sc <= 0.0 {
                continue;
            }
            let inputs = graph.nodes[i].inputs.clone();
            if inputs.len() < 2 {
                continue;
            }
            let mut branch_ratios: Vec<Option<f64>> = vec![None; inputs.len()];
            let mut any_branch = false;
            for (k, &in_tid) in inputs.iter().enumerate() {
                if graph_ins.contains(&in_tid.0)
                    || graph_outs.contains(&in_tid.0)
                    || graph.tensors[in_tid.0].dtype != DType::Int8
                    || graph.users(in_tid).count() != 1
                {
                    continue;
                }
                let QuantParam::PerTensor { scale: in_sc, zp: in_zp } = graph.tensors[in_tid.0].quant
                else {
                    continue;
                };
                if in_sc <= 0.0 || (in_sc - out_sc).abs() <= 1e-6 || in_zp != out_zp {
                    continue;
                }
                let prod_ok = graph.nodes.iter().any(|pn| {
                    !pn.dead
                        && pn.outputs.contains(&in_tid)
                        && matches!(pn.op, GraphOp::MaxPool { .. } | GraphOp::ResizeNearest { .. })
                });
                if prod_ok {
                    branch_ratios[k] = Some((in_sc as f64) / (out_sc as f64));
                    any_branch = true;
                }
            }
            if !any_branch {
                continue;
            }

            let branch_cs: Vec<usize> =
                inputs.iter().map(|&tid| graph.tensors[tid.0].shape[1]).collect();
            let ic_total: usize = branch_cs.iter().sum();

            let consumers: Vec<usize> = graph
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, cn)| !cn.dead && cn.inputs.contains(&y_tid))
                .map(|(ci, _)| ci)
                .collect();
            if consumers.is_empty() {
                continue;
            }
            let all_conv_ok = consumers.iter().all(|&ci| {
                let cn = &graph.nodes[ci];
                if !matches!(cn.op, GraphOp::Conv { group: 1, .. })
                    || cn.inputs.len() < 3
                    || cn.inputs[0] != y_tid
                    || cn.inputs[1..].contains(&y_tid)
                {
                    return false;
                }
                let wt = &graph.tensors[cn.inputs[1].0];
                let bt = &graph.tensors[cn.inputs[2].0];
                let wt_zp0 = match &wt.quant {
                    QuantParam::PerTensor { zp, .. } => *zp == 0,
                    QuantParam::PerChannel { zps, .. } => zps.iter().all(|&z| z == 0),
                    QuantParam::None => false,
                };
                wt.const_data.is_some()
                    && bt.const_data.is_some()
                    && wt.shape.len() == 4
                    && wt.shape[1] == ic_total
                    && wt.dtype == DType::Int8
                    && wt_zp0
            });
            if !all_conv_ok {
                continue;
            }

            for &ci in &consumers {
                let (w_tid, b_tid) = (graph.nodes[ci].inputs[1], graph.nodes[ci].inputs[2]);
                let wt = &graph.tensors[w_tid.0];
                let bt = &graph.tensors[b_tid.0];
                let (oc, kh, kw) = (wt.shape[0], wt.shape[2], wt.shape[3]);
                let spatial = kh * kw;
                let w_raw = wt.const_data.as_ref().unwrap();
                let b_raw = bt.const_data.as_ref().unwrap();
                let old_scales: Vec<f64> = match &wt.quant {
                    QuantParam::PerTensor { scale, .. } => vec![*scale as f64; oc],
                    QuantParam::PerChannel { scales, .. } => scales.iter().map(|&s| s as f64).collect(),
                    QuantParam::None => continue,
                };

                let mut w_new = vec![0u8; oc * ic_total * spatial];
                let mut new_scales = vec![0.0f32; oc];
                let mut b_new_bytes = Vec::with_capacity(oc * 4);
                let mut c_ratios = vec![1.0f64; ic_total];
                let mut c_off = 0usize;
                for (k, &bc) in branch_cs.iter().enumerate() {
                    if let Some(r) = branch_ratios[k] {
                        for c in c_off..c_off + bc {
                            c_ratios[c] = r;
                        }
                    }
                    c_off += bc;
                }

                for o in 0..oc {
                    let old_sc = old_scales[o];
                    let mut max_abs = 0.0f64;
                    let o_base = o * ic_total * spatial;
                    for c in 0..ic_total {
                        let r = c_ratios[c];
                        let c_base = o_base + c * spatial;
                        for s in 0..spatial {
                            max_abs = max_abs.max(((w_raw[c_base + s] as i8 as f64) * old_sc * r).abs());
                        }
                    }
                    let new_sc = (max_abs / 127.0).max(old_sc * 1e-3).max(1e-10);
                    new_scales[o] = new_sc as f32;
                    for c in 0..ic_total {
                        let r = c_ratios[c];
                        let c_base = o_base + c * spatial;
                        for s in 0..spatial {
                            let wf = (w_raw[c_base + s] as i8 as f64) * old_sc * r;
                            w_new[c_base + s] = (wf / new_sc).round().clamp(-127.0, 127.0) as i8 as u8;
                        }
                    }
                    let b_old = i32::from_le_bytes([
                        b_raw[o * 4],
                        b_raw[o * 4 + 1],
                        b_raw[o * 4 + 2],
                        b_raw[o * 4 + 3],
                    ]);
                    let b_scaled = ((b_old as f64) * (old_sc / new_sc)).round() as i32;
                    b_new_bytes.extend_from_slice(&b_scaled.to_le_bytes());
                }

                let (w_name, w_shape) = (wt.name.clone(), wt.shape.clone());
                let (b_name, b_shape, b_dtype, b_quant) =
                    (bt.name.clone(), bt.shape.clone(), bt.dtype, bt.quant.clone());
                let new_w_tid = graph.add_weight_i8(format!("{w_name}_catabs"), w_shape, new_scales, w_new);
                let new_b_tid = graph.add_tensor(
                    format!("{b_name}_catabs"),
                    b_shape,
                    b_dtype,
                    b_quant,
                    TensorRole::Constant,
                    Some(b_new_bytes),
                );
                graph.nodes[ci].inputs[1] = new_w_tid;
                graph.nodes[ci].inputs[2] = new_b_tid;
            }

            for (k, &in_tid) in inputs.iter().enumerate() {
                if branch_ratios[k].is_some() {
                    graph.tensors[in_tid.0].quant = QuantParam::PerTensor { scale: out_sc, zp: out_zp };
                }
            }
            absorbed_any = true;
        }
        if absorbed_any {
            graph.rebuild_use_def();
        }
        Ok(absorbed_any)
    }
}

pub struct LowerConcatPattern;

impl RewritePattern for LowerConcatPattern {
    fn name(&self) -> &'static str {
        "LowerConcat"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::WholeGraph
    }

    fn rewrite_graph(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let mut changed = false;
        let graph_outs: HashSet<usize> = graph.outputs.iter().map(|t| t.0).collect();

        // 2. Fast-path for unaligned channel-axis Concat whose consumers are all group=1 Conv:
        //    keep native NC1HWC2 Concat and zero-pad consumer Conv input channels.
        let mut padded_concat_outs: HashSet<usize> = HashSet::new();
        for i in 0..graph.nodes.len() {
            if graph.nodes[i].dead || !matches!(graph.nodes[i].op, GraphOp::Concat { axis: 1 }) {
                continue;
            }
            let inputs = graph.nodes[i].inputs.clone();
            if inputs.len() < 2 {
                continue;
            }
            let is_unaligned = inputs[..inputs.len() - 1].iter().any(|&tid| {
                let sh = &graph.tensors[tid.0].shape;
                (sh.len() == 3 || sh.len() == 4) && sh[1] % 16 != 0
            });
            if !is_unaligned {
                continue;
            }
            let y_tid = graph.nodes[i].outputs[0];
            if graph_outs.contains(&y_tid.0) {
                continue;
            }
            let branch_cs: Vec<usize> =
                inputs.iter().map(|&tid| graph.tensors[tid.0].shape[1]).collect();
            let ic_orig: usize = branch_cs.iter().sum();
            let ic_padded: usize = branch_cs
                .iter()
                .enumerate()
                .map(|(k, &c)| if k + 1 < branch_cs.len() { (c + 15) & !15 } else { c })
                .sum();
            if ic_padded == ic_orig {
                continue;
            }

            let consumers: Vec<usize> = graph
                .nodes
                .iter()
                .enumerate()
                .filter(|(_, cn)| !cn.dead && cn.inputs.contains(&y_tid))
                .map(|(ci, _)| ci)
                .collect();
            if consumers.is_empty() {
                continue;
            }
            let all_conv_g1 = consumers.iter().all(|&ci| {
                let cn = &graph.nodes[ci];
                if !matches!(cn.op, GraphOp::Conv { group: 1, .. })
                    || cn.inputs.len() < 2
                    || cn.inputs[0] != y_tid
                    || cn.inputs[1..].contains(&y_tid)
                {
                    return false;
                }
                let wt = &graph.tensors[cn.inputs[1].0];
                wt.const_data.is_some()
                    && wt.shape.len() == 4
                    && wt.shape[1] == ic_orig
                    && wt.dtype == DType::Int8
            });
            if !all_conv_g1 {
                continue;
            }

            for &ci in &consumers {
                let w_tid = graph.nodes[ci].inputs[1];
                let wt = &graph.tensors[w_tid.0];
                let (oc, kh, kw) = (wt.shape[0], wt.shape[2], wt.shape[3]);
                let spatial = kh * kw;
                let w_raw = wt.const_data.as_ref().unwrap();
                let w_zp_byte: u8 = match &wt.quant {
                    QuantParam::PerTensor { zp, .. } => (*zp as i8) as u8,
                    QuantParam::PerChannel { zps, .. } => (*zps.first().unwrap_or(&0) as i8) as u8,
                    QuantParam::None => 0u8,
                };
                let mut w_new = vec![w_zp_byte; oc * ic_padded * spatial];
                for o in 0..oc {
                    let (mut src_c, mut dst_c) = (0usize, 0usize);
                    for (k, &bc) in branch_cs.iter().enumerate() {
                        let src_off = (o * ic_orig + src_c) * spatial;
                        let dst_off = (o * ic_padded + dst_c) * spatial;
                        let bytes = bc * spatial;
                        w_new[dst_off..dst_off + bytes]
                            .copy_from_slice(&w_raw[src_off..src_off + bytes]);
                        src_c += bc;
                        dst_c += if k + 1 < branch_cs.len() { (bc + 15) & !15 } else { bc };
                    }
                }
                let fp32_new = wt
                    .fp32_const
                    .as_ref()
                    .filter(|wf| wf.len() == oc * ic_orig * spatial)
                    .map(|wf| {
                        let mut f_new = vec![0.0f32; oc * ic_padded * spatial];
                        for o in 0..oc {
                            let (mut src_c, mut dst_c) = (0usize, 0usize);
                            for (k, &bc) in branch_cs.iter().enumerate() {
                                let src_off = (o * ic_orig + src_c) * spatial;
                                let dst_off = (o * ic_padded + dst_c) * spatial;
                                let elems = bc * spatial;
                                f_new[dst_off..dst_off + elems]
                                    .copy_from_slice(&wf[src_off..src_off + elems]);
                                src_c += bc;
                                dst_c += if k + 1 < branch_cs.len() { (bc + 15) & !15 } else { bc };
                            }
                        }
                        f_new
                    });
                let new_w_tid = graph.add_tensor(
                    format!("{}_icpad", wt.name),
                    vec![oc, ic_padded, kh, kw],
                    wt.dtype,
                    wt.quant.clone(),
                    TensorRole::Constant,
                    Some(w_new),
                );
                graph.tensors[new_w_tid.0].fp32_const = fp32_new;
                graph.nodes[ci].inputs[1] = new_w_tid;
            }
            graph.tensors[y_tid.0].shape[1] = ic_padded;
            padded_concat_outs.insert(y_tid.0);
            changed = true;
        }
        if !padded_concat_outs.is_empty() {
            graph.rebuild_use_def();
        }

        // 3. Lower remaining unaligned channel-axis Concat into 1x1 scatter Convs + Add chain.
        let has_unaligned_concat = graph.nodes.iter().any(|n| {
            !n.dead
                && matches!(n.op, GraphOp::Concat { axis: 1 })
                && n.inputs.len() >= 2
                && !padded_concat_outs.contains(&n.outputs[0].0)
                && n.inputs[..n.inputs.len() - 1].iter().any(|&tid| {
                    let sh = &graph.tensors[tid.0].shape;
                    (sh.len() == 3 || sh.len() == 4) && sh[1] % 16 != 0
                })
        });
        if has_unaligned_concat {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
            for n in old_nodes {
                let is_unaligned = !n.dead
                    && matches!(n.op, GraphOp::Concat { axis: 1 })
                    && n.inputs.len() >= 2
                    && !padded_concat_outs.contains(&n.outputs[0].0)
                    && n.inputs[..n.inputs.len() - 1].iter().any(|&tid| {
                        let sh = &graph.tensors[tid.0].shape;
                        (sh.len() == 3 || sh.len() == 4) && sh[1] % 16 != 0
                    });
                if is_unaligned {
                    let final_out = n.outputs[0];
                    let out_shape = graph.tensors[final_out.0].shape.clone();
                    let c_tot = out_shape[1];
                    let ws = 1.0f32 / 127.0f32;
                    let mut ch_off = 0usize;
                    let mut scattered = Vec::with_capacity(n.inputs.len());
                    for (bi, &in_tid) in n.inputs.iter().enumerate() {
                        let c_in = graph.tensors[in_tid.0].shape[1];
                        let in_scale = graph.tensor_scale(in_tid);
                        let mut w_data = vec![0u8; c_tot * c_in];
                        for c in 0..c_in {
                            w_data[(ch_off + c) * c_in + c] = 127i8 as u8;
                        }
                        let w_scales = vec![ws; c_tot];
                        let w_tid = graph.add_weight_i8(format!("{}_scat{bi}_w", n.name), vec![c_tot, c_in, 1, 1], w_scales.clone(), w_data);
                        let b_tid = graph.add_zero_bias(format!("{}_scat{bi}_b", n.name), in_scale, &w_scales);
                        let y_tid = graph.add_intermediate_like(format!("{}_scat{bi}_out", n.name), final_out, out_shape.clone());
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_scat{bi}", n.name),
                            op: GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None },
                            inputs: vec![in_tid, w_tid, b_tid],
                            outputs: vec![y_tid],
                            dead: false,
                        });
                        scattered.push(y_tid);
                        ch_off += c_in;
                    }
                    let mut acc = scattered[0];
                    for (ai, &rhs) in scattered[1..].iter().enumerate() {
                        let add_out = if ai + 1 == scattered.len() - 1 {
                            final_out
                        } else {
                            graph.add_intermediate_like(format!("{}_sum{ai}", n.name), final_out, out_shape.clone())
                        };
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_sum{ai}", n.name),
                            op: GraphOp::Add,
                            inputs: vec![acc, rhs],
                            outputs: vec![add_out],
                            dead: false,
                        });
                        acc = add_out;
                    }
                    changed = true;
                } else {
                    let mut node = n;
                    node.id = NodeId(new_nodes.len());
                    new_nodes.push(node);
                }
            }
            graph.nodes = new_nodes;
        }
        Ok(changed)
    }
}

pub struct LowerSplitPattern;

impl RewritePattern for LowerSplitPattern {
    fn name(&self) -> &'static str {
        "LowerSplit"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Split"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::Split { axis: 1, ref splits } = n.op else {
            return Ok(false);
        };
        let x_tid = n.inputs[0];
        let x_shape = rewriter.graph.tensors[x_tid.0].shape.clone();
        if x_shape.len() != 4 && x_shape.len() != 3 {
            return Ok(false);
        }
        let c_in = x_shape[1];
        let in_scale = rewriter.graph.tensor_scale(x_tid);
        let ws = 1.0f32 / 127.0f32;
        let mut ch_off = 0usize;
        for (si, (&c_out, &out_tid)) in splits.iter().zip(n.outputs.iter()).enumerate() {
            if ch_off % 16 == 0 && c_out % 16 == 0 {
                rewriter.emit(
                    format!("{}_split{si}", n.name),
                    GraphOp::Max { a_ch_offset: ch_off as u32, b_ch_offset: ch_off as u32 },
                    vec![x_tid, x_tid],
                    vec![out_tid],
                );
                ch_off += c_out;
                continue;
            }
            let mut w_data = vec![0u8; c_out * c_in];
            for c in 0..c_out {
                if ch_off + c < c_in {
                    w_data[c * c_in + (ch_off + c)] = 127i8 as u8;
                }
            }
            let w_scales = vec![ws; c_out];
            let w_tid = rewriter.graph.add_weight_i8(format!("{}_split{si}_w", n.name), vec![c_out, c_in, 1, 1], w_scales.clone(), w_data);
            let b_tid = rewriter.graph.add_zero_bias(format!("{}_split{si}_b", n.name), in_scale, &w_scales);
            rewriter.emit(
                format!("{}_split{si}", n.name),
                GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None },
                vec![x_tid, w_tid, b_tid],
                vec![out_tid],
            );
            ch_off += c_out;
        }
        Ok(true)
    }
}
