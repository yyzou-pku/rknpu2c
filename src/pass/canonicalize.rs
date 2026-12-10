//! Graph canonicalization pass:
//! - Gemm -> 1x1 Pointwise Conv
//! - GlobalAvgPool -> full-spatial HxW Depthwise Conv
//! - AvgPool -> kh x kw Depthwise Conv
//! - ResizeNearest(scale=4 or 8) -> chained 2x ResizeNearest nodes

use crate::ir::graph::{ActKind, DType, Graph, GraphNode, GraphOp, NodeId, QuantParam, TensorRole};
use crate::pass::GraphPass;
use crate::target::TargetSpec;
use anyhow::Result;

fn factor_dim(mut n: usize) -> Vec<usize> {
    let mut out = Vec::new();
    while n > 7 {
        let mut found = None;
        for d in (2..=7).rev() {
            if n % d == 0 {
                found = Some(d);
                break;
            }
        }
        match found {
            Some(d) => {
                out.push(d);
                n /= d;
            }
            None => break,
        }
    }
    if n > 1 || out.is_empty() {
        out.push(n);
    }
    out
}

pub struct CanonicalizePass;

impl GraphPass for CanonicalizePass {
    fn name(&self) -> &'static str {
        "Canonicalize"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let mut changed = false;
        // Expand large GlobalAvgPool (h > 8 || w > 8) into exact divisor AvgPool pyramid
        // so every stage has kernel <= 8x8 and fits natively in CNA depthwise conv.
        let has_large_gap = graph.nodes.iter().any(|n| {
            !n.dead && matches!(n.op, GraphOp::GlobalAvgPool) && {
                let sh = &graph.tensors[n.inputs[0].0].shape;
                sh.len() == 4 && (sh[2] > 7 || sh[3] > 7)
            }
        });
        if has_large_gap {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 16);
            for n in old_nodes {
                if !n.dead && matches!(n.op, GraphOp::GlobalAvgPool) {
                    let x_id = n.inputs[0];
                    let sh = graph.tensors[x_id.0].shape.clone();
                    if sh.len() == 4 && (sh[2] > 7 || sh[3] > 7) {
                        let fh = factor_dim(sh[2]);
                        let fw = factor_dim(sh[3]);
                        let steps = fh.len().max(fw.len());
                        let mut cur_in = x_id;
                        let mut cur_h = sh[2];
                        let mut cur_w = sh[3];
                        let final_out = n.outputs[0];
                        let dtype = graph.tensors[x_id.0].dtype;
                        let quant = graph.tensors[x_id.0].quant.clone();
                        for step in 0..steps {
                            let kh = *fh.get(step).unwrap_or(&1);
                            let kw = *fw.get(step).unwrap_or(&1);
                            cur_h /= kh;
                            cur_w /= kw;
                            let cur_out = if step + 1 == steps {
                                final_out
                            } else {
                                graph.add_tensor(
                                    format!("{}_gap_s{}", n.name, step),
                                    vec![sh[0], sh[1], cur_h, cur_w],
                                    dtype,
                                    quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                )
                            };
                            let id = NodeId(new_nodes.len());
                            new_nodes.push(GraphNode {
                                id,
                                name: format!("{}_gap_s{}", n.name, step),
                                op: GraphOp::AvgPool {
                                    kernel: [kh as u32, kw as u32],
                                    stride: [kh as u32, kw as u32],
                                    pads: [0, 0, 0, 0],
                                },
                                inputs: vec![cur_in],
                                outputs: vec![cur_out],
                                dead: false,
                            });
                            cur_in = cur_out;
                        }
                        changed = true;
                        continue;
                    }
                }
                let mut n = n;
                n.id = NodeId(new_nodes.len());
                new_nodes.push(n);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // Fast-path for unaligned channel-axis Concat whose consumers are all standard Conv (group=1):
        // Keep native NC1HWC2 Concat (each non-last branch naturally occupies align_up(c, 16) channels)
        // and insert zero-weight (wt_zp) input slices in the consumer Conv(s). This eliminates expensive
        // 1x1 scatter Convs + Add chains with bit-exact semantics.
        let mut padded_concat_outs: std::collections::HashSet<usize> = std::collections::HashSet::new();
        {
            let graph_outs: std::collections::HashSet<usize> =
                graph.outputs.iter().map(|t| t.0).collect();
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
                    sh.len() == 4 && sh[1] % 16 != 0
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

                // Collect all live consumers of y_tid and verify every one is a group=1 Conv.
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

                // Expand each consumer Conv's [OC, IC_orig, KH, KW] weights -> [OC, IC_padded, KH, KW].
                for &ci in &consumers {
                    let w_tid = graph.nodes[ci].inputs[1];
                    let wt = &graph.tensors[w_tid.0];
                    let (oc, kh, kw) = (wt.shape[0], wt.shape[2], wt.shape[3]);
                    let spatial = kh * kw;
                    let w_raw = wt.const_data.as_ref().unwrap();
                    let w_zp_byte: u8 = match &wt.quant {
                        QuantParam::PerTensor { zp, .. } => (*zp as i8) as u8,
                        QuantParam::PerChannel { zps, .. } => {
                            (*zps.first().unwrap_or(&0) as i8) as u8
                        }
                        QuantParam::None => 0u8,
                    };
                    let mut w_new = vec![w_zp_byte; oc * ic_padded * spatial];
                    for o in 0..oc {
                        let mut src_c = 0usize;
                        let mut dst_c = 0usize;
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
                    let new_w_tid = graph.add_tensor(
                        format!("{}_icpad", wt.name),
                        vec![oc, ic_padded, kh, kw],
                        wt.dtype,
                        wt.quant.clone(),
                        TensorRole::Constant,
                        Some(w_new),
                    );
                    graph.nodes[ci].inputs[1] = new_w_tid;
                }
                graph.tensors[y_tid.0].shape[1] = ic_padded;
                padded_concat_outs.insert(y_tid.0);
                changed = true;
            }
            if !padded_concat_outs.is_empty() {
                graph.rebuild_use_def();
            }
        }

        // Absorb mismatched single-use passthrough Concat branch scales (e.g. MaxPool/Resize whose
        // upstream Conv has multiple uses) into downstream Conv(group=1) per-output-channel weights
        // & biases. When branch_zp == concat_zp (always true for ReLU branches), spatial padding is
        // bit-exact and BufferAliasPass can zero-copy alias the branch directly into Concat's output.
        {
            let graph_ins: std::collections::HashSet<usize> =
                graph.inputs.iter().map(|t| t.0).collect();
            let graph_outs: std::collections::HashSet<usize> =
                graph.outputs.iter().map(|t| t.0).collect();
            let mut absorbed_any = false;

            for i in 0..graph.nodes.len() {
                if graph.nodes[i].dead || !matches!(graph.nodes[i].op, GraphOp::Concat { axis: 1 })
                {
                    continue;
                }
                let y_tid = graph.nodes[i].outputs[0];
                if graph_outs.contains(&y_tid.0) {
                    continue;
                }
                let QuantParam::PerTensor {
                    scale: out_sc,
                    zp: out_zp,
                } = graph.tensors[y_tid.0].quant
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
                        || graph.users(in_tid).count() != 1
                    {
                        continue;
                    }
                    let QuantParam::PerTensor {
                        scale: in_sc,
                        zp: in_zp,
                    } = graph.tensors[in_tid.0].quant
                    else {
                        continue;
                    };
                    if in_sc <= 0.0
                        || (in_sc - out_sc).abs() <= 1e-6
                        || in_zp != out_zp
                    {
                        continue;
                    }
                    // Only absorb branches produced by non-requantizing ops (MaxPool/Resize)
                    // whose hardware emitter ignores output quant metadata.
                    let prod_ok = graph.nodes.iter().any(|pn| {
                        !pn.dead
                            && pn.outputs.contains(&in_tid)
                            && matches!(
                                pn.op,
                                GraphOp::MaxPool { .. } | GraphOp::ResizeNearest { .. }
                            )
                    });
                    if prod_ok {
                        branch_ratios[k] = Some((in_sc as f64) / (out_sc as f64));
                        any_branch = true;
                    }
                }
                if !any_branch {
                    continue;
                }

                let branch_cs: Vec<usize> = inputs
                    .iter()
                    .enumerate()
                    .map(|(k, &tid)| {
                        let c = graph.tensors[tid.0].shape[1];
                        if padded_concat_outs.contains(&y_tid.0) && k + 1 < inputs.len() {
                            (c + 15) & !15
                        } else {
                            c
                        }
                    })
                    .collect();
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

                // Rescale consumer Conv weights per input-channel branch and re-quantize per output channel.
                for &ci in &consumers {
                    let w_tid = graph.nodes[ci].inputs[1];
                    let b_tid = graph.nodes[ci].inputs[2];
                    let wt = &graph.tensors[w_tid.0];
                    let bt = &graph.tensors[b_tid.0];
                    let (oc, kh, kw) = (wt.shape[0], wt.shape[2], wt.shape[3]);
                    let spatial = kh * kw;
                    let w_raw = wt.const_data.as_ref().unwrap();
                    let b_raw = bt.const_data.as_ref().unwrap();
                    let old_scales: Vec<f64> = match &wt.quant {
                        QuantParam::PerTensor { scale, .. } => vec![*scale as f64; oc],
                        QuantParam::PerChannel { scales, .. } => {
                            scales.iter().map(|&s| s as f64).collect()
                        }
                        QuantParam::None => continue,
                    };

                    let mut w_new = vec![0u8; oc * ic_total * spatial];
                    let mut new_scales = vec![0.0f32; oc];
                    let mut b_new_bytes = Vec::with_capacity(oc * 4);
                    let mut c_ratios = vec![1.0f64; ic_total];
                    {
                        let mut c_off = 0usize;
                        for (k, &bc) in branch_cs.iter().enumerate() {
                            if let Some(r) = branch_ratios[k] {
                                for c in c_off..c_off + bc {
                                    c_ratios[c] = r;
                                }
                            }
                            c_off += bc;
                        }
                    }

                    for o in 0..oc {
                        let old_sc = old_scales[o];
                        let mut max_abs = 0.0f64;
                        let o_base = o * ic_total * spatial;
                        for c in 0..ic_total {
                            let r = c_ratios[c];
                            let c_base = o_base + c * spatial;
                            for s in 0..spatial {
                                let wf = (w_raw[c_base + s] as i8 as f64) * old_sc * r;
                                let a = wf.abs();
                                if a > max_abs {
                                    max_abs = a;
                                }
                            }
                        }
                        let new_sc = (max_abs / 127.0).max(old_sc * 1e-3).max(1e-10);
                        new_scales[o] = new_sc as f32;
                        for c in 0..ic_total {
                            let r = c_ratios[c];
                            let c_base = o_base + c * spatial;
                            for s in 0..spatial {
                                let wf = (w_raw[c_base + s] as i8 as f64) * old_sc * r;
                                let q = (wf / new_sc).round().clamp(-127.0, 127.0) as i8;
                                w_new[c_base + s] = q as u8;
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

                    let (w_name, w_shape, w_dtype) = (wt.name.clone(), wt.shape.clone(), wt.dtype);
                    let (b_name, b_shape, b_dtype, b_quant) =
                        (bt.name.clone(), bt.shape.clone(), bt.dtype, bt.quant.clone());
                    let new_w_quant = QuantParam::PerChannel {
                        scales: new_scales,
                        zps: vec![0; oc],
                        axis: 0,
                    };
                    let new_w_tid = graph.add_tensor(
                        format!("{w_name}_catabs"),
                        w_shape,
                        w_dtype,
                        new_w_quant,
                        TensorRole::Constant,
                        Some(w_new),
                    );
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
                        graph.tensors[in_tid.0].quant = QuantParam::PerTensor {
                            scale: out_sc,
                            zp: out_zp,
                        };
                    }
                }
                absorbed_any = true;
                changed = true;
            }
            if absorbed_any {
                graph.rebuild_use_def();
            }
        }

        // Lower remaining channel-axis Concat with any non-16-aligned branch (except possibly the last)
        // into 1x1 identity-scatter Convs + Add chain, since NC1HWC2 Concat requires 16-ch slice alignment.
        let has_unaligned_concat = graph.nodes.iter().any(|n| {
            !n.dead
                && matches!(n.op, GraphOp::Concat { axis: 1 })
                && n.inputs.len() >= 2
                && !padded_concat_outs.contains(&n.outputs[0].0)
                && n.inputs[..n.inputs.len() - 1].iter().any(|&tid| {
                    let sh = &graph.tensors[tid.0].shape;
                    sh.len() == 4 && sh[1] % 16 != 0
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
                        sh.len() == 4 && sh[1] % 16 != 0
                    });
                if is_unaligned {
                    let final_out = n.outputs[0];
                    let out_shape = graph.tensors[final_out.0].shape.clone();
                    let out_dtype = graph.tensors[final_out.0].dtype;
                    let out_quant = graph.tensors[final_out.0].quant.clone();
                    let c_tot = out_shape[1];
                    let mut ch_off = 0usize;
                    let mut scattered = Vec::with_capacity(n.inputs.len());
                    for (bi, &in_tid) in n.inputs.iter().enumerate() {
                        let c_in = graph.tensors[in_tid.0].shape[1];
                        let in_scale = match &graph.tensors[in_tid.0].quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let ws = 1.0f32 / 127.0f32;
                        let mut w_data = vec![0u8; c_tot * c_in];
                        for c in 0..c_in {
                            w_data[(ch_off + c) * c_in + c] = 127i8 as u8;
                        }
                        let w_tid = graph.add_tensor(
                            format!("{}_scat{}_w", n.name, bi),
                            vec![c_tot, c_in, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: vec![ws; c_tot],
                                zps: vec![0; c_tot],
                            },
                            TensorRole::Constant,
                            Some(w_data),
                        );
                        let b_tid = graph.add_tensor(
                            format!("{}_scat{}_b", n.name, bi),
                            vec![c_tot],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: vec![ws * in_scale; c_tot],
                                zps: vec![0; c_tot],
                            },
                            TensorRole::Constant,
                            Some(vec![0u8; c_tot * 4]),
                        );
                        let y_tid = graph.add_tensor(
                            format!("{}_scat{}_out", n.name, bi),
                            out_shape.clone(),
                            out_dtype,
                            out_quant.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_scat{}", n.name, bi),
                            op: GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: 1,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            inputs: vec![in_tid, w_tid, b_tid],
                            outputs: vec![y_tid],
                            dead: false,
                        });
                        scattered.push(y_tid);
                        ch_off += c_in;
                    }
                    let mut acc = scattered[0];
                    for (ai, &rhs) in scattered[1..].iter().enumerate() {
                        let is_last = ai + 1 == scattered.len() - 1;
                        let add_out = if is_last {
                            final_out
                        } else {
                            graph.add_tensor(
                                format!("{}_sum{}", n.name, ai),
                                out_shape.clone(),
                                out_dtype,
                                out_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            )
                        };
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_sum{}", n.name, ai),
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
            graph.rebuild_use_def();
        }

        let num_nodes = graph.nodes.len();

        for i in 0..num_nodes {
            if graph.nodes[i].dead {
                continue;
            }
            match graph.nodes[i].op.clone() {
                GraphOp::Gemm { .. } => {
                    let w_id = graph.nodes[i].inputs[1];
                    let w_shape = graph.tensors[w_id.0].shape.clone();
                    if w_shape.len() == 2 {
                        graph.tensors[w_id.0].shape = vec![w_shape[0], w_shape[1], 1, 1];
                    }
                    graph.nodes[i].op = GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::None,
                    };
                    changed = true;
                }
                GraphOp::GlobalAvgPool => {
                    let x_id = graph.nodes[i].inputs[0];
                    let x_shape = graph.tensors[x_id.0].shape.clone();
                    let in_scale = match &graph.tensors[x_id.0].quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    let (c, h, w) = (x_shape[1], x_shape[2], x_shape[3]);
                    let ws = (1.0f32 / (h * w) as f32) / 127.0f32;
                    let w_data = vec![127i8 as u8; c * h * w];
                    let w_tid = graph.add_tensor(
                        format!("{}_avg_w", graph.nodes[i].name),
                        vec![c, 1, h, w],
                        DType::Int8,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![ws; c],
                            zps: vec![0; c],
                        },
                        TensorRole::Constant,
                        Some(w_data),
                    );
                    let b_data = vec![0u8; c * 4];
                    let b_tid = graph.add_tensor(
                        format!("{}_avg_b", graph.nodes[i].name),
                        vec![c],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![ws * in_scale; c],
                            zps: vec![0; c],
                        },
                        TensorRole::Constant,
                        Some(b_data),
                    );
                    graph.nodes[i].inputs = vec![x_id, w_tid, b_tid];
                    graph.nodes[i].op = GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: c as u32,
                        dilation: [1, 1],
                        act: ActKind::None,
                    };
                    changed = true;
                }
                GraphOp::AvgPool {
                    kernel,
                    stride,
                    pads,
                } => {
                    let x_id = graph.nodes[i].inputs[0];
                    let x_shape = graph.tensors[x_id.0].shape.clone();
                    let in_scale = match &graph.tensors[x_id.0].quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    let c = x_shape[1];
                    let (kh, kw) = (kernel[0] as usize, kernel[1] as usize);
                    let ws = (1.0f32 / (kh * kw) as f32) / 127.0f32;
                    let w_data = vec![127i8 as u8; c * kh * kw];
                    let w_tid = graph.add_tensor(
                        format!("{}_avgp_w", graph.nodes[i].name),
                        vec![c, 1, kh, kw],
                        DType::Int8,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![ws; c],
                            zps: vec![0; c],
                        },
                        TensorRole::Constant,
                        Some(w_data),
                    );
                    let b_data = vec![0u8; c * 4];
                    let b_tid = graph.add_tensor(
                        format!("{}_avgp_b", graph.nodes[i].name),
                        vec![c],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![ws * in_scale; c],
                            zps: vec![0; c],
                        },
                        TensorRole::Constant,
                        Some(b_data),
                    );
                    graph.nodes[i].inputs = vec![x_id, w_tid, b_tid];
                    graph.nodes[i].op = GraphOp::Conv {
                        stride,
                        pads,
                        group: c as u32,
                        dilation: [1, 1],
                        act: ActKind::None,
                    };
                    changed = true;
                }
                _ => {}
            }
        }

        // Expand ResizeNearest(scale > 2, power of 2) into chained 2x ResizeNearest nodes in-place
        let has_large_resize = graph.nodes.iter().any(|n| {
            !n.dead
                && matches!(
                    n.op,
                    GraphOp::ResizeNearest { scale_h, scale_w }
                        if scale_h == scale_w && scale_h > 2 && scale_h.is_power_of_two()
                )
        });
        if has_large_resize {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 8);
            for n in old_nodes {
                if !n.dead {
                    if let GraphOp::ResizeNearest { scale_h, scale_w } = n.op {
                        if scale_h == scale_w && scale_h > 2 && scale_h.is_power_of_two() {
                            let steps = scale_h.trailing_zeros() as usize;
                            let mut cur_in = n.inputs[0];
                            let final_out = n.outputs[0];
                            let base_shape = graph.tensors[cur_in.0].shape.clone();
                            let dtype = graph.tensors[final_out.0].dtype;
                            let quant = graph.tensors[final_out.0].quant.clone();
                            for step in 0..steps {
                                let cur_out = if step + 1 == steps {
                                    final_out
                                } else {
                                    let factor = 1usize << (step + 1);
                                    let sh = vec![
                                        base_shape[0],
                                        base_shape[1],
                                        base_shape[2] * factor,
                                        base_shape[3] * factor,
                                    ];
                                    graph.add_tensor(
                                        format!("{}_x{}", n.name, factor),
                                        sh,
                                        dtype,
                                        quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    )
                                };
                                let id = NodeId(new_nodes.len());
                                new_nodes.push(GraphNode {
                                    id,
                                    name: format!("{}_step{}", n.name, step),
                                    op: GraphOp::ResizeNearest {
                                        scale_h: 2,
                                        scale_w: 2,
                                    },
                                    inputs: vec![cur_in],
                                    outputs: vec![cur_out],
                                    dead: false,
                                });
                                cur_in = cur_out;
                            }
                            changed = true;
                            continue;
                        }
                    }
                }
                let mut n = n;
                n.id = NodeId(new_nodes.len());
                new_nodes.push(n);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // Lower channel-axis Split(axis=1) into per-slice 1x1 identity Conv nodes.
        let has_split = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::Split { axis: 1, .. }));
        if has_split {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
            for n in old_nodes {
                if !n.dead {
                    if let GraphOp::Split { axis: 1, ref splits } = n.op {
                        let x_tid = n.inputs[0];
                        let x_shape = graph.tensors[x_tid.0].shape.clone();
                        if x_shape.len() == 4 {
                            let c_in = x_shape[1];
                            let in_scale = match &graph.tensors[x_tid.0].quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            let ws = 1.0f32 / 127.0f32;
                            let mut ch_off = 0usize;
                            for (si, (&c_out, &out_tid)) in
                                splits.iter().zip(n.outputs.iter()).enumerate()
                            {
                                let mut w_data = vec![0u8; c_out * c_in];
                                for c in 0..c_out {
                                    if ch_off + c < c_in {
                                        w_data[c * c_in + (ch_off + c)] = 127i8 as u8;
                                    }
                                }
                                let w_tid = graph.add_tensor(
                                    format!("{}_split{}_w", n.name, si),
                                    vec![c_out, c_in, 1, 1],
                                    DType::Int8,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![ws; c_out],
                                        zps: vec![0; c_out],
                                    },
                                    TensorRole::Constant,
                                    Some(w_data),
                                );
                                let b_tid = graph.add_tensor(
                                    format!("{}_split{}_b", n.name, si),
                                    vec![c_out],
                                    DType::Int32,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![in_scale * ws; c_out],
                                        zps: vec![0; c_out],
                                    },
                                    TensorRole::Constant,
                                    Some(vec![0u8; c_out * 4]),
                                );
                                let id = NodeId(new_nodes.len());
                                new_nodes.push(GraphNode {
                                    id,
                                    name: format!("{}_split{}", n.name, si),
                                    op: GraphOp::Conv {
                                        stride: [1, 1],
                                        pads: [0, 0, 0, 0],
                                        group: 1,
                                        dilation: [1, 1],
                                        act: ActKind::None,
                                    },
                                    inputs: vec![x_tid, w_tid, b_tid],
                                    outputs: vec![out_tid],
                                    dead: false,
                                });
                                ch_off += c_out;
                            }
                            changed = true;
                            continue;
                        }
                    }
                }
                let mut n = n;
                n.id = NodeId(new_nodes.len());
                new_nodes.push(n);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // Lower channel-axis ReduceSum(axis=1) into a 1x1 Conv with OC=1 and all-ones weights.
        let ids = graph.live_node_ids();
        for nid in ids {
            if let GraphOp::ReduceSum { axis: 1 } = graph.node(nid).op {
                let x_tid = graph.node(nid).inputs[0];
                let x_shape = graph.tensors[x_tid.0].shape.clone();
                if x_shape.len() == 4 {
                    let c_in = x_shape[1];
                    let in_scale = match &graph.tensors[x_tid.0].quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    let ws = 1.0f32 / 127.0f32;
                    let name = graph.node(nid).name.clone();
                    let w_tid = graph.add_tensor(
                        format!("{name}_rsum_w"),
                        vec![1, c_in, 1, 1],
                        DType::Int8,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![ws],
                            zps: vec![0],
                        },
                        TensorRole::Constant,
                        Some(vec![127i8 as u8; c_in]),
                    );
                    let b_tid = graph.add_tensor(
                        format!("{name}_rsum_b"),
                        vec![1],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![in_scale * ws],
                            zps: vec![0],
                        },
                        TensorRole::Constant,
                        Some(vec![0u8; 4]),
                    );
                    let node = graph.node_mut(nid);
                    node.op = GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::None,
                    };
                    node.inputs = vec![x_tid, w_tid, b_tid];
                    changed = true;
                }
            }
        }
        if changed {
            graph.rebuild_use_def();
        }

        Ok(changed)
    }
}

/// Lower any remaining unfused standalone activation (e.g. `Add -> Relu` or `Add -> Clip`)
/// into a 1x1 identity depthwise Conv with the target activation attached.
pub struct StandaloneActPass;

impl GraphPass for StandaloneActPass {
    fn name(&self) -> &'static str {
        "StandaloneAct"
    }

    fn run(&self, graph: &mut Graph, _target: &TargetSpec) -> Result<bool> {
        let mut changed = false;
        let ids = graph.live_node_ids();
        for nid in ids {
            let act = match graph.node(nid).op {
                GraphOp::Relu => ActKind::Relu,
                GraphOp::Gelu => ActKind::Gelu,
                GraphOp::Sigmoid => ActKind::Sigmoid,
                GraphOp::HardSigmoid { alpha, beta } => ActKind::hard_sigmoid(alpha, beta),
                GraphOp::Clip { min, max } => {
                    if min == 0.0 && max >= 1e6 {
                        ActKind::Relu
                    } else {
                        ActKind::clip(min, max)
                    }
                }
                GraphOp::LeakyRelu { alpha } => ActKind::leaky_relu(alpha),
                _ => continue,
            };
            let x_tid = graph.node(nid).inputs[0];
            let x_shape = graph.tensors[x_tid.0].shape.clone();
            if x_shape.len() != 4 && x_shape.len() != 3 {
                continue;
            }
            let c = x_shape[1];
            let in_scale = match &graph.tensors[x_tid.0].quant {
                QuantParam::PerTensor { scale, .. } => *scale,
                _ => 1.0,
            };
            let ws = 1.0f32 / 127.0f32;
            let name = graph.node(nid).name.clone();
            let w_tid = graph.add_tensor(
                format!("{name}_id_w"),
                vec![c, 1, 1, 1],
                DType::Int8,
                QuantParam::PerChannel {
                    axis: 0,
                    scales: vec![ws; c],
                    zps: vec![0; c],
                },
                TensorRole::Constant,
                Some(vec![127i8 as u8; c]),
            );
            let b_tid = graph.add_tensor(
                format!("{name}_id_b"),
                vec![c],
                DType::Int32,
                QuantParam::PerChannel {
                    axis: 0,
                    scales: vec![in_scale * ws; c],
                    zps: vec![0; c],
                },
                TensorRole::Constant,
                Some(vec![0u8; c * 4]),
            );
            let node = graph.node_mut(nid);
            node.op = GraphOp::Conv {
                stride: [1, 1],
                pads: [0, 0, 0, 0],
                group: c as u32,
                dilation: [1, 1],
                act,
            };
            node.inputs = vec![x_tid, w_tid, b_tid];
            changed = true;
        }
        if changed {
            graph.rebuild_use_def();
        }
        Ok(changed)
    }
}
