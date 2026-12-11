//! Graph canonicalization pass:
//! - Gemm -> 1x1 Pointwise Conv
//! - GlobalAvgPool -> full-spatial HxW Depthwise Conv
//! - AvgPool -> kh x kw Depthwise Conv
//! - ResizeNearest(scale=4 or 8) -> chained 2x ResizeNearest nodes

use crate::ir::graph::{
    ActKind, DType, Graph, GraphNode, GraphOp, NodeId, QuantParam, TensorId, TensorRole,
};
use crate::transformation::passes::GraphPass;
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

        // -1. Lower high-level extended GraphOps (`L2Norm`, `ChannelSubsample`, `MaxSigmoidAttn`,
        //     `DflHead`) into standard GraphOps before downstream canonicalization passes run.
        let has_ext = graph.nodes.iter().any(|n| {
            !n.dead
                && matches!(
                    n.op,
                    GraphOp::L2Norm
                        | GraphOp::ChannelSubsample { .. }
                        | GraphOp::MaxSigmoidAttn { .. }
                        | GraphOp::DflHead { .. }
                )
        });
        if has_ext {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
            for n in old_nodes {
                if n.dead {
                    new_nodes.push(n);
                    continue;
                }
                match n.op {
                    GraphOp::L2Norm => {
                        let x = n.inputs[0];
                        let y = n.outputs[0];
                        let x_sh = graph.tensors[x.0].shape.clone();
                        let c_in = x_sh[1];
                        let x_dtype = graph.tensors[x.0].dtype;
                        let x_sc = match &graph.tensors[x.0].quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0 / 127.0,
                        };
                        let x_max = (127.0 * x_sc).max(1e-3);
                        let sq_max = (x_max * x_max).max(1e-4);
                        let sq_sc = sq_max / 255.0;
                        let sq_q = QuantParam::PerTensor { scale: sq_sc, zp: -128 };
                        let sq_tid = graph.add_tensor(
                            format!("{}_sq", n.name),
                            x_sh.clone(),
                            x_dtype,
                            sq_q,
                            TensorRole::Intermediate,
                            None,
                        );
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_sq", n.name),
                            op: GraphOp::Mul,
                            inputs: vec![x, x],
                            outputs: vec![sq_tid],
                            dead: false,
                        });
                        let sum_max = (sq_max * (c_in as f32) * 0.25).max(1.0);
                        let inv_max = 4.0f32;
                        let ws = 1.0f32 / 127.0f32;
                        let w_tid = graph.add_tensor(
                            format!("{}_sum_w", n.name),
                            vec![1, c_in, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel { axis: 0, scales: vec![ws], zps: vec![0] },
                            TensorRole::Constant,
                            Some(vec![127i8 as u8; c_in]),
                        );
                        let b_tid = graph.add_tensor(
                            format!("{}_sum_b", n.name),
                            vec![1],
                            DType::Int32,
                            QuantParam::PerChannel { axis: 0, scales: vec![sq_sc * ws], zps: vec![0] },
                            TensorRole::Constant,
                            Some(vec![0u8; 4]),
                        );
                        let mut inv_sh = x_sh;
                        inv_sh[1] = 1;
                        let inv_tid = graph.add_tensor(
                            format!("{}_inv", n.name),
                            inv_sh,
                            x_dtype,
                            QuantParam::PerTensor { scale: inv_max / 255.0, zp: -128 },
                            TensorRole::Intermediate,
                            None,
                        );
                        graph.tensors[inv_tid.0].qmeta.pre_act_range =
                            Some(crate::ir::graph::ValueRange::new(0.0, sum_max));
                        graph.tensors[inv_tid.0].qmeta.calib_range =
                            Some(crate::ir::graph::ValueRange::new(0.0, inv_max));
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_rsqrt", n.name),
                            op: GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: 1,
                                dilation: [1, 1],
                                act: ActKind::rsqrt(1e-12),
                            },
                            inputs: vec![sq_tid, w_tid, b_tid],
                            outputs: vec![inv_tid],
                            dead: false,
                        });
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: n.name,
                            op: GraphOp::Mul,
                            inputs: vec![x, inv_tid],
                            outputs: vec![y],
                            dead: false,
                        });
                        changed = true;
                    }
                    GraphOp::ChannelSubsample { stride_c } => {
                        let x = n.inputs[0];
                        let y = n.outputs[0];
                        let ic = graph.tensors[x.0].shape[1];
                        let oc = graph.tensors[y.0].shape[1];
                        let in_scale = match &graph.tensors[x.0].quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let ws = 1.0f32 / 127.0f32;
                        let mut w_data = vec![0u8; oc * ic];
                        for o in 0..oc {
                            let src_c = o * stride_c;
                            if src_c < ic {
                                w_data[o * ic + src_c] = 127i8 as u8;
                            }
                        }
                        let w = graph.add_tensor(
                            format!("{}_w", n.name),
                            vec![oc, ic, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel { axis: 0, scales: vec![ws; oc], zps: vec![0; oc] },
                            TensorRole::Constant,
                            Some(w_data),
                        );
                        let b = graph.add_tensor(
                            format!("{}_b", n.name),
                            vec![oc],
                            DType::Int32,
                            QuantParam::PerChannel { axis: 0, scales: vec![in_scale * ws; oc], zps: vec![0; oc] },
                            TensorRole::Constant,
                            Some(vec![0u8; oc * 4]),
                        );
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: n.name,
                            op: GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: 1,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            inputs: vec![x, w, b],
                            outputs: vec![y],
                            dead: false,
                        });
                        changed = true;
                    }
                    GraphOp::MaxSigmoidAttn { m_heads, c_head, n_text, h, w } => {
                        let feat = n.inputs[0];
                        let guide = n.inputs[1];
                        let y = n.outputs[0];
                        let f_dtype = graph.tensors[feat.0].dtype;
                        let f_quant = graph.tensors[feat.0].quant.clone();
                        let g_quant = graph.tensors[guide.0].quant.clone();
                        let y_quant = graph.tensors[y.0].quant.clone();
                        let mut f_heads = Vec::with_capacity(m_heads);
                        let mut g_heads = Vec::with_capacity(m_heads);
                        for mi in 0..m_heads {
                            f_heads.push(graph.add_tensor(format!("{}_fh{mi}", n.name), vec![1, c_head, h, w], f_dtype, f_quant.clone(), TensorRole::Intermediate, None));
                            g_heads.push(graph.add_tensor(format!("{}_gh{mi}", n.name), vec![1, c_head, n_text], f_dtype, g_quant.clone(), TensorRole::Intermediate, None));
                        }
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_fsplit", n.name),
                            op: GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] },
                            inputs: vec![feat],
                            outputs: f_heads.clone(),
                            dead: false,
                        });
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_gsplit", n.name),
                            op: GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] },
                            inputs: vec![guide],
                            outputs: g_heads.clone(),
                            dead: false,
                        });
                        let mut max_outs = Vec::with_capacity(m_heads);
                        for mi in 0..m_heads {
                            let mm_out = graph.add_tensor(format!("{}_mm{mi}", n.name), vec![1, n_text, h, w], f_dtype, y_quant.clone(), TensorRole::Intermediate, None);
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_mm{mi}", n.name),
                                op: GraphOp::MatMul { trans_a: true, trans_b: false, scale_mul: 1.0 },
                                inputs: vec![g_heads[mi], f_heads[mi]],
                                outputs: vec![mm_out],
                                dead: false,
                            });
                            let mx_out = graph.add_tensor(format!("{}_mx{mi}", n.name), vec![1, 1, h, w], f_dtype, y_quant.clone(), TensorRole::Intermediate, None);
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_mx{mi}", n.name),
                                op: GraphOp::ReduceMax { axis: 1 },
                                inputs: vec![mm_out],
                                outputs: vec![mx_out],
                                dead: false,
                            });
                            max_outs.push(mx_out);
                        }
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: n.name,
                            op: GraphOp::Concat { axis: 1 },
                            inputs: max_outs,
                            outputs: vec![y],
                            dead: false,
                        });
                        changed = true;
                    }
                    GraphOp::DflHead { n_groups, n_bins, w_vals, h, w } => {
                        let x = n.inputs[0];
                        let y = n.outputs[0];
                        let dtype = graph.tensors[x.0].dtype;
                        let x_quant = graph.tensors[x.0].quant.clone();
                        let y_quant = graph.tensors[y.0].quant.clone();
                        let sm_quant = QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 };
                        let mut g_ins = Vec::with_capacity(n_groups);
                        for gi in 0..n_groups {
                            g_ins.push(graph.add_tensor(format!("{}_g{gi}", n.name), vec![1, n_bins, h, w], dtype, x_quant.clone(), TensorRole::Intermediate, None));
                        }
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_split", n.name),
                            op: GraphOp::Split { axis: 1, splits: vec![n_bins; n_groups] },
                            inputs: vec![x],
                            outputs: g_ins.clone(),
                            dead: false,
                        });
                        let w_max = w_vals.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                        let ws = w_max / 127.0;
                        let w_q: Vec<u8> = w_vals.iter().map(|&v| (v / ws).round().clamp(-127.0, 127.0) as i8 as u8).collect();
                        let mut g_outs = Vec::with_capacity(n_groups);
                        for gi in 0..n_groups {
                            let sm_out = graph.add_tensor(format!("{}_sm{gi}", n.name), vec![1, n_bins, h, w], dtype, sm_quant.clone(), TensorRole::Intermediate, None);
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm{gi}", n.name),
                                op: GraphOp::Softmax { axis: 1 },
                                inputs: vec![g_ins[gi]],
                                outputs: vec![sm_out],
                                dead: false,
                            });
                            let w_tid = graph.add_tensor(format!("{}_w{gi}", n.name), vec![1, n_bins, 1, 1], DType::Int8, QuantParam::PerChannel { axis: 0, scales: vec![ws], zps: vec![0] }, TensorRole::Constant, Some(w_q.clone()));
                            let b_tid = graph.add_tensor(format!("{}_b{gi}", n.name), vec![1], DType::Int32, QuantParam::PerChannel { axis: 0, scales: vec![(1.0 / 255.0) * ws], zps: vec![0] }, TensorRole::Constant, Some(vec![0u8; 4]));
                            let go = graph.add_tensor(format!("{}_o{gi}", n.name), vec![1, 1, h, w], dtype, y_quant.clone(), TensorRole::Intermediate, None);
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_proj{gi}", n.name),
                                op: GraphOp::Conv { stride: [1, 1], pads: [0, 0, 0, 0], group: 1, dilation: [1, 1], act: ActKind::None },
                                inputs: vec![sm_out, w_tid, b_tid],
                                outputs: vec![go],
                                dead: false,
                            });
                            g_outs.push(go);
                        }
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: n.name,
                            op: GraphOp::Concat { axis: 1 },
                            inputs: g_outs,
                            outputs: vec![y],
                            dead: false,
                        });
                        changed = true;
                    }
                    _ => new_nodes.push(n),
                }
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // 0. Lower GraphOp::LayerNorm (channel-axis) into:
        //    mu = ReduceMean(x, 1) -> xc = Sub(x, mu) -> sq = Mul(xc, xc)
        //    -> inv_std = Conv1x1(sq, 1/C, act=Rsqrt{eps}) -> norm = Mul(xc, inv_std)
        //    -> y = DWConv1x1(norm, gamma, beta).
        let has_ln = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::LayerNorm { .. }));
        if has_ln {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
            for n in old_nodes {
                if !n.dead {
                    if let GraphOp::LayerNorm { eps, var_max } = n.op {
                        let x_tid = n.inputs[0];
                        let g_tid = n.inputs[1];
                        let b_tid = n.inputs[2];
                        let final_out = n.outputs[0];
                        let x_sh = graph.tensors[x_tid.0].shape.clone();
                        let x_dtype = graph.tensors[x_tid.0].dtype;
                        let x_quant = graph.tensors[x_tid.0].quant.clone();
                        let c_dim = x_sh[1];
                        let mut one_sh = x_sh.clone();
                        one_sh[1] = 1;

                        let (x_sc, _x_zp) = match x_quant {
                            QuantParam::PerTensor { scale, zp } => (scale.max(1e-6), zp),
                            _ => (1.0 / 127.0, 0),
                        };
                        // Scale-invariant LayerNorm variance & inverse-std quantization:
                        // `xc` spans [-xc_max, +xc_max] (so `xc^2` spans [0, sq_max]), `var = mean(xc^2)`
                        // spans [0, sq_max / 8] (covering dense high-variance maps like std=66 in neck.3
                        // as well as outlier-heavy Transformer streams), and `inv_std = 1/sqrt(var + eps)`
                        // scales inversely with `xc_max` (`32 / xc_max`) so INT8 keeps full dynamic range
                        // regardless of input magnitude.
                        let xc_max = (127.0 * x_sc * 1.25).max(1e-3);
                        let xc_sc = xc_max / 127.0;
                        let xc_quant = QuantParam::PerTensor { scale: xc_sc, zp: 0 };
                        let sq_max = (xc_max * xc_max).max(1e-6);
                        let sq_sc = sq_max / 255.0;
                        let sq_quant = QuantParam::PerTensor {
                            scale: sq_sc,
                            zp: -128,
                        };
                        let rsqrt_x_max = var_max
                            .map(|vm| vm.clamp((sq_max / 256.0).max(1e-6), sq_max))
                            .unwrap_or_else(|| (sq_max / 8.0).max(1e-6))
                            .max(1e-6);
                        let rsqrt_y_max = (96.0 / xc_max)
                            .min(1.0 / eps.max(1e-12).sqrt())
                            .max(1e-4);
                        let inv_sc = rsqrt_y_max / 255.0;
                        let inv_quant = QuantParam::PerTensor {
                            scale: inv_sc,
                            zp: -128,
                        };
                        // Normalized z-score `norm = (x - mu) / std` can reach `sqrt(C)` on
                        // Transformer massive-activation channels (e.g. CLIP ViT-B/32 C=768 hits
                        // -25.87; Whisper C=512 hits -16.24). Scale `norm_max` with `sqrt(C)` so
                        // dominant channels are never clipped.
                        let norm_max = (c_dim as f32).sqrt().clamp(12.0, 28.0);
                        let norm_sc = norm_max / 127.0;
                        let norm_quant = QuantParam::PerTensor {
                            scale: norm_sc,
                            zp: 0,
                        };

                        // 1. mu = ReduceMean(x, axis=1)
                        let mu_tid = graph.add_tensor(
                            format!("{}_ln_mu", n.name),
                            one_sh.clone(),
                            x_dtype,
                            x_quant.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_ln_mu", n.name),
                            op: GraphOp::ReduceMean { axis: 1 },
                            inputs: vec![x_tid],
                            outputs: vec![mu_tid],
                            dead: false,
                        });

                        // 2. xc = Sub(x, mu)
                        let xc_tid = graph.add_tensor(
                            format!("{}_ln_xc", n.name),
                            x_sh.clone(),
                            x_dtype,
                            xc_quant,
                            TensorRole::Intermediate,
                            None,
                        );
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_ln_xc", n.name),
                            op: GraphOp::Sub,
                            inputs: vec![x_tid, mu_tid],
                            outputs: vec![xc_tid],
                            dead: false,
                        });

                        // 3 & 4. Compute inv_std = 1 / sqrt(mean(xc^2) + eps).
                        // When `sq_max > 64` (Transformer outlier channels, e.g. xc = -34 -> xc^2 = 1156),
                        // a single INT8 `sq` tensor would quantize all normal channels (xc^2 < 5) to zero!
                        // Split `xc^2 = min(xc^2, T) + max(xc^2 - T, 0)` into low-range (`Mul` saturated at T)
                        // and high-range (`DWConv + SquareExcess` LUT), average each via 1x1 Conv, add the
                        // two 1-channel variance streams, and apply `Rsqrt` LUT.
                        let inv_tid = graph.add_tensor(
                            format!("{}_ln_inv", n.name),
                            one_sh.clone(),
                            x_dtype,
                            inv_quant,
                            TensorRole::Intermediate,
                            None,
                        );
                        let mean_ws = 1.0f32 / (127.0 * c_dim as f32);
                        if sq_max > 64.0 {
                            let thresh = (sq_max / 64.0).max(1.0);
                            let sq_lo_sc = thresh / 255.0;
                            let sq_lo_q = QuantParam::PerTensor {
                                scale: sq_lo_sc,
                                zp: -128,
                            };
                            let sq_lo_tid = graph.add_tensor(
                                format!("{}_ln_sq_lo", n.name),
                                x_sh.clone(),
                                x_dtype,
                                sq_lo_q,
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_sq_lo", n.name),
                                op: GraphOp::Mul,
                                inputs: vec![xc_tid, xc_tid],
                                outputs: vec![sq_lo_tid],
                                dead: false,
                            });

                            let vw_lo_tid = graph.add_tensor(
                                format!("{}_ln_vlo_w", n.name),
                                vec![1, c_dim, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![mean_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8; c_dim]),
                            );
                            let vb_lo_tid = graph.add_tensor(
                                format!("{}_ln_vlo_b", n.name),
                                vec![1],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![sq_lo_sc * mean_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; 4]),
                            );
                            let var_lo_tid = graph.add_tensor(
                                format!("{}_ln_var_lo", n.name),
                                one_sh.clone(),
                                x_dtype,
                                QuantParam::PerTensor {
                                    scale: thresh / 255.0,
                                    zp: -128,
                                },
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_var_lo", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                inputs: vec![sq_lo_tid, vw_lo_tid, vb_lo_tid],
                                outputs: vec![var_lo_tid],
                                dead: false,
                            });

                            // High-range sq_hi = max(xc^2 - T, 0) via 1x1 DWConv + SquareExcess LUT
                            let id_ws = 1.0f32 / 127.0;
                            let hi_w_tid = graph.add_tensor(
                                format!("{}_ln_sqhi_w", n.name),
                                vec![c_dim, 1, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![id_ws; c_dim],
                                    zps: vec![0; c_dim],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8; c_dim]),
                            );
                            let hi_b_tid = graph.add_tensor(
                                format!("{}_ln_sqhi_b", n.name),
                                vec![c_dim],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![xc_sc * id_ws; c_dim],
                                    zps: vec![0; c_dim],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; c_dim * 4]),
                            );
                            let sq_hi_tid = graph.add_tensor(
                                format!("{}_ln_sq_hi", n.name),
                                x_sh.clone(),
                                x_dtype,
                                sq_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.tensors[sq_hi_tid.0].qmeta.pre_act_range =
                                Some(crate::ir::graph::ValueRange::new(-xc_max, xc_max));
                            graph.tensors[sq_hi_tid.0].qmeta.calib_range =
                                Some(crate::ir::graph::ValueRange::new(0.0, sq_max));
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_sq_hi", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: c_dim as u32,
                                    dilation: [1, 1],
                                    act: ActKind::square_excess(thresh),
                                },
                                inputs: vec![xc_tid, hi_w_tid, hi_b_tid],
                                outputs: vec![sq_hi_tid],
                                dead: false,
                            });

                            let vw_hi_tid = graph.add_tensor(
                                format!("{}_ln_vhi_w", n.name),
                                vec![1, c_dim, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![mean_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8; c_dim]),
                            );
                            let vb_hi_tid = graph.add_tensor(
                                format!("{}_ln_vhi_b", n.name),
                                vec![1],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![sq_sc * mean_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; 4]),
                            );
                            let var_hi_tid = graph.add_tensor(
                                format!("{}_ln_var_hi", n.name),
                                one_sh.clone(),
                                x_dtype,
                                QuantParam::PerTensor {
                                    scale: rsqrt_x_max / 255.0,
                                    zp: -128,
                                },
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_var_hi", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                inputs: vec![sq_hi_tid, vw_hi_tid, vb_hi_tid],
                                outputs: vec![var_hi_tid],
                                dead: false,
                            });

                            let var_sc = rsqrt_x_max / 255.0;
                            let var_tid = graph.add_tensor(
                                format!("{}_ln_var", n.name),
                                one_sh.clone(),
                                x_dtype,
                                QuantParam::PerTensor {
                                    scale: var_sc,
                                    zp: -128,
                                },
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_var", n.name),
                                op: GraphOp::Add,
                                inputs: vec![var_hi_tid, var_lo_tid],
                                outputs: vec![var_tid],
                                dead: false,
                            });

                            let rs_w_tid = graph.add_tensor(
                                format!("{}_ln_rs_w", n.name),
                                vec![1, 1, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![id_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8]),
                            );
                            let rs_b_tid = graph.add_tensor(
                                format!("{}_ln_rs_b", n.name),
                                vec![1],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![var_sc * id_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; 4]),
                            );
                            graph.tensors[inv_tid.0].qmeta.pre_act_range =
                                Some(crate::ir::graph::ValueRange::new(0.0, rsqrt_x_max));
                            graph.tensors[inv_tid.0].qmeta.calib_range =
                                Some(crate::ir::graph::ValueRange::new(0.0, rsqrt_y_max));
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_inv", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::rsqrt(eps),
                                },
                                inputs: vec![var_tid, rs_w_tid, rs_b_tid],
                                outputs: vec![inv_tid],
                                dead: false,
                            });
                        } else {
                            // Small-range LayerNorm: single INT8 sq = Mul(xc, xc) suffices.
                            let sq_tid = graph.add_tensor(
                                format!("{}_ln_sq", n.name),
                                x_sh.clone(),
                                x_dtype,
                                sq_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_sq", n.name),
                                op: GraphOp::Mul,
                                inputs: vec![xc_tid, xc_tid],
                                outputs: vec![sq_tid],
                                dead: false,
                            });

                            let vw_tid = graph.add_tensor(
                                format!("{}_ln_var_w", n.name),
                                vec![1, c_dim, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![mean_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8; c_dim]),
                            );
                            let vb_tid = graph.add_tensor(
                                format!("{}_ln_var_b", n.name),
                                vec![1],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![sq_sc * mean_ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; 4]),
                            );
                            graph.tensors[inv_tid.0].qmeta.pre_act_range =
                                Some(crate::ir::graph::ValueRange::new(0.0, rsqrt_x_max));
                            graph.tensors[inv_tid.0].qmeta.calib_range =
                                Some(crate::ir::graph::ValueRange::new(0.0, rsqrt_y_max));
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ln_inv", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::rsqrt(eps),
                                },
                                inputs: vec![sq_tid, vw_tid, vb_tid],
                                outputs: vec![inv_tid],
                                dead: false,
                            });
                        }

                        // 5. norm = Mul(xc, inv_std)
                        let norm_tid = graph.add_tensor(
                            format!("{}_ln_norm", n.name),
                            x_sh.clone(),
                            x_dtype,
                            norm_quant,
                            TensorRole::Intermediate,
                            None,
                        );
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_ln_norm", n.name),
                            op: GraphOp::Mul,
                            inputs: vec![xc_tid, inv_tid],
                            outputs: vec![norm_tid],
                            dead: false,
                        });

                        // 6. y = DWConv1x1(norm, gamma, beta)
                        let gamma_f: Vec<f32> = graph.tensors[g_tid.0]
                            .const_data
                            .as_deref()
                            .unwrap_or(&[])
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let beta_f: Vec<f32> = graph.tensors[b_tid.0]
                            .const_data
                            .as_deref()
                            .unwrap_or(&[])
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let mut gw_q = vec![0u8; c_dim];
                        let mut gw_sc = vec![0.0f32; c_dim];
                        let mut gb_bytes = Vec::with_capacity(c_dim * 4);
                        for c in 0..c_dim {
                            let g = *gamma_f.get(c).unwrap_or(&1.0);
                            let b = *beta_f.get(c).unwrap_or(&0.0);
                            let sc = (g.abs() / 127.0).max(1e-7);
                            gw_sc[c] = sc;
                            gw_q[c] = (g / sc).round().clamp(-127.0, 127.0) as i8 as u8;
                            let bi = (b as f64 / ((norm_sc as f64) * (sc as f64))).round() as i32;
                            gb_bytes.extend_from_slice(&bi.to_le_bytes());
                        }
                        let dw_w_tid = graph.add_tensor(
                            format!("{}_ln_dw_w", n.name),
                            vec![c_dim, 1, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: gw_sc.clone(),
                                zps: vec![0; c_dim],
                            },
                            TensorRole::Constant,
                            Some(gw_q),
                        );
                        let dw_b_tid = graph.add_tensor(
                            format!("{}_ln_dw_b", n.name),
                            vec![c_dim],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: gw_sc.iter().map(|&s| norm_sc * s).collect(),
                                zps: vec![0; c_dim],
                            },
                            TensorRole::Constant,
                            Some(gb_bytes),
                        );
                        new_nodes.push(GraphNode {
                            id: NodeId(new_nodes.len()),
                            name: format!("{}_ln_affine", n.name),
                            op: GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: c_dim as u32,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            inputs: vec![norm_tid, dw_w_tid, dw_b_tid],
                            outputs: vec![final_out],
                            dead: false,
                        });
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

        // 0a-pre. Batch contiguous independent `Softmax { axis: 1 }` heads (e.g. MHA Attention
        // [1, C, L] x H) into a single `SpatialConcat -> Softmax -> SpatialSlice` group so all H
        // heads share one ReduceMax + Sub + Exp + ReduceSum/Recip + Mul pipeline.
        {
            let has_sm1 = graph
                .nodes
                .iter()
                .any(|n| !n.dead && matches!(n.op, GraphOp::Softmax { axis: 1 }));
            if has_sm1 {
                let old_nodes = std::mem::take(&mut graph.nodes);
                let mut new_nodes = Vec::with_capacity(old_nodes.len() + 16);
                let mut i = 0usize;
                while i < old_nodes.len() {
                    let is_batchable = |node: &GraphNode, g: &Graph| -> Option<(usize, usize)> {
                        if node.dead || !matches!(node.op, GraphOp::Softmax { axis: 1 }) {
                            return None;
                        }
                        let x_sh = &g.tensors[node.inputs[0].0].shape;
                        if x_sh.len() == 3 && x_sh[0] == 1 && x_sh[2] <= 2048 {
                            Some((x_sh[1], x_sh[2]))
                        } else if x_sh.len() == 4 && x_sh[0] == 1 && x_sh[2] == 1 && x_sh[3] <= 2048 {
                            Some((x_sh[1], x_sh[3]))
                        } else {
                            None
                        }
                    };
                    if let Some((c0, l0)) = is_batchable(&old_nodes[i], graph) {
                        let x0_t = &graph.tensors[old_nodes[i].inputs[0].0];
                        let y0_t = &graph.tensors[old_nodes[i].outputs[0].0];
                        let x0_dtype = x0_t.dtype;
                        let x0_quant = x0_t.quant.clone();
                        let y0_dtype = y0_t.dtype;
                        let y0_quant = y0_t.quant.clone();

                        let mut j = i + 1;
                        let mut tot_l = l0;
                        let mut seen_outs = vec![old_nodes[i].outputs[0]];
                        while j < old_nodes.len() {
                            let Some((cj, lj)) = is_batchable(&old_nodes[j], graph) else {
                                break;
                            };
                            let xj_t = &graph.tensors[old_nodes[j].inputs[0].0];
                            let yj_t = &graph.tensors[old_nodes[j].outputs[0].0];
                            if cj != c0
                                || tot_l + lj > 2048
                                || xj_t.dtype != x0_dtype
                                || xj_t.quant != x0_quant
                                || yj_t.dtype != y0_dtype
                                || yj_t.quant != y0_quant
                                || seen_outs.contains(&old_nodes[j].inputs[0])
                            {
                                break;
                            }
                            tot_l += lj;
                            seen_outs.push(old_nodes[j].outputs[0]);
                            j += 1;
                        }

                        if j - i >= 2 {
                            let base_name = old_nodes[i].name.clone();
                            let in_tids: Vec<TensorId> =
                                old_nodes[i..j].iter().map(|n| n.inputs[0]).collect();
                            let out_tids: Vec<TensorId> =
                                old_nodes[i..j].iter().map(|n| n.outputs[0]).collect();
                            let lens: Vec<usize> = old_nodes[i..j]
                                .iter()
                                .map(|n| is_batchable(n, graph).unwrap().1)
                                .collect();

                            let cat_tid = graph.add_tensor(
                                format!("{base_name}_bcat"),
                                vec![1, c0, tot_l],
                                x0_dtype,
                                x0_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{base_name}_bcat"),
                                op: GraphOp::Concat { axis: 2 },
                                inputs: in_tids,
                                outputs: vec![cat_tid],
                                dead: false,
                            });

                            let sm_tid = graph.add_tensor(
                                format!("{base_name}_bsm"),
                                vec![1, c0, tot_l],
                                y0_dtype,
                                y0_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{base_name}_bsm"),
                                op: GraphOp::Softmax { axis: 1 },
                                inputs: vec![cat_tid],
                                outputs: vec![sm_tid],
                                dead: false,
                            });

                            let mut off = 0u32;
                            for (hi, (&ot, &lh)) in out_tids.iter().zip(lens.iter()).enumerate() {
                                new_nodes.push(GraphNode {
                                    id: NodeId(new_nodes.len()),
                                    name: format!("{base_name}_bslice_{hi}"),
                                    op: GraphOp::SpatialSlice {
                                        start: off,
                                        len: lh as u32,
                                    },
                                    inputs: vec![sm_tid],
                                    outputs: vec![ot],
                                    dead: false,
                                });
                                off += lh as u32;
                            }
                            changed = true;
                            i = j;
                            continue;
                        }
                    }
                    let mut n = old_nodes[i].clone();
                    n.id = NodeId(new_nodes.len());
                    new_nodes.push(n);
                    i += 1;
                }
                graph.nodes = new_nodes;
                graph.rebuild_use_def();
            }
        }

        // 0a. Lower GraphOp::Softmax into ReduceMax -> Sub -> Exp LUT -> ReduceSum/AvgPool + Recip LUT -> Mul.
        let has_softmax = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::Softmax { .. }));
        if has_softmax {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
            // Group contiguous independent `Softmax { axis: 1 }` heads by stage
            // (all ReduceMax+Sub -> all Exp -> all Recip -> all Mul) so `LutCanonicalizePass`
            // deduplicates Exp/Recip LutInit across all heads (16 -> 2 LutInits per block).
            let mut sm_pre: Vec<GraphNode> = Vec::new();
            let mut sm_exp: Vec<GraphNode> = Vec::new();
            let mut sm_inv: Vec<GraphNode> = Vec::new();
            let mut sm_mul: Vec<GraphNode> = Vec::new();
            let flush_sm = |new_nodes: &mut Vec<GraphNode>,
                            sm_pre: &mut Vec<GraphNode>,
                            sm_exp: &mut Vec<GraphNode>,
                            sm_inv: &mut Vec<GraphNode>,
                            sm_mul: &mut Vec<GraphNode>| {
                for buf in [sm_pre, sm_exp, sm_inv, sm_mul] {
                    for mut gn in buf.drain(..) {
                        gn.id = NodeId(new_nodes.len());
                        new_nodes.push(gn);
                    }
                }
            };
            for n in old_nodes {
                if !n.dead {
                    if let GraphOp::Softmax { axis } = n.op {
                        let x_tid = n.inputs[0];
                        let final_out = n.outputs[0];
                        let x_sh = graph.tensors[x_tid.0].shape.clone();
                        let x_dtype = graph.tensors[x_tid.0].dtype;
                        let x_quant = graph.tensors[x_tid.0].quant.clone();
                        let sub_quant = QuantParam::PerTensor {
                            scale: 12.0f32 / 255.0f32,
                            zp: 127,
                        };
                        let exp_quant = QuantParam::PerTensor {
                            scale: 1.0f32 / 255.0f32,
                            zp: -128,
                        };
                        let sub_sc = 12.0f32 / 255.0f32;
                        let exp_sc = 1.0f32 / 255.0f32;
                        let ws = 1.0f32 / 127.0f32;

                        if (x_sh.len() == 4 || x_sh.len() == 3) && axis == 1 {
                            let c_dim = x_sh[1];
                            let mut one_sh = x_sh.clone();
                            one_sh[1] = 1;

                            // 1. m = ReduceMax(x, axis=1)
                            let m_tid = graph.add_tensor(
                                format!("{}_sm_max", n.name),
                                one_sh.clone(),
                                x_dtype,
                                x_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            sm_pre.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_max", n.name),
                                op: GraphOp::ReduceMax { axis: 1 },
                                inputs: vec![x_tid],
                                outputs: vec![m_tid],
                                dead: false,
                            });

                            // 2. d = Sub(x, m) in [-12, 0]
                            let d_tid = graph.add_tensor(
                                format!("{}_sm_sub", n.name),
                                x_sh.clone(),
                                x_dtype,
                                sub_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            sm_pre.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_sub", n.name),
                                op: GraphOp::Sub,
                                inputs: vec![x_tid, m_tid],
                                outputs: vec![d_tid],
                                dead: false,
                            });

                            // 3. e = Exp(d) via 1x1 DWConv + Exp LUT -> [0, 1]
                            let ew_tid = graph.add_tensor(
                                format!("{}_sm_exp_w", n.name),
                                vec![c_dim, 1, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![ws; c_dim],
                                    zps: vec![0; c_dim],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8; c_dim]),
                            );
                            let eb_tid = graph.add_tensor(
                                format!("{}_sm_exp_b", n.name),
                                vec![c_dim],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![sub_sc * ws; c_dim],
                                    zps: vec![0; c_dim],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; c_dim * 4]),
                            );
                            let e_tid = graph.add_tensor(
                                format!("{}_sm_exp", n.name),
                                x_sh.clone(),
                                x_dtype,
                                exp_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            sm_exp.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_exp", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: c_dim as u32,
                                    dilation: [1, 1],
                                    act: ActKind::Exp,
                                },
                                inputs: vec![d_tid, ew_tid, eb_tid],
                                outputs: vec![e_tid],
                                dead: false,
                            });

                            // 4. inv_s = Recip(ReduceSum(e, axis=1)) via 1x1 Conv [1, C, 1, 1] + Recip LUT
                            let sw_tid = graph.add_tensor(
                                format!("{}_sm_sum_w", n.name),
                                vec![1, c_dim, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8; c_dim]),
                            );
                            let sb_tid = graph.add_tensor(
                                format!("{}_sm_sum_b", n.name),
                                vec![1],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![exp_sc * ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; 4]),
                            );
                            let inv_tid = graph.add_tensor(
                                format!("{}_sm_inv", n.name),
                                one_sh,
                                x_dtype,
                                exp_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            graph.tensors[inv_tid.0].qmeta.pre_act_range =
                                Some(crate::ir::graph::ValueRange::new(0.0, c_dim as f32));
                            graph.tensors[inv_tid.0].qmeta.calib_range =
                                Some(crate::ir::graph::ValueRange::new(0.0, 1.0));
                            sm_inv.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_inv", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::recip(1.0),
                                },
                                inputs: vec![e_tid, sw_tid, sb_tid],
                                outputs: vec![inv_tid],
                                dead: false,
                            });

                            // 5. y = Mul(e, inv_s)
                            sm_mul.push(GraphNode {
                                id: NodeId(0),
                                name: format!("{}_sm_mul", n.name),
                                op: GraphOp::Mul,
                                inputs: vec![e_tid, inv_tid],
                                outputs: vec![final_out],
                                dead: false,
                            });
                            changed = true;
                            continue;
                        } else if (x_sh.len() == 3 && axis == 2)
                            || (x_sh.len() == 4 && axis == 3 && x_sh[2] == 1)
                        {
                            flush_sm(&mut new_nodes, &mut sm_pre, &mut sm_exp, &mut sm_inv, &mut sm_mul);
                            // Full-spatial Softmax over S (3D [1, C, S] or 4D [1, C, 1, W]).
                            let c_dim = x_sh[1];
                            let (h_dim, w_dim) = if x_sh.len() == 3 {
                                let (h, w) = crate::transformation::lowering::graph_to_engine::factor_spatial_len(x_sh[2]);
                                (h as usize, w as usize)
                            } else {
                                (1usize, x_sh[3])
                            };
                            let s_tot = h_dim * w_dim;
                            let fh = factor_dim(h_dim);
                            let fw = factor_dim(w_dim);
                            let steps = fh.len().max(fw.len());

                            // 1. m = MaxPool pyramid -> [1, C, 1, 1]
                            let mut cur_m = x_tid;
                            let mut cur_h = h_dim;
                            let mut cur_w = w_dim;
                            for step in 0..steps {
                                let kh = *fh.get(step).unwrap_or(&1);
                                let kw = *fw.get(step).unwrap_or(&1);
                                cur_h /= kh;
                                cur_w /= kw;
                                let next_m = graph.add_tensor(
                                    format!("{}_sm_mp{step}", n.name),
                                    vec![1, c_dim, cur_h, cur_w],
                                    x_dtype,
                                    x_quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                new_nodes.push(GraphNode {
                                    id: NodeId(new_nodes.len()),
                                    name: format!("{}_sm_mp{step}", n.name),
                                    op: GraphOp::MaxPool {
                                        kernel: [kh as u32, kw as u32],
                                        stride: [kh as u32, kw as u32],
                                        pads: [0, 0, 0, 0],
                                    },
                                    inputs: vec![cur_m],
                                    outputs: vec![next_m],
                                    dead: false,
                                });
                                cur_m = next_m;
                            }

                            // 2. d = Sub(x, m) (PerChannel broadcast!)
                            let d_tid = graph.add_tensor(
                                format!("{}_sm_sub", n.name),
                                vec![1, c_dim, h_dim, w_dim],
                                x_dtype,
                                sub_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm_sub", n.name),
                                op: GraphOp::Sub,
                                inputs: vec![x_tid, cur_m],
                                outputs: vec![d_tid],
                                dead: false,
                            });

                            // 3. e = DWConv1x1(d, Exp)
                            let ew_tid = graph.add_tensor(
                                format!("{}_sm_exp_w", n.name),
                                vec![c_dim, 1, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![ws; c_dim],
                                    zps: vec![0; c_dim],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8; c_dim]),
                            );
                            let eb_tid = graph.add_tensor(
                                format!("{}_sm_exp_b", n.name),
                                vec![c_dim],
                                DType::Int32,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![sub_sc * ws; c_dim],
                                    zps: vec![0; c_dim],
                                },
                                TensorRole::Constant,
                                Some(vec![0u8; c_dim * 4]),
                            );
                            let e_tid = graph.add_tensor(
                                format!("{}_sm_exp", n.name),
                                vec![1, c_dim, h_dim, w_dim],
                                x_dtype,
                                exp_quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm_exp", n.name),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: c_dim as u32,
                                    dilation: [1, 1],
                                    act: ActKind::Exp,
                                },
                                inputs: vec![d_tid, ew_tid, eb_tid],
                                outputs: vec![e_tid],
                                dead: false,
                            });

                            // 4. AvgPool pyramid -> final DWConv fused with Recip(1.0, S)
                            let mut cur_s = e_tid;
                            let mut sh_cur = h_dim;
                            let mut sw_cur = w_dim;
                            for step in 0..steps {
                                let kh = *fh.get(step).unwrap_or(&1);
                                let kw = *fw.get(step).unwrap_or(&1);
                                sh_cur /= kh;
                                sw_cur /= kw;
                                let is_last = step + 1 == steps;
                                let next_s = graph.add_tensor(
                                    format!("{}_sm_ap{step}", n.name),
                                    vec![1, c_dim, sh_cur, sw_cur],
                                    x_dtype,
                                    exp_quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                if is_last {
                                    let aws = (1.0f32 / (kh * kw) as f32) / 127.0f32;
                                    let aw_tid = graph.add_tensor(
                                        format!("{}_sm_ap{step}_w", n.name),
                                        vec![c_dim, 1, kh, kw],
                                        DType::Int8,
                                        QuantParam::PerChannel {
                                            axis: 0,
                                            scales: vec![aws; c_dim],
                                            zps: vec![0; c_dim],
                                        },
                                        TensorRole::Constant,
                                        Some(vec![127i8 as u8; c_dim * kh * kw]),
                                    );
                                    let ab_tid = graph.add_tensor(
                                        format!("{}_sm_ap{step}_b", n.name),
                                        vec![c_dim],
                                        DType::Int32,
                                        QuantParam::PerChannel {
                                            axis: 0,
                                            scales: vec![exp_sc * aws; c_dim],
                                            zps: vec![0; c_dim],
                                        },
                                        TensorRole::Constant,
                                        Some(vec![0u8; c_dim * 4]),
                                    );
                                    graph.tensors[next_s.0].qmeta.pre_act_range =
                                        Some(crate::ir::graph::ValueRange::new(0.0, 1.0));
                                    graph.tensors[next_s.0].qmeta.calib_range =
                                        Some(crate::ir::graph::ValueRange::new(0.0, 1.0));
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_sm_inv", n.name),
                                        op: GraphOp::Conv {
                                            stride: [kh as u32, kw as u32],
                                            pads: [0, 0, 0, 0],
                                            group: c_dim as u32,
                                            dilation: [1, 1],
                                            act: ActKind::recip(s_tot as f32),
                                        },
                                        inputs: vec![cur_s, aw_tid, ab_tid],
                                        outputs: vec![next_s],
                                        dead: false,
                                    });
                                } else {
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_sm_ap{step}", n.name),
                                        op: GraphOp::AvgPool {
                                            kernel: [kh as u32, kw as u32],
                                            stride: [kh as u32, kw as u32],
                                            pads: [0, 0, 0, 0],
                                        },
                                        inputs: vec![cur_s],
                                        outputs: vec![next_s],
                                        dead: false,
                                    });
                                }
                                cur_s = next_s;
                            }

                            // 5. y = Mul(e, inv_s) (PerChannel broadcast!)
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_sm_mul", n.name),
                                op: GraphOp::Mul,
                                inputs: vec![e_tid, cur_s],
                                outputs: vec![final_out],
                                dead: false,
                            });
                            changed = true;
                            continue;
                        }
                    }
                }
                flush_sm(&mut new_nodes, &mut sm_pre, &mut sm_exp, &mut sm_inv, &mut sm_mul);
                let mut node = n;
                node.id = NodeId(new_nodes.len());
                new_nodes.push(node);
            }
            flush_sm(&mut new_nodes, &mut sm_pre, &mut sm_exp, &mut sm_inv, &mut sm_mul);
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // 0b. Lower dynamic GraphOp::MatMul into optional Transpose + 16-ch DynamicConv1x1 + Add chain.
        let has_matmul = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::MatMul { .. }));
        if has_matmul {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 64);
            for n in old_nodes {
                if !n.dead {
                    if let GraphOp::MatMul {
                        trans_a,
                        trans_b,
                        scale_mul,
                    } = n.op
                    {
                        let a_tid = n.inputs[0];
                        let b_tid = n.inputs[1];
                        let y_tid = n.outputs[0];
                        let a_sh = graph.tensors[a_tid.0].shape.clone();
                        let b_sh = graph.tensors[b_tid.0].shape.clone();
                        let a_dtype = graph.tensors[a_tid.0].dtype;
                        let a_quant = graph.tensors[a_tid.0].quant.clone();
                        let b_dtype = graph.tensors[b_tid.0].dtype;
                        let b_quant = graph.tensors[b_tid.0].quant.clone();
                        let y_sh = graph.tensors[y_tid.0].shape.clone();
                        let y_dtype = graph.tensors[y_tid.0].dtype;
                        let y_quant = graph.tensors[y_tid.0].quant.clone();

                        let mat_dims = |sh: &[usize]| -> (usize, usize) {
                            match sh.len() {
                                4 => (sh[1], sh[2] * sh[3]),
                                3 => (sh[1], sh[2]),
                                _ => (sh[0], *sh.last().unwrap_or(&1)),
                            }
                        };
                        let (a0, a1) = mat_dims(&a_sh);
                        let (b0, b1) = mat_dims(&b_sh);

                        // DynamicConv1x1(X, W) computes W^T @ X where W is [1, K, M] and X is [1, K, N].
                        let (w_tid, k_dim, m_dim) = if trans_a {
                            // A is already [1, K, M]
                            (a_tid, a0, a1)
                        } else {
                            // A is [1, M, K] -> transpose to [1, K, M]
                            let wt = graph.add_tensor(
                                format!("{}_ta", n.name),
                                vec![1, a1, a0],
                                a_dtype,
                                a_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_ta", n.name),
                                op: GraphOp::Transpose { perm: vec![0, 2, 1] },
                                inputs: vec![a_tid],
                                outputs: vec![wt],
                                dead: false,
                            });
                            (wt, a1, a0)
                        };
                        let x_tid = if !trans_b {
                            // B is already [1, K, N]
                            b_tid
                        } else {
                            // B is [1, N, K] -> transpose to [1, K, N]
                            let xt = graph.add_tensor(
                                format!("{}_tb", n.name),
                                vec![1, b1, b0],
                                b_dtype,
                                b_quant,
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_tb", n.name),
                                op: GraphOp::Transpose { perm: vec![0, 2, 1] },
                                inputs: vec![b_tid],
                                outputs: vec![xt],
                                dead: false,
                            });
                            xt
                        };

                        let groups = k_dim.div_ceil(16).max(1);
                        let (y_sc, y_zp) = match &y_quant {
                            QuantParam::PerTensor { scale, zp } => (*scale, *zp),
                            _ => (1.0, 0),
                        };
                        let leaf_div = if groups >= 4 {
                            (groups as f32).sqrt().min(4.0)
                        } else {
                            1.0
                        };
                        let leaf_quant = if groups == 1 {
                            y_quant.clone()
                        } else {
                            QuantParam::PerTensor {
                                scale: (y_sc / leaf_div).max(1e-7),
                                zp: if leaf_div > 1.0 { 0 } else { y_zp },
                            }
                        };
                        let mut level = Vec::with_capacity(groups);
                        for g in 0..groups {
                            let conv_out = if groups == 1 {
                                y_tid
                            } else {
                                graph.add_tensor(
                                    format!("{}_mm_g{g}", n.name),
                                    y_sh.clone(),
                                    y_dtype,
                                    leaf_quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                )
                            };
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_mm_g{g}", n.name),
                                op: GraphOp::DynamicConv1x1 {
                                    in_ch_offset: (g * 16) as u32,
                                    wt_ch_offset: (g * 16) as u32,
                                    oc: m_dim,
                                    scale_mul,
                                },
                                inputs: vec![x_tid, w_tid],
                                outputs: vec![conv_out],
                                dead: false,
                            });
                            level.push((conv_out, 1usize));
                        }
                        let mut add_idx = 0usize;
                        while level.len() > 1 {
                            let mut next_level = Vec::with_capacity(level.len().div_ceil(2));
                            let mut i = 0;
                            while i < level.len() {
                                if i + 1 < level.len() {
                                    let (a_t, a_w) = level[i];
                                    let (b_t, b_w) = level[i + 1];
                                    let comb_w = a_w + b_w;
                                    let is_root = level.len() == 2;
                                    let sum_out = if is_root {
                                        y_tid
                                    } else {
                                        let div = ((groups as f32) / (comb_w as f32))
                                            .sqrt()
                                            .clamp(1.0, 4.0);
                                        let q = QuantParam::PerTensor {
                                            scale: (y_sc / div).max(1e-7),
                                            zp: if div > 1.0 { 0 } else { y_zp },
                                        };
                                        graph.add_tensor(
                                            format!("{}_mm_acc{add_idx}", n.name),
                                            y_sh.clone(),
                                            y_dtype,
                                            q,
                                            TensorRole::Intermediate,
                                            None,
                                        )
                                    };
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_mm_acc{add_idx}", n.name),
                                        op: GraphOp::Add,
                                        inputs: vec![a_t, b_t],
                                        outputs: vec![sum_out],
                                        dead: false,
                                    });
                                    add_idx += 1;
                                    next_level.push((sum_out, comb_w));
                                    i += 2;
                                } else {
                                    next_level.push(level[i]);
                                    i += 1;
                                }
                            }
                            level = next_level;
                        }
                        changed = true;
                        continue;
                    }
                }
                let mut node = n;
                node.id = NodeId(new_nodes.len());
                new_nodes.push(node);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // 0c. Lower GraphOp::Transpose into 4x4 stride-4 BlockTranspose4x4 + DPU AtomTranspose.
        let has_transpose = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::Transpose { .. }));
        if has_transpose {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
            for n in old_nodes {
                if !n.dead {
                    if let GraphOp::Transpose { ref perm } = n.op {
                        let x_tid = n.inputs[0];
                        let y_tid = n.outputs[0];
                        let x_sh = graph.tensors[x_tid.0].shape.clone();
                        let x_dtype = graph.tensors[x_tid.0].dtype;
                        let x_quant = graph.tensors[x_tid.0].quant.clone();
                        let in_scale = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };

                        let is_ch_sp_swap = ((x_sh.len() == 3 || x_sh.len() == 4)
                            && perm.as_slice() == [0, 2, 1])
                            || (x_sh.len() == 4 && perm.as_slice() == [0, 2, 3, 1]);
                        if is_ch_sp_swap {
                            let c_dim = x_sh[1];
                            let s_dim = if x_sh.len() == 3 {
                                x_sh[2]
                            } else {
                                x_sh[2] * x_sh[3]
                            };
                            if s_dim > 0 {
                                let b_blocks = s_dim.div_ceil(16) as u32;
                                let n_c1 = c_dim.div_ceil(16);
                                // When batching multiple 16-ch surfaces (n_c1 >= 2) into one
                                // BlockTranspose4x4, each surface must be aligned to 16 * b_blocks
                                // atoms so consecutive surfaces form a single contiguous
                                // [1, 16, 4 * b_blocks * n_grp, 4] block. For n_c1 == 1, 4-atom
                                // alignment suffices with zero-cost hardware bottom padding.
                                let req_align = if n_c1 >= 2 { 16usize } else { 4usize };
                                let (src_tid, single_h_rows) = if s_dim % req_align == 0 {
                                    (x_tid, (s_dim / 4) as u32)
                                } else {
                                    let padded_s = s_dim.div_ceil(req_align) * req_align;
                                    let padded_tid = graph.add_tensor(
                                        format!("{}_tr_padded", n.name),
                                        vec![1, c_dim, padded_s],
                                        x_dtype,
                                        x_quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_tr_sppad", n.name),
                                        op: GraphOp::Concat { axis: 2 },
                                        inputs: vec![x_tid],
                                        outputs: vec![padded_tid],
                                        dead: false,
                                    });
                                    (padded_tid, (padded_s / 4) as u32)
                                };
                                let ws = 1.0f32 / 127.0f32;
                                // Build 4x4 permutation weights [256, 16, 4, 4]:
                                // W[oc = c2*16 + p, ic = c2, ky = p/4, kx = p%4] = 127.
                                let mut w_data = vec![0u8; 256 * 16 * 16];
                                for c2 in 0..16 {
                                    for p in 0..16 {
                                        let oc = c2 * 16 + p;
                                        let ky = p / 4;
                                        let kx = p % 4;
                                        w_data[((oc * 16 + c2) * 4 + ky) * 4 + kx] = 127i8 as u8;
                                    }
                                }
                                let w_tid = graph.add_tensor(
                                    format!("{}_tr4x4_w", n.name),
                                    vec![256, 16, 4, 4],
                                    DType::Int8,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![ws; 256],
                                        zps: vec![0; 256],
                                    },
                                    TensorRole::Constant,
                                    Some(w_data),
                                );
                                let b_tid = graph.add_tensor(
                                    format!("{}_tr4x4_b", n.name),
                                    vec![256],
                                    DType::Int32,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![in_scale * ws; 256],
                                        zps: vec![0; 256],
                                    },
                                    TensorRole::Constant,
                                    Some(vec![0u8; 256 * 4]),
                                );

                                let mut blk_outs = Vec::with_capacity(n_c1);
                                let mut s_ins = Vec::with_capacity(n_c1);
                                let mut dst_offs = Vec::with_capacity(n_c1);
                                let mut src_surfs = Vec::with_capacity(n_c1);
                                let mut src_poffs = Vec::with_capacity(n_c1);

                                // Batch up to `max_grp` 16-ch surfaces per BlockTranspose4x4 so
                                // 4 * b_blocks * n_grp <= 3072 (fits in 6 CBUF data banks in one
                                // task, loading the 64 KB permutation kernel once per batch).
                                let max_grp = if n_c1 >= 2 {
                                    (768 / (b_blocks as usize).max(1)).max(1)
                                } else {
                                    1
                                };
                                let surf_bytes = 16 * b_blocks * 16;
                                let mut c1_start = 0usize;
                                while c1_start < n_c1 {
                                    let n_grp = (n_c1 - c1_start).min(max_grp);
                                    let grp_blocks = (n_grp as u32) * b_blocks;
                                    let grp_h_rows = if n_grp == 1 {
                                        single_h_rows
                                    } else {
                                        4 * grp_blocks
                                    };
                                    let tmp = graph.add_tensor(
                                        format!("{}_tr4x4_c{c1_start}", n.name),
                                        vec![1, 256, grp_blocks as usize, 1],
                                        x_dtype,
                                        x_quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_tr4x4_c{c1_start}", n.name),
                                        op: GraphOp::BlockTranspose4x4 {
                                            in_byte_offset: (c1_start as u32) * surf_bytes,
                                            b_blocks: grp_blocks,
                                            in_h_rows: grp_h_rows,
                                        },
                                        inputs: vec![src_tid, w_tid, b_tid],
                                        outputs: vec![tmp],
                                        dead: false,
                                    });
                                    for g in 0..n_grp {
                                        let c1 = c1_start + g;
                                        blk_outs.push(tmp);
                                        s_ins.push((c_dim - c1 * 16).min(16) as u32);
                                        dst_offs.push((c1 * 16) as u32);
                                        src_surfs.push(grp_blocks);
                                        src_poffs.push((g as u32) * b_blocks);
                                    }
                                    c1_start += n_grp;
                                }
                                new_nodes.push(GraphNode {
                                    id: NodeId(new_nodes.len()),
                                    name: format!("{}_tr_atom", n.name),
                                    op: GraphOp::AtomTranspose {
                                        s_in: s_ins,
                                        p_in: b_blocks,
                                        dst_surf_atoms: c_dim as u32,
                                        dst_pix_offs: dst_offs,
                                        src_surf_atoms: src_surfs,
                                        src_pix_offs: src_poffs,
                                    },
                                    inputs: blk_outs,
                                    outputs: vec![y_tid],
                                    dead: false,
                                });
                                changed = true;
                                continue;
                            }
                        } else if x_sh.len() == 4
                            && perm.as_slice() == [0, 1, 3, 2]
                            && x_sh[1] <= 16
                        {
                            // Pure spatial H<->W transpose within a single C16 surface.
                            let (h_dim, w_dim) = (x_sh[2] as u32, x_sh[3] as u32);
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: n.name.clone(),
                                op: GraphOp::AtomTranspose {
                                    s_in: vec![h_dim],
                                    p_in: w_dim,
                                    dst_surf_atoms: h_dim,
                                    dst_pix_offs: vec![0],
                                    src_surf_atoms: Vec::new(),
                                    src_pix_offs: Vec::new(),
                                },
                                inputs: vec![x_tid],
                                outputs: vec![y_tid],
                                dead: false,
                            });
                            changed = true;
                            continue;
                        }
                    }
                }
                let mut node = n;
                node.id = NodeId(new_nodes.len());
                new_nodes.push(node);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // Expand large GlobalAvgPool (h > 7 || w > 7) and large stride==kernel AvgPool
        // (kh > 7 || kw > 7, pads == 0) into exact divisor AvgPool pyramids so every stage
        // has kernel <= 7x7 and fits natively in CNA depthwise conv.
        let needs_pool_factor = |n: &GraphNode, g: &Graph| -> Option<(usize, usize)> {
            if n.dead {
                return None;
            }
            match n.op {
                GraphOp::GlobalAvgPool => {
                    let sh = &g.tensors[n.inputs[0].0].shape;
                    if sh.len() == 4 && (sh[2] > 7 || sh[3] > 7) {
                        Some((sh[2], sh[3]))
                    } else {
                        None
                    }
                }
                GraphOp::AvgPool { kernel, stride, pads }
                    if pads == [0, 0, 0, 0]
                        && kernel == stride
                        && (kernel[0] > 7 || kernel[1] > 7) =>
                {
                    let sh = &g.tensors[n.inputs[0].0].shape;
                    if sh.len() == 4 {
                        Some((kernel[0] as usize, kernel[1] as usize))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };
        // Factor large strided AvgPool (e.g. LPRNet 4x10 s=[4,2] -> 4x2 s=[4,2] + 1x5 s=[1,1])
        // when kernel > 7 along an axis where kernel is divisible by stride.
        let has_strided_large_avg = graph.nodes.iter().any(|n| {
            !n.dead
                && matches!(
                    n.op,
                    GraphOp::AvgPool { kernel, stride, pads }
                    if pads == [0, 0, 0, 0]
                        && kernel != stride
                        && (kernel[0] > 7 || kernel[1] > 7)
                        && kernel[0] % stride[0].max(1) == 0
                        && kernel[1] % stride[1].max(1) == 0
                        && (kernel[0] / stride[0].max(1)) <= 7
                        && (kernel[1] / stride[1].max(1)) <= 7
                )
        });
        if has_strided_large_avg {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 8);
            for n in old_nodes {
                if !n.dead {
                    if let GraphOp::AvgPool { kernel, stride, pads } = n.op {
                        if pads == [0, 0, 0, 0]
                            && kernel != stride
                            && (kernel[0] > 7 || kernel[1] > 7)
                            && kernel[0] % stride[0].max(1) == 0
                            && kernel[1] % stride[1].max(1) == 0
                            && (kernel[0] / stride[0].max(1)) <= 7
                            && (kernel[1] / stride[1].max(1)) <= 7
                        {
                            let x_id = n.inputs[0];
                            let y_id = n.outputs[0];
                            let sh = graph.tensors[x_id.0].shape.clone();
                            let k2_h = kernel[0] / stride[0];
                            let k2_w = kernel[1] / stride[1];
                            let mid_h = (sh[2] - stride[0] as usize) / stride[0] as usize + 1;
                            let mid_w = (sh[3] - stride[1] as usize) / stride[1] as usize + 1;
                            let mid_tid = graph.add_tensor(
                                format!("{}_s1", n.name),
                                vec![sh[0], sh[1], mid_h, mid_w],
                                graph.tensors[x_id.0].dtype,
                                graph.tensors[x_id.0].quant.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_s1", n.name),
                                op: GraphOp::AvgPool {
                                    kernel: stride,
                                    stride,
                                    pads: [0, 0, 0, 0],
                                },
                                inputs: vec![x_id],
                                outputs: vec![mid_tid],
                                dead: false,
                            });
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: format!("{}_s2", n.name),
                                op: GraphOp::AvgPool {
                                    kernel: [k2_h, k2_w],
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                },
                                inputs: vec![mid_tid],
                                outputs: vec![y_id],
                                dead: false,
                            });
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

        let has_large_gap = graph.nodes.iter().any(|n| needs_pool_factor(n, graph).is_some());
        if has_large_gap {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 16);
            for n in old_nodes {
                if let Some((kh_tot, kw_tot)) = needs_pool_factor(&n, graph) {
                    let x_id = n.inputs[0];
                    let sh = graph.tensors[x_id.0].shape.clone();
                    let fh = factor_dim(kh_tot);
                    let fw = factor_dim(kw_tot);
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
                        if x_shape.len() == 4 || x_shape.len() == 3 {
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
                                // 16-aligned channel slice can be zero-weight DPU self-Max copy!
                                if ch_off % 16 == 0 && c_out % 16 == 0 {
                                    let id = NodeId(new_nodes.len());
                                    new_nodes.push(GraphNode {
                                        id,
                                        name: format!("{}_split{}", n.name, si),
                                        op: GraphOp::Max {
                                            a_ch_offset: ch_off as u32,
                                            b_ch_offset: ch_off as u32,
                                        },
                                        inputs: vec![x_tid, x_tid],
                                        outputs: vec![out_tid],
                                        dead: false,
                                    });
                                    ch_off += c_out;
                                    continue;
                                }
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

        // Lower channel-axis ReduceSum(axis=1) and ReduceMean(axis=1) into a 1x1 Conv with OC=1.
        let ids = graph.live_node_ids();
        for nid in ids {
            let is_rmean = matches!(graph.node(nid).op, GraphOp::ReduceMean { axis: 1 });
            let is_rsum = matches!(graph.node(nid).op, GraphOp::ReduceSum { axis: 1 });
            if is_rsum || is_rmean {
                let x_tid = graph.node(nid).inputs[0];
                let x_shape = graph.tensors[x_tid.0].shape.clone();
                if x_shape.len() == 4 || x_shape.len() == 3 {
                    let c_in = x_shape[1];
                    let in_scale = match &graph.tensors[x_tid.0].quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    let ws = if is_rmean {
                        (1.0f32 / (c_in.max(1) as f32)) / 127.0f32
                    } else {
                        1.0f32 / 127.0f32
                    };
                    let name = graph.node(nid).name.clone();
                    let w_tid = graph.add_tensor(
                        format!("{name}_red_w"),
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
                        format!("{name}_red_b"),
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

        // Lower channel-axis ReduceMax(axis=1) into a binary-tree of DPU EW Max operations:
        // - While C >= 32 && C % 32 == 0: zero-copy surface fold Max(cur[0..C/2], cur[C/2..C])
        // - Otherwise (e.g. 16 -> 8 -> 4 -> 2 -> 1): tiny 1x1 shift Conv + Max(cur[0..rem], hi)
        let has_rmax = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::ReduceMax { axis: 1 }));
        if has_rmax {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
            for n in old_nodes {
                if !n.dead && matches!(n.op, GraphOp::ReduceMax { axis: 1 }) {
                    let x_tid = n.inputs[0];
                    let final_out = n.outputs[0];
                    let x_shape = graph.tensors[x_tid.0].shape.clone();
                    if x_shape.len() == 4 || x_shape.len() == 3 {
                        let x_dtype = graph.tensors[x_tid.0].dtype;
                        let x_quant = graph.tensors[x_tid.0].quant.clone();
                        let in_scale = match &x_quant {
                            QuantParam::PerTensor { scale, .. } => *scale,
                            _ => 1.0,
                        };
                        let mut cur_tid = x_tid;
                        let mut cur_c = x_shape[1];
                        let mut step = 0usize;
                        let make_shape = |c: usize| -> Vec<usize> {
                            let mut sh = x_shape.clone();
                            sh[1] = c;
                            sh
                        };
                        if cur_c <= 1 {
                            let ws = 1.0f32 / 127.0f32;
                            let w_tid = graph.add_tensor(
                                format!("{}_rmax_id_w", n.name),
                                vec![1, 1, 1, 1],
                                DType::Int8,
                                QuantParam::PerChannel {
                                    axis: 0,
                                    scales: vec![ws],
                                    zps: vec![0],
                                },
                                TensorRole::Constant,
                                Some(vec![127i8 as u8]),
                            );
                            let b_tid = graph.add_tensor(
                                format!("{}_rmax_id_b", n.name),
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
                            new_nodes.push(GraphNode {
                                id: NodeId(new_nodes.len()),
                                name: n.name.clone(),
                                op: GraphOp::Conv {
                                    stride: [1, 1],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                inputs: vec![cur_tid, w_tid, b_tid],
                                outputs: vec![final_out],
                                dead: false,
                            });
                        } else {
                            while cur_c > 1 {
                                if cur_c >= 32 {
                                    // Idempotent overlapping surface fold: max(cur[0..out_c], cur[shift..cur_c])
                                    // where shift = floor(cur_c / 32) * 16 >= 16 is 16-channel surface-aligned
                                    // and [0..out_c) U [shift..cur_c) == [0..cur_c) with zero padding channels read.
                                    let shift = (cur_c / 2) & !15;
                                    let out_c = cur_c - shift;
                                    let out_tid = if out_c == 1 {
                                        final_out
                                    } else {
                                        graph.add_tensor(
                                            format!("{}_rmax_s{step}", n.name),
                                            make_shape(out_c),
                                            x_dtype,
                                            x_quant.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        )
                                    };
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_rmax_s{step}", n.name),
                                        op: GraphOp::Max {
                                            a_ch_offset: 0,
                                            b_ch_offset: shift as u32,
                                        },
                                        inputs: vec![cur_tid, cur_tid],
                                        outputs: vec![out_tid],
                                        dead: false,
                                    });
                                    cur_tid = out_tid;
                                    cur_c = out_c;
                                } else {
                                    let half = cur_c / 2;
                                    let rem = cur_c - half; // rem >= half >= 1
                                    let ws = 1.0f32 / 127.0f32;
                                    let mut w_data = vec![0u8; rem * cur_c];
                                    for j in 0..half {
                                        w_data[j * cur_c + (rem + j)] = 127i8 as u8;
                                    }
                                    if rem > half {
                                        // Odd channel count: duplicate channel `rem - 1` so max(x, x) = x.
                                        w_data[(rem - 1) * cur_c + (rem - 1)] = 127i8 as u8;
                                    }
                                    let w_tid = graph.add_tensor(
                                        format!("{}_rmax_sh{step}_w", n.name),
                                        vec![rem, cur_c, 1, 1],
                                        DType::Int8,
                                        QuantParam::PerChannel {
                                            axis: 0,
                                            scales: vec![ws; rem],
                                            zps: vec![0; rem],
                                        },
                                        TensorRole::Constant,
                                        Some(w_data),
                                    );
                                    let b_tid = graph.add_tensor(
                                        format!("{}_rmax_sh{step}_b", n.name),
                                        vec![rem],
                                        DType::Int32,
                                        QuantParam::PerChannel {
                                            axis: 0,
                                            scales: vec![in_scale * ws; rem],
                                            zps: vec![0; rem],
                                        },
                                        TensorRole::Constant,
                                        Some(vec![0u8; rem * 4]),
                                    );
                                    let hi_tid = graph.add_tensor(
                                        format!("{}_rmax_hi{step}", n.name),
                                        make_shape(rem),
                                        x_dtype,
                                        x_quant.clone(),
                                        TensorRole::Intermediate,
                                        None,
                                    );
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_rmax_sh{step}", n.name),
                                        op: GraphOp::Conv {
                                            stride: [1, 1],
                                            pads: [0, 0, 0, 0],
                                            group: 1,
                                            dilation: [1, 1],
                                            act: ActKind::None,
                                        },
                                        inputs: vec![cur_tid, w_tid, b_tid],
                                        outputs: vec![hi_tid],
                                        dead: false,
                                    });
                                    let out_tid = if rem == 1 {
                                        final_out
                                    } else {
                                        graph.add_tensor(
                                            format!("{}_rmax_s{step}", n.name),
                                            make_shape(rem),
                                            x_dtype,
                                            x_quant.clone(),
                                            TensorRole::Intermediate,
                                            None,
                                        )
                                    };
                                    new_nodes.push(GraphNode {
                                        id: NodeId(new_nodes.len()),
                                        name: format!("{}_rmax_s{step}", n.name),
                                        op: GraphOp::Max {
                                            a_ch_offset: 0,
                                            b_ch_offset: 0,
                                        },
                                        inputs: vec![cur_tid, hi_tid],
                                        outputs: vec![out_tid],
                                        dead: false,
                                    });
                                    cur_tid = out_tid;
                                    cur_c = rem;
                                }
                                step += 1;
                            }
                        }
                        changed = true;
                        continue;
                    }
                }
                let mut node = n;
                node.id = NodeId(new_nodes.len());
                new_nodes.push(node);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // Lower GraphOp::Div(a, b) into inv_b = DWConv1x1(b, act = Inv) -> Mul(a, inv_b).
        let has_div = graph
            .nodes
            .iter()
            .any(|n| !n.dead && matches!(n.op, GraphOp::Div));
        if has_div {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 8);
            for n in old_nodes {
                if !n.dead && matches!(n.op, GraphOp::Div) && n.inputs.len() == 2 {
                    let a_tid = n.inputs[0];
                    let b_tid = n.inputs[1];
                    let y_tid = n.outputs[0];
                    let b_sh = graph.tensors[b_tid.0].shape.clone();
                    let b_dtype = graph.tensors[b_tid.0].dtype;
                    let b_quant = graph.tensors[b_tid.0].quant.clone();
                    let (b_sc, b_zp) = match &b_quant {
                        QuantParam::PerTensor { scale, zp } => (*scale, *zp),
                        _ => (1.0 / 127.0, 0),
                    };
                    let b_max = (((127 - b_zp) as f32) * b_sc)
                        .abs()
                        .max(((( -128 - b_zp) as f32) * b_sc).abs())
                        .max(1e-3);
                    let y_max = (1.0 / (b_sc.max(1e-3))).min(16.0);
                    let inv_sc = y_max / 127.0;
                    let c_b = if b_sh.len() >= 2 { b_sh[1] } else { 1 };
                    let ws = 1.0f32 / 127.0f32;
                    let w_tid = graph.add_tensor(
                        format!("{}_inv_w", n.name),
                        vec![c_b, 1, 1, 1],
                        DType::Int8,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![ws; c_b],
                            zps: vec![0; c_b],
                        },
                        TensorRole::Constant,
                        Some(vec![127i8 as u8; c_b]),
                    );
                    let b_zero = graph.add_tensor(
                        format!("{}_inv_b", n.name),
                        vec![c_b],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![b_sc * ws; c_b],
                            zps: vec![0; c_b],
                        },
                        TensorRole::Constant,
                        Some(vec![0u8; c_b * 4]),
                    );
                    let inv_tid = graph.add_tensor(
                        format!("{}_inv_out", n.name),
                        b_sh,
                        b_dtype,
                        QuantParam::PerTensor { scale: inv_sc, zp: 0 },
                        TensorRole::Intermediate,
                        None,
                    );
                    graph.tensors[inv_tid.0].qmeta.pre_act_range =
                        Some(crate::ir::graph::ValueRange::new(0.0, b_max));
                    graph.tensors[inv_tid.0].qmeta.calib_range =
                        Some(crate::ir::graph::ValueRange::new(0.0, y_max));
                    new_nodes.push(GraphNode {
                        id: NodeId(new_nodes.len()),
                        name: format!("{}_inv", n.name),
                        op: GraphOp::Conv {
                            stride: [1, 1],
                            pads: [0, 0, 0, 0],
                            group: c_b as u32,
                            dilation: [1, 1],
                            act: ActKind::Inv,
                        },
                        inputs: vec![b_tid, w_tid, b_zero],
                        outputs: vec![inv_tid],
                        dead: false,
                    });
                    new_nodes.push(GraphNode {
                        id: NodeId(new_nodes.len()),
                        name: n.name,
                        op: GraphOp::Mul,
                        inputs: vec![a_tid, inv_tid],
                        outputs: vec![y_tid],
                        dead: false,
                    });
                    changed = true;
                    continue;
                }
                let mut n = n;
                n.id = NodeId(new_nodes.len());
                new_nodes.push(n);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
        }

        // Expand channel-broadcast elementwise `[1, C, H, W] op [1, 1, H, W]` (C > 1) via a
        // 1x1 broadcast Conv `[C, 1, 1, 1]` on the single-channel operand, matching RV1126B hardware
        // (which runs standard per-pixel EW rather than ERDMA channel-by-pixel broadcast).
        let needs_ch_bcast = |n: &GraphNode, g: &Graph| -> Option<(usize, usize)> {
            if n.dead
                || !matches!(
                    n.op,
                    GraphOp::Add | GraphOp::Sub | GraphOp::Mul | GraphOp::Max { .. }
                )
                || n.inputs.len() != 2
            {
                return None;
            }
            let sa = &g.tensors[n.inputs[0].0].shape;
            let sb = &g.tensors[n.inputs[1].0].shape;
            let sy = &g.tensors[n.outputs[0].0].shape;
            let sp_match = sa[2..] == sb[2..]
                || sa[2..].iter().all(|&d| d == 1)
                || sb[2..].iter().all(|&d| d == 1);
            if sa.len() != sb.len()
                || (sa.len() != 4 && sa.len() != 3)
                || !sp_match
                || sy.get(1).copied().unwrap_or(1) <= 1
            {
                return None;
            }
            if sa[1] > 1 && sb[1] == 1 {
                Some((1, sa[1]))
            } else if sb[1] > 1 && sa[1] == 1 {
                Some((0, sb[1]))
            } else {
                None
            }
        };
        let has_ch_bcast = graph.nodes.iter().any(|n| needs_ch_bcast(n, graph).is_some());
        if has_ch_bcast {
            let old_nodes = std::mem::take(&mut graph.nodes);
            let mut new_nodes = Vec::with_capacity(old_nodes.len() + 16);
            for mut n in old_nodes {
                if let Some((bcast_idx, target_c)) = needs_ch_bcast(&n, graph) {
                    let src_tid = n.inputs[bcast_idx];
                    let src_sh = graph.tensors[src_tid.0].shape.clone();
                    let src_dtype = graph.tensors[src_tid.0].dtype;
                    let src_quant = graph.tensors[src_tid.0].quant.clone();
                    let in_scale = match &src_quant {
                        QuantParam::PerTensor { scale, .. } => *scale,
                        _ => 1.0,
                    };
                    let mut dst_sh = src_sh;
                    dst_sh[1] = target_c;
                    let ws = 1.0f32 / 127.0f32;
                    let w_tid = graph.add_tensor(
                        format!("{}_bcast_w", n.name),
                        vec![target_c, 1, 1, 1],
                        DType::Int8,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![ws; target_c],
                            zps: vec![0; target_c],
                        },
                        TensorRole::Constant,
                        Some(vec![127i8 as u8; target_c]),
                    );
                    let b_tid = graph.add_tensor(
                        format!("{}_bcast_b", n.name),
                        vec![target_c],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: vec![in_scale * ws; target_c],
                            zps: vec![0; target_c],
                        },
                        TensorRole::Constant,
                        Some(vec![0u8; target_c * 4]),
                    );
                    let exp_tid = graph.add_tensor(
                        format!("{}_bcast_out", n.name),
                        dst_sh,
                        src_dtype,
                        src_quant,
                        TensorRole::Intermediate,
                        None,
                    );
                    new_nodes.push(GraphNode {
                        id: NodeId(new_nodes.len()),
                        name: format!("{}_bcast", n.name),
                        op: GraphOp::Conv {
                            stride: [1, 1],
                            pads: [0, 0, 0, 0],
                            group: 1,
                            dilation: [1, 1],
                            act: ActKind::None,
                        },
                        inputs: vec![src_tid, w_tid, b_tid],
                        outputs: vec![exp_tid],
                        dead: false,
                    });
                    n.inputs[bcast_idx] = exp_tid;
                    changed = true;
                }
                n.id = NodeId(new_nodes.len());
                new_nodes.push(n);
            }
            graph.nodes = new_nodes;
            graph.rebuild_use_def();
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
                GraphOp::HardSwish => ActKind::HardSwish,
                GraphOp::Tanh => ActKind::Tanh,
                GraphOp::UnaryAct { act } => act,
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
            if x_shape.len() != 4 && x_shape.len() != 3 && x_shape.len() != 2 {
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

/// Split standard Conv nodes whose single 32-OC kernel group exceeds RV1126B's 4-bank (256 KB)
/// CBUF weight window (e.g. 3x3 IC=1024 -> 32*1024*9 = 288 KB > 256 KB) into 16-OC chunks
/// followed by a zero-copy channel-axis `Concat`. Runs after `ActivationFusionPass` so fused
/// activations (`ReLU`, `SiLU`, etc.) are preserved on every chunk.
pub struct ConvOcSplitPass;

impl GraphPass for ConvOcSplitPass {
    fn name(&self) -> &'static str {
        "ConvOcSplit"
    }

    fn run(&self, graph: &mut Graph, target: &TargetSpec) -> Result<bool> {
        if target.soc != crate::target::SocKind::Rv1126b {
            return Ok(false);
        }
        const MAX_WT_GROUP_BYTES: usize = 256 * 1024;
        const MAX_HW_OC: usize = 8192;
        let oc_chunk_for = |n: &GraphNode, g: &Graph| -> Option<usize> {
            if n.dead {
                return None;
            }
            let GraphOp::Conv { group: 1, .. } = n.op else {
                return None;
            };
            if n.inputs.len() < 3 {
                return None;
            }
            let wt = &g.tensors[n.inputs[1].0];
            if wt.shape.len() != 4 || wt.const_data.is_none() {
                return None;
            }
            let (oc, ic, kh, kw) = (wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3]);
            let ic_aligned = (ic + 15) & !15;
            if oc > 16 && ic_aligned * kh * kw * 32 > MAX_WT_GROUP_BYTES {
                return Some(16);
            }
            if oc > MAX_HW_OC {
                return Some(MAX_HW_OC);
            }
            None
        };
        if !graph.nodes.iter().any(|n| oc_chunk_for(n, graph).is_some()) {
            return Ok(false);
        }

        let old_nodes = std::mem::take(&mut graph.nodes);
        let mut new_nodes = Vec::with_capacity(old_nodes.len() + 32);
        for n in old_nodes {
            if let Some(chunk) = oc_chunk_for(&n, graph) {
                let x_tid = n.inputs[0];
                let w_tid = n.inputs[1];
                let b_tid = n.inputs[2];
                let y_tid = n.outputs[0];

                let wt = graph.tensors[w_tid.0].clone();
                let bt = graph.tensors[b_tid.0].clone();
                let yt = graph.tensors[y_tid.0].clone();
                let w_raw = wt.const_data.as_deref().unwrap();
                let b_raw = bt.const_data.as_deref().unwrap();
                let (oc, ic, kh, kw) = (wt.shape[0], wt.shape[1], wt.shape[2], wt.shape[3]);
                let w_stride = ic * kh * kw;

                let mut branch_outs = Vec::new();
                let mut o0 = 0usize;
                let mut ci = 0usize;
                while o0 < oc {
                    let o1 = (o0 + chunk).min(oc);
                    let oc_c = o1 - o0;
                    let w_sub = w_raw[o0 * w_stride..o1 * w_stride].to_vec();
                    let w_quant = match &wt.quant {
                        QuantParam::PerChannel { axis, scales, zps } => QuantParam::PerChannel {
                            axis: *axis,
                            scales: scales[o0..o1].to_vec(),
                            zps: zps[o0..o1].to_vec(),
                        },
                        other => other.clone(),
                    };
                    let cw_tid = graph.add_tensor(
                        format!("{}_oc{ci}_w", n.name),
                        vec![oc_c, ic, kh, kw],
                        wt.dtype,
                        w_quant,
                        TensorRole::Constant,
                        Some(w_sub),
                    );
                    let b_sub = b_raw[o0 * 4..o1 * 4].to_vec();
                    let b_quant = match &bt.quant {
                        QuantParam::PerChannel { axis, scales, zps } => QuantParam::PerChannel {
                            axis: *axis,
                            scales: scales[o0..o1].to_vec(),
                            zps: zps[o0..o1].to_vec(),
                        },
                        other => other.clone(),
                    };
                    let cb_tid = graph.add_tensor(
                        format!("{}_oc{ci}_b", n.name),
                        vec![oc_c],
                        bt.dtype,
                        b_quant,
                        TensorRole::Constant,
                        Some(b_sub),
                    );
                    let mut cy_shape = yt.shape.clone();
                    cy_shape[1] = oc_c;
                    let cy_tid = graph.add_tensor(
                        format!("{}_oc{ci}_out", n.name),
                        cy_shape,
                        yt.dtype,
                        yt.quant.clone(),
                        TensorRole::Intermediate,
                        None,
                    );
                    new_nodes.push(GraphNode {
                        id: NodeId(new_nodes.len()),
                        name: format!("{}_oc{ci}", n.name),
                        op: n.op.clone(),
                        inputs: vec![x_tid, cw_tid, cb_tid],
                        outputs: vec![cy_tid],
                        dead: false,
                    });
                    branch_outs.push(cy_tid);
                    o0 = o1;
                    ci += 1;
                }
                new_nodes.push(GraphNode {
                    id: NodeId(new_nodes.len()),
                    name: format!("{}_oc_cat", n.name),
                    op: GraphOp::Concat { axis: 1 },
                    inputs: branch_outs,
                    outputs: vec![y_tid],
                    dead: false,
                });
            } else {
                let mut node = n;
                node.id = NodeId(new_nodes.len());
                new_nodes.push(node);
            }
        }
        graph.nodes = new_nodes;
        graph.rebuild_use_def();
        Ok(true)
    }
}
