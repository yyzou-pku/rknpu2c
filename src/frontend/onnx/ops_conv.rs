//! Convolution, matrix multiplication, and pooling ONNX -> `Graph IR` importers.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{ActKind, DType, GraphOp, QuantParam, TensorRole};
use anyhow::{bail, Result};

impl<'a> ImportCtx<'a> {
    pub(super) fn emit_conv_op(&mut self, n: &proto::NodeProto, node_name: String) -> Result<bool> {
        match n.op_type() {
            "Conv" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                if let Some(in_batch) = self.layout.batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = self.canonical_act(&n.output[0]);
                    let out_sh = self.shapes
                        .get(out_cname.as_str())
                        .or_else(|| self.shapes.get(n.output[0].as_str()))
                        .cloned()
                        .unwrap_or_default();
                    let w = self.get_quant_const(&n.input[1], true)?;
                    let b = if n.input.len() > 2 && self.dq_by_out.contains_key(n.input[2].as_str()) {
                        self.get_quant_const(&n.input[2], false)?
                    } else {
                        let oc = self.graph.tensors[w.0].shape[0];
                        let in_sc = match self.graph.tensors[in_batch[0].0].quant {
                            QuantParam::PerTensor { scale, .. } => scale,
                            _ => 1.0,
                        };
                        let b_scales = match &self.graph.tensors[w.0].quant {
                            QuantParam::PerChannel { scales, .. } => {
                                scales.iter().map(|&ws| ws * in_sc).collect()
                            }
                            _ => vec![in_sc; oc],
                        };
                        self.graph.add_tensor(
                            format!("{node_name}_zero_b"),
                            vec![oc],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: b_scales,
                                zps: vec![0; oc],
                            },
                            TensorRole::Constant,
                            Some(vec![0u8; oc * 4]),
                        )
                    };
                    let grp = attr_int(n, "group", 1) as u32;
                    let strides_2d = attr_ints(n, "strides", &[1, 1]);
                    let pads_2d = attr_ints(n, "pads", &[0, 0, 0, 0]);
                    let dil_2d = attr_ints(n, "dilations", &[1, 1]);
                    let out_q = self.qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| self.graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = self.graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_sh = if out_sh.len() == 4 {
                            vec![1, out_sh[1], out_sh[2], out_sh[3]]
                        } else {
                            out_sh.clone()
                        };
                        let y_b = self.graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            y_sh,
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        self.graph.add_node(
                            format!("{node_name}_b{bi}"),
                            GraphOp::Conv {
                                stride: [strides_2d[0] as u32, strides_2d[1] as u32],
                                pads: [pads_2d[0] as u32, pads_2d[1] as u32, pads_2d[2] as u32, pads_2d[3] as u32],
                                group: grp,
                                dilation: [dil_2d[0] as u32, dil_2d[1] as u32],
                                act: ActKind::None,
                            },
                            vec![x_b, w, b],
                            vec![y_b],
                        );
                        out_batch.push(y_b);
                    }
                    self.layout.batched_tensors.insert(out_cname, out_batch);
                    return Ok(true);
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let w = self.get_quant_const(&n.input[1], true)?;
                let b = if n.input.len() > 2 && self.dq_by_out.contains_key(n.input[2].as_str()) {
                    self.get_quant_const(&n.input[2], false)?
                } else {
                    let oc = self.graph.tensors[w.0].shape[0];
                    let in_sc = match self.graph.tensors[x.0].quant {
                        QuantParam::PerTensor { scale, .. } => scale,
                        _ => 1.0,
                    };
                    let b_scales = match &self.graph.tensors[w.0].quant {
                        QuantParam::PerChannel { scales, .. } => {
                            scales.iter().map(|&ws| ws * in_sc).collect()
                        }
                        _ => vec![in_sc; oc],
                    };
                    self.graph.add_tensor(
                        format!("{node_name}_zero_b"),
                        vec![oc],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: b_scales,
                            zps: vec![0; oc],
                        },
                        TensorRole::Constant,
                        Some(vec![0u8; oc * 4]),
                    )
                };
                let grp = attr_int(n, "group", 1) as u32;
                let is_1d = self.graph.tensors[w.0].shape.len() == 3;
                let (strides_2d, mut pads_2d, dil_2d) = if is_1d {
                    let s1 = attr_ints(n, "strides", &[1]);
                    let p1 = attr_ints(n, "pads", &[0, 0]);
                    let d1 = attr_ints(n, "dilations", &[1]);
                    let wsh = self.graph.tensors[w.0].shape.clone();
                    self.graph.tensors[w.0].shape = vec![wsh[0], wsh[1], wsh[2], 1];
                    if self.graph.tensors[x.0].shape.len() == 3 {
                        let xsh = self.graph.tensors[x.0].shape.clone();
                        self.graph.tensors[x.0].shape = vec![xsh[0], xsh[1], xsh[2], 1];
                    }
                    if self.graph.tensors[y.0].shape.len() == 3 {
                        let ysh = self.graph.tensors[y.0].shape.clone();
                        self.graph.tensors[y.0].shape = vec![ysh[0], ysh[1], ysh[2], 1];
                    }
                    (vec![s1[0], 1], vec![p1[0], 0, *p1.get(1).unwrap_or(&p1[0]), 0], vec![d1[0], 1])
                } else {
                    (
                        attr_ints(n, "strides", &[1, 1]),
                        attr_ints(n, "pads", &[0, 0, 0, 0]),
                        attr_ints(n, "dilations", &[1, 1]),
                    )
                };
                if pads_2d.iter().all(|&v| v == 0) {
                    if let Some(ap) = attr_str(n, "auto_pad") {
                        if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                            let xsh = &self.graph.tensors[x.0].shape;
                            let ysh = &self.graph.tensors[y.0].shape;
                            let wsh = &self.graph.tensors[w.0].shape;
                            if xsh.len() == 4 && ysh.len() == 4 && wsh.len() == 4 {
                                let eff_kh = (wsh[2] as i64 - 1) * dil_2d[0] + 1;
                                let eff_kw = (wsh[3] as i64 - 1) * dil_2d[1] + 1;
                                let ph = ((ysh[2] as i64 - 1) * strides_2d[0] + eff_kh - xsh[2] as i64).max(0);
                                let pw = ((ysh[3] as i64 - 1) * strides_2d[1] + eff_kw - xsh[3] as i64).max(0);
                                let (pt, pl) = if ap == "SAME_LOWER" {
                                    ((ph + 1) / 2, (pw + 1) / 2)
                                } else {
                                    (ph / 2, pw / 2)
                                };
                                pads_2d = vec![pt, pl, ph - pt, pw - pl];
                            }
                        }
                    }
                }
                let kh = self.graph.tensors[w.0].shape[2];
                let kw = self.graph.tensors[w.0].shape[3];
                let sy = strides_2d[0] as usize;
                let sx = strides_2d[1] as usize;
                // Factor non-overlapping large-kernel patch-embedding Conv (e.g. CLIP ViT 32x32 s=32)
                // into exact SpaceToDepth Conv steps (k <= 4) + final Conv with reordered weights.
                if !is_1d
                    && grp == 1
                    && pads_2d.iter().all(|&v| v == 0)
                    && dil_2d == [1, 1]
                    && kh == sy
                    && kw == sx
                    && (kh > 7 || kw > 7)
                {
                    let factor_k = |mut k: usize| -> Option<Vec<usize>> {
                        let mut fs = Vec::new();
                        for f in [4usize, 3, 2] {
                            while k % f == 0 {
                                fs.push(f);
                                k /= f;
                            }
                        }
                        if k == 1 && fs.len() >= 2 { Some(fs) } else { None }
                    };
                    if let (Some(fh_list), Some(fw_list)) = (factor_k(kh), factor_k(kw)) {
                        if fh_list.len() == fw_list.len() {
                            let n_steps = fh_list.len();
                            let x_sh = self.graph.tensors[x.0].shape.clone();
                            let x_dtype = self.graph.tensors[x.0].dtype;
                            let x_quant = self.graph.tensors[x.0].quant.clone();
                            let in_sc = match &x_quant {
                                QuantParam::PerTensor { scale, .. } => *scale,
                                _ => 1.0,
                            };
                            let ws = 1.0f32 / 127.0f32;
                            let mut cur = x;
                            let mut cur_c = x_sh[1];
                            let mut cur_h = x_sh[2];
                            let mut cur_w = x_sh[3];
                            for si in 0..n_steps - 1 {
                                let fh = fh_list[si];
                                let fw = fw_list[si];
                                let next_c = cur_c * fh * fw;
                                let next_h = cur_h / fh;
                                let next_w = cur_w / fw;
                                let mut s2d_w = vec![0u8; next_c * cur_c * fh * fw];
                                for ky in 0..fh {
                                    for kx in 0..fw {
                                        for ic in 0..cur_c {
                                            let oc = (ky * fw + kx) * cur_c + ic;
                                            s2d_w[((oc * cur_c + ic) * fh + ky) * fw + kx] =
                                                127i8 as u8;
                                        }
                                    }
                                }
                                let sw_tid = self.graph.add_tensor(
                                    format!("{node_name}_s2d{si}_w"),
                                    vec![next_c, cur_c, fh, fw],
                                    DType::Int8,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![ws; next_c],
                                        zps: vec![0; next_c],
                                    },
                                    TensorRole::Constant,
                                    Some(s2d_w),
                                );
                                let sb_tid = self.graph.add_tensor(
                                    format!("{node_name}_s2d{si}_b"),
                                    vec![next_c],
                                    DType::Int32,
                                    QuantParam::PerChannel {
                                        axis: 0,
                                        scales: vec![in_sc * ws; next_c],
                                        zps: vec![0; next_c],
                                    },
                                    TensorRole::Constant,
                                    Some(vec![0u8; next_c * 4]),
                                );
                                let nxt = self.graph.add_tensor(
                                    format!("{node_name}_s2d{si}_out"),
                                    vec![x_sh[0], next_c, next_h, next_w],
                                    x_dtype,
                                    x_quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("{node_name}_s2d{si}"),
                                    GraphOp::Conv {
                                        stride: [fh as u32, fw as u32],
                                        pads: [0, 0, 0, 0],
                                        group: 1,
                                        dilation: [1, 1],
                                        act: ActKind::None,
                                    },
                                    vec![cur, sw_tid, sb_tid],
                                    vec![nxt],
                                );
                                cur = nxt;
                                cur_c = next_c;
                                cur_h = next_h;
                                cur_w = next_w;
                            }
                            let last_fh = fh_list[n_steps - 1];
                            let last_fw = fw_list[n_steps - 1];
                            let oc_tot = self.graph.tensors[w.0].shape[0];
                            let ic0 = self.graph.tensors[w.0].shape[1];
                            let orig_w = self.graph.tensors[w.0].const_data.as_deref().unwrap_or(&[]);
                            let mut new_w = vec![0u8; oc_tot * cur_c * last_fh * last_fw];
                            for oc in 0..oc_tot {
                                for py in 0..kh {
                                    for px in 0..kw {
                                        let mut ry = py;
                                        let mut rx = px;
                                        let mut y_digs = Vec::with_capacity(n_steps);
                                        let mut x_digs = Vec::with_capacity(n_steps);
                                        for si in 0..n_steps {
                                            y_digs.push(ry % fh_list[si]);
                                            ry /= fh_list[si];
                                            x_digs.push(rx % fw_list[si]);
                                            rx /= fw_list[si];
                                        }
                                        let last_ky = y_digs[n_steps - 1];
                                        let last_kx = x_digs[n_steps - 1];
                                        for ic in 0..ic0 {
                                            let mut c_idx = ic;
                                            let mut stride_c = ic0;
                                            for si in 0..n_steps - 1 {
                                                c_idx += (y_digs[si] * fw_list[si] + x_digs[si])
                                                    * stride_c;
                                                stride_c *= fh_list[si] * fw_list[si];
                                            }
                                            let src = ((oc * ic0 + ic) * kh + py) * kw + px;
                                            let dst = ((oc * cur_c + c_idx) * last_fh + last_ky)
                                                * last_fw
                                                + last_kx;
                                            new_w[dst] = orig_w[src];
                                        }
                                    }
                                }
                            }
                            self.graph.tensors[w.0].shape = vec![oc_tot, cur_c, last_fh, last_fw];
                            self.graph.tensors[w.0].const_data = Some(new_w);
                            self.graph.add_node(
                                node_name,
                                GraphOp::Conv {
                                    stride: [last_fh as u32, last_fw as u32],
                                    pads: [0, 0, 0, 0],
                                    group: 1,
                                    dilation: [1, 1],
                                    act: ActKind::None,
                                },
                                vec![cur, w, b],
                                vec![y],
                            );
                            return Ok(true);
                        }
                    }
                }
                self.graph.add_node(
                    node_name,
                    GraphOp::Conv {
                        stride: [strides_2d[0] as u32, strides_2d[1] as u32],
                        pads: [pads_2d[0] as u32, pads_2d[1] as u32, pads_2d[2] as u32, pads_2d[3] as u32],
                        group: grp,
                        dilation: [dil_2d[0] as u32, dil_2d[1] as u32],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
            }
            "Gemm" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                if let Some(in_batch) = self.layout.batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = self.canonical_act(&n.output[0]);
                    let w = self.get_quant_const(&n.input[1], true)?;
                    let b = self.get_quant_const(&n.input[2], false)?;
                    let trans_b = attr_int(n, "transB", 1) != 0;
                    let oc = self.graph.tensors[w.0].shape[0];
                    let out_q = self.qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| self.graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = self.graph.tensors[in_batch[0].0].dtype;
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = self.graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            vec![1, oc, 1, 1],
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        self.graph.add_node(
                            format!("{node_name}_b{bi}"),
                            GraphOp::Gemm { trans_b },
                            vec![x_b, w, b],
                            vec![y_b],
                        );
                        out_batch.push(y_b);
                    }
                    self.layout.batched_tensors.insert(out_cname, out_batch);
                    return Ok(true);
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let w = self.get_quant_const(&n.input[1], true)?;
                let b = self.get_quant_const(&n.input[2], false)?;
                let trans_b = attr_int(n, "transB", 1) != 0;
                self.graph.add_node(node_name, GraphOp::Gemm { trans_b }, vec![x, w, b], vec![y]);
            }
            "GlobalAveragePool" => {
                let in0_cname = self.canonical_act(&n.input[0]);
                if let Some(in_batch) = self.layout.batched_tensors.get(&in0_cname).cloned() {
                    let out_cname = self.canonical_act(&n.output[0]);
                    let out_q = self.qparams_of(out_cname.as_str())
                        .ok()
                        .map(|(scale, zp)| QuantParam::PerTensor { scale, zp })
                        .unwrap_or_else(|| self.graph.tensors[in_batch[0].0].quant.clone());
                    let dtype = self.graph.tensors[in_batch[0].0].dtype;
                    let c_ch = self.graph.tensors[in_batch[0].0].shape[1];
                    let mut out_batch = Vec::with_capacity(in_batch.len());
                    for (bi, x_b) in in_batch.into_iter().enumerate() {
                        let y_b = self.graph.add_tensor(
                            format!("{out_cname}_b{bi}"),
                            vec![1, c_ch, 1, 1],
                            dtype,
                            out_q.clone(),
                            TensorRole::Intermediate,
                            None,
                        );
                        self.graph.add_node(
                            format!("{node_name}_b{bi}"),
                            GraphOp::GlobalAvgPool,
                            vec![x_b],
                            vec![y_b],
                        );
                        out_batch.push(y_b);
                    }
                    self.layout.batched_tensors.insert(out_cname, out_batch);
                    return Ok(true);
                }
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                self.graph.add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
            }
            "Einsum" => {
                let eq = attr_str(n, "equation").unwrap_or("");
                if eq == "bchw,bkc->bkhw" && n.input.len() == 2 {
                    let f_name = self.resolve_alias(&n.input[0]);
                    let t_name = self.resolve_alias(&n.input[1]);
                    let feat = self.get_act(&f_name, TensorRole::Intermediate)?;
                    let mut txt = self.get_act(&t_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    let t_cname = self.canonical_act(&n.input[1]);
                    if !self.layout.transposed_3d.contains(&t_cname)
                        && !self.layout.transposed_3d.contains(&self.canonical_act(&t_name))
                    {
                        let tsh = self.graph.tensors[txt.0].shape.clone();
                        if tsh.len() == 3 && tsh[0] == 1 {
                            if let Some(&cached) = self.layout.transposed_3d_cache.get(&txt) {
                                txt = cached;
                            } else {
                                let tt = self.graph.add_tensor(
                                    format!("{}_t3d", self.graph.tensors[txt.0].name),
                                    vec![1, tsh[2], tsh[1]],
                                    self.graph.tensors[txt.0].dtype,
                                    self.graph.tensors[txt.0].quant.clone(),
                                    TensorRole::Intermediate,
                                    None,
                                );
                                self.graph.add_node(
                                    format!("Transpose_t3d_{}", self.graph.nodes.len()),
                                    GraphOp::Transpose { perm: vec![0, 2, 1] },
                                    vec![txt],
                                    vec![tt],
                                );
                                self.layout.transposed_3d_cache.insert(txt, tt);
                                txt = tt;
                            }
                        }
                    }
                    self.graph.add_node(
                        node_name,
                        GraphOp::MatMul {
                            trans_a: true,
                            trans_b: false,
                            scale_mul: 1.0,
                        },
                        vec![txt, feat],
                        vec![y],
                    );
                } else {
                    bail!("Unsupported Einsum equation '{eq}' (node {node_name})");
                }
            }
            "MatMul" => {
                let a_cname = self.canonical_act(&n.input[0]);
                let b_cname = self.canonical_act(&n.input[1]);
                let out_cname = self.canonical_act(&n.output[0]);

                // Batched multi-head dynamic MatMul: [1, H, M, K] @ [1, H, K, N] -> [1, H, M, N].
                if let (Some((a_heads, a_t)), Some((b_heads, b_t))) = (
                    self.layout.multi_head.get(&a_cname).cloned(),
                    self.layout.multi_head.get(&b_cname).cloned(),
                ) {
                    if a_heads.len() == b_heads.len() {
                        let out_q = self.qparams_of(out_cname.as_str())
                            .ok()
                            .map(|(sc, zp)| QuantParam::PerTensor { scale: sc, zp })
                            .unwrap_or(QuantParam::PerTensor { scale: 1.0 / 127.0, zp: 0 });
                        let h_dtype = self.graph.tensors[a_heads[0].0].dtype;
                        let out_sh_orig = self.shapes
                            .get(out_cname.as_str())
                            .or_else(|| self.shapes.get(n.output[0].as_str()))
                            .cloned()
                            .unwrap_or_default();
                        let (m_out, n_out) = if out_sh_orig.len() >= 2 {
                            (
                                out_sh_orig[out_sh_orig.len() - 2],
                                out_sh_orig[out_sh_orig.len() - 1],
                            )
                        } else {
                            (1, 1)
                        };
                        // Algebraic identity: (A^T @ B) == (B^T @ A)^T.
                        // - When A is lazily transposed (`a_t && !b_t`, e.g. Q @ K^T), compute K^T @ Q
                        //   with zero transposes and output lazily-transposed `[1, N, M]` (`is_t = true`)
                        //   so downstream Softmax(axis=3) runs along channel axis=1.
                        // - When BOTH A and B are lazily transposed (`a_t && b_t`, e.g. Attn @ V),
                        //   compute V^T @ Attn^T (`lhs=B, trans_a=false, rhs=A, trans_b=false`) with only
                        //   1 transpose (on V) and output lazily-transposed `[1, N, M]` (`is_t = true`)
                        //   so downstream head merge `Concat(axis=1)` into `transposed_3d` needs zero transposes!
                        let swap_trans = a_t && !b_t;
                        let swap_both = a_t && b_t;
                        let out_is_t = swap_trans || swap_both;
                        let mm_scale = self.layout.multi_head_scale.get(&a_cname).copied().unwrap_or(1.0)
                            * self.layout.multi_head_scale.get(&b_cname).copied().unwrap_or(1.0);
                        let mut out_heads = Vec::with_capacity(a_heads.len());
                        for (hi, (&ha, &hb)) in a_heads.iter().zip(b_heads.iter()).enumerate() {
                            let (lhs, rhs, ta, tb, phys_m, phys_n) = if swap_trans {
                                (hb, ha, true, false, n_out, m_out)
                            } else if swap_both {
                                (hb, ha, false, false, n_out, m_out)
                            } else {
                                (ha, hb, a_t, b_t, m_out, n_out)
                            };
                            let rhs_sh = self.graph.tensors[rhs.0].shape.clone();
                            let h_out_sh = if !tb && rhs_sh.len() == 4 && rhs_sh[2] * rhs_sh[3] == phys_n {
                                vec![1, phys_m, rhs_sh[2], rhs_sh[3]]
                            } else {
                                vec![1, phys_m, phys_n]
                            };
                            let oh = self.graph.add_tensor(
                                format!("{out_cname}_h{hi}"),
                                h_out_sh,
                                h_dtype,
                                out_q.clone(),
                                TensorRole::Intermediate,
                                None,
                            );
                            self.graph.add_node(
                                format!("{node_name}_h{hi}"),
                                GraphOp::MatMul {
                                    trans_a: ta,
                                    trans_b: tb,
                                    scale_mul: mm_scale,
                                },
                                vec![lhs, rhs],
                                vec![oh],
                            );
                            out_heads.push(oh);
                        }
                        if let Some(&wm) = self.layout.win_multi_head
                            .get(&a_cname)
                            .or_else(|| self.layout.win_multi_head.get(&b_cname))
                        {
                            self.layout.win_multi_head.insert(out_cname.clone(), wm);
                        }
                        self.layout.multi_head.insert(out_cname, (out_heads, out_is_t));
                        return Ok(true);
                    }
                }

                // Static-weight MatMul(X, W_const [K, N]) -> 1x1 Conv (supports both pre-quantized
                // per-channel DequantizeLinear(W_i8 [K, N]) and raw float initializers).
                let static_mm_weight: Option<(usize, usize, Vec<u8>, Vec<f32>)> =
                    if let Some(dq) = self.dq_by_out.get(n.input[1].as_str()) {
                        if let (Some(wq_tp), Some(ws_tp)) = (
                            self.inits.get(dq.input[0].as_str()),
                            self.inits.get(dq.input[1].as_str()),
                        ) {
                            let w_dims: Vec<usize> = wq_tp.dims.iter().map(|&d| d as usize).collect();
                            if w_dims.len() == 2 && wq_tp.data_type() == 3 {
                                let (k_dim, n_dim) = (w_dims[0], w_dims[1]);
                                let raw_kn = extract_raw_bytes(wq_tp);
                                let mut sc = extract_floats(ws_tp);
                                if sc.len() == 1 && n_dim > 1 {
                                    sc = vec![sc[0]; n_dim];
                                }
                                if raw_kn.len() == k_dim * n_dim && sc.len() == n_dim {
                                    let mut w_nk = vec![0u8; n_dim * k_dim];
                                    for o in 0..n_dim {
                                        for k in 0..k_dim {
                                            w_nk[o * k_dim + k] = raw_kn[k * n_dim + o];
                                        }
                                    }
                                    Some((k_dim, n_dim, w_nk, sc))
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else if let Some(w_tp) = self.inits.get(n.input[1].as_str()) {
                        let w_dims: Vec<usize> = w_tp.dims.iter().map(|&d| d as usize).collect();
                        if w_dims.len() == 2 {
                            let (k_dim, n_dim) = (w_dims[0], w_dims[1]);
                            let wf = extract_floats(w_tp);
                            let mut w_q = vec![0u8; n_dim * k_dim];
                            let mut w_scales = vec![0.0f32; n_dim];
                            let mut max_w_sc = 0.0f32;
                            for o in 0..n_dim {
                                let mut ma = 0.0f32;
                                for k in 0..k_dim {
                                    ma = ma.max(wf[k * n_dim + o].abs());
                                }
                                let sc = (ma / 127.0).max(1e-7);
                                w_scales[o] = sc;
                                if sc > max_w_sc {
                                    max_w_sc = sc;
                                }
                            }
                            let min_w_sc = (max_w_sc / 512.0).max(1e-7);
                            for o in 0..n_dim {
                                let sc = w_scales[o].max(min_w_sc);
                                w_scales[o] = sc;
                                for k in 0..k_dim {
                                    w_q[o * k_dim + k] =
                                        (wf[k * n_dim + o] / sc).round().clamp(-127.0, 127.0) as i8 as u8;
                                }
                            }
                            Some((k_dim, n_dim, w_q, w_scales))
                        } else {
                            None
                        }
                    } else {
                        None
                    };

                if let Some((k_dim, n_dim, w_q, w_scales)) = static_mm_weight {
                    let x_name = self.resolve_alias(&n.input[0]);
                    let mut x = self.get_act(&x_name, TensorRole::Intermediate)?;
                    let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                    {
                        let x_is_t3d = self.layout.transposed_3d.contains(&a_cname)
                            || self.layout.transposed_3d.contains(&self.canonical_act(&x_name));
                        let xsh = self.graph.tensors[x.0].shape.clone();
                        if x_is_t3d {
                            let l_dim = if xsh.len() == 4 { xsh[2] * xsh[3] } else { xsh[2] };
                            self.graph.tensors[y.0].shape = if xsh.len() == 4
                                && (l_dim <= 64 || (xsh[2] > 1 && xsh[3] > 1))
                            {
                                vec![1, n_dim, xsh[2], xsh[3]]
                            } else {
                                vec![1, n_dim, l_dim]
                            };
                            self.layout.transposed_3d.insert(out_cname.clone());
                            if let Some(&wp) = self.layout.win_partition.get(&a_cname) {
                                self.layout.win_partition.insert(out_cname.clone(), wp);
                            }
                        } else if xsh.len() == 3 && (xsh[0] == 1 || xsh[1] == 1) && xsh[2] == k_dim
                        {
                            let t_len = if xsh[0] == 1 { xsh[1] } else { xsh[0] };
                            x = self.ensure_transposed_3d(x, t_len, k_dim);
                            self.graph.tensors[y.0].shape = vec![1, n_dim, t_len];
                            self.layout.transposed_3d.insert(out_cname.clone());
                        }
                        let in_sc = match self.graph.tensors[x.0].quant {
                            QuantParam::PerTensor { scale, .. } => scale,
                            _ => 1.0,
                        };
                        let w_tid = self.graph.add_tensor(
                            format!("{node_name}_mm_w"),
                            vec![n_dim, k_dim, 1, 1],
                            DType::Int8,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: w_scales.clone(),
                                zps: vec![0; n_dim],
                            },
                            TensorRole::Constant,
                            Some(w_q),
                        );
                        let b_tid = self.graph.add_tensor(
                            format!("{node_name}_mm_b"),
                            vec![n_dim],
                            DType::Int32,
                            QuantParam::PerChannel {
                                axis: 0,
                                scales: w_scales.iter().map(|&s| s * in_sc).collect(),
                                zps: vec![0; n_dim],
                            },
                            TensorRole::Constant,
                            Some(vec![0u8; n_dim * 4]),
                        );
                        self.graph.add_node(
                            node_name,
                            GraphOp::Conv {
                                stride: [1, 1],
                                pads: [0, 0, 0, 0],
                                group: 1,
                                dilation: [1, 1],
                                act: ActKind::None,
                            },
                            vec![x, w_tid, b_tid],
                            vec![y],
                        );
                        return Ok(true);
                    }
                }

                // Dynamic 3D/4D single-head MatMul(A, B).
                let a_name = self.resolve_alias(&n.input[0]);
                let b_name = self.resolve_alias(&n.input[1]);
                let a = self.get_act(&a_name, TensorRole::Intermediate)?;
                let b = self.get_act(&b_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                self.graph.add_node(
                    node_name,
                    GraphOp::MatMul {
                        trans_a: false,
                        trans_b: false,
                        scale_mul: 1.0,
                    },
                    vec![a, b],
                    vec![y],
                );
            }
            "ConvTranspose" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let w = self.get_quant_const(&n.input[1], true)?;
                let b = if n.input.len() > 2 && self.dq_by_out.contains_key(n.input[2].as_str()) {
                    self.get_quant_const(&n.input[2], false)?
                } else {
                    let oc = self.graph.tensors[w.0].shape[1];
                    let in_sc = match self.graph.tensors[x.0].quant {
                        QuantParam::PerTensor { scale, .. } => scale,
                        _ => 1.0,
                    };
                    let b_scales = match &self.graph.tensors[w.0].quant {
                        QuantParam::PerChannel { scales, .. } => {
                            scales.iter().map(|&ws| ws * in_sc).collect()
                        }
                        _ => vec![in_sc; oc],
                    };
                    self.graph.add_tensor(
                        format!("{node_name}_zero_b"),
                        vec![oc],
                        DType::Int32,
                        QuantParam::PerChannel {
                            axis: 0,
                            scales: b_scales,
                            zps: vec![0; oc],
                        },
                        TensorRole::Constant,
                        Some(vec![0u8; oc * 4]),
                    )
                };
                let grp = attr_int(n, "group", 1) as u32;
                let mut pads = attr_ints(n, "pads", &[0, 0, 0, 0]);
                let strides = attr_ints(n, "strides", &[1, 1]);
                let dil = attr_ints(n, "dilations", &[1, 1]);
                if pads.iter().all(|&v| v == 0) {
                    if let Some(ap) = attr_str(n, "auto_pad") {
                        if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                            let xsh = &self.graph.tensors[x.0].shape;
                            let ysh = &self.graph.tensors[y.0].shape;
                            let wsh = &self.graph.tensors[w.0].shape;
                            if xsh.len() == 4 && ysh.len() == 4 && wsh.len() == 4 {
                                let eff_kh = (wsh[2] as i64 - 1) * dil[0] + 1;
                                let eff_kw = (wsh[3] as i64 - 1) * dil[1] + 1;
                                let ph = ((ysh[2] as i64 - 1) * strides[0] + eff_kh - xsh[2] as i64).max(0);
                                let pw = ((ysh[3] as i64 - 1) * strides[1] + eff_kw - xsh[3] as i64).max(0);
                                let (pt, pl) = if ap == "SAME_LOWER" {
                                    ((ph + 1) / 2, (pw + 1) / 2)
                                } else {
                                    (ph / 2, pw / 2)
                                };
                                pads = vec![pt, pl, ph - pt, pw - pl];
                            }
                        }
                    }
                }
                self.graph.add_node(
                    node_name,
                    GraphOp::ConvTranspose {
                        stride: [strides[0] as u32, strides[1] as u32],
                        pads: [pads[0] as u32, pads[1] as u32, pads[2] as u32, pads[3] as u32],
                        group: grp,
                        dilation: [dil[0] as u32, dil[1] as u32],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
            }
            "AveragePool" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let k = attr_ints(n, "kernel_shape", &[1, 1]);
                let s = attr_ints(n, "strides", &[1, 1]);
                let p = attr_ints(n, "pads", &[0, 0, 0, 0]);
                self.graph.add_node(
                    node_name,
                    GraphOp::AvgPool {
                        kernel: [k[0] as u32, k[1] as u32],
                        stride: [s[0] as u32, s[1] as u32],
                        pads: [p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32],
                    },
                    vec![x],
                    vec![y],
                );
            }
            "MaxPool" => {
                let x_name = self.resolve_alias(&n.input[0]);
                let x = self.get_act(&x_name, TensorRole::Intermediate)?;
                let y = self.get_act(&n.output[0], TensorRole::Intermediate)?;
                let k = attr_ints(n, "kernel_shape", &[1, 1]);
                let s = attr_ints(n, "strides", &[1, 1]);
                let mut p = attr_ints(n, "pads", &[0, 0, 0, 0]);
                if p.iter().all(|&v| v == 0) {
                    if let Some(ap) = attr_str(n, "auto_pad") {
                        if ap == "SAME_UPPER" || ap == "SAME_LOWER" {
                            let xsh = &self.graph.tensors[x.0].shape;
                            let ysh = &self.graph.tensors[y.0].shape;
                            let ph = ((ysh[2] as i64 - 1) * s[0] + k[0] - xsh[2] as i64).max(0);
                            let pw = ((ysh[3] as i64 - 1) * s[1] + k[1] - xsh[3] as i64).max(0);
                            let (pt, pl) = if ap == "SAME_LOWER" {
                                ((ph + 1) / 2, (pw + 1) / 2)
                            } else {
                                (ph / 2, pw / 2)
                            };
                            p = vec![pt, pl, ph - pt, pw - pl];
                        }
                    }
                }
                self.graph.add_node(
                    node_name,
                    GraphOp::MaxPool {
                        kernel: [k[0] as u32, k[1] as u32],
                        stride: [s[0] as u32, s[1] as u32],
                        pads: [p[0] as u32, p[1] as u32, p[2] as u32, p[3] as u32],
                    },
                    vec![x],
                    vec![y],
                );
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
