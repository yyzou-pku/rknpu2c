// SPDX-License-Identifier: AGPL-3.0-only
//! Convolution, matrix multiplication, and pooling ONNX -> `Graph IR` importers.

use super::ctx::ImportCtx;
use super::proto;
use super::proto_util::*;
use crate::ir::graph::{ActKind, GraphOp};
use anyhow::{bail, Result};

/// Compute explicit `[top, left, bottom, right]` pads, resolving `SAME_UPPER` / `SAME_LOWER`
/// when `auto_pad` is set and explicit `pads` are all zero.
fn resolve_auto_pad(
    n: &proto::NodeProto,
    xsh: &[usize],
    ysh: &[usize],
    kernel: [i64; 2],
    strides: [i64; 2],
    dil: [i64; 2],
    mut pads: Vec<i64>,
) -> [u32; 4] {
    if pads.iter().all(|&v| v == 0) {
        if let Some(ap) = attr_str(n, "auto_pad") {
            if (ap == "SAME_UPPER" || ap == "SAME_LOWER") && xsh.len() == 4 && ysh.len() == 4 {
                let eff_kh = (kernel[0] - 1) * dil[0] + 1;
                let eff_kw = (kernel[1] - 1) * dil[1] + 1;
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
    [pads[0] as u32, pads[1] as u32, pads[2] as u32, pads[3] as u32]
}

impl<'a> ImportCtx<'a> {
    pub(super) fn emit_conv_op(&mut self, n: &'a proto::NodeProto, node_name: String) -> Result<bool> {
        match n.op_type() {
            "Conv" => {
                let had_out_shape = self.has_known_shape(&n.output[0]);
                let (x, y) = self.unary_io(n)?;
                let w = self.get_quant_const(&n.input[1], true)?;
                let oc = self.graph.tensors[w.0].shape[0];
                let b = self.get_conv_bias(n, &node_name, x, w, oc)?;
                let grp = attr_int(n, "group", 1) as u32;
                let is_1d = self.graph.tensors[w.0].shape.len() == 3;
                let (strides_2d, pads_raw, dil_2d) = if is_1d {
                    let s1 = attr_ints(n, "strides", &[1]);
                    let p1 = attr_ints(n, "pads", &[0, 0]);
                    let d1 = attr_ints(n, "dilations", &[1]);
                    for tid in [w, x, y] {
                        if self.graph.tensors[tid.0].shape.len() == 3 {
                            self.graph.tensors[tid.0].shape.push(1);
                        }
                    }
                    (
                        vec![s1[0], 1],
                        vec![p1[0], 0, *p1.get(1).unwrap_or(&p1[0]), 0],
                        vec![d1[0], 1],
                    )
                } else {
                    (
                        attr_ints(n, "strides", &[1, 1]),
                        attr_ints(n, "pads", &[0, 0, 0, 0]),
                        attr_ints(n, "dilations", &[1, 1]),
                    )
                };
                let kh = self.graph.tensors[w.0].shape[2];
                let kw = self.graph.tensors[w.0].shape[3];
                if !had_out_shape && self.graph.tensors[x.0].shape.len() == 4 {
                    let xsh = self.graph.tensors[x.0].shape.clone();
                    let sy = strides_2d[0].max(1) as usize;
                    let sx = strides_2d[1].max(1) as usize;
                    let dy = dil_2d[0].max(1) as usize;
                    let dx = dil_2d[1].max(1) as usize;
                    let ap = attr_str(n, "auto_pad");
                    let (oh, ow) = if matches!(ap, Some("SAME_UPPER" | "SAME_LOWER")) {
                        (xsh[2].div_ceil(sy), xsh[3].div_ceil(sx))
                    } else {
                        let eff_kh = (kh - 1) * dy + 1;
                        let eff_kw = (kw - 1) * dx + 1;
                        let oh = (xsh[2] + pads_raw[0] as usize + pads_raw[2] as usize)
                            .saturating_sub(eff_kh)
                            / sy
                            + 1;
                        let ow = (xsh[3] + pads_raw[1] as usize + pads_raw[3] as usize)
                            .saturating_sub(eff_kw)
                            / sx
                            + 1;
                        (oh, ow)
                    };
                    self.set_inferred_shape(y, &n.output[0], vec![xsh[0], oc, oh, ow]);
                }
                let pads = resolve_auto_pad(
                    n,
                    &self.graph.tensors[x.0].shape,
                    &self.graph.tensors[y.0].shape,
                    [kh as i64, kw as i64],
                    [strides_2d[0], strides_2d[1]],
                    [dil_2d[0], dil_2d[1]],
                    pads_raw,
                );
                let sy = strides_2d[0] as usize;
                let sx = strides_2d[1] as usize;
                // Factor non-overlapping large-kernel patch-embedding Conv (e.g. CLIP ViT 32x32 s=32)
                // into exact SpaceToDepth Conv steps (k <= 4) + final Conv with reordered weights.
                if !is_1d
                    && grp == 1
                    && pads == [0, 0, 0, 0]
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
                            let in_sc = self.graph.tensor_scale(x);
                            let ws = 1.0f32 / 127.0f32;
                            let mut cur = x;
                            let (mut cur_c, mut cur_h, mut cur_w) = (x_sh[1], x_sh[2], x_sh[3]);
                            for si in 0..n_steps - 1 {
                                let (fh, fw) = (fh_list[si], fw_list[si]);
                                let (next_c, next_h, next_w) =
                                    (cur_c * fh * fw, cur_h / fh, cur_w / fw);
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
                                let w_scales = vec![ws; next_c];
                                let sw_tid = self.graph.add_weight_i8(
                                    format!("{node_name}_s2d{si}_w"),
                                    vec![next_c, cur_c, fh, fw],
                                    w_scales.clone(),
                                    s2d_w,
                                );
                                let sb_tid = self.graph.add_zero_bias(
                                    format!("{node_name}_s2d{si}_b"),
                                    in_sc,
                                    &w_scales,
                                );
                                let nxt = self.graph.add_intermediate_like(
                                    format!("{node_name}_s2d{si}_out"),
                                    x,
                                    vec![x_sh[0], next_c, next_h, next_w],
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
                                (cur_c, cur_h, cur_w) = (next_c, next_h, next_w);
                            }
                            let (last_fh, last_fw) = (fh_list[n_steps - 1], fw_list[n_steps - 1]);
                            let oc_tot = self.graph.tensors[w.0].shape[0];
                            let ic0 = self.graph.tensors[w.0].shape[1];
                            let orig_w = self.graph.tensors[w.0].const_data.as_deref().unwrap_or(&[]);
                            let mut new_w = vec![0u8; oc_tot * cur_c * last_fh * last_fw];
                            for oc in 0..oc_tot {
                                for py in 0..kh {
                                    for px in 0..kw {
                                        let (mut ry, mut rx) = (py, px);
                                        let mut y_digs = Vec::with_capacity(n_steps);
                                        let mut x_digs = Vec::with_capacity(n_steps);
                                        for si in 0..n_steps {
                                            y_digs.push(ry % fh_list[si]);
                                            ry /= fh_list[si];
                                            x_digs.push(rx % fw_list[si]);
                                            rx /= fw_list[si];
                                        }
                                        let (last_ky, last_kx) =
                                            (y_digs[n_steps - 1], x_digs[n_steps - 1]);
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
                        pads,
                        group: grp,
                        dilation: [dil_2d[0] as u32, dil_2d[1] as u32],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
            }
            "Gemm" => {
                let (x, y) = self.unary_io(n)?;
                let w = self.get_quant_const(&n.input[1], true)?;
                let b = self.get_quant_const(&n.input[2], false)?;
                let trans_b = attr_int(n, "transB", 1) != 0;
                self.graph
                    .add_node(node_name, GraphOp::Gemm { trans_b }, vec![x, w, b], vec![y]);
            }
            "GlobalAveragePool" => {
                let had_out_shape = self.has_known_shape(&n.output[0]);
                let (x, y) = self.unary_io(n)?;
                if !had_out_shape && self.graph.tensors[x.0].shape.len() == 4 {
                    let xsh = &self.graph.tensors[x.0].shape;
                    let inferred = vec![xsh[0], xsh[1], 1, 1];
                    self.set_inferred_shape(y, &n.output[0], inferred);
                }
                self.graph
                    .add_node(node_name, GraphOp::GlobalAvgPool, vec![x], vec![y]);
            }
            "Einsum" => {
                let eq = attr_str(n, "equation").unwrap_or("");
                if n.input.len() == 2 {
                    let (a, b, y) = self.binary_io(n)?;
                    self.graph.emit_einsum(node_name, a, b, y, eq.to_string());
                } else {
                    bail!("Unsupported Einsum equation '{eq}' (node {node_name})");
                }
            }
            "MatMul" => {
                // Static-weight MatMul(X, W_const [K, N]): attach transposed `[N, K]` INT8 weight
                // as a Constant GraphTensor; `NdTo4dPass` lowers to 1x1 Conv with NLC layout.
                if let Some((k_dim, n_dim, w_q, w_scales, w_f32_nk)) =
                    self.extract_static_matmul_weight(&n.input[1])
                {
                    let (x, y) = self.unary_io(n)?;
                    let w_tid = self.graph.add_weight_i8(
                        format!("{node_name}_mm_w"),
                        vec![n_dim, k_dim],
                        w_scales,
                        w_q,
                    );
                    self.graph.tensors[w_tid.0].fp32_const = w_f32_nk;
                    self.graph.add_node(
                        node_name,
                        GraphOp::MatMul {
                            trans_a: false,
                            trans_b: true,
                            scale_mul: 1.0,
                        },
                        vec![x, w_tid],
                        vec![y],
                    );
                    return Ok(true);
                }

                // Static-weight LHS MatMul(W_const, X) (e.g. RFFT basis `[2, B, fft]` in STFT).
                if let Some((c_vals, c_dims)) = self.resolve_const_f32_with_shape(&n.input[0]) {
                    let b = self.act_in(&n.input[1])?;
                    let y = self.act_out_or(&n.output[0], b)?;
                    let a = self.add_const_f32_shaped(format!("{node_name}_mm_lhs"), c_dims, &c_vals);
                    self.graph.add_node(
                        node_name,
                        GraphOp::MatMul { trans_a: false, trans_b: false, scale_mul: 1.0 },
                        vec![a, b],
                        vec![y],
                    );
                    return Ok(true);
                }

                // Dynamic N-D MatMul(A, B).
                let (a, b, y) = self.binary_io(n)?;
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
                let had_out_shape = self.has_known_shape(&n.output[0]);
                let (x, y) = self.unary_io(n)?;
                let w = self.get_quant_const(&n.input[1], true)?;
                let oc = self.graph.tensors[w.0].shape[1];
                let b = self.get_conv_bias(n, &node_name, x, w, oc)?;
                let grp = attr_int(n, "group", 1) as u32;
                let strides = attr_ints(n, "strides", &[1, 1]);
                let dil = attr_ints(n, "dilations", &[1, 1]);
                let out_pad = attr_ints(n, "output_padding", &[0, 0]);
                let pads_raw = attr_ints(n, "pads", &[0, 0, 0, 0]);
                let wsh = self.graph.tensors[w.0].shape.clone();
                if !had_out_shape && self.graph.tensors[x.0].shape.len() == 4 {
                    let xsh = &self.graph.tensors[x.0].shape;
                    let sy = strides[0].max(1) as usize;
                    let sx = strides[1].max(1) as usize;
                    let dy = dil[0].max(1) as usize;
                    let dx = dil[1].max(1) as usize;
                    let oh = ((xsh[2] - 1) * sy + (wsh[2] - 1) * dy + 1 + out_pad[0] as usize)
                        .saturating_sub(pads_raw[0] as usize + pads_raw[2] as usize);
                    let ow = ((xsh[3] - 1) * sx + (wsh[3] - 1) * dx + 1 + out_pad[1] as usize)
                        .saturating_sub(pads_raw[1] as usize + pads_raw[3] as usize);
                    let inferred = vec![xsh[0], oc * grp as usize, oh, ow];
                    self.set_inferred_shape(y, &n.output[0], inferred);
                }
                let pads = resolve_auto_pad(
                    n,
                    &self.graph.tensors[x.0].shape,
                    &self.graph.tensors[y.0].shape,
                    [wsh[2] as i64, wsh[3] as i64],
                    [strides[0], strides[1]],
                    [dil[0], dil[1]],
                    pads_raw,
                );
                self.graph.add_node(
                    node_name,
                    GraphOp::ConvTranspose {
                        stride: [strides[0] as u32, strides[1] as u32],
                        pads,
                        group: grp,
                        dilation: [dil[0] as u32, dil[1] as u32],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
            }
            "AveragePool" => {
                let had_out_shape = self.has_known_shape(&n.output[0]);
                let (x, y) = self.unary_io(n)?;
                let k = attr_ints(n, "kernel_shape", &[1, 1]);
                let s = attr_ints(n, "strides", &[1, 1]);
                let p = attr_ints(n, "pads", &[0, 0, 0, 0]);
                if !had_out_shape && self.graph.tensors[x.0].shape.len() == 4 {
                    let xsh = &self.graph.tensors[x.0].shape;
                    let sy = s[0].max(1) as usize;
                    let sx = s[1].max(1) as usize;
                    let oh = (xsh[2] + p[0] as usize + p[2] as usize).saturating_sub(k[0] as usize) / sy + 1;
                    let ow = (xsh[3] + p[1] as usize + p[3] as usize).saturating_sub(k[1] as usize) / sx + 1;
                    let inferred = vec![xsh[0], xsh[1], oh, ow];
                    self.set_inferred_shape(y, &n.output[0], inferred);
                }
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
                let had_out_shape = self.has_known_shape(&n.output[0]);
                let (x, y) = self.unary_io(n)?;
                let k = attr_ints(n, "kernel_shape", &[1, 1]);
                let s = attr_ints(n, "strides", &[1, 1]);
                let pads_raw = attr_ints(n, "pads", &[0, 0, 0, 0]);
                if !had_out_shape && self.graph.tensors[x.0].shape.len() == 4 {
                    let xsh = &self.graph.tensors[x.0].shape;
                    let sy = s[0].max(1) as usize;
                    let sx = s[1].max(1) as usize;
                    let ap = attr_str(n, "auto_pad");
                    let (oh, ow) = if matches!(ap, Some("SAME_UPPER" | "SAME_LOWER")) {
                        (xsh[2].div_ceil(sy), xsh[3].div_ceil(sx))
                    } else {
                        let oh = (xsh[2] + pads_raw[0] as usize + pads_raw[2] as usize)
                            .saturating_sub(k[0] as usize)
                            / sy
                            + 1;
                        let ow = (xsh[3] + pads_raw[1] as usize + pads_raw[3] as usize)
                            .saturating_sub(k[1] as usize)
                            / sx
                            + 1;
                        (oh, ow)
                    };
                    let inferred = vec![xsh[0], xsh[1], oh, ow];
                    self.set_inferred_shape(y, &n.output[0], inferred);
                }
                let pads = resolve_auto_pad(
                    n,
                    &self.graph.tensors[x.0].shape,
                    &self.graph.tensors[y.0].shape,
                    [k[0], k[1]],
                    [s[0], s[1]],
                    [1, 1],
                    pads_raw,
                );
                self.graph.add_node(
                    node_name,
                    GraphOp::MaxPool {
                        kernel: [k[0] as u32, k[1] as u32],
                        stride: [s[0] as u32, s[1] as u32],
                        pads,
                    },
                    vec![x],
                    vec![y],
                );
            }
            _ => return Ok(false),
        }
        Ok(true)
    }

    /// Extract static 2D `[K, N]` MatMul weights (either pre-quantized INT8 DQ or raw FP32 init)
    /// transposed to `[N, K]` INT8 with per-output-channel scales.
    fn extract_static_matmul_weight(
        &self,
        w_in: &str,
    ) -> Option<(usize, usize, Vec<u8>, Vec<f32>, Option<Vec<f32>>)> {
        if let Some(dq) = self.dq_by_out.get(w_in) {
            let wq_tp = self.inits.get(dq.input[0].as_str())?;
            let ws_tp = self.inits.get(dq.input[1].as_str())?;
            let w_dims: Vec<usize> = wq_tp.dims.iter().map(|&d| d as usize).collect();
            if w_dims.len() != 2 || wq_tp.data_type() != 3 {
                return None;
            }
            let (k_dim, n_dim) = (w_dims[0], w_dims[1]);
            let raw_kn = extract_raw_bytes(wq_tp);
            let mut sc = extract_floats(ws_tp);
            if sc.len() == 1 && n_dim > 1 {
                sc = vec![sc[0]; n_dim];
            }
            if raw_kn.len() != k_dim * n_dim || sc.len() != n_dim {
                return None;
            }
            let mut w_nk = vec![0u8; n_dim * k_dim];
            for o in 0..n_dim {
                for k in 0..k_dim {
                    w_nk[o * k_dim + k] = raw_kn[k * n_dim + o];
                }
            }
            let w_f32_nk = self
                .orig_fp32_consts
                .and_then(|m| m.get(dq.input[0].as_str()))
                .filter(|wf| wf.len() == k_dim * n_dim)
                .map(|wf| {
                    let mut out = vec![0.0f32; n_dim * k_dim];
                    for o in 0..n_dim {
                        for k in 0..k_dim {
                            out[o * k_dim + k] = wf[k * n_dim + o];
                        }
                    }
                    out
                });
            return Some((k_dim, n_dim, w_nk, sc, w_f32_nk));
        }

        let w_tp = self.inits.get(w_in)?;
        let w_dims: Vec<usize> = w_tp.dims.iter().map(|&d| d as usize).collect();
        if w_dims.len() != 2 {
            return None;
        }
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
            max_w_sc = max_w_sc.max(sc);
        }
        let min_w_sc = (max_w_sc / 512.0).max(1e-7);
        let mut w_f32_nk = vec![0.0f32; n_dim * k_dim];
        for o in 0..n_dim {
            let sc = w_scales[o].max(min_w_sc);
            w_scales[o] = sc;
            for k in 0..k_dim {
                let v = wf[k * n_dim + o];
                w_f32_nk[o * k_dim + k] = v;
                w_q[o * k_dim + k] = (v / sc).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
        Some((k_dim, n_dim, w_q, w_scales, Some(w_f32_nk)))
    }
}
