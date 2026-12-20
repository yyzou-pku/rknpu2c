// SPDX-License-Identifier: AGPL-3.0-only
//! Lower high-level semantic macro `GraphOp`s (`L2Norm`, `ChannelSubsample`,
//! `MaxSigmoidAttn`, `DflHead`) into standard `GraphOp`s before downstream canonicalization.

use crate::ir::graph::{ActKind, DType, GraphOp, NodeId, QuantParam, TensorId, TensorRole, ValueRange};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

pub struct LowerMacroOpsPattern;

impl RewritePattern for LowerMacroOpsPattern {
    fn name(&self) -> &'static str {
        "LowerMacroOps"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["L2Norm", "ChannelSubsample", "MaxSigmoidAttn", "DflHead", "StftMelLog"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        match n.op {
            GraphOp::L2Norm => {
                let (x, y) = (n.inputs[0], n.outputs[0]);
                let x_sh = rewriter.graph.tensors[x.0].shape.clone();
                let c_in = x_sh[1];
                let x_dtype = rewriter.graph.tensors[x.0].dtype;
                let x_sc = match &rewriter.graph.tensors[x.0].quant {
                    QuantParam::PerTensor { scale, .. } => *scale,
                    _ => 1.0 / 127.0,
                };
                let x_max = (127.0 * x_sc).max(1e-3);
                let sq_max = (x_max * x_max).max(1e-4);
                let sq_sc = sq_max / 255.0;
                let sq_tid = rewriter.graph.add_intermediate(
                    format!("{}_sq", n.name),
                    x_sh.clone(),
                    x_dtype,
                    QuantParam::PerTensor { scale: sq_sc, zp: -128 },
                );
                rewriter.emit(format!("{}_sq", n.name), GraphOp::Mul, vec![x, x], vec![sq_tid]);

                let sum_max = (sq_max * (c_in as f32) * 0.25).max(1.0);
                let inv_max = 4.0f32;
                let ws = 1.0f32 / 127.0f32;
                let w_tid = rewriter.graph.add_weight_i8(
                    format!("{}_sum_w", n.name),
                    vec![1, c_in, 1, 1],
                    vec![ws],
                    vec![127i8 as u8; c_in],
                );
                let b_tid = rewriter.graph.add_zero_bias(format!("{}_sum_b", n.name), sq_sc, &[ws]);
                let mut inv_sh = x_sh;
                inv_sh[1] = 1;
                let inv_tid = rewriter.graph.add_intermediate(
                    format!("{}_inv", n.name),
                    inv_sh,
                    x_dtype,
                    QuantParam::PerTensor { scale: inv_max / 255.0, zp: -128 },
                );
                rewriter.graph.tensors[inv_tid.0].qmeta.pre_act_range =
                    Some(ValueRange::new(0.0, sum_max));
                rewriter.graph.tensors[inv_tid.0].qmeta.calib_range =
                    Some(ValueRange::new(0.0, inv_max));
                rewriter.emit(
                    format!("{}_rsqrt", n.name),
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::rsqrt(1e-12),
                    },
                    vec![sq_tid, w_tid, b_tid],
                    vec![inv_tid],
                );
                rewriter.emit(n.name, GraphOp::Mul, vec![x, inv_tid], vec![y]);
                Ok(true)
            }
            GraphOp::ChannelSubsample { stride_c } => {
                let (x, y) = (n.inputs[0], n.outputs[0]);
                let ic = rewriter.graph.tensors[x.0].shape[1];
                let oc = rewriter.graph.tensors[y.0].shape[1];
                let in_scale = rewriter.graph.tensor_scale(x);
                let ws = 1.0f32 / 127.0f32;
                let mut w_data = vec![0u8; oc * ic];
                for o in 0..oc {
                    let src_c = o * stride_c;
                    if src_c < ic {
                        w_data[o * ic + src_c] = 127i8 as u8;
                    }
                }
                let w_scales = vec![ws; oc];
                let w = rewriter.graph.add_weight_i8(
                    format!("{}_w", n.name),
                    vec![oc, ic, 1, 1],
                    w_scales.clone(),
                    w_data,
                );
                let b = rewriter.graph.add_zero_bias(format!("{}_b", n.name), in_scale, &w_scales);
                rewriter.emit(
                    n.name,
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    vec![x, w, b],
                    vec![y],
                );
                Ok(true)
            }
            GraphOp::MaxSigmoidAttn { m_heads, c_head, n_text, h, w } => {
                let (feat, guide, y) = (n.inputs[0], n.inputs[1], n.outputs[0]);
                let mut f_heads = Vec::with_capacity(m_heads);
                let mut g_heads = Vec::with_capacity(m_heads);
                for mi in 0..m_heads {
                    f_heads.push(rewriter.graph.add_intermediate_like(
                        format!("{}_fh{mi}", n.name),
                        feat,
                        vec![1, c_head, h, w],
                    ));
                    g_heads.push(rewriter.graph.add_intermediate_like(
                        format!("{}_gh{mi}", n.name),
                        guide,
                        vec![1, c_head, n_text],
                    ));
                }
                rewriter.emit(
                    format!("{}_fsplit", n.name),
                    GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] },
                    vec![feat],
                    f_heads.clone(),
                );
                rewriter.emit(
                    format!("{}_gsplit", n.name),
                    GraphOp::Split { axis: 1, splits: vec![c_head; m_heads] },
                    vec![guide],
                    g_heads.clone(),
                );
                let mut max_outs = Vec::with_capacity(m_heads);
                for mi in 0..m_heads {
                    let mm_out = rewriter.graph.add_intermediate_like(
                        format!("{}_mm{mi}", n.name),
                        y,
                        vec![1, n_text, h, w],
                    );
                    rewriter.emit(
                        format!("{}_mm{mi}", n.name),
                        GraphOp::MatMul { trans_a: true, trans_b: false, scale_mul: 1.0 },
                        vec![g_heads[mi], f_heads[mi]],
                        vec![mm_out],
                    );
                    let mx_out = rewriter.graph.add_intermediate_like(
                        format!("{}_mx{mi}", n.name),
                        y,
                        vec![1, 1, h, w],
                    );
                    rewriter.emit(
                        format!("{}_mx{mi}", n.name),
                        GraphOp::ReduceMax { axis: 1 },
                        vec![mm_out],
                        vec![mx_out],
                    );
                    max_outs.push(mx_out);
                }
                rewriter.emit(n.name, GraphOp::Concat { axis: 1 }, max_outs, vec![y]);
                Ok(true)
            }
            GraphOp::DflHead { n_groups, n_bins, w_vals, h, w } => {
                let (x, y) = (n.inputs[0], n.outputs[0]);
                let dtype = rewriter.graph.tensors[x.0].dtype;
                let sm_quant = QuantParam::PerTensor { scale: 1.0 / 255.0, zp: -128 };
                let mut g_ins = Vec::with_capacity(n_groups);
                for gi in 0..n_groups {
                    g_ins.push(rewriter.graph.add_intermediate_like(
                        format!("{}_g{gi}", n.name),
                        x,
                        vec![1, n_bins, h, w],
                    ));
                }
                rewriter.emit(
                    format!("{}_split", n.name),
                    GraphOp::Split { axis: 1, splits: vec![n_bins; n_groups] },
                    vec![x],
                    g_ins.clone(),
                );
                let w_max = w_vals.iter().map(|v| v.abs()).fold(1e-6f32, f32::max);
                let ws = w_max / 127.0;
                let w_q: Vec<u8> = w_vals
                    .iter()
                    .map(|&v| (v / ws).round().clamp(-127.0, 127.0) as i8 as u8)
                    .collect();
                let mut g_outs = Vec::with_capacity(n_groups);
                for gi in 0..n_groups {
                    let sm_out = rewriter.graph.add_intermediate(
                        format!("{}_sm{gi}", n.name),
                        vec![1, n_bins, h, w],
                        dtype,
                        sm_quant.clone(),
                    );
                    rewriter.emit(
                        format!("{}_sm{gi}", n.name),
                        GraphOp::Softmax { axis: 1 },
                        vec![g_ins[gi]],
                        vec![sm_out],
                    );
                    let w_tid = rewriter.graph.add_weight_i8(
                        format!("{}_w{gi}", n.name),
                        vec![1, n_bins, 1, 1],
                        vec![ws],
                        w_q.clone(),
                    );
                    let b_tid =
                        rewriter.graph.add_zero_bias(format!("{}_b{gi}", n.name), 1.0 / 255.0, &[ws]);
                    let go = rewriter.graph.add_intermediate_like(
                        format!("{}_o{gi}", n.name),
                        y,
                        vec![1, 1, h, w],
                    );
                    rewriter.emit(
                        format!("{}_proj{gi}", n.name),
                        GraphOp::Conv {
                            stride: [1, 1],
                            pads: [0, 0, 0, 0],
                            group: 1,
                            dilation: [1, 1],
                            act: ActKind::None,
                        },
                        vec![sm_out, w_tid, b_tid],
                        vec![go],
                    );
                    g_outs.push(go);
                }
                rewriter.emit(n.name, GraphOp::Concat { axis: 1 }, g_outs, vec![y]);
                Ok(true)
            }
            GraphOp::StftMelLog {
                frame_len,
                win_steps,
                hop_steps,
                n_frames,
                mag_scale: _,
                mag_zp: _,
                mel_scale,
            } => {
                let (x, rfft_tid, hann_tid, mel_w, mel_b) =
                    (n.inputs[0], n.inputs[1], n.inputs[2], n.inputs[3], n.inputs[4]);
                let y = n.outputs[0];
                let x_sh = rewriter.graph.tensors[x.0].shape.clone();
                let total_samples: usize = x_sh.iter().product();
                let kw = frame_len / 16;
                let kh = win_steps;
                let in_rows = total_samples / frame_len;
                let n_valid = in_rows.div_ceil(hop_steps).min(n_frames);
                let need_rows = (n_valid - 1) * hop_steps + kh;
                let pad_b = need_rows.saturating_sub(in_rows);

                let rfft_dims = rewriter.graph.tensors[rfft_tid.0].shape.clone();
                let rfft_f: Vec<f32> = rewriter.graph.tensors[rfft_tid.0]
                    .const_data
                    .as_deref()
                    .unwrap_or(&[])
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let hann_f: Vec<f32> = rewriter.graph.tensors[hann_tid.0]
                    .const_data
                    .as_deref()
                    .unwrap_or(&[])
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let n_bins = rfft_dims[1];
                // RV1126B F3 FP16 DWConv requires channel count to be a multiple of 16;
                // zero-padding `n_bins` (e.g. 257 -> 272) keeps all ComplexAbs ops 16-aligned
                // with zero extra data movement.
                let n_bins_pad = (n_bins + 15) & !15;
                let fft_len = rfft_dims[2];
                let x_dtype = rewriter.graph.tensors[x.0].dtype;
                let y_dtype = rewriter.graph.tensors[y.0].dtype;

                // Execute the high-dynamic-range STFT -> ComplexAbs -> Mel -> Log frontend in FP16:
                // uniform INT8 quantization of spectral magnitude (`mag_scale ~ 0.11`) wipes out
                // low-energy frequency bins before `Log(mel + eps)`, causing severe log-mel distortion.
                // Reinterpreting 1D Int8 `[1, L]` as `[1, 16, in_rows, kw]` is byte-identical in
                // Int8 NC1HWC2 (`c2 = 16`), so `DataConvert(I8->Fp16)` produces valid FP16 NC1HWC2.
                let x_fp16 = if x_dtype == DType::Fp16 {
                    x
                } else {
                    let t = rewriter.graph.add_intermediate(
                        "stft_x_fp16",
                        vec![1, 16, in_rows, kw],
                        DType::Fp16,
                        QuantParam::None,
                    );
                    rewriter.emit(
                        "stft_x_to_fp16",
                        GraphOp::DataConvert { dst_dtype: DType::Fp16 },
                        vec![x],
                        vec![t],
                    );
                    t
                };

                let add_f32_const = |g: &mut crate::ir::graph::Graph,
                                     name: String,
                                     shape: Vec<usize>,
                                     vals: &[f32]|
                 -> TensorId {
                    let mut bytes = Vec::with_capacity(vals.len() * 4);
                    for &v in vals {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    g.add_tensor(
                        name,
                        shape,
                        DType::Fp32,
                        QuantParam::None,
                        TensorRole::Constant,
                        Some(bytes),
                    )
                };

                let mut emit_stft_relu = |part: usize, sign: f32, tag: &str| -> TensorId {
                    let mut w_f = vec![0.0f32; n_bins_pad * 16 * kh * kw];
                    for oc in 0..n_bins {
                        for ky in 0..kh {
                            for kx in 0..kw {
                                for ic in 0..16 {
                                    let t_idx = ky * frame_len + kx * 16 + ic;
                                    let v = sign
                                        * rfft_f[(part * n_bins + oc) * fft_len + t_idx]
                                        * hann_f[t_idx];
                                    let dst = ((oc * 16 + ic) * kh + ky) * kw + kx;
                                    w_f[dst] = v;
                                }
                            }
                        }
                    }
                    let w_tid = add_f32_const(
                        rewriter.graph,
                        format!("stft_{tag}_w"),
                        vec![n_bins_pad, 16, kh, kw],
                        &w_f,
                    );
                    let b_tid = add_f32_const(
                        rewriter.graph,
                        format!("stft_{tag}_b"),
                        vec![n_bins_pad],
                        &vec![0.0f32; n_bins_pad],
                    );
                    let out_tid = rewriter.graph.add_intermediate(
                        format!("stft_{tag}_out"),
                        vec![1, n_bins_pad, n_valid, 1],
                        DType::Fp16,
                        QuantParam::None,
                    );
                    rewriter.emit(
                        format!("stft_{tag}"),
                        GraphOp::Conv {
                            stride: [hop_steps as u32, 1],
                            pads: [0, 0, pad_b as u32, 0],
                            group: 1,
                            dilation: [1, 1],
                            act: ActKind::Relu,
                        },
                        vec![x_fp16, w_tid, b_tid],
                        vec![out_tid],
                    );
                    out_tid
                };

                // Linear ComplexAbs in FP16: |re| = Relu(+re)+Relu(-re), |im| = Relu(+im)+Relu(-im),
                // M = max(|re|, |im|), m = |re| + |im| - M,
                // |z| = 1.0043 * max(M, cos15*M + sin15*m, cos30*M + sin30*m, cos45*(M + m)).
                let re_pos = emit_stft_relu(0, 1.0, "re_pos");
                let re_neg = emit_stft_relu(0, -1.0, "re_neg");
                let im_pos = emit_stft_relu(1, 1.0, "im_pos");
                let im_neg = emit_stft_relu(1, -1.0, "im_neg");
                let bin_sh = vec![1, n_bins_pad, n_valid, 1];
                let abs_re = rewriter.graph.add_intermediate("stft_abs_re", bin_sh.clone(), DType::Fp16, QuantParam::None);
                let abs_im = rewriter.graph.add_intermediate("stft_abs_im", bin_sh.clone(), DType::Fp16, QuantParam::None);
                rewriter.emit("stft_abs_re", GraphOp::Add, vec![re_pos, re_neg], vec![abs_re]);
                rewriter.emit("stft_abs_im", GraphOp::Add, vec![im_pos, im_neg], vec![abs_im]);
                let big_m = rewriter.graph.add_intermediate("stft_big_m", bin_sh.clone(), DType::Fp16, QuantParam::None);
                let sum_ab = rewriter.graph.add_intermediate("stft_sum_ab", bin_sh.clone(), DType::Fp16, QuantParam::None);
                let small_m = rewriter.graph.add_intermediate("stft_small_m", bin_sh.clone(), DType::Fp16, QuantParam::None);
                rewriter.emit("stft_big_m", GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![abs_re, abs_im], vec![big_m]);
                rewriter.emit("stft_sum_ab", GraphOp::Add, vec![abs_re, abs_im], vec![sum_ab]);
                rewriter.emit("stft_small_m", GraphOp::Sub, vec![sum_ab, big_m], vec![small_m]);

                let mut emit_scale_dw = |inp: TensorId, coeff: f32, tag: &str| -> TensorId {
                    let wt = add_f32_const(
                        rewriter.graph,
                        format!("stft_{tag}_w"),
                        vec![n_bins_pad, 1, 1, 1],
                        &vec![coeff; n_bins_pad],
                    );
                    let bt = add_f32_const(
                        rewriter.graph,
                        format!("stft_{tag}_b"),
                        vec![n_bins_pad],
                        &vec![0.0f32; n_bins_pad],
                    );
                    let out = rewriter.graph.add_intermediate(
                        format!("stft_{tag}"),
                        bin_sh.clone(),
                        DType::Fp16,
                        QuantParam::None,
                    );
                    rewriter.emit(
                        format!("stft_{tag}"),
                        GraphOp::Conv { stride: [1, 1], pads: [0; 4], group: n_bins_pad as u32, dilation: [1, 1], act: ActKind::None },
                        vec![inp, wt, bt],
                        vec![out],
                    );
                    out
                };
                let k_corr = 1.0043f32;
                let t0 = emit_scale_dw(big_m, k_corr, "t0");
                let t1a = emit_scale_dw(big_m, k_corr * 0.9659258, "t1a");
                let t1b = emit_scale_dw(small_m, k_corr * 0.2588190, "t1b");
                let t2a = emit_scale_dw(big_m, k_corr * 0.8660254, "t2a");
                let t2b = emit_scale_dw(small_m, k_corr * 0.5000000, "t2b");
                let t3 = emit_scale_dw(sum_ab, k_corr * 0.7071068, "t3");
                drop(emit_scale_dw);
                let t1 = rewriter.graph.add_intermediate("stft_t1", bin_sh.clone(), DType::Fp16, QuantParam::None);
                rewriter.emit("stft_t1", GraphOp::Add, vec![t1a, t1b], vec![t1]);
                let t2 = rewriter.graph.add_intermediate("stft_t2", bin_sh.clone(), DType::Fp16, QuantParam::None);
                rewriter.emit("stft_t2", GraphOp::Add, vec![t2a, t2b], vec![t2]);
                let m01 = rewriter.graph.add_intermediate("stft_m01", bin_sh.clone(), DType::Fp16, QuantParam::None);
                let m23 = rewriter.graph.add_intermediate("stft_m23", bin_sh.clone(), DType::Fp16, QuantParam::None);
                let mag_tid = rewriter.graph.add_intermediate("stft_mag", bin_sh, DType::Fp16, QuantParam::None);
                rewriter.emit("stft_m01", GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![t0, t1], vec![m01]);
                rewriter.emit("stft_m23", GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![t2, t3], vec![m23]);
                rewriter.emit("stft_mag", GraphOp::Max { a_ch_offset: 0, b_ch_offset: 0 }, vec![m01, m23], vec![mag_tid]);

                // Fused Mel filterbank 1x1 Conv + Log LUT in FP16 on valid frames [1, n_mel, n_valid, 1].
                let mw_sh = rewriter.graph.tensors[mel_w.0].shape.clone();
                let n_mel = mw_sh[0];
                let mw_ic = mw_sh[1];
                let mel_w_f32_tid = if rewriter.graph.tensors[mel_w.0].dtype == DType::Fp32 && mw_ic == n_bins_pad {
                    if mw_sh.len() == 2 {
                        rewriter.graph.tensors[mel_w.0].shape = vec![n_mel, n_bins_pad, 1, 1];
                    }
                    mel_w
                } else {
                    let raw = rewriter.graph.tensors[mel_w.0].const_data.as_deref().unwrap_or(&[]);
                    let mw_dtype = rewriter.graph.tensors[mel_w.0].dtype;
                    let q = rewriter.graph.tensors[mel_w.0].quant.clone();
                    let mut wf = vec![0.0f32; n_mel * n_bins_pad];
                    for oc in 0..n_mel {
                        if mw_dtype == DType::Fp32 {
                            for ic in 0..mw_ic.min(n_bins_pad) {
                                let src = (oc * mw_ic + ic) * 4;
                                wf[oc * n_bins_pad + ic] = raw
                                    .get(src..src + 4)
                                    .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                                    .unwrap_or(0.0);
                            }
                        } else {
                            let (sc, zp) = match &q {
                                QuantParam::PerChannel { scales, zps, .. } => (
                                    scales.get(oc).copied().unwrap_or(1.0),
                                    zps.get(oc).copied().unwrap_or(0),
                                ),
                                QuantParam::PerTensor { scale, zp } => (*scale, *zp),
                                QuantParam::None => (1.0, 0),
                            };
                            for ic in 0..mw_ic.min(n_bins_pad) {
                                let qv = raw.get(oc * mw_ic + ic).copied().unwrap_or(0) as i8 as i32;
                                wf[oc * n_bins_pad + ic] = ((qv - zp) as f32) * sc;
                            }
                        }
                    }
                    add_f32_const(
                        rewriter.graph,
                        "stft_mel_w_f32".to_string(),
                        vec![n_mel, n_bins_pad, 1, 1],
                        &wf,
                    )
                };
                let (mel_b_f32_tid, mel_bias_val) = if rewriter.graph.tensors[mel_b.0].dtype == DType::Fp32 {
                    let raw = rewriter.graph.tensors[mel_b.0].const_data.as_deref().unwrap_or(&[]);
                    let b0 = raw
                        .get(0..4)
                        .map(|s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                        .unwrap_or(1e-3);
                    (mel_b, b0.max(1e-4))
                } else {
                    let raw = rewriter.graph.tensors[mel_b.0].const_data.as_deref().unwrap_or(&[]);
                    let q = rewriter.graph.tensors[mel_b.0].quant.clone();
                    let mut bf = vec![0.0f32; n_mel];
                    for oc in 0..n_mel {
                        let bq = raw
                            .get(oc * 4..(oc + 1) * 4)
                            .map(|s| i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
                            .unwrap_or(0);
                        let bs = match &q {
                            QuantParam::PerChannel { scales, .. } => scales.get(oc).copied().unwrap_or(1e-3),
                            QuantParam::PerTensor { scale, .. } => *scale,
                            QuantParam::None => 1.0,
                        };
                        bf[oc] = (bq as f32) * bs;
                    }
                    let b0 = bf.first().copied().unwrap_or(1e-3).max(1e-4);
                    let tid = add_f32_const(
                        rewriter.graph,
                        "stft_mel_b_f32".to_string(),
                        vec![n_mel],
                        &bf,
                    );
                    (tid, b0)
                };

                let mel_max = (255.0 * mel_scale).max(1.0);
                let log_y_max = 8.0f32;
                let y_quant = rewriter.graph.tensors[y.0].quant.clone();
                let y_sc = match y_quant {
                    QuantParam::PerTensor { scale, .. } => scale,
                    _ => 12.0 / 255.0,
                };
                rewriter.graph.tensors[y.0].shape = vec![1, n_mel, n_frames, 1];
                let valid_out = if n_valid == n_frames {
                    y
                } else {
                    rewriter.graph.add_intermediate(
                        "stft_log_mel_valid",
                        vec![1, n_mel, n_valid, 1],
                        y_dtype,
                        y_quant.clone(),
                    )
                };
                let valid_fp16 = if y_dtype == DType::Fp16 {
                    valid_out
                } else {
                    rewriter.graph.add_intermediate(
                        "stft_log_mel_valid_fp16",
                        vec![1, n_mel, n_valid, 1],
                        DType::Fp16,
                        QuantParam::None,
                    )
                };
                rewriter.graph.tensors[valid_fp16.0].qmeta.pre_act_range =
                    Some(ValueRange::new(0.0, mel_max));
                rewriter.graph.tensors[valid_fp16.0].qmeta.calib_range =
                    Some(ValueRange::new(-log_y_max, log_y_max));
                rewriter.emit(
                    "stft_mel_log",
                    GraphOp::Conv { stride: [1, 1], pads: [0; 4], group: 1, dilation: [1, 1], act: ActKind::Log },
                    vec![mag_tid, mel_w_f32_tid, mel_b_f32_tid],
                    vec![valid_fp16],
                );
                if y_dtype != DType::Fp16 {
                    rewriter.emit(
                        "stft_log_mel_from_fp16",
                        GraphOp::DataConvert { dst_dtype: y_dtype },
                        vec![valid_fp16],
                        vec![valid_out],
                    );
                }
                if n_valid < n_frames {
                    let tail_n = n_frames - n_valid;
                    let tail_src = rewriter.graph.add_intermediate(
                        "stft_tail_src",
                        vec![1, n_mel, tail_n, 1],
                        y_dtype,
                        y_quant.clone(),
                    );
                    rewriter.emit(
                        "stft_tail_crop",
                        GraphOp::SpatialCrop2D { y0: 0, x0: 0, h: tail_n as u32, w: 1 },
                        vec![valid_out],
                        vec![tail_src],
                    );
                    let fill_val = mel_bias_val.ln();
                    let (tw, tb) = if y_dtype == DType::Fp16 {
                        let tw = add_f32_const(
                            rewriter.graph,
                            "stft_tail_w".to_string(),
                            vec![n_mel, 1, 1, 1],
                            &vec![0.0f32; n_mel],
                        );
                        let tb = add_f32_const(
                            rewriter.graph,
                            "stft_tail_b".to_string(),
                            vec![n_mel],
                            &vec![fill_val; n_mel],
                        );
                        (tw, tb)
                    } else {
                        let ws = 1.0f32 / 127.0f32;
                        let bs = (y_sc * ws).max(1e-12);
                        let bq = ((fill_val as f64) / (bs as f64)).round() as i32;
                        let mut b_bytes = Vec::with_capacity(n_mel * 4);
                        for _ in 0..n_mel {
                            b_bytes.extend_from_slice(&bq.to_le_bytes());
                        }
                        let tw = rewriter.graph.add_weight_i8(
                            "stft_tail_w",
                            vec![n_mel, 1, 1, 1],
                            vec![ws; n_mel],
                            vec![0u8; n_mel],
                        );
                        let tb = rewriter.graph.add_bias_i32("stft_tail_b", vec![bs; n_mel], b_bytes);
                        (tw, tb)
                    };
                    let tail_const = rewriter.graph.add_intermediate(
                        "stft_tail_const",
                        vec![1, n_mel, tail_n, 1],
                        y_dtype,
                        y_quant,
                    );
                    rewriter.emit(
                        "stft_tail_fill",
                        GraphOp::Conv { stride: [1, 1], pads: [0; 4], group: n_mel as u32, dilation: [1, 1], act: ActKind::None },
                        vec![tail_src, tw, tb],
                        vec![tail_const],
                    );
                    rewriter.emit("stft_log_mel_cat", GraphOp::Concat { axis: 2 }, vec![valid_out, tail_const], vec![y]);
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::{Graph, GraphNode, NodeId};
    use crate::target::TargetSpec;
    use crate::transformation::passes::GraphPass;
    use crate::transformation::passes::pattern::PatternRewritePass;

    #[test]
    fn stft_mel_log_lowers_internally_in_fp16_with_16_aligned_bins() -> Result<()> {
        let mut g = Graph::default();
        // 1D Int8 waveform [1, 320] with frame_len=32 (kw=2, in_rows=10), win_steps=3, hop_steps=2.
        // Non-16-aligned n_bins=17 must pad to 32 for RV1126B F3 FP16 DWConv alignment.
        let n_bins = 17usize;
        let fft_len = 128usize;
        let n_mel = 16usize;
        let frame_len = 32usize;
        let win_steps = 3usize;
        let hop_steps = 2usize;
        let n_frames = 6usize;

        let x = g.add_tensor(
            "wav".into(),
            vec![1, 320],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.005, zp: 0 },
            TensorRole::Input,
            None,
        );
        let rfft_bytes: Vec<u8> = vec![0.0f32; 2 * n_bins * fft_len]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let rfft = g.add_tensor(
            "rfft".into(),
            vec![2, n_bins, fft_len],
            DType::Fp32,
            QuantParam::None,
            TensorRole::Constant,
            Some(rfft_bytes),
        );
        let hann_bytes: Vec<u8> = vec![1.0f32; frame_len * win_steps]
            .into_iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let hann = g.add_tensor(
            "hann".into(),
            vec![frame_len * win_steps],
            DType::Fp32,
            QuantParam::None,
            TensorRole::Constant,
            Some(hann_bytes),
        );
        let mel_w = g.add_weight_i8(
            "mel_w",
            vec![n_mel, n_bins],
            vec![0.01; n_mel],
            vec![1u8; n_mel * n_bins],
        );
        let mel_b = g.add_bias_i32(
            "mel_b",
            vec![0.001; n_mel],
            vec![1i32; n_mel].into_iter().flat_map(|v| v.to_le_bytes()).collect(),
        );
        let y = g.add_tensor(
            "log_mel".into(),
            vec![1, n_mel, n_frames, 1],
            DType::Int8,
            QuantParam::PerTensor { scale: 0.05, zp: -20 },
            TensorRole::Output,
            None,
        );
        g.inputs.push(x);
        g.outputs.push(y);
        g.nodes.push(GraphNode {
            id: NodeId(0),
            name: "stft_mel_log_node".into(),
            op: GraphOp::StftMelLog {
                frame_len,
                win_steps,
                hop_steps,
                n_frames,
                mag_scale: 0.1,
                mag_zp: -128,
                mel_scale: 0.2,
            },
            inputs: vec![x, rfft, hann, mel_w, mel_b],
            outputs: vec![y],
            dead: false,
        });
        g.rebuild_use_def();

        let target = TargetSpec::rv1126b();
        let changed = PatternRewritePass::single(LowerMacroOpsPattern).run(&mut g, &target)?;
        assert!(changed);

        let live: Vec<&GraphNode> = g.nodes.iter().filter(|n| !n.dead).collect();
        // Entry Int8 -> Fp16 conversion reshapes 1D [1, 320] into [1, 16, 10, 2].
        let to_fp16 = live
            .iter()
            .find(|n| matches!(n.op, GraphOp::DataConvert { dst_dtype: DType::Fp16 }))
            .expect("missing entry DataConvert to Fp16");
        assert_eq!(g.tensors[to_fp16.outputs[0].0].shape, vec![1, 16, 10, 2]);
        assert_eq!(g.tensors[to_fp16.outputs[0].0].dtype, DType::Fp16);

        // All ComplexAbs DWConvs must run in FP16 with 16-aligned channels (17 -> 32).
        let dw_convs: Vec<&&GraphNode> = live
            .iter()
            .filter(|n| matches!(n.op, GraphOp::Conv { group, .. } if group == 32))
            .collect();
        assert_eq!(dw_convs.len(), 6);
        for dw in dw_convs {
            assert_eq!(g.tensors[dw.inputs[0].0].dtype, DType::Fp16);
            assert_eq!(g.tensors[dw.inputs[1].0].dtype, DType::Fp32);
            assert_eq!(g.tensors[dw.outputs[0].0].dtype, DType::Fp16);
            assert_eq!(g.tensors[dw.outputs[0].0].shape[1], 32);
        }

        // Fused Mel+Log Conv must run in FP16 with Fp32 weights/bias and ActKind::Log.
        let mel_log = live
            .iter()
            .find(|n| matches!(n.op, GraphOp::Conv { act: ActKind::Log, .. }))
            .expect("missing fused Mel+Log Conv");
        assert_eq!(g.tensors[mel_log.inputs[0].0].dtype, DType::Fp16);
        assert_eq!(g.tensors[mel_log.inputs[1].0].dtype, DType::Fp32);
        assert_eq!(g.tensors[mel_log.inputs[1].0].shape, vec![n_mel, 32, 1, 1]);
        assert_eq!(g.tensors[mel_log.inputs[2].0].dtype, DType::Fp32);
        assert_eq!(g.tensors[mel_log.outputs[0].0].dtype, DType::Fp16);

        // Exit Fp16 -> Int8 conversion restores Int8 output contract.
        let from_fp16 = live
            .iter()
            .find(|n| matches!(n.op, GraphOp::DataConvert { dst_dtype: DType::Int8 }))
            .expect("missing exit DataConvert back to Int8");
        assert_eq!(g.tensors[from_fp16.inputs[0].0].dtype, DType::Fp16);
        assert_eq!(g.tensors[from_fp16.outputs[0].0].dtype, DType::Int8);
        assert_eq!(g.tensors[y.0].dtype, DType::Int8);

        Ok(())
    }
}
