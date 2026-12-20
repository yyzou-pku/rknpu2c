// SPDX-License-Identifier: AGPL-3.0-only
//! Lower channel-axis `GraphOp::LayerNorm` into:
//! `mu = ReduceMean(x, 1) -> xc = Sub(x, mu) -> inv_std = Rsqrt(mean(xc^2) + eps) -> norm = Mul(xc, inv_std) -> DWConv1x1(norm, gamma, beta)`.
//!
//! For high-dynamic-range Transformer streams (`sq_max > 64`), splits `xc^2` into low-range
//! (`Mul` saturated at threshold `T`) and high-range (`SquareExcess` LUT) to preserve INT8 variance accuracy.

use crate::ir::graph::{ActKind, DType, GraphOp, NodeId, QuantParam, TensorRole, ValueRange};
use crate::target::{SocKind, TargetSpec};
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn add_const_f32(
    rewriter: &mut PatternRewriter<'_>,
    name: String,
    shape: Vec<usize>,
    vals: &[f32],
) -> crate::ir::graph::TensorId {
    let tid = rewriter.graph.add_tensor(
        name,
        shape,
        DType::Fp32,
        QuantParam::None,
        TensorRole::Constant,
        Some(f32_bytes(vals)),
    );
    tid
}

pub struct LowerLayerNormPattern;

impl RewritePattern for LowerLayerNormPattern {
    fn name(&self) -> &'static str {
        "LowerLayerNorm"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["LayerNorm"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::LayerNorm { eps, var_max } = n.op else {
            return Ok(false);
        };
        let (x_tid, g_tid, b_tid, final_out) = (n.inputs[0], n.inputs[1], n.inputs[2], n.outputs[0]);
        let x_sh = rewriter.graph.tensors[x_tid.0].shape.clone();
        let x_dtype = rewriter.graph.tensors[x_tid.0].dtype;
        let x_quant = rewriter.graph.tensors[x_tid.0].quant.clone();
        let c_dim = x_sh[1];
        let mut one_sh = x_sh.clone();
        one_sh[1] = 1;

        let conv1x1 = |group: u32, act: ActKind| GraphOp::Conv {
            stride: [1, 1],
            pads: [0, 0, 0, 0],
            group,
            dilation: [1, 1],
            act,
        };

        // Native RV1126B (F3) all-FP16 LayerNorm lowering:
        // Avoids INT8 mean truncation, xc^2 underflow, and norm_max crushing.
        // Uses DWConv1x1 for gamma/beta when `c_dim % 16 == 0`, and diagonal 1x1 Conv otherwise.
        if target.soc == SocKind::Rv1126b && c_dim >= 16 && (c_dim % 16 == 0 || c_dim <= 256) {
            let mut sh16 = x_sh.clone();
            sh16[1] = 16;

            // 0. Ensure FP16 input
            let x_fp16 = if x_dtype == DType::Fp16 {
                x_tid
            } else {
                let t = rewriter.graph.add_intermediate(
                    format!("{}_ln_x_fp16", n.name),
                    x_sh.clone(),
                    DType::Fp16,
                    QuantParam::None,
                );
                rewriter.emit(
                    format!("{}_ln_to_fp16", n.name),
                    GraphOp::DataConvert { dst_dtype: DType::Fp16 },
                    vec![x_tid],
                    vec![t],
                );
                t
            };

            // 1. mu_neg = Conv1x1(x_fp16, w = -1/C, oc = 16) -> [1, 16, H, W]
            let inv_c = 1.0f32 / (c_dim as f32);
            let mu_w = add_const_f32(
                rewriter,
                format!("{}_ln_mu_w", n.name),
                vec![16, c_dim, 1, 1],
                &vec![-inv_c; 16 * c_dim],
            );
            let mu_b = add_const_f32(
                rewriter,
                format!("{}_ln_mu_b", n.name),
                vec![16],
                &vec![0.0f32; 16],
            );
            let mu_neg = rewriter.graph.add_intermediate(
                format!("{}_ln_mu_neg", n.name),
                sh16.clone(),
                DType::Fp16,
                QuantParam::None,
            );
            rewriter.emit(
                format!("{}_ln_mu_neg", n.name),
                conv1x1(1, ActKind::None),
                vec![x_fp16, mu_w, mu_b],
                vec![mu_neg],
            );

            // 2. mu_neg_bcast = Conv1x1(mu_neg, w[oc, 0] = 1.0, oc = C) -> [1, C, H, W]
            let mut bcast_mu_vals = vec![0.0f32; c_dim * 16];
            for oc in 0..c_dim {
                bcast_mu_vals[oc * 16] = 1.0;
            }
            let mu_bw = add_const_f32(
                rewriter,
                format!("{}_ln_mu_bw", n.name),
                vec![c_dim, 16, 1, 1],
                &bcast_mu_vals,
            );
            let zero_c = add_const_f32(
                rewriter,
                format!("{}_ln_zero_c", n.name),
                vec![c_dim],
                &vec![0.0f32; c_dim],
            );
            let mu_bcast = rewriter.graph.add_intermediate(
                format!("{}_ln_mu_bcast", n.name),
                x_sh.clone(),
                DType::Fp16,
                QuantParam::None,
            );
            rewriter.emit(
                format!("{}_ln_mu_bcast", n.name),
                conv1x1(1, ActKind::None),
                vec![mu_neg, mu_bw, zero_c],
                vec![mu_bcast],
            );

            // 3. xc = Add(x_fp16, mu_neg_bcast)
            let xc = rewriter.graph.add_intermediate(
                format!("{}_ln_xc", n.name),
                x_sh.clone(),
                DType::Fp16,
                QuantParam::None,
            );
            rewriter.emit(
                format!("{}_ln_xc", n.name),
                GraphOp::Add,
                vec![x_fp16, mu_bcast],
                vec![xc],
            );

            // 3b. Pre-scale centered activations when |x| > 128 so `xc * xc` never overflows
            // f16::MAX (65504, sqrt ≈ 255.9; e.g. Whisper blocks.3..5 have |-472|^2 = 223k).
            // LayerNorm is scale-invariant: (s * xc) / sqrt(s^2 * var + s^2 * eps) == xc / sqrt(var + eps).
            let x_abs_max = {
                let from_qmeta = rewriter.graph.tensors[x_tid.0]
                    .qmeta
                    .calib_range
                    .or(rewriter.graph.tensors[x_tid.0].qmeta.pre_act_range)
                    .map(|r| r.abs_max())
                    .unwrap_or(0.0);
                let from_quant = match &x_quant {
                    QuantParam::PerTensor { scale, zp } => *scale * (128.0 + (*zp as f32).abs()),
                    _ => 0.0,
                };
                from_qmeta.max(from_quant)
            };
            let (xc_use, s_in) = if x_abs_max > 128.0 {
                let s = 128.0f32 / x_abs_max;
                let (scale_grp, sw) = if c_dim % 16 == 0 {
                    (
                        c_dim as u32,
                        add_const_f32(
                            rewriter,
                            format!("{}_ln_xcs_w", n.name),
                            vec![c_dim, 1, 1, 1],
                            &vec![s; c_dim],
                        ),
                    )
                } else {
                    let mut diag = vec![0.0f32; c_dim * c_dim];
                    for c in 0..c_dim {
                        diag[c * c_dim + c] = s;
                    }
                    (
                        1u32,
                        add_const_f32(
                            rewriter,
                            format!("{}_ln_xcs_w", n.name),
                            vec![c_dim, c_dim, 1, 1],
                            &diag,
                        ),
                    )
                };
                let sb = add_const_f32(
                    rewriter,
                    format!("{}_ln_xcs_b", n.name),
                    vec![c_dim],
                    &vec![0.0f32; c_dim],
                );
                let xc_s = rewriter.graph.add_intermediate(
                    format!("{}_ln_xc_s", n.name),
                    x_sh.clone(),
                    DType::Fp16,
                    QuantParam::None,
                );
                rewriter.emit(
                    format!("{}_ln_xc_s", n.name),
                    conv1x1(scale_grp, ActKind::None),
                    vec![xc, sw, sb],
                    vec![xc_s],
                );
                (xc_s, s)
            } else {
                (xc, 1.0f32)
            };

            // 4. sq = Mul(xc_use, xc_use)
            let sq = rewriter.graph.add_intermediate(
                format!("{}_ln_sq", n.name),
                x_sh.clone(),
                DType::Fp16,
                QuantParam::None,
            );
            rewriter.emit(
                format!("{}_ln_sq", n.name),
                GraphOp::Mul,
                vec![xc_use, xc_use],
                vec![sq],
            );

            // 5. inv_scaled = Conv1x1(sq, w = scale_v / C, oc = 16, act = Rsqrt(eps * s_in^2 * scale_v))
            // Scale small variances up so rsqrt_x_max >= 1.0 and f16(16384 / x_max) never overflows.
            // Also bound `rsqrt_y_max` relative to bin-1's value (x = rsqrt_x_max / 256) so an
            // outlier-dominated `var_max` (e.g. Whisper blocks.4/attn_ln var_max=386 -> bin1=1.89)
            // cannot set bin-0 to 256.0 and cause 100x linear-interpolation overshoot on normal tokens.
            let vm_raw = if x_abs_max > 0.0 {
                let fallback_vm = (x_abs_max * x_abs_max * 0.5).max(1e-4);
                var_max.unwrap_or(fallback_vm).min(x_abs_max * x_abs_max)
            } else {
                var_max.unwrap_or(16.0)
            };
            let vm = (vm_raw * s_in * s_in).max(1e-4);
            let scale_v = (1.0 / vm).max(1.0);
            let rsqrt_x_max = (vm * scale_v * 1.25).max(1.0);
            let eps_s = (eps * s_in * s_in * scale_v).max(1e-12);
            // Dual-density LE+LO Rsqrt LUT gives 32x finer near-zero resolution (bin1 = x_max / 16384).
            let bin1_y = 1.0 / (rsqrt_x_max / 16384.0 + eps_s).sqrt();
            let rsqrt_y_max = (1.0 / eps_s.sqrt()).min(bin1_y * 4.0).clamp(1.0, 256.0);

            let inv_w = add_const_f32(
                rewriter,
                format!("{}_ln_inv_w", n.name),
                vec![16, c_dim, 1, 1],
                &vec![scale_v * inv_c; 16 * c_dim],
            );
            let inv_b = add_const_f32(
                rewriter,
                format!("{}_ln_inv_b", n.name),
                vec![16],
                &vec![0.0f32; 16],
            );
            let inv_tid = rewriter.graph.add_intermediate(
                format!("{}_ln_inv", n.name),
                sh16,
                DType::Fp16,
                QuantParam::None,
            );
            rewriter.graph.tensors[inv_tid.0].qmeta.pre_act_range =
                Some(ValueRange::new(0.0, rsqrt_x_max));
            rewriter.graph.tensors[inv_tid.0].qmeta.calib_range =
                Some(ValueRange::new(0.0, rsqrt_y_max));
            rewriter.emit(
                format!("{}_ln_inv", n.name),
                conv1x1(1, ActKind::rsqrt(eps_s)),
                vec![sq, inv_w, inv_b],
                vec![inv_tid],
            );

            // 6. inv_bcast = Conv1x1(inv_scaled, w[oc, 0] = sqrt(scale_v), oc = C)
            let sqrt_sv = scale_v.sqrt();
            let mut bcast_inv_vals = vec![0.0f32; c_dim * 16];
            for oc in 0..c_dim {
                bcast_inv_vals[oc * 16] = sqrt_sv;
            }
            let inv_bw = add_const_f32(
                rewriter,
                format!("{}_ln_inv_bw", n.name),
                vec![c_dim, 16, 1, 1],
                &bcast_inv_vals,
            );
            let zero_c2 = add_const_f32(
                rewriter,
                format!("{}_ln_zero_c2", n.name),
                vec![c_dim],
                &vec![0.0f32; c_dim],
            );
            let inv_bcast = rewriter.graph.add_intermediate(
                format!("{}_ln_inv_bcast", n.name),
                x_sh.clone(),
                DType::Fp16,
                QuantParam::None,
            );
            rewriter.emit(
                format!("{}_ln_inv_bcast", n.name),
                conv1x1(1, ActKind::None),
                vec![inv_tid, inv_bw, zero_c2],
                vec![inv_bcast],
            );

            // 7. norm = Mul(xc_use, inv_bcast)
            let norm = rewriter.graph.add_intermediate(
                format!("{}_ln_norm", n.name),
                x_sh.clone(),
                DType::Fp16,
                QuantParam::None,
            );
            rewriter.emit(
                format!("{}_ln_norm", n.name),
                GraphOp::Mul,
                vec![xc_use, inv_bcast],
                vec![norm],
            );

            // 8. y_fp16 = affine(norm, gamma_fp32, beta_fp32):
            //    DWConv1x1 when c_dim % 16 == 0, else diagonal group=1 Conv1x1.
            let gamma_f: Vec<f32> = rewriter.graph.tensors[g_tid.0]
                .const_data
                .as_deref()
                .unwrap_or(&[])
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let beta_f: Vec<f32> = rewriter.graph.tensors[b_tid.0]
                .const_data
                .as_deref()
                .unwrap_or(&[])
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let g_vals: Vec<f32> = (0..c_dim).map(|c| *gamma_f.get(c).unwrap_or(&1.0)).collect();
            let b_vals: Vec<f32> = (0..c_dim).map(|c| *beta_f.get(c).unwrap_or(&0.0)).collect();
            let (affine_grp, dw_w) = if c_dim % 16 == 0 {
                (
                    c_dim as u32,
                    add_const_f32(
                        rewriter,
                        format!("{}_ln_dw_w", n.name),
                        vec![c_dim, 1, 1, 1],
                        &g_vals,
                    ),
                )
            } else {
                let mut diag = vec![0.0f32; c_dim * c_dim];
                for c in 0..c_dim {
                    diag[c * c_dim + c] = g_vals[c];
                }
                (
                    1u32,
                    add_const_f32(
                        rewriter,
                        format!("{}_ln_pw_w", n.name),
                        vec![c_dim, c_dim, 1, 1],
                        &diag,
                    ),
                )
            };
            let dw_b = add_const_f32(
                rewriter,
                format!("{}_ln_dw_b", n.name),
                vec![c_dim],
                &b_vals,
            );

            let out_dtype = rewriter.graph.tensors[final_out.0].dtype;
            if out_dtype == DType::Fp16 {
                rewriter.emit(
                    format!("{}_ln_affine", n.name),
                    conv1x1(affine_grp, ActKind::None),
                    vec![norm, dw_w, dw_b],
                    vec![final_out],
                );
            } else {
                let y_fp16 = rewriter.graph.add_intermediate(
                    format!("{}_ln_y_fp16", n.name),
                    x_sh,
                    DType::Fp16,
                    QuantParam::None,
                );
                rewriter.emit(
                    format!("{}_ln_affine", n.name),
                    conv1x1(affine_grp, ActKind::None),
                    vec![norm, dw_w, dw_b],
                    vec![y_fp16],
                );
                rewriter.emit(
                    format!("{}_ln_to_i8", n.name),
                    GraphOp::DataConvert { dst_dtype: out_dtype },
                    vec![y_fp16],
                    vec![final_out],
                );
            }
            return Ok(true);
        }

        let x_sc = match x_quant {
            QuantParam::PerTensor { scale, .. } => scale.max(1e-6),
            _ => 1.0 / 127.0,
        };
        let xc_max = (127.0 * x_sc * 1.25).max(1e-3);
        let xc_sc = xc_max / 127.0;
        let sq_max = (xc_max * xc_max).max(1e-6);
        let sq_sc = sq_max / 255.0;
        let sq_quant = QuantParam::PerTensor { scale: sq_sc, zp: -128 };
        let rsqrt_x_max = var_max
            .map(|vm| vm.clamp((sq_max / 256.0).max(1e-6), sq_max))
            .unwrap_or_else(|| (sq_max / 8.0).max(1e-6))
            .max(1e-6);
        let rsqrt_y_max = (96.0 / xc_max)
            .min(1.0 / eps.max(1e-12).sqrt())
            .max(1e-4);
        let inv_quant = QuantParam::PerTensor { scale: rsqrt_y_max / 255.0, zp: -128 };
        let norm_max = (c_dim as f32).sqrt().clamp(12.0, 28.0);
        let norm_sc = norm_max / 127.0;

        // 1. mu = ReduceMean(x, axis=1)
        let mu_tid = rewriter.graph.add_intermediate_like(format!("{}_ln_mu", n.name), x_tid, one_sh.clone());
        rewriter.emit(format!("{}_ln_mu", n.name), GraphOp::ReduceMean { axis: 1 }, vec![x_tid], vec![mu_tid]);

        // 2. xc = Sub(x, mu)
        let xc_tid = rewriter.graph.add_intermediate(
            format!("{}_ln_xc", n.name),
            x_sh.clone(),
            x_dtype,
            QuantParam::PerTensor { scale: xc_sc, zp: 0 },
        );
        rewriter.emit(format!("{}_ln_xc", n.name), GraphOp::Sub, vec![x_tid, mu_tid], vec![xc_tid]);

        // 3 & 4. inv_std = 1 / sqrt(mean(xc^2) + eps)
        let inv_tid = rewriter.graph.add_intermediate(
            format!("{}_ln_inv", n.name),
            one_sh.clone(),
            x_dtype,
            inv_quant,
        );
        let mean_ws = 1.0f32 / (127.0 * c_dim as f32);
        let conv1x1 = |group: u32, act: ActKind| GraphOp::Conv {
            stride: [1, 1],
            pads: [0, 0, 0, 0],
            group,
            dilation: [1, 1],
            act,
        };

        if sq_max > 64.0 {
            let thresh = (sq_max / 64.0).max(1.0);
            let sq_lo_sc = thresh / 255.0;
            let sq_lo_tid = rewriter.graph.add_intermediate(
                format!("{}_ln_sq_lo", n.name),
                x_sh.clone(),
                x_dtype,
                QuantParam::PerTensor { scale: sq_lo_sc, zp: -128 },
            );
            rewriter.emit(format!("{}_ln_sq_lo", n.name), GraphOp::Mul, vec![xc_tid, xc_tid], vec![sq_lo_tid]);

            let vw_lo = rewriter.graph.add_weight_i8(
                format!("{}_ln_vlo_w", n.name),
                vec![1, c_dim, 1, 1],
                vec![mean_ws],
                vec![127i8 as u8; c_dim],
            );
            let vb_lo = rewriter.graph.add_zero_bias(format!("{}_ln_vlo_b", n.name), sq_lo_sc, &[mean_ws]);
            let var_lo_tid = rewriter.graph.add_intermediate(
                format!("{}_ln_var_lo", n.name),
                one_sh.clone(),
                x_dtype,
                QuantParam::PerTensor { scale: thresh / 255.0, zp: -128 },
            );
            rewriter.emit(format!("{}_ln_var_lo", n.name), conv1x1(1, ActKind::None), vec![sq_lo_tid, vw_lo, vb_lo], vec![var_lo_tid]);

            // High-range sq_hi = max(xc^2 - T, 0) via 1x1 DWConv + SquareExcess LUT
            let id_ws = 1.0f32 / 127.0;
            let hi_w = rewriter.graph.add_weight_i8(
                format!("{}_ln_sqhi_w", n.name),
                vec![c_dim, 1, 1, 1],
                vec![id_ws; c_dim],
                vec![127i8 as u8; c_dim],
            );
            let hi_b = rewriter.graph.add_zero_bias(format!("{}_ln_sqhi_b", n.name), xc_sc, &vec![id_ws; c_dim]);
            let sq_hi_tid = rewriter.graph.add_intermediate(
                format!("{}_ln_sq_hi", n.name),
                x_sh.clone(),
                x_dtype,
                sq_quant,
            );
            rewriter.graph.tensors[sq_hi_tid.0].qmeta.pre_act_range = Some(ValueRange::new(-xc_max, xc_max));
            rewriter.graph.tensors[sq_hi_tid.0].qmeta.calib_range = Some(ValueRange::new(0.0, sq_max));
            rewriter.emit(
                format!("{}_ln_sq_hi", n.name),
                conv1x1(c_dim as u32, ActKind::square_excess(thresh)),
                vec![xc_tid, hi_w, hi_b],
                vec![sq_hi_tid],
            );

            let vw_hi = rewriter.graph.add_weight_i8(
                format!("{}_ln_vhi_w", n.name),
                vec![1, c_dim, 1, 1],
                vec![mean_ws],
                vec![127i8 as u8; c_dim],
            );
            let vb_hi = rewriter.graph.add_zero_bias(format!("{}_ln_vhi_b", n.name), sq_sc, &[mean_ws]);
            let var_sc = rsqrt_x_max / 255.0;
            let var_hi_tid = rewriter.graph.add_intermediate(
                format!("{}_ln_var_hi", n.name),
                one_sh.clone(),
                x_dtype,
                QuantParam::PerTensor { scale: var_sc, zp: -128 },
            );
            rewriter.emit(format!("{}_ln_var_hi", n.name), conv1x1(1, ActKind::None), vec![sq_hi_tid, vw_hi, vb_hi], vec![var_hi_tid]);

            let var_tid = rewriter.graph.add_intermediate(
                format!("{}_ln_var", n.name),
                one_sh,
                x_dtype,
                QuantParam::PerTensor { scale: var_sc, zp: -128 },
            );
            rewriter.emit(format!("{}_ln_var", n.name), GraphOp::Add, vec![var_hi_tid, var_lo_tid], vec![var_tid]);

            let rs_w = rewriter.graph.add_weight_i8(format!("{}_ln_rs_w", n.name), vec![1, 1, 1, 1], vec![id_ws], vec![127i8 as u8]);
            let rs_b = rewriter.graph.add_zero_bias(format!("{}_ln_rs_b", n.name), var_sc, &[id_ws]);
            rewriter.graph.tensors[inv_tid.0].qmeta.pre_act_range = Some(ValueRange::new(0.0, rsqrt_x_max));
            rewriter.graph.tensors[inv_tid.0].qmeta.calib_range = Some(ValueRange::new(0.0, rsqrt_y_max));
            rewriter.emit(format!("{}_ln_inv", n.name), conv1x1(1, ActKind::rsqrt(eps)), vec![var_tid, rs_w, rs_b], vec![inv_tid]);
        } else {
            let sq_tid = rewriter.graph.add_intermediate(
                format!("{}_ln_sq", n.name),
                x_sh.clone(),
                x_dtype,
                sq_quant,
            );
            rewriter.emit(format!("{}_ln_sq", n.name), GraphOp::Mul, vec![xc_tid, xc_tid], vec![sq_tid]);

            let vw = rewriter.graph.add_weight_i8(
                format!("{}_ln_var_w", n.name),
                vec![1, c_dim, 1, 1],
                vec![mean_ws],
                vec![127i8 as u8; c_dim],
            );
            let vb = rewriter.graph.add_zero_bias(format!("{}_ln_var_b", n.name), sq_sc, &[mean_ws]);
            rewriter.graph.tensors[inv_tid.0].qmeta.pre_act_range = Some(ValueRange::new(0.0, rsqrt_x_max));
            rewriter.graph.tensors[inv_tid.0].qmeta.calib_range = Some(ValueRange::new(0.0, rsqrt_y_max));
            rewriter.emit(format!("{}_ln_inv", n.name), conv1x1(1, ActKind::rsqrt(eps)), vec![sq_tid, vw, vb], vec![inv_tid]);
        }

        // 5. norm = Mul(xc, inv_std)
        let norm_tid = rewriter.graph.add_intermediate(
            format!("{}_ln_norm", n.name),
            x_sh,
            x_dtype,
            QuantParam::PerTensor { scale: norm_sc, zp: 0 },
        );
        rewriter.emit(format!("{}_ln_norm", n.name), GraphOp::Mul, vec![xc_tid, inv_tid], vec![norm_tid]);

        // 6. y = DWConv1x1(norm, gamma, beta)
        let gamma_f: Vec<f32> = rewriter.graph.tensors[g_tid.0]
            .const_data
            .as_deref()
            .unwrap_or(&[])
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let beta_f: Vec<f32> = rewriter.graph.tensors[b_tid.0]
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
        let dw_w = rewriter.graph.add_weight_i8(format!("{}_ln_dw_w", n.name), vec![c_dim, 1, 1, 1], gw_sc.clone(), gw_q);
        rewriter.graph.tensors[dw_w.0].fp32_const = Some(
            (0..c_dim).map(|c| *gamma_f.get(c).unwrap_or(&1.0)).collect(),
        );
        let dw_b = rewriter.graph.add_bias_i32(
            format!("{}_ln_dw_b", n.name),
            gw_sc.iter().map(|&s| norm_sc * s).collect(),
            gb_bytes,
        );
        rewriter.graph.tensors[dw_b.0].fp32_const = Some(
            (0..c_dim).map(|c| *beta_f.get(c).unwrap_or(&0.0)).collect(),
        );
        rewriter.emit(format!("{}_ln_affine", n.name), conv1x1(c_dim as u32, ActKind::None), vec![norm_tid, dw_w, dw_b], vec![final_out]);
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::graph::Graph;
    use crate::transformation::passes::pattern::PatternRewritePass;
    use crate::transformation::passes::GraphPass;

    #[test]
    fn hdr_fp16_layernorm_prescales_unaligned_channels_and_estimates_var_max() -> Result<()> {
        let target = TargetSpec::rv1126b();
        for &c_dim in &[24usize, 32, 40] {
            let mut graph = Graph::default();
            // High-dynamic-range input (~800.0 -> |xc|^2 > f16::MAX) with var_max = None.
            let x = graph.add_tensor(
                "x".into(),
                vec![1, c_dim, 1, 16],
                DType::Int8,
                QuantParam::PerTensor { scale: 800.0 / 255.0, zp: -128 },
                TensorRole::Input,
                None,
            );
            let g = graph.add_tensor(
                "g".into(),
                vec![c_dim],
                DType::Fp32,
                QuantParam::None,
                TensorRole::Constant,
                Some(f32_bytes(&vec![1.0f32; c_dim])),
            );
            let b = graph.add_tensor(
                "b".into(),
                vec![c_dim],
                DType::Fp32,
                QuantParam::None,
                TensorRole::Constant,
                Some(f32_bytes(&vec![0.0f32; c_dim])),
            );
            let y = graph.add_tensor(
                "y".into(),
                vec![1, c_dim, 1, 16],
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Output,
                None,
            );
            graph.inputs.push(x);
            graph.outputs.push(y);
            graph.add_node(
                "ln".into(),
                GraphOp::LayerNorm { eps: 1e-5, var_max: None },
                vec![x, g, b],
                vec![y],
            );
            graph.rebuild_use_def();

            let changed = PatternRewritePass::single(LowerLayerNormPattern).run(&mut graph, &target)?;
            assert!(changed);

            // Must emit xc pre-scaling node for both 16-aligned and unaligned C.
            assert!(
                graph.live_nodes().any(|n| n.name == "ln_ln_xc_s"),
                "c_dim={c_dim}: expected pre-scaling node ln_ln_xc_s for HDR input"
            );
            // Rsqrt pre_act_range must scale with x_abs_max^2 (not hardcoded 16.0 -> 1.25).
            let inv_t = graph
                .tensors
                .iter()
                .find(|t| t.name == "ln_ln_inv")
                .expect("missing ln_ln_inv");
            let rsqrt_max = inv_t.qmeta.pre_act_range.expect("missing pre_act_range").max;
            assert!(
                rsqrt_max > 1000.0,
                "c_dim={c_dim}: expected rsqrt_x_max > 1000 for HDR input without var_max, got {rsqrt_max}"
            );
        }
        Ok(())
    }
}
