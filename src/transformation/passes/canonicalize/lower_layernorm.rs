//! Lower channel-axis `GraphOp::LayerNorm` into:
//! `mu = ReduceMean(x, 1) -> xc = Sub(x, mu) -> inv_std = Rsqrt(mean(xc^2) + eps) -> norm = Mul(xc, inv_std) -> DWConv1x1(norm, gamma, beta)`.
//!
//! For high-dynamic-range Transformer streams (`sq_max > 64`), splits `xc^2` into low-range
//! (`Mul` saturated at threshold `T`) and high-range (`SquareExcess` LUT) to preserve INT8 variance accuracy.

use crate::ir::graph::{ActKind, GraphOp, NodeId, QuantParam, ValueRange};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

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
        _target: &TargetSpec,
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
        let dw_b = rewriter.graph.add_bias_i32(
            format!("{}_ln_dw_b", n.name),
            gw_sc.iter().map(|&s| norm_sc * s).collect(),
            gb_bytes,
        );
        rewriter.emit(format!("{}_ln_affine", n.name), conv1x1(c_dim as u32, ActKind::None), vec![norm_tid, dw_w, dw_b], vec![final_out]);
        Ok(true)
    }
}
