// SPDX-License-Identifier: AGPL-3.0-only
//! Pooling, Gemm, and ResizeNearest lowering patterns:
//! - `FactorStridedAvgPoolPattern` (`Ops(&["AvgPool"])`)
//! - `FactorLargePoolPyramidPattern` (`Ops(&["GlobalAvgPool", "AvgPool"])`)
//! - `LowerGemmAndPoolToConvPattern` (`Ops(&["Gemm", "GlobalAvgPool", "AvgPool"])`)
//! - `ExpandResizeNearestPattern` (`Ops(&["ResizeNearest"])`)

use super::factor_dim;
use crate::ir::graph::{ActKind, DType, GraphOp, NodeId, QuantParam, ResizeCoordMode, TensorRole};
use crate::target::TargetSpec;
use crate::transformation::passes::pattern::{MatchScope, PatternRewriter, RewritePattern};
use anyhow::Result;

/// Factor large strided AvgPool (e.g. LPRNet 4x10 s=[4,2] -> 4x2 s=[4,2] + 1x5 s=[1,1])
/// when kernel > 7 along an axis where kernel is divisible by stride.
pub struct FactorStridedAvgPoolPattern;

impl RewritePattern for FactorStridedAvgPoolPattern {
    fn name(&self) -> &'static str {
        "FactorStridedAvgPool"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["AvgPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::AvgPool { kernel, stride, pads } = n.op else {
            return Ok(false);
        };
        if !(pads == [0, 0, 0, 0]
            && kernel != stride
            && (kernel[0] > 7 || kernel[1] > 7)
            && kernel[0] % stride[0].max(1) == 0
            && kernel[1] % stride[1].max(1) == 0
            && (kernel[0] / stride[0].max(1)) <= 7
            && (kernel[1] / stride[1].max(1)) <= 7)
        {
            return Ok(false);
        }
        let (x_id, y_id) = (n.inputs[0], n.outputs[0]);
        let sh = rewriter.graph.tensors[x_id.0].shape.clone();
        let k2_h = kernel[0] / stride[0];
        let k2_w = kernel[1] / stride[1];
        let mid_h = (sh[2] - stride[0] as usize) / stride[0] as usize + 1;
        let mid_w = (sh[3] - stride[1] as usize) / stride[1] as usize + 1;
        let mid_tid = rewriter.graph.add_intermediate_like(
            format!("{}_s1", n.name),
            x_id,
            vec![sh[0], sh[1], mid_h, mid_w],
        );
        rewriter.emit(
            format!("{}_s1", n.name),
            GraphOp::AvgPool { kernel: stride, stride, pads: [0, 0, 0, 0] },
            vec![x_id],
            vec![mid_tid],
        );
        rewriter.emit(
            format!("{}_s2", n.name),
            GraphOp::AvgPool { kernel: [k2_h, k2_w], stride: [1, 1], pads: [0, 0, 0, 0] },
            vec![mid_tid],
            vec![y_id],
        );
        Ok(true)
    }
}

/// Factor a spatial dimension `n` into `(kernel, pad_end)` reduction steps for `GlobalAvgPool`.
/// Uses exact divisors `<= 7` first; if the remaining factor is `<= 32` it fits in a single
/// final stride-1 CNA depthwise kernel (`weight_height`/`weight_width` are 5-bit `0..=31`).
/// If the remaining factor is `> 32` (e.g. primes `37`, `41`, `43`, `47`), pads up to the next
/// multiple of `7` (`pad_end <= 6`) with zero-padding (`in_zp`, exact real `0.0`) and continues
/// factoring, while the final stage applies the exact area-correction weight scale.
fn factor_dim_padded(mut n: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    while n > 7 {
        let mut found = None;
        for d in (2..=7).rev() {
            if n % d == 0 {
                found = Some(d);
                break;
            }
        }
        if let Some(d) = found {
            out.push((d, 0));
            n /= d;
        } else if n <= 32 {
            break;
        } else {
            let k = 7usize;
            let pad = (k - (n % k)) % k;
            out.push((k, pad));
            n = (n + pad) / k;
        }
    }
    if n > 1 || out.is_empty() {
        out.push((n, 0));
    }
    out
}

/// Expand large `GlobalAvgPool` (`h > 7 || w > 7`) and large `stride == kernel` `AvgPool`
/// into exact divisor `AvgPool` pyramids (or zero-padded depthwise `Conv` pyramids with exact
/// final `1/(H*W)` rescaling when `GlobalAvgPool` has prime factors `> 32`) so every stage fits
/// natively in CNA depthwise conv (`k <= 32`, stride `<= 7`).
pub struct FactorLargePoolPyramidPattern;

impl RewritePattern for FactorLargePoolPyramidPattern {
    fn name(&self) -> &'static str {
        "FactorLargePoolPyramid"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["GlobalAvgPool", "AvgPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let x_id = n.inputs[0];
        let sh = rewriter.graph.tensors[x_id.0].shape.clone();
        if sh.len() != 4 {
            return Ok(false);
        }
        let is_global = matches!(n.op, GraphOp::GlobalAvgPool);
        let (kh_tot, kw_tot) = match n.op {
            GraphOp::GlobalAvgPool if sh[2] > 7 || sh[3] > 7 => (sh[2], sh[3]),
            GraphOp::AvgPool { kernel, stride, pads }
                if pads == [0, 0, 0, 0] && kernel == stride && (kernel[0] > 7 || kernel[1] > 7) =>
            {
                (kernel[0] as usize, kernel[1] as usize)
            }
            _ => return Ok(false),
        };

        if is_global {
            let fh_pad = factor_dim_padded(kh_tot);
            let fw_pad = factor_dim_padded(kw_tot);
            let needs_pad =
                fh_pad.iter().any(|&(_, p)| p > 0) || fw_pad.iter().any(|&(_, p)| p > 0);
            if needs_pad {
                let c = sh[1];
                let steps = fh_pad.len().max(fw_pad.len());
                let final_out = n.outputs[0];
                let mut cur_in = x_id;
                let (mut cur_h, mut cur_w) = (sh[2], sh[3]);
                let mut prev_div = 1usize;
                for step in 0..steps {
                    let (kh, pad_b) = *fh_pad.get(step).unwrap_or(&(1, 0));
                    let (kw, pad_r) = *fw_pad.get(step).unwrap_or(&(1, 0));
                    cur_h = (cur_h + pad_b) / kh;
                    cur_w = (cur_w + pad_r) / kw;
                    let is_last = step + 1 == steps;
                    let cur_out = if is_last {
                        final_out
                    } else {
                        rewriter.graph.add_intermediate_like(
                            format!("{}_gap_s{step}", n.name),
                            x_id,
                            vec![sh[0], sh[1], cur_h, cur_w],
                        )
                    };
                    let sh_step = if cur_h == 1 { 1 } else { kh as u32 };
                    let sw_step = if cur_w == 1 { 1 } else { kw as u32 };
                    // Intermediate stages divide by `kh * kw` (keeping values inside `x`'s dynamic
                    // range since padded elements are exact real 0.0 via `in_zp`); the final stage
                    // applies `prev_div / (kh_tot * kw_tot)` so the overall divisor is exact `1/(H*W)`.
                    let ws = if is_last {
                        (prev_div as f32 / (kh_tot * kw_tot) as f32) / 127.0f32
                    } else {
                        prev_div *= kh * kw;
                        (1.0f32 / (kh * kw) as f32) / 127.0f32
                    };
                    let step_in_scale = rewriter.graph.tensor_scale(cur_in);
                    let w_scales = vec![ws; c];
                    let w_tid = rewriter.graph.add_weight_i8(
                        format!("{}_gap_s{step}_w", n.name),
                        vec![c, 1, kh, kw],
                        w_scales.clone(),
                        vec![127i8 as u8; c * kh * kw],
                    );
                    let b_tid = rewriter.graph.add_zero_bias(
                        format!("{}_gap_s{step}_b", n.name),
                        step_in_scale,
                        &w_scales,
                    );
                    rewriter.emit(
                        format!("{}_gap_s{step}", n.name),
                        GraphOp::Conv {
                            stride: [sh_step, sw_step],
                            pads: [0, 0, pad_b as u32, pad_r as u32],
                            group: c as u32,
                            dilation: [1, 1],
                            act: ActKind::None,
                        },
                        vec![cur_in, w_tid, b_tid],
                        vec![cur_out],
                    );
                    cur_in = cur_out;
                }
                return Ok(true);
            }
        }

        let fh = factor_dim(kh_tot);
        let fw = factor_dim(kw_tot);
        let steps = fh.len().max(fw.len());
        let final_out = n.outputs[0];
        let mut cur_in = x_id;
        let (mut cur_h, mut cur_w) = (sh[2], sh[3]);
        for step in 0..steps {
            let kh = *fh.get(step).unwrap_or(&1);
            let kw = *fw.get(step).unwrap_or(&1);
            cur_h /= kh;
            cur_w /= kw;
            let cur_out = if step + 1 == steps {
                final_out
            } else {
                rewriter.graph.add_intermediate_like(
                    format!("{}_gap_s{step}", n.name),
                    x_id,
                    vec![sh[0], sh[1], cur_h, cur_w],
                )
            };
            // When an axis reduces to a single output element (`cur_h == 1` or `cur_w == 1`),
            // stride along that axis is mathematically irrelevant; clamp to 1 so prime factors
            // > 7 (e.g. 13 for 1440x832, 17 for 1920x1088) stay within CNA's 3-bit stride field.
            let sh_step = if cur_h == 1 { 1 } else { kh as u32 };
            let sw_step = if cur_w == 1 { 1 } else { kw as u32 };
            rewriter.emit(
                format!("{}_gap_s{step}", n.name),
                GraphOp::AvgPool {
                    kernel: [kh as u32, kw as u32],
                    stride: [sh_step, sw_step],
                    pads: [0, 0, 0, 0],
                },
                vec![cur_in],
                vec![cur_out],
            );
            cur_in = cur_out;
        }
        Ok(true)
    }
}

/// Lower `Gemm` -> 1x1 pointwise Conv, and `GlobalAvgPool`/`AvgPool` -> depthwise Conv.
pub struct LowerGemmAndPoolToConvPattern;

impl RewritePattern for LowerGemmAndPoolToConvPattern {
    fn name(&self) -> &'static str {
        "LowerGemmAndPoolToConv"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["Gemm", "GlobalAvgPool", "AvgPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        match n.op {
            GraphOp::Gemm { .. } => {
                let w_id = n.inputs[1];
                let w_shape = rewriter.graph.tensors[w_id.0].shape.clone();
                if w_shape.len() == 2 {
                    rewriter.graph.tensors[w_id.0].shape = vec![w_shape[0], w_shape[1], 1, 1];
                }
                rewriter.emit(
                    n.name,
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: 1,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    n.inputs,
                    n.outputs,
                );
                Ok(true)
            }
            GraphOp::GlobalAvgPool => {
                let x_id = n.inputs[0];
                let x_shape = rewriter.graph.tensors[x_id.0].shape.clone();
                let in_scale = rewriter.graph.tensor_scale(x_id);
                let (c, h, w) = (x_shape[1], x_shape[2], x_shape[3]);
                let ws = (1.0f32 / (h * w) as f32) / 127.0f32;
                let w_scales = vec![ws; c];
                let w_tid = rewriter.graph.add_weight_i8(
                    format!("{}_avg_w", n.name),
                    vec![c, 1, h, w],
                    w_scales.clone(),
                    vec![127i8 as u8; c * h * w],
                );
                let b_tid = rewriter.graph.add_zero_bias(format!("{}_avg_b", n.name), in_scale, &w_scales);
                rewriter.emit(
                    n.name,
                    GraphOp::Conv {
                        stride: [1, 1],
                        pads: [0, 0, 0, 0],
                        group: c as u32,
                        dilation: [1, 1],
                        act: ActKind::None,
                    },
                    vec![x_id, w_tid, b_tid],
                    n.outputs,
                );
                Ok(true)
            }
            GraphOp::AvgPool { kernel, stride, pads } => {
                let x_id = n.inputs[0];
                let out_id = n.outputs[0];
                let x_sh = rewriter.graph.tensors[x_id.0].shape.clone();
                let out_sh = rewriter.graph.tensors[out_id.0].shape.clone();
                let c = x_sh[1];
                let in_scale = rewriter.graph.tensor_scale(x_id);
                let (kh, kw) = (kernel[0] as usize, kernel[1] as usize);
                let kk = kh * kw;

                // ONNX AveragePool defaults to count_include_pad=0: border windows only divide by
                // the number of in-bounds input pixels (`valid_count`), not `kh * kw`.
                let mut uniform_vc = kk;
                let mut need_spatial_corr = false;
                let mut corr_vals: Vec<f32> = Vec::new();
                if pads != [0, 0, 0, 0] && x_sh.len() == 4 && out_sh.len() == 4 {
                    let (ih, iw) = (x_sh[2] as isize, x_sh[3] as isize);
                    let (oh, ow) = (out_sh[2], out_sh[3]);
                    let (sy, sx) = (stride[0] as isize, stride[1] as isize);
                    let (pt, pl) = (pads[0] as isize, pads[1] as isize);
                    let mut min_vc = usize::MAX;
                    let mut max_vc = 0usize;
                    let mut vcs = Vec::with_capacity(oh * ow);
                    for oy in 0..oh {
                        let y0 = oy as isize * sy - pt;
                        let y1 = y0 + kh as isize;
                        let vh = (y1.min(ih) - y0.max(0)).max(0) as usize;
                        for ox in 0..ow {
                            let x0 = ox as isize * sx - pl;
                            let x1 = x0 + kw as isize;
                            let vw = (x1.min(iw) - x0.max(0)).max(0) as usize;
                            let vc = (vh * vw).max(1);
                            min_vc = min_vc.min(vc);
                            max_vc = max_vc.max(vc);
                            vcs.push(vc);
                        }
                    }
                    if min_vc == max_vc && min_vc < kk {
                        // Every output pixel has the same valid count (e.g. 2x1 with 3x3 pad=1):
                        // fold 1/valid_count directly into the DWConv weights with zero extra ops.
                        uniform_vc = min_vc;
                    } else if min_vc < kk
                        && c * oh * ow <= 16384
                        && rewriter.graph.tensors[out_id.0].dtype == crate::ir::graph::DType::Int8
                    {
                        need_spatial_corr = true;
                        corr_vals = vcs.into_iter().map(|vc| kk as f32 / vc as f32).collect();
                    }
                }

                let ws = (1.0f32 / uniform_vc as f32) / 127.0f32;
                let w_scales = vec![ws; c];
                let w_tid = rewriter.graph.add_weight_i8(
                    format!("{}_avgp_w", n.name),
                    vec![c, 1, kh, kw],
                    w_scales.clone(),
                    vec![127i8 as u8; c * kh * kw],
                );
                let b_tid = rewriter.graph.add_zero_bias(format!("{}_avgp_b", n.name), in_scale, &w_scales);
                if need_spatial_corr {
                    let (out_sc, out_zp) = rewriter.graph.tensor_scale_zp(out_id);
                    let out_min = out_sc * (-128 - out_zp) as f32;
                    let out_max = out_sc * (127 - out_zp) as f32;
                    let mid_min = out_min.min(0.0);
                    let mid_max = out_max.max(0.0);
                    let mid_sc = ((mid_max - mid_min) / 255.0).max(1e-7);
                    let mid_zp = (-128.0 - mid_min / mid_sc).round().clamp(-128.0, 127.0) as i32;
                    let mid_tid = rewriter.graph.add_intermediate(
                        format!("{}_avgp_raw", n.name),
                        out_sh.clone(),
                        crate::ir::graph::DType::Int8,
                        crate::ir::graph::QuantParam::PerTensor { scale: mid_sc, zp: mid_zp },
                    );
                    let max_corr = corr_vals.iter().copied().fold(1.0f32, f32::max);
                    let corr_sc = (max_corr / 127.0).max(1e-7);
                    let corr_plane: Vec<u8> = corr_vals
                        .iter()
                        .map(|&v| (v / corr_sc).round().clamp(1.0, 127.0) as i8 as u8)
                        .collect();
                    let mut corr_bytes = Vec::with_capacity(c * corr_plane.len());
                    for _ in 0..c {
                        corr_bytes.extend_from_slice(&corr_plane);
                    }
                    let corr_tid = rewriter.graph.add_tensor(
                        format!("{}_avgp_corr", n.name),
                        vec![1, c, out_sh[2], out_sh[3]],
                        crate::ir::graph::DType::Int8,
                        crate::ir::graph::QuantParam::PerTensor { scale: corr_sc, zp: 0 },
                        crate::ir::graph::TensorRole::Constant,
                        Some(corr_bytes),
                    );
                    rewriter.emit(
                        format!("{}_dw", n.name),
                        GraphOp::Conv {
                            stride,
                            pads,
                            group: c as u32,
                            dilation: [1, 1],
                            act: ActKind::None,
                        },
                        vec![x_id, w_tid, b_tid],
                        vec![mid_tid],
                    );
                    rewriter.emit(
                        n.name,
                        GraphOp::Mul,
                        vec![mid_tid, corr_tid],
                        vec![out_id],
                    );
                } else {
                    rewriter.emit(
                        n.name,
                        GraphOp::Conv {
                            stride,
                            pads,
                            group: c as u32,
                            dilation: [1, 1],
                            act: ActKind::None,
                        },
                        vec![x_id, w_tid, b_tid],
                        n.outputs,
                    );
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }
}

/// Lower exact 2x/4x `ResizeBilinear` to `ResizeNearest` + depthwise separable smoothing `Conv`
/// + border-correction spatial `Mul` (`[1, 1, out_h, out_w]`).
///
/// Because `ResizeNearest` duplicates edge pixels, a zero-padded separable depthwise filter
/// produces exact bilinear values in the interior and a known constant attenuation on border
/// pixels (e.g. `3/4` on edges and `9/16` on corners for 2x `half_pixel`). Multiplying by
/// the reciprocal spatial mask restores exact edge-replicated ONNX `Resize(mode="linear")`
/// semantics for both symmetric and asymmetric INT8 as well as FP16.
pub struct LowerResizeBilinearPattern;

impl RewritePattern for LowerResizeBilinearPattern {
    fn name(&self) -> &'static str {
        "LowerResizeBilinear"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["ResizeBilinear"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::ResizeBilinear { scale_h, scale_w, coord_mode } = n.op else {
            return Ok(false);
        };
        let (x_id, y_id) = (n.inputs[0], n.outputs[0]);
        let x_sh = rewriter.graph.tensors[x_id.0].shape.clone();
        if x_sh.len() != 4 || scale_h != scale_w {
            return Ok(false);
        }
        let (batch, c, in_h, in_w) = (x_sh[0], x_sh[1], x_sh[2], x_sh[3]);
        let s = scale_h as usize;
        let (out_h, out_w) = (in_h * s, in_w * s);

        let (taps, denom, w_mul, pads, mask_scale): (&[i32], f32, i32, [u32; 4], f32) =
            match (coord_mode, scale_h) {
                // 2x half_pixel: k = [1, 2, 1]/4 separable -> [31, 62, 124] exact INT8;
                // border mask in {1, 4/3, 16/9} -> [63, 84, 112] at scale=1/63 exact INT8.
                (ResizeCoordMode::HalfPixel, 2) => {
                    (&[1, 2, 1], 16.0, 31, [1, 1, 1, 1], 1.0 / 63.0)
                }
                // 4x half_pixel: k = [1, 2, 2, 2, 1]/8 separable -> [31, 62, 124] exact INT8;
                // border mask max = (8/5)^2 = 64/25 = 2.56.
                (ResizeCoordMode::HalfPixel, 4) => {
                    (&[1, 2, 2, 2, 1], 64.0, 31, [2, 2, 2, 2], (64.0 / 25.0) / 127.0)
                }
                // 8x half_pixel: k = [1, 2, 2, 2, 2, 2, 2, 2, 1]/16 separable -> [31, 62, 124] exact INT8;
                // border mask max = (16/9)^2 = 256/81 ≈ 3.1605.
                (ResizeCoordMode::HalfPixel, 8) => (
                    &[1, 2, 2, 2, 2, 2, 2, 2, 1],
                    256.0,
                    31,
                    [4, 4, 4, 4],
                    (256.0 / 81.0) / 127.0,
                ),
                // 2x asymmetric: k = [1, 1]/2 separable -> [124] exact INT8;
                // border mask in {1, 2, 4} -> [31, 62, 124] at scale=1/31 exact INT8.
                (ResizeCoordMode::Asymmetric, 2) => {
                    (&[1, 1], 4.0, 124, [0, 0, 1, 1], 1.0 / 31.0)
                }
                _ => return Ok(false),
            };

        let k = taps.len();
        let (in_scale, in_zp) = rewriter.graph.tensor_scale_zp(x_id);

        // 1. Native nearest-neighbor upsampling `x -> u`.
        let u_tid = rewriter.graph.add_intermediate_like(
            format!("{}_nn", n.name),
            x_id,
            vec![batch, c, out_h, out_w],
        );
        rewriter.emit(
            format!("{}_nn", n.name),
            GraphOp::ResizeNearest { scale_h, scale_w },
            vec![x_id],
            vec![u_tid],
        );

        // 2. Separable depthwise smoothing Conv `u -> v`.
        // Ensure `v`'s quantization range covers 0.0 so zero-padded border pixels never clip.
        let x_min = (-128 - in_zp) as f32 * in_scale;
        let x_max = (127 - in_zp) as f32 * in_scale;
        let v_quant = if x_min <= 0.0 && x_max >= 0.0 {
            rewriter.graph.tensors[x_id.0].quant.clone()
        } else {
            let v_min = x_min.min(0.0);
            let v_max = x_max.max(0.0);
            let v_sc = ((v_max - v_min) / 255.0).max(1e-8);
            let v_zp = (-128.0 - v_min / v_sc).round().clamp(-128.0, 127.0) as i32;
            QuantParam::PerTensor { scale: v_sc, zp: v_zp }
        };
        let v_tid = rewriter.graph.add_intermediate(
            format!("{}_blur", n.name),
            vec![batch, c, out_h, out_w],
            rewriter.graph.tensors[x_id.0].dtype,
            v_quant,
        );

        let ws = 1.0f32 / (denom * w_mul as f32);
        let w_scales = vec![ws; c];
        let mut w_data = Vec::with_capacity(c * k * k);
        for _ in 0..c {
            for &ty in taps {
                for &tx in taps {
                    w_data.push((ty * tx * w_mul) as i8 as u8);
                }
            }
        }
        let w_tid = rewriter.graph.add_weight_i8(
            format!("{}_blur_w", n.name),
            vec![c, 1, k, k],
            w_scales.clone(),
            w_data,
        );
        let b_tid =
            rewriter.graph.add_zero_bias(format!("{}_blur_b", n.name), in_scale, &w_scales);
        rewriter.emit(
            format!("{}_blur", n.name),
            GraphOp::Conv {
                stride: [1, 1],
                pads,
                group: c as u32,
                dilation: [1, 1],
                act: ActKind::None,
            },
            vec![u_tid, w_tid, b_tid],
            vec![v_tid],
        );

        // 3. Exact border-correction spatial Mul `v * mask -> y`.
        let edge_factor = |idx: usize, len: usize| -> f32 {
            match (coord_mode, scale_h) {
                (ResizeCoordMode::HalfPixel, 2) => {
                    if idx == 0 || idx + 1 == len {
                        4.0 / 3.0
                    } else {
                        1.0
                    }
                }
                (ResizeCoordMode::HalfPixel, 4) => {
                    if idx == 0 || idx + 1 == len {
                        8.0 / 5.0
                    } else if idx == 1 || idx + 2 == len {
                        8.0 / 7.0
                    } else {
                        1.0
                    }
                }
                (ResizeCoordMode::HalfPixel, 8) => {
                    if idx == 0 || idx + 1 == len {
                        16.0 / 9.0
                    } else if idx == 1 || idx + 2 == len {
                        16.0 / 11.0
                    } else if idx == 2 || idx + 3 == len {
                        16.0 / 13.0
                    } else if idx == 3 || idx + 4 == len {
                        16.0 / 15.0
                    } else {
                        1.0
                    }
                }
                (ResizeCoordMode::Asymmetric, 2) => {
                    if idx + 1 == len {
                        2.0
                    } else {
                        1.0
                    }
                }
                _ => 1.0,
            }
        };
        let mut mask_f32 = Vec::with_capacity(out_h * out_w);
        let mut mask_i8 = Vec::with_capacity(out_h * out_w);
        for oy in 0..out_h {
            let fy = edge_factor(oy, out_h);
            for ox in 0..out_w {
                let val = fy * edge_factor(ox, out_w);
                mask_f32.push(val);
                let q = (val / mask_scale).round().clamp(-128.0, 127.0) as i8;
                mask_i8.push(q as u8);
            }
        }
        let mask_tid = rewriter.graph.add_tensor(
            format!("{}_mask", n.name),
            vec![1, 1, out_h, out_w],
            DType::Int8,
            QuantParam::PerTensor { scale: mask_scale, zp: 0 },
            TensorRole::Constant,
            Some(mask_i8),
        );
        rewriter.graph.tensors[mask_tid.0].fp32_const = Some(mask_f32);
        rewriter.emit(
            format!("{}_bcorr", n.name),
            GraphOp::Mul,
            vec![v_tid, mask_tid],
            vec![y_id],
        );
        Ok(true)
    }
}

/// Factor a resize scale axis `s >= 1` into `ConvTranspose`-compatible steps in `2..=8`.
/// Returns `Some(vec![])` for `s == 1`, or `None` if `s` has a prime factor `> 7`.
fn factor_resize_axis_le8(mut s: u32) -> Option<Vec<u32>> {
    if s == 0 {
        return None;
    }
    let mut out = Vec::new();
    for f in [8u32, 7, 6, 5, 4, 3, 2] {
        while s % f == 0 {
            out.push(f);
            s /= f;
        }
    }
    if s == 1 { Some(out) } else { None }
}

/// Lower non-native `ResizeNearest` (anisotropic `scale_h != scale_w`, non-power-of-two,
/// or isotropic power-of-two `> 8`) into:
/// 1. Minimal-resolution `ConvTranspose(kh x kw, stride=[kh, kw])` pixel-replication steps
///    for the anisotropic / non-power-of-two remainder, followed by
/// 2. Native isotropic `8x` / `4x` / `2x` `ResizeNearest` steps for the maximal common
///    power-of-two factor.
pub struct ExpandResizeNearestPattern;

impl RewritePattern for ExpandResizeNearestPattern {
    fn name(&self) -> &'static str {
        "ExpandResizeNearest"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["ResizeNearest"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::ResizeNearest { scale_h, scale_w } = n.op else {
            return Ok(false);
        };
        // RV1126B DPU supports 2x, 4x, and 8x isotropic nearest-neighbor upsampling natively.
        if scale_h == scale_w && matches!(scale_h, 2 | 4 | 8) {
            return Ok(false);
        }
        if scale_h == 0 || scale_w == 0 || (scale_h == 1 && scale_w == 1) {
            return Ok(false);
        }

        let base_shape = rewriter.graph.tensors[n.inputs[0].0].shape.clone();
        if base_shape.len() != 4 {
            return Ok(false);
        }

        // Factor out the maximal common power-of-two isotropic scale for native DPU Resize.
        let iso_pow2 = 1u32 << scale_h.trailing_zeros().min(scale_w.trailing_zeros());
        let rem_h = scale_h / iso_pow2;
        let rem_w = scale_w / iso_pow2;
        let (Some(fh), Some(fw)) = (factor_resize_axis_le8(rem_h), factor_resize_axis_le8(rem_w))
        else {
            return Ok(false);
        };

        // Decompose `iso_pow2` into greedy native 8x / 4x / 2x steps.
        let mut iso_steps = Vec::new();
        let mut iso_rem = iso_pow2;
        for f in [8u32, 4, 2] {
            while iso_rem % f == 0 {
                iso_steps.push(f);
                iso_rem /= f;
            }
        }

        let deconv_steps = fh.len().max(fw.len());
        let total_steps = deconv_steps + iso_steps.len();
        if total_steps == 0 {
            return Ok(false);
        }

        let c = base_shape[1];
        let mut cur_in = n.inputs[0];
        let final_out = n.outputs[0];
        let (mut cur_h, mut cur_w) = (base_shape[2], base_shape[3]);
        let mut step_idx = 0usize;

        // 1. Emit ConvTranspose replication steps FIRST on the smallest spatial resolution.
        for di in 0..deconv_steps {
            let kh = *fh.get(di).unwrap_or(&1) as usize;
            let kw = *fw.get(di).unwrap_or(&1) as usize;
            cur_h *= kh;
            cur_w *= kw;
            let is_last = step_idx + 1 == total_steps;
            let cur_out = if is_last {
                final_out
            } else {
                rewriter.graph.add_intermediate_like(
                    format!("{}_deconv{di}", n.name),
                    final_out,
                    vec![base_shape[0], c, cur_h, cur_w],
                )
            };
            let in_scale = rewriter.graph.tensor_scale(cur_in);
            let ws = 1.0f32 / 127.0f32;
            let w_scales = vec![ws; c];
            let mut w_data = vec![0u8; c * c * kh * kw];
            for ch in 0..c {
                let base = (ch * c + ch) * kh * kw;
                for k in 0..(kh * kw) {
                    w_data[base + k] = 127i8 as u8;
                }
            }
            let w_tid = rewriter.graph.add_weight_i8(
                format!("{}_deconv{di}_w", n.name),
                vec![c, c, kh, kw],
                w_scales.clone(),
                w_data,
            );
            let b_tid = rewriter.graph.add_zero_bias(
                format!("{}_deconv{di}_b", n.name),
                in_scale,
                &w_scales,
            );
            rewriter.emit(
                format!("{}_deconv{di}", n.name),
                GraphOp::ConvTranspose {
                    stride: [kh as u32, kw as u32],
                    pads: [0, 0, 0, 0],
                    group: 1,
                    dilation: [1, 1],
                    act: ActKind::None,
                },
                vec![cur_in, w_tid, b_tid],
                vec![cur_out],
            );
            cur_in = cur_out;
            step_idx += 1;
        }

        // 2. Emit native isotropic 8x / 4x / 2x ResizeNearest steps.
        for (ii, &f) in iso_steps.iter().enumerate() {
            cur_h *= f as usize;
            cur_w *= f as usize;
            let is_last = step_idx + 1 == total_steps;
            let cur_out = if is_last {
                final_out
            } else {
                rewriter.graph.add_intermediate_like(
                    format!("{}_iso{ii}", n.name),
                    final_out,
                    vec![base_shape[0], c, cur_h, cur_w],
                )
            };
            rewriter.emit(
                format!("{}_step{step_idx}", n.name),
                GraphOp::ResizeNearest { scale_h: f, scale_w: f },
                vec![cur_in],
                vec![cur_out],
            );
            cur_in = cur_out;
            step_idx += 1;
        }
        Ok(true)
    }
}

/// Canonicalize degenerate 1-row or 1-column padded `MaxPool` axes (`ih==1 && oh==1` with
/// `kh>1`, or `iw==1 && ow==1` with `kw>1`) to `k=1, stride=1, pad=0`.
///
/// Mathematically `max(x[0], -inf, ...) == x[0]`, and on RV1126B PPU silicon a 1-row/1-col
/// padded `MaxPool` with `C > 16` (multiple channel surfaces) silently corrupts surfaces >= 1.
pub struct CanonicalizeDegenerateMaxPoolPattern;

impl RewritePattern for CanonicalizeDegenerateMaxPoolPattern {
    fn name(&self) -> &'static str {
        "CanonicalizeDegenerateMaxPool"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["MaxPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::MaxPool {
            kernel: [mut kh, mut kw],
            stride: [mut sy, mut sx],
            pads: [mut pt, mut pl, mut pb, mut pr],
        } = n.op
        else {
            return Ok(false);
        };
        let x_sh = &rewriter.graph.tensors[n.inputs[0].0].shape;
        let y_sh = &rewriter.graph.tensors[n.outputs[0].0].shape;
        if x_sh.len() != 4 || y_sh.len() != 4 {
            return Ok(false);
        }
        let mut changed = false;
        if x_sh[2] == 1 && y_sh[2] == 1 && (kh > 1 || pt > 0 || pb > 0) && pt < kh && pb < kh {
            kh = 1;
            sy = 1;
            pt = 0;
            pb = 0;
            changed = true;
        }
        if x_sh[3] == 1 && y_sh[3] == 1 && (kw > 1 || pl > 0 || pr > 0) && pl < kw && pr < kw {
            kw = 1;
            sx = 1;
            pl = 0;
            pr = 0;
            changed = true;
        }
        if !changed {
            return Ok(false);
        }
        rewriter.emit(
            n.name,
            GraphOp::MaxPool {
                kernel: [kh, kw],
                stride: [sy, sx],
                pads: [pt, pl, pb, pr],
            },
            n.inputs,
            n.outputs,
        );
        Ok(true)
    }
}

/// Decompose large stride-1 same-padded `MaxPool(k > 8)` (e.g. SPP 9x9 / 13x13 in PP-YOLOE)
/// into an exact chain of `<= 7x7` `MaxPool`s, since RV1126B PPU `0x6034` only encodes 3-bit
/// `kh-1`/`kw-1` (`<= 8`).
pub struct DecomposeLargeMaxPoolPattern;

impl RewritePattern for DecomposeLargeMaxPoolPattern {
    fn name(&self) -> &'static str {
        "DecomposeLargeMaxPool"
    }

    fn scope(&self) -> MatchScope {
        MatchScope::Ops(&["MaxPool"])
    }

    fn match_and_rewrite_op(
        &self,
        node_id: NodeId,
        rewriter: &mut PatternRewriter<'_>,
        _target: &TargetSpec,
    ) -> Result<bool> {
        let n = rewriter.graph.node(node_id).clone();
        let GraphOp::MaxPool { kernel: [kh, kw], stride: [1, 1], pads: [pt, pl, pb, pr] } = n.op
        else {
            return Ok(false);
        };
        if kh != kw || kh <= 8 || kh % 2 == 0 {
            return Ok(false);
        }
        let half = (kh - 1) / 2;
        if pt != half || pl != half || pb != half || pr != half {
            return Ok(false);
        }
        let mut step_ks: Vec<u32> = Vec::new();
        let mut rem = kh - 1;
        while rem > 6 {
            step_ks.push(5);
            rem -= 4;
        }
        if rem > 0 {
            step_ks.push(rem + 1);
        }
        let mut cur_in = n.inputs[0];
        let final_out = n.outputs[0];
        let out_shape = rewriter.graph.tensors[final_out.0].shape.clone();
        for (si, &sk) in step_ks.iter().enumerate() {
            let sp = (sk - 1) / 2;
            let cur_out = if si + 1 == step_ks.len() {
                final_out
            } else {
                rewriter.graph.add_intermediate_like(
                    format!("{}_mp{si}", n.name),
                    final_out,
                    out_shape.clone(),
                )
            };
            rewriter.emit(
                format!("{}_mp{si}", n.name),
                GraphOp::MaxPool {
                    kernel: [sk, sk],
                    stride: [1, 1],
                    pads: [sp, sp, sp, sp],
                },
                vec![cur_in],
                vec![cur_out],
            );
            cur_in = cur_out;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_graph_to_rknn;
    use crate::ir::graph::{DType, Graph, GraphOp, QuantParam, ResizeCoordMode, TensorRole};
    use crate::transformation::passes::pattern::PatternRewritePass;
    use crate::transformation::passes::verify::VerifyLowerableGraphPass;
    use crate::transformation::passes::GraphPass;

    #[test]
    fn factor_dim_padded_covers_primes_gt_32() {
        for &n in &[1usize, 7, 13, 31, 32, 37, 41, 43, 47, 51, 97, 1009] {
            let steps = factor_dim_padded(n);
            assert!(!steps.is_empty(), "empty steps for n={n}");
            let mut cur = n;
            for (idx, &(k, pad)) in steps.iter().enumerate() {
                assert!(k >= 1 && k <= 32, "n={n} step={idx} k={k} exceeds 32");
                if idx + 1 < steps.len() {
                    assert!(k <= 7, "n={n} non-final step={idx} k={k} exceeds 7");
                }
                assert!(pad < k, "n={n} step={idx} pad={pad} >= k={k}");
                assert_eq!((cur + pad) % k, 0, "n={n} step={idx} ({cur}+{pad})%{k}!=0");
                cur = (cur + pad) / k;
            }
            assert_eq!(cur, 1, "n={n} did not reduce to 1");
        }
    }

    #[test]
    fn global_avg_pool_prime_dims_compile_cleanly() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let tmp = std::env::temp_dir().join("rknpu2c_test_prime_gap");
        std::fs::create_dir_all(&tmp).unwrap();
        for &(c, h, w) in &[(16usize, 47usize, 51usize), (16, 37, 41), (16, 43, 1)] {
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
            let x = g.add_tensor("x".into(), vec![1, c, h, w], DType::Int8, q.clone(), TensorRole::Input, None);
            let y = g.add_tensor("y".into(), vec![1, c, 1, 1], DType::Int8, q, TensorRole::Output, None);
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node("gap".into(), GraphOp::GlobalAvgPool, vec![x], vec![y]);
            let out_path = tmp.join(format!("gap_{h}x{w}.rknn"));
            compile_graph_to_rknn(&mut g, &target, &out_path, false, false)
                .unwrap_or_else(|e| panic!("GlobalAvgPool {h}x{w} failed to compile: {e:#}"));
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn lower_resize_bilinear_emits_nearest_dwconv_and_border_mask_covering_zero() {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        // Strictly positive asymmetric INT8 input: range [1.0, 3.0] -> scale=2/255, zp=-255?
        // Use scale=0.01, zp=-228 -> representable range [1.0, 3.55] (strictly > 0).
        let q_pos = QuantParam::PerTensor { scale: 0.01, zp: -228 };
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 16, 4, 4], DType::Int8, q_pos.clone(), TensorRole::Input, None);
        let y = g.add_tensor("y".into(), vec![1, 16, 8, 8], DType::Int8, q_pos, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "rsz_lin".into(),
            GraphOp::ResizeBilinear { scale_h: 2, scale_w: 2, coord_mode: ResizeCoordMode::HalfPixel },
            vec![x],
            vec![y],
        );

        let pass = PatternRewritePass::single(LowerResizeBilinearPattern);
        assert!(pass.run(&mut g, &target).unwrap());
        VerifyLowerableGraphPass.run(&mut g, &target).unwrap();

        let live = g.live_node_ids();
        assert_eq!(live.len(), 3);
        assert!(matches!(g.node(live[0]).op, GraphOp::ResizeNearest { scale_h: 2, scale_w: 2 }));
        assert!(matches!(g.node(live[1]).op, GraphOp::Conv { group: 16, pads: [1, 1, 1, 1], .. }));
        assert!(matches!(g.node(live[2]).op, GraphOp::Mul));

        // Verify intermediate `v` covers 0.0 so zero-padded borders do not clip.
        let v_tid = g.node(live[1]).outputs[0];
        let (v_sc, v_zp) = g.tensor_scale_zp(v_tid);
        let v_min = (-128 - v_zp) as f32 * v_sc;
        let v_max = (127 - v_zp) as f32 * v_sc;
        assert!(v_min <= 1e-4 && v_max >= 3.5, "v range [{v_min}, {v_max}] must cover [0, x_max]");
    }

    #[test]
    fn canonicalizes_degenerate_1d_padded_maxpool() -> Result<()> {
        let target = TargetSpec::rv1126b();
        for (shape, expected_k, expected_p) in [
            (vec![1, 24, 1, 4], [1, 3], [0, 1, 0, 1]),
            (vec![1, 24, 4, 1], [3, 1], [1, 0, 1, 0]),
        ] {
            let mut g = Graph::default();
            let x = g.add_tensor(
                "x".into(),
                shape.clone(),
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Input,
                None,
            );
            let y = g.add_tensor(
                "y".into(),
                shape,
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Output,
                None,
            );
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "mp".into(),
                GraphOp::MaxPool {
                    kernel: [3, 3],
                    stride: [1, 1],
                    pads: [1, 1, 1, 1],
                },
                vec![x],
                vec![y],
            );
            let changed = PatternRewritePass::single(CanonicalizeDegenerateMaxPoolPattern)
                .run(&mut g, &target)?;
            assert!(changed);
            let live: Vec<_> = g.nodes.iter().filter(|n| !n.dead).collect();
            assert_eq!(live.len(), 1);
            assert!(matches!(
                live[0].op,
                GraphOp::MaxPool {
                    kernel,
                    stride: [1, 1],
                    pads,
                } if kernel == expected_k && pads == expected_p
            ));
        }
        Ok(())
    }

    #[test]
    fn padded_avgpool_count_include_pad_zero_correction() -> Result<()> {
        let target = TargetSpec::rv1126b();
        // Uniform valid_count=2 on [1, 8, 2, 1] with 3x3 pad=1 -> single DWConv (no Mul)
        {
            let mut g = Graph::default();
            let x = g.add_tensor(
                "x".into(),
                vec![1, 8, 2, 1],
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Input,
                None,
            );
            let y = g.add_tensor(
                "y".into(),
                vec![1, 8, 2, 1],
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Output,
                None,
            );
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "ap".into(),
                GraphOp::AvgPool {
                    kernel: [3, 3],
                    stride: [1, 1],
                    pads: [1, 1, 1, 1],
                },
                vec![x],
                vec![y],
            );
            assert!(PatternRewritePass::single(LowerGemmAndPoolToConvPattern).run(&mut g, &target)?);
            let live: Vec<_> = g.nodes.iter().filter(|n| !n.dead).collect();
            assert_eq!(live.len(), 1);
            assert!(matches!(live[0].op, GraphOp::Conv { group: 8, .. }));
            let QuantParam::PerChannel { scales, .. } = &g.tensors[live[0].inputs[1].0].quant
            else {
                panic!("expected per-channel weights");
            };
            assert!((scales[0] - (0.5 / 127.0)).abs() < 1e-6);
        }
        // Non-uniform valid_count on [1, 16, 4, 4] with 3x3 pad=1 -> DWConv + Mul([1,16,4,4])
        {
            let mut g = Graph::default();
            let x = g.add_tensor(
                "x".into(),
                vec![1, 16, 4, 4],
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Input,
                None,
            );
            let y = g.add_tensor(
                "y".into(),
                vec![1, 16, 4, 4],
                DType::Int8,
                QuantParam::PerTensor { scale: 0.05, zp: 0 },
                TensorRole::Output,
                None,
            );
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "ap".into(),
                GraphOp::AvgPool {
                    kernel: [3, 3],
                    stride: [1, 1],
                    pads: [1, 1, 1, 1],
                },
                vec![x],
                vec![y],
            );
            assert!(PatternRewritePass::single(LowerGemmAndPoolToConvPattern).run(&mut g, &target)?);
            let live: Vec<_> = g.nodes.iter().filter(|n| !n.dead).collect();
            assert_eq!(live.len(), 2);
            assert!(matches!(live[0].op, GraphOp::Conv { group: 16, .. }));
            assert!(matches!(live[1].op, GraphOp::Mul));
            assert_eq!(g.tensors[live[1].inputs[1].0].shape, vec![1, 16, 4, 4]);
        }
        Ok(())
    }

    #[test]
    fn expand_anisotropic_resize_nearest_compiles_cleanly() -> Result<()> {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let tmp = std::env::temp_dir().join("rknpu2c_test_aniso_resize");
        std::fs::create_dir_all(&tmp)?;
        for &(c, ih, iw, sh, sw) in &[
            (16usize, 1usize, 1usize, 16u32, 32u32),
            (16, 4, 8, 2, 4),
            (16, 4, 4, 3, 1),
        ] {
            let mut g = Graph::default();
            let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
            let x = g.add_tensor(
                "x".into(),
                vec![1, c, ih, iw],
                DType::Int8,
                q.clone(),
                TensorRole::Input,
                None,
            );
            let y = g.add_tensor(
                "y".into(),
                vec![1, c, ih * sh as usize, iw * sw as usize],
                DType::Int8,
                q,
                TensorRole::Output,
                None,
            );
            g.inputs.push(x);
            g.outputs.push(y);
            g.add_node(
                "rsz".into(),
                GraphOp::ResizeNearest { scale_h: sh, scale_w: sw },
                vec![x],
                vec![y],
            );
            let out_path = tmp.join(format!("aniso_{ih}x{iw}_s{sh}x{sw}.rknn"));
            compile_graph_to_rknn(&mut g, &target, &out_path, false, false)?;
            assert!(out_path.exists());
        }
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }

    #[test]
    fn lower_resize_bilinear_8x_half_pixel_compiles_cleanly() -> Result<()> {
        let target = TargetSpec::from_name("rv1126b").unwrap();
        let tmp = std::env::temp_dir().join("rknpu2c_test_bilinear_8x");
        std::fs::create_dir_all(&tmp)?;
        let q = QuantParam::PerTensor { scale: 0.05, zp: 0 };
        let mut g = Graph::default();
        let x = g.add_tensor("x".into(), vec![1, 16, 2, 4], DType::Int8, q.clone(), TensorRole::Input, None);
        let y = g.add_tensor("y".into(), vec![1, 16, 16, 32], DType::Int8, q, TensorRole::Output, None);
        g.inputs.push(x);
        g.outputs.push(y);
        g.add_node(
            "rsz_lin8".into(),
            GraphOp::ResizeBilinear { scale_h: 8, scale_w: 8, coord_mode: ResizeCoordMode::HalfPixel },
            vec![x],
            vec![y],
        );
        let out_path = tmp.join("bilinear_8x.rknn");
        compile_graph_to_rknn(&mut g, &target, &out_path, false, false)?;
        assert!(out_path.exists());
        let _ = std::fs::remove_dir_all(&tmp);
        Ok(())
    }
}
