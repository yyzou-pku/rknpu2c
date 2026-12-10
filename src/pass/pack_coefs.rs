//! Mid-end pass: pack Conv/Deconv weights, biases, scalar BRDMA records, and LUT BN tables.

use crate::backend::coefs::{
    align_up, coef_table_bytes, pack_biases_f3, pack_weights_f3, scale_table_bytes, ConvCoefParams,
};
use crate::ir::engine::LutSpec;
use crate::ir::graph::QuantParam;
use crate::ir::schedule::{
    tensor_scale_zp, ConvDesc, ScheduledOpKind, ScheduledProgram, TensorIoMeta,
};
use crate::pass::SchedulePass;
use crate::target::TargetSpec;
use anyhow::{Context, Result};

pub struct PackCoefsPass {
    pub fp16_io: bool,
}

fn bytes_to_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn write_lut_bn_record(
    io: &TensorIoMeta,
    conv: &mut ConvDesc,
    biases: &mut Option<Vec<u8>>,
    spec: &LutSpec,
) {
    let tb = coef_table_bytes(conv.depthwise, io.output_channels as usize);
    let sb = scale_table_bytes(io.output_channels as usize);
    let bn_off = align_up(tb + sb + 64, 64);
    conv.bn_offset = bn_off as u32;

    let x_max = spec.x_max();
    let bn_ratio = (io.input_scale as f64) * (conv.weights_scale as f64) * (16384.0 / x_max);
    let mut bn_shift: i32 = 0;
    while bn_shift < 14 && bn_ratio * ((1u64 << bn_shift) as f64) < 16384.0 {
        bn_shift += 1;
    }
    while bn_shift > 0 && bn_ratio * ((1u64 << bn_shift) as f64) >= 32768.0 {
        bn_shift -= 1;
    }
    let bn_mul = ((bn_ratio * ((1u64 << bn_shift) as f64)).round() as i64).min(0x7fff);
    let bn_mul_u16 = bn_mul as u16;
    let sh_w = (((bn_shift & 0xff) << 8) | (bn_shift & 0xff)) as u16;

    let n_groups = (io.output_channels as usize).div_ceil(8).max(1);
    let total_bn_bytes = n_groups * 64;
    if let Some(bm) = biases.as_mut() {
        if bm.len() < bn_off + total_bn_bytes {
            bm.resize(bn_off + total_bn_bytes, 0);
        }
        bm[bn_off..bn_off + total_bn_bytes].fill(0);
        for g in 0..n_groups {
            let base = bn_off + g * 64;
            for lane in 0..8 {
                bm[base + 0x20 + lane * 2..base + 0x20 + lane * 2 + 2]
                    .copy_from_slice(&bn_mul_u16.to_le_bytes());
                bm[base + 0x30 + lane * 2..base + 0x30 + lane * 2 + 2]
                    .copy_from_slice(&sh_w.to_le_bytes());
            }
        }
    }
}

impl SchedulePass for PackCoefsPass {
    fn name(&self) -> &'static str {
        "PackCoefs"
    }

    fn run(&self, prog: &mut ScheduledProgram<'_>, _target: &TargetSpec) -> Result<()> {
        for (idx, op) in prog.ops.iter_mut().enumerate() {
            match &mut op.kind {
                ScheduledOpKind::Conv(conv) => {
                    let cna = prog.eng.nodes[idx]
                        .cna_core
                        .as_ref()
                        .context("Conv op missing EngineNode cna_core")?;
                    let w_t = &prog.graph.tensors[cna.weight_surface.0];
                    let b_t = &prog.graph.tensors[cna.bias_surface.0];
                    let w_raw = w_t
                        .const_data
                        .as_deref()
                        .context("Conv weight missing const_data")?;
                    let b_bytes = b_t
                        .const_data
                        .as_deref()
                        .context("Conv bias missing const_data")?;
                    let biases_i32 = bytes_to_i32_vec(b_bytes);

                    let (wt_scale_scalar, wt_zp) = tensor_scale_zp(&w_t.quant);
                    let wt_scales_slice: &[f32] = match &w_t.quant {
                        QuantParam::PerChannel { scales, .. } if !scales.is_empty() => {
                            scales.as_slice()
                        }
                        _ => &[],
                    };

                    let flipped_buf: Vec<u8>;
                    let (weights_oihw, wt_ic_g): (&[u8], usize) = if conv.is_deconv {
                        let (w_ic, w_oc, w_kh, w_kw) =
                            (w_t.shape[0], w_t.shape[1], w_t.shape[2], w_t.shape[3]);
                        let mut out = vec![0u8; w_oc * w_ic * w_kh * w_kw];
                        for ic in 0..w_ic {
                            for oc in 0..w_oc {
                                for ky in 0..w_kh {
                                    for kx in 0..w_kw {
                                        let src = ((ic * w_oc + oc) * w_kh + ky) * w_kw + kx;
                                        let dst = ((oc * w_ic + ic) * w_kh + (w_kh - 1 - ky))
                                            * w_kw
                                            + (w_kw - 1 - kx);
                                        out[dst] = w_raw[src];
                                    }
                                }
                            }
                        }
                        flipped_buf = out;
                        (&flipped_buf, w_ic)
                    } else {
                        let ic_g = if w_t.shape.len() >= 2 { w_t.shape[1] } else { 1 };
                        (w_raw, ic_g)
                    };

                    let orig_in_ch = prog.eng.surfaces[op.io.input_index].dims_nhwc[3] as usize;
                    let coef_p = ConvCoefParams {
                        in_w: op.io.input_width as usize,
                        in_h: op.io.input_height as usize,
                        in_ch: orig_in_ch,
                        out_ch: op.io.output_channels as usize,
                        kh: conv.weights_height as usize,
                        kw: conv.weights_width as usize,
                        stride_x: conv.stride_x as usize,
                        depthwise: conv.depthwise,
                        fp16_io: !conv.is_deconv && self.fp16_io,
                        in_scale: op.io.input_scale,
                        in_zp: op.io.input_zp,
                        in_signed: op.io.input_signed,
                        out_scale: op.io.output_scale,
                        wt_scale: wt_scale_scalar,
                        wt_scales: wt_scales_slice,
                        wt_zp,
                        wt_signed: w_t.dtype.is_signed(),
                        wt_ic_g,
                        weights_oihw,
                        biases_i32: &biases_i32,
                    };
                    op.packed.weights = Some(pack_weights_f3(&coef_p));
                    op.packed.biases = Some(pack_biases_f3(&coef_p));
                    if let Some(lid) = conv.lut_id {
                        let spec = prog.eng.lut(lid);
                        write_lut_bn_record(&op.io, conv, &mut op.packed.biases, spec);
                    }
                }
                ScheduledOpKind::Concat(c) => {
                    let need_req = c.scales.iter().zip(c.zps.iter()).any(|(&cs, &cz)| {
                        (cs - op.io.output_scale).abs() > 1e-6 || cz != op.io.output_zp
                    });
                    if need_req {
                        let mut bm = vec![0u8; c.zps.len() * 64];
                        for (bk, &cz) in c.zps.iter().enumerate() {
                            let alu: i32 = -cz;
                            bm[bk * 64..bk * 64 + 4].copy_from_slice(&alu.to_le_bytes());
                            bm[bk * 64 + 0x10..bk * 64 + 0x14].copy_from_slice(&alu.to_le_bytes());
                            bm[bk * 64 + 0x20..bk * 64 + 0x22].copy_from_slice(&1u16.to_le_bytes());
                            bm[bk * 64 + 0x30..bk * 64 + 0x32].copy_from_slice(&0u16.to_le_bytes());
                        }
                        op.packed.biases = Some(bm);
                    }
                }
                ScheduledOpKind::Elementwise(ew) => {
                    let mut bm = vec![0u8; 64];
                    let alu_a: i32 = -op.io.input_zp;
                    bm[0x00..0x04].copy_from_slice(&alu_a.to_le_bytes());
                    bm[0x10..0x14].copy_from_slice(&alu_a.to_le_bytes());
                    if ew.is_mul {
                        bm[0x20..0x22].copy_from_slice(&1u16.to_le_bytes());
                        bm[0x30..0x32].copy_from_slice(&0u16.to_le_bytes());
                    } else {
                        let ratio_a = 16384.0 * ((op.io.input_scale as f64) / (ew.b_scale as f64));
                        let mut sh_a: i32 = 0;
                        while sh_a < 15 && ratio_a * ((1u64 << sh_a) as f64) < 16384.0 {
                            sh_a += 1;
                        }
                        while sh_a > 0 && ratio_a * ((1u64 << sh_a) as f64) >= 32768.0 {
                            sh_a -= 1;
                        }
                        let mul_a = ((ratio_a * ((1u64 << sh_a) as f64)).round() as i64).min(0x7fff);
                        let sh_w = (((sh_a & 0xff) << 8) | (sh_a & 0xff)) as u16;
                        bm[0x20..0x22].copy_from_slice(&(mul_a as u16).to_le_bytes());
                        bm[0x30..0x32].copy_from_slice(&sh_w.to_le_bytes());
                    }
                    op.packed.biases = Some(bm);
                }
                _ => {}
            }
        }
        Ok(())
    }
}
