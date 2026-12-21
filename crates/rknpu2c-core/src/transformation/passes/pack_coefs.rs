// SPDX-License-Identifier: AGPL-3.0-only
//! Mid-end pass: pack Conv/Deconv weights, biases, scalar BRDMA records, and LUT BN tables.

use crate::backend::coefs::{
    align_up, coef_table_bytes, pack_biases_f3, pack_biases_f3_fp16, pack_weights_f3,
    pack_weights_f3_fp16, scale_table_bytes, ConvCoefParams,
};
use crate::ir::engine::{CnaCoreDesc, EngineGraph, EwOpKind, LutSpec};
use crate::ir::graph::{DType, Graph, QuantParam};
use crate::backend::compress::DcompMeta;
use crate::ir::schedule::{
    tensor_scale_zp, ConvDesc, ParamBuf, ScheduledOpKind, ScheduledProgram, TensorIoMeta,
};
use crate::transformation::analysis::cna::{is_tight_rgb_conv, is_fp16_single_channel_stem};
use crate::transformation::passes::{ScheduleAnalysisManager, SchedulePass};
use crate::target::TargetSpec;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

/// Extract all static, shape-invariant packed weights (and their bias/BN tables) from
/// a reference [`ScheduledProgram`] into a 64-byte-aligned resident bank, optionally
/// appending a shared uniform `[127, 127, 0, 0]` depthwise pool.
///
/// Returns `(prepacked, resident_bank, strippable_const_names)`:
/// - `strippable_const_names`: constant tensor names whose raw `const_data` can safely be
///   dropped from a frozen template graph (excludes large depthwise kernels that may be
///   width-split on other shapes).
pub fn extract_resident_bank(
    prog: &ScheduledProgram<'_>,
    template_consts: &HashSet<String>,
    uniform_pool_bytes: usize,
) -> Result<(PrepackedCoefs, Vec<u8>, HashSet<String>)> {
    let mut resident_bank = Vec::new();
    let mut prepacked_weights: HashMap<String, PrepackedWeight> = HashMap::new();
    let mut preserve_source: HashSet<String> = HashSet::new();

    for (op_idx, op) in prog.ops.iter().enumerate() {
        let ScheduledOpKind::Conv(c) = &op.kind else {
            continue;
        };
        if c.dynamic_weight.is_some() {
            continue;
        }
        let Some(core) = prog.eng.nodes[op_idx].cna_core.as_ref() else {
            continue;
        };
        let wt_name = &prog.eng.surface(core.weight_surface).name;
        if !template_consts.contains(wt_name) {
            continue;
        }
        let Some(bytes) = op.packed.weights.as_ref().and_then(|b| b.as_owned()) else {
            continue;
        };

        // Large depthwise kernels may be width-split on some shapes; keep raw bytes as fallback.
        if c.depthwise && c.weights_height >= 5 && op.io.output_channels >= 96 {
            preserve_source.insert(wt_name.clone());
        }

        let bias_key = build_resident_bias_key(prog.graph, prog.eng, &op.io, c, core);

        if let Some(existing) = prepacked_weights.get(wt_name) {
            if existing.bias_key.as_ref() != Some(&bias_key) {
                // Another Conv shares this weight with a different bias/BN configuration;
                // keep raw weight bytes so PackCoefsPass can compute weight_sum() for local bias packing.
                preserve_source.insert(wt_name.clone());
            }
            continue;
        }
        let off = resident_bank.len() as u32;
        resident_bank.extend_from_slice(bytes);
        let aligned = align_up(resident_bank.len(), crate::ir::schedule::ALIGN_ARENA);
        resident_bank.resize(aligned, 0);

        let (bias_offset, bias_len, stored_bias_key) = if let Some(ref b_bytes) = op.packed.biases {
            let boff = resident_bank.len() as u32;
            resident_bank.extend_from_slice(b_bytes);
            let b_aligned = align_up(resident_bank.len(), crate::ir::schedule::ALIGN_ARENA);
            resident_bank.resize(b_aligned, 0);
            (Some(boff), b_bytes.len(), Some(bias_key))
        } else {
            (None, 0, None)
        };

        prepacked_weights.insert(
            wt_name.clone(),
            PrepackedWeight {
                offset: off,
                len: bytes.len(),
                dcomp: op.packed.dcomp,
                bias_offset,
                bias_len,
                bn_offset: c.bn_offset,
                bias_key: stored_bias_key,
            },
        );
    }

    let strippable: HashSet<String> = prepacked_weights
        .keys()
        .filter(|name| !preserve_source.contains(*name))
        .cloned()
        .collect();

    let uniform_pool = if uniform_pool_bytes > 0 {
        let cap = align_up(uniform_pool_bytes, crate::ir::schedule::ALIGN_ARENA);
        let pool_off = resident_bank.len() as u32;
        let start = resident_bank.len();
        resident_bank.resize(start + cap, 0);
        for chunk in resident_bank[start..start + cap].chunks_exact_mut(4) {
            chunk.copy_from_slice(&crate::backend::uniform::TAPS);
        }
        Some((pool_off, cap))
    } else {
        None
    };

    Ok((
        PrepackedCoefs {
            weights: prepacked_weights,
            uniform_pool,
        },
        resident_bank,
        strippable,
    ))
}

/// Identity of all per-op parameters that determine a Conv's packed bias/BN/scale table.
/// Resident bias reuse is only permitted when this key matches identically.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResidentBiasKey {
    pub bias_name: String,
    pub bias_dtype: DType,
    pub input_dtype: DType,
    pub output_dtype: DType,
    pub orig_in_ch: u32,
    pub output_channels: u32,
    pub weights_height: u32,
    pub weights_width: u32,
    pub depthwise: bool,
    pub is_deconv: bool,
    pub tight_rgb: bool,
    pub fp16_stem: bool,
    pub input_scale_bits: u32,
    pub input_zp: i32,
    pub input_signed: bool,
    pub output_scale_bits: u32,
    pub weights_scale_bits: u32,
    pub lut_x_max_bits: Option<u64>,
}

/// Minimum packed bias/BN/scale byte length required by a scheduled Conv op.
pub fn conv_bias_table_bytes(io: &TensorIoMeta, conv: &ConvDesc) -> usize {
    let oc = io.output_channels as usize;
    let base = if io.input_dtype == DType::Fp16 && io.output_dtype == DType::Fp16 {
        let bias_len = if conv.depthwise {
            align_up(oc, 32)
        } else {
            align_up(oc, 16)
        };
        let bias_bytes = align_up(bias_len * 4, 64);
        if conv.depthwise {
            bias_bytes + 512
        } else {
            bias_bytes
        }
    } else if is_fp16_single_channel_stem(io, conv) {
        align_up(oc, 16) * 4
    } else {
        let tb = coef_table_bytes(conv.depthwise, oc);
        let sb = scale_table_bytes(oc);
        let min_needed = align_up(tb + sb + 64, 64) + 64;
        min_needed.max(align_up(tb + 64, 64))
    };
    if conv.bn_offset > 0 || conv.lut_id.is_some() {
        let n_groups = oc.div_ceil(8).max(1);
        let bn_end = (conv.bn_offset as usize).saturating_add(n_groups * 64);
        base.max(bn_end)
    } else {
        base
    }
}

fn build_resident_bias_key(
    graph: &Graph,
    eng: &EngineGraph,
    io: &TensorIoMeta,
    conv: &ConvDesc,
    cna: &CnaCoreDesc,
) -> ResidentBiasKey {
    let b_t = &graph.tensors[cna.bias_surface.0];
    let orig_in_ch = if cna.in_view_override.is_some() {
        io.input_channels
    } else {
        eng.surfaces[io.input_index].dims_nhwc[3]
    };
    ResidentBiasKey {
        bias_name: b_t.name.clone(),
        bias_dtype: b_t.dtype,
        input_dtype: io.input_dtype,
        output_dtype: io.output_dtype,
        orig_in_ch,
        output_channels: io.output_channels,
        weights_height: conv.weights_height,
        weights_width: conv.weights_width,
        depthwise: conv.depthwise,
        is_deconv: conv.is_deconv,
        tight_rgb: is_tight_rgb_conv(io, conv),
        fp16_stem: is_fp16_single_channel_stem(io, conv),
        input_scale_bits: io.input_scale.to_bits(),
        input_zp: io.input_zp,
        input_signed: io.input_signed,
        output_scale_bits: io.output_scale.to_bits(),
        weights_scale_bits: conv.weights_scale.to_bits(),
        lut_x_max_bits: conv.lut_id.map(|lid| eng.lut(lid).x_max().to_bits()),
    }
}

/// Pre-packed resident weight (and optional bias/BN table) already placed in `[0 .. resident_size)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrepackedWeight {
    pub offset: u32,
    pub len: usize,
    pub dcomp: Option<DcompMeta>,
    /// Optional pre-packed bias/BN/scale table offset in `[0 .. resident_size)`.
    /// Reused only when `bias_key` matches the scheduled Conv's bias/BN identity.
    pub bias_offset: Option<u32>,
    /// Byte length of the pre-packed bias/BN/scale table at `bias_offset`.
    #[serde(default)]
    pub bias_len: usize,
    pub bn_offset: u32,
    /// Identity of the bias/BN configuration stored at `bias_offset`.
    #[serde(default)]
    pub bias_key: Option<ResidentBiasKey>,
}

/// Optional read-only pre-packed weight bank and shared uniform depthwise pool.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct PrepackedCoefs {
    /// Map from weight tensor name to its pre-packed resident entry.
    pub weights: HashMap<String, PrepackedWeight>,
    /// Optional `(base_offset, capacity_bytes)` of a pre-filled repeating `[127, 127, 0, 0]`
    /// buffer in the resident bank for constant-127 INT8 average-pool depthwise convolutions.
    pub uniform_pool: Option<(u32, usize)>,
}

pub struct PackCoefsPass {
    pub fp16_io: bool,
    pub prepacked: Option<PrepackedCoefs>,
}

impl PackCoefsPass {
    pub fn new(fp16_io: bool) -> Self {
        Self {
            fp16_io,
            prepacked: None,
        }
    }

    pub fn with_prepacked(fp16_io: bool, prepacked: PrepackedCoefs) -> Self {
        Self {
            fp16_io,
            prepacked: Some(prepacked),
        }
    }
}

fn bytes_to_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn write_bn_scale_record(
    io: &TensorIoMeta,
    conv: &mut ConvDesc,
    biases: &mut Option<Vec<u8>>,
    bn_ratio: f64,
) {
    let tb = coef_table_bytes(conv.depthwise, io.output_channels as usize);
    let sb = scale_table_bytes(io.output_channels as usize);
    let bn_off = align_up(tb + sb + 64, 64);
    conv.bn_offset = bn_off as u32;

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

fn write_lut_bn_record(
    io: &TensorIoMeta,
    conv: &mut ConvDesc,
    biases: &mut Option<Vec<u8>>,
    spec: &LutSpec,
) {
    let x_max = spec.x_max();
    let bn_ratio = (io.input_scale as f64) * (conv.weights_scale as f64) * (16384.0 / x_max);
    write_bn_scale_record(io, conv, biases, bn_ratio);
}

impl SchedulePass for PackCoefsPass {
    fn name(&self) -> &'static str {
        "PackCoefs"
    }

    fn run(
        &self,
        prog: &mut ScheduledProgram<'_>,
        _target: &TargetSpec,
        _: &mut ScheduleAnalysisManager,
    ) -> Result<()> {
        for (idx, op) in prog.ops.iter_mut().enumerate() {
            match &mut op.kind {
                ScheduledOpKind::Conv(conv) => {
                    let cna = prog.eng.nodes[idx]
                        .cna_core
                        .as_ref()
                        .context("Conv op missing EngineNode cna_core")?;
                    if conv.dynamic_weight.is_some() {
                        let oc = op.io.output_channels as usize;
                        if op.io.input_dtype == crate::ir::graph::DType::Fp16
                            && op.io.output_dtype == crate::ir::graph::DType::Fp16
                        {
                            op.packed.weights = None;
                            op.packed.biases = Some(pack_biases_f3_fp16(oc, false, &vec![0.0f32; oc]));
                            continue;
                        }
                        let zero_biases = vec![0i32; oc];
                        let coef_p = ConvCoefParams {
                            tight_rgb: is_tight_rgb_conv(&op.io, conv),
                            in_ch: op.io.input_channels as usize,
                            out_ch: oc,
                            kh: 1,
                            kw: 1,
                            depthwise: false,
                            fp16_io: false,
                            in_scale: op.io.input_scale,
                            in_zp: 0,
                            in_signed: true,
                            out_scale: op.io.output_scale,
                            wt_scale: conv.weights_scale,
                            wt_scales: &[],
                            wt_zp: 0,
                            wt_signed: true,
                            wt_ic_g: op.io.input_channels as usize,
                            weights_oihw: &[],
                            biases_i32: &zero_biases,
                        };
                        op.packed.weights = None;
                        op.packed.biases = Some(pack_biases_f3(&coef_p));
                        if let Some(lid) = conv.lut_id {
                            let spec = prog.eng.lut(lid);
                            write_lut_bn_record(&op.io, conv, &mut op.packed.biases, spec);
                        }
                        continue;
                    }
                    let w_t = &prog.graph.tensors[cna.weight_surface.0];
                    let resident_entry = self.prepacked.as_ref().and_then(|p| p.weights.get(&w_t.name));
                    if let Some(entry) = resident_entry {
                        if let Some(boff) = entry.bias_offset {
                            let bias_key =
                                build_resident_bias_key(prog.graph, prog.eng, &op.io, conv, cna);
                            if entry.bias_key.as_ref() == Some(&bias_key) {
                                op.packed.weights = Some(ParamBuf::Resident {
                                    offset: entry.offset,
                                    len: entry.len,
                                });
                                op.packed.weight_arena_off = entry.offset;
                                op.packed.dcomp = entry.dcomp;
                                op.packed.biases = None;
                                conv.bn_offset = entry.bn_offset;
                                let eff_len =
                                    entry.bias_len.max(conv_bias_table_bytes(&op.io, conv));
                                op.packed.resident_bias = Some((boff, eff_len));
                                op.packed.bias_arena_off = boff;
                                continue;
                            }
                        }
                    }
                    let b_t = &prog.graph.tensors[cna.bias_surface.0];
                    let w_raw = w_t
                        .const_data
                        .as_deref()
                        .context("Conv weight missing const_data")?;
                    let b_bytes = b_t
                        .const_data
                        .as_deref()
                        .context("Conv bias missing const_data")?;

                    // Native FP16 Conv / DWConv: weights and biases were converted to F32 by MixedPrecisionPass.
                    if op.io.input_dtype == crate::ir::graph::DType::Fp16
                        && op.io.output_dtype == crate::ir::graph::DType::Fp16
                        && w_t.dtype == crate::ir::graph::DType::Fp32
                    {
                        let raw_weights_f32: Vec<f32> = w_raw
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let weights_f32: Vec<f32> = if conv.is_deconv {
                            let (w_ic, w_oc, w_kh, w_kw) =
                                (w_t.shape[0], w_t.shape[1], w_t.shape[2], w_t.shape[3]);
                            let mut out = vec![0.0f32; w_oc * w_ic * w_kh * w_kw];
                            for ic in 0..w_ic {
                                for oc in 0..w_oc {
                                    for ky in 0..w_kh {
                                        for kx in 0..w_kw {
                                            let src = ((ic * w_oc + oc) * w_kh + ky) * w_kw + kx;
                                            let dst = ((oc * w_ic + ic) * w_kh + (w_kh - 1 - ky))
                                                * w_kw
                                                + (w_kw - 1 - kx);
                                            out[dst] = raw_weights_f32[src];
                                        }
                                    }
                                }
                            }
                            out
                        } else {
                            raw_weights_f32
                        };
                        let biases_f32: Vec<f32> = b_bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        if let Some(entry) = resident_entry {
                            op.packed.weights = Some(ParamBuf::Resident {
                                offset: entry.offset,
                                len: entry.len,
                            });
                            op.packed.weight_arena_off = entry.offset;
                            op.packed.dcomp = entry.dcomp;
                        } else {
                            op.packed.weights = Some(ParamBuf::Owned(pack_weights_f3_fp16(
                                op.io.input_channels as usize,
                                op.io.output_channels as usize,
                                conv.weights_height as usize,
                                conv.weights_width as usize,
                                conv.depthwise,
                                &weights_f32,
                            )));
                        }
                        let mut bm = pack_biases_f3_fp16(
                            op.io.output_channels as usize,
                            conv.depthwise,
                            &biases_f32,
                        );
                        if let Some(lid) = conv.lut_id {
                            let spec = prog.eng.lut(lid);
                            let x_max = spec.x_max();
                            let bn_off = align_up(bm.len(), 64);
                            conv.bn_offset = bn_off as u32;
                            let n_groups = (op.io.output_channels as usize).div_ceil(8).max(1);
                            let total_bn_bytes = n_groups * 64;
                            bm.resize(bn_off + total_bn_bytes, 0);
                            let sc_f16 = half::f16::from_f32(((16384.0 / x_max).min(65504.0)) as f32)
                                .to_bits()
                                .to_le_bytes();
                            for g in 0..n_groups {
                                let base = bn_off + g * 64;
                                for lane in 0..8 {
                                    bm[base + 0x20 + lane * 2..base + 0x20 + lane * 2 + 2]
                                        .copy_from_slice(&sc_f16);
                                }
                            }
                        }
                        op.packed.biases = Some(bm);
                        continue;
                    }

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

                    let orig_in_ch = if cna.in_view_override.is_some() {
                        op.io.input_channels as usize
                    } else {
                        prog.eng.surfaces[op.io.input_index].dims_nhwc[3] as usize
                    };
                    let coef_p = ConvCoefParams {
                        tight_rgb: is_tight_rgb_conv(&op.io, conv),
                        in_ch: orig_in_ch,
                        out_ch: op.io.output_channels as usize,
                        kh: conv.weights_height as usize,
                        kw: conv.weights_width as usize,
                        depthwise: conv.depthwise,
                        fp16_io: is_fp16_single_channel_stem(&op.io, conv),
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
                    let uniform_hit = if resident_entry.is_none() {
                        self.prepacked
                            .as_ref()
                            .and_then(|p| p.uniform_pool)
                            .filter(|&(_, cap)| weights_oihw.len() * 2 <= cap)
                            .and_then(|(base, _)| {
                                crate::backend::uniform::uniform_depthwise(&coef_p)
                                    .map(|bias| (base, weights_oihw.len() * 2, bias))
                            })
                    } else {
                        None
                    };
                    if let Some(entry) = resident_entry {
                        op.packed.weights = Some(ParamBuf::Resident {
                            offset: entry.offset,
                            len: entry.len,
                        });
                        op.packed.weight_arena_off = entry.offset;
                        op.packed.dcomp = entry.dcomp;
                        op.packed.biases = Some(pack_biases_f3(&coef_p));
                    } else if let Some((base, len, bias)) = uniform_hit {
                        op.packed.weights = Some(ParamBuf::Resident { offset: base, len });
                        op.packed.weight_arena_off = base;
                        op.packed.biases = Some(bias);
                    } else {
                        op.packed.weights = Some(ParamBuf::Owned(pack_weights_f3(&coef_p)));
                        op.packed.biases = Some(pack_biases_f3(&coef_p));
                    }
                    if let Some(lid) = conv.lut_id {
                        let spec = prog.eng.lut(lid);
                        write_lut_bn_record(&op.io, conv, &mut op.packed.biases, spec);
                    }
                }
                ScheduledOpKind::Concat(c) => {
                    if op.io.output_dtype == crate::ir::graph::DType::Fp16 {
                        op.packed.biases = None;
                        continue;
                    }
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
                ScheduledOpKind::SpatialConcat(sc) => {
                    if op.io.output_dtype == crate::ir::graph::DType::Fp16 {
                        op.packed.biases = None;
                        continue;
                    }
                    let need_req = sc.scales.iter().zip(sc.zps.iter()).any(|(&cs, &cz)| {
                        (cs - op.io.output_scale).abs() > 1e-6 || cz != op.io.output_zp
                    });
                    if need_req {
                        let mut bm = vec![0u8; sc.zps.len() * 64];
                        for (bk, &cz) in sc.zps.iter().enumerate() {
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
                    if op.io.input_dtype == crate::ir::graph::DType::Fp16 {
                        op.packed.biases = None;
                        if ew.input_b_is_const {
                            // Pack NCHW constant FP16 (or dequantized INT8) tensor into NC1HWC2 (C2=8).
                            let b_t = &prog.graph.tensors[ew.input_b_index];
                            let b_raw = b_t.const_data.as_deref();
                            let b_f32 = b_t.fp32_const.as_deref();
                            let sb = &prog.eng.surfaces[ew.input_b_index];
                            let (h, w, c) = (
                                sb.dims_nhwc[1] as usize,
                                sb.dims_nhwc[2] as usize,
                                sb.dims_nhwc[3] as usize,
                            );
                            let hw = h * w;
                            let c1 = c.div_ceil(8);
                            let mut nc1 = vec![0u8; c1 * hw * 16];
                            if c == 1 && ew.broadcast == crate::ir::engine::EwBroadcast::PerChannelByPixel {
                                for p in 0..hw {
                                    let f16_bytes = if b_t.dtype == crate::ir::graph::DType::Fp16 {
                                        let raw = b_raw.context("Constant FP16 Elementwise input_b missing const_data")?;
                                        [raw[p * 2], raw[p * 2 + 1]]
                                    } else if let Some(fp32) = b_f32.filter(|v| p < v.len()) {
                                        half::f16::from_f32(fp32[p]).to_bits().to_le_bytes()
                                    } else if b_t.dtype == crate::ir::graph::DType::Fp32 {
                                        let raw = b_raw.context("Constant FP32 Elementwise input_b missing const_data")?;
                                        let v = f32::from_le_bytes([
                                            raw[p * 4],
                                            raw[p * 4 + 1],
                                            raw[p * 4 + 2],
                                            raw[p * 4 + 3],
                                        ]);
                                        half::f16::from_f32(v).to_bits().to_le_bytes()
                                    } else {
                                        let raw = b_raw.context("Constant INT8 Elementwise input_b missing const_data")?;
                                        let v = ((raw[p] as i8 as i32) - ew.b_zp) as f32 * ew.b_scale;
                                        half::f16::from_f32(v).to_bits().to_le_bytes()
                                    };
                                    for lane in 0..8 {
                                        let off = p * 16 + lane * 2;
                                        nc1[off..off + 2].copy_from_slice(&f16_bytes);
                                    }
                                }
                            } else {
                                for ch in 0..c {
                                    let g = ch / 8;
                                    let lane = ch % 8;
                                    let dst_base = g * hw * 16;
                                    for p in 0..hw {
                                        let idx = ch * hw + p;
                                        let f16_bytes = if b_t.dtype == crate::ir::graph::DType::Fp16 {
                                            let raw = b_raw.context("Constant FP16 Elementwise input_b missing const_data")?;
                                            [raw[idx * 2], raw[idx * 2 + 1]]
                                        } else if let Some(fp32) = b_f32.filter(|v| idx < v.len()) {
                                            half::f16::from_f32(fp32[idx]).to_bits().to_le_bytes()
                                        } else if b_t.dtype == crate::ir::graph::DType::Fp32 {
                                            let raw = b_raw.context("Constant FP32 Elementwise input_b missing const_data")?;
                                            let v = f32::from_le_bytes([
                                                raw[idx * 4],
                                                raw[idx * 4 + 1],
                                                raw[idx * 4 + 2],
                                                raw[idx * 4 + 3],
                                            ]);
                                            half::f16::from_f32(v).to_bits().to_le_bytes()
                                        } else {
                                            let raw = b_raw.context("Constant INT8 Elementwise input_b missing const_data")?;
                                            let v = ((raw[idx] as i8 as i32) - ew.b_zp) as f32 * ew.b_scale;
                                            half::f16::from_f32(v).to_bits().to_le_bytes()
                                        };
                                        let off = dst_base + p * 16 + lane * 2;
                                        nc1[off..off + 2].copy_from_slice(&f16_bytes);
                                    }
                                }
                            }
                            op.packed.weights = Some(ParamBuf::Owned(nc1));
                        }
                        continue;
                    }
                    let mut bm = vec![0u8; 64];
                    let alu_a: i32 = -op.io.input_zp;
                    bm[0x00..0x04].copy_from_slice(&alu_a.to_le_bytes());
                    bm[0x10..0x14].copy_from_slice(&alu_a.to_le_bytes());
                    if ew.op == EwOpKind::Mul {
                        bm[0x20..0x22].copy_from_slice(&1u16.to_le_bytes());
                        bm[0x30..0x32].copy_from_slice(&0u16.to_le_bytes());
                    } else if op.io.input_scale > ew.b_scale {
                        // A has larger scale than B: keep A at 16384 (shift=0), scale B in EW (0x4084).
                        bm[0x20..0x22].copy_from_slice(&16384u16.to_le_bytes());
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

                    if ew.input_b_is_const {
                        // Pack NCHW constant INT8 tensor into NC1HWC2 (C2=16) in weights arena.
                        let b_t = &prog.graph.tensors[ew.input_b_index];
                        let b_raw = b_t
                            .const_data
                            .as_deref()
                            .context("Constant Elementwise input_b missing const_data")?;
                        let sb = &prog.eng.surfaces[ew.input_b_index];
                        let (h, w, c) = (
                            sb.dims_nhwc[1] as usize,
                            sb.dims_nhwc[2] as usize,
                            sb.dims_nhwc[3] as usize,
                        );
                        let hw = h * w;
                        let c1 = c.div_ceil(16);
                        let mut nc1 = vec![0u8; c1 * hw * 16];
                        if c == 1 && ew.broadcast == crate::ir::engine::EwBroadcast::PerChannelByPixel {
                            for p in 0..hw {
                                nc1[p * 16..p * 16 + 16].fill(b_raw[p]);
                            }
                        } else {
                            for ch in 0..c {
                                let g = ch / 16;
                                let lane = ch % 16;
                                let src_base = ch * hw;
                                let dst_base = g * hw * 16;
                                for p in 0..hw {
                                    nc1[dst_base + p * 16 + lane] = b_raw[src_base + p];
                                }
                            }
                        }
                        op.packed.weights = Some(ParamBuf::Owned(nc1));
                    }
                }
                ScheduledOpKind::I8ToFp16 => {
                    // NRDMA scalar BN offset: 2 x 16B entries carrying i32(-input_zp).
                    let mut bm = vec![0u8; 64];
                    let neg_zp = (-op.io.input_zp).to_le_bytes();
                    bm[0..4].copy_from_slice(&neg_zp);
                    bm[16..20].copy_from_slice(&neg_zp);
                    op.packed.biases = Some(bm);
                }
                ScheduledOpKind::Fp16ToI8 { quantize: true } => {
                    // +0: BRDMA scalar BS f16(1.0 / output_scale)
                    // +64: NRDMA scalar BN f32(output_zp) in 2 x 16B entries
                    let mut bm = vec![0u8; 128];
                    let inv_s = if op.io.output_scale.abs() > 1e-12 {
                        1.0f32 / op.io.output_scale
                    } else {
                        1.0f32
                    };
                    let inv_s_f16 = half::f16::from_f32(inv_s).to_bits().to_le_bytes();
                    bm[0..2].copy_from_slice(&inv_s_f16);
                    let zp_f32 = (op.io.output_zp as f32).to_le_bytes();
                    bm[64..68].copy_from_slice(&zp_f32);
                    bm[80..84].copy_from_slice(&zp_f32);
                    op.packed.biases = Some(bm);
                }
                _ => {}
            }
        }
        Ok(())
    }
}
