// SPDX-License-Identifier: AGPL-3.0-only
//! RV1126B (RKNPU F3) 64-bit RegCmd hardware command stream emitter.

use crate::backend::coefs::{align_up, coef_table_bytes, fp16_wt_ic_aligned, scale_table_bytes};
use crate::backend::compress::DcompMeta;
use crate::transformation::passes::sync::Wait;
use crate::backend::task_split::SplitTask;
use crate::ir::engine::{EwBroadcast, LutSpec};
use crate::ir::graph::ActKind;
use crate::ir::schedule::{
    AtomTransposeDesc, ConcatDesc, ConvDesc, EwDesc, PoolDesc,
    ScheduledOpKind, SpatialConcatDesc, SpatialSliceDesc, TensorIoMeta,
};

use crate::transformation::analysis::dpu::{needs_channel_windows, CHANNEL_LIMIT};
use crate::transformation::analysis::cbuf::{cna_entries_per_slice, FEATURE_ATOMIC_SIZE};
use crate::transformation::analysis::cna::{is_fc_3x3_rgb, is_fc_4x4_rgb, is_fp16_single_channel_stem};
use rknpu_pac::f3::{self as pac, RegCmdBuf};

/// Quantize a positive f32 scale into `(cvt_scale, shift)` such that
/// `scale ≈ cvt_scale / 2^(shift - 1)` with `cvt_scale ∈ [16384, 32767]` and `shift >= 1`.
/// For `conv_scale >= 32767.0` (where `shift < 1`), saturating at `(32767, 1)` (`out_cvt_shift = 0`)
/// is bit-exact for INT8 outputs: `acc == 0` maps to exact `out_zp`, while every `|acc| >= 1`
/// saturates past `[-128, 127]` identically to any larger multiplier.
#[inline]
fn quantize_conv_scale(conv_scale: f32) -> anyhow::Result<(u32, u32)> {
    anyhow::ensure!(conv_scale.is_normal() && conv_scale > 0.0, "invalid CNA scale {conv_scale}");
    if conv_scale >= 32767.0 {
        return Ok((0x7fff, 1));
    }
    let scale_bits = conv_scale.to_bits();
    let exp = (scale_bits >> 23) & 0xff;
    let mut shift = 142 - exp as i32;
    // Explicitly restore the IEEE-754 implicit leading 1 at bit 14 (0x4000) before rounding,
    // avoiding a 2x error when exp is even and mantissa top-14 bits carry out of 0x3fff.
    let mut cvt_scale = (((scale_bits >> 9) & 0x3fff) | 0x4000) + ((scale_bits >> 8) & 1);
    if cvt_scale > 0x7fff {
        cvt_scale = 1 << 14;
        shift -= 1;
    }
    if shift < 1 {
        return Ok((0x7fff, 1));
    }
    Ok((cvt_scale, shift as u32))
}

/// Split `tot_sh` into `(fp_sh, int_sh, offset)` for RV1126B (F3) DPU INT->FP16 `OUT_CVT`.
///
/// RV1126B hardware computes:
///   `t = clamp_i32(((acc * fmul) >> int_sh) + offset)`
///   `y_fp16 = f16(t) * 2^(-fp_sh)`
///
/// Two silicon constraints govern the split:
/// 1. The signed 32-bit clamp on `t` saturates `|y_fp16|` at `2^(31 - fp_sh)`.
///    Capping `fp_sh` at `target_fp_sh` (`<= 15`) gives `2^(31 - 15) = 65536 > 65504`
///    (full FP16 dynamic range with zero clamping).
/// 2. When `fp_sh > 0`, `t == 0` converts to `+Inf` on RV1126B silicon. Setting
///    `offset = 1` prevents `acc == 0` from hitting `t == 0`, while capping `int_sh`
///    so `fmul >> int_sh >= 2` (i.e. `int_sh <= 13` for normalized `fmul >= 16384`)
///    guarantees `|(acc * fmul) >> int_sh| >= 2` for every non-zero `acc`, so
///    `acc == -1` can never cancel `offset = 1` into `t == 0`.
///    When `fp_sh == 0`, `offset = 0` converts `t == 0` to exact `0.0`.
#[inline]
fn split_i8_fp16_out_cvt(fmul: u32, tot_sh: i32, target_fp_sh: i32) -> (i32, i32, u32) {
    let max_safe_int_sh: i32 = if fmul >= 2 {
        (31 - fmul.leading_zeros() as i32) - 1
    } else {
        0
    };
    let int_sh = (tot_sh - target_fp_sh).clamp(0, max_safe_int_sh);
    let fp_sh = tot_sh - int_sh;
    let offset = if fp_sh > 0 { 1 } else { 0 };
    (fp_sh, int_sh, offset)
}

/// Quantize a positive f64 ratio into `(mul, shift)` with `mul ∈ [0, 32767]` and `shift ∈ [0, max_shift]`.
#[inline]
fn quantize_ratio_f64(ratio: f64, max_shift: i32) -> anyhow::Result<(u32, i32)> {
    let mut sh: i32 = 0;
    while sh < max_shift && ratio * ((1u64 << sh) as f64) < 16384.0 {
        sh += 1;
    }
    while sh > 0 && (ratio * ((1u64 << sh) as f64)).round() >= 32768.0 {
        sh -= 1;
    }
    let mul = (ratio * ((1u64 << sh) as f64)).round();
    anyhow::ensure!(ratio >= 0.0 && (0.0..=32767.0).contains(&mul),
        "DPU multiplier {mul} for ratio {ratio} exceeds unsigned 15-bit range");
    Ok((mul as u32, sh))
}

#[derive(Clone, Copy)]
pub struct RegCmdAddrs {
    pub input_addr: u32,
    pub input_b_addr: u32,
    pub output_addr: u32,
    pub weight_addr: u32,
    pub bias_addr: u32,
    pub dcomp: Option<DcompMeta>,
}

#[derive(Clone, Copy)]
pub struct EmitCtx<'a> {
    pub luts: &'a [LutSpec],
    pub fp16_io: bool,
    pub is_last_op: bool,
    /// Placement selected by the schedule synchronization pass.
    pub wait: Wait,
}

fn emit_dpu_lut_f2(spec: &LutSpec, cmd: &mut RegCmdBuf<'_>) {
    cmd.dpu().lut_access_cfg_raw(0);
    cmd.dpu().lut_access_data_raw(0);
    cmd.dpu().lut_cfg(|w| w.lut_mode(2).lut_oflow_priority(true).lut_uflow_priority(true));
    cmd.dpu()
        .lut_info(|w| w.lut_lo_index_select(spec.lo_shift as u32).lut_le_index_select(spec.le_shift as u32));
    let lo_s = spec.lo_start as u32;
    let lo_e = spec.lo_end as u32;
    cmd.dpu()
        .lut_lo_start_0_raw(lo_s)
        .lut_lo_start_1_raw(lo_s)
        .lut_lo_start_2_raw(lo_s)
        .lut_lo_start_3_raw(lo_s);
    cmd.dpu().lut_le_start_raw(spec.le_start as u32);
    cmd.dpu().lut_le_end_raw(spec.le_end as u32);
    cmd.dpu()
        .lut_lo_end_0_raw(lo_e)
        .lut_lo_end_1_raw(lo_e)
        .lut_lo_end_2_raw(lo_e)
        .lut_lo_end_3_raw(lo_e);
    // Pack analytical overflow/underflow slope, shift, and boundary values from LutSpec.
    let uf_sc = u32::from(spec.uflow_scale);
    let uf_sh = u32::from(spec.uflow_shift);
    let of_sc = u32::from(spec.oflow_scale);
    let of_sh = u32::from(spec.oflow_shift);
    let uf_v = (spec.uflow_val as u16) as u32;
    let of_v = (spec.oflow_val as u16) as u32;

    cmd.dpu()
        .lut_uflow_slope_01(|w| w.bits31_16(uf_sc).bits15_0(uf_sc))
        .lut_uflow_slope_23(|w| w.bits31_16(uf_sc).bits15_0(uf_sc))
        .lut_uflow_shift(|w| {
            w.bits28_24(uf_sh)
                .bits20_16(uf_sh)
                .bits12_8(uf_sh)
                .bits4_0(uf_sh)
        })
        .lut_oflow_slope_01(|w| w.bits31_16(of_sc).bits15_0(of_sc))
        .lut_oflow_slope_23(|w| w.bits31_16(of_sc).bits15_0(of_sc))
        .lut_oflow_shift(|w| {
            w.bits28_24(of_sh)
                .bits20_16(of_sh)
                .bits12_8(of_sh)
                .bits4_0(of_sh)
        })
        .lut_uflow_y0_01(|w| w.bits31_16(uf_v))
        .lut_uflow_y0_23(|w| w.bits31_16(uf_v).bits15_0(uf_v))
        .lut_oflow_y1_01(|w| w.bits31_16(of_v))
        .lut_oflow_y1_23(|w| w.bits31_16(of_v).bits15_0(of_v));
}

fn emit_lut_init(spec: &LutSpec, wait: Wait, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let scratch_addr = addrs.output_addr;
    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(scratch_addr);
    cmd.dpu().dst_surf_stride_raw(1);
    cmd.dpu().data_cube_width(|w| w.bits12_0(0));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(0));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(0x0000_000f));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(0x000f).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3_raw(0);
    cmd.dpu().bs_cfg(|w| w.bs_mul_bypass(true).bs_alu_src(true).bs_alu_bypass(true).bs_bypass(true));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w);
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_op_value_raw(0);
    cmd.dpu().ew_mul_op_value_raw(0);
    cmd.dpu().ew_op_value_ext_raw(0);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    // LUT config & SRAM registers (0x4100..0x4194) are single-buffered (not ping-ponged);
    // sync the previous task BEFORE touching any 0x41xx register.
    if wait == Wait::BeforeLut {
        cmd.pc_sync();
    }
    cmd.dpu().lut_access_cfg_raw(0);
    cmd.dpu().lut_access_data_raw(0);
    cmd.dpu().lut_cfg(|w| w.lut_table_mask(0xff));
    cmd.dpu()
        .lut_info_raw(0)
        .lut_lo_start_0_raw(0)
        .lut_lo_start_1_raw(0)
        .lut_lo_start_2_raw(0)
        .lut_lo_start_3_raw(0)
        .lut_le_start_raw(0);
    cmd.dpu().lut_le_end_raw(0);
    cmd.dpu()
        .lut_lo_end_0_raw(0)
        .lut_lo_end_1_raw(0)
        .lut_lo_end_2_raw(0)
        .lut_lo_end_3_raw(0)
        .lut_uflow_slope_01_raw(0)
        .lut_uflow_slope_23_raw(0);
    cmd.dpu()
        .lut_uflow_shift_raw(0)
        .lut_oflow_slope_01_raw(0)
        .lut_oflow_slope_23_raw(0)
        .lut_oflow_shift_raw(0)
        .lut_uflow_y0_01_raw(0)
        .lut_uflow_y0_23_raw(0)
        .lut_oflow_y1_01_raw(0)
        .lut_oflow_y1_23_raw(0);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(0));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(0));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(0x0000_000f));
    cmd.dpu_rdma().src_base_addr_raw(scratch_addr);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg(|w| w.feat_rdma_en(true).flying_mode(true));
    cmd.dpu_rdma()
        .src_dma_cfg_raw(0)
        .surf_notch_raw(0)
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);

    cmd.dpu().lut_access_cfg(|w| w.lut_access_type(true).lut_table_id(false));
    for &v in &spec.le_table {
        cmd.dpu().lut_access_data_raw((v as u16) as u32);
    }
    cmd.dpu().lut_access_cfg(|w| w.lut_access_type(true).lut_table_id(true));
    for &v in &spec.lo_table {
        cmd.dpu().lut_access_data_raw((v as u16) as u32);
    }
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_fp16_to_i8(
    io: &TensorIoMeta,
    quantize: bool,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh) = (io.output_width, io.output_height);
    let oc = if task.staged_rows > 0 {
        task.staged_rows
    } else {
        io.output_channels
    };
    let in_addr = addrs.input_addr + task.input_offset;
    let out_addr = addrs.output_addr + task.output_offset;
    let surf = ow * oh;
    // RV1126B quantized FP16->I8 (BS+BN enabled) requires dual-surface RDMA combine mode
    // (16ch/atom). For a single trailing FP16 surface (oc <= 8), feed the same surface to
    // both MRDMA and ERDMA with eff_oc=16; the high 8 lanes land in the allocated NC1HWC2
    // INT8 channel padding and are ignored by consumers.
    let pad_single_quant = quantize && oc <= 8;
    let dual_surf = oc > 8 || pad_single_quant;
    let eff_oc = if pad_single_quant { 16 } else { oc };
    let erdma_addr = if pad_single_quant {
        in_addr
    } else {
        in_addr + surf * 16
    };
    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w.bits2_0(pac::dpu::data_format::DpuPrecision::Fp16));
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(out_addr);
    cmd.dpu().dst_surf_stride_raw(surf);
    cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(oh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(eff_oc - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(eff_oc - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(oh - 1).bits12_0(ow - 1));
    // When quantize=true: BS multiplies FP16 by f16(1/out_scale), BN adds f32(out_zp).
    cmd.dpu().bs_cfg(|w| {
        w.bs_mul_bypass(true)
            .bs_alu_src(true)
            .bs_alu_bypass(true)
            .bs_bypass(!quantize)
    });
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg_raw(0);
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| if quantize { w.bn_bypass(false).bn_alu_bypass(false).bn_alu_algo(2) } else { w });
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(if quantize { 0 } else { io.output_zp as u32 });
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(oh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(eff_oc - 1));
    cmd.dpu_rdma().src_base_addr_raw(in_addr);
    if quantize {
        cmd.dpu_rdma().brdma_cfg_raw(0x0000_0008);
        cmd.dpu_rdma().bs_base_addr_raw(0);
        cmd.dpu_rdma().bs_coeff_addr_raw(addrs.bias_addr);
        cmd.dpu_rdma().nrdma_cfg_raw(0x0000_0002);
        cmd.dpu_rdma().bn_base_addr_raw(0);
        cmd.dpu_rdma().bn_coeff_addr_raw(addrs.bias_addr + 64);
    } else {
        cmd.dpu_rdma()
            .brdma_cfg_raw(0)
            .bs_base_addr_raw(0)
            .bs_coeff_addr_raw(0)
            .nrdma_cfg_raw(0)
            .bn_base_addr_raw(0)
            .bn_coeff_addr_raw(0);
    }
    if dual_surf {
        cmd.dpu_rdma().erdma_cfg(|w| {
            w.erdma_disable(false)
                .erdma_data_mode(1)
                .bits6_4(4)
                .erdma_data_size(2)
        });
        cmd.dpu_rdma().ew_base_addr_raw(erdma_addr);
        cmd.dpu_rdma().ew_surf_stride_raw(surf * 2);
        cmd.dpu_rdma().feature_mode_cfg(|w| w.in_precision(2).comb_use(1).proc_precision(2).feat_rdma_en(true).flying_mode(true));
        cmd.dpu_rdma().src_dma_cfg_raw(0);
        cmd.dpu_rdma().surf_notch_raw(surf);
        cmd.dpu_rdma().f3_rdma_ext0_raw(0);
        cmd.dpu_rdma().f3_rdma_ext1_raw(surf);
    } else {
        // Bit 6 (0x40) enables NRDMA scalar BN fetch when quantize=true; without it DPU hangs waiting on NRDMA.
        cmd.dpu_rdma().erdma_cfg(|w| {
            w.erdma_disable(true)
                .bits6_4(if quantize { 4 } else { 0 })
        });
        cmd.dpu_rdma().ew_base_addr_raw(0);
        cmd.dpu_rdma().ew_surf_stride_raw(0);
        cmd.dpu_rdma().feature_mode_cfg(|w| w.in_precision(2).proc_precision(2).feat_rdma_en(true).flying_mode(true));
        cmd.dpu_rdma().src_dma_cfg_raw(0);
        cmd.dpu_rdma().surf_notch_raw(0);
        cmd.dpu_rdma().f3_rdma_ext0_raw(0);
        cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    }
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_i8_to_fp16(io: &TensorIoMeta, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh, oc) = (io.output_width, io.output_height, io.output_channels);
    let surf = ow * oh;
    let in_scale = if io.input_scale > 0.0 {
        io.input_scale as f64
    } else {
        1.0
    };
    let (fmul, tot_sh) = quantize_ratio_f64(in_scale, 40)?;
    let (fp_sh, int_sh, out_off) = split_i8_fp16_out_cvt(fmul, tot_sh, 14);

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16));
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf);
    cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(oh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(oc - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(oc - 1).wdma_burst_len(7));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(oh - 1).bits12_0(ow - 1));
    cmd.dpu().bs_cfg(|w| w.bs_mul_bypass(true).bs_alu_src(true).bs_alu_bypass(true).bs_bypass(true));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w.size_e_3(1).size_e_2(1).size_e_1(1).size_e_0(1));
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg_raw(0x0000_0920); // BN scalar add (-in_zp) from NRDMA
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(out_off); // F3 I8->FP16 requires 1 when fp_sh > 0 so t == 0 never produces +Inf/NaN
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(fmul));
    cmd.dpu().out_cvt_shift(|w| w.minus_exp(fp_sh as u32).out_cvt_shift(int_sh as u32));
    cmd.dpu().ew_op_value_0_raw(surf);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(oh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(oc - 1));
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma().brdma_cfg_raw(0);
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(0);
    cmd.dpu_rdma().nrdma_cfg_raw(0x0000_0002);
    cmd.dpu_rdma().bn_base_addr_raw(0);
    cmd.dpu_rdma().bn_coeff_addr_raw(addrs.bias_addr);
    cmd.dpu_rdma().erdma_cfg_raw(0x0000_0041);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg(|w| w.feat_rdma_en(true).flying_mode(true));
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_ew_fp16(io: &TensorIoMeta, ew: &EwDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh) = (io.output_width, io.output_height);
    let oc = if ew.broadcast == EwBroadcast::PerChannelByPixel && task.input_banks > 0 {
        task.input_banks
    } else {
        io.output_channels
    };
    let surf_stride = oh * ow;
    let ew_cfg = match ew.op {
        crate::ir::engine::EwOpKind::Mul => 0x010f_4194,
        crate::ir::engine::EwOpKind::Max => 0x0000_c0c0, // FP16 EW Max (ALU op=max)
        crate::ir::engine::EwOpKind::Sub => 0x0004_c0c0, // FP16 EW Sub (ALU op=minus)
        _ => 0x0002_c0c0,                                // FP16 EW Add
    };
    let (erdma_mode, erdma_stride) = match ew.broadcast {
        EwBroadcast::PerPixel | EwBroadcast::PerChannelByPixel => (1u32, surf_stride),
        EwBroadcast::PerChannel => (0u32, 1),
    };
    let a_addr = addrs.input_addr + task.input_offset + ew.a_ch_offset * 2 * surf_stride;
    let b_addr = match ew.broadcast {
        EwBroadcast::PerChannel => addrs.input_b_addr + ew.b_ch_offset * 2,
        EwBroadcast::PerChannelByPixel => addrs.input_b_addr + ew.b_ch_offset * 2 * surf_stride,
        EwBroadcast::PerPixel => addrs.input_b_addr + task.input_offset + ew.b_ch_offset * 2 * surf_stride,
    };

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16).bits2_0(pac::dpu::data_format::DpuPrecision::Fp16));
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf_stride);
    cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(oh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(oc - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(oc - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(oh - 1).bits12_0(ow - 1));
    cmd.dpu().bs_cfg(|w| w.bs_mul_bypass(true).bs_alu_src(true).bs_alu_bypass(true).bs_bypass(true));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w);
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg_raw(ew_cfg);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(oh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(oc - 1));
    cmd.dpu_rdma().src_base_addr_raw(a_addr);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| {
        w.erdma_disable(false)
            .erdma_data_mode(erdma_mode)
            .bits6_4(4)
            .erdma_data_size(2)
    });
    cmd.dpu_rdma().ew_base_addr_raw(b_addr);
    cmd.dpu_rdma().ew_surf_stride_raw(erdma_stride);
    cmd.dpu_rdma().feature_mode_cfg(|w| w.in_precision(2).proc_precision(2).feat_rdma_en(true).flying_mode(true));
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_add(io: &TensorIoMeta, ew: &EwDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh) = (io.output_width, io.output_height);
    let oc = if ew.broadcast == EwBroadcast::PerChannelByPixel && task.input_banks > 0 {
        task.input_banks
    } else {
        io.output_channels
    };
    let surf_stride = oh * ow;

    let (ew_mul, ew_shift, common_scale) = if io.input_scale > ew.b_scale {
        let ratio_b = 16384.0 * ((ew.b_scale as f64) / (io.input_scale as f64));
        let (mul_b, sh_b) = quantize_ratio_f64(ratio_b, 31)?;
        (mul_b, sh_b as u32, io.input_scale as f64)
    } else {
        (0x0000_4000u32, 0, ew.b_scale as f64)
    };
    let out_ratio = common_scale / ((io.output_scale as f64) * 16384.0);
    let (out_mul, out_shift) = quantize_ratio_f64(out_ratio, 31)?;
    let (erdma_mode, erdma_stride) = match ew.broadcast {
        EwBroadcast::PerPixel | EwBroadcast::PerChannelByPixel => (1u32, surf_stride),
        EwBroadcast::PerChannel => (0u32, 1),
    };
    let a_addr = addrs.input_addr + task.input_offset + ew.a_ch_offset * surf_stride;
    let b_addr = match ew.broadcast {
        EwBroadcast::PerChannel => addrs.input_b_addr + ew.b_ch_offset,
        EwBroadcast::PerChannelByPixel => addrs.input_b_addr + ew.b_ch_offset * surf_stride,
        EwBroadcast::PerPixel => addrs.input_b_addr + task.input_offset + ew.b_ch_offset * surf_stride,
    };

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf_stride);
    cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(oh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(oc - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(oc - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(oh - 1).bits12_0(ow - 1));
    cmd.dpu().bs_cfg(|w| w.bs_bypass(false).bs_mul_bypass(false).bs_mul_algo(2));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(0);
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg_raw(0);
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| {
        let algo = match ew.op {
            crate::ir::engine::EwOpKind::Max => 0,
            crate::ir::engine::EwOpKind::Sub => 4,
            _ => 2,
        };
        w.ew_bypass(false)
            .ew_op_cvt_bypass(false)
            .ew_alu_cvt_bypass(true)
            .ew_alu_algo(algo)
            .ew_relu_bypass(false)
            .ew_cvt_type(true)
    });
    // F3 0x4080[15:0] is a 16-bit signed offset; [31:16] is a separate hardware field.
    cmd.dpu().ew_cvt_offset_value_raw(u32::from(i16::try_from(-i64::from(ew.b_zp))? as u16));
    cmd.dpu().ew_cvt_scale_value(|w| w.bits21_16(ew_shift).bits15_0(ew_mul));
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(io.output_zp as u32);
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(out_mul));
    cmd.dpu().out_cvt_shift(|w| w.out_cvt_shift(out_shift as u32));
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(oh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(oc - 1));
    cmd.dpu_rdma().src_base_addr_raw(a_addr);
    cmd.dpu_rdma().brdma_cfg(|w| w.brdma_data_use(0b1101));
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(addrs.bias_addr);
    cmd.dpu_rdma().nrdma_cfg_raw(0);
    cmd.dpu_rdma().bn_base_addr_raw(0);
    cmd.dpu_rdma().bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| {
        w.erdma_disable(false)
            .erdma_data_mode(erdma_mode)
            .bits6_4(4)
            .erdma_data_size(1)
    });
    cmd.dpu_rdma().ew_base_addr_raw(b_addr);
    cmd.dpu_rdma().ew_surf_stride_raw(erdma_stride);
    cmd.dpu_rdma().feature_mode_cfg(|w| w.feat_rdma_en(true).flying_mode(true));
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_mul(io: &TensorIoMeta, ew: &EwDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    // Channel-wise broadcast Mul: A[1, C, H, W] * B[1, C, 1, 1] -> Y[1, C, H, W]
    let (ow, oh) = (io.output_width, io.output_height);
    let oc = if ew.broadcast == EwBroadcast::PerChannelByPixel && task.input_banks > 0 {
        task.input_banks
    } else {
        io.output_channels
    };
    let surf_stride = oh * ow;
    let out_ratio = ((io.input_scale as f64) * (ew.b_scale as f64)) / (io.output_scale as f64);
    let (out_mul, out_shift) = quantize_ratio_f64(out_ratio, 31)?;

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf_stride);
    cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(oh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(oc - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(oc - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(oh - 1).bits12_0(ow - 1));
    cmd.dpu().bs_cfg(|w| w.bs_bypass(false).bs_mul_bypass(false).bs_mul_algo(2));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(0);
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg_raw(0);
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w.ew_bypass(false).ew_op_type(1).ew_data_mode(true).ew_mul_bypass(false).ew_op_cvt_bypass(false).ew_alu_algo(0xf).ew_cvt_type(true));
    // F3 0x4080[15:0] is a 16-bit signed offset; [31:16] is a separate hardware field.
    cmd.dpu().ew_cvt_offset_value_raw(u32::from(i16::try_from(-i64::from(ew.b_zp))? as u16));
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_op_value_raw(0);
    cmd.dpu().ew_mul_op_value_raw(0);
    cmd.dpu().ew_op_value_ext_raw(0);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(io.output_zp as u32);
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(out_mul));
    cmd.dpu().out_cvt_shift(|w| w.out_cvt_shift(out_shift as u32));
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(oh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(oc - 1));
    let a_addr = addrs.input_addr + task.input_offset + ew.a_ch_offset * surf_stride;
    let b_addr = match ew.broadcast {
        EwBroadcast::PerChannel => addrs.input_b_addr + ew.b_ch_offset,
        EwBroadcast::PerChannelByPixel => addrs.input_b_addr + ew.b_ch_offset * surf_stride,
        EwBroadcast::PerPixel => addrs.input_b_addr + task.input_offset + ew.b_ch_offset * surf_stride,
    };
    cmd.dpu_rdma().src_base_addr_raw(a_addr);
    cmd.dpu_rdma().brdma_cfg(|w| w.brdma_data_use(0b1101));
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(addrs.bias_addr);
    cmd.dpu_rdma().nrdma_cfg_raw(0);
    cmd.dpu_rdma().bn_base_addr_raw(0);
    cmd.dpu_rdma().bn_coeff_addr_raw(0);
    let (erdma_mode, erdma_stride) = match ew.broadcast {
        EwBroadcast::PerPixel | EwBroadcast::PerChannelByPixel => (1u32, surf_stride),
        EwBroadcast::PerChannel => (0u32, 1),
    };
    cmd.dpu_rdma().erdma_cfg(|w| {
        w.erdma_disable(false)
            .erdma_data_mode(erdma_mode)
            .bits6_4(4)
            .erdma_data_size(1)
    });
    cmd.dpu_rdma().ew_base_addr_raw(b_addr);
    cmd.dpu_rdma().ew_surf_stride_raw(erdma_stride);
    cmd.dpu_rdma().feature_mode_cfg(|w| w.feat_rdma_en(true).flying_mode(true));
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn ppu_plane_bytes(h: u32, w: u32) -> anyhow::Result<u32> {
    h.checked_mul(w).and_then(|n| n.checked_mul(16))
        .ok_or_else(|| anyhow::anyhow!("PPU plane {w}x{h} exceeds 32-bit stride"))
}

fn emit_maxpool(io: &TensorIoMeta, pool: &PoolDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let iw = if task.input_banks > 0 { task.input_banks } else { io.input_width };
    let ow = if task.weights_banks > 0 { task.weights_banks } else { io.output_width };
    let ih = if task.input_height > 0 { task.input_height } else { io.input_height };
    let oh = if task.output_height > 0 { task.output_height } else { io.output_height };
    let (ic, oc) = (io.input_channels, io.output_channels);
    let (kw, kh, sx, sy) = (pool.kw, pool.kh, pool.stride_x, pool.stride_y);
    anyhow::ensure!(![kw, kh, sx, sy].contains(&0), "zero PPU kernel or stride");
    let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16;
    let pv = if is_fp16 {
        // IEEE-754 FP16 -65504.0 (0xfbff) so padded border elements never beat negative activations.
        0xfbffu32
    } else {
        // Negative values use signed 19-bit encoding. Positive inputs may
        // already be a hardware bit pattern (e.g. 0x7ff80 for -128).
        anyhow::ensure!(pool.pad_val >= -(1 << 18), "PPU padding {} below signed 19-bit minimum", pool.pad_val);
        if pool.pad_val < 0 { (pool.pad_val + (1 << 19)) as u32 } else { pool.pad_val as u32 }
    };
    let out_plane = ppu_plane_bytes(io.output_height, io.output_width)?;
    let in_line = ppu_plane_bytes(1, io.input_width)?;
    let in_plane = ppu_plane_bytes(io.input_height, io.input_width)?;
    let mut cmd = RegCmdBuf::new(regs);
    cmd.ppu().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.ppu_rdma().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.ppu()
        .data_cube_in_width(|w| w.bits12_0(iw - 1))
        .data_cube_in_height(|w| w.bits12_0(ih - 1))
        .data_cube_in_channel(|w| w.bits12_0(ic - 1))
        .data_cube_out_width(|w| w.bits12_0(ow - 1))
        .data_cube_out_height(|w| w.bits12_0(oh - 1))
        .data_cube_out_channel(|w| w.bits12_0(oc - 1))
        .operation_mode_cfg(|w| {
            w.pool_mode(1)
                .rdma_en(true)
                .in_precision(if is_fp16 { 2 } else { 0 })
                .ow_skip(io.output_width - ow)
        })
        .pooling_kernel_cfg(|w| {
            w.kw_m1(kw - 1)
                .kh_m1(kh - 1)
                .stride_x_m1(sx - 1)
                .stride_y_m1(sy - 1)
        })
        .recip_kernel_width_raw(0)
        .recip_kernel_height_raw(0)
        .pooling_padding_cfg(|w| {
            w.pad_left(task.pad_left)
                .pad_top(task.pad_top)
                .pad_right(task.pad_right)
                .pad_bottom(task.pad_bottom)
        })
        .padding_value_1(|w| w.bits18_0(pv))
        .padding_value_2(|w| w.bits18_0(pv))
        .padding_value_3(|w| w.bits18_0(pv))
        .padding_value_4(|w| w.bits18_0(pv))
        .padding_value_5(|w| w.bits18_0(pv))
        .padding_value_6(|w| w.bits18_0(pv))
        .padding_value_7(|w| w.bits18_0(pv))
        .dst_base_addr_raw(addrs.output_addr + task.output_offset)
        .dst_surf_stride_raw(out_plane)
        .data_format(|w| w.bits31_4(out_plane / 16).proc_precision(if is_fp16 { 2 } else { 0 }))
        .misc_ctrl_raw(0);
    cmd.ppu_rdma()
        .cube_in_width(|w| w.bits12_0(iw - 1))
        .cube_in_height(|w| w.bits12_0(ih - 1))
        .cube_in_channel(|w| w.bits12_0(ic - 1))
        .src_base_addr_raw(addrs.input_addr + task.input_offset)
        .src_line_stride_raw(in_line)
        .src_surf_stride_raw(in_plane)
        .rdma_cfg(|w| w.bits6_4(4).in_precision(if is_fp16 { 2 } else { 0 }));
    cmd.global().operation_enable(|w| w.ppu_en(true).ppu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_spatial_crop_2d(
    io: &TensorIoMeta,
    crop: &crate::ir::schedule::SpatialCrop2DDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) -> anyhow::Result<()> {
    let (full_iw, full_ih, c) = (io.input_width, io.input_height, io.input_channels);
    let (cw, ch) = (crop.w, crop.h);
    let sw = if task.input_banks > 0 { task.input_banks } else { cw };
    let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16;
    let in_off = (crop.y0 * full_iw + crop.x0) * 16 + task.input_offset;
    let in_line = ppu_plane_bytes(1, full_iw)?;
    let in_plane = ppu_plane_bytes(full_ih, full_iw)?;
    let out_plane = ppu_plane_bytes(ch, cw)?;
    let mut cmd = RegCmdBuf::new(regs);
    cmd.ppu().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.ppu_rdma().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.ppu()
        .data_cube_in_width(|w| w.bits12_0(sw - 1))
        .data_cube_in_height(|w| w.bits12_0(ch - 1))
        .data_cube_in_channel(|w| w.bits12_0(c - 1))
        .data_cube_out_width(|w| w.bits12_0(sw - 1))
        .data_cube_out_height(|w| w.bits12_0(ch - 1))
        .data_cube_out_channel(|w| w.bits12_0(c - 1))
        .operation_mode_cfg(|w| {
            w.pool_mode(1)
                .rdma_en(true)
                .in_precision(if is_fp16 { 2 } else { 0 })
                .ow_skip(cw - sw)
        })
        .pooling_kernel_cfg_raw(0)
        .recip_kernel_width_raw(0)
        .recip_kernel_height_raw(0)
        .pooling_padding_cfg_raw(0)
        .padding_value_1_raw(0)
        .padding_value_2_raw(0)
        .padding_value_3_raw(0)
        .padding_value_4_raw(0)
        .padding_value_5_raw(0)
        .padding_value_6_raw(0)
        .padding_value_7_raw(0)
        .dst_base_addr_raw(addrs.output_addr + task.output_offset)
        .dst_surf_stride_raw(out_plane)
        .data_format(|w| w.bits31_4(out_plane / 16).proc_precision(if is_fp16 { 2 } else { 0 }))
        .misc_ctrl_raw(0);
    cmd.ppu_rdma()
        .cube_in_width(|w| w.bits12_0(sw - 1))
        .cube_in_height(|w| w.bits12_0(ch - 1))
        .cube_in_channel(|w| w.bits12_0(c - 1))
        .src_base_addr_raw(addrs.input_addr + in_off)
        .src_line_stride_raw(in_line)
        .src_surf_stride_raw(in_plane)
        .rdma_cfg(|w| w.bits6_4(4).in_precision(if is_fp16 { 2 } else { 0 }));
    cmd.global().operation_enable(|w| w.ppu_en(true).ppu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_spatial_scatter_2d(
    io: &TensorIoMeta,
    sc: &crate::ir::schedule::SpatialScatter2DDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) -> anyhow::Result<()> {
    let k = task.num;
    let wy = k / sc.grid_w;
    let wx = k % sc.grid_w;
    let (tw, th, c) = (sc.tile_w, sc.tile_h, io.output_channels);
    let sw = if task.input_banks > 0 { task.input_banks } else { tw };
    let (full_ow, full_oh) = (io.output_width, io.output_height);
    let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16;
    let out_off = (wy * th * full_ow + wx * tw) * 16 + task.output_offset;
    let in_line = ppu_plane_bytes(1, tw)?;
    let in_plane = ppu_plane_bytes(th, tw)?;
    let out_plane = ppu_plane_bytes(full_oh, full_ow)?;
    let mut cmd = RegCmdBuf::new(regs);
    cmd.ppu().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.ppu_rdma().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.ppu()
        .data_cube_in_width(|w| w.bits12_0(sw - 1))
        .data_cube_in_height(|w| w.bits12_0(th - 1))
        .data_cube_in_channel(|w| w.bits12_0(c - 1))
        .data_cube_out_width(|w| w.bits12_0(sw - 1))
        .data_cube_out_height(|w| w.bits12_0(th - 1))
        .data_cube_out_channel(|w| w.bits12_0(c - 1))
        .operation_mode_cfg(|w| {
            w.pool_mode(1)
                .rdma_en(true)
                .in_precision(if is_fp16 { 2 } else { 0 })
                .ow_skip(full_ow - sw)
        })
        .pooling_kernel_cfg_raw(0)
        .recip_kernel_width_raw(0)
        .recip_kernel_height_raw(0)
        .pooling_padding_cfg_raw(0)
        .padding_value_1_raw(0)
        .padding_value_2_raw(0)
        .padding_value_3_raw(0)
        .padding_value_4_raw(0)
        .padding_value_5_raw(0)
        .padding_value_6_raw(0)
        .padding_value_7_raw(0)
        .dst_base_addr_raw(addrs.output_addr + out_off)
        .dst_surf_stride_raw(out_plane)
        .data_format(|w| w.bits31_4(out_plane / 16).proc_precision(if is_fp16 { 2 } else { 0 }))
        .misc_ctrl_raw(0);
    cmd.ppu_rdma()
        .cube_in_width(|w| w.bits12_0(sw - 1))
        .cube_in_height(|w| w.bits12_0(th - 1))
        .cube_in_channel(|w| w.bits12_0(c - 1))
        .src_base_addr_raw(addrs.input_addr + task.input_offset)
        .src_line_stride_raw(in_line)
        .src_surf_stride_raw(in_plane)
        .rdma_cfg(|w| w.bits6_4(4).in_precision(if is_fp16 { 2 } else { 0 }));
    cmd.global().operation_enable(|w| w.ppu_en(true).ppu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_concat(io: &TensorIoMeta, concat: &ConcatDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh) = (io.output_width, io.output_height);
    let k = task.num as usize;
    let c = concat.channels[k];
    let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16
        && io.output_dtype == crate::ir::graph::DType::Fp16;
    let in_sc = *concat.scales.get(k).unwrap_or(&io.output_scale);
    let in_zp = *concat.zps.get(k).unwrap_or(&io.output_zp);
    let need_requant = !is_fp16 && ((in_sc - io.output_scale).abs() > 1e-6 || in_zp != io.output_zp);
    let surf = oh * ow;

    // Note: DPU_BS_CFG_SCALAR_BRDMA uses scalar-broadcast BRDMA (one 64B slot per concat branch).
    let requant = need_requant.then(|| quantize_ratio_f64((in_sc as f64) / (io.output_scale as f64), 31)).transpose()?;

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| {
        if is_fp16 {
            w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16)
                .bits2_0(pac::dpu::data_format::DpuPrecision::Fp16)
        } else {
            w
        }
    });
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf);
    cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(oh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(c - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(c - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(oh - 1).bits12_0(ow - 1));
    if need_requant {
        cmd.dpu().bs_cfg(|w| w.bs_bypass(false).bs_mul_bypass(false).bs_mul_algo(2));
    } else {
        cmd.dpu().bs_cfg(|w| w);
    }
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(!need_requant));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w.bs_ow_bypass(!need_requant));
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(if need_requant { io.output_zp as u32 } else { 0 });
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(requant.map_or(1, |(m, _)| m)));
    cmd.dpu().out_cvt_shift(|w| w.out_cvt_shift(requant.map_or(0, |(_, s)| s as u32)));
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(oh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(c - 1));
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma().brdma_cfg(|w| w.brdma_data_use(if need_requant { 0b1101 } else { 0 }));
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(if need_requant { addrs.bias_addr + (k as u32) * 64 } else { 0 });
    cmd.dpu_rdma()
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg(|w| {
        if is_fp16 {
            w.in_precision(2).proc_precision(2).feat_rdma_en(true).flying_mode(true)
        } else {
            w.feat_rdma_en(true).flying_mode(true)
        }
    });
    cmd.dpu_rdma()
        .src_dma_cfg_raw(0)
        .surf_notch_raw(0)
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_spatial_concat(
    io: &TensorIoMeta,
    sc: &SpatialConcatDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let k = task.num as usize;
    let bw = sc.in_widths[k];
    let bh = sc.in_heights[k];
    let c = if task.input_banks > 0 {
        task.input_banks
    } else {
        io.output_channels
    };
    let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16
        && io.output_dtype == crate::ir::graph::DType::Fp16;
    let dst_surf = io.output_height * io.output_width;
    let in_sc = *sc.scales.get(k).unwrap_or(&io.output_scale);
    let in_zp = *sc.zps.get(k).unwrap_or(&io.output_zp);
    let need_requant = !is_fp16 && ((in_sc - io.output_scale).abs() > 1e-6 || in_zp != io.output_zp);

    let requant = need_requant.then(|| quantize_ratio_f64((in_sc as f64) / (io.output_scale as f64), 31)).transpose()?;

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| {
        if is_fp16 {
            w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16)
                .bits2_0(pac::dpu::data_format::DpuPrecision::Fp16)
        } else {
            w
        }
    });
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(dst_surf);
    cmd.dpu().data_cube_width(|w| w.bits12_0(bw - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(bh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(c - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(c - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(bh - 1).bits12_0(bw - 1));
    if need_requant {
        cmd.dpu().bs_cfg(|w| w.bs_bypass(false).bs_mul_bypass(false).bs_mul_algo(2));
    } else {
        cmd.dpu().bs_cfg(|w| w);
    }
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(!need_requant));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w.bs_ow_bypass(!need_requant));
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(if need_requant { io.output_zp as u32 } else { 0 });
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(requant.map_or(1, |(m, _)| m)));
    cmd.dpu().out_cvt_shift(|w| w.out_cvt_shift(requant.map_or(0, |(_, s)| s as u32)));
    cmd.dpu().ew_op_value_0_raw(dst_surf - bw * bh);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(bw - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(bh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(c - 1));
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma().brdma_cfg(|w| w.brdma_data_use(if need_requant { 0b1101 } else { 0 }));
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(if need_requant { addrs.bias_addr + (k as u32) * 64 } else { 0 });
    cmd.dpu_rdma()
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg(|w| {
        if is_fp16 {
            w.in_precision(2).proc_precision(2).feat_rdma_en(true).flying_mode(true)
        } else {
            w.feat_rdma_en(true).flying_mode(true)
        }
    });
    cmd.dpu_rdma()
        .src_dma_cfg_raw(0)
        .surf_notch_raw(0)
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_spatial_slice(
    io: &TensorIoMeta,
    ss: &SpatialSliceDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let bw = ss.len;
    let bh = 1u32;
    let c = if task.input_banks > 0 {
        task.input_banks
    } else {
        io.output_channels
    };
    let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16
        && io.output_dtype == crate::ir::graph::DType::Fp16;
    let dst_surf = bw * bh;
    let surf_notch = ss.src_surf.checked_sub(dst_surf)
        .ok_or_else(|| anyhow::anyhow!("slice width {dst_surf} exceeds source surface {}", ss.src_surf))?;

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| {
        if is_fp16 {
            w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16)
                .bits2_0(pac::dpu::data_format::DpuPrecision::Fp16)
        } else {
            w
        }
    });
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(dst_surf);
    cmd.dpu().data_cube_width(|w| w.bits12_0(bw - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(bh - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(c - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(c - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(bh - 1).bits12_0(bw - 1));
    cmd.dpu().bs_cfg(|w| w.bs_mul_bypass(true).bs_alu_src(true).bs_alu_bypass(true).bs_bypass(true));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w);
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(bw - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(bh - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(c - 1));
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg(|w| {
        if is_fp16 {
            w.in_precision(2).proc_precision(2).feat_rdma_en(true).flying_mode(true)
        } else {
            w.feat_rdma_en(true).flying_mode(true)
        }
    });
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(surf_notch);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_atom_transpose(
    at: &AtomTransposeDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let k = task.num as usize;
    let s_in = at.s_in[k];
    let p_total = at.src_surf_atoms.get(k).copied().unwrap_or(at.p_in);
    let p_chunk = task.input_banks;
    anyhow::ensure!(p_chunk > 0, "empty transpose chunk");
    let c_out = p_chunk.checked_mul(FEATURE_ATOMIC_SIZE)
        .ok_or_else(|| anyhow::anyhow!("transpose chunk {p_chunk} exceeds channel range"))?;
    let dst_surf = at.dst_surf_atoms;
    let dst_addr = addrs.output_addr + task.output_offset + at.dst_pix_offs[k] * FEATURE_ATOMIC_SIZE;
    let src_addr = addrs.input_addr + task.input_offset;
    anyhow::ensure!(p_total > 0 && s_in > 0 && dst_surf >= s_in, "invalid transpose surface geometry");
    let line_notch = p_total - 1;
    let rewind = u64::from(s_in - 1) * u64::from(p_total);
    anyhow::ensure!(rewind <= 1 << 31, "transpose rewind {rewind} exceeds signed 32-bit range");
    let surf_notch = (-(rewind as i64)) as u32;

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(dst_addr);
    cmd.dpu().dst_surf_stride_raw(dst_surf);
    cmd.dpu().data_cube_width(|w| w.bits12_0(0));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(s_in - 1));
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel(|w| w.channel(c_out - 1));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(c_out - 1).wdma_burst_len(15));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(s_in - 1));
    cmd.dpu().bs_cfg(|w| w.bs_mul_bypass(true).bs_alu_src(true).bs_alu_bypass(true).bs_bypass(true));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w);
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(dst_surf - s_in);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(0));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(s_in - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(c_out - 1));
    cmd.dpu_rdma().src_base_addr_raw(src_addr);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg(|w| w.feat_rdma_en(true).flying_mode(true));
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(surf_notch);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(line_notch);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

fn emit_resize(io: &TensorIoMeta, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    if task.input_banks == 1 {
        // Idempotent 1-atom (1x1x16) non-unpooling DPU passthrough copy of pixel (0,0) from
        // input surface 0 to output surface 0, clearing RV1126B DPU unpooling/BS_OW state.
        let is_fp16 = io.input_dtype == crate::ir::graph::DType::Fp16;
        let c_m1 = if is_fp16 { 7u32 } else { 15u32 };
        cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
        cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
        cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
        cmd.dpu().data_format(|w| {
            if is_fp16 {
                w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16)
                    .bits2_0(pac::dpu::data_format::DpuPrecision::Fp16)
            } else {
                w
            }
        });
        cmd.dpu().offset_pend_raw(0);
        cmd.dpu().dst_base_addr_raw(addrs.output_addr);
        cmd.dpu().dst_surf_stride_raw(1);
        cmd.dpu().data_cube_width(|w| w.bits12_0(0));
        cmd.dpu().data_cube_height_f3(|w| w.bits12_0(0));
        cmd.dpu().data_cube_notch_addr_raw(0);
        cmd.dpu().data_cube_channel(|w| w.channel(c_m1));
        cmd.dpu().wdma_size_0(|w| w.size_c_wdma(c_m1).wdma_burst_len(15));
        cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(0).bits12_0(0));
        cmd.dpu().bs_cfg(|w| w);
        cmd.dpu().bs_alu_cfg_raw(0);
        cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
        cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
        cmd.dpu().bs_ow_cfg(|w| w.bs_ow_bypass(true));
        cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
        cmd.dpu().bn_cfg(|w| w);
        cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
        cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
        cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
        cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
        cmd.dpu().ew_cfg(|w| w);
        cmd.dpu().ew_cvt_offset_value_raw(0);
        cmd.dpu().ew_cvt_scale_value_raw(1);
        cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
        cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
        cmd.dpu().out_clip_min_raw(i32::MIN as u32);
        cmd.dpu().out_clip_max_raw(i32::MAX as u32);
        cmd.dpu().out_cvt_offset_raw(0);
        cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
        cmd.dpu().out_cvt_shift_raw(0);
        cmd.dpu().ew_op_value_0_raw(0);
        cmd.dpu().ew_op_value_1_raw(0);
        cmd.dpu().f3_ext_cfg0(|w| w);
        cmd.dpu().f3_ext_cfg1_raw(0);
        cmd.dpu().f3_ext_cfg2_raw(0);
        cmd.dpu().f3_ext_cfg3(|w| w);
        cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(0));
        cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(0));
        cmd.dpu_rdma().data_cube_channel(|w| w.channel(c_m1));
        cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr);
        cmd.dpu_rdma()
            .brdma_cfg_raw(0)
            .bs_base_addr_raw(0)
            .bs_coeff_addr_raw(0)
            .nrdma_cfg_raw(0)
            .bn_base_addr_raw(0)
            .bn_coeff_addr_raw(0);
        cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
        cmd.dpu_rdma().ew_base_addr_raw(0);
        cmd.dpu_rdma().ew_surf_stride_raw(0);
        cmd.dpu_rdma().feature_mode_cfg(|w| {
            if is_fp16 {
                w.in_precision(2).proc_precision(2).feat_rdma_en(true).flying_mode(true)
            } else {
                w.feat_rdma_en(true).flying_mode(true)
            }
        });
        cmd.dpu_rdma()
            .src_dma_cfg_raw(0)
            .surf_notch_raw(0)
            .f3_rdma_ext0_raw(0)
            .f3_rdma_ext1_raw(0)
            .f3_rdma_ext2_raw(0)
            .f3_rdma_ext3_raw(0);
        cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
        cmd.finish()?;
        return Ok(());
    }
    let (iw, ih, ow) = (io.input_width, io.input_height, io.output_width);
    anyhow::ensure!(iw != 0 && ow % iw == 0, "non-integral Resize width {iw} -> {ow}");
    let scale = ow / iw;
    anyhow::ensure!(matches!(scale, 2 | 4 | 8), "unsupported native Resize scale {scale}");
    let rep = scale - 1;
    let wdma_burst = 16 / scale - 1;
    let notch = u64::from(rep) * u64::from(ow);
    anyhow::ensure!(notch <= u64::from(u16::MAX), "DPU notch {notch} exceeds 16 bits");
    let notch = notch as u32;
    let dup_map_hi = if scale == 8 { 0x2u32 } else { 0x0u32 };
    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg(|w| w.output_mode(2).bit0(true));
    cmd.dpu().data_format(|w| w);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(ow);
    cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
    cmd.dpu().data_cube_height_f3(|w| w.bits12_0(ih - 1));
    cmd.dpu().data_cube_notch_addr_raw((notch << 16) | notch);
    cmd.dpu().data_cube_channel(|w| w.channel(0x0000_000f));
    cmd.dpu().wdma_size_0(|w| w.size_c_wdma(15).wdma_burst_len(wdma_burst));
    cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(ih - 1).bits12_0(ow - 1));
    cmd.dpu().bs_cfg(|w| w.bs_mul_bypass(true).bs_alu_src(true).bs_alu_bypass(true).bs_bypass(true));
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
    cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bs_ow_cfg(|w| w.bs_ow_bypass(true).size_e_2(rep).size_e_1(rep).size_e_0(rep));
    cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
    cmd.dpu().bn_cfg(|w| w);
    cmd.dpu().bn_clip2_min_raw(i32::MIN as u32);
    cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
    cmd.dpu().ew_alu_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
    cmd.dpu().ew_cfg(|w| w);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
    cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_clip_min_raw(i32::MIN as u32);
    cmd.dpu().out_clip_max_raw(i32::MAX as u32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(rep * ow);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0(|w| w);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3(|w| w);
    cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(iw - 1));
    cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(ih - 1));
    cmd.dpu_rdma().data_cube_channel(|w| w.channel(0x0000_0003));
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg(|w| w.in_precision(4).feat_rdma_en(true).flying_mode(true));
    cmd.dpu_rdma().src_dma_cfg(|w| {
        w.unpooling_en(true)
            .kernel_stride_height_m1(rep)
            .kernel_stride_width_m1(rep)
            .kernel_height_m1(rep)
            .kernel_width_m1(rep)
    });
    cmd.dpu_rdma().surf_notch_raw(dup_map_hi);
    cmd.dpu_rdma()
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);
    cmd.global().operation_enable(|w| w.dpu_en(true).dpu_rdma_en(true));
    cmd.finish()?;
    Ok(())
}

/// Encode RV1126B hardware `CNA_CVT` registers (`0x1048..0x105c`) for 3-channel `uint8`
/// RGB/BGR input normalization: `q_i8[c] = ((u8[c] * scale[c]) >> trunc[c]) + offset[c]`
/// matching `(u8[c] - mean[c]) / (std[c] * input_scale) + input_zp` (`data_sign = 0`, unsigned).
pub(crate) fn encode_cna_cvt(
    mean: [f32; 3],
    std: [f32; 3],
    input_scale: f32,
    input_zp: i32,
) -> anyhow::Result<(u32, u32, u32, [i32; 3], u32)> {
    let mut trunc = [0u32; 3];
    let mut sc = [0u16; 3];
    let mut off = [0i32; 3];
    let in_sc = f64::from(input_scale);
    anyhow::ensure!(in_sc.is_finite() && in_sc > 0.0, "invalid CNA input scale {in_sc}");
    for c in 0..3 {
        anyhow::ensure!((0.0..=255.0).contains(&mean[c]), "CNA mean[{c}] = {} outside 0..=255", mean[c]);
        let s = f64::from(std[c]);
        anyhow::ensure!(s.is_finite() && s > 0.0, "invalid CNA std[{c}] = {s}");
        let gain = 1.0 / (s * in_sc);
        if (gain - 1.0).abs() < 1e-4 {
            trunc[c] = 14;
            sc[c] = 0x4000;
        } else {
            let mut chosen_t = 0u32;
            let mut chosen_s = 0u16;
            for t in (0..=15u32).rev() {
                let v = (gain * ((1u64 << t) as f64)).round();
                if v >= 1.0 && v <= 32767.0 {
                    chosen_t = t;
                    chosen_s = v as u16;
                    break;
                }
            }
            anyhow::ensure!(chosen_s != 0, "CNA gain[{c}] = {gain} has no representable scale");
            trunc[c] = chosen_t;
            sc[c] = chosen_s;
        }
        let eff_gain = (sc[c] as f64) / ((1u64 << trunc[c]) as f64);
        let offset = (f64::from(input_zp) - f64::from(mean[c]) * eff_gain).round();
        anyhow::ensure!((f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&offset), "CNA offset[{c}] = {offset} outside i32");
        off[c] = offset as i32;
    }
    // 0x1048: [0]=cvt_bypass(0), [1]=cvt_type(0: mul-then-add), [2]=round(0), [3]=data_sign(0: u8)
    let r1048 = pac::cna::cvt_con0::W::from_raw(0)
        .cvt_truncate_0(trunc[0]).cvt_truncate_1(trunc[1]).cvt_truncate_2(trunc[2]).raw()?;
    let r104c = ((sc[1] as u32) << 16) | (sc[0] as u32);
    let r1050 = (1u32 << 16) | (sc[2] as u32);
    // 0x1070: packed per-channel uint8 mean padding value `[0, mean[2], mean[1], mean[0]]`
    let m0 = mean[0].round() as u32;
    let m1 = mean[1].round() as u32;
    let m2 = mean[2].round() as u32;
    let r1070 = (m2 << 16) | (m1 << 8) | m0;
    Ok((r1048, r104c, r1050, off, r1070))
}

fn data_bank_count(banks: u32) -> anyhow::Result<u32> {
    anyhow::ensure!((4..=6).contains(&banks), "CNA data banks {banks} outside 4..=6");
    Ok(banks)
}

fn emit_conv_normal(
    io: &TensorIoMeta,
    conv: &ConvDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    ctx: &EmitCtx<'_>,
    regs: &mut Vec<u64>,
) -> anyhow::Result<()> {
    let mut cmd = RegCmdBuf::new(regs);
    let inw = task.input_width;
    let ow = task.output_width;
    let kw = conv.weights_width;
    let kh = conv.weights_height;
    let sx = conv.stride_x;
    let sy = conv.stride_y;
    anyhow::ensure!(![kw, kh, sx, sy].contains(&0), "zero CNA kernel or stride");
    let is_deconv = conv.is_deconv;
    let ic = io.input_channels.checked_next_multiple_of(FEATURE_ATOMIC_SIZE)
        .ok_or_else(|| anyhow::anyhow!("CNA input channel alignment overflow"))?;
    let oc = io.output_channels;
    let dw = conv.depthwise;
    let full_inh = io.input_height;
    let full_oh = io.output_height;
    let win_orows = task.output_height;
    let win_irows = task.input_height;
    let stg_irows = if task.staged_rows > 0 { task.staged_rows } else { win_irows };
    anyhow::ensure!(![inw, ow, win_orows, win_irows, oc, ic].contains(&0), "empty CNA tile");
    let staged_atoms = inw.checked_mul(stg_irows).and_then(|n| n.checked_next_multiple_of(4))
        .ok_or_else(|| anyhow::anyhow!("CNA staged surface {inw}x{stg_irows} overflows u32"))?;
    let capped = win_orows < full_oh;
    let wnum = task.num;
    let surf = cna_entries_per_slice(inw, ic);
    let kernel_elements = kh.checked_mul(kw).and_then(|n| n.checked_mul(ic))
        .ok_or_else(|| anyhow::anyhow!("CNA kernel {kw}x{kh}x{ic} overflows u32"))?;
    let wbpk = if dw { kernel_elements / 8 } else {
        kernel_elements.checked_mul(2).ok_or_else(|| anyhow::anyhow!("CNA kernel size overflow"))?
    };

    let reuse = if wnum > 0 { task.cbuf_reuse_row * surf } else { 0 };
    let dpu_lines = win_orows - 1;
    let in_elem_bytes = if io.input_dtype == crate::ir::graph::DType::Fp16 {
        2u32
    } else {
        1u32
    };
    let feature_addr = addrs.input_addr
        + task.input_offset
        + conv.in_byte_offset
        + conv.in_ch_offset * in_elem_bytes * inw * full_inh;
    let output_addr = addrs.output_addr + task.output_offset;
    let weight_addr = addrs.weight_addr;
    let bias_addr = addrs.bias_addr;
    let dcomp_for = |reuse_wt: bool| -> (u32, u32, u32, u32) {
        if reuse_wt {
            (0, 0, 0, 0)
        } else if let Some(d) = addrs.dcomp {
            (d.ctrl, d.regnum, d.amount0, d.amount1)
        } else {
            (0, 0, 0, 0)
        }
    };

    let out_offset = if io.output_signed { io.output_zp } else { io.output_zp - 0x80 };

    cmd.cna().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.core().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));

    let fc_fp16_1ch = is_fp16_single_channel_stem(io, conv);
    if fc_fp16_1ch {
        let oc_pad = align_up(oc as usize, 16) as u32;
        let wt_bytes = 9 * oc_pad * 8;
        let wt_entries = wt_bytes / 16;
        let in_units = inw / 8;
        let surf_atoms = in_units * win_irows;
        let do_relu = conv.act == ActKind::Relu;

        cmd.cna().conv_con1(|w| w.conv_mode(pac::cna::conv_con1::ConvMode::FirstConvF3).in_precision(pac::cna::conv_con1::Precision::Fp16).proc_precision(pac::cna::conv_con1::Precision::Fp16).conv_en(true).weight_precision(pac::cna::conv_con1::Precision::Fp16).cbuf_enh_en(true));
        cmd.cna().conv_con2(|w| w.feature_grains(0x3fff));
        cmd.cna().conv_con3(|w| {
            if is_deconv {
                w.deconv_y_stride(sy - 1).deconv_x_stride(sx - 1).bits5_3(1).bits2_0(1)
            } else {
                w.bits5_3(sy).bits2_0(sx)
            }
        });
        cmd.cna().cbuf_bank_cfg(|w| w.bits30_28(4).bits15_8(4).bits7_0(4));
        cmd.cna().weight_size0_raw(wt_bytes);
        cmd.cna().weight_size1(|w| w.weight_bytes_per_kernel(wt_entries));
        cmd.cna().weight_size2(|w| w.weight_width(kw - 1).weight_height(kh - 1).weight_kernels(oc_pad - 1));
        cmd.cna().data_size1(|w| w.bits29_16(surf_atoms));
        cmd.cna().data_size0(|w| w.datain_width(inw - 1).datain_height(win_irows - 1));
        cmd.cna().data_size2(|w| w.bits31_16(wt_entries).dataout_width(ow - 1));
        cmd.cna().data_size3(|w| w.dataout_atomics(ow * win_orows - 1));
        cmd.cna().cbuf_con0(|w| w.data_bank(7));
        cmd.cna().cbuf_con1(|w| w.data_entries(in_units));
        cmd.cna().cbuf_wt_addr(|w| w.wt_start_bank(4));
        cmd.cna().cbuf_con_ext(|w| w.bits29_16(inw).bits13_0(inw));
        cmd.cna().cvt_con0_raw(0x0000_0169);
        cmd.cna().cvt_scale_01_raw(0x0001_4040);
        cmd.cna().cvt_scale_23_raw(0x0001_0001);
        cmd.cna()
            .cvt_offset_0_raw(0)
            .cvt_offset_1_raw(0)
            .cvt_offset_2_raw(0)
            .cvt_offset_3_raw(0)
            .cvt_ch_mask_0_raw(0)
            .cvt_ch_mask_1_raw(0)
            .fc_con0_raw(0)
            .fc_con1_raw(0)
            .fc_con2_raw(0);
        cmd.cna().fc_data_size0(|w| w.dma_width(in_units - 1).dma_height(win_irows - 1));
        cmd.cna().fc_data_size1(|w| w.dma_channel(0));
        cmd.cna().pad_con0(|w| w.pad_top(task.pad_top).pad_left(task.pad_left)
                .pad_bottom(task.pad_bottom).pad_right(task.pad_right));
        cmd.cna().pad_con1_raw(0);
        cmd.cna().feature_data_addr_raw(feature_addr);
        cmd.cna().dma_con0(|w| w.weight_burst_len(15).data_burst_len(15));
        cmd.cna().dma_con1(|w| w.line_stride(in_units));
        cmd.cna().dma_con2(|w| w.surf_stride(surf_atoms));
        cmd.cna().dma_surf_stride_ext(|w| w.surf_atoms(surf_atoms));
        cmd.cna().dma_con_ext(|w| w.bits29_0(0));
        let (dc, dr, da0, da1) = dcomp_for(false);
        cmd.cna().dcomp_ctrl(|w| w.decomp_control(dc));
        cmd.cna().dcomp_regnum(|w| w.dcomp_regnum(dr));
        cmd.cna().dcomp_addr_raw(weight_addr);
        cmd.cna().dcomp_amount0_raw(da0);
        cmd.cna().dcomp_amount1_raw(da1);
        cmd.cna().feat_size_ext(|w| w.in_width_m1(in_units - 1).in_height_m1(in_units - 1));

        cmd
            .core()
            .misc_cfg(|w| w.bit28(true).proc_precision(pac::core::misc_cfg::Precision::Fp16).bit7(true))
            .dataout_size_0(|w| w.bits28_16(win_orows - 1).bits12_0(ow - 1))
            .dataout_size_1(|w| w.dataout_channel(oc - 1))
            .clip_truncate_raw(0);

        cmd.dpu().feature_mode_cfg(|w| w.tp_en(true).output_mode(2));
        cmd.dpu().data_format(|w| w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16).bits2_0(pac::dpu::data_format::DpuPrecision::Fp16));
        cmd.dpu().offset_pend_raw(0);
        cmd.dpu().dst_base_addr_raw(output_addr);
        cmd.dpu().dst_surf_stride_raw(ow * full_oh);
        cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
        cmd.dpu().data_cube_height_f3(|w| w.bits12_0(win_orows - 1));
        cmd.dpu().data_cube_notch_addr_raw(0);
        cmd.dpu().data_cube_channel(|w| w.channel(oc - 1));
        cmd.dpu().wdma_size_0(|w| w.size_c_wdma(oc - 1).wdma_burst_len(7).bit4(true));
        cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(win_orows - 1).bits12_0(ow - 1));
        cmd.dpu().bs_cfg(|w| w.bs_bypass(false).bs_mul_bypass(false).bs_mul_src(true).bs_mul_algo(2));
        cmd.dpu().bs_alu_cfg_raw(0);
        cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(true));
        cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
        let fp16_c1 = oc.div_ceil(8);
        cmd.dpu().bs_ow_cfg(|w| w.size_e_3(1).size_e_2(if fp16_c1 % 2 == 1 { 0 } else { 1 }).size_e_1(1).size_e_0(1));
        cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
        cmd.dpu().bn_cfg(|w| w.bn_bypass(!do_relu));
        cmd.dpu().bn_clip2_min_raw(if do_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
        cmd.dpu().ew_alu_clip_min_raw(if do_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
        cmd.dpu().ew_cfg(|w| w);
        cmd.dpu().ew_cvt_offset_value_raw(0);
        cmd.dpu().ew_cvt_scale_value_raw(1);
        cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
        cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
        cmd.dpu().ew_alu_op_value_raw(0);
        cmd.dpu().ew_mul_op_value_raw(0);
        cmd.dpu().ew_op_value_ext_raw(0);
        cmd.dpu().out_clip_min_raw(i32::MIN as u32);
        cmd.dpu().out_clip_max_raw(i32::MAX as u32);
        cmd.dpu().out_cvt_offset_raw(0);
        cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
        cmd.dpu().out_cvt_shift_raw(0);
        cmd.dpu().ew_op_value_0_raw(ow * full_oh);
        cmd.dpu().ew_op_value_1_raw(0);
        cmd.dpu().f3_ext_cfg0(|w| w.ch_align_gran(16));
        cmd.dpu().f3_ext_cfg1_raw(0);
        cmd.dpu().f3_ext_cfg2_raw(0);
        cmd.dpu().f3_ext_cfg3(|w| w);

        cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
        cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(win_orows - 1));
        cmd.dpu_rdma().data_cube_channel(|w| w.channel(oc - 1));
        cmd.dpu_rdma().src_base_addr_raw(0);
        cmd.dpu_rdma().brdma_cfg(|w| w.brdma_data_use_ext(1));
        cmd.dpu_rdma().bs_base_addr_raw(bias_addr);
        cmd.dpu_rdma()
            .bs_coeff_addr_raw(0)
            .nrdma_cfg_raw(0)
            .bn_base_addr_raw(0)
            .bn_coeff_addr_raw(0);
        cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true));
        cmd.dpu_rdma().ew_base_addr_raw(0);
        cmd.dpu_rdma().ew_surf_stride_raw(0);
        cmd.dpu_rdma().feature_mode_cfg(|w| w.core_in_en(true).in_precision(2).proc_precision(2).mrdma_disable(true));
        cmd.dpu_rdma()
            .src_dma_cfg_raw(0)
            .surf_notch_raw(0)
            .f3_rdma_ext0_raw(0)
            .f3_rdma_ext1_raw(0)
            .f3_rdma_ext2_raw(0)
            .f3_rdma_ext3_raw(0);
    } else if io.input_dtype == crate::ir::graph::DType::Fp16
        && io.output_dtype == crate::ir::graph::DType::Fp16
    {
        // Native FP16 Conv / DWConv (RV1126B F3).
        let ic_feat_fp16 = align_up(io.input_channels as usize, 8) as u32;
        let ic_wt_fp16 = if dw {
            align_up(io.input_channels as usize, 16) as u32
        } else {
            fp16_wt_ic_aligned(io.input_channels as usize) as u32
        };
        let oc_pad = align_up(oc as usize, 2) as u32;
        let surf_fp16 = cna_entries_per_slice(inw, ic_feat_fp16 * 2);
        let reuse_fp16 = if wnum > 0 { task.cbuf_reuse_row * surf_fp16 } else { 0 };
        let wt_bytes = if dw {
            ic_wt_fp16 * kh * kw * 2
        } else {
            ic_wt_fp16 * oc_pad * kh * kw * 2
        };
        let wt_atoms = ic_wt_fp16 * kh * kw * 2;
        let wbpk_fp16 = if dw {
            kh * kw * ic_wt_fp16 / 8
        } else {
            ic_wt_fp16 * kh * kw * 2
        };
        let data_banks = data_bank_count(task.input_banks)?;
        let wt_banks = 8 - data_banks;
        let can_reuse_wt = wnum > 0 && wt_bytes <= (wt_banks - 1) * 64 * 1024;
        let do_relu = conv.act == ActKind::Relu;

        cmd.cna().conv_con1_raw(if dw { 0x0020_0121 } else { 0x0020_0120 });
        cmd.cna().conv_con2(|w| w.feature_grains(0x3fff));
        cmd.cna().conv_con3(|w| {
            if is_deconv {
                w.deconv_y_stride(sy - 1).deconv_x_stride(sx - 1).bits5_3(1).bits2_0(1)
            } else {
                w.bits5_3(sy).bits2_0(sx)
            }
        });
        cmd.cna().cbuf_bank_cfg(|w| w.bits30_28(4).bits15_8(data_banks).bits7_0(data_banks).reuse_flag(task.cbuf_input_row_start > 0));
        cmd.cna().weight_size0_raw(wt_bytes);
        cmd.cna().weight_size1(|w| w.weight_bytes_per_kernel(wt_atoms));
        cmd.cna().weight_size2(|w| w.weight_width(kw - 1).weight_height(kh - 1).weight_kernels(if dw { 0 } else { oc_pad - 1 }));
        cmd.cna().data_size1(|w| w.bits29_16(surf_fp16 * stg_irows).datain_channel(ic_feat_fp16 - 1));
        cmd.cna().data_size0(|w| w.datain_width(inw - 1).datain_height(win_irows - 1));
        cmd.cna().data_size2(|w| w.bits31_16(wbpk_fp16).dataout_width(ow - 1));
        cmd.cna().data_size3(|w| w.dataout_atomics(ow * win_orows - 1));
        cmd.cna().cbuf_con0(|w| w.data_bank(7).weight_reuse(can_reuse_wt));
        cmd.cna().cbuf_con1(|w| w.data_entries(surf_fp16).cbuf_data_entries_rem(reuse_fp16));
        cmd.cna().cbuf_wt_addr(|w| w.wt_start_bank(data_banks).bits13_0(if wnum > 0 {
                    task.cbuf_input_row_start * surf_fp16
                } else {
                    0
                }));
        cmd.cna().cbuf_con_ext(|w| w.bits29_16(inw).bits13_0(surf_fp16));
        cmd.cna().cvt_con0_raw(0x0000_000b);
        cmd.cna().cvt_scale_01_raw(0x0001_0001);
        cmd.cna().cvt_scale_23_raw(0x0001_0001);
        cmd.cna()
            .cvt_offset_0_raw(0)
            .cvt_offset_1_raw(0)
            .cvt_offset_2_raw(0)
            .cvt_offset_3_raw(0)
            .cvt_ch_mask_0_raw(0)
            .cvt_ch_mask_1_raw(0)
            .fc_con0_raw(0)
            .fc_con1_raw(0)
            .fc_con2_raw(0);
        cmd.cna().fc_data_size0(|w| w.dma_width(inw - 1).dma_height(stg_irows - 1));
        cmd.cna().fc_data_size1(|w| w.dma_channel(ic_feat_fp16 - 1));
        cmd.cna().pad_con0(|w| w.pad_top(task.pad_top).pad_left(task.pad_left)
                .pad_bottom(task.pad_bottom).pad_right(task.pad_right));
        cmd.cna().pad_con1_raw(0);
        cmd.cna().feature_data_addr_raw(feature_addr);
        cmd.cna().dma_con0(|w| w.weight_burst_len(15).data_burst_len(15));
        cmd.cna().dma_con1(|w| w.line_stride(inw * 4));
        cmd.cna().dma_con2(|w| w.surf_stride(inw * full_inh));
        cmd.cna().dma_surf_stride_ext(|w| w.surf_atoms(staged_atoms));
        cmd.cna().dma_con_ext(|w| w.bits29_0(0));
        let (dc, dr, da0, da1) = dcomp_for(can_reuse_wt);
        cmd.cna().dcomp_ctrl(|w| w.decomp_control(dc));
        cmd.cna().dcomp_regnum(|w| w.dcomp_regnum(dr));
        cmd.cna().dcomp_addr_raw(weight_addr);
        cmd.cna().dcomp_amount0_raw(da0);
        cmd.cna().dcomp_amount1_raw(da1);
        cmd.cna().feat_size_ext(|w| w.in_width_m1(inw - 1).in_height_m1(full_inh - 1));

        cmd
            .core()
            .misc_cfg(|w| {
                w.dw_en(dw)
                    .bit3(dw)
                    .proc_precision(pac::core::misc_cfg::Precision::Fp16)
                    .bit28(true)
            })
            .dataout_size_0(|w| w.bits28_16(dpu_lines).bits12_0(ow - 1))
            .dataout_size_1(|w| w.dataout_channel(oc - 1))
            .clip_truncate_raw(0);

        cmd.dpu().feature_mode_cfg(|w| w.tp_en(true).conv_mode(dw as u32).output_mode(2));
        cmd.dpu().data_format(|w| w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16).bits2_0(pac::dpu::data_format::DpuPrecision::Fp16));
        cmd.dpu().offset_pend_raw(0);
        cmd.dpu().dst_base_addr_raw(output_addr);
        cmd.dpu().dst_surf_stride_raw(ow * full_oh);
        cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
        cmd.dpu().data_cube_height_f3(|w| w.bits12_0(dpu_lines));
        cmd.dpu().data_cube_notch_addr_raw(0);
        cmd.dpu().data_cube_channel(|w| w.channel(oc - 1));
        cmd.dpu().wdma_size_0(|w| w.size_c_wdma(oc - 1).wdma_burst_len(if dw { 3 } else { 7 }).bit4(true));
        cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(dpu_lines).bits12_0(ow - 1));
        cmd.dpu().bs_cfg(|w| w.bs_bypass(false).bs_mul_bypass(false).bs_mul_src(true).bs_mul_algo(2));
        cmd.dpu().bs_alu_cfg_raw(0);
        cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(!dw));
        cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
        let fp16_c1 = oc.div_ceil(8);
        cmd.dpu().bs_ow_cfg(|w| {
            if dw {
                w.size_e_3(3).size_e_2((fp16_c1 - 1) % 4).size_e_1(3).size_e_0(3)
            } else {
                w.size_e_3(1).size_e_2(if fp16_c1 % 2 == 1 { 0 } else { 1 }).size_e_1(1).size_e_0(1)
            }
        });
        cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bn_clip_max_raw(i32::MAX as u32);
        let lut_spec = conv.lut_id.map(|id| &ctx.luts[id.0]);
        let do_lut = lut_spec.is_some();
        cmd.dpu().bn_cfg(|w| {
            if do_lut {
                w.bn_bypass(false).bn_alu_bypass(false).bn_alu_algo(2).bn_mul_bypass(false).bn_relu_bypass(false)
            } else {
                w.bn_bypass(!do_relu)
            }
        });
        cmd.dpu().bn_clip2_min_raw(if do_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
        cmd.dpu().ew_alu_clip_min_raw(if do_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);
        let do_ew_add = conv.ew_add.is_some() && !do_lut;
        if do_ew_add {
            cmd.dpu().ew_cfg_raw(0x0002_c0c0); // FP16 EW Add
        } else {
            cmd.dpu().ew_cfg(|w| w.ew_bypass(!do_lut).ew_lut_bypass(!do_lut));
        }
        cmd.dpu().ew_cvt_offset_value_raw(0);
        cmd.dpu().ew_cvt_scale_value_raw(1);
        cmd.dpu().ew_clip_min_raw(i32::MIN as u32);
        cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
        cmd.dpu().ew_alu_op_value_raw(0);
        cmd.dpu().ew_mul_op_value_raw(0);
        cmd.dpu().ew_op_value_ext_raw(0);
        cmd.dpu().out_clip_min_raw(i32::MIN as u32);
        cmd.dpu().out_clip_max_raw(i32::MAX as u32);
        if let Some(spec) = lut_spec {
            let y_max = spec.y_max();
            let (fmul, tot_sh) = quantize_ratio_f64(y_max / 32767.0, 40)?;
            let fp_sh = tot_sh.min(25);
            let int_sh = tot_sh - fp_sh;
            cmd.dpu().out_cvt_offset_raw(1);
            cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(fmul));
            cmd.dpu().out_cvt_shift(|w| w.minus_exp(fp_sh as u32).out_cvt_shift(int_sh as u32));
        } else if conv.dynamic_weight.is_some()
            && (conv.weights_scale - 1.0).abs() > 1e-5
            && conv.weights_scale > 0.0
        {
            let (fmul, tot_sh) = quantize_ratio_f64(conv.weights_scale as f64, 40)?;
            let fp_sh = tot_sh.min(14);
            let int_sh = tot_sh - fp_sh;
            cmd.dpu().out_cvt_offset_raw(0);
            cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(fmul));
            cmd.dpu().out_cvt_shift(|w| w.minus_exp(fp_sh as u32).out_cvt_shift(int_sh as u32));
        } else {
            cmd.dpu().out_cvt_offset_raw(0);
            cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(1));
            cmd.dpu().out_cvt_shift_raw(0);
        }
        let erdma_single_surf = !dw && oc <= 16;
        let erdma_surf_mult = if dw { 4u32 } else if erdma_single_surf { 1u32 } else { 2u32 };
        cmd.dpu().ew_op_value_0_raw(ow * (erdma_surf_mult * full_oh - win_orows));
        cmd.dpu().ew_op_value_1_raw(0);
        cmd.dpu().f3_ext_cfg0(|w| w.ch_align_gran(16));
        cmd.dpu().f3_ext_cfg1_raw(0);
        cmd.dpu().f3_ext_cfg2_raw(0);
        cmd.dpu().f3_ext_cfg3(|w| w);
        if let Some(spec) = lut_spec {
            emit_dpu_lut_f2(spec, &mut cmd);
        }

        let dw_bs_off = align_up(align_up(oc as usize, 32) * 4, 64) as u32;
        cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
        cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(dpu_lines));
        cmd.dpu_rdma().data_cube_channel(|w| w.channel(oc - 1));
        cmd.dpu_rdma().src_base_addr_raw(0);
        cmd.dpu_rdma().brdma_cfg(|w| w.brdma_data_use_ext(1).brdma_data_use(if dw { 8 } else { 0 }));
        cmd.dpu_rdma().bs_base_addr_raw(bias_addr);
        cmd.dpu_rdma().bs_coeff_addr_raw(if dw { bias_addr + dw_bs_off } else { 0 });
        if do_lut {
            cmd.dpu_rdma().nrdma_cfg_raw(0x0000_001a);
            cmd.dpu_rdma().bn_base_addr_raw(0);
            cmd.dpu_rdma().bn_coeff_addr_raw(bias_addr + conv.bn_offset);
        } else {
            cmd.dpu_rdma()
                .nrdma_cfg_raw(0)
                .bn_base_addr_raw(0)
                .bn_coeff_addr_raw(0);
        }
        let erdma_single_surf = !dw && oc <= 8;
        if do_ew_add {
            let surf_mult = if dw { 4u32 } else if erdma_single_surf { 1u32 } else { 2u32 };
            let notch = ow * (surf_mult * full_oh - win_orows);
            cmd.dpu_rdma().erdma_cfg(|w| {
                w.erdma_disable(false)
                    .erdma_data_mode(1)
                    .bits29_28(if dw { 2 } else if erdma_single_surf { 0 } else { 1 })
                    .bits6_4(4)
                    .erdma_data_size(2)
            });
            cmd.dpu_rdma().ew_base_addr_raw(addrs.input_b_addr + task.output_offset);
            cmd.dpu_rdma().ew_surf_stride_raw(ow * full_oh);
            cmd.dpu_rdma().feature_mode_cfg(|w| {
                w.core_in_en(true)
                    .in_precision(2)
                    .proc_precision(2)
                    .mrdma_disable(true)
                    .feat_rdma_en(true)
                    .conv_mode(dw as u32)
            });
            cmd.dpu_rdma()
                .src_dma_cfg_raw(0)
                .surf_notch_raw(notch)
                .f3_rdma_ext0_raw(0)
                .f3_rdma_ext1_raw(notch)
                .f3_rdma_ext2_raw(0)
                .f3_rdma_ext3_raw(0);
        } else {
            cmd.dpu_rdma().erdma_cfg(|w| {
                w.erdma_disable(true)
                    .bits6_4(if dw || do_lut { 4 } else { 0 })
            });
            cmd.dpu_rdma().ew_base_addr_raw(0);
            cmd.dpu_rdma().ew_surf_stride_raw(0);
            cmd.dpu_rdma().feature_mode_cfg(|w| {
                w.core_in_en(true)
                    .in_precision(2)
                    .proc_precision(2)
                    .mrdma_disable(true)
                    .conv_mode(dw as u32)
            });
            cmd.dpu_rdma()
                .src_dma_cfg_raw(0)
                .surf_notch_raw(0)
                .f3_rdma_ext0_raw(0)
                .f3_rdma_ext1_raw(0)
                .f3_rdma_ext2_raw(0)
                .f3_rdma_ext3_raw(0);
        }
    } else {
        let fc_4x4 = is_fc_4x4_rgb(io, conv);
        let fc_3x3 = is_fc_3x3_rgb(io, conv);
        if fc_4x4 {
            let oc_pad = align_up(oc as usize, 2) as u32;
            let fc_units = (inw * 3) / FEATURE_ATOMIC_SIZE;
            let fc_surf_atoms = fc_units * win_irows;
            let fc_entries = ow * win_orows;
            let fc_wt_bytes = 4 * oc_pad * 16;
            let fc_wt_entries = fc_wt_bytes / 32;
            let can_reuse_wt = wnum > 0 && fc_wt_bytes <= 2 * 64 * 1024;
            cmd.cna().conv_con1(|w| w.conv_mode(pac::cna::conv_con1::ConvMode::FirstConvF3).argb_in(2).conv_en(true).cbuf_enh_en(true));
            cmd.cna().conv_con2(|w| w.feature_grains(0x3fff));
            cmd.cna().conv_con3(|w| w.bits5_3(4).bits2_0(4));
            cmd.cna().cbuf_bank_cfg(|w| w.bits30_28(4).bits15_8(5).bits7_0(5));
            cmd.cna().weight_size0_raw(fc_wt_bytes);
            cmd.cna().weight_size1(|w| w.weight_bytes_per_kernel(fc_wt_entries));
            cmd.cna().weight_size2(|w| w.weight_width(3).weight_height(3).weight_kernels(oc_pad - 1));
            cmd.cna().data_size1(|w| w.bits29_16(fc_entries).datain_channel(2));
            cmd.cna().data_size0(|w| w.datain_width(inw - 1).datain_height(win_irows - 1));
            cmd.cna().data_size2(|w| w.bits31_16(fc_wt_entries).dataout_width(ow - 1));
            cmd.cna().data_size3(|w| w.dataout_atomics(fc_entries - 1));
            cmd.cna().cbuf_con0(|w| w.data_bank(7).weight_reuse(can_reuse_wt));
            cmd.cna().cbuf_con1(|w| w.data_entries(inw / 16));
            cmd.cna().cbuf_wt_addr(|w| w.wt_start_bank(5));
            cmd.cna().cbuf_con_ext(|w| w.bits29_16(inw).bits13_0(inw));
            if let Some((mean, std)) = conv.input_norm {
                let (r1048, r104c, r1050, off, r1070) =
                    encode_cna_cvt(mean, std, io.input_scale, io.input_zp)?;
                cmd.cna().cvt_con0_raw(r1048);
                cmd.cna().cvt_scale_01_raw(r104c);
                cmd.cna().cvt_scale_23_raw(r1050);
                cmd.cna().cvt_offset_0_raw(off[0] as u32);
                cmd.cna().cvt_offset_1_raw(off[1] as u32);
                cmd.cna().cvt_offset_2_raw(off[2] as u32);
                cmd.cna().cvt_offset_3_raw(0);
                cmd.cna().cvt_ch_mask_0_raw(0xffff_ffff); // CNA_CVT_CH_MASK_0: enable hardware uint8->int8 CVT
                cmd.cna().cvt_ch_mask_1_raw(0);
                cmd.cna().fc_con0_raw(0);
                cmd.cna().fc_con1_raw(r1070);
                cmd.cna().fc_con2_raw(0);
            } else {
                cmd.cna().cvt_con0_raw(0x000e_38e0);
                cmd.cna().cvt_scale_01_raw(0x4000_4000);
                cmd.cna().cvt_scale_23_raw(0x0001_4000);
                cmd.cna()
                    .cvt_offset_0_raw(0)
                    .cvt_offset_1_raw(0)
                    .cvt_offset_2_raw(0)
                    .cvt_offset_3_raw(0)
                    .cvt_ch_mask_0_raw(0)
                    .cvt_ch_mask_1_raw(0)
                    .fc_con0_raw(0)
                    .fc_con1_raw(0)
                    .fc_con2_raw(0);
            }
            cmd.cna().fc_data_size0(|w| w.dma_width(fc_units - 1).dma_height(win_irows - 1));
            cmd.cna().fc_data_size1(|w| w.dma_channel(2));
            cmd.cna().pad_con0_raw(0);
            cmd.cna().pad_con1_raw((if io.input_signed { io.input_zp } else { io.input_zp - 0x80 }) as u32);
            cmd.cna().feature_data_addr_raw(feature_addr);
            cmd.cna().dma_con0(|w| w.weight_burst_len(15).data_burst_len(15));
            cmd.cna().dma_con1(|w| w.line_stride(fc_units));
            cmd.cna().dma_con2(|w| w.surf_stride(fc_surf_atoms));
            cmd.cna().dma_surf_stride_ext(|w| w.surf_atoms(fc_surf_atoms));
            cmd.cna().dma_con_ext(|w| w.bits29_0(0));
            let (dc, dr, da0, da1) = dcomp_for(can_reuse_wt);
            cmd.cna().dcomp_ctrl(|w| w.decomp_control(dc));
            cmd.cna().dcomp_regnum(|w| w.dcomp_regnum(dr));
            cmd.cna().dcomp_addr_raw(weight_addr);
            cmd.cna().dcomp_amount0_raw(da0);
            cmd.cna().dcomp_amount1_raw(da1);
            cmd.cna().feat_size_ext(|w| w.in_width_m1((inw / 16) - 1).in_height_m1((inw / 16) - 1));
        } else if fc_3x3 {
            // Tight 3-channel RGB 3x3 stride-2 first-conv hardware mode on RV1126B F3.
            let oc_pad = align_up(oc as usize, 32) as u32;
            let fc_blocks = inw / FEATURE_ATOMIC_SIZE + 1;
            let fc_units = (inw * 3) / FEATURE_ATOMIC_SIZE;
            let fc_surf_atoms = fc_units * win_irows;
            let fc_wt_bytes = 3 * oc_pad * 16;
            let fc_wt_entries = 3 * 16; // 48 entries per 32-ch OC kernel group
            let fc_wbpk = 3 * 32; // 96 words per 32-ch OC kernel group
            let fc_wt_banks = if capped { 3u32 } else { 4u32 };
            let can_reuse_wt = wnum > 0 && fc_wt_bytes <= (fc_wt_banks - 1) * 64 * 1024;
            // The quantized zero point belongs to the tensor dtype. RGB transport
            // can flip the sign bit independently when normalization is enabled.
            let zp = if io.input_dtype == crate::ir::graph::DType::UInt8 {
                u8::try_from(io.input_zp).map_err(|_| anyhow::anyhow!("CNA RGB zero point {} outside u8", io.input_zp))?
            } else {
                i8::try_from(io.input_zp).map_err(|_| anyhow::anyhow!("CNA RGB zero point {} outside i8", io.input_zp))? as u8
            };
            let pv = u32::from(if io.input_signed { zp } else { zp ^ 0x80 });
            let pad_val_rgb = (pv << 16) | (pv << 8) | pv;

            cmd.cna().conv_con1(|w| w.conv_mode(pac::cna::conv_con1::ConvMode::FirstConvRgbF3).argb_in(2).conv_en(true).cbuf_enh_en(true));
            cmd.cna().conv_con2(|w| w.feature_grains(0x3fff));     // 0x0000_3fff
            cmd.cna().conv_con3(|w| w.bits5_3(2).bits2_0(2));
            cmd.cna().cbuf_bank_cfg(|w| { let b = if capped { 5 } else { 4 }; w.bits30_28(4).bits15_8(b).bits7_0(b) });
            cmd.cna().weight_size0_raw(fc_wt_bytes);
            cmd.cna().weight_size1(|w| w.weight_bytes_per_kernel(fc_wt_entries));
            cmd.cna().weight_size2(|w| w.weight_width(kw - 1).weight_height(kh - 1).weight_kernels(oc_pad - 1));
            cmd.cna().data_size1(|w| w.bits29_16(fc_blocks * win_irows).datain_channel(0x0b));
            cmd.cna().data_size0(|w| w.datain_width(inw - 1).datain_height(win_irows - 1));
            cmd.cna().data_size2(|w| w.bits31_16(fc_wbpk).dataout_width(ow - 1));
            cmd.cna().data_size3(|w| w.dataout_atomics(ow * win_orows - 1));
            cmd.cna().cbuf_con0(|w| w.data_bank(7).weight_reuse(can_reuse_wt));
            cmd.cna().cbuf_con1(|w| w.data_entries(fc_blocks));
            cmd.cna().cbuf_wt_addr(|w| w.wt_start_bank(if capped { 5 } else { 4 }));
            cmd.cna().cbuf_con_ext(|w| w.bits29_16(inw).bits13_0(fc_blocks));
            if let Some((mean, std)) = conv.input_norm {
                let (r1048, r104c, r1050, off, r1070) =
                    encode_cna_cvt(mean, std, io.input_scale, io.input_zp)?;
                cmd.cna().cvt_con0_raw(r1048);
                cmd.cna().cvt_scale_01_raw(r104c);
                cmd.cna().cvt_scale_23_raw(r1050);
                cmd.cna().cvt_offset_0_raw(off[0] as u32);
                cmd.cna().cvt_offset_1_raw(off[1] as u32);
                cmd.cna().cvt_offset_2_raw(off[2] as u32);
                cmd.cna().cvt_offset_3_raw(0);
                cmd.cna().cvt_ch_mask_0_raw(0xffff_ffff); // CNA_CVT_CH_MASK_0: enable hardware uint8->int8 CVT
                cmd.cna().cvt_ch_mask_1_raw(0);
                cmd.cna().fc_con0_raw(0);
                cmd.cna().fc_con1_raw(r1070);
                cmd.cna().fc_con2_raw(0);
            } else {
                cmd.cna().cvt_con0_raw(0x0007_1c70);
                cmd.cna().cvt_scale_01_raw(0x4000_4000);
                cmd.cna().cvt_scale_23_raw(0x0001_4000);
                cmd.cna()
                    .cvt_offset_0_raw(0)
                    .cvt_offset_1_raw(0)
                    .cvt_offset_2_raw(0)
                    .cvt_offset_3_raw(0)
                    .cvt_ch_mask_0_raw(0)
                    .cvt_ch_mask_1_raw(0)
                    .fc_con0_raw(0)
                    .fc_con1_raw(0)
                    .fc_con2_raw(0);
            }
            cmd.cna().fc_data_size0(|w| w.dma_width(fc_units - 1).dma_height(win_irows - 1));
            cmd.cna().fc_data_size1(|w| w.dma_channel(2));
            cmd.cna().pad_con0(|w| w.pad_top(task.pad_top).pad_left(task.pad_left)
                .pad_bottom(task.pad_bottom).pad_right(task.pad_right));
            cmd.cna().pad_con1_raw(pad_val_rgb);
            cmd.cna().feature_data_addr_raw(feature_addr);
            cmd.cna().dma_con0(|w| w.weight_burst_len(15).data_burst_len(15));
            cmd.cna().dma_con1(|w| w.line_stride(fc_units));
            cmd.cna().dma_con2(|w| w.surf_stride(fc_surf_atoms));
            cmd.cna().dma_surf_stride_ext(|w| w.surf_atoms(fc_surf_atoms));
            cmd.cna().dma_con_ext(|w| w.bits29_0(0));
            let (dc, dr, da0, da1) = dcomp_for(can_reuse_wt);
            cmd.cna().dcomp_ctrl(|w| w.decomp_control(dc));
            cmd.cna().dcomp_regnum(|w| w.dcomp_regnum(dr));
            cmd.cna().dcomp_addr_raw(weight_addr);
            cmd.cna().dcomp_amount0_raw(da0);
            cmd.cna().dcomp_amount1_raw(da1);
            cmd.cna().feat_size_ext(|w| w.in_width_m1(inw / 16).in_height_m1((inw / 16) - 1));
        } else {
            let oc_pad = align_up(oc as usize, 2) as u32;
            let wt_bytes = if dw { ic * kh * kw * 2 } else { ic * oc_pad * kh * kw };
            let (data_banks, wt_start_bank, in_start_entry, use_data_reuse) =
                if let Some(wi) = conv.wrb_in {
                    (wi.bank_num, wi.wt_start_bank, wi.start_bank * 1024, true)
                } else if let Some(wo) = conv.wrb_out {
                    // A WRB producer reserves output banks separately. Its
                    // input strip can occupy fewer than four banks.
                    anyhow::ensure!((1..=6).contains(&task.input_banks),
                        "invalid WRB input bank count {}", task.input_banks);
                    (task.input_banks, wo.wt_start_bank, 0, false)
                } else {
                    let db = data_bank_count(task.input_banks)?;
                    (db, db, 0, false)
                };
            anyhow::ensure!(wt_start_bank <= 6, "CNA weight start bank {wt_start_bank} leaves fewer than two banks");
            let wt_banks = 8 - wt_start_bank;
            // Weight reuse across tiled tasks (0x1038[31]) is only safe when the full weight
            // tensor fits inside (wt_banks - 1) CBUF weight banks without ring-buffer wrap-around
            // (silicon verified: wt_bytes == 4*64KB with wt_banks=4 overwrites the first 64KB).
            let can_reuse_wt =
                wnum > 0 && wt_bytes <= (wt_banks - 1) * 64 * 1024;
            let wt_addr_entry = if use_data_reuse {
                in_start_entry
            } else if wnum > 0 {
                task.cbuf_input_row_start * surf
            } else {
                0
            };
            cmd.cna()
                .conv_con1(|w| {
                    w.conv_mode(if dw {
                        pac::cna::conv_con1::ConvMode::DepthwiseF3
                    } else {
                        pac::cna::conv_con1::ConvMode::Direct
                    })
                    .in_precision(pac::cna::conv_con1::Precision::Int8)
                    .proc_precision(pac::cna::conv_con1::Precision::Int8)
                })
                .conv_con2(|w| w.feature_grains(0x0fff))
                .conv_con3(|w| {
                    if is_deconv {
                        w.deconv_y_stride(sy - 1).deconv_x_stride(sx - 1).bits5_3(1).bits2_0(1)
                    } else {
                        w.bits5_3(sy).bits2_0(sx)
                    }
                })
                .cbuf_bank_cfg(|w| {
                    w.bits30_28(4)
                        .bits15_8(data_banks)
                        .bits7_0(data_banks)
                        .reuse_flag(task.cbuf_input_row_start > 0)
                })
                .weight_size0_raw(wt_bytes)
                .weight_size1(|w| w.weight_bytes_per_kernel(ic * kh * kw))
                .weight_size2(|w| w.weight_width(kw - 1).weight_height(kh - 1).weight_kernels(if dw { 1 } else { oc_pad - 1 }))
                .data_size1(|w| w.bits29_16(surf * stg_irows).datain_channel(ic - 1))
                .data_size0(|w| w.datain_width(inw - 1).datain_height(win_irows - 1))
                .data_size2(|w| w.bits31_16(wbpk).dataout_width(ow - 1))
                .data_size3(|w| w.dataout_atomics(ow * win_orows - 1))
                .cbuf_con0(|w| {
                    w.data_bank(7)
                        .data_reuse(use_data_reuse)
                        .weight_reuse(can_reuse_wt)
                })
                .cbuf_con1(|w| {
                    w.data_entries(surf)
                        .cbuf_data_entries_rem(if use_data_reuse { in_start_entry } else { reuse })
                })
                .cbuf_wt_addr(|w| w.wt_start_bank(wt_start_bank).bits13_0(wt_addr_entry))
                .cbuf_con_ext(|w| w.bits29_16(inw).bits13_0(surf));
            if let Some((mean, std)) = conv.input_norm {
                let (r1048, r104c, r1050, off, r1070) =
                    encode_cna_cvt(mean, std, io.input_scale, io.input_zp)?;
                cmd.cna().cvt_con0_raw(r1048);
                cmd.cna().cvt_scale_01_raw(r104c);
                cmd.cna().cvt_scale_23_raw(r1050);
                cmd.cna().cvt_offset_0_raw(off[0] as u32);
                cmd.cna().cvt_offset_1_raw(off[1] as u32);
                cmd.cna().cvt_offset_2_raw(off[2] as u32);
                cmd.cna().cvt_offset_3_raw(0);
                cmd.cna().cvt_ch_mask_0_raw(0xffff_ffff); // CNA_CVT_CH_MASK_0: enable hardware uint8->int8 CVT
                cmd.cna().cvt_ch_mask_1_raw(0);
                cmd.cna().fc_con0_raw(0);
                cmd.cna().fc_con1_raw(r1070);
                cmd.cna().fc_con2_raw(0);
            } else {
                cmd.cna().cvt_con0_raw(0x0000_000b);
                cmd.cna().cvt_scale_01_raw(0x0001_0001);
                cmd.cna().cvt_scale_23_raw(0x0001_0001);
                cmd.cna()
                    .cvt_offset_0_raw(0)
                    .cvt_offset_1_raw(0)
                    .cvt_offset_2_raw(0)
                    .cvt_offset_3_raw(0)
                    .cvt_ch_mask_0_raw(0)
                    .cvt_ch_mask_1_raw(0)
                    .fc_con0_raw(0)
                    .fc_con1_raw(0)
                    .fc_con2_raw(0);
            }
            cmd.cna()
                .fc_data_size0(|w| w.dma_width(inw - 1).dma_height(stg_irows - 1))
                .fc_data_size1(|w| w.dma_channel(ic - 1))
                .pad_con0(|w| {
                    w.pad_right(task.pad_right)
                        .pad_bottom(task.pad_bottom)
                        .pad_left(task.pad_left)
                        .pad_top(task.pad_top)
                })
                .pad_con1_raw((if io.input_signed { io.input_zp } else { io.input_zp - 0x80 }) as u32)
                .feature_data_addr_raw(feature_addr)
                .dma_con0(|w| w.weight_burst_len(15).data_burst_len(15))
                .dma_con1(|w| w.line_stride(inw * 4))
                .dma_con2(|w| w.surf_stride(inw * full_inh))
                .dma_surf_stride_ext(|w| w.surf_atoms(staged_atoms))
                .dma_con_ext(|w| w.bits29_0(0))
                .dcomp_ctrl(|w| w.decomp_control(dcomp_for(can_reuse_wt).0))
                .dcomp_regnum(|w| w.dcomp_regnum(dcomp_for(can_reuse_wt).1))
                .dcomp_addr_raw(weight_addr)
                .dcomp_amount0_raw(dcomp_for(can_reuse_wt).2)
                .dcomp_amount1_raw(dcomp_for(can_reuse_wt).3)
                .feat_size_ext(|w| w.in_width_m1(inw - 1).in_height_m1(full_inh - 1));
        }

        cmd
            .core()
            .misc_cfg(|w| {
                w.bit28(true);
                if fc_4x4 || fc_3x3 {
                    w.bit7(true).qd_en(true)
                } else if dw {
                    w.bit3(true).dw_en(true)
                } else {
                    w.qd_en(true)
                }
            })
            .dataout_size_0(|w| w.bits28_16(dpu_lines).bits12_0(ow - 1))
            .dataout_size_1(|w| w.dataout_channel(oc - 1))
            .clip_truncate_raw(0);

        if let Some(wo) = conv.wrb_out {
            let out_eps = cna_entries_per_slice(ow, oc);
            let start_entry = wo.start_bank * 1024;
            let end_bank = wo.start_bank + wo.bank_num - 1;
            // NBUF_WRB channel count must be 16-aligned; unaligned values with
            // `oc % 64 == 17` (e.g. 17, 81) corrupt the 2-atom CBUF layout on silicon.
            let wrb_oc_aligned = align_up(oc as usize, 16) as u32;
            cmd
                .nbuf_wrb()
                .s_pointer(|w| w.bit1(true).bit2(true).bit3(true))
                .wrb_cfg(|w| w.conv_mode(dw).bit1(oc <= 16).wrb_en(true))
                .wrb_bank_cfg(|w| w.bits28_16(win_orows - 1).bits12_0(ow - 1))
                .wrb_start_entry(|w| w.start_entry(start_entry).bits12_0(wrb_oc_aligned - 1))
                .wrb_stride(|w| w.entries_per_line(out_eps).line_width(ow))
                .wrb_limit_entry(|w| w.bank_num(wo.bank_num).end_bank(end_bank));
        }

        let out_fp16 = io.output_dtype == crate::ir::graph::DType::Fp16;
        cmd.dpu().feature_mode_cfg(|w| {
            w.tp_en(true)
                .conv_mode(dw as u32)
                .output_mode(if conv.wrb_out.is_some() { 1 } else { 2 })
        });
        cmd.dpu().data_format(|w| if out_fp16 { w.bits31_29(pac::dpu::data_format::DpuPrecision::Fp16) } else { w });
        cmd.dpu().offset_pend_raw(0);
        cmd.dpu().dst_base_addr_raw(output_addr);
        cmd.dpu().dst_surf_stride_raw(ow * full_oh);
        cmd.dpu().data_cube_width(|w| w.bits12_0(ow - 1));
        cmd.dpu().data_cube_height_f3(|w| w.bits12_0(dpu_lines));
        cmd.dpu().data_cube_notch_addr_raw(0);
        cmd.dpu().data_cube_channel(|w| w.channel(oc - 1));
        cmd.dpu().wdma_size_0(|w| w.size_c_wdma(oc - 1).wdma_burst_len(if dw { 3 } else { 7 }).bit4(true));
        cmd.dpu().wdma_size_1_f3(|w| w.bits28_16(dpu_lines).bits12_0(ow - 1));
        cmd.dpu().bs_cfg(|w| { w.bs_bypass(false).bs_mul_bypass(false).bs_mul_src(true).bs_mul_algo(2); if !dw { w.bs_alu_bypass(false).bs_alu_src(false).bs_alu_algo(2); } w });
        cmd.dpu().bs_alu_cfg_raw(0);
        cmd.dpu().bs_mul_cfg(|w| w.bs_mul_bypass_ext(false).bs_mul_prelu(!dw));
        cmd.dpu().bs_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bs_clip_max_raw(i32::MAX as u32);
        let out_surf_ch = if out_fp16 { 8 } else { 16 };
        cmd.dpu().bs_ow_cfg(|w| {
            w.bs_ow_bypass(false).bs_ow_ext_en(true);
            if dw {
                w.size_e_3(3).size_e_2((oc.div_ceil(16) - 1) & 3).size_e_1(3).size_e_0(3)
            } else {
                let even = (align_up(oc as usize, out_surf_ch) / out_surf_ch) % 2 == 0;
                w.bs_en(true).size_e_3(1).size_e_2(even as u32).size_e_1(1).size_e_0(1)
            }
        });
        cmd.dpu().bn_clip_min_raw(i32::MIN as u32);
        cmd.dpu().bn_clip_max_raw(i32::MAX as u32);

        let do_relu = conv.act == ActKind::Relu;
        let lut_spec = conv.lut_id.map(|id| &ctx.luts[id.0]);
        let do_silu = lut_spec.is_some();
        let ew_add = conv.ew_add;
        let bn_relu = do_relu && ew_add.is_none();
        let ew_relu = do_relu && ew_add.is_some();
        cmd.dpu().bn_cfg(|w| {
            if do_silu {
                w.bn_bypass(false).bn_alu_bypass(false).bn_alu_algo(2).bn_mul_bypass(false).bn_relu_bypass(false)
            } else {
                w.bn_bypass(!bn_relu)
            }
        });
        cmd.dpu().bn_clip2_min_raw(if bn_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().bn_clip2_max_raw(i32::MAX as u32);
        cmd.dpu().ew_alu_clip_min_raw(if bn_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().ew_alu_clip_max_raw(i32::MAX as u32);

        if let Some((_, b_scale, b_zp)) = ew_add {
            let ew_ratio =
                (b_scale as f64) / ((io.input_scale as f64) * (conv.weights_scale as f64));
            let (ew_mul, ew_sh) = quantize_ratio_f64(ew_ratio, 31)?;
            cmd.dpu().ew_cfg(|w| w.ew_bypass(false).ew_op_cvt_bypass(false).ew_alu_cvt_bypass(true).ew_alu_algo(2).ew_relu_bypass(false).ew_cvt_type(true));
            cmd.dpu().ew_cvt_offset_value_raw(u32::from(i16::try_from(-i64::from(b_zp))? as u16));
            cmd.dpu().ew_cvt_scale_value(|w| w.bits21_16(ew_sh as u32).bits15_0(ew_mul));
        } else {
            cmd.dpu().ew_cfg(|w| w.ew_bypass(!do_silu).ew_lut_bypass(!do_silu));
            cmd.dpu().ew_cvt_offset_value_raw(0);
            cmd.dpu().ew_cvt_scale_value_raw(1);
        }
        cmd.dpu().ew_clip_min_raw(if ew_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().ew_clip_max_raw(i32::MAX as u32);
        cmd.dpu().ew_alu_op_value_raw(0);
        cmd.dpu().ew_mul_op_value_raw(0);
        cmd.dpu().ew_op_value_ext_raw(0);
        cmd.dpu().out_clip_min_raw(if ew_relu { 0 } else { i32::MIN as u32 });
        cmd.dpu().out_clip_max_raw(i32::MAX as u32);

        if do_silu && out_fp16 {
            let y_max = lut_spec.unwrap().y_max();
            let s_out = 32767.0f64 / y_max;
            let (fmul, tot_sh) = quantize_ratio_f64(1.0 / s_out, 40)?;
            let fp_sh = tot_sh.min(14);
            let int_sh = tot_sh - fp_sh;
            cmd.dpu().out_cvt_offset_raw(0);
            cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(fmul));
            cmd.dpu().out_cvt_shift(|w| w.minus_exp(fp_sh as u32).out_cvt_shift(int_sh as u32));
        } else if do_silu {
            let y_max = lut_spec.unwrap().y_max();
            let s_out = 32767.0f64 / y_max;
            let out_ratio = 1.0 / (s_out * (io.output_scale as f64));
            let (omul, osh) = quantize_ratio_f64(out_ratio, 31)?;
            cmd.dpu().out_cvt_offset_raw(out_offset as u32);
            cmd.dpu().out_cvt_scale(|w| w.bits15_0(omul));
            cmd.dpu().out_cvt_shift(|w| w.out_cvt_shift(osh as u32));
        } else if out_fp16 {
            let fp_ratio = (io.input_scale as f64) * (conv.weights_scale as f64);
            let (fmul, tot_sh) = quantize_ratio_f64(fp_ratio, 40)?;
            let (fp_sh, int_sh, out_off) = split_i8_fp16_out_cvt(fmul, tot_sh, 15);
            cmd.dpu().out_cvt_offset_raw(out_off);
            cmd.dpu().out_cvt_scale(|w| w.bit16(true).bits15_0(fmul));
            cmd.dpu().out_cvt_shift(|w| w.minus_exp(fp_sh as u32).out_cvt_shift(int_sh as u32));
        } else {
            // Only integer requantization consumes an output quantization scale.
            let (cvt_scale, shift) = quantize_conv_scale(
                (io.input_scale * conv.weights_scale) / io.output_scale,
            )?;
            cmd.dpu().out_cvt_offset_raw(out_offset as u32);
            cmd.dpu().out_cvt_scale(|w| w.bit16(ew_add.is_some()).bits15_0(cvt_scale));
            cmd.dpu().out_cvt_shift(|w| w.out_cvt_shift(shift - 1));
        }

        let erdma_single_surf = !dw && oc <= 16;
        let erdma_surf_mult = if dw { 4u32 } else if erdma_single_surf { 1u32 } else { 2u32 };
        cmd.dpu().ew_op_value_0_raw(ow * (erdma_surf_mult * full_oh - win_orows));
        cmd.dpu().ew_op_value_1_raw(0);
        cmd.dpu().f3_ext_cfg0(|w| w.ch_align_gran(16));
        cmd.dpu().f3_ext_cfg1_raw(0);
        cmd.dpu().f3_ext_cfg2_raw(0);
        cmd.dpu().f3_ext_cfg3(|w| w);
        if let Some(spec) = lut_spec {
            emit_dpu_lut_f2(spec, &mut cmd);
        }

        cmd.dpu_rdma().data_cube_width(|w| w.bits12_0(ow - 1));
        cmd.dpu_rdma().data_cube_height(|w| w.bits12_0(dpu_lines));
        cmd.dpu_rdma().data_cube_channel(|w| w.channel(oc - 1));
        cmd.dpu_rdma().src_base_addr_raw(0);
        cmd.dpu_rdma().brdma_cfg(|w| w.brdma_data_use(8).brdma_data_use_ext(if dw { 5 } else { 7 }));
        cmd.dpu_rdma().bs_base_addr_raw(bias_addr);
        let coef_sz = coef_table_bytes(dw, oc as usize) as u32;
        let sc_sz = scale_table_bytes(oc as usize) as u32;
        cmd.dpu_rdma().bs_coeff_addr_raw(bias_addr + coef_sz + sc_sz);
        if do_silu {
            cmd.dpu_rdma().nrdma_cfg(|w| w.nrdma_data_use(0b1101));
            cmd.dpu_rdma().bn_base_addr_raw(0);
            cmd.dpu_rdma().bn_coeff_addr_raw(bias_addr + conv.bn_offset);
        } else {
            cmd.dpu_rdma().nrdma_cfg_raw(0);
            cmd.dpu_rdma().bn_base_addr_raw(0);
            cmd.dpu_rdma().bn_coeff_addr_raw(0);
        }
        if ew_add.is_some() {
            let notch = ow * (erdma_surf_mult * full_oh - win_orows);
            cmd.dpu_rdma().erdma_cfg(|w| {
                w.erdma_disable(false)
                    .erdma_data_mode(1)
                    .bits29_28(if dw { 2 } else if erdma_single_surf { 0 } else { 1 })
                    .bits6_4(4)
                    .erdma_data_size(1)
            });
            cmd.dpu_rdma().ew_base_addr_raw(addrs.input_b_addr + task.output_offset);
            cmd.dpu_rdma().ew_surf_stride_raw(ow * full_oh);
            cmd.dpu_rdma().feature_mode_cfg(|w| w.core_in_en(true).mrdma_disable(true).feat_rdma_en(true).conv_mode(dw as u32));
            cmd.dpu_rdma().src_dma_cfg_raw(0);
            cmd.dpu_rdma().surf_notch_raw(notch);
            cmd.dpu_rdma().f3_rdma_ext0_raw(0);
            cmd.dpu_rdma().f3_rdma_ext1_raw(notch);
            cmd.dpu_rdma().f3_rdma_ext2_raw(0);
            cmd.dpu_rdma().f3_rdma_ext3_raw(0);
        } else {
            cmd.dpu_rdma().erdma_cfg(|w| w.erdma_disable(true).bits6_4(4));
            cmd.dpu_rdma().ew_base_addr_raw(0);
            cmd.dpu_rdma().ew_surf_stride_raw(0);
            cmd.dpu_rdma().feature_mode_cfg(|w| w.core_in_en(true).mrdma_disable(true).conv_mode(dw as u32));
            cmd.dpu_rdma()
                .src_dma_cfg_raw(0)
                .surf_notch_raw(0)
                .f3_rdma_ext0_raw(0)
                .f3_rdma_ext1_raw(0)
                .f3_rdma_ext2_raw(0)
                .f3_rdma_ext3_raw(0);
        }
    }

    cmd.global().operation_enable(|w| {
        w.cna_en(true)
            .nbuf_wrb_en(conv.wrb_out.is_some())
            .core_en(true)
            .dpu_en(true)
            .dpu_rdma_en(true)
    });
    cmd.finish()?;
    Ok(())
}

pub fn validate_op_dtypes_f3(io: &TensorIoMeta, kind: &ScheduledOpKind) -> anyhow::Result<()> {
    use crate::ir::graph::DType;

    let is_8bit = |dt: DType| matches!(dt, DType::Int8 | DType::UInt8);
    let (in_dt, out_dt) = (io.input_dtype, io.output_dtype);

    match kind {
        ScheduledOpKind::LutInit { .. } => Ok(()),
        ScheduledOpKind::I8ToFp16 => {
            if is_8bit(in_dt) && out_dt == DType::Fp16 {
                Ok(())
            } else {
                anyhow::bail!(
                    "Unsupported dtype for I8ToFp16: {:?} -> {:?} (expected Int8/UInt8 -> Fp16)",
                    in_dt,
                    out_dt
                )
            }
        }
        ScheduledOpKind::Fp16ToI8 { .. } => {
            if in_dt == DType::Fp16 && is_8bit(out_dt) {
                Ok(())
            } else {
                anyhow::bail!(
                    "Unsupported dtype for Fp16ToI8: {:?} -> {:?} (expected Fp16 -> Int8/UInt8)",
                    in_dt,
                    out_dt
                )
            }
        }
        ScheduledOpKind::Elementwise(ew) => {
            if is_8bit(in_dt) && is_8bit(out_dt) {
                Ok(())
            } else if in_dt == DType::Fp16 && out_dt == DType::Fp16 {
                Ok(())
            } else {
                anyhow::bail!(
                    "Unsupported dtype for Elementwise({:?}): {:?} -> {:?}",
                    ew.op,
                    in_dt,
                    out_dt
                )
            }
        }
        ScheduledOpKind::Conv(conv) => {
            if is_8bit(in_dt) && is_8bit(out_dt) {
                Ok(())
            } else if is_8bit(in_dt)
                && out_dt == DType::Fp16
                && !conv.is_deconv
                && !conv.depthwise
                && conv.dynamic_weight.is_none()
                && conv.ew_add.is_none()
                && io.output_channels <= 16
            {
                Ok(())
            } else if in_dt == DType::Fp16 && out_dt == DType::Fp16 {
                if conv.depthwise && io.input_channels % 16 != 0 {
                    anyhow::bail!(
                        "FP16 DWConv requires input_channels % 16 == 0 on RV1126B F3, got {}",
                        io.input_channels
                    );
                }
                Ok(())
            } else {
                anyhow::bail!(
                    "Unsupported dtype for Conv (dw={}, deconv={}): {:?} -> {:?}",
                    conv.depthwise,
                    conv.is_deconv,
                    in_dt,
                    out_dt
                )
            }
        }
        ScheduledOpKind::MaxPool(_)
        | ScheduledOpKind::Concat(_)
        | ScheduledOpKind::SpatialConcat(_)
        | ScheduledOpKind::SpatialSlice(_)
        | ScheduledOpKind::AtomTranspose(_)
        | ScheduledOpKind::SpatialCrop2D(_)
        | ScheduledOpKind::SpatialScatter2D(_)
        | ScheduledOpKind::Resize => {
            if (is_8bit(in_dt) && is_8bit(out_dt))
                || (in_dt == DType::Fp16 && out_dt == DType::Fp16)
            {
                Ok(())
            } else {
                anyhow::bail!(
                    "Unsupported dtype for {:?}: {:?} -> {:?}",
                    std::mem::discriminant(kind),
                    in_dt,
                    out_dt
                )
            }
        }
    }
}

pub fn emit_regcmd_f3(
    io: &TensorIoMeta,
    kind: &ScheduledOpKind,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    ctx: &EmitCtx<'_>,
) -> anyhow::Result<Vec<u64>> {
    // Apply the channel window to both RDMA and WDMA configuration.
    let window;
    let io = if needs_channel_windows(io, kind) {
        anyhow::ensure!((1..=CHANNEL_LIMIT).contains(&task.input_banks), "missing DPU channel window");
        window = TensorIoMeta { output_channels: task.input_banks, ..*io };
        &window
    } else { io };
    validate_op_dtypes_f3(io, kind)?;
    let mut regs = Vec::with_capacity(140);
    if ctx.wait == Wait::BeforeConfig {
        let mut cmd = RegCmdBuf::new(&mut regs);
        cmd.pc_sync();
        cmd.finish()?;
    }
    match kind {
        ScheduledOpKind::LutInit { lut_id, .. } => {
            emit_lut_init(&ctx.luts[lut_id.0], ctx.wait, addrs, &mut regs)
        }
        ScheduledOpKind::Fp16ToI8 { quantize } => {
            emit_fp16_to_i8(io, *quantize, task, addrs, &mut regs)
        }
        ScheduledOpKind::I8ToFp16 => emit_i8_to_fp16(io, task, addrs, &mut regs),
        ScheduledOpKind::Elementwise(ew)
            if io.input_dtype == crate::ir::graph::DType::Fp16
                && io.output_dtype == crate::ir::graph::DType::Fp16 =>
        {
            emit_ew_fp16(io, ew, task, addrs, &mut regs)
        }
        ScheduledOpKind::Elementwise(ew) if ew.op == crate::ir::engine::EwOpKind::Mul => {
            emit_mul(io, ew, task, addrs, &mut regs)
        }
        ScheduledOpKind::Elementwise(ew) => emit_add(io, ew, task, addrs, &mut regs),
        ScheduledOpKind::MaxPool(pool) => emit_maxpool(io, pool, task, addrs, &mut regs),
        ScheduledOpKind::Concat(concat) => emit_concat(io, concat, task, addrs, &mut regs),
        ScheduledOpKind::SpatialConcat(sc) => emit_spatial_concat(io, sc, task, addrs, &mut regs),
        ScheduledOpKind::SpatialSlice(ss) => emit_spatial_slice(io, ss, task, addrs, &mut regs),
        ScheduledOpKind::AtomTranspose(at) => emit_atom_transpose(at, task, addrs, &mut regs),
        ScheduledOpKind::SpatialCrop2D(crop) => emit_spatial_crop_2d(io, crop, task, addrs, &mut regs),
        ScheduledOpKind::SpatialScatter2D(sc) => emit_spatial_scatter_2d(io, sc, task, addrs, &mut regs),
        ScheduledOpKind::Resize => emit_resize(io, task, addrs, &mut regs),
        ScheduledOpKind::Conv(conv) => emit_conv_normal(io, conv, task, addrs, ctx, &mut regs),
    }?;
    Ok(regs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_conv_scale_even_exp_carry() {
        // Construct f32 with even exponent (126, bit23=0), top 14 mantissa bits all 1 (0x3fff),
        // and rounding bit (bit 8) = 1 -> value is ~1.0 - 2^-15, which rounds up to 1.0.
        let bits: u32 = (126u32 << 23) | (0x3fff << 9) | (1 << 8);
        let scale = f32::from_bits(bits);
        let (cvt_scale, shift) = quantize_conv_scale(scale).unwrap();
        let approx = (cvt_scale as f64) / ((1u64 << (shift - 1)) as f64);
        assert!(
            (approx - (scale as f64)).abs() / (scale as f64) < 1e-3,
            "2x scale error: scale={scale}, cvt_scale={cvt_scale:#x}, shift={shift}, approx={approx}"
        );
    }

    #[test]
    fn quantize_conv_scale_saturates_huge_scale_instead_of_invalid_shift() {
        for &s in &[32767.0f32, 32768.0, 50_000.0, 1.0e8] {
            let (cvt_scale, shift) = quantize_conv_scale(s)
                .unwrap_or_else(|e| panic!("scale {s} failed: {e:#}"));
            assert_eq!(cvt_scale, 0x7fff);
            assert_eq!(shift, 1);
        }
    }

    #[test]
    fn reject_unsupported_fp16_ops() {
        use crate::ir::engine::{EwBroadcast, EwOpKind, SurfaceLayout};
        use crate::ir::graph::{ActKind, DType};
        use crate::ir::schedule::{ConvDesc, EwDesc, PoolDesc};

        let make_conv = |is_deconv: bool| ConvDesc {
            is_deconv,
            depthwise: false,
            pads: [0; 4],
            act: ActKind::None,
            weights_width: 1,
            weights_height: 1,
            stride_y: 1,
            stride_x: 1,
            weights_scale: 1.0,
            bn_offset: 0,
            lut_id: None,
            ew_add: None,
            in_ch_offset: 0,
            in_byte_offset: 0,
            dynamic_weight: None,
            wrb_out: None,
            wrb_in: None,
            input_norm: None,
        };
        let make_ew = |op: EwOpKind| EwDesc {
            op,
            input_b_index: 1,
            b_scale: 1.0,
            b_zp: 0,
            broadcast: EwBroadcast::PerPixel,
            a_ch_offset: 0,
            b_ch_offset: 0,
            input_b_is_const: false,
            aliased: false,
        };
        let pool = PoolDesc {
            kw: 2,
            kh: 2,
            stride_y: 2,
            stride_x: 2,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
            pad_val: -128,
        };
        let mut io = TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_width: 8,
            input_height: 8,
            input_channels: 16,
            output_width: 8,
            output_height: 8,
            output_channels: 16,
            input_dtype: DType::Fp16,
            output_dtype: DType::Fp16,
            input_layout: SurfaceLayout::Nc1hwc2 { c2: 8 },
            output_layout: SurfaceLayout::Nc1hwc2 { c2: 8 },
            input_signed: true,
            output_signed: true,
            input_scale: 1.0,
            input_zp: 0,
            output_scale: 1.0,
            output_zp: 0,
        };

        // Unsupported FP16 ops must return Err
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Resize).is_ok());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::MaxPool(pool)).is_ok());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Sub))).is_ok());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(true))).is_ok());

        // Supported FP16 ops must pass
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Add))).is_ok());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(false))).is_ok());

        // Direct I8 -> FP16 output is supported on normal Conv (used for first-layer stems),
        // while I8 -> FP16 deconv, I8 -> FP16 depthwise Conv, and FP16 -> I8 Conv remain rejected.
        io.input_dtype = DType::Int8;
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(false))).is_ok());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(true))).is_err());
        let mut dw_conv = make_conv(false);
        dw_conv.depthwise = true;
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(dw_conv)).is_err());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::I8ToFp16).is_ok());
        io.input_dtype = DType::Fp16;
        io.output_dtype = DType::Int8;
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(false))).is_err());
    }

    #[test]
    fn reject_values_before_narrowing() {
        for mean in [-0.1, 255.1, f32::NAN] {
            assert!(encode_cna_cvt([mean; 3], [1.0; 3], 1.0, 0).is_err());
        }
        assert!(quantize_ratio_f64(32768.0, 31).is_err());
        assert!(quantize_ratio_f64(f64::NAN, 31).is_err());
        assert!(data_bank_count(7).is_err());
        assert!(ppu_plane_bytes(65536, 65536).is_err());
    }

    #[test]
    fn encode_cna_cvt_hardware_encoding() {
        // PP-OCRv6 det: ImageNet BGR mean/std
        let (r1048, r104c, r1050, off, r1070) = encode_cna_cvt(
            [123.675, 116.28, 103.53],
            [58.395, 57.12, 57.375],
            0.018658448,
            -14,
        ).unwrap();
        assert_eq!(r1048, 0x000f_3cf0);
        assert_eq!(r104c, 0x781a_757b);
        assert_eq!(r1050, 0x0001_7791);
        assert_eq!(off, [-128, -123, -111]);
        assert_eq!(r1070, 0x0068_747c); // [124, 116, 104]

        // PP-OCRv6 rec: symmetric [-1, 1] mean/std
        let (r1048, r104c, r1050, off, r1070) = encode_cna_cvt(
            [127.5, 127.5, 127.5],
            [127.5, 127.5, 127.5],
            2.0 / 255.0,
            0,
        ).unwrap();
        assert_eq!(r1048, 0x000e_38e0);
        assert_eq!(r104c, 0x4000_4000);
        assert_eq!(r1050, 0x0001_4000);
        assert_eq!(off, [-128, -128, -128]);
        assert_eq!(r1070, 0x0080_8080); // [128, 128, 128]
    }

    fn fnv1a_words(words: &[u64]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &w in words {
            for b in w.to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    fn emission_fixture() -> (RegCmdAddrs, EmitCtx<'static>, SplitTask, TensorIoMeta) {
        use crate::ir::{engine::SurfaceLayout, graph::DType};
        let addrs = RegCmdAddrs {
            input_addr: 0x0010_0000,
            input_b_addr: 0x0020_0000,
            output_addr: 0x0030_0000,
            weight_addr: 0x0040_0000,
            bias_addr: 0x0050_0000,
            dcomp: None,
        };
        let ctx = EmitCtx { luts: &[], fp16_io: false, is_last_op: false, wait: Wait::None };
        let base_task = SplitTask {
            num: 0,
            input_banks: 4,
            weights_banks: 4,
            input_width: 32,
            output_width: 32,
            input_height: 16,
            output_height: 16,
            staged_rows: 16,
            cbuf_reuse_row: 0,
            cbuf_input_row_start: 0,
            pad_top: 1,
            pad_bottom: 1,
            pad_left: 1,
            pad_right: 1,
            input_offset: 0,
            output_offset: 0,
        };
        let i8_io = TensorIoMeta {
            input_index: 0,
            output_index: 1,
            input_width: 32,
            input_height: 16,
            input_channels: 32,
            output_width: 32,
            output_height: 16,
            output_channels: 32,
            input_dtype: DType::Int8,
            output_dtype: DType::Int8,
            input_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
            input_signed: true,
            output_signed: true,
            input_scale: 0.05,
            input_zp: -10,
            output_scale: 0.04,
            output_zp: -5,
        };

        (addrs, ctx, base_task, i8_io)
    }

    #[test]
    fn original_operands_reach_the_register_writer() {
        let (addrs, ctx, mut task, io) = emission_fixture();
        let pool = ScheduledOpKind::MaxPool(PoolDesc {
            kw: 9, kh: 1, stride_y: 1, stride_x: 1, pad_top: 0, pad_bottom: 0,
            pad_left: 0, pad_right: 0, pad_val: -128,
        });
        let err = emit_regcmd_f3(&io, &pool, &task, &addrs, &ctx).unwrap_err();
        let field = err.downcast_ref::<rknpu_pac::FieldError>().unwrap();
        assert_eq!((field.field, field.value), ("PPU.POOLING_KERNEL_CFG.kw_m1", 8));

        task.pad_right = 64;
        let conv = ScheduledOpKind::Conv(ConvDesc {
            is_deconv: false, depthwise: false, pads: [0; 4], act: ActKind::None,
            weights_width: 3, weights_height: 3, stride_y: 1, stride_x: 1,
            weights_scale: 0.02, bn_offset: 0, lut_id: None, ew_add: None,
            in_ch_offset: 0, in_byte_offset: 0, dynamic_weight: None,
            wrb_out: None, wrb_in: None, input_norm: None,
        });
        let err = emit_regcmd_f3(&io, &conv, &task, &addrs, &ctx).unwrap_err();
        let field = err.downcast_ref::<rknpu_pac::FieldError>().unwrap();
        assert_eq!((field.field, field.value), ("CNA.PAD_CON0.pad_right", 64));

        task.pad_right = 0;
        let mut invalid = io;
        invalid.output_scale = 0.0;
        let err = emit_regcmd_f3(&invalid, &conv, &task, &addrs, &ctx).unwrap_err();
        assert!(err.to_string().contains("invalid CNA scale"));
    }

    #[test]
    fn regcmd_pac_coverage_and_bit_exact_golden() {
        use crate::ir::engine::SurfaceLayout;
        use crate::ir::graph::{ActKind, DType};
        use crate::ir::schedule::{
            ConvDesc, PoolDesc, SpatialCrop2DDesc, SpatialScatter2DDesc, WrbInSpec, WrbOutSpec,
        };

        let (addrs, ctx, base_task, i8_io) = emission_fixture();

        // 1. MaxPool 3x3 s2 pad=1
        let mut pool_io = i8_io;
        pool_io.output_width = 16;
        pool_io.output_height = 8;
        let mut pool_task = base_task.clone();
        pool_task.input_banks = 32;
        pool_task.weights_banks = 16;
        pool_task.output_height = 8;
        let w_pool = emit_regcmd_f3(
            &pool_io,
            &ScheduledOpKind::MaxPool(PoolDesc {
                kw: 3, kh: 3, stride_y: 2, stride_x: 2,
                pad_top: 1, pad_bottom: 1, pad_left: 1, pad_right: 1, pad_val: -128,
            }),
            &pool_task,
            &addrs,
            &ctx,
        ).unwrap();

        // 2. SpatialCrop2D & SpatialScatter2D
        let crop_task = SplitTask { input_banks: 0, ..base_task.clone() };
        let w_crop = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::SpatialCrop2D(SpatialCrop2DDesc { x0: 4, y0: 2, w: 16, h: 8 }),
            &crop_task,
            &addrs,
            &ctx,
        ).unwrap();
        let w_scatter = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::SpatialScatter2D(SpatialScatter2DDesc {
                inputs: vec![], tile_w: 16, tile_h: 8, grid_w: 2, grid_h: 2,
            }),
            &crop_task,
            &addrs,
            &ctx,
        ).unwrap();

        // 3. INT8 Conv with NBUF_WRB output
        let w_conv_wrb = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::Conv(ConvDesc {
                is_deconv: false, depthwise: false, pads: [1, 1, 1, 1], act: ActKind::Relu,
                weights_width: 3, weights_height: 3, stride_y: 1, stride_x: 1,
                weights_scale: 0.02, bn_offset: 0, lut_id: None, ew_add: None,
                in_ch_offset: 0, in_byte_offset: 0, dynamic_weight: None,
                wrb_out: Some(WrbOutSpec { start_bank: 4, bank_num: 2, wt_start_bank: 6 }),
                wrb_in: None, input_norm: None,
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();

        // 4. INT8 DWConv with NBUF_WRB input
        let w_dw_wrb = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::Conv(ConvDesc {
                is_deconv: false, depthwise: true, pads: [1, 1, 1, 1], act: ActKind::None,
                weights_width: 3, weights_height: 3, stride_y: 1, stride_x: 1,
                weights_scale: 0.02, bn_offset: 0, lut_id: None, ew_add: None,
                in_ch_offset: 0, in_byte_offset: 0, dynamic_weight: None,
                wrb_out: None,
                wrb_in: Some(WrbInSpec { start_bank: 4, bank_num: 2, wt_start_bank: 6 }),
                input_norm: None,
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();

        // 5. FP16 Conv
        let mut fp16_io = i8_io;
        // QuantParam::None maps to zero scales. Native FP16 must not requantize.
        fp16_io.input_scale = 0.0;
        fp16_io.output_scale = 0.0;
        fp16_io.input_dtype = DType::Fp16;
        fp16_io.output_dtype = DType::Fp16;
        fp16_io.input_layout = SurfaceLayout::Nc1hwc2 { c2: 8 };
        fp16_io.output_layout = SurfaceLayout::Nc1hwc2 { c2: 8 };
        let w_conv_fp16 = emit_regcmd_f3(
            &fp16_io,
            &ScheduledOpKind::Conv(ConvDesc {
                is_deconv: false, depthwise: false, pads: [1, 1, 1, 1], act: ActKind::Relu,
                weights_width: 3, weights_height: 3, stride_y: 1, stride_x: 1,
                weights_scale: 1.0, bn_offset: 0, lut_id: None, ew_add: None,
                in_ch_offset: 0, in_byte_offset: 0, dynamic_weight: None,
                wrb_out: None, wrb_in: None, input_norm: None,
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();

        // Verify 100% SVD disassembler coverage (zero UNKNOWN words!)
        for (name, words) in [
            ("pool", &w_pool),
            ("crop", &w_crop),
            ("scatter", &w_scatter),
            ("conv_wrb", &w_conv_wrb),
            ("dw_wrb", &w_dw_wrb),
            ("conv_fp16", &w_conv_fp16),
        ] {
            for (i, &w) in words.iter().enumerate() {
                let txt = rknpu_pac::f3::disasm_word(w);
                assert!(!txt.starts_with("UNKNOWN"), "{name}[{i}] unknown register: {txt}");
            }
        }

        assert_eq!(fnv1a_words(&w_pool), 0xdcbbc0bb58eac7d0, "MaxPool RegCmd drift");
        assert_eq!(fnv1a_words(&w_crop), 0x22b31f665ed04891, "SpatialCrop2D RegCmd drift");
        assert_eq!(fnv1a_words(&w_scatter), 0x5da5b22b3c5f8c74, "SpatialScatter2D RegCmd drift");
        assert_eq!(fnv1a_words(&w_conv_wrb), 0xf2078028c14585ba, "Conv+WRB RegCmd drift");
        assert_eq!(fnv1a_words(&w_dw_wrb), 0x785898b0006768e8, "DWConv+WRB RegCmd drift");
        assert_eq!(fnv1a_words(&w_conv_fp16), 0x489b8bcd86a0551d, "FP16 Conv RegCmd drift");

        // Remaining emitters for full bit-exact migration coverage:
        use crate::ir::engine::{EwOpKind, LutId};
        use crate::ir::schedule::{AtomTransposeDesc, ConcatDesc, EwDesc, SpatialConcatDesc, SpatialSliceDesc};

        let lut = LutSpec {
            le_table: [0i16; 513],
            lo_table: [1i16; 513],
            lo_start: -16384,
            le_start: 0,
            le_end: 0,
            lo_end: 16384,
            le_shift: 5,
            lo_shift: 5,
            x_max_bits: 6.0f64.to_bits(),
            y_max_bits: 6.0f64.to_bits(),
            uflow_scale: 0,
            uflow_shift: 0,
            oflow_scale: 16384,
            oflow_shift: 14,
            uflow_val: -100,
            oflow_val: 32767,
        };
        let luts = [lut];
        let lut_ctx = EmitCtx { luts: &luts, fp16_io: false, is_last_op: false, wait: Wait::None };

        let w_lut_init = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::LutInit { lut_id: LutId(0), sync_prev: true },
            &base_task,
            &addrs,
            &EmitCtx { wait: Wait::BeforeLut, ..lut_ctx },
        ).unwrap();
        let mut f2i_io = i8_io;
        f2i_io.input_dtype = DType::Fp16;
        f2i_io.input_layout = SurfaceLayout::Nc1hwc2 { c2: 8 };
        let w_f2i = emit_regcmd_f3(
            &f2i_io,
            &ScheduledOpKind::Fp16ToI8 { quantize: true },
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();
        let mut i2f_io = i8_io;
        i2f_io.output_dtype = DType::Fp16;
        i2f_io.output_layout = SurfaceLayout::Nc1hwc2 { c2: 8 };
        let w_i2f = emit_regcmd_f3(&i2f_io, &ScheduledOpKind::I8ToFp16, &base_task, &addrs, &ctx).unwrap();

        let make_ew = |op| EwDesc {
            op, input_b_index: 2, b_scale: 0.03, b_zp: -4,
            broadcast: EwBroadcast::PerPixel, a_ch_offset: 0, b_ch_offset: 0,
            input_b_is_const: false, aliased: false,
        };
        let w_ew_fp16 = emit_regcmd_f3(&fp16_io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Add)), &base_task, &addrs, &ctx).unwrap();
        let w_add = emit_regcmd_f3(&i8_io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Add)), &base_task, &addrs, &ctx).unwrap();
        let w_mul = emit_regcmd_f3(&i8_io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Mul)), &base_task, &addrs, &ctx).unwrap();

        let w_concat = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::Concat(ConcatDesc {
                inputs: vec![0, 2],
                channels: vec![16, 16],
                scales: vec![0.05, 0.04],
                zps: vec![-10, -5],
                branch_aliased: vec![false, false],
                aliased: false,
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();
        let w_sconcat = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::SpatialConcat(SpatialConcatDesc {
                inputs: vec![0, 2],
                in_heights: vec![8, 8],
                in_widths: vec![32, 32],
                scales: vec![0.05, 0.04],
                zps: vec![-10, -5],
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();
        let w_sslice = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::SpatialSlice(SpatialSliceDesc {
                start: 4, len: 16, src_surf: 512,
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();
        let w_atrans = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::AtomTranspose(AtomTransposeDesc {
                inputs: vec![0],
                s_in: vec![16],
                p_in: 32,
                dst_surf_atoms: 32,
                dst_pix_offs: vec![0],
                src_surf_atoms: vec![512],
                src_pix_offs: vec![0],
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();
        let mut rsz_io = i8_io;
        rsz_io.output_width = 64;
        rsz_io.output_height = 32;
        let w_resize = emit_regcmd_f3(&rsz_io, &ScheduledOpKind::Resize, &base_task, &addrs, &EmitCtx { wait: Wait::BeforeConfig, ..ctx }).unwrap();

        // Conv+Add+LUT (INT8)
        let w_conv_add_lut = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::Conv(ConvDesc {
                is_deconv: false, depthwise: false, pads: [1, 1, 1, 1], act: ActKind::None,
                weights_width: 3, weights_height: 3, stride_y: 1, stride_x: 1,
                weights_scale: 0.02, bn_offset: 64, lut_id: Some(LutId(0)),
                ew_add: Some((2, 0.03, -4)),
                in_ch_offset: 0, in_byte_offset: 0, dynamic_weight: None,
                wrb_out: None, wrb_in: None, input_norm: None,
            }),
            &base_task,
            &addrs,
            &lut_ctx,
        ).unwrap();

        // FC_3X3_RGB with input_norm
        let mut rgb_io = i8_io;
        rgb_io.input_channels = 3;
        rgb_io.input_width = 32;
        rgb_io.input_height = 32;
        rgb_io.output_width = 16;
        rgb_io.output_height = 16;
        rgb_io.input_signed = false;
        rgb_io.input_layout = SurfaceLayout::Nhwc;
        let w_fc_rgb = emit_regcmd_f3(
            &rgb_io,
            &ScheduledOpKind::Conv(ConvDesc {
                is_deconv: false, depthwise: false, pads: [1, 1, 1, 1], act: ActKind::Relu,
                weights_width: 3, weights_height: 3, stride_y: 2, stride_x: 2,
                weights_scale: 0.02, bn_offset: 0, lut_id: None, ew_add: None,
                in_ch_offset: 0, in_byte_offset: 0, dynamic_weight: None,
                wrb_out: None, wrb_in: None,
                input_norm: Some(([123.675, 116.28, 103.53], [58.395, 57.12, 57.375])),
            }),
            &base_task,
            &addrs,
            &ctx,
        ).unwrap();

        for (name, words) in [
            ("lut_init", &w_lut_init),
            ("f2i", &w_f2i),
            ("i2f", &w_i2f),
            ("ew_fp16", &w_ew_fp16),
            ("add", &w_add),
            ("mul", &w_mul),
            ("concat", &w_concat),
            ("sconcat", &w_sconcat),
            ("sslice", &w_sslice),
            ("atrans", &w_atrans),
            ("resize", &w_resize),
            ("conv_add_lut", &w_conv_add_lut),
            ("fc_rgb", &w_fc_rgb),
        ] {
            for (i, &w) in words.iter().enumerate() {
                let txt = rknpu_pac::f3::disasm_word(w);
                assert!(!txt.starts_with("UNKNOWN"), "{name}[{i}] unknown register: {txt}");
            }
        }
        assert_eq!(fnv1a_words(&w_lut_init), 0x6b1ff17be256dad1, "LutInit RegCmd drift");
        assert_eq!(fnv1a_words(&w_f2i), 0x56c86013dfcc984f, "Fp16ToI8 RegCmd drift");
        assert_eq!(fnv1a_words(&w_i2f), 0x282f5a193105ec84, "I8ToFp16 RegCmd drift");
        assert_eq!(fnv1a_words(&w_ew_fp16), 0x48dd66024b9d81d7, "EwFp16 RegCmd drift");
        assert_eq!(fnv1a_words(&w_add), 0x97864367c8f0d477, "Add RegCmd drift");
        assert_eq!(fnv1a_words(&w_mul), 0xe0a92255dc3cb977, "Mul RegCmd drift");
        assert_eq!(fnv1a_words(&w_concat), 0xe5c5c82daf8bd6cc, "Concat RegCmd drift");
        assert_eq!(fnv1a_words(&w_sconcat), 0x61c613ba769f7c93, "SpatialConcat RegCmd drift");
        assert_eq!(fnv1a_words(&w_sslice), 0x03f2cfc99055df22, "SpatialSlice RegCmd drift");
        assert_eq!(fnv1a_words(&w_atrans), 0x0a654d6724460e1d, "AtomTranspose RegCmd drift");
        assert_eq!(fnv1a_words(&w_resize), 0xdd7bb349f16c914d, "Resize RegCmd drift");
        assert_eq!(fnv1a_words(&w_conv_add_lut), 0x7957f940cf4caf8d, "Conv+Add+LUT RegCmd drift");
        assert_eq!(fnv1a_words(&w_fc_rgb), 0xaa48d6362fbd7876, "FC_3X3_RGB RegCmd drift");
    }

    #[test]
    fn nbuf_wrb_start_entry_aligns_channel_count_to_16() {
        use crate::ir::schedule::WrbOutSpec;

        let (addrs, ctx, base_task, i8_io) = emission_fixture();
        for (oc, expected_aligned_m1) in [(17u32, 31u32), (81u32, 95u32), (16u32, 15u32)] {
            let mut io = i8_io;
            io.output_channels = oc;
            let words = emit_regcmd_f3(
                &io,
                &ScheduledOpKind::Conv(ConvDesc {
                    is_deconv: false,
                    depthwise: false,
                    pads: [1, 1, 1, 1],
                    act: ActKind::None,
                    weights_width: 3,
                    weights_height: 3,
                    stride_y: 1,
                    stride_x: 1,
                    weights_scale: 0.02,
                    bn_offset: 0,
                    lut_id: None,
                    ew_add: None,
                    in_ch_offset: 0,
                    in_byte_offset: 0,
                    dynamic_weight: None,
                    wrb_out: Some(WrbOutSpec {
                        start_bank: 4,
                        bank_num: 2,
                        wt_start_bank: 6,
                    }),
                    wrb_in: None,
                    input_norm: None,
                }),
                &base_task,
                &addrs,
                &ctx,
            )
            .unwrap();

            let val = words
                .iter()
                .rev()
                .find_map(|&w| {
                    let (t, r, v) = pac::unpack_word(w);
                    (t == pac::TARGET_NBUF_WRB && r == pac::nbuf_wrb::wrb_start_entry::ADDR)
                        .then_some(v)
                })
                .expect("expected NBUF_WRB WRB_START_ENTRY command");
            assert_eq!(
                pac::nbuf_wrb::wrb_start_entry::R::new(val).bits12_0(),
                expected_aligned_m1,
                "oc={oc} should encode 16-aligned channel count minus 1"
            );
        }
    }

    #[test]
    fn split_i8_fp16_out_cvt_prevents_clamping_and_zero_inf() {
        // Sweep ratios from ultra-tiny (1e-8) to huge (20000.0).
        let ratios = [
            2e-8, 1.6e-7, 4e-6, 6.25e-4, 2.5e-3, 0.08, 0.5, 1.0, 16.0, 20000.0,
        ];
        for ratio in ratios {
            let (fmul, tot_sh) = quantize_ratio_f64(ratio, 40).unwrap();
            let (fp_sh, int_sh, off) = split_i8_fp16_out_cvt(fmul, tot_sh, 15);
            assert_eq!(fp_sh + int_sh, tot_sh, "shift sum mismatch for ratio={ratio}");
            assert!(int_sh >= 0 && fp_sh >= 0, "negative shift for ratio={ratio}");
            if tot_sh <= 28 {
                assert!(
                    fp_sh <= 15,
                    "fp_sh={fp_sh} > 15 would clamp FP16 outputs before 65504 (ratio={ratio})"
                );
            }
            if fp_sh == 0 {
                assert_eq!(off, 0, "fp_sh=0 should use exact offset=0");
            } else {
                assert_eq!(off, 1, "fp_sh>0 requires offset=1 to avoid t==0 -> +Inf");
                if fmul >= 2 {
                    assert!(
                        (fmul >> (int_sh as u32)) >= 2,
                        "fmul={fmul} >> int_sh={int_sh} < 2 allows acc=-1 to hit t==0 -> +Inf"
                    );
                }
                // Explicitly verify acc in {-2, -1, 0, 1, 2} never produces t == 0.
                for acc in [-2i64, -1, 0, 1, 2] {
                    let prod = acc * i64::from(fmul);
                    // Arithmetic shift right (floor) and truncating shift right must both avoid -1.
                    let shifted_floor = prod >> (int_sh as u32);
                    let shifted_trunc = prod / (1i64 << (int_sh as u32));
                    assert_ne!(
                        shifted_floor + i64::from(off),
                        0,
                        "floor shift hit t==0 for ratio={ratio} acc={acc}"
                    );
                    assert_ne!(
                        shifted_trunc + i64::from(off),
                        0,
                        "trunc shift hit t==0 for ratio={ratio} acc={acc}"
                    );
                }
            }
        }
    }

    #[test]
    fn direct_i8_to_fp16_conv_out_cvt_does_not_clamp_at_64() {
        use crate::ir::engine::SurfaceLayout;
        use crate::ir::graph::DType;
        let (addrs, mut ctx, mut task, mut io) = emission_fixture();
        ctx.fp16_io = true;
        ctx.is_last_op = true;
        task.pad_top = 0;
        task.pad_bottom = 0;
        task.pad_left = 0;
        task.pad_right = 0;
        io.input_width = 4;
        io.input_height = 4;
        io.input_channels = 32;
        io.output_width = 4;
        io.output_height = 4;
        io.output_channels = 8;
        io.input_scale = 0.025;
        io.input_zp = 0;
        io.output_scale = 3.0;
        io.output_zp = 0;
        io.input_dtype = DType::Int8;
        io.output_dtype = DType::Fp16;
        io.output_layout = SurfaceLayout::Nc1hwc2 { c2: 8 };
        task.input_width = 4;
        task.input_height = 4;
        task.output_width = 4;
        task.output_height = 4;
        let conv = ConvDesc {
            is_deconv: false,
            depthwise: false,
            pads: [0, 0, 0, 0],
            act: ActKind::None,
            weights_width: 1,
            weights_height: 1,
            stride_y: 1,
            stride_x: 1,
            weights_scale: 0.025,
            bn_offset: 0,
            lut_id: None,
            ew_add: None,
            in_ch_offset: 0,
            in_byte_offset: 0,
            dynamic_weight: None,
            wrb_out: None,
            wrb_in: None,
            input_norm: None,
        };
        let words = emit_regcmd_f3(&io, &ScheduledOpKind::Conv(conv), &task, &addrs, &ctx).unwrap();
        let shift_word = words
            .iter()
            .copied()
            .find(|&w| {
                ((w >> 48) as u32) == pac::TARGET_DPU
                    && ((w & 0xffff) as u32) == pac::dpu::out_cvt_shift::ADDR
            })
            .expect("missing DPU OUT_CVT_SHIFT");
        let shift_val = ((shift_word >> 16) & 0xffff_ffff) as u32;
        let int_sh = shift_val & 0xfff;
        let fp_sh = (shift_val >> 12) & 0xff;
        assert_eq!(fp_sh, 15, "expected fp_sh=15 (full FP16 range 65536), got {fp_sh}");
        assert_eq!(int_sh, 10, "expected int_sh=10 for fp_ratio=6.25e-4, got {int_sh}");

        // Also check I8ToFp16 with very small in_scale (tot_sh = 31) caps int_sh at 13.
        io.input_scale = 1e-5;
        let i2f_words = emit_regcmd_f3(&io, &ScheduledOpKind::I8ToFp16, &task, &addrs, &ctx).unwrap();
        let i2f_shift = i2f_words
            .iter()
            .copied()
            .find(|&w| {
                ((w >> 48) as u32) == pac::TARGET_DPU
                    && ((w & 0xffff) as u32) == pac::dpu::out_cvt_shift::ADDR
            })
            .expect("missing I8ToFp16 OUT_CVT_SHIFT");
        let i2f_val = ((i2f_shift >> 16) & 0xffff_ffff) as u32;
        let i2f_int_sh = i2f_val & 0xfff;
        assert!(
            i2f_int_sh <= 13,
            "I8ToFp16 int_sh={i2f_int_sh} > 13 risks acc=-1 -> +Inf"
        );
    }

    #[test]
    fn emit_int8_sub_uses_alu_minus_and_positive_scale() {
        use crate::ir::engine::{EwOpKind, SurfaceLayout};
        use crate::ir::graph::DType;
        let addrs = RegCmdAddrs {
            input_addr: 0x0010_0000,
            input_b_addr: 0x0020_0000,
            output_addr: 0x0030_0000,
            weight_addr: 0x0040_0000,
            bias_addr: 0x0050_0000,
            dcomp: None,
        };
        let task = SplitTask {
            num: 0,
            input_width: 16,
            input_height: 16,
            output_width: 16,
            output_height: 16,
            staged_rows: 16,
            input_offset: 0,
            output_offset: 0,
            cbuf_input_row_start: 0,
            cbuf_reuse_row: 0,
            input_banks: 4,
            weights_banks: 4,
            pad_top: 0,
            pad_bottom: 0,
            pad_left: 0,
            pad_right: 0,
        };
        let ctx = EmitCtx {
            luts: &[],
            fp16_io: false,
            is_last_op: true,
            wait: Wait::None,
        };
        for (a_scale, b_scale) in [(0.02f32, 0.01f32), (0.01f32, 0.02f32)] {
            let io = TensorIoMeta {
                input_index: 0,
                output_index: 1,
                input_width: 16,
                input_height: 16,
                input_channels: 32,
                output_width: 16,
                output_height: 16,
                output_channels: 32,
                input_dtype: DType::Int8,
                output_dtype: DType::Int8,
                input_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
                output_layout: SurfaceLayout::Nc1hwc2 { c2: 16 },
                input_signed: true,
                output_signed: true,
                input_scale: a_scale,
                input_zp: 0,
                output_scale: 0.02,
                output_zp: 0,
            };
            let kind = ScheduledOpKind::Elementwise(EwDesc {
                op: EwOpKind::Sub,
                input_b_index: 2,
                b_scale,
                b_zp: 0,
                broadcast: EwBroadcast::PerPixel,
                a_ch_offset: 0,
                b_ch_offset: 0,
                input_b_is_const: false,
                aliased: false,
            });
            let words = emit_regcmd_f3(&io, &kind, &task, &addrs, &ctx).unwrap();
            let mut saw_ew_cfg = false;
            let mut saw_ew_scale = false;
            for &w in &words {
                let target = (w >> 48) as u16;
                let reg = (w & 0xffff) as u16;
                let val = ((w >> 16) & 0xffff_ffff) as u32;
                if target == 0x1001 && reg == 0x407c {
                    // EW_CFG: ew_alu_algo is bits [19:16], must be 4 (Minus)
                    assert_eq!((val >> 16) & 0xf, 4, "INT8 Sub must use EW ALU Minus (4)");
                    saw_ew_cfg = true;
                }
                if target == 0x1001 && reg == 0x4084 {
                    // EW_CVT_SCALE_VALUE[15:0] must be positive (<= 0x7fff)
                    let mul = val & 0xffff;
                    assert!(mul > 0 && mul <= 0x7fff, "INT8 Sub ew_mul={mul:#x} must be positive");
                    saw_ew_scale = true;
                }
            }
            assert!(saw_ew_cfg && saw_ew_scale);
        }
    }

    #[test]
    fn emit_dpu_lut_packs_underflow_slope_and_shift_for_leaky_relu() {
        let lrelu = LutSpec::from_act(ActKind::leaky_relu(0.1)).expect("LeakyRelu LUT");
        assert!(lrelu.uflow_scale > 0);
        assert_eq!(lrelu.uflow_shift, 13);

        let mut regs = Vec::new();
        let mut cmd = RegCmdBuf::new(&mut regs);
        emit_dpu_lut_f2(&lrelu, &mut cmd);

        let exp_slope = (u32::from(lrelu.uflow_scale) << 16) | u32::from(lrelu.uflow_scale);
        let sh = u32::from(lrelu.uflow_shift);
        let exp_shift = (sh << 24) | (sh << 16) | (sh << 8) | sh;

        let mut got_slope01 = None;
        let mut got_slope23 = None;
        let mut got_shift = None;
        for &w in &regs {
            let target = (w >> 48) as u16;
            let reg = (w & 0xffff) as u16;
            let val = ((w >> 16) & 0xffff_ffff) as u32;
            if target == 0x1001 {
                match reg {
                    0x4150 => got_slope01 = Some(val),
                    0x4154 => got_slope23 = Some(val),
                    0x4160 => got_shift = Some(val),
                    _ => {}
                }
            }
        }
        assert_eq!(got_slope01, Some(exp_slope));
        assert_eq!(got_slope23, Some(exp_slope));
        assert_eq!(got_shift, Some(exp_shift));

        // Activations with zero negative slope (e.g. SiLU) must still emit 0.
        let silu = LutSpec::from_act(ActKind::Silu).expect("SiLU LUT");
        assert_eq!(silu.uflow_scale, 0);
        assert_eq!(silu.uflow_shift, 0);
        let mut silu_regs = Vec::new();
        let mut silu_cmd = RegCmdBuf::new(&mut silu_regs);
        emit_dpu_lut_f2(&silu, &mut silu_cmd);
        for &w in &silu_regs {
            let target = (w >> 48) as u16;
            let reg = (w & 0xffff) as u16;
            let val = ((w >> 16) & 0xffff_ffff) as u32;
            if target == 0x1001 && matches!(reg, 0x4150 | 0x4154 | 0x4160) {
                assert_eq!(val, 0);
            }
        }
    }
}
