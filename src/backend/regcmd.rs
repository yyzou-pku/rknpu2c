//! Pure Rust RV1126B / RK3576 (RKNPU F2/F3) 64-bit RegCmd hardware emitter.

use crate::backend::coefs::{align_up, coef_table_bytes, scale_table_bytes};
use crate::backend::task_split::{SplitTask, FEATURE_ATOMIC_SIZE};
use crate::ir::engine::{EwBroadcast, LutSpec};
use crate::ir::graph::ActKind;
use crate::ir::schedule::{
    is_fc_3x3_rgb, is_fc_4x4_rgb, AtomTransposeDesc, ConcatDesc, ConvDesc, EwDesc, PoolDesc,
    ScheduledOpKind, SpatialConcatDesc, SpatialSliceDesc, TensorIoMeta,
};

use rknpu_pac::f3::{self as pac, RegCmdBuf};

// ---------------------------------------------------------------------------
// Hardware target IDs & global command opcodes (sourced from rknpu-pac::f3)
// ---------------------------------------------------------------------------
pub(crate) use pac::{TARGET_GLOBAL, TARGET_PC, TARGET_PC_SYNC};

pub(crate) const REG_GLOBAL_OP_EN: u32 = pac::global::operation_enable::ADDR;
pub(crate) const REG_PC_BASE_ADDR: u32 = pac::pc::base_address::ADDR;
pub(crate) const REG_PC_REG_AMOUNTS: u32 = pac::pc::register_amounts::ADDR;

/// Global op-enable bitmasks (`GLOBAL.OPERATION_ENABLE`, `0x0008`).
pub(crate) const GLOBAL_OP_DPU_RDMA: u32 = pac::global::operation_enable::W::reset()
    .with_dpu_en(true)
    .with_dpu_rdma_en(true)
    .raw();
pub(crate) const GLOBAL_OP_CONV_ALL: u32 = pac::global::operation_enable::W::reset()
    .with_cna_en(true)
    .with_core_en(true)
    .with_dpu_en(true)
    .with_dpu_rdma_en(true)
    .raw();
pub(crate) const GLOBAL_OP_PPU_RDMA: u32 = pac::global::operation_enable::W::reset()
    .with_ppu_en(true)
    .with_ppu_rdma_en(true)
    .raw();
pub(crate) const GLOBAL_OP_NBUF_WRB: u32 = pac::global::operation_enable::W::reset()
    .with_nbuf_wrb_en(true)
    .raw();

/// Task completion IRQ masks (`PC.INTERRUPT_MASK`) & clear mask (`0x0024[16:0]`).
pub(crate) const IRQ_MASK_DPU: u32 = 0x0300; // DPU completion IRQ bits [9:8]
pub(crate) const IRQ_MASK_PPU: u32 = 0x0C00; // PPU + PPU_RDMA completion IRQ bits [11:10]
pub(crate) const PC_INT_CLEAR_ALL: u32 = 0x1_FFFF;

// ---------------------------------------------------------------------------
// Decoded PAC const builders & numeric limits (compile-time checked)
// ---------------------------------------------------------------------------
/// `CNA.CONV_CON2` `[13:0]` `feature_grains` (CBUF pre-buffer row count).
const CNA_FEATURE_GRAINS_NORMAL: u32 = 0x0000_0fff;
const CNA_FEATURE_GRAINS_FC: u32 = 0x0000_3fff;

/// `CNA.CBUF_BANK_CFG` (`0x1018`) bank partition presets.
const CNA_BANK_PART_NORMAL: u32 = pac::cna::cbuf_bank_cfg::W::reset()
    .with_bits30_28(4)
    .with_bits15_8(4)
    .with_bits7_0(4)
    .raw();
const CNA_BANK_PART_SPLIT_OR_DW: u32 = pac::cna::cbuf_bank_cfg::W::reset()
    .with_bits30_28(4)
    .with_bits15_8(5)
    .with_bits7_0(5)
    .raw();
const CNA_BANK_PART_REUSE_FLAG: u32 = pac::cna::cbuf_bank_cfg::W::reset()
    .with_reuse_flag(true)
    .raw();

/// `CNA.CBUF_CON0` (`0x1038`) & `CNA.CBUF_WT_ADDR` (`0x1040`).
const CNA_CBUF_CON0_BASE: u32 = pac::cna::cbuf_con0::W::reset().with_data_bank(7).raw();
const CNA_CBUF_CON0_WT_REUSE: u32 = pac::cna::cbuf_con0::W::reset().with_weight_reuse(true).raw();
const CNA_CBUF_ADDR_NORMAL: u32 = pac::cna::cbuf_wt_addr::W::reset().with_wt_start_bank(4).raw();
const CNA_CBUF_ADDR_SPLIT_OR_DW: u32 = pac::cna::cbuf_wt_addr::W::reset().with_wt_start_bank(5).raw();

/// `CNA.DMA_CON0` (`0x108c`): Burst16 for both feature and weight DMA.
const CNA_DMA_BURST16: u32 = pac::cna::dma_con0::W::reset()
    .with_weight_burst_len(15)
    .with_data_burst_len(15)
    .raw();

/// `CORE.MISC_CFG` (`0x3018`).
const CORE_MISC_CFG_NORMAL: u32 = pac::core::misc_cfg::W::reset()
    .with_bit28(true)
    .with_qd_en(true)
    .raw();
const CORE_MISC_CFG_DW: u32 = pac::core::misc_cfg::W::reset()
    .with_bit28(true)
    .with_bit3(true)
    .with_dw_en(true)
    .raw();
const CORE_MISC_CFG_FC_4X4: u32 = pac::core::misc_cfg::W::reset()
    .with_bit28(true)
    .with_bit7(true)
    .with_qd_en(true)
    .raw();
const CORE_MISC_CFG_FP16_1CH: u32 = pac::core::misc_cfg::W::reset()
    .with_bit28(true)
    .with_proc_precision(pac::core::misc_cfg::Precision::Fp16)
    .with_bit7(true)
    .raw();

/// `DPU.FEATURE_MODE_CFG` (`0x400c`).
const DPU_FEAT_FLY_WDMA: u32 = pac::dpu::feature_mode_cfg::W::reset()
    .with_output_mode(2)
    .with_bit0(true)
    .raw();
const DPU_FEAT_CONV_NORMAL: u32 = pac::dpu::feature_mode_cfg::W::reset()
    .with_tp_en(true)
    .with_output_mode(2)
    .raw();
const DPU_FEAT_CONV_NORMAL_WRB: u32 = pac::dpu::feature_mode_cfg::W::reset()
    .with_tp_en(true)
    .with_output_mode(1)
    .raw();
const DPU_FEAT_CONV_DW: u32 = pac::dpu::feature_mode_cfg::W::reset()
    .with_tp_en(true)
    .with_conv_mode(1)
    .with_output_mode(2)
    .raw();
const DPU_FEAT_CONV_DW_WRB: u32 = pac::dpu::feature_mode_cfg::W::reset()
    .with_tp_en(true)
    .with_conv_mode(1)
    .with_output_mode(1)
    .raw();

/// `DPU.DATA_FORMAT` (`0x4010`).
const DPU_FMT_I8_TO_I8: u32 = pac::dpu::data_format::W::reset().raw();
const DPU_FMT_FP16_TO_I8: u32 = pac::dpu::data_format::W::reset()
    .with_bits2_0(pac::dpu::data_format::DpuPrecision::Fp16)
    .raw();
const DPU_FMT_I8_TO_FP16: u32 = pac::dpu::data_format::W::reset()
    .with_bits31_29(pac::dpu::data_format::DpuPrecision::Fp16)
    .raw();
const DPU_FMT_FP16_TO_FP16: u32 = pac::dpu::data_format::W::reset()
    .with_bits31_29(pac::dpu::data_format::DpuPrecision::Fp16)
    .with_bits2_0(pac::dpu::data_format::DpuPrecision::Fp16)
    .raw();

/// `DPU.WDMA_SIZE_0` (`0x4030`) low-16-bit burst/atom config.
const DPU_WDMA_BURST16: u32 = pac::dpu::wdma_size_0::W::reset()
    .with_wdma_burst_len(15)
    .raw();
const DPU_WDMA_RESIZE: u32 = pac::dpu::wdma_size_0::W::reset()
    .with_wdma_burst_len(7)
    .raw();
const DPU_WDMA_CONV_NORMAL: u32 = pac::dpu::wdma_size_0::W::reset()
    .with_wdma_burst_len(7)
    .with_bit4(true)
    .raw();
const DPU_WDMA_CONV_DW: u32 = pac::dpu::wdma_size_0::W::reset()
    .with_wdma_burst_len(3)
    .with_bit4(true)
    .raw();

/// `DPU.BS_CFG` (`0x4038`) & `DPU.BS_MUL_CFG` (`0x4044`) standard bypass/ext configs.
const DPU_BS_CFG_BYPASS: u32 = pac::dpu::bs_cfg::W::reset()
    .with_bs_mul_bypass(true)
    .with_bs_alu_src(true)
    .with_bs_alu_bypass(true)
    .with_bs_bypass(true)
    .raw();
const DPU_BS_MUL_CFG_BYPASS: u32 = pac::dpu::bs_mul_cfg::W::reset()
    .with_bs_mul_bypass_ext(true)
    .raw();
const DPU_BS_MUL_CFG_EXT: u32 = pac::dpu::bs_mul_cfg::W::reset()
    .with_bs_mul_bypass_ext(false)
    .with_bs_mul_prelu(true)
    .raw();

/// Signed 32-bit clip bounds (`0x4048..0x40a8`).
const DPU_CLIP_MIN_I32: u32 = i32::MIN as u32;
const DPU_CLIP_MAX_I32: u32 = i32::MAX as u32;

/// `DPU.OUT_CVT_SCALE` (`0x40b0`) flags.
const DPU_OUT_CVT_SCALE_EN: u32 = pac::dpu::out_cvt_scale::W::from_raw(0)
    .with_bit16(true)
    .raw();
const DPU_OUT_CVT_SCALE_ID: u32 = pac::dpu::out_cvt_scale::W::from_raw(0)
    .with_bit16(true)
    .with_bits15_0(1)
    .raw();

/// `DPU` LUT (`0x4100..0x4194`) standard access & domain configs.
const DPU_LUT_WRITE_LE: u32 = pac::dpu::lut_access_cfg::W::from_raw(0)
    .with_lut_access_type(true)
    .with_lut_table_id(false)
    .raw();
const DPU_LUT_WRITE_LO: u32 = pac::dpu::lut_access_cfg::W::from_raw(0)
    .with_lut_access_type(true)
    .with_lut_table_id(true)
    .raw();
const DPU_LUT_CFG_INIT_F3: u32 = pac::dpu::lut_cfg::W::from_raw(0)
    .with_lut_table_mask(0xff)
    .raw();
const DPU_LUT_CFG_EXPAND_F3: u32 = pac::dpu::lut_cfg::W::from_raw(0)
    .with_lut_mode(2)
    .with_lut_oflow_priority(true)
    .with_lut_uflow_priority(true)
    .raw();
const DPU_LUT_INFO_SHIFT5: u32 = pac::dpu::lut_info::W::from_raw(0)
    .with_lut_lo_index_select(5)
    .with_lut_le_index_select(5)
    .raw();
const DPU_LUT_DOMAIN_MIN: u32 = (-16384i32) as u32;
const DPU_LUT_DOMAIN_MAX: u32 = 16384u32;

/// `DPU_RDMA` & `PPU_RDMA` decoded standard configs.
const RDMA_BRDMA_ALU_MUL_TRT: u32 = pac::dpu_rdma::brdma_cfg::W::reset()
    .with_brdma_data_use(0b1101)
    .raw();
const RDMA_NRDMA_ALU_MUL_TRT: u32 = pac::dpu_rdma::nrdma_cfg::W::reset()
    .with_nrdma_data_use(0b1101)
    .raw();
const RDMA_ERDMA_DISABLE: u32 = pac::dpu_rdma::erdma_cfg::W::reset()
    .with_erdma_disable(true)
    .raw();
const RDMA_FEAT_FLY_I8: u32 = pac::dpu_rdma::feature_mode_cfg::W::reset()
    .with_bit3(true)
    .with_flying_mode(true)
    .raw();
const PPU_RDMA_MISC_I8: u32 = pac::ppu_rdma::rdma_cfg::W::reset().with_bits6_4(4).raw();

/// Untouched RV1126B `[F3-EXT]` register presets containing undocumented F3 bits
/// (kept verbatim pending dedicated silicon bitfield investigation).
mod f3_presets {
    pub(super) const CNA_CONV_CON1_FC_FP16_1CH: u32 = 0x2020_8122; // tight 1ch FP16 first-conv
    pub(super) const CNA_CONV_CON1_FC_RGB_I8: u32 = 0x2000_a006; // tight 3ch INT8 RGB first-conv
    pub(super) const CNA_CONV_CON1_FC_4X4_RGB: u32 = 0x2000_a002; // tight 3ch 4x4 s4 first-conv

    pub(super) const DPU_BS_CFG_SCALAR_BRDMA: u32 = 0x0010_0012; // Add/Mul/Concat scalar BRDMA
    pub(super) const DPU_BS_CFG_CONV_NORMAL: u32 = 0x0012_0080; // per-ch ALU+MUL from BRDMA
    pub(super) const DPU_BS_CFG_CONV_DW: u32 = 0x0010_0092; // DW/FP16 conv BS config

    pub(super) const DPU_BS_OW_CFG_BYPASS_F3: u32 = 0x0002_0000; // od_bypass=1
    pub(super) const DPU_BS_OW_CFG_FP16_1CH: u32 = 0x0002_1111;
    pub(super) const DPU_BS_OW_CFG_CONV_ALIGN32: u32 = 0x8001_1111;
    pub(super) const DPU_BS_OW_CFG_CONV_ALIGN16: u32 = 0x8001_1011;
    pub(super) const DPU_BS_OW_CFG_CONV_DW_BASE: u32 = 0x0001_3033;

    pub(super) const DPU_BN_CFG_BYPASS_F3: u32 = 0x0000_0903;
    pub(super) const DPU_BN_CFG_RELU_F3: u32 = 0x0000_0902;
    pub(super) const DPU_BN_CFG_LUT_F3: u32 = 0x0000_0020;

    pub(super) const DPU_EW_CFG_BYPASS_F3: u32 = 0x0100_41c1;
    pub(super) const DPU_EW_CFG_LUT_F3: u32 = 0x0100_4140; // clears [0] ew_bypass & [7] ew_lut_bypass
    pub(super) const DPU_EW_CFG_ADD_F3: u32 = 0x8002_c0c0; // EW ALU Add, [31]=1 Add-first
    pub(super) const DPU_EW_CFG_MAX_F3: u32 = 0x8000_c0c0; // EW ALU Max, [31]=1
    pub(super) const DPU_EW_CFG_MUL_F3: u32 = 0x810f_4094; // EW MUL, [31]=1 Add-first

    pub(super) const DPU_F3_EXT_40C0_STANDALONE: u32 = 0x0444_0000;
    pub(super) const DPU_F3_EXT_40C0_CONV: u32 = 0x0444_0100;
    pub(super) const DPU_F3_EXT_40D0_DEFAULT: u32 = 0x0040_ffff;

    pub(super) const RDMA_BRDMA_FP16_BIAS: u32 = 0x0000_0100;
    pub(super) const RDMA_BRDMA_CONV_NORMAL: u32 = 0x0000_0710;
    pub(super) const RDMA_BRDMA_CONV_DW: u32 = 0x0000_0510;

    pub(super) const RDMA_ERDMA_DISABLE_CONV: u32 = 0x0000_0041;
    pub(super) const RDMA_ERDMA_I8_PIX_F3: u32 = 0x4000_0044;
    pub(super) const RDMA_ERDMA_I8_CH_F3: u32 = 0x0000_0044;
    pub(super) const RDMA_ERDMA_I8_CH_BY_PIX_F3: u32 = 0x8000_0044;
    pub(super) const RDMA_ERDMA_FP16_PIX_F3: u32 = 0x4000_0048;

    pub(super) const RDMA_FEAT_FLY_FP16_SINGLE: u32 = 0x0001_0049;
    pub(super) const RDMA_FEAT_FLY_FP16_COMB: u32 = 0x0001_0149;
    pub(super) const RDMA_FEAT_FLY_RESIZE: u32 = 0x0002_0009;
    pub(super) const RDMA_FEAT_CONV_NORMAL: u32 = 0x4000_0010;
    pub(super) const RDMA_FEAT_CONV_DW: u32 = 0x4000_0012;
    pub(super) const RDMA_FEAT_CONV_FP16: u32 = 0x4001_0050;

    pub(super) const RDMA_RESIZE_DUPLICATE_MAP: u32 = 0x0000_1249;
}
use f3_presets::*;

#[inline]
pub(crate) fn cna_entries_per_slice(in_w: u32, in_c: u32) -> u32 {
    const ATOMICS_PER_UNIT: u32 = 4;
    let total = in_c.div_ceil(FEATURE_ATOMIC_SIZE);
    let last = total % ATOMICS_PER_UNIT;
    (total / ATOMICS_PER_UNIT) * in_w
        + if last == 3 { in_w } else { (last * in_w).div_ceil(ATOMICS_PER_UNIT) }
}


#[inline]
fn cvt_round(scale_bits: u32) -> u32 {
    (scale_bits >> 8) & 1
}

/// Quantize a positive f32 scale into `(cvt_scale, shift)` such that
/// `scale ≈ cvt_scale / 2^(shift - 1)` with `cvt_scale ∈ [16384, 32767]` and `shift >= 1`.
#[inline]
fn quantize_conv_scale(conv_scale: f32) -> (u32, u32) {
    let scale_bits = conv_scale.to_bits();
    let exp = (scale_bits >> 23) & 0xff;
    let mut shift = (127i32 + 31 - 32 - (exp as i32) + 16).max(1) as u32;
    // Explicitly restore the IEEE-754 implicit leading 1 at bit 14 (0x4000) before rounding,
    // avoiding a 2x error when exp is even and mantissa top-14 bits carry out of 0x3fff.
    let mut cvt_scale = (((scale_bits >> 9) & 0x3fff) | 0x4000) + cvt_round(scale_bits);
    if cvt_scale > 0x7fff {
        cvt_scale = 1 << 14;
        shift = shift.saturating_sub(1).max(1);
    }
    (cvt_scale, shift)
}

/// Quantize a positive f64 ratio into `(mul, shift)` with `mul ∈ [0, 32767]` and `shift ∈ [0, max_shift]`.
#[inline]
fn quantize_ratio_f64(ratio: f64, max_shift: i32) -> (u32, i32) {
    let mut sh: i32 = 0;
    while sh < max_shift && ratio * ((1u64 << sh) as f64) < 16384.0 {
        sh += 1;
    }
    while sh > 0 && ratio * ((1u64 << sh) as f64) >= 32768.0 {
        sh -= 1;
    }
    let mul = ((ratio * ((1u64 << sh) as f64)).round() as u32).min(0x7fff);
    (mul, sh)
}

/// Encode `0x1014` (`CNA_CONV_CON3`) for normal conv or ConvTranspose (`[13:11]=sy-1, [10:8]=sx-1, [5:3]=1, [2:0]=1`).
#[inline]
fn encode_cna_stride(is_deconv: bool, sx: u32, sy: u32) -> u32 {
    if is_deconv {
        (((sy - 1) & 0x7) << 11) | (((sx - 1) & 0x7) << 8) | (1 << 3) | 1
    } else {
        ((sy & 0x7) << 3) | (sx & 0x7)
    }
}

#[derive(Clone, Copy)]
pub struct RegCmdAddrs {
    pub input_addr: u32,
    pub input_b_addr: u32,
    pub output_addr: u32,
    pub weight_addr: u32,
    pub bias_addr: u32,
}

#[derive(Clone, Copy)]
pub struct EmitCtx<'a> {
    pub luts: &'a [LutSpec],
    pub fp16_io: bool,
    pub is_last_op: bool,
}

fn emit_dpu_lut_f2(spec: &LutSpec, cmd: &mut RegCmdBuf<'_>) {
    cmd.dpu().lut_access_cfg_raw(0);
    cmd.dpu().lut_access_data_raw(0);
    cmd.dpu().lut_cfg_raw(DPU_LUT_CFG_EXPAND_F3);
    cmd.dpu().lut_info_raw(DPU_LUT_INFO_SHIFT5);
    cmd.dpu()
        .lut_lo_start_0_raw(DPU_LUT_DOMAIN_MIN)
        .lut_lo_start_1_raw(DPU_LUT_DOMAIN_MIN)
        .lut_lo_start_2_raw(DPU_LUT_DOMAIN_MIN)
        .lut_lo_start_3_raw(DPU_LUT_DOMAIN_MIN);
    cmd.dpu().lut_le_start_raw(0);
    cmd.dpu().lut_le_end_raw(0);
    cmd.dpu()
        .lut_lo_end_0_raw(DPU_LUT_DOMAIN_MAX)
        .lut_lo_end_1_raw(DPU_LUT_DOMAIN_MAX)
        .lut_lo_end_2_raw(DPU_LUT_DOMAIN_MAX)
        .lut_lo_end_3_raw(DPU_LUT_DOMAIN_MAX);
    cmd.dpu().lut_uflow_slope_01_raw(0);
    cmd.dpu().lut_uflow_slope_23_raw(0);
    cmd.dpu().lut_uflow_shift_raw(0);

    // Pack analytical overflow/underflow slope, shift, and boundary values from LutSpec.
    let of_sc = (spec.oflow_scale as u32) & 0xffff;
    let of_sh = (spec.oflow_shift as u32) & 0x1f;
    let uf_v = (spec.uflow_val as u16) as u32;
    let of_v = (spec.oflow_val as u16) as u32;

    cmd.dpu()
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

fn emit_lut_init(spec: &LutSpec, sync_prev: bool, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let mut cmd = RegCmdBuf::new(regs);
    let scratch_addr = addrs.output_addr;
    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(scratch_addr);
    cmd.dpu().dst_surf_stride_raw(1);
    cmd.dpu().data_cube_width_raw(0);
    cmd.dpu().data_cube_height_f3_raw(0);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(0x0000_000f);
    cmd.dpu().wdma_size_0_raw((0x000f << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(0);
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_BYPASS);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(DPU_BS_OW_CFG_BYPASS_F3);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_op_value_raw(0);
    cmd.dpu().ew_mul_op_value_raw(0);
    cmd.dpu().ew_op_value_ext_raw(0);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    // LUT config & SRAM registers (0x4100..0x4194) are single-buffered (not ping-ponged);
    // sync the previous task BEFORE touching any 0x41xx register.
    if sync_prev {
        cmd.pc_sync();
    }
    cmd.dpu().lut_access_cfg_raw(0);
    cmd.dpu().lut_access_data_raw(0);
    cmd.dpu().lut_cfg_raw(DPU_LUT_CFG_INIT_F3);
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
    cmd.dpu_rdma().data_cube_width_raw(0);
    cmd.dpu_rdma().data_cube_height_raw(0);
    cmd.dpu_rdma().data_cube_channel_raw(0x0000_000f);
    cmd.dpu_rdma().src_base_addr_raw(scratch_addr);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma()
        .src_dma_cfg_raw(0)
        .surf_notch_raw(0)
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);

    cmd.dpu().lut_access_cfg_raw(DPU_LUT_WRITE_LE);
    for &v in &spec.le_table {
        cmd.dpu().lut_access_data_raw((v as u16) as u32);
    }
    cmd.dpu().lut_access_cfg_raw(DPU_LUT_WRITE_LO);
    for &v in &spec.lo_table {
        cmd.dpu().lut_access_data_raw((v as u16) as u32);
    }
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_fp16_to_i8(
    io: &TensorIoMeta,
    quantize: bool,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) {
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
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_FP16_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(out_addr);
    cmd.dpu().dst_surf_stride_raw(surf);
    cmd.dpu().data_cube_width_raw(ow - 1);
    cmd.dpu().data_cube_height_f3_raw(oh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(eff_oc - 1);
    cmd.dpu().wdma_size_0_raw(((eff_oc - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(((oh - 1) << 16) | (ow - 1));
    // When quantize=true: BS multiplies FP16 by f16(1/out_scale), BN adds f32(out_zp).
    cmd.dpu().bs_cfg_raw(if quantize { 0x0000_0052 } else { DPU_BS_CFG_BYPASS });
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(0);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(if quantize { 0x0000_0920 } else { DPU_BN_CFG_BYPASS_F3 });
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(if quantize { 0 } else { io.output_zp as u32 });
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(ow - 1);
    cmd.dpu_rdma().data_cube_height_raw(oh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(eff_oc - 1);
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
        cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_FP16_PIX_F3);
        cmd.dpu_rdma().ew_base_addr_raw(erdma_addr);
        cmd.dpu_rdma().ew_surf_stride_raw(surf * 2);
        cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_FP16_COMB);
        cmd.dpu_rdma().src_dma_cfg_raw(0);
        cmd.dpu_rdma().surf_notch_raw(surf);
        cmd.dpu_rdma().f3_rdma_ext0_raw(0);
        cmd.dpu_rdma().f3_rdma_ext1_raw(surf);
    } else {
        // Bit 6 (0x40) enables NRDMA scalar BN fetch when quantize=true; without it DPU hangs waiting on NRDMA.
        cmd.dpu_rdma().erdma_cfg_raw(if quantize {
                RDMA_ERDMA_DISABLE | 0x40
            } else {
                RDMA_ERDMA_DISABLE
            });
        cmd.dpu_rdma().ew_base_addr_raw(0);
        cmd.dpu_rdma().ew_surf_stride_raw(0);
        cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_FP16_SINGLE);
        cmd.dpu_rdma().src_dma_cfg_raw(0);
        cmd.dpu_rdma().surf_notch_raw(0);
        cmd.dpu_rdma().f3_rdma_ext0_raw(0);
        cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    }
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_i8_to_fp16(io: &TensorIoMeta, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh, oc) = (io.output_width, io.output_height, io.output_channels);
    let surf = ow * oh;
    let in_scale = if io.input_scale > 0.0 {
        io.input_scale as f64
    } else {
        1.0
    };
    let (fmul, tot_sh) = quantize_ratio_f64(in_scale, 40);
    let fp_sh = tot_sh.min(14);
    let int_sh = tot_sh - fp_sh;

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_FP16);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr);
    cmd.dpu().dst_surf_stride_raw(surf);
    cmd.dpu().data_cube_width_raw(ow - 1);
    cmd.dpu().data_cube_height_f3_raw(oh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(oc - 1);
    cmd.dpu().wdma_size_0_raw(((oc - 1) << 16) | DPU_WDMA_RESIZE);
    cmd.dpu().wdma_size_1_f3_raw(((oh - 1) << 16) | (ow - 1));
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_BYPASS);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(DPU_BS_OW_CFG_FP16_1CH);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(0x0000_0920); // BN scalar add (-in_zp) from NRDMA
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(1); // F3 I8->FP16 requires 1 so exact zero (x == zp) converts to 0.0 instead of +Inf/NaN
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_EN | fmul);
    cmd.dpu().out_cvt_shift_raw((((fp_sh as u32) & 0xff) << 12) | ((int_sh as u32) & 0xfff));
    cmd.dpu().ew_op_value_0_raw(surf);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(ow - 1);
    cmd.dpu_rdma().data_cube_height_raw(oh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(oc - 1);
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr);
    cmd.dpu_rdma().brdma_cfg_raw(0);
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(0);
    cmd.dpu_rdma().nrdma_cfg_raw(0x0000_0002);
    cmd.dpu_rdma().bn_base_addr_raw(0);
    cmd.dpu_rdma().bn_coeff_addr_raw(addrs.bias_addr);
    cmd.dpu_rdma().erdma_cfg_raw(0x0000_0041);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_ew_fp16(io: &TensorIoMeta, ew: &EwDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh, oc) = (io.output_width, io.output_height, io.output_channels);
    let surf_stride = oh * ow;
    let ew_cfg = match ew.op {
        crate::ir::engine::EwOpKind::Mul => 0x010f_4194,
        crate::ir::engine::EwOpKind::Max => 0x0002_c0e0, // FP16 EW Max (ALU op=max)
        _ => 0x0002_c0c0,                                // FP16 EW Add
    };
    let (erdma_cfg, erdma_stride) = match ew.broadcast {
        EwBroadcast::PerPixel => (RDMA_ERDMA_FP16_PIX_F3, surf_stride),
        EwBroadcast::PerChannel => (0x0000_0048, 1),
        EwBroadcast::PerChannelByPixel => (0x8000_0048, surf_stride),
    };
    let a_addr = addrs.input_addr + task.input_offset + ew.a_ch_offset * 2 * surf_stride;
    let b_addr = match ew.broadcast {
        EwBroadcast::PerChannel => addrs.input_b_addr + ew.b_ch_offset * 2,
        _ => addrs.input_b_addr + task.input_offset + ew.b_ch_offset * 2 * surf_stride,
    };

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_FP16_TO_FP16);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf_stride);
    cmd.dpu().data_cube_width_raw(ow - 1);
    cmd.dpu().data_cube_height_f3_raw(oh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(oc - 1);
    cmd.dpu().wdma_size_0_raw(((oc - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(((oh - 1) << 16) | (ow - 1));
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_BYPASS);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(DPU_BS_OW_CFG_BYPASS_F3);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(ew_cfg);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(ow - 1);
    cmd.dpu_rdma().data_cube_height_raw(oh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(oc - 1);
    cmd.dpu_rdma().src_base_addr_raw(a_addr);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(erdma_cfg);
    cmd.dpu_rdma().ew_base_addr_raw(b_addr);
    cmd.dpu_rdma().ew_surf_stride_raw(erdma_stride);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_FP16_SINGLE);
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_add(io: &TensorIoMeta, ew: &EwDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh, oc) = (io.output_width, io.output_height, io.output_channels);
    let surf_stride = oh * ow;
    let is_sub = ew.op == crate::ir::engine::EwOpKind::Sub;
    let ew_cfg = match ew.op {
        crate::ir::engine::EwOpKind::Max => DPU_EW_CFG_MAX_F3,
        _ => DPU_EW_CFG_ADD_F3,
    };
    let (ew_scale_reg, common_scale) = if io.input_scale > ew.b_scale {
        let ratio_b = 16384.0 * ((ew.b_scale as f64) / (io.input_scale as f64));
        let (mul_b, sh_b) = quantize_ratio_f64(ratio_b, 31);
        let mul_bits = if is_sub {
            ((-(mul_b as i32)) as i16 as u16) as u32
        } else {
            mul_b
        };
        ((((sh_b as u32) & 0x3f) << 16) | mul_bits, io.input_scale as f64)
    } else {
        let base_mul = if is_sub {
            ((-16384i16) as u16) as u32
        } else {
            0x0000_4000u32
        };
        (base_mul, ew.b_scale as f64)
    };
    let out_ratio = common_scale / ((io.output_scale as f64) * 16384.0);
    let (out_mul, out_shift) = quantize_ratio_f64(out_ratio, 31);
    let (erdma_cfg, erdma_stride) = match ew.broadcast {
        EwBroadcast::PerPixel => (RDMA_ERDMA_I8_PIX_F3, surf_stride),
        EwBroadcast::PerChannel => (RDMA_ERDMA_I8_CH_F3, 1),
        EwBroadcast::PerChannelByPixel => (RDMA_ERDMA_I8_CH_BY_PIX_F3, surf_stride),
    };
    let a_addr = addrs.input_addr + task.input_offset + ew.a_ch_offset * surf_stride;
    let b_addr = match ew.broadcast {
        EwBroadcast::PerChannel => addrs.input_b_addr + ew.b_ch_offset,
        _ => addrs.input_b_addr + task.input_offset + ew.b_ch_offset * surf_stride,
    };

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf_stride);
    cmd.dpu().data_cube_width_raw(ow - 1);
    cmd.dpu().data_cube_height_f3_raw(oh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(oc - 1);
    cmd.dpu().wdma_size_0_raw(((oc - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(((oh - 1) << 16) | (ow - 1));
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_SCALAR_BRDMA);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(0);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(0);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(ew_cfg);
    // F3 0x4080[15:0] is a 16-bit signed offset; [31:16] is a separate hardware field.
    cmd.dpu().ew_cvt_offset_value_raw(((-ew.b_zp) as u32) & 0xffff);
    cmd.dpu().ew_cvt_scale_value_raw(ew_scale_reg);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(io.output_zp as u32);
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_EN | out_mul);
    cmd.dpu().out_cvt_shift_raw(out_shift as u32);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(ow - 1);
    cmd.dpu_rdma().data_cube_height_raw(oh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(oc - 1);
    cmd.dpu_rdma().src_base_addr_raw(a_addr);
    cmd.dpu_rdma().brdma_cfg_raw(RDMA_BRDMA_ALU_MUL_TRT);
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(addrs.bias_addr);
    cmd.dpu_rdma().nrdma_cfg_raw(0);
    cmd.dpu_rdma().bn_base_addr_raw(0);
    cmd.dpu_rdma().bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(erdma_cfg);
    cmd.dpu_rdma().ew_base_addr_raw(b_addr);
    cmd.dpu_rdma().ew_surf_stride_raw(erdma_stride);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_mul(io: &TensorIoMeta, ew: &EwDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let mut cmd = RegCmdBuf::new(regs);
    // Channel-wise broadcast Mul: A[1, C, H, W] * B[1, C, 1, 1] -> Y[1, C, H, W]
    let (ow, oh, oc) = (io.output_width, io.output_height, io.output_channels);
    let surf_stride = oh * ow;
    let out_ratio = ((io.input_scale as f64) * (ew.b_scale as f64)) / (io.output_scale as f64);
    let (out_mul, out_shift) = quantize_ratio_f64(out_ratio, 31);

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf_stride);
    cmd.dpu().data_cube_width_raw(ow - 1);
    cmd.dpu().data_cube_height_f3_raw(oh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(oc - 1);
    cmd.dpu().wdma_size_0_raw(((oc - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(((oh - 1) << 16) | (ow - 1));
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_SCALAR_BRDMA);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(0);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(0);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_MUL_F3);
    // F3 0x4080[15:0] is a 16-bit signed offset; [31:16] is a separate hardware field.
    cmd.dpu().ew_cvt_offset_value_raw(((-ew.b_zp) as u32) & 0xffff);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_op_value_raw(0);
    cmd.dpu().ew_mul_op_value_raw(0);
    cmd.dpu().ew_op_value_ext_raw(0);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(io.output_zp as u32);
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_EN | out_mul);
    cmd.dpu().out_cvt_shift_raw(out_shift as u32);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(ow - 1);
    cmd.dpu_rdma().data_cube_height_raw(oh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(oc - 1);
    let a_addr = addrs.input_addr + task.input_offset + ew.a_ch_offset * surf_stride;
    let b_addr = match ew.broadcast {
        EwBroadcast::PerChannel => addrs.input_b_addr + ew.b_ch_offset,
        _ => addrs.input_b_addr + task.input_offset + ew.b_ch_offset * surf_stride,
    };
    cmd.dpu_rdma().src_base_addr_raw(a_addr);
    cmd.dpu_rdma().brdma_cfg_raw(RDMA_BRDMA_ALU_MUL_TRT);
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(addrs.bias_addr);
    cmd.dpu_rdma().nrdma_cfg_raw(0);
    cmd.dpu_rdma().bn_base_addr_raw(0);
    cmd.dpu_rdma().bn_coeff_addr_raw(0);
    let (erdma_cfg, erdma_stride) = match ew.broadcast {
        EwBroadcast::PerPixel => (RDMA_ERDMA_I8_PIX_F3, surf_stride),
        EwBroadcast::PerChannel => (RDMA_ERDMA_I8_CH_F3, 1),
        EwBroadcast::PerChannelByPixel => (RDMA_ERDMA_I8_CH_BY_PIX_F3, surf_stride),
    };
    cmd.dpu_rdma().erdma_cfg_raw(erdma_cfg);
    cmd.dpu_rdma().ew_base_addr_raw(b_addr);
    cmd.dpu_rdma().ew_surf_stride_raw(erdma_stride);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(0);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_maxpool(io: &TensorIoMeta, pool: &PoolDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let iw = if task.input_banks > 0 { task.input_banks } else { io.input_width };
    let ow = if task.weights_banks > 0 { task.weights_banks } else { io.output_width };
    let ih = if task.input_height > 0 { task.input_height } else { io.input_height };
    let oh = if task.output_height > 0 { task.output_height } else { io.output_height };
    let (ic, oc) = (io.input_channels, io.output_channels);
    let kw = if pool.kw > 0 { pool.kw } else { 5 };
    let kh = if pool.kh > 0 { pool.kh } else { 5 };
    let sy = if pool.stride_y > 0 { pool.stride_y } else { 1 };
    let sx = if pool.stride_x > 0 { pool.stride_x } else { 1 };
    let pv = (pool.pad_val as u32) & 0x7ffff;
    let out_plane = io.output_height * io.output_width * 16;
    let in_line = io.input_width * 16;
    let in_plane = io.input_height * io.input_width * 16;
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
                .in_precision(0)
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
        .data_format_raw(out_plane)
        .misc_ctrl_raw(0);
    cmd.ppu_rdma()
        .cube_in_width(|w| w.bits12_0(iw - 1))
        .cube_in_height(|w| w.bits12_0(ih - 1))
        .cube_in_channel(|w| w.bits12_0(ic - 1))
        .src_base_addr_raw(addrs.input_addr + task.input_offset)
        .src_line_stride_raw(in_line)
        .src_surf_stride_raw(in_plane)
        .rdma_cfg_raw(PPU_RDMA_MISC_I8);
    cmd.global().operation_enable(|w| w.ppu_en(true).ppu_rdma_en(true));
}

fn emit_spatial_crop_2d(
    io: &TensorIoMeta,
    crop: &crate::ir::schedule::SpatialCrop2DDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) {
    let (full_iw, full_ih, c) = (io.input_width, io.input_height, io.input_channels);
    let (cw, ch) = (crop.w, crop.h);
    let sw = if task.input_banks > 0 { task.input_banks } else { cw };
    let in_off = (crop.y0 * full_iw + crop.x0) * 16 + task.input_offset;
    let in_line = full_iw * 16;
    let in_plane = full_ih * full_iw * 16;
    let out_plane = ch * cw * 16;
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
        .operation_mode_cfg(|w| w.pool_mode(1).rdma_en(true).in_precision(0).ow_skip(cw - sw))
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
        .data_format_raw(out_plane)
        .misc_ctrl_raw(0);
    cmd.ppu_rdma()
        .cube_in_width(|w| w.bits12_0(sw - 1))
        .cube_in_height(|w| w.bits12_0(ch - 1))
        .cube_in_channel(|w| w.bits12_0(c - 1))
        .src_base_addr_raw(addrs.input_addr + in_off)
        .src_line_stride_raw(in_line)
        .src_surf_stride_raw(in_plane)
        .rdma_cfg_raw(PPU_RDMA_MISC_I8);
    cmd.global().operation_enable(|w| w.ppu_en(true).ppu_rdma_en(true));
}

fn emit_spatial_scatter_2d(
    io: &TensorIoMeta,
    sc: &crate::ir::schedule::SpatialScatter2DDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) {
    let k = task.num;
    let wy = k / sc.grid_w;
    let wx = k % sc.grid_w;
    let (tw, th, c) = (sc.tile_w, sc.tile_h, io.output_channels);
    let sw = if task.input_banks > 0 { task.input_banks } else { tw };
    let (full_ow, full_oh) = (io.output_width, io.output_height);
    let out_off = (wy * th * full_ow + wx * tw) * 16 + task.output_offset;
    let in_line = tw * 16;
    let in_plane = th * tw * 16;
    let out_plane = full_oh * full_ow * 16;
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
                .in_precision(0)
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
        .data_format_raw(out_plane)
        .misc_ctrl_raw(0);
    cmd.ppu_rdma()
        .cube_in_width(|w| w.bits12_0(sw - 1))
        .cube_in_height(|w| w.bits12_0(th - 1))
        .cube_in_channel(|w| w.bits12_0(c - 1))
        .src_base_addr_raw(addrs.input_addr + task.input_offset)
        .src_line_stride_raw(in_line)
        .src_surf_stride_raw(in_plane)
        .rdma_cfg_raw(PPU_RDMA_MISC_I8);
    cmd.global().operation_enable(|w| w.ppu_en(true).ppu_rdma_en(true));
}

fn emit_concat(io: &TensorIoMeta, concat: &ConcatDesc, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let mut cmd = RegCmdBuf::new(regs);
    let (ow, oh) = (io.output_width, io.output_height);
    let k = task.num as usize;
    let c = concat.channels[k];
    let in_sc = *concat.scales.get(k).unwrap_or(&io.output_scale);
    let in_zp = *concat.zps.get(k).unwrap_or(&io.output_zp);
    let need_requant = (in_sc - io.output_scale).abs() > 1e-6 || in_zp != io.output_zp;
    let surf = oh * ow;

    // Note: DPU_BS_CFG_SCALAR_BRDMA uses scalar-broadcast BRDMA (one 64B slot per concat branch).
    let (out_zp_reg, out_mul_reg, out_sh_reg, bs_cfg, brdma_cfg, brdma_addr) = if need_requant {
        let ratio = (in_sc as f64) / (io.output_scale as f64);
        let (mul, sh) = quantize_ratio_f64(ratio, 31);
        (
            io.output_zp as u32,
            DPU_OUT_CVT_SCALE_EN | mul,
            sh as u32,
            DPU_BS_CFG_SCALAR_BRDMA,
            RDMA_BRDMA_ALU_MUL_TRT,
            addrs.bias_addr + (k as u32) * 64,
        )
    } else {
        (0u32, DPU_OUT_CVT_SCALE_ID, 0u32, DPU_BS_CFG_BYPASS, 0u32, 0u32)
    };

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(surf);
    cmd.dpu().data_cube_width_raw(ow - 1);
    cmd.dpu().data_cube_height_f3_raw(oh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(c - 1);
    cmd.dpu().wdma_size_0_raw(((c - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(((oh - 1) << 16) | (ow - 1));
    cmd.dpu().bs_cfg_raw(bs_cfg);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(if need_requant { 0 } else { DPU_BS_MUL_CFG_BYPASS });
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(if need_requant { 0 } else { DPU_BS_OW_CFG_BYPASS_F3 });
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(out_zp_reg);
    cmd.dpu().out_cvt_scale_raw(out_mul_reg);
    cmd.dpu().out_cvt_shift_raw(out_sh_reg);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(ow - 1);
    cmd.dpu_rdma().data_cube_height_raw(oh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(c - 1);
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma().brdma_cfg_raw(brdma_cfg);
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(brdma_addr);
    cmd.dpu_rdma()
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma()
        .src_dma_cfg_raw(0)
        .surf_notch_raw(0)
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_spatial_concat(
    io: &TensorIoMeta,
    sc: &SpatialConcatDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) {
    let mut cmd = RegCmdBuf::new(regs);
    let k = task.num as usize;
    let bw = sc.in_widths[k];
    let bh = sc.in_heights[k];
    let c = if task.input_banks > 0 {
        task.input_banks
    } else {
        io.output_channels
    };
    let dst_surf = io.output_height * io.output_width;
    let in_sc = *sc.scales.get(k).unwrap_or(&io.output_scale);
    let in_zp = *sc.zps.get(k).unwrap_or(&io.output_zp);
    let need_requant = (in_sc - io.output_scale).abs() > 1e-6 || in_zp != io.output_zp;

    let (out_zp_reg, out_mul_reg, out_sh_reg, bs_cfg, brdma_cfg, brdma_addr) = if need_requant {
        let ratio = (in_sc as f64) / (io.output_scale as f64);
        let (mul, sh) = quantize_ratio_f64(ratio, 31);
        (
            io.output_zp as u32,
            DPU_OUT_CVT_SCALE_EN | mul,
            sh as u32,
            DPU_BS_CFG_SCALAR_BRDMA,
            RDMA_BRDMA_ALU_MUL_TRT,
            addrs.bias_addr + (k as u32) * 64,
        )
    } else {
        (0u32, DPU_OUT_CVT_SCALE_ID, 0u32, DPU_BS_CFG_BYPASS, 0u32, 0u32)
    };

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(dst_surf);
    cmd.dpu().data_cube_width_raw(bw - 1);
    cmd.dpu().data_cube_height_f3_raw(bh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(c - 1);
    cmd.dpu().wdma_size_0_raw(((c - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(((bh - 1) << 16) | (bw - 1));
    cmd.dpu().bs_cfg_raw(bs_cfg);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(if need_requant { 0 } else { DPU_BS_MUL_CFG_BYPASS });
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(if need_requant { 0 } else { DPU_BS_OW_CFG_BYPASS_F3 });
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(out_zp_reg);
    cmd.dpu().out_cvt_scale_raw(out_mul_reg);
    cmd.dpu().out_cvt_shift_raw(out_sh_reg);
    cmd.dpu().ew_op_value_0_raw(dst_surf - bw * bh);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(bw - 1);
    cmd.dpu_rdma().data_cube_height_raw(bh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(c - 1);
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma().brdma_cfg_raw(brdma_cfg);
    cmd.dpu_rdma().bs_base_addr_raw(0);
    cmd.dpu_rdma().bs_coeff_addr_raw(brdma_addr);
    cmd.dpu_rdma()
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma()
        .src_dma_cfg_raw(0)
        .surf_notch_raw(0)
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_spatial_slice(
    io: &TensorIoMeta,
    ss: &SpatialSliceDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) {
    let mut cmd = RegCmdBuf::new(regs);
    let bw = ss.len;
    let bh = 1u32;
    let c = if task.input_banks > 0 {
        task.input_banks
    } else {
        io.output_channels
    };
    let dst_surf = bw * bh;
    let surf_notch = ss.src_surf.saturating_sub(bw * bh);

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(dst_surf);
    cmd.dpu().data_cube_width_raw(bw - 1);
    cmd.dpu().data_cube_height_f3_raw(bh - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(c - 1);
    cmd.dpu().wdma_size_0_raw(((c - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw(((bh - 1) << 16) | (bw - 1));
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_BYPASS);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(DPU_BS_OW_CFG_BYPASS_F3);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(0);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(bw - 1);
    cmd.dpu_rdma().data_cube_height_raw(bh - 1);
    cmd.dpu_rdma().data_cube_channel_raw(c - 1);
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(surf_notch);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(0);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_atom_transpose(
    at: &AtomTransposeDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    regs: &mut Vec<u64>,
) {
    let mut cmd = RegCmdBuf::new(regs);
    let k = task.num as usize;
    let s_in = at.s_in[k];
    let p_total = at.src_surf_atoms.get(k).copied().unwrap_or(at.p_in);
    let p_chunk = task.input_banks.max(1);
    let c_out = p_chunk * FEATURE_ATOMIC_SIZE;
    let dst_surf = at.dst_surf_atoms;
    let dst_addr = addrs.output_addr + task.output_offset + at.dst_pix_offs[k] * FEATURE_ATOMIC_SIZE;
    let src_addr = addrs.input_addr + task.input_offset;
    let line_notch = p_total.saturating_sub(1);
    let surf_notch = (-(((s_in.saturating_sub(1)) * p_total) as i32)) as u32;

    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(dst_addr);
    cmd.dpu().dst_surf_stride_raw(dst_surf);
    cmd.dpu().data_cube_width_raw(0);
    cmd.dpu().data_cube_height_f3_raw(s_in - 1);
    cmd.dpu().data_cube_notch_addr_raw(0);
    cmd.dpu().data_cube_channel_raw(c_out - 1);
    cmd.dpu().wdma_size_0_raw(((c_out - 1) << 16) | DPU_WDMA_BURST16);
    cmd.dpu().wdma_size_1_f3_raw((s_in - 1) << 16);
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_BYPASS);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(DPU_BS_OW_CFG_BYPASS_F3);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(dst_surf.saturating_sub(s_in));
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(0);
    cmd.dpu_rdma().data_cube_height_raw(s_in - 1);
    cmd.dpu_rdma().data_cube_channel_raw(c_out - 1);
    cmd.dpu_rdma().src_base_addr_raw(src_addr);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_I8);
    cmd.dpu_rdma().src_dma_cfg_raw(0);
    cmd.dpu_rdma().surf_notch_raw(surf_notch);
    cmd.dpu_rdma().f3_rdma_ext0_raw(0);
    cmd.dpu_rdma().f3_rdma_ext1_raw(0);
    cmd.dpu_rdma().f3_rdma_ext2_raw(line_notch);
    cmd.dpu_rdma().f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

fn emit_resize(io: &TensorIoMeta, task: &SplitTask, addrs: &RegCmdAddrs, regs: &mut Vec<u64>) {
    let mut cmd = RegCmdBuf::new(regs);
    let (iw, ih, ow) = (io.input_width, io.input_height, io.output_width);
    let scale = (ow / iw.max(1)).max(2);
    debug_assert!(matches!(scale, 2 | 4 | 8), "unsupported native Resize scale {scale}");
    let rep = scale - 1;
    let wdma_burst = ((16 / scale) - 1) << 8;
    let bs_ow_cfg = 0x0002_0000 | (rep * 0x111);
    let (dup_map_lo, dup_map_hi) = match scale {
        4 => (0x0000_16dbu32, 0x0u32),
        8 => (0x0000_1fffu32, 0x2u32),
        _ => (RDMA_RESIZE_DUPLICATE_MAP, 0x0u32),
    };
    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_FLY_WDMA);
    cmd.dpu().data_format_raw(DPU_FMT_I8_TO_I8);
    cmd.dpu().offset_pend_raw(0);
    cmd.dpu().dst_base_addr_raw(addrs.output_addr + task.output_offset);
    cmd.dpu().dst_surf_stride_raw(ow);
    cmd.dpu().data_cube_width_raw(ow - 1);
    cmd.dpu().data_cube_height_f3_raw(ih - 1);
    cmd.dpu().data_cube_notch_addr_raw(((rep * ow) << 16) | (rep * ow));
    cmd.dpu().data_cube_channel_raw(0x0000_000f);
    cmd.dpu().wdma_size_0_raw((0x000f << 16) | wdma_burst);
    cmd.dpu().wdma_size_1_f3_raw(((ih - 1) << 16) | (ow - 1));
    cmd.dpu().bs_cfg_raw(DPU_BS_CFG_BYPASS);
    cmd.dpu().bs_alu_cfg_raw(0);
    cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
    cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bs_ow_cfg_raw(bs_ow_cfg);
    cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().bn_cfg_raw(DPU_BN_CFG_BYPASS_F3);
    cmd.dpu().bn_clip2_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_alu_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
    cmd.dpu().ew_cvt_offset_value_raw(0);
    cmd.dpu().ew_cvt_scale_value_raw(1);
    cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
    cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
    cmd.dpu().out_cvt_offset_raw(0);
    cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
    cmd.dpu().out_cvt_shift_raw(0);
    cmd.dpu().ew_op_value_0_raw(rep * ow);
    cmd.dpu().ew_op_value_1_raw(0);
    cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_STANDALONE);
    cmd.dpu().f3_ext_cfg1_raw(0);
    cmd.dpu().f3_ext_cfg2_raw(0);
    cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
    cmd.dpu_rdma().data_cube_width_raw(iw - 1);
    cmd.dpu_rdma().data_cube_height_raw(ih - 1);
    cmd.dpu_rdma().data_cube_channel_raw(0x0000_0003);
    cmd.dpu_rdma().src_base_addr_raw(addrs.input_addr + task.input_offset);
    cmd.dpu_rdma()
        .brdma_cfg_raw(0)
        .bs_base_addr_raw(0)
        .bs_coeff_addr_raw(0)
        .nrdma_cfg_raw(0)
        .bn_base_addr_raw(0)
        .bn_coeff_addr_raw(0);
    cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE);
    cmd.dpu_rdma().ew_base_addr_raw(0);
    cmd.dpu_rdma().ew_surf_stride_raw(0);
    cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_FLY_RESIZE);
    cmd.dpu_rdma().src_dma_cfg_raw(dup_map_lo);
    cmd.dpu_rdma().surf_notch_raw(dup_map_hi);
    cmd.dpu_rdma()
        .f3_rdma_ext0_raw(0)
        .f3_rdma_ext1_raw(0)
        .f3_rdma_ext2_raw(0)
        .f3_rdma_ext3_raw(0);
    cmd.global().operation_enable_raw(GLOBAL_OP_DPU_RDMA);
}

/// Encode RV1126B hardware `CNA_CVT` registers (`0x1048..0x105c`) for 3-channel `uint8`
/// RGB/BGR input normalization: `q_i8[c] = ((u8[c] * scale[c]) >> trunc[c]) + offset[c]`
/// matching `(u8[c] - mean[c]) / (std[c] * input_scale) + input_zp` (`data_sign = 0`, unsigned).
pub(crate) fn encode_cna_cvt(
    mean: [f32; 3],
    std: [f32; 3],
    input_scale: f32,
    input_zp: i32,
) -> (u32, u32, u32, [i32; 3], u32) {
    let mut trunc = [0u32; 3];
    let mut sc = [0u16; 3];
    let mut off = [0i32; 3];
    let in_sc = (input_scale as f64).max(1e-12);
    for c in 0..3 {
        let s = (std[c] as f64).max(1e-12);
        let gain = 1.0 / (s * in_sc);
        if (gain - 1.0).abs() < 1e-4 {
            trunc[c] = 14;
            sc[c] = 0x4000;
        } else {
            let mut chosen_t = 0u32;
            let mut chosen_s = 1u16;
            for t in (0..=15u32).rev() {
                let v = (gain * ((1u64 << t) as f64)).round();
                if v >= 1.0 && v <= 32767.0 {
                    chosen_t = t;
                    chosen_s = v as u16;
                    break;
                }
            }
            trunc[c] = chosen_t;
            sc[c] = chosen_s;
        }
        let eff_gain = (sc[c] as f64) / ((1u64 << trunc[c]) as f64);
        off[c] = ((input_zp as f64) - (mean[c] as f64) * eff_gain).round() as i32;
    }
    // 0x1048: [0]=cvt_bypass(0), [1]=cvt_type(0: mul-then-add), [2]=round(0), [3]=data_sign(0: u8)
    let r1048 = ((trunc[2] & 0x3f) << 16) | ((trunc[1] & 0x3f) << 10) | ((trunc[0] & 0x3f) << 4);
    let r104c = ((sc[1] as u32) << 16) | (sc[0] as u32);
    let r1050 = (1u32 << 16) | (sc[2] as u32);
    // 0x1070: packed per-channel uint8 mean padding value `[0, mean[2], mean[1], mean[0]]`
    let m0 = (mean[0].round().clamp(0.0, 255.0) as u32) & 0xff;
    let m1 = (mean[1].round().clamp(0.0, 255.0) as u32) & 0xff;
    let m2 = (mean[2].round().clamp(0.0, 255.0) as u32) & 0xff;
    let r1070 = (m2 << 16) | (m1 << 8) | m0;
    (r1048, r104c, r1050, off, r1070)
}

fn emit_conv_normal(
    io: &TensorIoMeta,
    conv: &ConvDesc,
    task: &SplitTask,
    addrs: &RegCmdAddrs,
    ctx: &EmitCtx<'_>,
    regs: &mut Vec<u64>,
) {
    let mut cmd = RegCmdBuf::new(regs);
    let inw = task.input_width;
    let ow = task.output_width;
    let kw = conv.weights_width;
    let kh = conv.weights_height;
    let sx = conv.stride_x;
    let sy = conv.stride_y;
    let is_deconv = conv.is_deconv;
    let ic = align_up(io.input_channels as usize, FEATURE_ATOMIC_SIZE as usize) as u32;
    let oc = io.output_channels;
    let dw = conv.depthwise;
    let full_inh = io.input_height;
    let full_oh = io.output_height;
    let win_orows = task.output_height;
    let win_irows = task.input_height;
    let stg_irows = if task.staged_rows > 0 { task.staged_rows } else { win_irows };
    let capped = win_orows < full_oh;
    let wnum = task.num;
    let surf = cna_entries_per_slice(inw, ic);
    let wbpk = if dw { kh * kw * ic / 8 } else { ic * kh * kw * 2 };
    let k_word = ((kw - 1) << 8) | (kh - 1);
    let reuse = if wnum > 0 { task.cbuf_reuse_row * surf } else { 0 };
    let dpu_lines = win_orows - 1;
    let feature_addr =
        addrs.input_addr + task.input_offset + conv.in_byte_offset + conv.in_ch_offset * inw * full_inh;
    let output_addr = addrs.output_addr + task.output_offset;
    let weight_addr = addrs.weight_addr;
    let bias_addr = addrs.bias_addr;

    let conv_scale = (io.input_scale * conv.weights_scale) / io.output_scale;
    let (cvt_scale, shift) = quantize_conv_scale(conv_scale);
    let out_offset = if io.output_signed { io.output_zp } else { io.output_zp - 0x80 };

    cmd.cna().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.core().s_pointer(|w| {
        w.pointer_pp_en(true)
            .executer_pp_en(true)
            .pointer_pp_mode(true)
    });
    cmd.dpu().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));
    cmd.dpu_rdma().s_pointer(|w| w.pointer_pp_en(true).executer_pp_en(true).pointer_pp_mode(true));

    let fc_fp16_1ch = ctx.fp16_io && !is_deconv && !dw && io.input_channels == 1 && kw == 3 && kh == 3 && sx == 2 && sy == 2;
    if fc_fp16_1ch {
        let oc_pad = align_up(oc as usize, 16) as u32;
        let wt_bytes = 9 * oc_pad * 8;
        let wt_entries = wt_bytes / 16;
        let in_units = inw / 8;
        let surf_atoms = in_units * win_irows;
        let do_relu = conv.act == ActKind::Relu;
        let pad_reg = ((task.pad_right & 0x3f) << 24)
            | ((task.pad_bottom & 0x3f) << 16)
            | ((task.pad_left & 0x3f) << 8)
            | (task.pad_top & 0x3f);

        cmd.cna().conv_con1_raw(CNA_CONV_CON1_FC_FP16_1CH);
        cmd.cna().conv_con2_raw(CNA_FEATURE_GRAINS_FC);
        cmd.cna().conv_con3_raw(encode_cna_stride(is_deconv, sx, sy));
        cmd.cna().cbuf_bank_cfg_raw(CNA_BANK_PART_NORMAL);
        cmd.cna().weight_size0_raw(wt_bytes);
        cmd.cna().weight_size1_raw(wt_entries);
        cmd.cna().weight_size2_raw((k_word << 16) | (oc_pad - 1));
        cmd.cna().data_size1_raw(surf_atoms << 16);
        cmd.cna().data_size0_raw(((inw - 1) << 16) | (win_irows - 1));
        cmd.cna().data_size2_raw((wt_entries << 16) | (ow - 1));
        cmd.cna().data_size3_raw(ow * win_orows - 1);
        cmd.cna().cbuf_con0_raw(CNA_CBUF_CON0_BASE);
        cmd.cna().cbuf_con1_raw(in_units << 16);
        cmd.cna().cbuf_wt_addr_raw(CNA_CBUF_ADDR_NORMAL);
        cmd.cna().cbuf_con_ext_raw((inw << 16) | inw);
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
        cmd.cna().fc_data_size0_raw(((in_units - 1) << 16) | (win_irows - 1));
        cmd.cna().fc_data_size1_raw(0);
        cmd.cna().pad_con0_raw(pad_reg);
        cmd.cna().pad_con1_raw(0);
        cmd.cna().feature_data_addr_raw(feature_addr);
        cmd.cna().dma_con0_raw(CNA_DMA_BURST16);
        cmd.cna().dma_con1_raw(in_units);
        cmd.cna().dma_con2_raw(surf_atoms);
        cmd.cna().dma_surf_stride_ext_raw(surf_atoms);
        cmd.cna().dma_con_ext_raw(0);
        cmd.cna().dcomp_ctrl_raw(0);
        cmd.cna().dcomp_regnum_raw(0);
        cmd.cna().dcomp_addr_raw(weight_addr);
        cmd.cna().dcomp_amount0_raw(0);
        cmd.cna().dcomp_amount1_raw(0);
        cmd.cna().feat_size_ext_raw(((in_units - 1) << 16) | (in_units - 1));

        cmd
            .core()
            .misc_cfg_raw(CORE_MISC_CFG_FP16_1CH)
            .dataout_size_0(|w| w.bits28_16(win_orows - 1).bits12_0(ow - 1))
            .dataout_size_1(|w| w.dataout_channel(oc - 1))
            .clip_truncate_raw(0);

        cmd.dpu().feature_mode_cfg_raw(DPU_FEAT_CONV_NORMAL);
        cmd.dpu().data_format_raw(DPU_FMT_FP16_TO_FP16);
        cmd.dpu().offset_pend_raw(0);
        cmd.dpu().dst_base_addr_raw(output_addr);
        cmd.dpu().dst_surf_stride_raw(ow * full_oh);
        cmd.dpu().data_cube_width_raw(ow - 1);
        cmd.dpu().data_cube_height_f3_raw(win_orows - 1);
        cmd.dpu().data_cube_notch_addr_raw(0);
        cmd.dpu().data_cube_channel_raw(oc - 1);
        cmd.dpu().wdma_size_0_raw(((oc - 1) << 16) | DPU_WDMA_CONV_NORMAL);
        cmd.dpu().wdma_size_1_f3_raw(((win_orows - 1) << 16) | (ow - 1));
        cmd.dpu().bs_cfg_raw(DPU_BS_CFG_CONV_DW);
        cmd.dpu().bs_alu_cfg_raw(0);
        cmd.dpu().bs_mul_cfg_raw(DPU_BS_MUL_CFG_BYPASS);
        cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
        let fp16_c1 = oc.div_ceil(8);
        cmd.dpu().bs_ow_cfg_raw(if fp16_c1 % 2 == 1 { 0x0002_1011 } else { DPU_BS_OW_CFG_FP16_1CH });
        cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().bn_cfg_raw(if do_relu { DPU_BN_CFG_RELU_F3 } else { DPU_BN_CFG_BYPASS_F3 });
        cmd.dpu().bn_clip2_min_raw(if do_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_alu_clip_min_raw(if do_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_cfg_raw(DPU_EW_CFG_BYPASS_F3);
        cmd.dpu().ew_cvt_offset_value_raw(0);
        cmd.dpu().ew_cvt_scale_value_raw(1);
        cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_alu_op_value_raw(0);
        cmd.dpu().ew_mul_op_value_raw(0);
        cmd.dpu().ew_op_value_ext_raw(0);
        cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().out_cvt_offset_raw(0);
        cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
        cmd.dpu().out_cvt_shift_raw(0);
        cmd.dpu().ew_op_value_0_raw(ow * full_oh);
        cmd.dpu().ew_op_value_1_raw(0);
        cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_CONV);
        cmd.dpu().f3_ext_cfg1_raw(0);
        cmd.dpu().f3_ext_cfg2_raw(0);
        cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);

        cmd.dpu_rdma().data_cube_width_raw(ow - 1);
        cmd.dpu_rdma().data_cube_height_raw(win_orows - 1);
        cmd.dpu_rdma().data_cube_channel_raw(oc - 1);
        cmd.dpu_rdma().src_base_addr_raw(0);
        cmd.dpu_rdma().brdma_cfg_raw(RDMA_BRDMA_FP16_BIAS);
        cmd.dpu_rdma().bs_base_addr_raw(bias_addr);
        cmd.dpu_rdma()
            .bs_coeff_addr_raw(0)
            .nrdma_cfg_raw(0)
            .bn_base_addr_raw(0)
            .bn_coeff_addr_raw(0);
        cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE);
        cmd.dpu_rdma().ew_base_addr_raw(0);
        cmd.dpu_rdma().ew_surf_stride_raw(0);
        cmd.dpu_rdma().feature_mode_cfg_raw(RDMA_FEAT_CONV_FP16);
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
        let ic_wt_fp16 = align_up(io.input_channels as usize, 16) as u32;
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
        let data_banks = task.input_banks.clamp(4, 6);
        let wt_banks = 8u32.saturating_sub(data_banks).max(1);
        let can_reuse_wt = wnum > 0 && wt_bytes <= wt_banks.saturating_sub(1) * 64 * 1024;
        let cbuf_con1 = 0x4000_0000 | (data_banks << 8) | data_banks;
        let cbuf_addr_base = data_banks << 26;
        let do_relu = conv.act == ActKind::Relu;
        let pad_reg = ((task.pad_right & 0x3f) << 24)
            | ((task.pad_bottom & 0x3f) << 16)
            | ((task.pad_left & 0x3f) << 8)
            | (task.pad_top & 0x3f);

        cmd.cna().conv_con1_raw(if dw { 0x0020_0121 } else { 0x0020_0120 });
        cmd.cna().conv_con2_raw(CNA_FEATURE_GRAINS_FC);
        cmd.cna().conv_con3_raw(encode_cna_stride(is_deconv, sx, sy));
        cmd.cna().cbuf_bank_cfg_raw(cbuf_con1
                | if task.cbuf_input_row_start > 0 {
                    CNA_BANK_PART_REUSE_FLAG
                } else {
                    0
                });
        cmd.cna().weight_size0_raw(wt_bytes);
        cmd.cna().weight_size1_raw(wt_atoms);
        cmd.cna().weight_size2_raw((k_word << 16) | if dw { 0 } else { oc_pad - 1 });
        cmd.cna().data_size1_raw(((surf_fp16 * stg_irows) << 16) | (ic_feat_fp16 - 1));
        cmd.cna().data_size0_raw(((inw - 1) << 16) | (win_irows - 1));
        cmd.cna().data_size2_raw((wbpk_fp16 << 16) | (ow - 1));
        cmd.cna().data_size3_raw(ow * win_orows - 1);
        cmd.cna().cbuf_con0_raw(CNA_CBUF_CON0_BASE | if can_reuse_wt { CNA_CBUF_CON0_WT_REUSE } else { 0 });
        cmd.cna().cbuf_con1_raw((surf_fp16 << 16) | reuse_fp16);
        cmd.cna().cbuf_wt_addr_raw(cbuf_addr_base
                | if wnum > 0 {
                    task.cbuf_input_row_start * surf_fp16
                } else {
                    0
                });
        cmd.cna().cbuf_con_ext_raw((inw << 16) | surf_fp16);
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
        cmd.cna().fc_data_size0_raw(((inw - 1) << 16) | (stg_irows - 1));
        cmd.cna().fc_data_size1_raw(ic_feat_fp16 - 1);
        cmd.cna().pad_con0_raw(pad_reg);
        cmd.cna().pad_con1_raw(0);
        cmd.cna().feature_data_addr_raw(feature_addr);
        cmd.cna().dma_con0_raw(CNA_DMA_BURST16);
        cmd.cna().dma_con1_raw(inw * 4);
        cmd.cna().dma_con2_raw(inw * full_inh);
        cmd.cna().dma_surf_stride_ext_raw((inw * stg_irows + 3) & !3);
        cmd.cna().dma_con_ext_raw(0);
        cmd.cna().dcomp_ctrl_raw(0);
        cmd.cna().dcomp_regnum_raw(0);
        cmd.cna().dcomp_addr_raw(weight_addr);
        cmd.cna().dcomp_amount0_raw(0);
        cmd.cna().dcomp_amount1_raw(0);
        cmd.cna().feat_size_ext_raw(((inw - 1) << 16) | (full_inh - 1));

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

        cmd.dpu().feature_mode_cfg_raw(if dw { DPU_FEAT_CONV_DW } else { DPU_FEAT_CONV_NORMAL });
        cmd.dpu().data_format_raw(DPU_FMT_FP16_TO_FP16);
        cmd.dpu().offset_pend_raw(0);
        cmd.dpu().dst_base_addr_raw(output_addr);
        cmd.dpu().dst_surf_stride_raw(ow * full_oh);
        cmd.dpu().data_cube_width_raw(ow - 1);
        cmd.dpu().data_cube_height_f3_raw(dpu_lines);
        cmd.dpu().data_cube_notch_addr_raw(0);
        cmd.dpu().data_cube_channel_raw(oc - 1);
        cmd.dpu().wdma_size_0_raw(((oc - 1) << 16) | if dw { DPU_WDMA_CONV_DW } else { DPU_WDMA_CONV_NORMAL });
        cmd.dpu().wdma_size_1_f3_raw((dpu_lines << 16) | (ow - 1));
        cmd.dpu().bs_cfg_raw(DPU_BS_CFG_CONV_DW);
        cmd.dpu().bs_alu_cfg_raw(0);
        cmd.dpu().bs_mul_cfg_raw(if dw { 0 } else { DPU_BS_MUL_CFG_BYPASS });
        cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
        let fp16_c1 = oc.div_ceil(8);
        let bs_ow_fp16 = if dw {
            0x0002_3033 | (((fp16_c1.saturating_sub(1)) % 4) << 8)
        } else if fp16_c1 % 2 == 1 {
            0x0002_1011
        } else {
            DPU_BS_OW_CFG_FP16_1CH
        };
        cmd.dpu().bs_ow_cfg_raw(bs_ow_fp16);
        cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);
        let lut_spec = conv.lut_id.map(|id| &ctx.luts[id.0]);
        let do_lut = lut_spec.is_some();
        cmd.dpu().bn_cfg_raw(if do_lut {
                0x0000_0020
            } else if do_relu {
                DPU_BN_CFG_RELU_F3
            } else {
                DPU_BN_CFG_BYPASS_F3
            });
        cmd.dpu().bn_clip2_min_raw(if do_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_alu_clip_min_raw(if do_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_cfg_raw(if do_lut {
                DPU_EW_CFG_LUT_F3
            } else {
                DPU_EW_CFG_BYPASS_F3
            });
        cmd.dpu().ew_cvt_offset_value_raw(0);
        cmd.dpu().ew_cvt_scale_value_raw(1);
        cmd.dpu().ew_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_alu_op_value_raw(0);
        cmd.dpu().ew_mul_op_value_raw(0);
        cmd.dpu().ew_op_value_ext_raw(0);
        cmd.dpu().out_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);
        if let Some(spec) = lut_spec {
            let y_max = spec.y_max();
            let (fmul, tot_sh) = quantize_ratio_f64(y_max / 32767.0, 40);
            let fp_sh = tot_sh.min(14);
            let int_sh = tot_sh - fp_sh;
            cmd.dpu().out_cvt_offset_raw(1);
            cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_EN | fmul);
            cmd.dpu().out_cvt_shift_raw((((fp_sh as u32) & 0xff) << 12) | ((int_sh as u32) & 0xfff));
        } else {
            cmd.dpu().out_cvt_offset_raw(0);
            cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_ID);
            cmd.dpu().out_cvt_shift_raw(0);
        }
        cmd.dpu().ew_op_value_0_raw(ow * ((if dw { 4 } else { 2 }) * full_oh - win_orows));
        cmd.dpu().ew_op_value_1_raw(0);
        cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_CONV);
        cmd.dpu().f3_ext_cfg1_raw(0);
        cmd.dpu().f3_ext_cfg2_raw(0);
        cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
        if let Some(spec) = lut_spec {
            emit_dpu_lut_f2(spec, &mut cmd);
        }

        let dw_bs_off = align_up(align_up(oc as usize, 32) * 4, 64) as u32;
        cmd.dpu_rdma().data_cube_width_raw(ow - 1);
        cmd.dpu_rdma().data_cube_height_raw(dpu_lines);
        cmd.dpu_rdma().data_cube_channel_raw(oc - 1);
        cmd.dpu_rdma().src_base_addr_raw(0);
        cmd.dpu_rdma().brdma_cfg_raw(if dw { 0x0000_0110 } else { RDMA_BRDMA_FP16_BIAS });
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
        cmd.dpu_rdma().erdma_cfg_raw(if dw || do_lut { 0x0000_0041 } else { RDMA_ERDMA_DISABLE });
        cmd.dpu_rdma().ew_base_addr_raw(0);
        cmd.dpu_rdma().ew_surf_stride_raw(0);
        cmd.dpu_rdma().feature_mode_cfg_raw(if dw { 0x4001_0052 } else { RDMA_FEAT_CONV_FP16 });
        cmd.dpu_rdma()
            .src_dma_cfg_raw(0)
            .surf_notch_raw(0)
            .f3_rdma_ext0_raw(0)
            .f3_rdma_ext1_raw(0)
            .f3_rdma_ext2_raw(0)
            .f3_rdma_ext3_raw(0);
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
            cmd.cna().conv_con1_raw(CNA_CONV_CON1_FC_4X4_RGB);
            cmd.cna().conv_con2_raw(CNA_FEATURE_GRAINS_FC);
            cmd.cna().conv_con3_raw(encode_cna_stride(false, 4, 4));
            cmd.cna().cbuf_bank_cfg_raw(CNA_BANK_PART_SPLIT_OR_DW);
            cmd.cna().weight_size0_raw(fc_wt_bytes);
            cmd.cna().weight_size1_raw(fc_wt_entries);
            cmd.cna().weight_size2_raw((0x0303 << 16) | (oc_pad - 1));
            cmd.cna().data_size1_raw((fc_entries << 16) | 2);
            cmd.cna().data_size0_raw(((inw - 1) << 16) | (win_irows - 1));
            cmd.cna().data_size2_raw((fc_wt_entries << 16) | (ow - 1));
            cmd.cna().data_size3_raw(fc_entries - 1);
            cmd.cna().cbuf_con0_raw(CNA_CBUF_CON0_BASE | if can_reuse_wt { CNA_CBUF_CON0_WT_REUSE } else { 0 });
            cmd.cna().cbuf_con1_raw((inw / 16) << 16);
            cmd.cna().cbuf_wt_addr_raw(CNA_CBUF_ADDR_SPLIT_OR_DW);
            cmd.cna().cbuf_con_ext_raw((inw << 16) | inw);
            if let Some((mean, std)) = conv.input_norm {
                let (r1048, r104c, r1050, off, r1070) =
                    encode_cna_cvt(mean, std, io.input_scale, io.input_zp);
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
            cmd.cna().fc_data_size0_raw(((fc_units - 1) << 16) | (win_irows - 1));
            cmd.cna().fc_data_size1_raw(2);
            cmd.cna().pad_con0_raw(0);
            cmd.cna().pad_con1_raw((if io.input_signed { io.input_zp } else { io.input_zp - 0x80 }) as u32);
            cmd.cna().feature_data_addr_raw(feature_addr);
            cmd.cna().dma_con0_raw(CNA_DMA_BURST16);
            cmd.cna().dma_con1_raw(fc_units);
            cmd.cna().dma_con2_raw(fc_surf_atoms);
            cmd.cna().dma_surf_stride_ext_raw(fc_surf_atoms);
            cmd.cna().dma_con_ext_raw(0);
            cmd.cna().dcomp_ctrl_raw(0);
            cmd.cna().dcomp_regnum_raw(0);
            cmd.cna().dcomp_addr_raw(weight_addr);
            cmd.cna().dcomp_amount0_raw(0);
            cmd.cna().dcomp_amount1_raw(0);
            cmd.cna().feat_size_ext_raw((((inw / 16) - 1) << 16) | ((inw / 16) - 1));
        } else if fc_3x3 {
            // Tight 3-channel RGB 3x3 stride-2 first-conv.
            let oc_pad = align_up(oc as usize, 32) as u32;
            let fc_blocks = inw / FEATURE_ATOMIC_SIZE + 1;
            let fc_units = (inw * 3) / FEATURE_ATOMIC_SIZE;
            let fc_surf_atoms = fc_units * win_irows;
            let fc_wt_bytes = 3 * oc_pad * 16;
            let fc_wt_entries = 3 * 16; // 48 entries per 32-ch OC kernel group
            let fc_wbpk = 3 * 32; // 96 words per 32-ch OC kernel group
            let fc_wt_banks = if capped { 3u32 } else { 4u32 };
            let can_reuse_wt = wnum > 0 && fc_wt_bytes <= (fc_wt_banks - 1) * 64 * 1024;
            let pv = (if io.input_signed { io.input_zp } else { io.input_zp - 0x80 } as u32) & 0xff;
            let pad_val_rgb = (pv << 16) | (pv << 8) | pv;
            let pad_reg = ((task.pad_right & 0x3f) << 24)
                | ((task.pad_bottom & 0x3f) << 16)
                | ((task.pad_left & 0x3f) << 8)
                | (task.pad_top & 0x3f);

            cmd.cna().conv_con1_raw(CNA_CONV_CON1_FC_RGB_I8); // 0x2000_a006
            cmd.cna().conv_con2_raw(CNA_FEATURE_GRAINS_FC);     // 0x0000_3fff
            cmd.cna().conv_con3_raw(encode_cna_stride(false, 2, 2)); // 0x0000_0012
            cmd.cna().cbuf_bank_cfg_raw(if capped { CNA_BANK_PART_SPLIT_OR_DW } else { CNA_BANK_PART_NORMAL });
            cmd.cna().weight_size0_raw(fc_wt_bytes);
            cmd.cna().weight_size1_raw(fc_wt_entries);
            cmd.cna().weight_size2_raw((k_word << 16) | (oc_pad - 1));
            cmd.cna().data_size1_raw(((fc_blocks * win_irows) << 16) | 0x0b);
            cmd.cna().data_size0_raw(((inw - 1) << 16) | (win_irows - 1));
            cmd.cna().data_size2_raw((fc_wbpk << 16) | (ow - 1));
            cmd.cna().data_size3_raw(ow * win_orows - 1);
            cmd.cna().cbuf_con0_raw(CNA_CBUF_CON0_BASE | if can_reuse_wt { CNA_CBUF_CON0_WT_REUSE } else { 0 });
            cmd.cna().cbuf_con1_raw(fc_blocks << 16);
            cmd.cna().cbuf_wt_addr_raw(if capped { CNA_CBUF_ADDR_SPLIT_OR_DW } else { CNA_CBUF_ADDR_NORMAL });
            cmd.cna().cbuf_con_ext_raw((inw << 16) | fc_blocks);
            if let Some((mean, std)) = conv.input_norm {
                let (r1048, r104c, r1050, off, r1070) =
                    encode_cna_cvt(mean, std, io.input_scale, io.input_zp);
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
            cmd.cna().fc_data_size0_raw(((fc_units - 1) << 16) | (win_irows - 1));
            cmd.cna().fc_data_size1_raw(2);
            cmd.cna().pad_con0_raw(pad_reg);
            cmd.cna().pad_con1_raw(pad_val_rgb);
            cmd.cna().feature_data_addr_raw(feature_addr);
            cmd.cna().dma_con0_raw(CNA_DMA_BURST16);
            cmd.cna().dma_con1_raw(fc_units);
            cmd.cna().dma_con2_raw(fc_surf_atoms);
            cmd.cna().dma_surf_stride_ext_raw(fc_surf_atoms);
            cmd.cna().dma_con_ext_raw(0);
            cmd.cna().dcomp_ctrl_raw(0);
            cmd.cna().dcomp_regnum_raw(0);
            cmd.cna().dcomp_addr_raw(weight_addr);
            cmd.cna().dcomp_amount0_raw(0);
            cmd.cna().dcomp_amount1_raw(0);
            cmd.cna().feat_size_ext_raw(((inw / 16) << 16) | ((inw / 16) - 1));
        } else {
            let oc_pad = align_up(oc as usize, 2) as u32;
            let wt_bytes = if dw { ic * kh * kw * 2 } else { ic * oc_pad * kh * kw };
            let (data_banks, wt_start_bank, in_start_entry, use_data_reuse) =
                if let Some(wi) = conv.wrb_in {
                    (wi.bank_num, wi.wt_start_bank, wi.start_bank * 1024, true)
                } else if let Some(wo) = conv.wrb_out {
                    (task.input_banks.clamp(4, 6), wo.wt_start_bank, 0, false)
                } else {
                    let db = task.input_banks.clamp(4, 6);
                    (db, db, 0, false)
                };
            let wt_banks = 8u32.saturating_sub(wt_start_bank).max(1);
            // Weight reuse across tiled tasks (0x1038[31]) is only safe when the full weight
            // tensor fits inside (wt_banks - 1) CBUF weight banks without ring-buffer wrap-around
            // (silicon verified: wt_bytes == 4*64KB with wt_banks=4 overwrites the first 64KB).
            let can_reuse_wt =
                wnum > 0 && wt_bytes <= wt_banks.saturating_sub(1) * 64 * 1024;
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
                .conv_con2(|w| w.feature_grains(CNA_FEATURE_GRAINS_NORMAL))
                .conv_con3_raw(encode_cna_stride(is_deconv, sx, sy))
                .cbuf_bank_cfg(|w| {
                    w.bits30_28(4)
                        .bits15_8(data_banks)
                        .bits7_0(data_banks)
                        .reuse_flag(task.cbuf_input_row_start > 0)
                })
                .weight_size0_raw(wt_bytes)
                .weight_size1_raw(ic * kh * kw)
                .weight_size2_raw((k_word << 16) | if dw { 1 } else { oc_pad - 1 })
                .data_size1(|w| w.bits29_16(surf * stg_irows).datain_channel(ic - 1))
                .data_size0(|w| w.datain_width(inw - 1).datain_height(win_irows - 1))
                .data_size2(|w| w.bits31_16(wbpk).dataout_width(ow - 1))
                .data_size3_raw(ow * win_orows - 1)
                .cbuf_con0(|w| {
                    w.data_bank(CNA_CBUF_CON0_BASE)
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
                    encode_cna_cvt(mean, std, io.input_scale, io.input_zp);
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
                .dma_con1_raw(inw * 4)
                .dma_con2_raw(inw * full_inh)
                .dma_surf_stride_ext_raw((inw * stg_irows + 3) & !3)
                .dma_con_ext_raw(0)
                .dcomp_ctrl_raw(0)
                .dcomp_regnum_raw(0)
                .dcomp_addr_raw(weight_addr)
                .dcomp_amount0_raw(0)
                .dcomp_amount1_raw(0)
                .feat_size_ext(|w| w.in_width_m1(inw - 1).in_height_m1(full_inh - 1));
        }

        let core_cfg = if fc_4x4 || fc_3x3 {
            CORE_MISC_CFG_FC_4X4
        } else if dw {
            CORE_MISC_CFG_DW
        } else {
            CORE_MISC_CFG_NORMAL
        };
        cmd
            .core()
            .misc_cfg_raw(core_cfg)
            .dataout_size_0(|w| w.bits28_16(dpu_lines).bits12_0(ow - 1))
            .dataout_size_1(|w| w.dataout_channel(oc - 1))
            .clip_truncate_raw(0);

        if let Some(wo) = conv.wrb_out {
            let out_eps = cna_entries_per_slice(ow, oc);
            let start_entry = wo.start_bank * 1024;
            let end_bank = wo.start_bank + wo.bank_num - 1;
            cmd
                .nbuf_wrb()
                .s_pointer(|w| w.bit1(true).bit2(true).bit3(true))
                .wrb_cfg(|w| w.conv_mode(dw).bit1(oc <= 16).wrb_en(true))
                .wrb_bank_cfg(|w| w.bits28_16(win_orows - 1).bits12_0(ow - 1))
                .wrb_start_entry(|w| w.start_entry(start_entry).bits12_0(oc - 1))
                .wrb_stride(|w| w.entries_per_line(out_eps).line_width(ow))
                .wrb_limit_entry(|w| w.bank_num(wo.bank_num).end_bank(end_bank));
        }

        let out_fp16 = ctx.fp16_io && ctx.is_last_op;
        let dpu_feat = match (dw, conv.wrb_out.is_some()) {
            (true, true) => DPU_FEAT_CONV_DW_WRB,
            (true, false) => DPU_FEAT_CONV_DW,
            (false, true) => DPU_FEAT_CONV_NORMAL_WRB,
            (false, false) => DPU_FEAT_CONV_NORMAL,
        };
        cmd.dpu().feature_mode_cfg_raw(dpu_feat);
        cmd.dpu().data_format_raw(if out_fp16 { DPU_FMT_I8_TO_FP16 } else { DPU_FMT_I8_TO_I8 });
        cmd.dpu().offset_pend_raw(0);
        cmd.dpu().dst_base_addr_raw(output_addr);
        cmd.dpu().dst_surf_stride_raw(ow * full_oh);
        cmd.dpu().data_cube_width_raw(ow - 1);
        cmd.dpu().data_cube_height_f3_raw(dpu_lines);
        cmd.dpu().data_cube_notch_addr_raw(0);
        cmd.dpu().data_cube_channel_raw(oc - 1);
        cmd.dpu().wdma_size_0_raw(((oc - 1) << 16) | if dw { DPU_WDMA_CONV_DW } else { DPU_WDMA_CONV_NORMAL });
        cmd.dpu().wdma_size_1_f3_raw((dpu_lines << 16) | (ow - 1));
        cmd.dpu().bs_cfg_raw(if dw { DPU_BS_CFG_CONV_DW } else { DPU_BS_CFG_CONV_NORMAL });
        cmd.dpu().bs_alu_cfg_raw(0);
        cmd.dpu().bs_mul_cfg_raw(if dw { 0 } else { DPU_BS_MUL_CFG_EXT });
        cmd.dpu().bs_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().bs_clip_max_raw(DPU_CLIP_MAX_I32);
        let dw_ow = DPU_BS_OW_CFG_CONV_DW_BASE | (((oc.div_ceil(16) - 1) & 3) << 8);
        let out_surf_ch = if out_fp16 { 8 } else { 16 };
        let dpu4050 = if dw {
            dw_ow
        } else if (align_up(oc as usize, out_surf_ch) / out_surf_ch) % 2 == 0 {
            DPU_BS_OW_CFG_CONV_ALIGN32
        } else {
            DPU_BS_OW_CFG_CONV_ALIGN16
        };
        cmd.dpu().bs_ow_cfg_raw(dpu4050);
        cmd.dpu().bn_clip_min_raw(DPU_CLIP_MIN_I32);
        cmd.dpu().bn_clip_max_raw(DPU_CLIP_MAX_I32);

        let do_relu = conv.act == ActKind::Relu;
        let lut_spec = conv.lut_id.map(|id| &ctx.luts[id.0]);
        let do_silu = lut_spec.is_some();
        let ew_add = conv.ew_add;
        let bn_relu = do_relu && ew_add.is_none();
        let ew_relu = do_relu && ew_add.is_some();
        let bn_cfg = if do_silu {
            DPU_BN_CFG_LUT_F3
        } else if bn_relu {
            DPU_BN_CFG_RELU_F3
        } else {
            DPU_BN_CFG_BYPASS_F3
        };
        cmd.dpu().bn_cfg_raw(bn_cfg);
        cmd.dpu().bn_clip2_min_raw(if bn_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().bn_clip2_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_alu_clip_min_raw(if bn_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().ew_alu_clip_max_raw(DPU_CLIP_MAX_I32);

        if let Some((_, b_scale, b_zp)) = ew_add {
            let ew_ratio =
                (b_scale as f64) / ((io.input_scale as f64) * (conv.weights_scale as f64));
            let (ew_mul, ew_sh) = quantize_ratio_f64(ew_ratio, 31);
            cmd.dpu().ew_cfg_raw(DPU_EW_CFG_ADD_F3);
            cmd.dpu().ew_cvt_offset_value_raw(((-b_zp) as u32) & 0xffff);
            cmd.dpu().ew_cvt_scale_value_raw(((ew_sh as u32) << 16) | (ew_mul & 0xffff));
        } else {
            cmd.dpu().ew_cfg_raw(if do_silu { DPU_EW_CFG_LUT_F3 } else { DPU_EW_CFG_BYPASS_F3 });
            cmd.dpu().ew_cvt_offset_value_raw(0);
            cmd.dpu().ew_cvt_scale_value_raw(1);
        }
        cmd.dpu().ew_clip_min_raw(if ew_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().ew_clip_max_raw(DPU_CLIP_MAX_I32);
        cmd.dpu().ew_alu_op_value_raw(0);
        cmd.dpu().ew_mul_op_value_raw(0);
        cmd.dpu().ew_op_value_ext_raw(0);
        cmd.dpu().out_clip_min_raw(if ew_relu { 0 } else { DPU_CLIP_MIN_I32 });
        cmd.dpu().out_clip_max_raw(DPU_CLIP_MAX_I32);

        if do_silu && out_fp16 {
            let y_max = lut_spec.unwrap().y_max();
            let s_out = 32767.0f64 / y_max;
            let (fmul, tot_sh) = quantize_ratio_f64(1.0 / s_out, 40);
            let fp_sh = tot_sh.min(14);
            let int_sh = tot_sh - fp_sh;
            cmd.dpu().out_cvt_offset_raw(0);
            cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_EN | fmul);
            cmd.dpu().out_cvt_shift_raw((((fp_sh as u32) & 0xff) << 12) | ((int_sh as u32) & 0xfff));
        } else if do_silu {
            let y_max = lut_spec.unwrap().y_max();
            let s_out = 32767.0f64 / y_max;
            let out_ratio = 1.0 / (s_out * (io.output_scale as f64));
            let (omul, osh) = quantize_ratio_f64(out_ratio, 31);
            cmd.dpu().out_cvt_offset_raw(out_offset as u32);
            cmd.dpu().out_cvt_scale_raw(omul);
            cmd.dpu().out_cvt_shift_raw(osh as u32);
        } else if out_fp16 {
            let int_sh_base = shift - 1;
            let fp_ratio = if int_sh_base < 64 {
                ((cvt_scale as f64) / ((1u64 << int_sh_base) as f64)) * (io.output_scale as f64)
            } else {
                (io.input_scale as f64) * (conv.weights_scale as f64)
            };
            let (fmul, tot_sh) = quantize_ratio_f64(fp_ratio, 40);
            let fp_sh = tot_sh.min(14);
            let int_sh = tot_sh - fp_sh;
            cmd.dpu().out_cvt_offset_raw(0);
            cmd.dpu().out_cvt_scale_raw(DPU_OUT_CVT_SCALE_EN | fmul);
            cmd.dpu().out_cvt_shift_raw((((fp_sh as u32) & 0xff) << 12) | ((int_sh as u32) & 0xfff));
        } else {
            cmd.dpu().out_cvt_offset_raw(out_offset as u32);
            cmd.dpu().out_cvt_scale_raw(if ew_add.is_some() { DPU_OUT_CVT_SCALE_EN | cvt_scale } else { cvt_scale });
            cmd.dpu().out_cvt_shift_raw(shift - 1);
        }

        cmd.dpu().ew_op_value_0_raw(ow * ((if dw { 4 } else { 2 }) * full_oh - win_orows));
        cmd.dpu().ew_op_value_1_raw(0);
        cmd.dpu().f3_ext_cfg0_raw(DPU_F3_EXT_40C0_CONV);
        cmd.dpu().f3_ext_cfg1_raw(0);
        cmd.dpu().f3_ext_cfg2_raw(0);
        cmd.dpu().f3_ext_cfg3_raw(DPU_F3_EXT_40D0_DEFAULT);
        if let Some(spec) = lut_spec {
            emit_dpu_lut_f2(spec, &mut cmd);
        }

        cmd.dpu_rdma().data_cube_width_raw(ow - 1);
        cmd.dpu_rdma().data_cube_height_raw(dpu_lines);
        cmd.dpu_rdma().data_cube_channel_raw(oc - 1);
        cmd.dpu_rdma().src_base_addr_raw(0);
        cmd.dpu_rdma().brdma_cfg_raw(if dw { RDMA_BRDMA_CONV_DW } else { RDMA_BRDMA_CONV_NORMAL });
        cmd.dpu_rdma().bs_base_addr_raw(bias_addr);
        let coef_sz = coef_table_bytes(dw, oc as usize) as u32;
        let sc_sz = scale_table_bytes(oc as usize) as u32;
        cmd.dpu_rdma().bs_coeff_addr_raw(bias_addr + coef_sz + sc_sz);
        if do_silu {
            cmd.dpu_rdma().nrdma_cfg_raw(RDMA_NRDMA_ALU_MUL_TRT);
            cmd.dpu_rdma().bn_base_addr_raw(0);
            cmd.dpu_rdma().bn_coeff_addr_raw(bias_addr + conv.bn_offset);
        } else {
            cmd.dpu_rdma().nrdma_cfg_raw(0);
            cmd.dpu_rdma().bn_base_addr_raw(0);
            cmd.dpu_rdma().bn_coeff_addr_raw(0);
        }
        if ew_add.is_some() {
            let surf_mult = if dw { 4u32 } else { 2u32 };
            let notch = ow * (surf_mult * full_oh - win_orows);
            let erdma_surf_bits = if dw { 2u32 << 28 } else { 1u32 << 28 };
            cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_I8_PIX_F3 | erdma_surf_bits);
            cmd.dpu_rdma().ew_base_addr_raw(addrs.input_b_addr + task.output_offset);
            cmd.dpu_rdma().ew_surf_stride_raw(ow * full_oh);
            cmd.dpu_rdma().feature_mode_cfg_raw((if dw { RDMA_FEAT_CONV_DW } else { RDMA_FEAT_CONV_NORMAL }) | 0x8);
            cmd.dpu_rdma().src_dma_cfg_raw(0);
            cmd.dpu_rdma().surf_notch_raw(notch);
            cmd.dpu_rdma().f3_rdma_ext0_raw(0);
            cmd.dpu_rdma().f3_rdma_ext1_raw(notch);
            cmd.dpu_rdma().f3_rdma_ext2_raw(0);
            cmd.dpu_rdma().f3_rdma_ext3_raw(0);
        } else {
            cmd.dpu_rdma().erdma_cfg_raw(RDMA_ERDMA_DISABLE_CONV);
            cmd.dpu_rdma().ew_base_addr_raw(0);
            cmd.dpu_rdma().ew_surf_stride_raw(0);
            cmd.dpu_rdma().feature_mode_cfg_raw(if dw { RDMA_FEAT_CONV_DW } else { RDMA_FEAT_CONV_NORMAL });
            cmd.dpu_rdma()
                .src_dma_cfg_raw(0)
                .surf_notch_raw(0)
                .f3_rdma_ext0_raw(0)
                .f3_rdma_ext1_raw(0)
                .f3_rdma_ext2_raw(0)
                .f3_rdma_ext3_raw(0);
        }
    }

    let op_en = if conv.wrb_out.is_some() {
        GLOBAL_OP_CONV_ALL | GLOBAL_OP_NBUF_WRB
    } else {
        GLOBAL_OP_CONV_ALL
    };
    cmd.global().operation_enable_raw(op_en);
}

pub fn validate_op_dtypes_f3(io: &TensorIoMeta, kind: &ScheduledOpKind) -> anyhow::Result<()> {
    use crate::ir::engine::EwOpKind;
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
                if ew.op == EwOpKind::Sub {
                    anyhow::bail!("FP16 Elementwise Sub is not yet implemented on RV1126B F3")
                }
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
            } else if in_dt == DType::Fp16 && out_dt == DType::Fp16 {
                if conv.is_deconv {
                    anyhow::bail!("FP16 ConvTranspose is not yet implemented on RV1126B F3");
                }
                if conv.dynamic_weight.is_some() {
                    anyhow::bail!("FP16 DynamicConv / DynamicMatMul is not yet implemented on RV1126B F3");
                }
                if conv.ew_add.is_some() {
                    anyhow::bail!("FP16 fused Conv+Add is not yet implemented on RV1126B F3");
                }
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
            if is_8bit(in_dt) && is_8bit(out_dt) {
                Ok(())
            } else {
                anyhow::bail!(
                    "FP16/mixed dtype ({:?} -> {:?}) is not implemented for {:?} on RV1126B F3",
                    in_dt,
                    out_dt,
                    std::mem::discriminant(kind)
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
) -> Vec<u64> {
    if let Err(e) = validate_op_dtypes_f3(io, kind) {
        unimplemented!("{e}");
    }
    let mut regs = Vec::with_capacity(140);
    match kind {
        ScheduledOpKind::LutInit { lut_id, sync_prev } => {
            emit_lut_init(&ctx.luts[lut_id.0], *sync_prev, addrs, &mut regs)
        }
        ScheduledOpKind::Fp16ToI8 { quantize } => {
            emit_fp16_to_i8(io, *quantize, task, addrs, &mut regs)
        }
        ScheduledOpKind::I8ToFp16 => emit_i8_to_fp16(io, addrs, &mut regs),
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
    }
    regs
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
        let (cvt_scale, shift) = quantize_conv_scale(scale);
        let approx = (cvt_scale as f64) / ((1u64 << (shift - 1)) as f64);
        assert!(
            (approx - (scale as f64)).abs() / (scale as f64) < 1e-3,
            "2x scale error: scale={scale}, cvt_scale={cvt_scale:#x}, shift={shift}, approx={approx}"
        );
    }

    #[test]
    fn encode_cna_stride_deconv_general() {
        assert_eq!(encode_cna_stride(true, 2, 2), 0x0909);
        assert_eq!(encode_cna_stride(true, 3, 2), (1 << 11) | (2 << 8) | (1 << 3) | 1);
        assert_eq!(encode_cna_stride(false, 2, 1), (1 << 3) | 2);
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
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Resize).is_err());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::MaxPool(pool)).is_err());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Sub))).is_err());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(true))).is_err());

        // Supported FP16 ops must pass
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Add))).is_ok());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(false))).is_ok());

        // Mixed I8 -> FP16 on Conv must fail (must go through I8ToFp16)
        io.input_dtype = DType::Int8;
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::Conv(make_conv(false))).is_err());
        assert!(validate_op_dtypes_f3(&io, &ScheduledOpKind::I8ToFp16).is_ok());
    }

    #[test]
    fn encode_cna_cvt_matches_official_rknn_2_5_0() {
        // PP-OCRv6 det: ImageNet BGR mean/std
        let (r1048, r104c, r1050, off, r1070) = encode_cna_cvt(
            [123.675, 116.28, 103.53],
            [58.395, 57.12, 57.375],
            0.018658448,
            -14,
        );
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
        );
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

    #[test]
    fn regcmd_pac_coverage_and_bit_exact_golden() {
        use crate::ir::engine::SurfaceLayout;
        use crate::ir::graph::{ActKind, DType};
        use crate::ir::schedule::{
            ConvDesc, PoolDesc, SpatialCrop2DDesc, SpatialScatter2DDesc, WrbInSpec, WrbOutSpec,
        };

        let addrs = RegCmdAddrs {
            input_addr: 0x0010_0000,
            input_b_addr: 0x0020_0000,
            output_addr: 0x0030_0000,
            weight_addr: 0x0040_0000,
            bias_addr: 0x0050_0000,
        };
        let ctx = EmitCtx { luts: &[], fp16_io: false, is_last_op: false };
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
        );

        // 2. SpatialCrop2D & SpatialScatter2D
        let crop_task = SplitTask { input_banks: 0, ..base_task.clone() };
        let w_crop = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::SpatialCrop2D(SpatialCrop2DDesc { x0: 4, y0: 2, w: 16, h: 8 }),
            &crop_task,
            &addrs,
            &ctx,
        );
        let w_scatter = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::SpatialScatter2D(SpatialScatter2DDesc {
                inputs: vec![], tile_w: 16, tile_h: 8, grid_w: 2, grid_h: 2,
            }),
            &crop_task,
            &addrs,
            &ctx,
        );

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
        );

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
        );

        // 5. FP16 Conv
        let mut fp16_io = i8_io;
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
        );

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
        let lut_ctx = EmitCtx { luts: &luts, fp16_io: false, is_last_op: false };

        let w_lut_init = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::LutInit { lut_id: LutId(0), sync_prev: true },
            &base_task,
            &addrs,
            &lut_ctx,
        );
        let mut f2i_io = i8_io;
        f2i_io.input_dtype = DType::Fp16;
        f2i_io.input_layout = SurfaceLayout::Nc1hwc2 { c2: 8 };
        let w_f2i = emit_regcmd_f3(
            &f2i_io,
            &ScheduledOpKind::Fp16ToI8 { quantize: true },
            &base_task,
            &addrs,
            &ctx,
        );
        let mut i2f_io = i8_io;
        i2f_io.output_dtype = DType::Fp16;
        i2f_io.output_layout = SurfaceLayout::Nc1hwc2 { c2: 8 };
        let w_i2f = emit_regcmd_f3(&i2f_io, &ScheduledOpKind::I8ToFp16, &base_task, &addrs, &ctx);

        let make_ew = |op| EwDesc {
            op, input_b_index: 2, b_scale: 0.03, b_zp: -4,
            broadcast: EwBroadcast::PerPixel, a_ch_offset: 0, b_ch_offset: 0,
            input_b_is_const: false, aliased: false,
        };
        let w_ew_fp16 = emit_regcmd_f3(&fp16_io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Add)), &base_task, &addrs, &ctx);
        let w_add = emit_regcmd_f3(&i8_io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Add)), &base_task, &addrs, &ctx);
        let w_mul = emit_regcmd_f3(&i8_io, &ScheduledOpKind::Elementwise(make_ew(EwOpKind::Mul)), &base_task, &addrs, &ctx);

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
        );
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
        );
        let w_sslice = emit_regcmd_f3(
            &i8_io,
            &ScheduledOpKind::SpatialSlice(SpatialSliceDesc {
                start: 4, len: 16, src_surf: 512,
            }),
            &base_task,
            &addrs,
            &ctx,
        );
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
        );
        let mut rsz_io = i8_io;
        rsz_io.output_width = 64;
        rsz_io.output_height = 32;
        let w_resize = emit_regcmd_f3(&rsz_io, &ScheduledOpKind::Resize, &base_task, &addrs, &ctx);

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
        );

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
        );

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
        assert_eq!(fnv1a_words(&w_resize), 0xa4fc63bcf53b94b5, "Resize RegCmd drift");
        assert_eq!(fnv1a_words(&w_conv_add_lut), 0x7957f940cf4caf8d, "Conv+Add+LUT RegCmd drift");
        assert_eq!(fnv1a_words(&w_fc_rgb), 0xaa48d6362fbd7876, "FC_3X3_RGB RegCmd drift");
    }
}
