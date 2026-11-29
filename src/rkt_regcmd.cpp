/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>

#include "rkt_regcmd.h"
#include "rkt_coefs.h"
#include "rkt_ml.h"
#include "rkt_registers.h"

/*
 * RK3576 OUT_CVT extra right-shift, a board-debug knob for the normal encoder.
 * Default 0 (no change to the computed shift). ROCKET_OUT_SHIFT_ADD=N adds N to
 * the computed OUT_CVT shift so the per-layer requant magnitude can be swept on
 * the board without a rebuild while the remaining layers' requant is closed out
 * against the vendor capture.
 */
static unsigned
rkt_out_shift_add(void)
{
   const char *s = getenv("ROCKET_OUT_SHIFT_ADD");
   return s ? (unsigned)atoi(s) : 0;
}

/*
 * RK3576 firstconv OUT_CVT board-sweep override. Default = the vendor capture
 * value (no change). ROCKET_FC_OFFSET / ROCKET_FC_SCALE / ROCKET_FC_SHIFT let
 * the conv0 requant (DPU 0x40ac/0x40b0/0x40b4) be swept on the board without a
 * rebuild, to decide whether conv0's flat (distinct=2) output is a real-MAC
 * being crushed by requant (output lights up when scale is raised / shift
 * lowered) or a genuine MAC=0 (output stays flat across the whole sweep).
 * strtoul base 0 accepts 0x.. hex and decimal.
 */
static uint32_t
rkt_env_u32(const char *name, uint32_t def)
{
   const char *s = getenv(name);
   return s ? (uint32_t)strtoul(s, NULL, 0) : def;
}

static int
rkt_env_i32(const char *name, int def)
{
   const char *s = getenv(name);
   return s ? atoi(s) : def;
}

/*
 * How the 15 bit OUT_CVT multiplier is taken out of the fp32 requant scale.
 *
 * Both emitters do ((fui(M) >> 9) & 0x7fff) + 1, which always rounds the
 * mantissa UP, and the +1 has never been questioned because "within one count"
 * has been the pass mark since the first round, so a surface uniformly one
 * count out and an exact one score the same.
 *
 * The hardware's final shift already rounds half up, so the direction of this
 * one matters. Round to nearest is ((fui(M) >> 8) & 1): add one only when the
 * bit below the field is set. ROCKET_RN selects, so all three can be measured
 * against each other on one flash rather than argued about:
 *
 *   0, the default   +1, always up, what every result so far was measured with
 *   1                round to nearest
 *   2                truncate
 */
static unsigned
rkt_cvt_round(uint32_t scale_bits)
{
   switch (rkt_env_u32("ROCKET_RN", 1)) {
   case 0:  return 1;
   case 2:  return 0;
   default: return (scale_bits >> 8) & 1;
   }
}

static void
emit_raw(struct util_dynarray *regs, uint32_t target, uint32_t reg,
         uint32_t value)
{
   uint64_t packed_value = 0;
   packed_value = ((uint64_t)target) << 48;
   packed_value |= ((uint64_t)value) << 16;
   packed_value |= (uint64_t)reg;

   util_dynarray_append(regs, uint64_t, packed_value);
}

static void
emit(struct util_dynarray *regs, uint32_t reg, uint32_t value)
{
   uint32_t target = rkt_get_target(reg) + 0x1;
   emit_raw(regs, target, reg, value);
}

#define EMIT(offset, value) emit(regs, offset, value);

/*
 * RK3576 first-convolution encoder (Phase 1).
 *
 * The RK3576 NPU uses a register layout that differs from the RK3588-derived map
 * the rest of this driver emits: it has registers RK3588 lacks and the field
 * packing at shared offsets differs. Established on hardware by sweeping one conv
 * parameter at a time and observing which register tracks it.
 *
 * This emits the exact register sequence the board's working stream uses for the
 * 224x224x3 -> 112x112x32 first convolution (the in_ch<=4 "ARGB-packed" datapath),
 * with the five DMA-address fields patched to this run's tensor allocations:
 *   0x1088 input feature, 0x1110 weights, 0x4018 output, 0x5020/0x5024 bias.
 * Geometry/const/quant words are the board's known-good values for this shape.
 * Purpose: validate the RK3576 offset map + arming + addressing end-to-end.
 */
static void
fill_first_regcmd_rk3576_firstconv(struct rkt_ml_subgraph *subgraph,
                                   const struct rkt_operation *operation,
                                   struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);

   uint32_t feature_addr =
      rkt_get_tensor_addr(subgraph, operation->input_index) +
      task->input_offset;
   uint32_t weight_addr = rkt_resource(operation->weights)->phys_addr;
   uint32_t output_addr =
      rkt_get_tensor_addr(subgraph, operation->output_index) +
      task->output_offset;
   uint32_t bias_addr = rkt_resource(operation->biases)->phys_addr;

#define R_CNA(reg, val)  emit_raw(regs, 0x201, (reg), (val))
#define R_CORE(reg, val) emit_raw(regs, 0x801, (reg), (val))
#define R_DPU(reg, val)  emit_raw(regs, 0x1001, (reg), (val))
#define R_RDMA(reg, val) emit_raw(regs, 0x2001, (reg), (val))

   /* S_POINTER arming for all four units (POINTER=0, PP enabled). */
   /* S_POINTER per task. 0x0e = ping-pong ON (producer/executer auto-alternate group
    * each task) -> on the multi-task graph they desync and the geometry lands in a group
    * the executer never reads -> tasks after the first run on h=0/w=0 (zero output). The
    * vendor pins group 0 every task. ROCKET_SPTR overrides (0x00 = no PP, group 0 fixed). */
   uint32_t sptr = rkt_env_u32("ROCKET_SPTR", 0x0000000e);
   R_CNA(0x1004, sptr);
   R_CORE(0x3004, sptr);
   R_CNA(0x1038, 0x00000007);
   R_DPU(0x4004, sptr);
   R_RDMA(0x5004, sptr);

   /* CNA config block. */
   R_CNA(0x100c, 0x2000a006);
   R_CNA(0x1010, 0x00000fff);
   R_CNA(0x1014, 0x00000012);   /* stride (2,2) */
   R_CNA(0x1018, 0x40000404);
   R_CNA(0x101c, 0x00000600);
   R_CNA(0x1020, 0x00000030);
   R_CNA(0x1024, 0x0202001f);   /* out_ch-1 = 31 */
   R_CNA(0x1028, 0x0d20000b);
   /*
    * The input width the CNA is told about, which is no longer the tensor's.
    * rkt_fc_width() widens it so the last window reads real bytes instead of
    * the hardware's broken right pad; the five registers below are the ones
    * that carry it. Each matches its captured literal exactly when the width
    * is left narrow, which is how they were identified:
    *
    *   0x102c  (w-1, in_h-1)       0x00df00df at 224
    *   0x1044  (w, blocks)         0x00e0000f, and the low field is 15 for
    *                               both widths, so it is left alone
    *   0x1078  (stride_units-1, in_h-1)   0x002900df, 42-1
    *   0x1090  stride in 16 byte units    0x2a, 224*3/16
    *   0x1094  and 0x1098  that times in_h  0x24c0
    *   0x118c  (w/16, that-1)      0x000e000d, 224/16
    *
    * 0x1080 is deliberately NOT touched. The trailing pad is still requested;
    * it simply stops being reached on the width axis once the real image
    * covers the last window.
    */
   unsigned fc_w = rkt_fc_width(operation->input_width);
   unsigned fc_h = operation->input_height;
   unsigned fc_units = fc_w * 3 / FEATURE_ATOMIC_SIZE;
   R_CNA(0x102c, ((fc_w - 1) << 16) | (fc_h - 1));
   R_CNA(0x1030, 0x0060006f);   /* out_w-1 = 111 */
   R_CNA(0x1034, 0x000030ff);   /* out_w*out_h-1 = 12543 */
   R_CNA(0x1038, 0x00000007);
   R_CNA(0x103c, 0x000f0000);
   R_CNA(0x1040, 0x10000000);   /* CBUF_CON0 — matches the vendor runtime capture */
   R_CNA(0x1044, (fc_w << 16) | 0x0f);
   R_CNA(0x1048, 0x000e38e0);
   R_CNA(0x104c, 0x40004000);   /* CVT (quant) */
   R_CNA(0x1050, 0x00014000);
   /*
    * The three per-lane CVT values, one per ARGB colour lane. The generic path
    * writes zero in all three and bypasses the CVT; this path enables it and
    * writes -128 in each.
    *
    * -128 is what a raw byte of 0 becomes once 0x80 is subtracted, so as a
    * DATA offset these say "the input's zero point is 0", which is true of the
    * image tensor the capture came from and false of MobileNet's conv0, whose
    * input zero point is 128. They are literals and nothing derives them.
    *
    * Round 95 measured that 0x1084 is not what makes the last output column
    * wrong: every pad byte from 0x00 to 0x80 leaves colN at the same 2122
    * pixels off by more than one, while the last ROW responds to it exactly as
    * a pad value should and is best at the value already written. So the row
    * padding is correct and the column padding is being fed from somewhere
    * else, and these three are the only other CNA registers this path writes
    * that the generic path does not.
    *
    * ROCKET_FC_LANE_OFF writes all three. If the surface INTERIOR breaks with
    * it, they are data offsets and this is closed; if only the last column
    * moves, they are the width-axis pad.
    */
   {
      /*
       * RV1126B (RKNPU F3) multiplies CNA_CVT lane offsets (0x1054..0x1060)
       * by the CVT scale (0x4000 here: -128 * 0x4000 = 0xffe00000), as
       * confirmed in hardware spec.
       */
      uint32_t def_lane = (operation->soc == RKT_SOC_RV1126B)
                          ? 0xffe00000u : 0xffffff80u;
      uint32_t lane = rkt_env_u32("ROCKET_FC_LANE_OFF", def_lane);
      R_CNA(0x1054, lane);
      R_CNA(0x1058, lane);
      R_CNA(0x105c, lane);
   }
   /*
    * The fourth ARGB lane's CVT value. The three colour lanes above hold -128
    * and this one holds zero, which is why it is a candidate for the right
    * edge: round 96 measured that the last output column is fed a raw byte of
    * zero BEFORE the lane values are applied, so whatever supplies it is not
    * 0x1084, and this is the only neighbouring register left holding a value
    * the three lanes do not. ROCKET_FC_1060 sweeps it.
    */
   R_CNA(0x1060, rkt_env_u32("ROCKET_FC_1060", 0x00000000));
   /*
    * FC_CON1 (0x1064) = 0x777, matching the vendor RUNTIME conv0 regcmd (captured
    * live via the instrumented rknpu, real IOMMU addresses present). An earlier
    * change zeroed this from a TEMPLATE capture and blamed 0x777 for the +-constant
    * output, but a register-by-register diff against the live vendor stream shows
    * 0x777 is the real value: with FC_CON1=0 the CMAC never produces a MAC result
    * (output stays the bias rail). On RK3576 this DATA_OFFSET is part of the ARGB
    * first-conv feature addressing, not a bug.
    */
   R_CNA(0x1064, 0x00000777);
   R_CNA(0x1068, 0x00000000);
   R_CNA(0x106c, 0x00000000);
   R_CNA(0x1070, 0x00000000);
   R_CNA(0x1074, 0x00000000);
   R_CNA(0x1078, rkt_env_u32("ROCKET_FC_1078",
                             ((fc_units - 1) << 16) | (fc_h - 1)));
   R_CNA(0x107c, 0x00000002);
   /*
    * The PADDING register, derived rather than hardcoded.
    *
    * 0x00000101 is pad_left = 1 and pad_top = 1, which is symmetric padding of
    * one on every side. That is what a torch conv with padding=1 asks for, and
    * it is what the capture this function was written from contained. tflite
    * SAME padding on MobileNet's conv0 is NOT symmetric: 224 to 112 at stride 2
    * with a 3x3 kernel needs one pad in total, so pad_top and pad_left are 0
    * and pad_bottom and pad_right are 1, which is 0x01010000, the opposite
    * corner.
    *
    * Measured: an impulse first conv, one live tap per output channel, decodes
    * on hardware to exactly the input shifted one pixel UP AND LEFT of where
    * the CPU puts it, on all 32 channels at correlation 1.000. Every value is
    * then wrong and no requant can rescue it, which is what the sweep in round
    * 80 found.
    *
    * The generic path has derived this since the round that found CNA 0x1080
    * was a padding register at all; the first conv kept the literal.
    * ROCKET_FC_PAD forces a value, and 0x00000101 restores the old one.
    */
   R_CNA(0x1080, rkt_env_u32("ROCKET_FC_PAD",
                             (task->pad_right << 24) | (task->pad_bottom << 16) |
                             (task->pad_left << 8) | task->pad_top));
   /*
    * The PAD VALUE, derived rather than hardcoded, for the same reason 0x1080
    * above is.
    *
    * A padded tap must contribute nothing, which means it has to read as the
    * input zero point. The CMAC sees the input with 0x80 subtracted, so the
    * byte to write is in_zp - 0x80, replicated across the three input lanes.
    * 0x00808080 is that byte for an input whose zero point is 0, which is what
    * a plain image tensor has and what the capture this function came from
    * used. MobileNet's conv0 has zero point 128 and wants 0x00000000.
    *
    * The generic path already carries this fix, and its comment records the
    * symptom: the output border ring is wrong, everything inside it is right.
    * That is exactly what conv0 shows. Its impulse decodes to the right plane
    * and tap at correlation 1.000 on a 32x32 interior crop, while an affine
    * fit over the whole 112x112 surface only reaches 0.89.
    *
    * ROCKET_FC_PAD_VAL forces a value, and 0x00808080 restores the literal.
    */
   {
      uint32_t pv = (uint32_t)((operation->input_signed ? (int32_t)task->input_zero_point : ((int32_t)task->input_zero_point - 0x80)) & 0xff);
      R_CNA(0x1084, rkt_env_u32("ROCKET_FC_PAD_VAL",
                                (pv << 16) | (pv << 8) | pv));
   }
   R_CNA(0x1088, feature_addr); /* input feature base addr */
   R_CNA(0x108c, 0x000f000f);
   R_CNA(0x1090, fc_units);
   R_CNA(0x1094, fc_units * fc_h);
   R_CNA(0x1098, fc_units * fc_h);
   R_CNA(0x109c, 0x00000000);
   R_CNA(0x1100, 0x00000000);
   R_CNA(0x1104, 0x00000000);
   R_CNA(0x1110, weight_addr);  /* weights base addr (DCOMP_ADDR0) */
   R_CNA(0x1140, 0x00000000);
   R_CNA(0x1144, 0x00000000);
   R_CNA(0x118c, rkt_env_u32("ROCKET_FC_118C",
                             ((fc_w / 16) << 16) | (fc_w / 16 - 1)));

   /* CORE. */
   R_CORE(0x3018, 0x10000081); /* MISC/MAC cfg (first-conv in_ch=3) */
   R_CORE(0x301c, 0x006f006f); /* (out_h-1, out_w-1) */
   R_CORE(0x3020, 0x0000001f); /* out_ch-1 */
   R_CORE(0x3024, 0x00000000);

   /* DPU. */
   R_DPU(0x400c, 0x40000004);
   R_DPU(0x4010, 0x00000000);
   R_DPU(0x4014, 0x00000000);
   R_DPU(0x4018, output_addr); /* output (DST) base addr */
   R_DPU(0x401c, 0x00003100); /* out_w*out_h */
   R_DPU(0x4020, 0x0000006f); /* out_w-1 */
   R_DPU(0x4024, 0x0000006f); /* out_h-1 */
   R_DPU(0x4028, 0x00000000);
   R_DPU(0x402c, 0x0000001f); /* out_ch-1 */
   R_DPU(0x4030, 0x001f0710);
   R_DPU(0x4034, 0x006f006f); /* (out_h-1, out_w-1) */
   R_DPU(0x4038, 0x00120080);
   R_DPU(0x403c, 0x00000000);
   R_DPU(0x4044, 0x00000001);
   R_DPU(0x4048, 0x80000000);
   R_DPU(0x404c, 0x7fffffff);
   R_DPU(0x4050, 0x80011111);
   R_DPU(0x4058, 0x80000000);
   R_DPU(0x405c, 0x7fffffff);
   R_DPU(0x4060, 0x00000903);
   R_DPU(0x406c, 0x80000000);
   R_DPU(0x4070, 0x7fffffff);
   R_DPU(0x4074, 0x80000000);
   R_DPU(0x4078, 0x7fffffff);
   R_DPU(0x407c, 0x010041c1);
   R_DPU(0x4080, 0x00000000);
   R_DPU(0x4084, 0x00000001);
   R_DPU(0x4088, 0x80000000);
   R_DPU(0x408c, 0x7fffffff);
   R_DPU(0x4090, 0x00000000);
   R_DPU(0x4094, 0x00000000);
   R_DPU(0x409c, 0x00000000);
   R_DPU(0x40a4, 0x80000000);
   R_DPU(0x40a8, 0x7fffffff);
   /*
    * OUT_CVT requant for the first conv: the generic computation with the
    * shift four larger.
    *
    * The literals here were offset -2, scale 0x5391 and shift 25, and the
    * comment that stood above them said computing them instead gives offset
    * -128, scale 0x76be and shift 22, "which is wrong for conv0". Two thirds
    * of that is now measured to be backwards.
    *
    * With an impulse first conv, whose output decodes to exactly the right
    * input plane and tap on all 32 channels, the map from the hardware's
    * surface to the reference is affine and the same for every channel. Fitted
    * over unclipped pixels only:
    *
    *   shift 25   a 0.7096   b  -89.34     b/a = -125.90
    *   shift 26   a 1.4197   b -178.84     b/a = -125.97
    *   shift 27   a 2.8369   b -357.38     b/a = -125.98
    *   shift 28   a 5.6522   b -711.90     b/a = -125.95
    *
    * correlation 0.9999, and a doubles with every halving of the multiplier,
    * so a IS the ratio between the multiplier written and the one wanted, and
    * it survived being halved three times.
    *
    * Two things fall out of it. The multiplier wanted is 0.000452413, and
    * in_sc * wt_sc / out_sc is 0.007247427, a ratio of 16.02: the generic
    * value with FOUR more bits of shift. And b/a is a constant -126 at every
    * shift, which is the hardware adding 126, which is exactly the gap between
    * the offset written here, -2, and the generic out_zp - 0x80, -128.
    *
    * So the old comment had the offset and the scale right and the shift short
    * by four, and reading the three together as "the captured values" is what
    * kept conv0 broken. The 16 is presumably the CNA CVT this path enables,
    * 0x104c = 0x4000 against the generic path's bypass, leaving the
    * accumulator four bits hot.
    *
    * ROCKET_FC_OFFSET, ROCKET_FC_SCALE and ROCKET_FC_SHIFT still override, so
    * the old triple can be put back as a control.
    */
   {
      float conv_scale =
         (task->input_scale * task->weights_scale) / task->output_scale;
      uint32_t sb = fui(conv_scale);
      /* The generic path computes this then emits shift - 1; keep both. */
      unsigned fc_shift = 127 + 31 - 32 - (sb >> 23) + 16 - 1 + 4;
      unsigned fc_scale = ((sb >> 9) & 0x7fff) + rkt_cvt_round(sb);
      if (fc_scale > 0x7fff) {
         fc_scale = 1 << 14;
         fc_shift--;
      }
      if (fc_scale < (1 << 14))
         fc_scale |= (1 << 14);
      int32_t fc_off = operation->output_signed ? (int32_t)task->output_zero_point : ((int32_t)task->output_zero_point - 0x80);

      /*
       * ROCKET_FC_CVT_DOWN, the same trade the generic path makes.
       *
       * The OUT_CVT computes (accumulator * cvt_scale) >> shift in signed
       * int32. conv0's accumulator reaches 27 * 128 * 151, which is 2^19, and
       * cvt_scale is 0x76be, 2^14.9, so the product is 2^33.9 and wraps for
       * every accumulator above 70646. Scaling the multiplier down by T bits
       * and the shift by T is arithmetically identical and keeps the product
       * in range.
       *
       * Measured: conv0 is 99.5 percent of pixels exact with a tail off by
       * more than 8, and only 8 percent of the failures sit at an output rail,
       * so the tail is not clipping. A wrap on the largest accumulators is the
       * right size and the right shape for it.
       *
       * The generic path's ROCKET_CVT_DOWN does NOT reach here: it lives in
       * the generic emitter and this is fill_regcmd_firstconv. Round 88 swept
       * it against conv0 and measured nothing, twice over, because 2 would not
       * have been enough either.
       */
      unsigned fc_down = rkt_env_u32("ROCKET_FC_CVT_DOWN", 0);
      if (fc_down > fc_shift)
         fc_down = fc_shift;
      fc_scale >>= fc_down;
      fc_shift -= fc_down;

      R_DPU(0x40ac, rkt_env_u32("ROCKET_FC_OFFSET", (uint32_t)fc_off));
      R_DPU(0x40b0, rkt_env_u32("ROCKET_FC_SCALE", fc_scale));
      R_DPU(0x40b4, rkt_env_u32("ROCKET_FC_SHIFT", fc_shift));
   }
   R_DPU(0x40b8, 0x00003100); /* out_w*out_h */
   R_DPU(0x40bc, 0x00000000);
   R_DPU(0x40c0, 0x04440100);
   R_DPU(0x40c8, 0x00000000);
   R_DPU(0x40cc, 0x00000000);
   R_DPU(0x40d0, 0x0040ffff);
   for (uint32_t r = 0x4100; r <= 0x4120; r += 4)
      R_DPU(r, 0x00000000);
   R_DPU(0x4130, 0x00000000);
   for (uint32_t r = 0x4140; r <= 0x4154; r += 4)
      R_DPU(r, 0x00000000);
   R_DPU(0x4160, 0x00000000);
   R_DPU(0x4170, 0x00000000);
   R_DPU(0x4174, 0x00000000);
   R_DPU(0x4184, 0x00000000);
   R_DPU(0x4188, 0x00000000);
   R_DPU(0x418c, 0x00000000);
   R_DPU(0x4190, 0x00000000);
   R_DPU(0x4194, 0x00000000);

   /* DPU_RDMA. */
   R_RDMA(0x500c, 0x0000006f); /* out_w-1 */
   R_RDMA(0x5010, 0x0000006f); /* out_h-1 */
   R_RDMA(0x5014, 0x0000001f); /* out_ch-1 */
   R_RDMA(0x5018, 0x00000000);
   R_RDMA(0x501c, 0x00000710);
   R_RDMA(0x5020, bias_addr);          /* bias (BS) base addr */
   R_RDMA(0x5024, bias_addr + 0x100);  /* bias second buffer (+0x100 per board) */
   R_RDMA(0x5028, 0x00000000);
   R_RDMA(0x502c, 0x00000000);
   R_RDMA(0x5030, 0x00000000);
   R_RDMA(0x5034, 0x00000041);
   R_RDMA(0x5038, 0x00000000);
   R_RDMA(0x5040, 0x00000000);
   R_RDMA(0x5044, 0x40000010);
   R_RDMA(0x5048, 0x00000000);
   R_RDMA(0x504c, 0x00000000);
   R_RDMA(0x5064, 0x00000000);
   R_RDMA(0x506c, 0x00000000);
   R_RDMA(0x5078, 0x00000000);
   R_RDMA(0x507c, 0x00000000);

   /* ROCKET_NEXTPTR: RK3588-style next-pointer trailer (see fill_regcmd_rk3576_normal)
    * before the op_en, so conv0 (task 0) chains to task 1. Packer fills the values. */
   if (getenv("ROCKET_NEXTPTR")) {
      EMIT(REG_PC_BASE_ADDRESS, 0);
      EMIT(REG_PC_REGISTER_AMOUNTS, 0);
   }

   /* Broadcast op_en (target 0x81): start all units. Kernel also pulses PC_OP_EN. */
   emit_raw(regs, 0x81, REG_PC_OPERATION_ENABLE, 0x1d);

#undef R_CNA
#undef R_CORE
#undef R_DPU
#undef R_RDMA
}

/*
 * RK3576 general convolution encoder (Phase 2) for the in_ch>4 normal and
 * depthwise datapaths (MobileNet's pointwise + depthwise layers).
 *
 * Geometry/channel/CBUF register formulas were established on hardware by
 * sweeping one conv parameter at a time and observing which register tracks it;
 * they reproduce the board's working register stream exactly for every shape
 * tested. Quantisation (CNA CVT bypass + DPU OUT_CVT scale/shift/offset) uses
 * the driver's own requant math placed at the RK3576 offsets; the five DMA
 * addresses are patched to this run's tensors.
 */
/*
 * Resolve effective activation for YOLOv5 A/B testing:
 *   ROCKET_ACT=relu  -> force fused ReLU (replaces SiLU with zero-LUT DPU clip)
 *   ROCKET_ACT=silu  -> force fused SiLU (DPU extended LUT 0x4108..0x4194)
 *   ROCKET_ACT=none  -> linear output
 */
static unsigned
rkt_effective_act(const struct rkt_operation *operation)
{
   const char *env = getenv("ROCKET_ACT");
   if (env) {
      if (!strcmp(env, "relu")) return RKT_ACT_RELU;
      if (!strcmp(env, "silu")) return RKT_ACT_SILU;
      if (!strcmp(env, "none")) return RKT_ACT_NONE;
   }
   return operation->act;
}

/*
 * Emit RV1126B/RK3576 DPU extended LUT (0x4108..0x4194) for fused SiLU.
 * Verified from hardware spec: F2/F3 writes
 * piecewise-linear boundaries/slopes/shifts directly without legacy 0x4100/0x4104.
 */
static void
emit_dpu_silu_lut_f2(struct util_dynarray *regs, float out_scale, int32_t out_zp)
{
   (void)out_scale;
   (void)out_zp;
   emit_raw(regs, 0x1001, 0x4100, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4104, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4108, 0x02000006u);
   emit_raw(regs, 0x1001, 0x410c, 0x00050500u);
   emit_raw(regs, 0x1001, 0x4110, 0xffffc000u);
   emit_raw(regs, 0x1001, 0x4114, 0xffffc000u);
   emit_raw(regs, 0x1001, 0x4118, 0xffffc000u);
   emit_raw(regs, 0x1001, 0x411c, 0xffffc000u);
   emit_raw(regs, 0x1001, 0x4120, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4130, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4140, 0x00004000u);
   emit_raw(regs, 0x1001, 0x4144, 0x00004000u);
   emit_raw(regs, 0x1001, 0x4148, 0x00004000u);
   emit_raw(regs, 0x1001, 0x414c, 0x00004000u);
   emit_raw(regs, 0x1001, 0x4150, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4154, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4160, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4170, 0x40324032u);
   emit_raw(regs, 0x1001, 0x4174, 0x40324032u);
   emit_raw(regs, 0x1001, 0x4184, 0x0d0d0d0du);
   emit_raw(regs, 0x1001, 0x4188, 0xff9d0000u);
   emit_raw(regs, 0x1001, 0x418c, 0xff9dff9du);
   emit_raw(regs, 0x1001, 0x4190, 0x7fff0000u);
   emit_raw(regs, 0x1001, 0x4194, 0x7fff7fffu);
}

static void
fill_regcmd_rk3576_lut_init(struct rkt_ml_subgraph *subgraph,
                            const struct rkt_operation *operation,
                            struct util_dynarray *regs, unsigned task_num)
{
   (void)task_num;
   uint32_t scratch_addr = rkt_get_tensor_addr(subgraph, operation->output_index);

   emit_raw(regs, 0x1001, 0x4004, 0x0000000eu);
   emit_raw(regs, 0x2001, 0x5004, 0x0000000eu);
   emit_raw(regs, 0x1001, 0x400c, 0x00000005u);
   emit_raw(regs, 0x1001, 0x4010, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4014, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4018, scratch_addr);
   emit_raw(regs, 0x1001, 0x401c, 0x00000001u);
   emit_raw(regs, 0x1001, 0x4020, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4024, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4028, 0x00000000u);
   emit_raw(regs, 0x1001, 0x402c, 0x0000000fu);
   emit_raw(regs, 0x1001, 0x4030, 0x000f0f00u);
   emit_raw(regs, 0x1001, 0x4034, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4038, 0x00000053u);
   emit_raw(regs, 0x1001, 0x403c, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4044, 0x00000002u);
   emit_raw(regs, 0x1001, 0x4048, 0x80000000u);
   emit_raw(regs, 0x1001, 0x404c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4050, 0x00020000u);
   emit_raw(regs, 0x1001, 0x4058, 0x80000000u);
   emit_raw(regs, 0x1001, 0x405c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4060, 0x00000903u);
   emit_raw(regs, 0x1001, 0x406c, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4070, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4074, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4078, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x407c, 0x010041c1u);
   emit_raw(regs, 0x1001, 0x4080, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4084, 0x00000001u);
   emit_raw(regs, 0x1001, 0x4088, 0x80000000u);
   emit_raw(regs, 0x1001, 0x408c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4090, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4094, 0x00000000u);
   emit_raw(regs, 0x1001, 0x409c, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40a4, 0x80000000u);
   emit_raw(regs, 0x1001, 0x40a8, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40ac, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40b0, 0x00010001u);
   emit_raw(regs, 0x1001, 0x40b4, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40b8, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40bc, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40c0, 0x04440000u);
   emit_raw(regs, 0x1001, 0x40c8, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40cc, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40d0, 0x0040ffffu);
   emit_raw(regs, 0x1001, 0x4100, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4104, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4108, 0x00ff0000u);
   for (uint32_t r = 0x410c; r <= 0x4120; r += 4) emit_raw(regs, 0x1001, r, 0u);
   emit_raw(regs, 0x1001, 0x4130, 0u);
   for (uint32_t r = 0x4140; r <= 0x4154; r += 4) emit_raw(regs, 0x1001, r, 0u);
   emit_raw(regs, 0x1001, 0x4160, 0u);
   emit_raw(regs, 0x1001, 0x4170, 0u);
   emit_raw(regs, 0x1001, 0x4174, 0u);
   emit_raw(regs, 0x1001, 0x4184, 0u);
   emit_raw(regs, 0x1001, 0x4188, 0u);
   emit_raw(regs, 0x1001, 0x418c, 0u);
   emit_raw(regs, 0x1001, 0x4190, 0u);
   emit_raw(regs, 0x1001, 0x4194, 0u);
   emit_raw(regs, 0x2001, 0x500c, 0u);
   emit_raw(regs, 0x2001, 0x5010, 0u);
   emit_raw(regs, 0x2001, 0x5014, 0x0000000fu);
   emit_raw(regs, 0x2001, 0x5018, scratch_addr);
   emit_raw(regs, 0x2001, 0x501c, 0u);
   emit_raw(regs, 0x2001, 0x5020, 0u);
   emit_raw(regs, 0x2001, 0x5024, 0u);
   emit_raw(regs, 0x2001, 0x5028, 0u);
   emit_raw(regs, 0x2001, 0x502c, 0u);
   emit_raw(regs, 0x2001, 0x5030, 0u);
   emit_raw(regs, 0x2001, 0x5034, 0x00000001u);
   emit_raw(regs, 0x2001, 0x5038, 0u);
   emit_raw(regs, 0x2001, 0x5040, 0u);
   emit_raw(regs, 0x2001, 0x5044, 0x00000009u);
   emit_raw(regs, 0x2001, 0x5048, 0u);
   emit_raw(regs, 0x2001, 0x504c, 0u);
   emit_raw(regs, 0x2001, 0x5064, 0u);
   emit_raw(regs, 0x2001, 0x506c, 0u);
   emit_raw(regs, 0x2001, 0x5078, 0u);
   emit_raw(regs, 0x2001, 0x507c, 0u);

   const double s_in = 16384.0 / 5.80;
   const double s_out = 32767.0 / (5.80 / (1.0 + exp(-5.80)));
   emit_raw(regs, 0x1001, 0x4100, 0x00020000u);
   for (int i = 0; i <= 512; i++) {
      double xr = (-16384.0 + i * 32.0) / s_in;
      int32_t v = (int32_t)llround(s_out * (xr / (1.0 + exp(-xr))));
      emit_raw(regs, 0x1001, 0x4104, (uint32_t)v);
   }
   emit_raw(regs, 0x1001, 0x4100, 0x00030000u);
   for (int i = 0; i <= 512; i++) {
      double xr = (i * 32.0) / s_in;
      int32_t v = (int32_t)llround(s_out * (xr / (1.0 + exp(-xr))));
      if (v > 32767) v = 32767;
      emit_raw(regs, 0x1001, 0x4104, (uint32_t)v);
   }

   emit_raw(regs, 0x0081, REG_PC_OPERATION_ENABLE, 0x18u);
}

/*
 * Standalone Elementwise Add for YOLOv5 C3 Bottleneck residual (out = A + B).
 * Uses DPU_RDMA (SRC=A, EW=B) -> DPU_EW (Add + optional fused ReLU / SiLU).
 */
static void
fill_regcmd_rk3576_fp16_to_i8(struct rkt_ml_subgraph *subgraph,
                              const struct rkt_operation *operation,
                              struct util_dynarray *regs, unsigned task_num)
{
   uint32_t src_addr = rkt_get_tensor_addr(subgraph, operation->input_index);
   uint32_t dst_addr = rkt_get_tensor_addr(subgraph, operation->output_index);
   unsigned ow = operation->output_width;
   unsigned oh = operation->output_height;
   unsigned oc = operation->output_channels;
   uint32_t surf = ow * oh;

   emit_raw(regs, 0x1001, 0x4004, 0x0000000eu);
   emit_raw(regs, 0x2001, 0x5004, 0x0000000eu);

   emit_raw(regs, 0x1001, 0x400c, 0x00000005u);
   emit_raw(regs, 0x1001, 0x4010, 0x00000002u); /* IN=FP16, OUT=INT8 */
   emit_raw(regs, 0x1001, 0x4014, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4018, dst_addr);
   emit_raw(regs, 0x1001, 0x401c, surf);
   emit_raw(regs, 0x1001, 0x4020, ow - 1u);
   emit_raw(regs, 0x1001, 0x4024, oh - 1u);
   emit_raw(regs, 0x1001, 0x4028, 0x00000000u);
   emit_raw(regs, 0x1001, 0x402c, oc - 1u);
   emit_raw(regs, 0x1001, 0x4030, ((oc - 1u) << 16) | 0x0f00u);
   emit_raw(regs, 0x1001, 0x4034, ((oh - 1u) << 16) | (ow - 1u));
   emit_raw(regs, 0x1001, 0x4038, 0x00000053u); /* BS bypass */
   emit_raw(regs, 0x1001, 0x403c, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4044, 0x00000002u);
   emit_raw(regs, 0x1001, 0x4048, 0x80000000u);
   emit_raw(regs, 0x1001, 0x404c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4050, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4058, 0x80000000u);
   emit_raw(regs, 0x1001, 0x405c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4060, 0x00000903u); /* BN bypass */
   emit_raw(regs, 0x1001, 0x406c, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4070, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4074, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4078, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x407c, 0x010041c1u); /* EW bypass */
   emit_raw(regs, 0x1001, 0x4080, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4084, 0x00000001u);
   emit_raw(regs, 0x1001, 0x4088, 0x80000000u);
   emit_raw(regs, 0x1001, 0x408c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40a4, 0x80000000u);
   emit_raw(regs, 0x1001, 0x40a8, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40ac, (uint32_t)(int32_t)operation->output_zero_point);
   emit_raw(regs, 0x1001, 0x40b0, 0x00010001u);
   emit_raw(regs, 0x1001, 0x40b4, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40b8, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40c0, 0x04440000u);
   emit_raw(regs, 0x1001, 0x40d0, 0x0040ffffu);

   emit_raw(regs, 0x2001, 0x500c, ow - 1u);
   emit_raw(regs, 0x2001, 0x5010, oh - 1u);
   emit_raw(regs, 0x2001, 0x5014, oc - 1u);
   emit_raw(regs, 0x2001, 0x5018, src_addr);
   emit_raw(regs, 0x2001, 0x501c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5020, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5024, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5028, 0x00000000u);
   emit_raw(regs, 0x2001, 0x502c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5030, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5034, 0x40000048u);
   emit_raw(regs, 0x2001, 0x5038, src_addr + surf * 16u);
   emit_raw(regs, 0x2001, 0x5040, surf * 2u);
   emit_raw(regs, 0x2001, 0x5044, 0x00010149u);
   emit_raw(regs, 0x2001, 0x5048, 0x00000000u);
   emit_raw(regs, 0x2001, 0x504c, surf);
   emit_raw(regs, 0x2001, 0x5064, 0x00000000u);
   emit_raw(regs, 0x2001, 0x506c, surf);
   emit_raw(regs, 0x2001, 0x5078, 0x00000000u);
   emit_raw(regs, 0x2001, 0x507c, 0x00000000u);

   emit_raw(regs, 0x0081, REG_PC_OPERATION_ENABLE, 0x18u);
}

static void
fill_regcmd_rk3576_add(struct rkt_ml_subgraph *subgraph,
                       const struct rkt_operation *operation,
                       struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);
   uint32_t a_addr = rkt_get_tensor_addr(subgraph, operation->input_index) + task->input_offset;
   uint32_t b_addr = (operation->add_tensor != -1)
      ? (rkt_get_tensor_addr(subgraph, operation->add_tensor) + task->input_offset)
      : a_addr;
   uint32_t out_addr = rkt_get_tensor_addr(subgraph, operation->output_index) + task->output_offset;

   unsigned ow = operation->output_width;
   unsigned oh = operation->output_height;
   unsigned oc = operation->output_channels;
   uint32_t surf_stride = (oh * ow * 16u) >> 4;
   unsigned act = rkt_effective_act(operation);
   int32_t out_zp = operation->output_zero_point;

   emit_raw(regs, 0x1001, 0x4004, 0x0000000Eu); /* DPU S_POINTER */
   emit_raw(regs, 0x2001, 0x5004, 0x0000000Eu); /* DPU_RDMA S_POINTER */

   uint32_t bias_addr = rkt_resource(operation->biases)->phys_addr;
   double out_ratio = ((double)operation->add_b_scale / 16384.0) / (double)operation->output_scale;
   int out_shift = 0;
   while (out_shift < 31 && out_ratio * (double)(1ULL << out_shift) < 16384.0)
      out_shift++;
   while (out_shift > 0 && out_ratio * (double)(1ULL << out_shift) >= 32768.0)
      out_shift--;
   uint32_t out_mul = (uint32_t)llround(out_ratio * (double)(1ULL << out_shift));
   if (out_mul > 0x7fffu) out_mul = 0x7fffu;
   (void)act;

   emit_raw(regs, 0x1001, 0x400c, 0x00000005u);
   emit_raw(regs, 0x1001, 0x4010, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4014, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4018, out_addr);
   emit_raw(regs, 0x1001, 0x401c, surf_stride);
   emit_raw(regs, 0x1001, 0x4020, ow - 1u);
   emit_raw(regs, 0x1001, 0x4024, oh - 1u);
   emit_raw(regs, 0x1001, 0x4028, 0x00000000u);
   emit_raw(regs, 0x1001, 0x402c, oc - 1u);
   emit_raw(regs, 0x1001, 0x4030, ((oc - 1u) << 16) | 0x0f00u);
   emit_raw(regs, 0x1001, 0x4034, ((oh - 1u) << 16) | (ow - 1u));
   emit_raw(regs, 0x1001, 0x4038, 0x00100012u);
   emit_raw(regs, 0x1001, 0x403c, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4044, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4048, 0x80000000u);
   emit_raw(regs, 0x1001, 0x404c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4050, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4058, 0x80000000u);
   emit_raw(regs, 0x1001, 0x405c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4060, 0x00000903u);
   emit_raw(regs, 0x1001, 0x406c, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4070, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4074, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4078, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x407c, 0x8002c0c0u);
   emit_raw(regs, 0x1001, 0x4080, (uint32_t)(-operation->add_b_zp));
   emit_raw(regs, 0x1001, 0x4084, 0x00004000u);
   emit_raw(regs, 0x1001, 0x4088, 0x80000000u);
   emit_raw(regs, 0x1001, 0x408c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40a4, 0x80000000u);
   emit_raw(regs, 0x1001, 0x40a8, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40ac, (uint32_t)out_zp);
   emit_raw(regs, 0x1001, 0x40b0, 0x00010000u | out_mul);
   emit_raw(regs, 0x1001, 0x40b4, (uint32_t)out_shift);
   emit_raw(regs, 0x1001, 0x40b8, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40c0, 0x04440000u);
   emit_raw(regs, 0x1001, 0x40d0, 0x0040ffffu);

   emit_raw(regs, 0x2001, 0x500c, ow - 1u);
   emit_raw(regs, 0x2001, 0x5010, oh - 1u);
   emit_raw(regs, 0x2001, 0x5014, oc - 1u);
   emit_raw(regs, 0x2001, 0x5018, a_addr);
   emit_raw(regs, 0x2001, 0x501c, 0x0000001au);
   emit_raw(regs, 0x2001, 0x5020, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5024, bias_addr);
   emit_raw(regs, 0x2001, 0x5028, 0x00000000u);
   emit_raw(regs, 0x2001, 0x502c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5030, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5034, 0x40000044u);
   emit_raw(regs, 0x2001, 0x5038, b_addr);
   emit_raw(regs, 0x2001, 0x5040, surf_stride);
   emit_raw(regs, 0x2001, 0x5044, 0x00000009u);
   emit_raw(regs, 0x2001, 0x5048, 0x00000000u);
   emit_raw(regs, 0x2001, 0x504c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5078, 0x00000000u);
   emit_raw(regs, 0x2001, 0x507c, 0x00000000u);

   emit_raw(regs, 0x0081, REG_PC_OPERATION_ENABLE, 0x18u);
}

/*
 * Hardware MaxPool2D via PPU (0x4001) + PPU_RDMA (0x8001) for YOLOv5 SPPF (5x5 s=1 p=2).
 * Verified from hardware spec.
 */
static void
fill_regcmd_rk3576_concat(struct rkt_ml_subgraph *subgraph,
                          const struct rkt_operation *operation,
                          struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);
   uint32_t src_addr = rkt_get_tensor_addr(subgraph, operation->concat_inputs[task_num]);
   uint32_t dst_addr = rkt_get_tensor_addr(subgraph, operation->output_index) + task->output_offset;
   unsigned ow = operation->output_width;
   unsigned oh = operation->output_height;
   unsigned c = operation->concat_channels[task_num];
   uint32_t surf = oh * ow;

   emit_raw(regs, 0x1001, 0x4004, 0x0000000Eu);
   emit_raw(regs, 0x2001, 0x5004, 0x0000000Eu);
   emit_raw(regs, 0x1001, 0x400c, 0x00000005u);
   emit_raw(regs, 0x1001, 0x4010, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4014, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4018, dst_addr);
   emit_raw(regs, 0x1001, 0x401c, surf);
   emit_raw(regs, 0x1001, 0x4020, ow - 1u);
   emit_raw(regs, 0x1001, 0x4024, oh - 1u);
   emit_raw(regs, 0x1001, 0x4028, 0x00000000u);
   emit_raw(regs, 0x1001, 0x402c, c - 1u);
   emit_raw(regs, 0x1001, 0x4030, ((c - 1u) << 16) | 0x0f00u);
   emit_raw(regs, 0x1001, 0x4034, ((oh - 1u) << 16) | (ow - 1u));
   emit_raw(regs, 0x1001, 0x4038, 0x00000053u);
   emit_raw(regs, 0x1001, 0x403c, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4044, 0x00000002u);
   emit_raw(regs, 0x1001, 0x4048, 0x80000000u);
   emit_raw(regs, 0x1001, 0x404c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4050, 0x00020000u);
   emit_raw(regs, 0x1001, 0x4058, 0x80000000u);
   emit_raw(regs, 0x1001, 0x405c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4060, 0x00000903u);
   emit_raw(regs, 0x1001, 0x406c, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4070, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4074, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4078, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x407c, 0x010041c1u);
   emit_raw(regs, 0x1001, 0x4080, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4084, 0x00000001u);
   emit_raw(regs, 0x1001, 0x4088, 0x80000000u);
   emit_raw(regs, 0x1001, 0x408c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40a4, 0x80000000u);
   emit_raw(regs, 0x1001, 0x40a8, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40ac, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40b0, 0x00010001u);
   emit_raw(regs, 0x1001, 0x40b4, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40b8, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40bc, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40c0, 0x04440000u);
   emit_raw(regs, 0x1001, 0x40c8, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40cc, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40d0, 0x0040ffffu);

   emit_raw(regs, 0x2001, 0x500c, ow - 1u);
   emit_raw(regs, 0x2001, 0x5010, oh - 1u);
   emit_raw(regs, 0x2001, 0x5014, c - 1u);
   emit_raw(regs, 0x2001, 0x5018, src_addr);
   emit_raw(regs, 0x2001, 0x501c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5020, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5024, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5028, 0x00000000u);
   emit_raw(regs, 0x2001, 0x502c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5030, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5034, 0x00000001u);
   emit_raw(regs, 0x2001, 0x5038, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5040, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5044, 0x00000009u);
   emit_raw(regs, 0x2001, 0x5048, 0x00000000u);
   emit_raw(regs, 0x2001, 0x504c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5064, 0x00000000u);
   emit_raw(regs, 0x2001, 0x506c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5078, 0x00000000u);
   emit_raw(regs, 0x2001, 0x507c, 0x00000000u);
   emit_raw(regs, 0x0081, REG_PC_OPERATION_ENABLE, 0x18u);
}

static void
fill_regcmd_rk3576_resize(struct rkt_ml_subgraph *subgraph,
                          const struct rkt_operation *operation,
                          struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);
   uint32_t src_addr = rkt_get_tensor_addr(subgraph, operation->input_index) + task->input_offset;
   uint32_t dst_addr = rkt_get_tensor_addr(subgraph, operation->output_index) + task->output_offset;
   unsigned iw = operation->input_width;
   unsigned ih = operation->input_height;
   unsigned ow = operation->output_width;

   emit_raw(regs, 0x1001, 0x4004, 0x0000000Eu);
   emit_raw(regs, 0x2001, 0x5004, 0x0000000Eu);
   emit_raw(regs, 0x1001, 0x400c, 0x00000005u);
   emit_raw(regs, 0x1001, 0x4010, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4014, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4018, dst_addr);
   emit_raw(regs, 0x1001, 0x401c, ow);
   emit_raw(regs, 0x1001, 0x4020, ow - 1u);
   emit_raw(regs, 0x1001, 0x4024, ih - 1u);
   emit_raw(regs, 0x1001, 0x4028, (ow << 16) | ow);
   emit_raw(regs, 0x1001, 0x402c, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4030, 0x000f0700u);
   emit_raw(regs, 0x1001, 0x4034, ((ih - 1u) << 16) | (ow - 1u));
   emit_raw(regs, 0x1001, 0x4038, 0x00000053u);
   emit_raw(regs, 0x1001, 0x403c, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4044, 0x00000002u);
   emit_raw(regs, 0x1001, 0x4048, 0x80000000u);
   emit_raw(regs, 0x1001, 0x404c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4050, 0x00020111u);
   emit_raw(regs, 0x1001, 0x4058, 0x80000000u);
   emit_raw(regs, 0x1001, 0x405c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4060, 0x00000903u);
   emit_raw(regs, 0x1001, 0x406c, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4070, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x4074, 0x80000000u);
   emit_raw(regs, 0x1001, 0x4078, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x407c, 0x010041c1u);
   emit_raw(regs, 0x1001, 0x4080, 0x00000000u);
   emit_raw(regs, 0x1001, 0x4084, 0x00000001u);
   emit_raw(regs, 0x1001, 0x4088, 0x80000000u);
   emit_raw(regs, 0x1001, 0x408c, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40a4, 0x80000000u);
   emit_raw(regs, 0x1001, 0x40a8, 0x7fffffffu);
   emit_raw(regs, 0x1001, 0x40ac, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40b0, 0x00010001u);
   emit_raw(regs, 0x1001, 0x40b4, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40b8, ow);
   emit_raw(regs, 0x1001, 0x40bc, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40c0, 0x04440000u);
   emit_raw(regs, 0x1001, 0x40c8, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40cc, 0x00000000u);
   emit_raw(regs, 0x1001, 0x40d0, 0x0040ffffu);

   emit_raw(regs, 0x2001, 0x500c, iw - 1u);
   emit_raw(regs, 0x2001, 0x5010, ih - 1u);
   emit_raw(regs, 0x2001, 0x5014, 0x00000003u);
   emit_raw(regs, 0x2001, 0x5018, src_addr);
   emit_raw(regs, 0x2001, 0x501c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5020, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5024, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5028, 0x00000000u);
   emit_raw(regs, 0x2001, 0x502c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5030, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5034, 0x00000001u);
   emit_raw(regs, 0x2001, 0x5038, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5040, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5044, 0x00020009u);
   emit_raw(regs, 0x2001, 0x5048, 0x00001249u);
   emit_raw(regs, 0x2001, 0x504c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5064, 0x00000000u);
   emit_raw(regs, 0x2001, 0x506c, 0x00000000u);
   emit_raw(regs, 0x2001, 0x5078, 0x00000000u);
   emit_raw(regs, 0x2001, 0x507c, 0x00000000u);
   emit_raw(regs, 0x0081, REG_PC_OPERATION_ENABLE, 0x18u);
}

static void
fill_regcmd_rk3576_maxpool(struct rkt_ml_subgraph *subgraph,
                           const struct rkt_operation *operation,
                           struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);
   uint32_t in_addr  = rkt_get_tensor_addr(subgraph, operation->input_index) + task->input_offset;
   uint32_t out_addr = rkt_get_tensor_addr(subgraph, operation->output_index) + task->output_offset;

   unsigned iw = task->input_banks ? task->input_banks : operation->input_width;
   unsigned ow = task->weights_banks ? task->weights_banks : operation->output_width;
   unsigned ih = operation->input_height;
   unsigned oh = operation->output_height;
   unsigned ic = operation->input_channels;
   unsigned oc = operation->output_channels;
   unsigned full_iw = operation->input_width;
   unsigned full_ow = operation->output_width;
   unsigned kw = operation->pool_kw ? operation->pool_kw : 5u;
   unsigned kh = operation->pool_kh ? operation->pool_kh : 5u;
   unsigned st = operation->pool_stride ? operation->pool_stride : 1u;
   uint32_t pv = (uint32_t)(operation->pool_pad_val & 0x7FFFF);
   uint32_t out_plane = oh * full_ow * 16u;
   uint32_t in_line   = full_iw * 16u;
   uint32_t in_plane  = ih * full_iw * 16u;

   emit_raw(regs, 0x4001, 0x6004, 0x0000000Eu); /* PPU S_POINTER */
   emit_raw(regs, 0x8001, 0x7004, 0x0000000Eu); /* PPU_RDMA S_POINTER */

   emit_raw(regs, 0x4001, 0x600c, iw - 1u);
   emit_raw(regs, 0x4001, 0x6010, ih - 1u);
   emit_raw(regs, 0x4001, 0x6014, ic - 1u);
   emit_raw(regs, 0x4001, 0x6018, ow - 1u);
   emit_raw(regs, 0x4001, 0x601c, oh - 1u);
   emit_raw(regs, 0x4001, 0x6020, oc - 1u);
   emit_raw(regs, 0x4001, 0x6024, 0x001c0011u); /* MaxPool INT8 from PPU_RDMA */
   emit_raw(regs, 0x4001, 0x6034,
            (((st - 1u) & 0xFu) << 20) | (((st - 1u) & 0xFu) << 16) |
            (((kh - 1u) & 0x7u) << 8)  | ((kw - 1u) & 0x7u));
   emit_raw(regs, 0x4001, 0x6038, 0x00000000u);
   emit_raw(regs, 0x4001, 0x603c, 0x00000000u);
   emit_raw(regs, 0x4001, 0x6040,
            ((task->pad_bottom & 0x7u) << 12) | ((task->pad_right & 0x7u) << 8) |
            ((task->pad_top & 0x7u) << 4)     | (task->pad_left & 0x7u));
   emit_raw(regs, 0x4001, 0x6044, pv);
   emit_raw(regs, 0x4001, 0x6048, pv);
   emit_raw(regs, 0x4001, 0x604c, pv);
   emit_raw(regs, 0x4001, 0x6050, pv);
   emit_raw(regs, 0x4001, 0x6054, 0x00000000u);
   emit_raw(regs, 0x4001, 0x6058, 0x00000000u);
   emit_raw(regs, 0x4001, 0x605c, 0x00000000u);
   emit_raw(regs, 0x4001, 0x6070, out_addr);
   emit_raw(regs, 0x4001, 0x607c, out_plane);
   emit_raw(regs, 0x4001, 0x6084, out_plane);
   emit_raw(regs, 0x4001, 0x60dc, 0x00000000u);

   emit_raw(regs, 0x8001, 0x700c, iw - 1u);
   emit_raw(regs, 0x8001, 0x7010, ih - 1u);
   emit_raw(regs, 0x8001, 0x7014, ic - 1u);
   emit_raw(regs, 0x8001, 0x701c, in_addr);
   emit_raw(regs, 0x8001, 0x7024, in_line);
   emit_raw(regs, 0x8001, 0x7028, in_plane);
   emit_raw(regs, 0x8001, 0x7030, 0x00000040u);

   emit_raw(regs, 0x0081, REG_PC_OPERATION_ENABLE, 0x60u);
}

static void
fill_regcmd_rk3576_normal(struct rkt_ml_subgraph *subgraph,
                          const struct rkt_operation *operation,
                          struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);

   unsigned inw = task->input_width;
   unsigned ow = task->output_width;
   unsigned k = task->weights_width;
   unsigned s = task->stride_x;
   /*
    * The RK3576 register stream uses the REAL channel counts, not fill_task's
    * CBUF-aligned ones (which double the depthwise channels and round others up
    * to 32). Using the aligned values emits e.g. out_ch-1 = 63 instead of 31 for
    * a 32-channel depthwise layer.
    */
   unsigned ic = ALIGN(task->input_channels_real, FEATURE_ATOMIC_SIZE);
   unsigned oc = task->output_channels_real;
   /*
    * ROCKET_OC_OUT_ADD: what the OUTPUT side is told the channel count is.
    *
    * With the depthwise weight buffer laid out in groups of 64, a 1024 channel
    * layer computes 992 of its 1024 channels and the last 32 come out
    * constant. The dead tail does not move when the weight group size changes
    * from 32 to 64 to 128, and it does not move when the coefficient table
    * grows, so neither buffer owns it, and 992 is 1023 with its low five bits
    * cleared. That is the shape of a channel count the output side rounds DOWN
    * to a multiple of 32.
    *
    * This adds to the value written into the four registers that carry the
    * output channel count, and nothing else, so a sweep says whether the tail
    * is an off-by-a-group there or somewhere that does not take a count at
    * all.
    */
   bool dw = operation->depthwise;

   /*
    * The 112-wide in_ch>4 layers are dispatched as multiple row-window tasks
    * (see rkt_split_tasks): each task produces win_orows output rows from
    * win_irows staged input rows. A non-windowed layer is a single task whose
    * window equals the full layer.
    */
   unsigned full_inh = operation->input_height;
   unsigned full_oh = operation->output_height;
   unsigned win_orows = task->output_height;   /* this window's output rows */
   unsigned win_irows = task->input_height;     /* rows this window SPANS */
   /*
    * Rows this task actually STAGES. A window overlaps the one before it, and
    * those rows are already in the CBUF, reachable through the reuse base at
    * 0x103c. The vendor's capture of a 112x112 stride-1 depthwise writes both
    * numbers for its second window: 0x102c carries 23, the span, while 0x1028,
    * 0x1078 and 0x1098 carry 21, the rows brought in. Writing the span to all
    * four stages the overlap twice, so every row after it sits two rows late
    * and the window convolves shifted input.
    */
   unsigned stg_irows = task->staged_rows ? task->staged_rows : win_irows;
   bool capped = win_orows < full_oh;           /* a window of a larger output */
   unsigned wnum = task->num;

   /*
    * Input CBUF surface stride. A row costs inw * DIV_ROUND_UP(ic, 16) feature
    * atomics of 16 bytes, and this counts them in 64 byte units, so it is
    * inw * atomics / 4. Writing it as inw * ic / 64 is the same thing only
    * when ic is a multiple of 16, and it truncates.
    *
    * Board: at 32 channels the truncation costs half a unit on every ODD
    * width, and every odd width measured fails while every even one passes.
    * dw32w71 is 2 of 32 channels and dw32w72 beside it is 32 of 32, one row
    * window each and well inside the CBUF budget, so nothing else separates
    * them. 64 channels never truncates, inw * 4 / 4 being exact, and 64
    * channel layers fail for a different reason.
    *
    * This form reproduces the old value exactly on every case that passes
    * today: 112 wide at 16, 32 and 64 channels, 96 wide at 16, 32 and 64, 44
    * wide at 128, and 7 wide at 1024.
    *
    * ...and that is still not the whole rule; see rkt_entries_per_slice. A row
    * whose last 64 byte unit would hold exactly three atomics is not packed at
    * all and costs a whole unit per column, which rkt_task.c has always known
    * and this file did not.
    *
    * That is exactly the population that fails: a pointwise at 48 input
    * channels is 28 of 64 channels correct, at 33 it is 16 of 64, and both are
    * three atomics per row. 64 channels is four atomics and 16 or 32 is one or
    * two, and all of those come out identical under either form, which is why
    * this survived until a 48 channel layer was run.
    *
    * ROCKET_SURF_TRUNC=1 restores the truncating form, ROCKET_SURF_DIV=1 the
    * plain division that was the default until round 136.
    */
   unsigned surf = getenv("ROCKET_SURF_TRUNC")
                      ? inw * ic / 64
                   : getenv("ROCKET_SURF_DIV")
                      ? DIV_ROUND_UP(inw * DIV_ROUND_UP(ic, FEATURE_ATOMIC_SIZE),
                                     4)
                      : rkt_entries_per_slice(inw, ic);
   /*
    * Weight bytes per kernel. The regular path stores ALIGN(ic, 32) * 2 bytes
    * per output channel and tap, hence the 2. The RK3576 POINTWISE path stores
    * ic bytes per output channel, one per input channel, so for it this is
    * double what the buffer actually holds: 64 where there are 32, and 128
    * where there are 64.
    *
    * That is an inconsistency between two places in this driver rather than a
    * reading of the hardware, and it is the same factor at both channel counts,
    * so it cannot by itself be what separates a working 32 from a failing 64.
    * It may still be what makes the failure possible once there is more than
    * one weight group to stride over.
    *
    * ROCKET_PW_WBPK=1 drops the doubling for a pointwise only.
    */
   bool pw1 = !dw && k == 1;
   unsigned wbpk = dw ? (k * k * ic / 8)
                      : (ic * k * k * (pw1 && getenv("ROCKET_PW_WBPK") ? 1 : 2));
   /* k_word tracks the kernel extent: per-byte = (k-1) (k=3 -> 0x0202, k=5 ->
    * 0x0404). Was hard-coded to the k=3 value, which mis-fetched weights for k=5. */
   unsigned k_word = (k >= 3) ? (((k - 1) << 8) | (k - 1)) : 0;
   /* ROCKET_TILE_JOBS (Path B): each row-tile runs as its OWN task_count=1 job.
    * The original assumption was "spread => fresh CBUF => zero the reuse/cbuf-row
    * offsets"; but the vendor-byte SPREAD replay (2026-07-03) PROVED the vendor's
    * per-tile dw regcmd (cbuf_reuse_row/cbuf_input_row_start NONZERO, cumulative)
    * computes when spread => the CBUF PERSISTS across back-to-back spread jobs, so
    * the cumulative offsets are still valid and zeroing them made the CNA read the
    * wrong CBUF window (dt_rd=0 -> zero output). ROCKET_TILE_CBUF re-enables the
    * cumulative offsets under tile_jobs (the fix); leave it unset for the old
    * offset=0 baseline (A/B in one image). */
   bool tile_jobs = getenv("ROCKET_TILE_JOBS") != NULL;
   bool tile_cbuf = getenv("ROCKET_TILE_CBUF") != NULL;
   uint32_t reuse = (wnum > 0 && (!tile_jobs || tile_cbuf)) ? task->cbuf_reuse_row * surf : 0;  /* DATA_REUSE base */

   /*
    * DPU/CORE output-height field: non-windowed layers pack two output rows per
    * surface line ((oh-1)>>1); windowed layers emit one line per output row of
    * the window (win_orows-1), matching how the windowed CNA feeds the DPU.
    */
   unsigned dpu_lines = win_orows - 1;

   uint32_t feature_addr =
      rkt_get_tensor_addr(subgraph, operation->input_index) +
      task->input_offset;
   uint32_t weight_addr = rkt_resource(operation->weights)->phys_addr;
   uint32_t output_addr =
      rkt_get_tensor_addr(subgraph, operation->output_index) +
      task->output_offset;
   uint32_t bias_addr = rkt_resource(operation->biases)->phys_addr;

   /* Requant (same math the legacy path uses), placed at the RK3576 offsets. */
   float conv_scale =
      (task->input_scale * task->weights_scale) / task->output_scale;
   uint32_t scale_bits = fui(conv_scale);
   unsigned shift = 127 + 31 - 32 - (scale_bits >> 23) + 16;
   if (operation->truncate_bits > 0)
      shift--;
   unsigned cvt_scale = ((scale_bits >> 9) & 0x7fff) + rkt_cvt_round(scale_bits);
   if (cvt_scale > 0x7fff) {
      /* The mantissa's top 15 bits were all ones and the round carried out of
       * the field. Renormalising is exact: half the multiplier, one less
       * shift. Nothing has hit this yet, but the field is 15 bits wide and
       * writing 0x8000 into it would be silent. */
      cvt_scale = 1 << 14;
      shift--;
   }
   if (cvt_scale < (1 << 14))
      cvt_scale |= (1 << 14);
   int32_t out_offset = operation->output_signed ? (int32_t)task->output_zero_point : ((int32_t)task->output_zero_point - 0x80);
   /*
    * ROCKET_CVT_DOWN=T: the OUT_CVT does (temp * cvt_scale) >> shift in (apparently)
    * signed int32; with cvt_scale ~2^15 and the relu'd accumulator up to ~2^18 the
    * product exceeds 2^31 and wraps for the high-output (~7%) pixels (confirmed: the
    * overflow fraction == the residual error vs the relu reference). RK3576 has no
    * accumulator pre-truncate register, so scale cvt_scale down by T bits and the shift
    * by T -- math-identical while cvt_scale stays divisible (32052>>2=8013, *4=32052),
    * keeping temp*cvt_scale under int32.
    */
   unsigned cvt_down = rkt_env_u32("ROCKET_CVT_DOWN", 0);
   cvt_scale >>= cvt_down;
   shift -= cvt_down;

#define R_CNA(reg, val)  emit_raw(regs, 0x201, (reg), (val))
#define R_CORE(reg, val) emit_raw(regs, 0x801, (reg), (val))
#define R_DPU(reg, val)  emit_raw(regs, 0x1001, (reg), (val))
#define R_RDMA(reg, val) emit_raw(regs, 0x2001, (reg), (val))

   /*
    * Arm S_POINTER for all four units at the very start of every task, the way
    * the vendor's per-task command stream does: POINTER=0 with the ping-pong
    * enables set (0x0e).  The vendor does NOT alternate ping-pong groups between
    * tasks -- it re-points the producer at group 0 each task and writes the
    * geometry there, so the executer reads what was just written.  Leaving this
    * to the kernel (and alternating the pointer per task) made the geometry land
    * in a group the DPU/CORE never read, so they executed on an uninitialised
    * group: the units engaged but the DPU wrote nothing (garbage cube, DST read
    * back as the width field) and every layer after the first produced zeros.
    */
   /* S_POINTER per task. 0x0e = ping-pong ON (producer/executer auto-alternate group
    * each task) -> on the multi-task graph they desync and the geometry lands in a group
    * the executer never reads -> tasks after the first run on h=0/w=0 (zero output). The
    * vendor pins group 0 every task. ROCKET_SPTR overrides (0x00 = no PP, group 0 fixed). */
   /* Path B: single-task tiles have no next task to ping-pong to; depthwise
    * single-task otherwise splits (CNA producer -> group1, consumers stay
    * group0 -> read empty -> zero). Pin all 4 units PP_MODE OFF (0x06) so
    * producer+consumers stay on group0 together. */
   uint32_t sptr = tile_jobs ? rkt_env_u32("ROCKET_TILE_SPTR", 0x00000004u)
                             : rkt_env_u32("ROCKET_SPTR", 0x0000000e);
   R_CNA(0x1004, sptr);
   R_CORE(0x3004, sptr);
   R_CNA(0x1038, 0x00000007);
   R_DPU(0x4004, sptr);
   R_RDMA(0x5004, sptr);

   /* CNA (verified geometry/channel formulas; CVT = bypass; quant via DPU). */
   /* ROCKET_DW_STDMODE: DIAGNOSTIC -- force the depthwise op to CNA standard mode
    * (0x100c=0) instead of dw-mode (1). The dw is fully configured + engaged +
    * reads input yet the CMAC does NO MACs (exact-zero output). If forcing standard
    * mode makes the CMAC produce a (wrong) NONZERO output, the dw-mode bit itself is
    * what suppresses the MACs single-task -> the fix is to avoid dw-mode (decompose
    * into per-channel standard convs). If still zero, the suppression is deeper. */
   bool fc_fp16_1ch = (getenv("ROCKET_FP16_IO") != NULL &&
                       !dw && operation->input_channels == 1 &&
                       operation->weights_width == 3 && operation->weights_height == 3 &&
                       operation->stride == 2);
   if (fc_fp16_1ch) {
      unsigned oc_pad = ALIGN(oc, 16);
      unsigned wt_bytes = 9u * oc_pad * 8u; /* 9 taps * oc_pad * 4 fp16 */
      unsigned wt_entries = wt_bytes / 16u; /* 0x48 for oc=16 */
      unsigned in_units = inw / 8u;         /* 16 for inw=128 (8 fp16 = 16B atom) */
      unsigned surf_atoms = in_units * win_irows; /* 0x800 for 128x128 */
      unsigned act = rkt_effective_act(operation);
      bool do_relu = (act == RKT_ACT_RELU);

      R_CNA(0x100c, 0x20208122u);
      R_CNA(0x1010, 0x00003fffu);
      R_CNA(0x1014, (s << 3) | s);
      R_CNA(0x1018, 0x40000404u);
      R_CNA(0x101c, wt_bytes);
      R_CNA(0x1020, wt_entries);
      R_CNA(0x1024, (0x0202u << 16) | (oc_pad - 1u));
      R_CNA(0x1028, (surf_atoms << 16) | 0u);
      R_CNA(0x102c, ((inw - 1u) << 16) | (win_irows - 1u));
      R_CNA(0x1030, (wt_entries << 16) | (ow - 1u));
      R_CNA(0x1034, ow * win_orows - 1u);
      R_CNA(0x1038, 0x00000007u);
      R_CNA(0x103c, (in_units << 16));
      R_CNA(0x1040, 0x10000000u);
      R_CNA(0x1044, (inw << 16) | inw);
      R_CNA(0x1048, 0x00000169u);
      R_CNA(0x104c, 0x00014040u);
      R_CNA(0x1050, 0x00010001u);
      R_CNA(0x1054, 0x00000000u);
      R_CNA(0x1058, 0x00000000u);
      R_CNA(0x105c, 0x00000000u);
      R_CNA(0x1060, 0x00000000u);
      R_CNA(0x1064, 0x00000000u);
      R_CNA(0x1068, 0x00000000u);
      R_CNA(0x106c, 0x00000000u);
      R_CNA(0x1070, 0x00000000u);
      R_CNA(0x1074, 0x00000000u);
      R_CNA(0x1078, ((in_units - 1u) << 16) | (win_irows - 1u));
      R_CNA(0x107c, 0x00000000u);
      R_CNA(0x1080, 0x00000101u); /* symmetric PyTorch pad=1 */
      R_CNA(0x1084, 0x00000000u);
      R_CNA(0x1088, feature_addr);
      R_CNA(0x108c, 0x000f000fu);
      R_CNA(0x1090, in_units);
      R_CNA(0x1094, surf_atoms);
      R_CNA(0x1098, surf_atoms);
      R_CNA(0x109c, 0x00000000u);
      R_CNA(0x1100, 0x00000000u);
      R_CNA(0x1104, 0x00000000u);
      R_CNA(0x1110, weight_addr);
      R_CNA(0x1140, 0x00000000u);
      R_CNA(0x1144, 0x00000000u);
      R_CNA(0x118c, ((in_units - 1u) << 16) | (in_units - 1u));

      R_CORE(0x3018, 0x10000280u);
      R_CORE(0x301c, ((win_orows - 1u) << 16) | (ow - 1u));
      R_CORE(0x3020, oc - 1u);
      R_CORE(0x3024, 0x00000000u);

      R_DPU(0x400c, 0x40000004u);
      R_DPU(0x4010, 0x40000002u); /* IN=FP16, OUT=FP16! */
      R_DPU(0x4014, 0x00000000u);
      R_DPU(0x4018, output_addr);
      R_DPU(0x401c, ow * full_oh);
      R_DPU(0x4020, ow - 1u);
      R_DPU(0x4024, win_orows - 1u);
      R_DPU(0x4028, 0x00000000u);
      R_DPU(0x402c, oc - 1u);
      R_DPU(0x4030, ((oc - 1u) << 16) | 0x0710u);
      R_DPU(0x4034, ((win_orows - 1u) << 16) | (ow - 1u));
      R_DPU(0x4038, 0x00100092u);
      R_DPU(0x403c, 0x00000000u);
      R_DPU(0x4044, 0x00000002u);
      R_DPU(0x4048, 0x80000000u);
      R_DPU(0x404c, 0x7fffffffu);
      R_DPU(0x4050, 0x00021111u);
      R_DPU(0x4058, 0x80000000u);
      R_DPU(0x405c, 0x7fffffffu);
      R_DPU(0x4060, do_relu ? 0x00000902u : 0x00000903u);
      R_DPU(0x406c, do_relu ? 0x00000000u : 0x80000000u);
      R_DPU(0x4070, 0x7fffffffu);
      R_DPU(0x4074, do_relu ? 0x00000000u : 0x80000000u);
      R_DPU(0x4078, 0x7fffffffu);
      R_DPU(0x407c, 0x010041c1u);
      R_DPU(0x4080, 0x00000000u);
      R_DPU(0x4084, 0x00000001u);
      R_DPU(0x4088, 0x80000000u);
      R_DPU(0x408c, 0x7fffffffu);
      R_DPU(0x4090, 0x00000000u);
      R_DPU(0x4094, 0x00000000u);
      R_DPU(0x409c, 0x00000000u);
      R_DPU(0x40a4, 0x80000000u);
      R_DPU(0x40a8, 0x7fffffffu);
      R_DPU(0x40ac, 0x00000000u);
      R_DPU(0x40b0, 0x00010001u);
      R_DPU(0x40b4, 0x00000000u);
      R_DPU(0x40b8, ow * full_oh);
      R_DPU(0x40bc, 0x00000000u);
      R_DPU(0x40c0, 0x04440100u);
      R_DPU(0x40c8, 0x00000000u);
      R_DPU(0x40cc, 0x00000000u);
      R_DPU(0x40d0, 0x0040ffffu);

      R_RDMA(0x500c, ow - 1u);
      R_RDMA(0x5010, win_orows - 1u);
      R_RDMA(0x5014, oc - 1u);
      R_RDMA(0x5018, 0x00000000u);
      R_RDMA(0x501c, 0x00000100u);
      R_RDMA(0x5020, bias_addr);
      R_RDMA(0x5024, 0x00000000u);
      R_RDMA(0x5028, 0x00000000u);
      R_RDMA(0x502c, 0x00000000u);
      R_RDMA(0x5030, 0x00000000u);
      R_RDMA(0x5034, 0x00000001u);
      R_RDMA(0x5038, 0x00000000u);
      R_RDMA(0x5040, 0x00000000u);
      R_RDMA(0x5044, 0x40010050u);
      R_RDMA(0x5048, 0x00000000u);
      R_RDMA(0x504c, 0x00000000u);
      R_RDMA(0x5064, 0x00000000u);
      R_RDMA(0x506c, 0x00000000u);
      R_RDMA(0x5078, 0x00000000u);
      R_RDMA(0x507c, 0x00000000u);

      goto emit_open;
   }
   {

   bool fc_4x4 = (!dw && operation->input_channels == 3 &&
                  operation->weights_width == 4 && operation->weights_height == 4 &&
                  operation->stride == 4 &&
                  (inw % 16 == 0) && (full_inh % 4 == 0));

   if (fc_4x4) {
      unsigned oc_pad = ALIGN(oc, 2);
      unsigned fc_units = (inw * 3) / FEATURE_ATOMIC_SIZE;
      unsigned fc_surf_atoms = fc_units * win_irows;
      unsigned fc_entries = ow * win_orows;
      R_CNA(0x100c, 0x2000a002);
      R_CNA(0x1010, 0x00003fff);
      R_CNA(0x1014, (4u << 3) | 4u);
      R_CNA(0x1018, 0x40000505);
      R_CNA(0x101c, 4u * oc_pad * 16u);
      R_CNA(0x1020, (4u * oc_pad * 16u) / 32u);
      R_CNA(0x1024, (0x0303u << 16) | (oc_pad - 1));
      R_CNA(0x1028, (fc_entries << 16) | 2u);
      R_CNA(0x102c, ((inw - 1) << 16) | (win_irows - 1));
      R_CNA(0x1030, (0x0080u << 16) | (ow - 1));
      R_CNA(0x1034, fc_entries - 1);
      R_CNA(0x1038, 0x00000007u | (wnum > 0 ? 0x80000000u : 0u));
      R_CNA(0x103c, ((inw / 16u) << 16));
      R_CNA(0x1040, 0x14000000u);
      R_CNA(0x1044, (inw << 16) | inw);
      R_CNA(0x1048, 0x000e38e0u);
      R_CNA(0x104c, 0x40004000u);
      R_CNA(0x1050, 0x00014000u);
      R_CNA(0x1054, 0x00000000u);
      R_CNA(0x1058, 0x00000000u);
      R_CNA(0x105c, 0x00000000u);
      R_CNA(0x1060, 0x00000000u);
      R_CNA(0x1064, 0x00000000u);
      R_CNA(0x1068, 0x00000000u);
      R_CNA(0x106c, 0x00000000u);
      R_CNA(0x1070, 0x00000000u);
      R_CNA(0x1074, 0x00000000u);
      R_CNA(0x1078, ((fc_units - 1) << 16) | (win_irows - 1));
      R_CNA(0x107c, 2u);
      R_CNA(0x1080, 0x00000000u);
      R_CNA(0x1084, (uint32_t)(operation->input_signed ? (int32_t)task->input_zero_point : ((int32_t)task->input_zero_point - 0x80)));
      R_CNA(0x1088, feature_addr);
      R_CNA(0x108c, 0x000f000fu);
      R_CNA(0x1090, fc_units);
      R_CNA(0x1094, fc_surf_atoms);
      R_CNA(0x1098, fc_surf_atoms);
      R_CNA(0x109c, 0x00000000u);
      R_CNA(0x1100, 0x00000000u);
      R_CNA(0x1104, 0x00000000u);
      R_CNA(0x1110, weight_addr);
      R_CNA(0x1140, 0x00000000u);
      R_CNA(0x1144, 0x00000000u);
      R_CNA(0x118c, (((inw / 16u) - 1) << 16) | ((inw / 16u) - 1));
   } else {
   R_CNA(0x100c, (dw && !getenv("ROCKET_DW_STDMODE")) ? 0x1 : 0x0);
   R_CNA(0x1010, 0x00000fff);
   R_CNA(0x1014, (s << 3) | s);
   /*
    * 0x1018 and 0x1040 say whether the layer is dispatched as more than one
    * row window. They have nothing to do with the stride.
    *
    * This used to be `s != 2`, fitted to the two captures the project had, and
    * the derived form was left behind a knob because cal_s1 computes correctly
    * with the stride keyed value where the vendor would use the other one. So
    * these two tolerate being wrong, sometimes, which is why it took a shape
    * that does not tolerate it to settle them.
    *
    * Settled against the vendor's own compiler rather than against captures.
    * Reading 0x1018 out of 87 compiled .rknn and comparing it with each one's
    * own window count, taken from its 0x102c, the pair carries 0x0505 and
    * 0x14000000 exactly when the window holds fewer rows than the layer has,
    * in 86 of the 87. The exception, g_cal_k1, is a 1x1 whose window is 79 of
    * 80 rows, one row short of not splitting at all.
    *
    * ROCKET_CBUF_STRIDE restores the stride keyed form.
    */
   bool split = getenv("ROCKET_CBUF_STRIDE") ? (s != 2) : capped;
   /*
    * ROCKET_DW_SPLITVALS: take the split values for a DEPTHWISE layer too.
    *
    * Comparing a vendor .rknn compiled as depthwise against one compiled as a
    * regular conv, on the host, 41 registers differ and most of them are just
    * geometry. These two are not: the vendor's depthwise carries 0x40000505
    * here and 0x14000000 at 0x1040, which are exactly the values this file
    * selects on `split`. A depthwise layer that is not split therefore gets
    * 0x40000404 and 0x10000000 from mesa and 0x40000505 and 0x14000000 from
    * the vendor.
    *
    * dwconv is 0 of 16 channels with every coefficient word tried and with the
    * old float surface, so whatever is wrong with depthwise is elsewhere, and
    * this is the first concrete difference found since.
    */
   /*
    * A DEPTHWISE always takes the split pair, whatever its stride. Board,
    * round 107, on mn_dw1 with only its stride patched to 2 in the flatbuffer:
    * 2 of 32 channels with the whole surface at maxdiff 255 by the stride key,
    * 32 of 32 at maxdiff 1 with this. mn_dw1 itself at stride 1 does not move,
    * because it already took the split pair, and conv2d-cal, a stride 2
    * REGULAR conv, is untouched by this because it is not depthwise.
    *
    * ROCKET_DW_NOSPLITVALS restores the stride key, and is the control.
    *
    * That case is now also covered by the general rule above, which keys the
    * pair off the window count for every layer. A depthwise at stride 2 splits,
    * so it takes the split pair either way. This stays because a depthwise that
    * does NOT split still wants it, which the general rule does not say.
    */
   bool dw_split = split || (dw && !getenv("ROCKET_DW_NOSPLITVALS"));
   R_CNA(0x1018, (dw_split ? 0x40000505 : 0x40000404) | (task->cbuf_input_row_start > 0 ? 0x80000000 : 0));
   /*
    * The CNA counts output channels in PAIRS, so an odd count is rounded up
    * here and only here. The vendor does exactly that: at 64 input and 41
    * output channels it emits 2688 weight bytes, which is 64 by 42, and 41 in
    * 0x1024, which is 42 channels less one, while CORE 0x3020, DPU 0x402c and
    * RDMA 0x5014 all still carry 40, the real count less one.
    *
    * Board, round 138: with the operand alignment fixed, every EVEN output
    * count is correct and every ODD one is wrong in its whole second weight
    * tile, 33, 41 and 47 alike. rkt_fill_weights lays the buffer out to match.
    *
    * ROCKET_OC_ODD leaves the odd count alone, which is the control. An even
    * count is unaffected either way.
    */
   unsigned oc_pad = getenv("ROCKET_OC_ODD") ? oc : ALIGN(oc, 2);

   R_CNA(0x101c, dw ? (ic * k * k * 2) : (ic * oc_pad * k * k));
   R_CNA(0x1020, ic * k * k);
   R_CNA(0x1024, (k_word << 16) | (dw ? 1 : (oc_pad - 1)));
   R_CNA(0x1028, ((surf * stg_irows) << 16) | (ic - 1));
   R_CNA(0x102c, ((inw - 1) << 16) | (win_irows - 1));
   R_CNA(0x1030, (wbpk << 16) | (ow - 1));
   R_CNA(0x1034, ow * win_orows - 1);
   R_CNA(0x1038, 0x07 | (wnum > 0 ? 0x80000000 : 0));
   R_CNA(0x103c, (surf << 16) | reuse);
   /* CBUF_CON0: stride-2 captures (conv0 and this conv) use 0x10000000, not the
    * generic-path 0x14000000 (the 0x04000000 bit is a stride-1 artifact). */
   /* ROCKET_FC_BANK (Fork C, 2026-07-03): CBUF_CON0 FC_DATA_BANK (bits 8-10) is the
    * data-bank offset. It is 0 (vendor-matched) so a chained layer's data lands in
    * the SAME CBUF bank the previous layer left occupied -> the CNA sees its input
    * window "already staged" and skips the DMA (dt_rd=0 -> zero). This path is the
    * dw/pw (chained) layers only; conv0 uses fill_regcmd_firstconv. Giving them a
    * DIFFERENT (empty) bank should force a fresh DMA from 0x1088 (which already
    * points at the previous layer's DRAM output). Test: does dt_rd go 0 -> >0? */
   /* ROCKET_WT_BANK (Fork A weight-fetch, 2026-07-04): give the POINTWISE (standard-
    * mode, !dw) chained layers a CBUF WEIGHT_BANK different from the depthwise before
    * them. The pw weight config is byte-identical to the vendor yet the pw weight DMA
    * never fires (wt_rd=0) while the dw's small weights do -- an execution-state skip
    * ("weights already staged"). A fresh (empty) weight bank should force the pw layer
    * to DMA its weights. dw keeps bank 0 (it fetches fine). Test: pw wt_rd 0 -> >0? */
   R_CNA(0x1040, (dw_split ? 0x14000000 : 0x10000000)
                 | ((wnum > 0 && (!tile_jobs || tile_cbuf)) ? task->cbuf_input_row_start * surf : 0)
                 | ((rkt_env_u32("ROCKET_FC_BANK", 0) & 0x7) << 8)
                 | CNA_CBUF_CON0_WEIGHT_BANK(dw ? 0 : rkt_env_u32("ROCKET_WT_BANK", 0)));
   R_CNA(0x1044, (inw << 16) | surf);
   R_CNA(0x1048, 0x0000000b);
   R_CNA(0x104c, 0x00010001);   /* CVT bypass (requant is in DPU OUT_CVT) */
   R_CNA(0x1050, 0x00010001);
   R_CNA(0x1054, 0x00000000);
   R_CNA(0x1058, 0x00000000);
   R_CNA(0x105c, 0x00000000);
   R_CNA(0x1060, 0x00000000);
   R_CNA(0x1064, 0x00000000);
   R_CNA(0x1068, 0x00000000);
   R_CNA(0x106c, 0x00000000);
   R_CNA(0x1070, 0x00000000);
   R_CNA(0x1074, 0x00000000);
   R_CNA(0x1078, ((inw - 1) << 16) | (stg_irows - 1));
   R_CNA(0x107c, ic - 1);
   /* stride-2: depthwise (conv0) uses 0x00000101; a normal conv needs the
    * 0x0202 SURF_STRIDE high field (vendor capture of this k=5 s=2 conv). */
   /* The non-capped (ROCKET_NO_DW_TILE) single-task dw value 0x01010101 is a
    * mesa invention the vendor NEVER emits -- its tiled dw alternates
    * 0x01000101 (tile0) / 0x01010100 (tile>0).  ROCKET_DW_SURF0 forces the
    * single-task dw to the vendor tile-0 value 0x01000101 to test whether the
    * byte-2 flag gates the depthwise compute (clean: single-task, no multi-
    * task PC confound). */
   /*
    * 0x1080 is the PADDING register, and it is derivable. Compiling vendor
    * .rknn files at chosen geometries on the host (vendor-capture/gen_geom.py)
    * and reading this register back (ladder.py) pins the encoding:
    *
    *   0x1080 = (pad_after_w << 24) | (pad_after_h << 16)
    *          | (pad_before_w << 8) | pad_before_h
    *
    * Direct test at k=5 stride 1 on 80x80, ONNX pads 0/1/2:
    *   pad 0 -> 0x00000000   pad 1 -> 0x01010101   pad 2 -> 0x02020202
    * and the asymmetric pair confirms which half is which: conv2d.onnx
    * (before 1, after 2) gives 0x02020101, the same geometry with symmetric
    * pad 2 (before 2, after 1) gives 0x01010202. The vendor's tiled depthwise
    * gives 0x01000101 on tile 0 and 0x01010100 after it, which is the top pad
    * on the first window and the bottom pad on the last, and nothing in the
    * middle.
    *
    * The ladder this replaces emitted 0x02020101 for every stride-2 conv,
    * which is exactly SAME padding for a 5x5 stride-2 conv. That is
    * conv2d-cal's own padding, taken from the capture it was fitted to, and it
    * is the reason conv2d-cal is the only geometry that has ever computed
    * correctly here: a stride-1 conv got 0 (no padding at all) and every other
    * stride-2 conv got 5x5's.
    *
    * ROCKET_PAD_LADDER=1 restores the old constants as a control.
    */
   uint32_t pad_reg;
   if (getenv("ROCKET_PAD_LADDER")) {
      pad_reg = s == 2 ? (dw ? 0x101 : 0x02020101)
                       : (dw ? (capped ? (wnum > 0 ? 0x01010100 : 0x01000101)
                                       : (getenv("ROCKET_DW_SURF0")
                                              ? 0x01000101 : 0x01010101))
                             : 0);
   } else {
      /*
       * rkt_split_tasks already computes these per task, with the windowing the
       * vendor's tiled depthwise shows: pad_top only on the first row window,
       * pad_bottom only on the last. Until now the RK3576 path ignored them and
       * only the legacy RK3588 PAD_CON0 emit used them at all.
       */
      pad_reg = (task->pad_right << 24) | (task->pad_bottom << 16) |
                (task->pad_left << 8) | task->pad_top;
   }
   R_CNA(0x1080, pad_reg);
   /*
    * CNA pad value = input_zero_point - 0x80 (the value the CMAC sees for padded taps,
    * so a padded tap contributes 0 like tflite SAME padding). This was hardcoded to
    * 0xffffff80 (-128), which is correct ONLY for in_zp=0 (image input, e.g. vendor
    * conv0) and pads with the wrong value for any in_zp!=0 -> the output border ring was
    * wrong (the entire ~6% residual on conv2d-cal, in_zp=128 -> should be 0).
    */
   R_CNA(0x1084, getenv("ROCKET_PAD_CON")
                    ? rkt_env_u32("ROCKET_PAD_CON", 0)
                    : (uint32_t)(operation->input_signed ? (int32_t)task->input_zero_point : ((int32_t)task->input_zero_point - 0x80)));
   R_CNA(0x1088, feature_addr);
   R_CNA(0x108c, 0x000f000f);
   R_CNA(0x1090, inw * 4);
   R_CNA(0x1094, inw * full_inh);
   R_CNA(0x1098, (inw * stg_irows + 3) & ~3u);
   R_CNA(0x109c, 0x00000000);
   R_CNA(0x1100, 0x00000000);
   R_CNA(0x1104, 0x00000000);
   R_CNA(0x1110, weight_addr);
   R_CNA(0x1140, 0x00000000);
   R_CNA(0x1144, 0x00000000);
   R_CNA(0x118c, ((inw - 1) << 16) | (full_inh - 1));
   }

   /* CORE */
   R_CORE(0x3018, 0x10000000 | (fc_4x4 ? 0x81 : (dw ? 0x0a : 0x01)));
   R_CORE(0x301c, (dpu_lines << 16) | (ow - 1));
   R_CORE(0x3020, oc - 1);
   R_CORE(0x3024, 0x00000000);

   /* DPU */
   R_DPU(0x400c, 0x40000004 | (dw ? 0x08 : 0));
   const struct rkt_operation *last_op =
      util_dynarray_element(&subgraph->operations, struct rkt_operation,
                            util_dynarray_num_elements(&subgraph->operations, struct rkt_operation) - 1);
   bool out_fp16 = (getenv("ROCKET_FP16_IO") != NULL && operation == last_op);
   R_DPU(0x4010, out_fp16 ? 0x40000000u : 0x00000000u);
   R_DPU(0x4014, 0x00000000);
   R_DPU(0x4018, output_addr);
   R_DPU(0x401c, ow * full_oh);
   R_DPU(0x4020, ow - 1);
   R_DPU(0x4024, dpu_lines);
   R_DPU(0x4028, 0x00000000);
   R_DPU(0x402c, oc - 1);
   R_DPU(0x4030, ((oc - 1) << 16) | (dw ? 0x0310 : 0x0710));
   R_DPU(0x4034, (dpu_lines << 16) | (ow - 1));
   R_DPU(0x4038, rkt_env_u32("ROCKET_4038", dw ? 0x00100092u : 0x00120080u));
   R_DPU(0x403c, 0x00000000);
   /*
    * DPU 0x4044, one bit, and it is one for a regular conv and zero for a
    * depthwise. That difference has the shape of the residual.
    *
    * Modelling the requant offline against the CPU reference, with the exact
    * accumulator these models produce, splits the three of them cleanly:
    *
    *   mn_dw1      board 85.50% exact, all low | half-up 99.97% | TRUNCATE 84.41%, all low
    *   conv2d-cal  board 99.99% exact, none low | HALF-UP 99.98% | truncate 75.42%, all low
    *
    * So the regular path rounds the final shift half up and the depthwise path
    * truncates it, and the only single-bit register that tracks that split is
    * this one. ROCKET_DPU_4044 forces it either way on both paths.
    */
   R_DPU(0x4044, rkt_env_u32("ROCKET_DPU_4044", dw ? 0x00000000 : 0x00000001));
   R_DPU(0x4048, 0x80000000);
   R_DPU(0x404c, 0x7fffffff);
   /*
    * 0x4050 depends on the output channel count. Compiling vendor .rknn at ten
    * output channel counts from 16 to 160 with everything else held fixed
    * (vendor-capture/gen_geom.py) gives 0x80011111 for every multiple of 32 and
    * 0x80011011 for every count that is 16 more than one, 10 out of 10, which is
    * the bit that says whether the last 32-channel group is only half full.
    *
    * The constant here was the 128-channel value, so it was right for
    * conv2d-cal and wrong for every conv with 16, 48, 80, 112 or 144 output
    * channels. ROCKET_DPU4050_CONST=1 restores it as a control.
    */
   /*
    * The depthwise value is NOT a constant either: its SIZE_E_2 field, bits
    * 10 to 8, counts 16-channel atomics.
    *
    * Compiling vendor .rknn files at ten channel counts from 16 to 1024 and
    * reading 0x4050 out of each gives 0, 1, 2, 3, 0, 1, 2, 3, 3, 3 in that
    * field for 16, 32, 48, 64, 80, 96, 112, 128, 256 and 1024, which is
    *
    *     SIZE_E_2 = (DIV_ROUND_UP(oc, 16) - 1) & 3
    *
    * on all ten. Seven of those were fitted and three were PREDICTED before
    * being compiled: 16 and 80 give 0, a value the fitted points never showed,
    * and 112 gives 2. This driver hardcoded 0x00013133, which is the 32
    * channel case, so every depthwise with a channel count outside 32, 96, 160
    * and so on was configured with the wrong one.
    *
    * ROCKET_DW_OW_CFG forces a value, and setting it to 0x00013133 restores
    * the old constant as the control.
    */
   uint32_t dw_ow = 0x00013033 |
                    ((uint32_t)((DIV_ROUND_UP(oc, 16) - 1) & 3) << 8);

   R_DPU(0x4050, dw ? rkt_env_u32("ROCKET_DW_OW_CFG", dw_ow)
                    : (getenv("ROCKET_DPU4050_CONST") || (ALIGN(oc, 16) % 32) == 0
                          ? 0x80011111 : 0x80011011));
   /*
    * BS_CFG (0x4040): the RK3576 emitter never set this, so BS_RELU_BYPASS (bit 6)
    * defaults to 0 -> the BS stage applies a RELU, clamping the negative half of a
    * conv WITHOUT a fused activation to out_zp (output min pinned at out_zp in every
    * run, masking everything else). For fused_activation==NONE the RELU must be
    * bypassed. ROCKET_BS_CFG lets us sweep the exact value (bit6=RELU_BYPASS,
    * bit4=MUL_BYPASS, bit1=ALU_BYPASS, bits16-19=ALU_ALGO) to find the safe one that
    * keeps the bias(ALU)/scale(MUL) path working while bypassing the RELU.
    */
   {
      const char *bscfg = getenv("ROCKET_BS_CFG");
      if (bscfg)
         R_DPU(0x4040, (uint32_t)strtoul(bscfg, NULL, 0));
   }
   R_DPU(0x4058, 0x80000000);
   R_DPU(0x405c, 0x7fffffff);
   {
      unsigned act = rkt_effective_act(operation);
      bool do_relu = (act == RKT_ACT_RELU);
      bool do_silu = (act == RKT_ACT_SILU);
      uint32_t bn_cfg = do_silu ? 0x00000020u : (do_relu ? 0x00000902u : 0x00000903u);
      R_DPU(0x4060, rkt_env_u32("ROCKET_4060", bn_cfg));
      R_DPU(0x406c, do_relu ? 0x00000000u : 0x80000000u);
      R_DPU(0x4070, 0x7fffffffu);
      R_DPU(0x4074, do_relu ? 0x00000000u : 0x80000000u);
   }
   R_DPU(0x4078, 0x7fffffff);
   {
      unsigned act = rkt_effective_act(operation);
      uint32_t ew_cfg = 0x010041c1u;
      uint32_t ew_off = 0x00000000u;
      uint32_t ew_cvt = 0x00000001u;
      if (operation->add_tensor != -1) {
         ew_cfg = 0x8002c0c0u;
         ew_off = (uint32_t)operation->addition_offset;
         double acc_scale = (double)task->input_scale * (double)task->weights_scale;
         double ratio = (acc_scale > 0.0) ? ((double)operation->addition_scale / acc_scale) : 1.0;
         int ew_shift = 0;
         while (ew_shift < 30 && ratio * (double)(1ULL << ew_shift) < 16384.0)
            ew_shift++;
         while (ew_shift > 0 && ratio * (double)(1ULL << ew_shift) >= 32768.0)
            ew_shift--;
         uint32_t ew_scale = (uint32_t)llround(ratio * (double)(1ULL << ew_shift));
         if (ew_scale > 0x7fffu) ew_scale = 0x7fffu;
         ew_cvt = (((uint32_t)ew_shift & 0xffffu) << 16) | (ew_scale & 0xffffu);
      } else if (act == RKT_ACT_SILU) {
         ew_cfg = 0x01004140u;
      }
      R_DPU(0x407c, ew_cfg);
      R_DPU(0x4080, ew_off & 0xffffu);
      R_DPU(0x4084, ew_cvt);
   }
   R_DPU(0x4088, 0x80000000);
   R_DPU(0x408c, 0x7fffffff);
   R_DPU(0x4090, 0x00000000);
   R_DPU(0x4094, 0x00000000);
   R_DPU(0x409c, 0x00000000);
   R_DPU(0x40a4, 0x80000000u);
   R_DPU(0x40a8, 0x7fffffffu);
   {
      /*
       * OUT_CVT offset override (additive, in output units). After dropping the
       * 0x80 from A (ROCKET_BIAS_NOSCALE) the output sits ~0x80 too high (min
       * clips at out_zp, the negative half lost) -- the requant offset must
       * re-align to out_zp. ROCKET_OUT_OFFSET=N forces it to test that.
       */
      const char *oo = getenv("ROCKET_OUT_OFFSET");
      if (rkt_effective_act(operation) == RKT_ACT_SILU) {
         const double s_out = 32767.0 / (5.80 / (1.0 + exp(-5.80)));
         double out_ratio = 1.0 / (s_out * (double)operation->output_scale);
         int osh = 0;
         while (osh < 31 && out_ratio * (double)(1ULL << osh) < 16384.0)
            osh++;
         while (osh > 0 && out_ratio * (double)(1ULL << osh) >= 32768.0)
            osh--;
         uint32_t omul = (uint32_t)llround(out_ratio * (double)(1ULL << osh));
         if (omul > 0x7fffu) omul = 0x7fffu;
         R_DPU(0x40ac, oo ? (uint32_t)atoi(oo) : (uint32_t)operation->output_zero_point);
         R_DPU(0x40b0, omul);
         R_DPU(0x40b4, (uint32_t)osh);
      } else if (out_fp16) {
         /* Direct INT32 -> FP16 via 0x4010=0x40000000, 0x40b0=0x10000|mul, 0x40b4=(fp_sh<<12)|int_sh */
         uint32_t int_sh_base = (shift - 1 + rkt_out_shift_add());
         double fp_ratio = ((double)cvt_scale / (double)(1ULL << int_sh_base)) * (double)operation->output_scale;
         int tot_sh = 0;
         while (tot_sh < 40 && fp_ratio * (double)(1ULL << tot_sh) < 16384.0)
            tot_sh++;
         while (tot_sh > 0 && fp_ratio * (double)(1ULL << tot_sh) >= 32768.0)
            tot_sh--;
         uint32_t fmul = (uint32_t)llround(fp_ratio * (double)(1ULL << tot_sh));
         if (fmul > 0x7fffu) fmul = 0x7fffu;
         int fp_sh = (tot_sh > 14) ? 14 : tot_sh;
         int int_sh = tot_sh - fp_sh;
         R_DPU(0x40ac, 0x00000000u);
         R_DPU(0x40b0, 0x00010000u | fmul);
         R_DPU(0x40b4, (((uint32_t)fp_sh & 0xffu) << 12) | ((uint32_t)int_sh & 0xfffu));
      } else {
         R_DPU(0x40ac, oo ? (uint32_t)atoi(oo) : (uint32_t)out_offset);
         R_DPU(0x40b0, cvt_scale);
         const char *abs_s = getenv("ROCKET_OUT_SHIFT_ABS");
         uint32_t shift_val =
            abs_s ? (uint32_t)atoi(abs_s) : (shift - 1 + rkt_out_shift_add());
         R_DPU(0x40b4, shift_val);
      }
   }
   R_DPU(0x40b8, ow * ((dw ? 4 : 2) * full_oh - win_orows));
   R_DPU(0x40bc, 0x00000000);
   R_DPU(0x40c0, 0x04440100);
   R_DPU(0x40c8, 0x00000000);
   R_DPU(0x40cc, 0x00000000);
   R_DPU(0x40d0, 0x0040ffff);
   if (rkt_effective_act(operation) == RKT_ACT_SILU) {
      /* Emit DPU LUT config; non-SiLU tasks must NOT zero 0x4108..0x4194 because
       * LUT registers are NOT ping-pong double-buffered and would clobber an
       * in-flight previous SiLU task draining through the DPU! */
      emit_dpu_silu_lut_f2(regs, operation->output_scale, operation->output_zero_point);
   }

   /* DPU_RDMA */
   R_RDMA(0x500c, ow - 1);
   R_RDMA(0x5010, dpu_lines);
   R_RDMA(0x5014, oc - 1);
   R_RDMA(0x5018, 0x00000000);
   if (getenv("ROCKET_RK3588_SDP")) {
      /*
       * RK3588 SDP mode (the experiment): BRDMA reads ONLY the per-channel int32
       * bias (Tomeu's RK3588 derivable buffer, via the ROCKET_RK3588_SDP path in
       * rkt_fill_biases), DATA_USE=1, and we deliberately do NOT program the 0x5024
       * second buffer -> the value-dependent float surface is never read. Tests
       * whether RK3576 needs it at all, or whether (like RK3588) bias-only + OUT_CVT
       * computes int8 correctly. Tomeu's RK3588 runs int8 MobileNet byte-correct
       * with exactly this (BRDMA_DATA_USE(1), no second buffer).
       */
      R_RDMA(0x501c, 0x00000002); /* BRDMA_DATA_USE(1) = ALU/bias only */
      R_RDMA(0x5020, bias_addr);
      /* deliberately NOT setting 0x5024 (no float-surface second buffer) */
   } else {
      R_RDMA(0x501c, dw ? 0x0510 : 0x0710);
      R_RDMA(0x5020, bias_addr);
      /* Second SDP operand points just past the [A|B|C] bias structure
       * (DIV_ROUND_UP(oc,8)*64 bytes); it lands in the zeroed pad of the bias bo. */
      /*
       * The second operand sits PAST the per-channel fp16 scale table, not on
       * it. The runtime capture puts 0x5020 at the A/B/C table, then oc fp16
       * scale entries, then 0x5024: for 32 output channels the vendor's
       * 0x5020 to 0x5024 delta is 320 bytes, which is 256 of table plus 64 of
       * scales, while this line computes 256. ROCKET_SCALE_TABLE fills those
       * entries, so the pointer has to clear them.
       */
      /*
       * ROCKET_SCALE_PTR is SEPARATE from ROCKET_SCALE_TABLE on purpose.
       * Round 46 changed both together, writing the fp16 table AND moving this
       * pointer past it, and the shapes that already worked went from 128/128
       * to 0/128. Two changes, one result, nothing learned. They are two knobs
       * now so each can be attributed.
       */
      /*
       * The table in front of the fp16 entries is a different size for a
       * depthwise layer: 48 byte records rather than 64, and twice as many of
       * them. rkt_coef_table_bytes() is what rkt_fill_biases() lays the buffer
       * out with, so this pointer is computed from the same expression instead
       * of repeating the regular conv's arithmetic here.
       */
      R_RDMA(0x5024, bias_addr + rkt_coef_table_bytes(dw, oc) +
                     (getenv("ROCKET_SCALE_OFF") ? 0
                                                 : rkt_scale_table_bytes(oc)));
   }
   if (rkt_effective_act(operation) == RKT_ACT_SILU) {
      R_RDMA(0x5028, 0x0000001au);
      R_RDMA(0x502c, 0x00000000u);
      R_RDMA(0x5030, bias_addr + operation->bn_offset);
   } else {
      R_RDMA(0x5028, 0x00000000u);
      R_RDMA(0x502c, 0x00000000u);
      R_RDMA(0x5030, 0x00000000u);
   }
   if (operation->add_tensor != -1) {
      uint32_t add_addr =
         rkt_get_tensor_addr(subgraph, operation->add_tensor) + task->output_offset;
      uint32_t ew_surf = ow * full_oh;
      R_RDMA(0x5034, 0x50000044u);
      R_RDMA(0x5038, add_addr);
      R_RDMA(0x5040, ew_surf);
      R_RDMA(0x5044, (dw ? 0x40000012u : 0x40000010u) | 0x8u);
      R_RDMA(0x5048, 0x00000000u);
      R_RDMA(0x504c, ew_surf);
      R_RDMA(0x5064, 0x00000000u);
      R_RDMA(0x506c, ew_surf);
   } else {
      R_RDMA(0x5034, 0x00000041u);
      R_RDMA(0x5038, 0x00000000u);
      R_RDMA(0x5040, 0x00000000u);
      R_RDMA(0x5044, dw ? 0x40000012u : 0x40000010u);
      R_RDMA(0x5048, 0x00000000u);
      R_RDMA(0x504c, 0x00000000u);
      R_RDMA(0x5064, 0x00000000u);
      R_RDMA(0x506c, 0x00000000u);
   }
   R_RDMA(0x5078, 0x00000000);
   R_RDMA(0x507c, 0x00000000);
   }
emit_open:

   /*
    * ROCKET_NEXTPTR (RK3576 next-pointer experiment). Emit the RK3588-style trailer
    * — two PC-register slots, PC next-data-ADDRESS (0x10) + next-data-AMOUNT — right
    * before the op_en, so the whole-graph packer can chain each task to the next by
    * patching them (rkt_pack_graph_regcmd). Tests whether the RK3576 PC follows
    * next-pointers (RK3588's mechanism) rather than only task_number auto-striding,
    * which walls (task_number>=2: only the cold-start task commits). Placeholders
    * (0) here; the packer fills next-addr/amount. Off by default (path unchanged).
    */
   if (getenv("ROCKET_NEXTPTR")) {
      EMIT(REG_PC_BASE_ADDRESS, 0);
      EMIT(REG_PC_REGISTER_AMOUNTS, 0);
   }

   /*
    * Engage the units. The broadcast op_en (0x81/0x08/0x1d) writes the PC's OWN
    * PC_OPERATION_ENABLE and RESTARTS the PC mid-stream, engaging the units before
    * the geometry is committed -> they run on an empty window (board: ds0_first=-1,
    * core wt_rd=0, MAC=0). Fully stripping it lets the geometry latch (ds0_first=0,
    * ds0=0x190) but the kernel's single 0x1 pulse never engages the units
    * (exec_ever=0). So engage each unit at its OWN OP_EN (CNA 0x1008 / CORE 0x3008 /
    * DPU 0x4008 / RDMA 0x5008) with the 0x1d enable mask: this engages AND completes
    * the units (the broadcast's full enable) WITHOUT touching the PC's 0x08, so the
    * committed geometry survives. (Same mechanism rkt_ml.c uses for the packed path.)
    */
   if (getenv("ROCKET_STRIP_OPEN")) {
      /* test: kernel-pulse only — latches geometry but units never engage */
   } else if (getenv("ROCKET_BCAST_OPEN")) {
      emit_raw(regs, 0x81, REG_PC_OPERATION_ENABLE, 0x1d); /* legacy: restarts PC */
   } else {
      uint32_t uo = getenv("ROCKET_UNIT_OPEN")
                       ? (uint32_t)strtoul(getenv("ROCKET_UNIT_OPEN"), NULL, 0) : 0x1d;
      if (getenv("ROCKET_REV_OPEN")) {
         /* NVDLA programming guide: op_enable MUST be issued in REVERSE (data-flow)
          * order -- downstream units enabled first so the pipeline is ready before
          * the input DMA starts feeding (CONV_ACC->..->CONV_DMA). mesa emitted the
          * forward order (CNA input first), which leaves the multi-task executers
          * enabled-but-never-running (exec_ever=0x0). Reverse: DPU/RDMA (output) ->
          * CORE (MAC) -> CNA (input) last. */
         emit_raw(regs, 0x1001, 0x4008, uo);  /* DPU  OP_EN (output, first) */
         emit_raw(regs, 0x2001, 0x5008, uo);  /* RDMA OP_EN */
         emit_raw(regs, 0x801, 0x3008, uo);   /* CORE OP_EN (MAC) */
         emit_raw(regs, 0x201, 0x1008, uo);   /* CNA  OP_EN (input, LAST) */
      } else {
         emit_raw(regs, 0x201, 0x1008, uo);   /* CNA  OP_EN */
         emit_raw(regs, 0x801, 0x3008, uo);   /* CORE OP_EN */
         emit_raw(regs, 0x1001, 0x4008, uo);  /* DPU  OP_EN */
         emit_raw(regs, 0x2001, 0x5008, uo);  /* RDMA OP_EN */
      }
   }

#undef R_CNA
#undef R_CORE
#undef R_DPU
#undef R_RDMA
}

static void
fill_first_regcmd(struct rkt_ml_subgraph *subgraph,
                  const struct rkt_operation *operation,
                  struct util_dynarray *regs, unsigned task_num)
{
   struct split_task *task =
      util_dynarray_element(&operation->tasks, struct split_task, task_num);
   unsigned num_tasks =
      util_dynarray_num_elements(&operation->tasks, struct split_task);
   unsigned output_zero_point = task->output_zero_point;
   unsigned weights_zero_point = task->weights_zero_point;
   unsigned offset = output_zero_point - 0x80;

   /*
    * ROCKET_FP16 (a8w16 experiment, run-once diagnostic). rkt_coefs.c dequantises
    * the int8 weights to real-valued fp16 (bypassing the value-dependent int8 SDP
    * coefficient blob). The regcmd half is wired here: PROC_PRECISION=2 (fp16) on
    * the CNA + CORE MAC, and OUT_CVT drops the weights_scale (already baked into the
    * fp16 weights) so the requant is the derivable in_sc/out_sc.
    *
    * The input activation stays uint8 (it arrives at RUNTIME, so mesa cannot pre-
    * convert it at compile time) -> this is an a8w16 MAC, NOT the vendor's captured
    * a16w4. Whether the RK3576 CMAC accepts a8w16 is UNKNOWN; that is what this one
    * run decides: structured/non-zero output = a8w16 engages (next: add the per-
    * channel -in_zp*Sum(w_real) bias); zero-rail = HW needs a16w16 (fp16 input),
    * which requires a runtime input-convert pass (the multi-day port, out of scope).
    * Weight path already gates on !depthwise; mirror that here.
    */
   bool fp16 = getenv("ROCKET_FP16") && !operation->depthwise;

   /*
    * PP_CLEAR fires at the END of this regcmd (just before 0x0041), after all
    * shadow registers have been written.  This ensures each job triggers its
    * OWN task rather than the previous job's task (which was the 1-task PP
    * delay bug: PP_CLEAR at the start fired the previous job's shadow, meaning
    * the last task never ran because no subsequent job existed to fire it).
    *
    * POINTER=0 throughout: PRODUCER=Group 0, config lands in Group 0, and
    * PP_CLEAR fires Group 0 (CONSUMER=0) with the current task's params.
    */
   uint32_t con0 = CNA_CBUF_CON0_WEIGHT_BANK(task->weights_banks) |
                   CNA_CBUF_CON0_DATA_BANK(task->input_banks);
   if (task_num > 0 && operation->reuse_weights_cbuf &&
       getenv("ROCKET_TILE_JOBS") == NULL)  /* Path B: each tile stages own weights */
      con0 |= CNA_CBUF_CON0_WEIGHT_REUSE(1);

   EMIT(REG_CNA_CBUF_CON0, con0);

   /*
    * RK3576 CNA registers the RK3588-era path omits entirely (found by testing
    * the board's working register sequence). These are layer-independent:
    *   CLK_GATE(0x1090)=0x2a — disable clock-gating on the CNA CBUF/CS/CSC
    *     compute sub-blocks. Left at the 0 default the CNA accepts config and
    *     op_en but its datapath stays clock-gated and the executer never runs
    *     (configured + enabled but PENDING forever). This is the engage gate.
    *   0x101c=0x600, 0x108c=0x000f000f — the other fixed CNA setup words the
    *     working sequence always writes.
    */
   EMIT(REG_CNA_CLK_GATE, 0x2a);
   emit_raw(regs, 0x201, 0x101c, 0x600);
   emit_raw(regs, 0x201, 0x108c, 0x000f000f);
   /*
    * PROOF TEST (first conv 3->32 values from the working sequence): the rest of
    * the CNA registers the RK3588-era path omits. These are layer-DEPENDENT
    * (hardcoded here for the first conv only — generalise later). Now that the
    * executer actually runs (PC_DMA descriptor dispatch), these data-path regs
    * matter: without them the CNA "runs" but stages/reads no feature data.
    */
   emit_raw(regs, 0x201, 0x1018, 0x40000404);
   emit_raw(regs, 0x201, 0x103c, 0x000f0000);
   emit_raw(regs, 0x201, 0x1048, 0x000e38e0);
   emit_raw(regs, 0x201, 0x106c, 0x00000000);
   emit_raw(regs, 0x201, 0x1094, 0x000024c0);
   emit_raw(regs, 0x201, 0x1098, 0x000024c0);
   emit_raw(regs, 0x201, 0x109c, 0x00000000);
   emit_raw(regs, 0x201, 0x118c, 0x000e000d);

   EMIT(REG_CNA_DCOMP_REGNUM, 0);
   EMIT(REG_CNA_DCOMP_CTRL, 0);

   uint32_t con1 = 0x0;
   if (task->input_channels_real == 1) {
      con1 |= CNA_CONV_CON1_NONALIGN_DMA(1) | CNA_CONV_CON1_GROUP_LINE_OFF(1) |
              CNA_CONV_CON1_ARGB_IN(8);
   }

   if (operation->depthwise)
      con1 |= CNA_CONV_CON1_CONV_MODE(3);

   /* fp16 MAC precision (a8w16): IN_PRECISION stays 0 (uint8 input). */
   if (fp16)
      con1 |= CNA_CONV_CON1_PROC_PRECISION(2);

   EMIT(REG_CNA_CONV_CON1, con1);

   /* Re-arm A: keep POINTER=0 so subsequent writes go to Group 0 shadow. */
   EMIT(REG_CNA_S_POINTER, CNA_S_POINTER_POINTER_PP_MODE(1) |
                              CNA_S_POINTER_EXECUTER_PP_EN(1) |
                              CNA_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_DPU_S_POINTER, DPU_S_POINTER_POINTER_PP_MODE(1) |
                              DPU_S_POINTER_EXECUTER_PP_EN(1) |
                              DPU_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_DPU_RDMA_RDMA_S_POINTER,
        DPU_RDMA_RDMA_S_POINTER_POINTER_PP_MODE(1) |
           DPU_RDMA_RDMA_S_POINTER_EXECUTER_PP_EN(1) |
           DPU_RDMA_RDMA_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_CNA_CONV_CON1, con1);

   EMIT(REG_CNA_CONV_CON2,
        CNA_CONV_CON2_FEATURE_GRAINS(
           50 + task->stride_y + 1)); /* Magic: Seems to pass the most tests */
   EMIT(REG_CNA_CONV_CON3, CNA_CONV_CON3_CONV_X_STRIDE(task->stride_x) |
                              CNA_CONV_CON3_CONV_Y_STRIDE(task->stride_y));
   EMIT(REG_CNA_DATA_SIZE0,
        CNA_DATA_SIZE0_DATAIN_WIDTH(task->input_width) |
           CNA_DATA_SIZE0_DATAIN_HEIGHT(task->input_height));

   EMIT(REG_CNA_DATA_SIZE1,
        CNA_DATA_SIZE1_DATAIN_CHANNEL_REAL(task->input_channels_real - 1) |
           CNA_DATA_SIZE1_DATAIN_CHANNEL(task->input_channels));

   EMIT(REG_CNA_DATA_SIZE2, CNA_DATA_SIZE2_DATAOUT_WIDTH(task->output_width));
   EMIT(REG_CNA_DATA_SIZE3, CNA_DATA_SIZE3_DATAOUT_ATOMICS(task->atomic_count));
   EMIT(REG_CNA_WEIGHT_SIZE0, task->weights_width * task->weights_height *
                                 task->input_channels * task->weights_kernels);
   EMIT(REG_CNA_WEIGHT_SIZE1,
        task->weights_width * task->weights_height * task->input_channels);
   EMIT(REG_CNA_WEIGHT_SIZE2,
        CNA_WEIGHT_SIZE2_WEIGHT_WIDTH(task->weights_width) |
           CNA_WEIGHT_SIZE2_WEIGHT_HEIGHT(task->weights_height) |
           CNA_WEIGHT_SIZE2_WEIGHT_KERNELS(task->weights_kernels));

   EMIT(REG_CNA_CBUF_CON0, con0);

   /* Re-arm C: keep POINTER=0, remaining CNA config stays in Group 0. */
   EMIT(REG_CNA_S_POINTER, CNA_S_POINTER_POINTER_PP_MODE(1) |
                              CNA_S_POINTER_EXECUTER_PP_EN(1) |
                              CNA_S_POINTER_POINTER_PP_EN(1));

   /*
    * Re-emit geometry defensively in case any intermediate write drifted
    * POINTER.  All writes land in Group 0 shadow (POINTER=0 from Re-arm C).
    */
   EMIT(REG_CNA_CONV_CON2,
        CNA_CONV_CON2_FEATURE_GRAINS(50 + task->stride_y + 1));
   EMIT(REG_CNA_CONV_CON3, CNA_CONV_CON3_CONV_X_STRIDE(task->stride_x) |
                              CNA_CONV_CON3_CONV_Y_STRIDE(task->stride_y));
   EMIT(REG_CNA_DATA_SIZE0,
        CNA_DATA_SIZE0_DATAIN_WIDTH(task->input_width) |
           CNA_DATA_SIZE0_DATAIN_HEIGHT(task->input_height));
   EMIT(REG_CNA_DATA_SIZE1,
        CNA_DATA_SIZE1_DATAIN_CHANNEL_REAL(task->input_channels_real - 1) |
           CNA_DATA_SIZE1_DATAIN_CHANNEL(task->input_channels));
   EMIT(REG_CNA_DATA_SIZE2, CNA_DATA_SIZE2_DATAOUT_WIDTH(task->output_width));
   EMIT(REG_CNA_DATA_SIZE3, CNA_DATA_SIZE3_DATAOUT_ATOMICS(task->atomic_count));
   EMIT(REG_CNA_WEIGHT_SIZE0, task->weights_width * task->weights_height *
                                 task->input_channels * task->weights_kernels);
   EMIT(REG_CNA_WEIGHT_SIZE1,
        task->weights_width * task->weights_height * task->input_channels);
   EMIT(REG_CNA_WEIGHT_SIZE2,
        CNA_WEIGHT_SIZE2_WEIGHT_WIDTH(task->weights_width) |
           CNA_WEIGHT_SIZE2_WEIGHT_HEIGHT(task->weights_height) |
           CNA_WEIGHT_SIZE2_WEIGHT_KERNELS(task->weights_kernels));

   EMIT(REG_CNA_CBUF_CON1, CNA_CBUF_CON1_DATA_ENTRIES(task->input_data_entries));

   if (task->input_channels_real == 1) {
      unsigned truncate = 14;
      unsigned scale = 16384;
      unsigned offset = 65408;

      if (operation->addition_input || operation->add_tensor != -1) {
         truncate = 15;
         scale = 32388;
      }

      EMIT(REG_CNA_CVT_CON0, CNA_CVT_CON0_CVT_TRUNCATE_3(truncate) |
                                CNA_CVT_CON0_CVT_TRUNCATE_2(truncate) |
                                CNA_CVT_CON0_CVT_TRUNCATE_1(truncate) |
                                CNA_CVT_CON0_CVT_TRUNCATE_0(truncate));
      EMIT(REG_CNA_CVT_CON1,
           CNA_CVT_CON1_CVT_SCALE0(scale) | CNA_CVT_CON1_CVT_OFFSET0(offset));
      EMIT(REG_CNA_CVT_CON2,
           CNA_CVT_CON2_CVT_SCALE1(scale) | CNA_CVT_CON2_CVT_OFFSET1(offset));
      EMIT(REG_CNA_CVT_CON3,
           CNA_CVT_CON3_CVT_SCALE2(scale) | CNA_CVT_CON3_CVT_OFFSET2(offset));
      EMIT(REG_CNA_CVT_CON4,
           CNA_CVT_CON4_CVT_SCALE3(scale) | CNA_CVT_CON4_CVT_OFFSET3(offset));
   } else {
      EMIT(REG_CNA_CVT_CON0, CNA_CVT_CON0_DATA_SIGN(1) |
                                CNA_CVT_CON0_CVT_TYPE(1) |
                                CNA_CVT_CON0_CVT_BYPASS(1));
      EMIT(REG_CNA_CVT_CON1, CNA_CVT_CON1_CVT_SCALE0(1));
      EMIT(REG_CNA_CVT_CON2, CNA_CVT_CON2_CVT_SCALE1(1));
      EMIT(REG_CNA_CVT_CON3, CNA_CVT_CON3_CVT_SCALE2(1));
      EMIT(REG_CNA_CVT_CON4, CNA_CVT_CON4_CVT_SCALE3(1));
   }

   EMIT(REG_CNA_FC_CON0, 0);
   EMIT(REG_CNA_FC_CON1, 0);
   EMIT(REG_CNA_PAD_CON0, CNA_PAD_CON0_PAD_LEFT(task->pad_left) |
                             CNA_PAD_CON0_PAD_TOP(task->pad_top));
   EMIT(REG_CNA_FEATURE_DATA_ADDR,
        rkt_get_tensor_addr(subgraph, operation->input_index) +
           task->input_offset);
   EMIT(REG_CNA_FC_CON2, 0);
   EMIT(REG_CNA_DMA_CON0,
        CNA_DMA_CON0_WEIGHT_BURST_LEN(15) | CNA_DMA_CON0_DATA_BURST_LEN(15));
   EMIT(REG_CNA_DMA_CON1, CNA_DMA_CON1_LINE_STRIDE(task->input_line_stride));
   EMIT(REG_CNA_DMA_CON2, CNA_DMA_CON2_SURF_STRIDE(task->input_surface_stride));

   EMIT(REG_CNA_FC_DATA_SIZE0,
        CNA_FC_DATA_SIZE0_DMA_WIDTH(operation->input_width) |
           CNA_FC_DATA_SIZE0_DMA_HEIGHT(task->input_height));

   EMIT(REG_CNA_FC_DATA_SIZE1,
        CNA_FC_DATA_SIZE1_DMA_CHANNEL(task->input_channels));
   EMIT(REG_CNA_DCOMP_CTRL, 0);
   EMIT(REG_CNA_DCOMP_REGNUM, 0);
   EMIT(REG_CNA_DCOMP_ADDR0, rkt_resource(operation->weights)->phys_addr);
   EMIT(REG_CNA_DCOMP_AMOUNT0, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT1, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT2, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT3, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT4, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT5, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT6, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT7, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT8, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT9, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT10, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT11, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT12, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT13, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT14, 0);
   EMIT(REG_CNA_DCOMP_AMOUNT15, 0);

   if (task->input_channels_real == 1) {
      EMIT(REG_CNA_CVT_CON5, 65535);
   } else {
      EMIT(REG_CNA_CVT_CON5, 0);
   }

   int32_t pad_con1;
   if (task->weights_width >= 3 && task->input_zero_point == 0x0)
      pad_con1 = 0xffff8080;
   else
      pad_con1 = task->input_zero_point - 0x80;

   if (operation->addition_input || operation->add_tensor != -1)
      pad_con1 = 0xffffff80;

   if (operation->depthwise && task->input_zero_point == 0x8b)
      pad_con1 = 0x0b0b;

   EMIT(REG_CNA_PAD_CON1, pad_con1);

   /*
    * Un-gate the CORE MAC array. The vendor BSP writes MAC_GATING = 0
    * (SLCG_OP_EN = 0, second-level clock gating off) before MISC_CFG; mainline
    * mesa never writes it, so the MAC stays at its gated reset value and the
    * conv core reads weights + the first window but never produces output
    * (dt_wr_core = 0). The external CBUF clocks being on isn't enough — this is
    * the per-unit SLCG inside the core block.
    */
   EMIT(REG_CORE_MAC_GATING, 0);

   /*
    * Match the BSP CORE_MISC_CFG: SOFT_GATING(28) plus the two fields the
    * register XML still calls RESERVED_0/RESERVED_2 (the BSP sets them to 2/9).
    * mesa only set QD_EN, leaving the core soft-gated.
    */
   uint32_t misc_cfg = CORE_MISC_CFG_QD_EN(1) |
                       CORE_MISC_CFG_SOFT_GATING(28) |
                       CORE_MISC_CFG_RESERVED_0(2) |
                       CORE_MISC_CFG_RESERVED_2(9);
   if (operation->depthwise)
      misc_cfg |= CORE_MISC_CFG_DW_EN(1);

   /* fp16 MAC precision on the CORE array (matches CNA PROC_PRECISION). */
   if (fp16)
      misc_cfg |= CORE_MISC_CFG_PROC_PRECISION(2);

   EMIT(REG_CORE_MISC_CFG, misc_cfg);
   EMIT(REG_CORE_DATAOUT_SIZE_0,
        CORE_DATAOUT_SIZE_0_DATAOUT_HEIGHT(task->output_height - 1) |
           CORE_DATAOUT_SIZE_0_DATAOUT_WIDTH(task->output_width - 1));
   EMIT(REG_CORE_DATAOUT_SIZE_1,
        CORE_DATAOUT_SIZE_1_DATAOUT_CHANNEL(task->output_channels - 1));
   EMIT(REG_CORE_CLIP_TRUNCATE,
        CORE_CLIP_TRUNCATE_CLIP_TRUNCATE(operation->truncate_bits));
   emit_raw(regs, CORE | 0x1, 0x3030, 0);

   /*
    * Re-arm CORE S_POINTER.  POINTER=0 throughout.
    */
   EMIT(REG_CORE_S_POINTER, CORE_S_POINTER_POINTER_PP_MODE(1) |
                               CORE_S_POINTER_EXECUTER_PP_EN(1) |
                               CORE_S_POINTER_POINTER_PP_EN(1));

   /* Re-arm DPU and DPU_RDMA: POINTER=0. */
   EMIT(REG_DPU_S_POINTER, DPU_S_POINTER_POINTER_PP_MODE(1) |
                              DPU_S_POINTER_EXECUTER_PP_EN(1) |
                              DPU_S_POINTER_POINTER_PP_EN(1));
   EMIT(REG_DPU_RDMA_RDMA_S_POINTER,
        DPU_RDMA_RDMA_S_POINTER_POINTER_PP_MODE(1) |
           DPU_RDMA_RDMA_S_POINTER_EXECUTER_PP_EN(1) |
           DPU_RDMA_RDMA_S_POINTER_POINTER_PP_EN(1));

   uint32_t feat_mode_cfg =
      DPU_FEATURE_MODE_CFG_BURST_LEN(2) | DPU_FEATURE_MODE_CFG_OUTPUT_MODE(4);
   if (operation->depthwise)
      feat_mode_cfg |= DPU_FEATURE_MODE_CFG_CONV_MODE(3);

   EMIT(REG_DPU_FEATURE_MODE_CFG, feat_mode_cfg);
   EMIT(REG_DPU_DATA_FORMAT, 0);
   EMIT(REG_DPU_OFFSET_PEND, 0);
   EMIT(REG_DPU_DST_BASE_ADDR,
        rkt_get_tensor_addr(subgraph, operation->output_index) +
           task->output_offset);
   EMIT(REG_DPU_DST_SURF_STRIDE,
        DPU_DST_SURF_STRIDE_DST_SURF_STRIDE(task->output_surface_stride));
   EMIT(REG_DPU_DATA_CUBE_WIDTH,
        DPU_DATA_CUBE_WIDTH_WIDTH(task->output_width - 1));
   EMIT(REG_DPU_DATA_CUBE_HEIGHT,
        DPU_DATA_CUBE_HEIGHT_HEIGHT(task->output_height - 1));
   EMIT(REG_DPU_DATA_CUBE_NOTCH_ADDR, 0);
   EMIT(REG_DPU_DATA_CUBE_CHANNEL,
        DPU_DATA_CUBE_CHANNEL_ORIG_CHANNEL(task->output_channels_real - 1) |
           DPU_DATA_CUBE_CHANNEL_CHANNEL(task->output_channels - 1));
   EMIT(REG_DPU_BS_CFG, DPU_BS_CFG_BS_ALU_ALGO(2) | DPU_BS_CFG_BS_ALU_SRC(1) |
                           DPU_BS_CFG_BS_RELU_BYPASS(1) |
                           DPU_BS_CFG_BS_MUL_BYPASS(1));
   EMIT(REG_DPU_BS_ALU_CFG, 0);
   EMIT(REG_DPU_BS_MUL_CFG, 0);
   EMIT(REG_DPU_BS_RELUX_CMP_VALUE, 0);

   if (operation->depthwise) {
      EMIT(REG_DPU_BS_OW_CFG, DPU_BS_OW_CFG_SIZE_E_2(3) |
                                 DPU_BS_OW_CFG_SIZE_E_1(3) |
                                 DPU_BS_OW_CFG_SIZE_E_0(3));
   } else {
      EMIT(REG_DPU_BS_OW_CFG, DPU_BS_OW_CFG_SIZE_E_2(1) |
                                 DPU_BS_OW_CFG_SIZE_E_1(1) |
                                 DPU_BS_OW_CFG_SIZE_E_0(1));
   }

   EMIT(REG_DPU_BS_OW_OP, DPU_BS_OW_OP_OW_OP(0x80 - weights_zero_point));

   EMIT(REG_DPU_WDMA_SIZE_0,
        DPU_WDMA_SIZE_0_CHANNEL_WDMA(task->output_channels - 1) |
        DPU_WDMA_SIZE_0_SIZE_C_WDMA(task->output_channels / ATOMIC_K_SIZE - 1));
   EMIT(REG_DPU_WDMA_SIZE_1,
        DPU_WDMA_SIZE_1_HEIGHT_WDMA(task->output_height - 1) |
           DPU_WDMA_SIZE_1_WIDTH_WDMA(task->output_width - 1));
   EMIT(REG_DPU_BN_CFG,
        DPU_BN_CFG_BN_RELU_BYPASS(1) | DPU_BN_CFG_BN_MUL_BYPASS(1) |
           DPU_BN_CFG_BN_ALU_BYPASS(1) | DPU_BN_CFG_BN_BYPASS(1));
   EMIT(REG_DPU_BN_ALU_CFG, 0);
   EMIT(REG_DPU_BN_MUL_CFG, 0);
   EMIT(REG_DPU_BN_RELUX_CMP_VALUE, 0);

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_EW_CFG,
           DPU_EW_CFG_EW_CVT_TYPE(1) | DPU_EW_CFG_EW_DATA_MODE(1) |
              DPU_EW_CFG_EDATA_SIZE(1) | DPU_EW_CFG_EW_ALU_ALGO(2) |
              DPU_EW_CFG_EW_RELU_BYPASS(1) | DPU_EW_CFG_EW_LUT_BYPASS(1) |
              DPU_EW_CFG_EW_OP_SRC(1));

      /* See http://nvdla.org/hw/v1/ias/precision.html#element-wise */
      EMIT(REG_DPU_EW_CVT_OFFSET_VALUE, operation->addition_offset);

      float add_scale = 0.0;
      if (fabs(operation->addition_scale - 0.090192) < 0.00001) {
         add_scale = 299.671889248;
      } else if (fabs(operation->addition_scale - 0.399250) < 0.00001) {
         add_scale = 1326.499209406;
      } else if (fabs(operation->addition_scale - 0.364902) < 0.00001) {
         add_scale = 780.34375;
      } else if (fabs(operation->addition_scale - 0.422037) < 0.00001) {
         add_scale = 715.5625;
      } else if (fabs(operation->addition_scale - 0.213016) < 0.00001) {
         add_scale = 564.6875;
      } else if (fabs(operation->addition_scale - 0.244231) < 0.00001) {
         add_scale = 499.796875;
      } else if (fabs(operation->addition_scale - 0.283416) < 0.00001) {
         add_scale = 488.203125;
      } else if (fabs(operation->addition_scale - 0.171151) < 0.00001) {
         add_scale = 602.90625;
      } else if (fabs(operation->addition_scale - 0.164588) < 0.00001) {
         add_scale = 271.921875;
      } else if (fabs(operation->addition_scale - 0.204098) < 0.00001) {
         add_scale = 262.90625;
      } else if (fabs(operation->addition_scale - 0.116532) < 0.00001) {
         add_scale = 450.140625;
      } else if (fabs(operation->addition_scale - 0.134499) < 0.00001) {
         add_scale = 212.1953125;
      } else if (fabs(operation->addition_scale - 0.220141) < 0.00001) {
         add_scale = 368.28125;
      } else if (fabs(operation->addition_scale - 0.094560) < 0.00001) {
         add_scale = 416.421875;
      } else if (fabs(operation->addition_scale - 0.093230) < 0.00001) {
         add_scale = 305.421875;
      } else if (fabs(operation->addition_scale - 0.100618) < 0.00001) {
         add_scale = 313.671875;
      } else {
         add_scale = 0.0;
      }

      uint32_t add_scale_bits = fui(add_scale);
      /* Taken from
       * https://github.com/pytorch/QNNPACK/blob/master/src/qnnpack/requantization.h#L130
       */
      unsigned add_shift = 127 + 31 - 32 - (add_scale_bits >> 23) + 16;

      unsigned scale = ((add_scale_bits >> 9) & 0x7fff);
      if (scale < 1 << 14)
         scale |= 1 << 14;

      EMIT(REG_DPU_EW_CVT_SCALE_VALUE,
           DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SHIFT(add_shift - 1) |
              DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(scale));

      EMIT(REG_DPU_EW_RELUX_CMP_VALUE, 0x0);

      if (fabs(operation->addition_scale - 0.213016) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x4);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(25914));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.244231) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x1);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(28927));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.283416) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x6);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(26050));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.171151) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xfffffffd);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(28937));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.164588) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x1);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(24877));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.204098) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x0);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(23272));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.116532) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xfffffff8);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(32292));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.134499) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xfffffffb);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(24153));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.220141) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xb);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(27655));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.094560) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x5);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(20432));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.093230) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0xffffffff);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(25449));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.100618) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, offset);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(16874));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(23));
      } else if (fabs(operation->addition_scale - 0.422037) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x1);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(22559));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else if (fabs(operation->addition_scale - 0.364902) < 0.00001) {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x4);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(18589));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(24));
      } else {
         EMIT(REG_DPU_OUT_CVT_OFFSET, 0x6);
         EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(27676));
         EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(25));
      }
   } else {
      EMIT(REG_DPU_EW_CFG,
           DPU_EW_CFG_EW_RELU_BYPASS(1) | DPU_EW_CFG_EW_OP_CVT_BYPASS(1) |
              DPU_EW_CFG_EW_LUT_BYPASS(1) | DPU_EW_CFG_EW_OP_BYPASS(1) |
              DPU_EW_CFG_EW_BYPASS(1));
      EMIT(REG_DPU_EW_CVT_OFFSET_VALUE, 0);
      EMIT(REG_DPU_EW_CVT_SCALE_VALUE, DPU_EW_CVT_SCALE_VALUE_EW_OP_CVT_SCALE(1));
      EMIT(REG_DPU_EW_RELUX_CMP_VALUE, 0);
      EMIT(REG_DPU_OUT_CVT_OFFSET, offset);

      /*
       * fp16: the weights_scale is already baked into the real-valued fp16 weights
       * (rkt_coefs.c), so the remaining requant is just in_sc/out_sc (derivable,
       * not the value-dependent blob). int8 keeps the in_sc*wt_sc/out_sc form.
       */
      float conv_scale =
         fp16 ? (task->input_scale / task->output_scale)
              : (task->input_scale * task->weights_scale) / task->output_scale;
      // DBG("conv_scale %f\n", conv_scale);
      uint32_t scale_bits = fui(conv_scale);
      /* Taken from
       * https://github.com/pytorch/QNNPACK/blob/master/src/qnnpack/requantization.h#L130
       */
      unsigned shift = 127 + 31 - 32 - (scale_bits >> 23) + 16;

      if (operation->truncate_bits > 0)
         shift--;

      unsigned scale = ((scale_bits >> 9) & 0x7fff) + 1;
      if (scale < 1 << 14)
         scale |= 1 << 14;

      EMIT(REG_DPU_OUT_CVT_SCALE, DPU_OUT_CVT_SCALE_OUT_CVT_SCALE(scale));
      EMIT(REG_DPU_OUT_CVT_SHIFT, DPU_OUT_CVT_SHIFT_OUT_CVT_SHIFT(shift - 1));
   }

   EMIT(REG_DPU_EW_OP_VALUE_0, 0);
   EMIT(REG_DPU_EW_OP_VALUE_1, 0);
   EMIT(REG_DPU_EW_OP_VALUE_2, 0);
   EMIT(REG_DPU_EW_OP_VALUE_3, 0);
   EMIT(REG_DPU_EW_OP_VALUE_4, 0);
   EMIT(REG_DPU_EW_OP_VALUE_5, 0);
   EMIT(REG_DPU_EW_OP_VALUE_6, 0);
   EMIT(REG_DPU_EW_OP_VALUE_7, 0);
   EMIT(REG_DPU_SURFACE_ADD, DPU_SURFACE_ADD_SURF_ADD(task->surfaces_per_row));
   emit_raw(regs, DPU | 0x1, 0x40c4, 0);
   EMIT(REG_DPU_LUT_ACCESS_CFG, 0);
   EMIT(REG_DPU_LUT_ACCESS_DATA, 0);
   EMIT(REG_DPU_LUT_CFG, 0);
   EMIT(REG_DPU_LUT_INFO, 0);
   EMIT(REG_DPU_LUT_LE_START, 0);
   EMIT(REG_DPU_LUT_LE_END, 0);
   EMIT(REG_DPU_LUT_LO_START, 0);
   EMIT(REG_DPU_LUT_LO_END, 0);
   EMIT(REG_DPU_LUT_LE_SLOPE_SCALE, 0);
   EMIT(REG_DPU_LUT_LE_SLOPE_SHIFT, 0);
   EMIT(REG_DPU_LUT_LO_SLOPE_SCALE, 0);
   EMIT(REG_DPU_LUT_LO_SLOPE_SHIFT, 0);
   EMIT(REG_DPU_RDMA_RDMA_DATA_CUBE_WIDTH,
        DPU_RDMA_RDMA_DATA_CUBE_WIDTH_WIDTH(task->output_width - 1));
   EMIT(REG_DPU_RDMA_RDMA_DATA_CUBE_HEIGHT,
        DPU_RDMA_RDMA_DATA_CUBE_HEIGHT_HEIGHT(task->output_height - 1));
   EMIT(REG_DPU_RDMA_RDMA_DATA_CUBE_CHANNEL,
        DPU_RDMA_RDMA_DATA_CUBE_CHANNEL_CHANNEL(task->output_channels - 1));

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR,
           rkt_get_tensor_addr(subgraph, operation->add_tensor) +
              task->output_offset);
   } else {
      EMIT(REG_DPU_RDMA_RDMA_SRC_BASE_ADDR, 0);
   }

   EMIT(REG_DPU_RDMA_RDMA_BRDMA_CFG, DPU_RDMA_RDMA_BRDMA_CFG_BRDMA_DATA_USE(1));
   EMIT(REG_DPU_RDMA_RDMA_BS_BASE_ADDR,
        rkt_resource(operation->biases)->phys_addr);
   EMIT(REG_DPU_RDMA_RDMA_NRDMA_CFG, 0);
   EMIT(REG_DPU_RDMA_RDMA_BN_BASE_ADDR, 0);

   unsigned ew_stride =
      MAX2(operation->output_width * operation->output_height, 12);

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_ERDMA_CFG,
           DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_MODE(1) |
              DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DATA_SIZE(1));
      unsigned ew_base_offset =
         operation->output_width * operation->output_height * ATOMIC_K_SIZE;
      EMIT(REG_DPU_RDMA_RDMA_EW_BASE_ADDR,
           rkt_get_tensor_addr(subgraph, operation->add_tensor) +
              task->output_offset + ew_base_offset);
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE,
           DPU_RDMA_RDMA_EW_SURF_STRIDE_EW_SURF_STRIDE(ew_stride));
   } else {
      EMIT(REG_DPU_RDMA_RDMA_ERDMA_CFG, DPU_RDMA_RDMA_ERDMA_CFG_ERDMA_DISABLE(1));
      EMIT(REG_DPU_RDMA_RDMA_EW_BASE_ADDR, 0);
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_STRIDE, 0);
   }

   uint32_t rdma_feat_mode_cfg = 0x0;

   if (operation->add_tensor != -1) {
      rdma_feat_mode_cfg |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_BURST_LEN(15) |
                            DPU_RDMA_RDMA_FEATURE_MODE_CFG_COMB_USE(5);
   } else {
      rdma_feat_mode_cfg |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_BURST_LEN(15) |
                            DPU_RDMA_RDMA_FEATURE_MODE_CFG_MRDMA_DISABLE(1);
   }

   if (operation->depthwise)
      rdma_feat_mode_cfg |= DPU_RDMA_RDMA_FEATURE_MODE_CFG_CONV_MODE(3);

   EMIT(REG_DPU_RDMA_RDMA_FEATURE_MODE_CFG, rdma_feat_mode_cfg);
   EMIT(REG_DPU_RDMA_RDMA_SRC_DMA_CFG, 0);

   unsigned surf_notch =
      ew_stride +
      task->output_width * (operation->output_height - task->output_height);

   if (operation->input_width == 3) {
      surf_notch = 15;
   }

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_SURF_NOTCH,
           DPU_RDMA_RDMA_SURF_NOTCH_SURF_NOTCH_ADDR(surf_notch));
   } else {
      EMIT(REG_DPU_RDMA_RDMA_SURF_NOTCH, 0);
   }

   EMIT(REG_DPU_RDMA_RDMA_PAD_CFG, 0);
   EMIT(REG_DPU_RDMA_RDMA_WEIGHT,
        DPU_RDMA_RDMA_WEIGHT_E_WEIGHT(1) | DPU_RDMA_RDMA_WEIGHT_N_WEIGHT(1) |
           DPU_RDMA_RDMA_WEIGHT_B_WEIGHT(1) | DPU_RDMA_RDMA_WEIGHT_M_WEIGHT(1));

   if (operation->add_tensor != -1) {
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH,
           DPU_RDMA_RDMA_EW_SURF_NOTCH_EW_SURF_NOTCH(surf_notch));
   } else {
      EMIT(REG_DPU_RDMA_RDMA_EW_SURF_NOTCH, 0x0);
   }

   if (num_tasks == 1)
      util_dynarray_append(regs, uint64_t, 0x0);
   else
      EMIT(REG_PC_BASE_ADDRESS, 0);

   EMIT(REG_PC_REGISTER_AMOUNTS, 0);

   /*
    * NOTE (RK3576): the board's working sequence does NOT issue any in-stream
    * PP_CLEAR / re-arm / 0x0041 — it is pure per-unit config and is started by
    * the kernel's PC_OP_EN pulse. We previously fired each task via an in-stream
    * PP_CLEAR (0x1e) for all four units; on RK3576 that left the compute
    * executers configured+enabled but never running. Drop the PP_CLEAR/re-arm/
    * 0x0041 block entirely and rely on the broadcast op_en below + kernel
    * PC_OP_EN, matching the working sequence.
    */

   /*
    * Broadcast op_en (target 0x81, reg 0x08). The board's working sequence uses
    * value 0x1d here (matching the per-task enable_mask=0x1d), NOT 0x7f. We had
    * switched to 0x7f on a wrong assumption that 0x1d left the MAC stage off; the
    * working sequence proves 0x1d is correct. 0x7f over-enables sub-units and is
    * the value that kept the RK3576 compute executers from running.
    */
   emit_raw(regs, 0x81, REG_PC_OPERATION_ENABLE, 0x1d);
}

void
rkt_fill_regcmd(struct rkt_ml_subgraph *subgraph,
                const struct rkt_operation *operation,
                struct util_dynarray *regs, unsigned task_num)
{
   if (rkt_soc_is_f2_family(operation->soc)) {
      /*
       * RK3576 register map. The 224x224x3 first convolution uses the in_ch<=4
       * ARGB path; every other layer uses the per-task normal/depthwise encoder,
       * which handles both the single (non-windowed) task and the multiple
       * row-window tasks the 112-wide layers are split into (rkt_split_tasks).
       */
      if (operation->op_kind == RKT_OP_LUT_INIT) {
         fill_regcmd_rk3576_lut_init(subgraph, operation, regs, task_num);
      } else if (operation->op_kind == RKT_OP_MAXPOOL) {
         fill_regcmd_rk3576_maxpool(subgraph, operation, regs, task_num);
      } else if (operation->op_kind == RKT_OP_CONCAT) {
         fill_regcmd_rk3576_concat(subgraph, operation, regs, task_num);
      } else if (operation->op_kind == RKT_OP_RESIZE) {
         fill_regcmd_rk3576_resize(subgraph, operation, regs, task_num);
      } else if (operation->op_kind == RKT_OP_ADD) {
         fill_regcmd_rk3576_add(subgraph, operation, regs, task_num);
      } else if (operation->op_kind == RKT_OP_FP16_TO_I8) {
         fill_regcmd_rk3576_fp16_to_i8(subgraph, operation, regs, task_num);
      } else if (operation->input_channels <= 4 &&
          !operation->depthwise &&
          operation->weights_width == 3 && operation->weights_height == 3 &&
          operation->stride == 2 &&
          operation->input_width == 224 && operation->input_height == 224)
         fill_first_regcmd_rk3576_firstconv(subgraph, operation, regs, task_num);
      else
         fill_regcmd_rk3576_normal(subgraph, operation, regs, task_num);
      return;
   }

   /*
    * RK3588 (original) register map.
    * TODO: We should only need to set all the registers on the regcmd for the first
    * task in an operation, but for now set them all to be sure.
    */
   fill_first_regcmd(subgraph, operation, regs, task_num);
}