/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#include <stdlib.h>

#include "rkt_task.h"
#include "rkt_ml.h"

static unsigned
calc_entries_per_slice(struct rkt_operation *operation)
{
   unsigned bpe = sizeof(uint8_t);
   unsigned atomics_per_entry = CBUF_ENTRY_SIZE / FEATURE_ATOMIC_SIZE;
   unsigned total_c_atomics =
      DIV_ROUND_UP(operation->input_channels * bpe, FEATURE_ATOMIC_SIZE);
   unsigned last_c_atomics = total_c_atomics % atomics_per_entry;
   unsigned int_c_entries =
      (total_c_atomics / atomics_per_entry) * operation->input_width;
   unsigned frac_c_entries =
      (last_c_atomics == 3)
         ? operation->input_width
         : DIV_ROUND_UP(last_c_atomics * operation->input_width,
                        atomics_per_entry);

   return int_c_entries + frac_c_entries;
}

static unsigned
calc_input_banks(struct rkt_operation *operation)
{
   unsigned entries_per_slice = calc_entries_per_slice(operation);
   return DIV_ROUND_UP(entries_per_slice * operation->input_height,
                       operation->cbuf_entries_per_bank);
}

static unsigned
calc_weights_banks(struct rkt_operation *operation)
{
   unsigned bpe = sizeof(uint8_t);
   unsigned bytes = operation->weights_width * operation->weights_height *
                    operation->input_channels * bpe;
   unsigned entries;
   unsigned banks;

   if (!operation->depthwise)
      bytes *= operation->output_channels;
   entries = DIV_ROUND_UP(bytes, CBUF_ENTRY_SIZE);
   banks = DIV_ROUND_UP(entries, operation->cbuf_entries_per_bank);

   /* Why do we need an extra bank? The calc above might be wrong on this HW */
   banks++;

   return banks;
}

static unsigned
calc_line_stride(unsigned width)
{
   return width * ATOMIC_K_SIZE * sizeof(uint8_t);
}

static uint32_t
rkt_env_u32(const char *name, uint32_t def)
{
   const char *s = getenv(name);
   return s ? (uint32_t)strtoul(s, NULL, 0) : def;
}

static bool
rkt_env_bool(const char *name, bool def)
{
   const char *s = getenv(name);
   return s ? atoi(s) != 0 : def;
}

static void
calc_explicit_padding(const struct rkt_operation *operation,
                      unsigned *pad_top, unsigned *pad_bottom,
                      unsigned *pad_left, unsigned *pad_right)
{
   if (operation->padding_same && operation->weights_width > 1) {
      /* Convert from implicit to explicit padding */
      unsigned pad_along_width =
         MAX2((operation->output_width - 1) * operation->stride +
                 operation->weights_width - operation->input_width,
              0);
      unsigned pad_along_height =
         MAX2((operation->output_height - 1) * operation->stride +
                 operation->weights_height - operation->input_height,
              0);
      if (rkt_env_bool("ROCKET_PAD_PYTORCH", false)) {
         *pad_left = (pad_along_width + 1) / 2;
         *pad_right = pad_along_width - *pad_left;
         *pad_top = (pad_along_height + 1) / 2;
         *pad_bottom = pad_along_height - *pad_top;
      } else {
         *pad_left = pad_along_width / 2;
         *pad_right = pad_along_width - *pad_left;
         *pad_top = pad_along_height / 2;
         *pad_bottom = pad_along_height - *pad_top;
      }
   } else {
      *pad_left = 0;
      *pad_right = 0;
      *pad_top = 0;
      *pad_bottom = 0;
   }
}

static void
fill_task(struct rkt_ml_subgraph *subgraph,
          struct rkt_operation *operation,
          struct split_task *task)
{
   task->stride_x = operation->stride;
   task->stride_y = operation->stride;

   task->input_width = operation->input_width;
   if (task->input_width == 8 &&
       (operation->addition_input || operation->add_tensor != -1))
      task->input_width *= 2;

   task->input_height = operation->input_height;
   task->input_channels =
      ALIGN(MAX2(operation->input_channels, FEATURE_ATOMIC_SIZE),
            FEATURE_ATOMIC_SIZE);
   task->input_channels_real = operation->input_channels;
   task->input_zero_point = operation->input_zero_point;
   task->input_scale = operation->input_scale;

   task->output_width = operation->output_width;
   task->output_height = operation->output_height;

   task->output_channels_real = operation->output_channels;
   task->output_channels = ALIGN(MAX2(operation->output_channels, 32), 32);
   if (operation->depthwise) {
      if (task->output_channels_real <= 32)
         task->output_channels *= 2;
      task->output_channels = ALIGN(task->output_channels, 64);
   }

   task->output_zero_point = operation->output_zero_point;
   task->output_scale = operation->output_scale;

   if (task->input_channels_real == 1 &&
       (task->output_channels_real > 1 ||
        (operation->addition_input || operation->add_tensor != -1))) {
      task->input_width = MAX2(task->input_width, FEATURE_ATOMIC_SIZE);
      task->input_line_stride =
         MAX2(calc_line_stride(operation->input_width) / FEATURE_ATOMIC_SIZE,
              FEATURE_ATOMIC_SIZE);

      if (operation->input_channels == 32 && operation->input_width == 80) {
         task->input_line_stride *= 4;
         task->input_surface_stride = (float)task->input_line_stride *
                                      (((float)task->input_height / 4) - 1);
      } else
         task->input_surface_stride =
            (float)task->input_line_stride * (((float)task->input_height) - 1);
   } else {
      task->input_line_stride = calc_line_stride(operation->input_width) / FEATURE_ATOMIC_SIZE;
      task->input_surface_stride =
         (float)task->input_line_stride * (((float)task->input_height) - 1);
   }

   if (task->input_width == 8 &&
       (operation->addition_input || operation->add_tensor != -1)) {
      task->input_line_stride /= 2;
      task->input_surface_stride = 112;
   }

   int output_line_stride = calc_line_stride(operation->output_width);
   task->output_surface_stride = output_line_stride * task->output_height;
   task->output_surface_stride /= FEATURE_ATOMIC_SIZE;

   if (task->input_channels_real == 1)
      task->input_data_entries = task->input_width * task->input_height;
   else if (task->input_width == 40 && task->input_channels_real == 40)
      task->input_data_entries = 40;
   else
      task->input_data_entries = DIV_ROUND_UP(
         task->input_width * 2 *
            DIV_ROUND_UP(task->input_channels_real, FEATURE_ATOMIC_SIZE),
         8);

   task->weights_width = operation->weights_width;
   task->weights_height = operation->weights_height;
   task->weights_zero_point = operation->weights_zero_point;
   task->weights_scale = operation->weights_scale;

   if (operation->depthwise)
      task->weights_kernels = 1;
   else
      task->weights_kernels = ALIGN(operation->output_channels, 2);

   /*
    * DPU_SURFACE_ADD stores the stride between output surfaces in units of
    * 16 bytes (ATOMIC_K_SIZE).  One surface covers output_width × output_height
    * pixels × ATOMIC_K_SIZE bytes = output_width × output_height atoms.
    * The previous formula included an extra ×2 which produced a 2× surface
    * stride, causing DPU to address the wrong memory locations on write-back.
    * DST_SURF_STRIDE uses the same W×H formula with no extra multiplier.
    */
   task->surfaces_per_row = task->output_width * task->output_height;
   if (operation->depthwise)
      task->surfaces_per_row *= 2;
}

void
rkt_split_tasks(struct rkt_ml_subgraph *subgraph,
                struct rkt_operation *operation)
{
   if (operation->op_kind == RKT_OP_CONCAT) {
      if (operation->concat_aliased)
         return;
      unsigned ch_off = 0;
      for (unsigned k = 0; k < operation->concat_count; k++) {
         struct split_task task = {0};
         task.num = k;
         task.input_offset = 0;
         task.output_offset = ch_off * operation->output_height * operation->output_width;
         task.input_banks = operation->concat_channels[k];
         util_dynarray_append(&operation->tasks, struct split_task, task);
         ch_off += ALIGN(operation->concat_channels[k], FEATURE_ATOMIC_SIZE);
      }
      return;
   }
   if (operation->op_kind == RKT_OP_RESIZE) {
      unsigned planes = operation->input_channels / FEATURE_ATOMIC_SIZE;
      unsigned in_plane = operation->input_height * operation->input_width * FEATURE_ATOMIC_SIZE;
      unsigned out_plane = operation->output_height * operation->output_width * FEATURE_ATOMIC_SIZE;
      for (unsigned p = 0; p < planes; p++) {
         struct split_task task = {0};
         task.num = p;
         task.input_offset = p * in_plane;
         task.output_offset = p * out_plane;
         util_dynarray_append(&operation->tasks, struct split_task, task);
      }
      return;
   }
   if (operation->op_kind == RKT_OP_LUT_INIT || operation->op_kind == RKT_OP_ADD || operation->op_kind == RKT_OP_FP16_TO_I8) {
      struct split_task task = {0};
      task.num = 0;
      util_dynarray_append(&operation->tasks, struct split_task, task);
      return;
   }
   if (operation->op_kind == RKT_OP_MAXPOOL) {
      unsigned full_iw = operation->input_width;
      unsigned full_ow = operation->output_width;
      unsigned kw = operation->pool_kw ? operation->pool_kw : 5u;
      unsigned st = operation->pool_stride ? operation->pool_stride : 1u;
      /* PPU line buffer holds up to 18 input columns per tile */
      unsigned max_ow = (18u >= kw) ? ((18u - kw) / st + 1u) : 1u;
      unsigned x0 = 0;
      while (x0 < full_ow) {
         unsigned ow = MIN2(max_ow, full_ow - x0);
         unsigned pad_l = (x0 == 0) ? operation->pool_pad_left : 0u;
         unsigned pad_r = (x0 + ow >= full_ow) ? operation->pool_pad_right : 0u;
         int raw_x0 = (int)(x0 * st) - (int)operation->pool_pad_left;
         unsigned in_x0 = (raw_x0 > 0) ? (unsigned)raw_x0 : 0u;
         int raw_x1 = (int)((x0 + ow - 1u) * st + kw) - (int)operation->pool_pad_left;
         unsigned in_x1 = MIN2(full_iw, (unsigned)MAX2(raw_x1, 1));
         unsigned iw = in_x1 - in_x0;
         struct split_task task = {0};
         task.num = util_dynarray_num_elements(&operation->tasks, struct split_task);
         task.input_offset = in_x0 * FEATURE_ATOMIC_SIZE;
         task.output_offset = x0 * FEATURE_ATOMIC_SIZE;
         task.input_banks = iw;
         task.weights_banks = ow;
         task.pad_left = pad_l;
         task.pad_right = pad_r;
         task.pad_top = operation->pool_pad_top;
         task.pad_bottom = operation->pool_pad_bottom;
         util_dynarray_append(&operation->tasks, struct split_task, task);
         x0 += ow;
      }
      return;
   }
   /* Function mostly taken from NVDLA */
   unsigned entries_per_slice = calc_entries_per_slice(operation);
   unsigned input_banks_required = calc_input_banks(operation);
   unsigned weights_banks_required = calc_weights_banks(operation);
   unsigned available_weights_banks = weights_banks_required;
   unsigned available_input_banks = operation->cbuf_banks - weights_banks_required;
   unsigned pad_top;
   unsigned pad_bottom;
   unsigned pad_left;
   unsigned pad_right;

   calc_explicit_padding(operation, &pad_top, &pad_bottom, &pad_left,
                         &pad_right);

   if (weights_banks_required + 1 < operation->cbuf_banks) {
      /* Full weights, partial input */
      operation->reuse_weights_cbuf = true;
   } else {
      /* Partial weights, partial input */
      operation->reuse_weights_cbuf = false;
      available_input_banks = 7;
      available_weights_banks = operation->cbuf_banks - available_input_banks;
   }

   /*
    * RK3576 in_ch>4 row-window split: the 112-wide layers stage only a window
    * of input rows in the CBUF, so the convolution is dispatched as balanced
    * row-window tasks (window output rows measured on the board). Stride-1
    * (depthwise 3x3 / pointwise) is handled here; other shapes use the generic
    * path below.
    */
   /*
    * ROCKET_STRIDE_WIN=0 puts the stride == 1 gate back, which is the control:
    * with it, a stride 2 layer falls through to the slice splitter below.
    *
    * That fall-through is what broke MobileNet. The splitter below is the
    * RK3588 derived one and it fills top_slice and bottom_slice, not the
    * RK3576 fields this encoder reads, so staged_rows, input_offset,
    * cbuf_input_row_start and cbuf_reuse_row all stay zero. Round 104 measured
    * op3, a 112 wide depthwise at stride 2, at 1 of 64 channels with the whole
    * surface at maxdiff 255 and 95.6 percent of the bad pixels on a rail,
    * while op2 before it matched the offline model exactly.
    */
   /*
    * How much input CBUF one task may stage. Measured on a ROCK 4D by holding
    * the channel count fixed and walking the width, on depthwise layers cut
    * from mn_dw25 so nothing but the size changes:
    *
    *   2450 entries pass, 2592 fail, at 64 channels
    *   1936 entries pass at 128 channels, a count that had only ever failed
    *   3108 entries fail at 32 channels, a count that passes everywhere else
    *
    * So it is a capacity, not a channel count, and it sits at five banks. The
    * 91 that was hardcoded here is that same capacity divided by the one case
    * it was measured on: 2560 / 28 entries per row at 32 channels and 112 wide
    * is 91.4. Deriving it reproduces that 91 exactly and fixes every size the
    * literal got wrong.
    *
    * calc_input_banks is allowed fifteen banks, three times what the hardware
    * will actually stage, and the generic path below never checks. The 112
    * wide layers only ever worked because this path capped them by accident.
    *
    * ROCKET_CBUF_ENTRIES overrides the budget.
    */
   unsigned usable_entries =
      rkt_env_u32("ROCKET_CBUF_ENTRIES",
                  ((operation->soc == RKT_SOC_RV1126B) ? 3u : 5u) *
                  operation->cbuf_entries_per_bank);
   bool over_budget = entries_per_slice * operation->input_height > usable_entries;

   bool is_fc_4x4 = (rkt_soc_is_f2_family(operation->soc) && !operation->depthwise &&
                     operation->input_channels == 3 &&
                     operation->weights_width == 4 && operation->weights_height == 4 &&
                     operation->stride == 4 &&
                     (operation->input_width % 16 == 0) && (operation->input_height % 4 == 0));
   if (is_fc_4x4) {
      unsigned full_oh = operation->output_height;
      unsigned out_start = 0;
      /* Derive max output rows per task from CBUF budget (~5120 entries / (ow)) */
      unsigned max_orows = MAX2(5040u / MAX2(operation->output_width, 1u), 1u);
      while (out_start < full_oh) {
         unsigned orows = MIN2(max_orows, full_oh - out_start);
         unsigned irows = orows * 4;
         struct split_task task = {0};
         task.num = util_dynarray_num_elements(&operation->tasks, struct split_task);
         fill_task(subgraph, operation, &task);
         task.input_height = irows;
         task.output_height = orows;
         task.staged_rows = irows;
         task.input_offset = (out_start * 4) * operation->input_width * 3;
         task.output_offset = out_start * operation->output_width * FEATURE_ATOMIC_SIZE;
         util_dynarray_append(&operation->tasks, struct split_task, task);
         out_start += orows;
      }
      return;
   }

   bool is_mbnet_fc = (operation->input_channels <= 4 && !operation->depthwise &&
                       operation->weights_width == 3 && operation->weights_height == 3 &&
                       operation->stride == 2 &&
                       operation->input_width == 224 && operation->input_height == 224);
   if (rkt_soc_is_f2_family(operation->soc) && !is_mbnet_fc &&
       (operation->input_width >= 112 || over_budget) &&
       (operation->stride == 1 || rkt_env_bool("ROCKET_STRIDE_WIN", true))) {
      unsigned full_oh = operation->output_height;
      unsigned in_h = operation->input_height;
      /*
       * Vendor row-window tiling for the 112-wide stride-1 layers. The CNA stages
       * at most ~91 input rows per task -- smaller than the bank math above would
       * allow (the CBUF is split for ping-pong double buffering) -- so each layer
       * is dispatched as input-row windows. The window is sized on INPUT rows; the
       * output rows follow from the kernel: dw1 (3x3) -> 90 + 22 output (91 + 23
       * input), pw1 (1x1) -> 91 + 21 (91 + 21). Each window is "capped"
       * (win_orows < full_oh), so the encoder emits one surface line per output row
       * with the vendor's non-"capped"-flag form (it never uses the bit28 /
       * 0x30000000 flags). Window N's CNA CBUF input offset (0x1040 low) is the
       * cumulative staged input rows of the earlier windows, carried in the task.
       */
      /*
       * ROCKET_ROWWIN=N overrides the input rows staged per task.
       *
       * Round 60 put the depthwise error exactly here. The row maxdiff profile
       * of a 112x112 depthwise, sampled every eighth row, is
       *
       *     1 1 1 1 1 1 1 1 1 1 1 1 200 200
       *
       * so rows 0 to 88 are within one of the reference, which is rounding,
       * and rows 96 and 104 are garbage. With max_iwin 91 this loop emits 90
       * output rows then 22, so task 0 is right and task 1 is wrong. The
       * vendor's own capture of the same layer carries 0x4024 = 0x59 then 0x15,
       * 90 rows then 22, so the SPLIT matches and it is the second window's
       * setup that does not.
       *
       * That also explains why every regular shape in this project is perfect:
       * they are 80x80 or smaller and take the single-task path below.
       *
       * Moving the boundary is the cheapest way to tell a per-window bug from
       * a bug at one particular row. N >= 113 gives one task and the whole
       * surface should come out right; N = 46 gives three and the error should
       * start at the second one wherever that now falls.
       */
      const char *rw = getenv("ROCKET_ROWWIN");
      unsigned max_iwin = rw ? (unsigned)strtoul(rw, NULL, 0)
                             : MAX2(usable_entries / entries_per_slice, 1u);
      unsigned stride = operation->stride;
      unsigned kh = operation->weights_height;
      unsigned line_in = calc_line_stride(operation->input_width);
      unsigned line_out = calc_line_stride(operation->output_width);
      unsigned out_start = 0;
      unsigned cbuf_rows = 0;
      unsigned staged_end = 0;   /* input rows already in the CBUF */
      /*
       * The absolute input row that currently sits at CBUF row 0. Window 0
       * writes at row 0 and every later window addresses the buffer by
       * absolute input row, so the whole layer's input has to fit at once.
       *
       * It does not always. Measured on a ROCK 4D, a window may stage about
       * 2560 entries but the WHOLE layer only about 5120, ten banks, and past
       * that the surface comes back garbage:
       *
       *   pass  4608, 4802, 5000 entries    fail  5202, 5408, 6050, 6272
       *
       * Four predictions at three channel counts confirmed it and a channel
       * count story cannot produce them: 32 channels passes at 136 wide, 4624,
       * and fails at 152, 5776, while 128 channels passes at 64 wide, 4096,
       * and fails at 80, 6400.
       *
       * So when the running total would run past the buffer, start again at
       * CBUF row 0 and restage this window in full. Both bases are then
       * relative to cbuf_base, which is what the emitter already multiplies by
       * the surface stride.
       *
       * ROCKET_CBUF_TOTAL overrides the budget.
       */
      unsigned cbuf_base = 0;
      unsigned total_entries =
         rkt_env_u32("ROCKET_CBUF_TOTAL",
                     ((operation->soc == RKT_SOC_RV1126B) ? 6u : 10u) *
                     operation->cbuf_entries_per_bank);

      while (out_start < full_oh) {
         struct split_task task = {0};
         /*
          * Output row o reads input rows o*stride - pad_top through
          * o*stride - pad_top + kh - 1. The old form of this was written for
          * stride 1 only, where that is o - overlap through o + overlap, and
          * it under-staged a stride 2 layer by half: for a 112 to 56 layer it
          * asked for 57 of the 112 input rows in a single window, so every
          * output row past the middle convolved rows that were never there.
          *
          * At stride 1 this reduces to exactly the old numbers, which is the
          * check that matters: 90 output rows then 22, staging 91 then 21.
          */
         unsigned base = out_start * stride;
         unsigned in_lo = (base >= pad_top) ? base - pad_top : 0;
         unsigned max_hi = in_lo + max_iwin - 1;
         /* largest out_end whose last input row still fits the window */
         unsigned span = max_hi + pad_top + 1;
         unsigned out_end = (span >= kh) ? (span - kh) / stride + 1 : out_start + 1;
         out_end = MIN2(full_oh, MAX2(out_end, out_start + 1));
         unsigned win_orows = out_end - out_start;
         unsigned hi = (out_end - 1) * stride + kh - 1;
         unsigned in_hi = MIN2(in_h - 1, (hi >= pad_top) ? hi - pad_top : 0);
         unsigned win_irows = in_hi - in_lo + 1;
         bool last = out_end >= full_oh;

         task.num =
            util_dynarray_num_elements(&operation->tasks, struct split_task);
         fill_task(subgraph, operation, &task);
         task.input_banks = available_input_banks;
         task.weights_banks = available_weights_banks;
         task.input_data_entries = task.input_banks * operation->cbuf_entries_per_bank;
         /*
          * A window overlaps the one before it by `overlap` rows, and those
          * rows are ALREADY in the CBUF. Staging them again writes them a
          * second time at the next free CBUF row, so everything after them
          * sits `overlap` rows too late and the window convolves shifted
          * input. That is the whole of the depthwise error: round 60 measured
          * rows 0 to 88 within one of the reference and rows 96 and 104
          * garbage, on a split of 90 output rows then 22.
          *
          * The vendor's capture of this exact layer writes both numbers for
          * its second window and they differ: 0x102c carries 23, the rows the
          * window spans, while 0x1028, 0x1078 and 0x1098 carry 21, the rows it
          * stages. mesa wrote 23 to all four.
          *
          * So stage from the first row that is not already there, and let the
          * reuse base at 0x103c reach back for the rest.
          *
          * ROCKET_STAGE_ALL=1 restores the old behaviour, and is the control:
          * it has to reproduce the broken second window exactly.
          */
         unsigned new_lo = MAX2(in_lo, staged_end);
         unsigned staged = (in_hi >= new_lo) ? in_hi - new_lo + 1 : 0;

         if (getenv("ROCKET_STAGE_ALL")) {
            new_lo = in_lo;
            staged = win_irows;
         }

         if ((cbuf_rows + staged) * entries_per_slice > total_entries) {
            cbuf_base = in_lo;
            cbuf_rows = 0;
            new_lo = in_lo;
            staged = win_irows;
         }

         task.output_height = win_orows;
         task.input_height = win_irows;
         task.staged_rows = staged;
         task.input_offset = new_lo * line_in;
         task.output_offset = out_start * line_out;
         task.cbuf_input_row_start = cbuf_rows;
         task.cbuf_reuse_row = in_lo - cbuf_base;
         task.pad_top = (out_start == 0) ? pad_top : 0;
         task.pad_bottom = last ? pad_bottom : 0;
         task.pad_left = pad_left;
         task.pad_right = pad_right;
         task.atomic_count = task.output_width * win_orows;

         util_dynarray_append(&operation->tasks, struct split_task, task);
         cbuf_rows += staged;
         staged_end = in_hi + 1;
         out_start = out_end;
      }
      return;
   }

   if (input_banks_required <= available_input_banks) {
      /* Full weights, full input */

      struct split_task task = {0};

      task.num = 0;
      fill_task(subgraph, operation, &task);
      task.input_banks = input_banks_required;
      task.weights_banks = operation->cbuf_banks - task.input_banks;
      task.input_data_entries = task.input_banks * operation->cbuf_entries_per_bank;
      task.input_height = operation->input_height;

      task.pad_top = pad_top;
      task.pad_bottom = pad_bottom;
      task.pad_left = pad_left;
      task.pad_right = pad_right;

      task.atomic_count = task.output_width * task.output_height;

      util_dynarray_append(&operation->tasks, struct split_task, task);

      return;
   }

   struct split_task task = {0};
   unsigned available_slices =
      (operation->cbuf_entries_per_bank * available_input_banks) / entries_per_slice;

   task.num = 0;
   fill_task(subgraph, operation, &task);
   task.input_banks = available_input_banks;
   task.weights_banks = available_weights_banks;

   task.top_slice = 0;
   task.bottom_slice = available_slices - 1;

   task.pad_top = pad_top;
   task.pad_left = pad_left;
   task.pad_right = pad_right;

   util_dynarray_append(&operation->tasks, struct split_task, task);

   for (unsigned slice = operation->weights_height - pad_top - 1;
        slice < operation->input_height;) {
      memset(&task, 0, sizeof(task));

      struct split_task *prev_task = util_dynarray_element(
         &operation->tasks, struct split_task,
         util_dynarray_num_elements(&operation->tasks, struct split_task) - 1);

      while (slice <= prev_task->bottom_slice) {
         slice += operation->stride;
      }
      if (slice > prev_task->bottom_slice) {
         slice -= operation->stride;
      }

      task.num = util_dynarray_num_elements(&operation->tasks, struct split_task);
      fill_task(subgraph, operation, &task);
      task.top_slice = MIN2(slice, prev_task->bottom_slice) -
                       (operation->weights_height - 1) + operation->stride;
      task.bottom_slice = task.top_slice + available_slices - 1;
      task.pad_left = pad_left;
      task.pad_right = pad_right;

      // check if current task is the last one
      if (task.bottom_slice >= operation->input_height - 1) {
         task.bottom_slice = operation->input_height - 1;
         task.pad_bottom = pad_bottom;
         util_dynarray_append(&operation->tasks, struct split_task, task);
         break;
      }

      slice = task.top_slice + operation->weights_height - 1;
      util_dynarray_append(&operation->tasks, struct split_task, task);
   }

   struct split_task *last_task = util_dynarray_element(
      &operation->tasks, struct split_task,
      util_dynarray_num_elements(&operation->tasks, struct split_task) - 1);
   if (last_task->top_slice >= operation->input_height ||
       last_task->bottom_slice >= (operation->input_height + pad_bottom)) {
      (void)util_dynarray_pop_ptr(&operation->tasks, struct split_task);
   }

   // determine overlap slices between 2 split chunks
   for (int i = 1;
        i < util_dynarray_num_elements(&operation->tasks, struct split_task);
        i++) {
      struct split_task *prev_task =
         util_dynarray_element(&operation->tasks, struct split_task, i - 1);
      struct split_task *cur_task =
         util_dynarray_element(&operation->tasks, struct split_task, i);

      if (prev_task->bottom_slice >= cur_task->top_slice) {
         cur_task->num_overlap_slices =
            prev_task->bottom_slice - cur_task->top_slice + 1;
         prev_task->num_retain_slices = cur_task->num_overlap_slices;
      } else {
         cur_task->num_overlap_slices = 0;
         prev_task->num_retain_slices = 0;
      }
   }

   unsigned output_height_processed = 0;
   for (int i = 0;
        i < util_dynarray_num_elements(&operation->tasks, struct split_task);
        i++) {
      struct split_task *cur_task =
         util_dynarray_element(&operation->tasks, struct split_task, i);

      unsigned slice = cur_task->top_slice + (operation->weights_height - 1) -
                       cur_task->pad_top;

      while (slice <= cur_task->bottom_slice + cur_task->pad_bottom) {
         slice += operation->stride;
         cur_task->convolutions++;
      }

      cur_task->bottom_slice =
         MIN2(cur_task->bottom_slice, operation->input_height - 1);

      cur_task->input_height = cur_task->bottom_slice - cur_task->top_slice + 1;

      cur_task->output_width = (cur_task->input_width + cur_task->pad_left +
                                cur_task->pad_right - operation->weights_width) /
                                  operation->stride +
                               1;
      cur_task->output_height =
         (cur_task->input_height + cur_task->pad_top + cur_task->pad_bottom -
          operation->weights_height) /
            operation->stride +
         1;
      cur_task->atomic_count = cur_task->output_width * cur_task->output_height;

      cur_task->input_offset =
         calc_line_stride(operation->input_width) * cur_task->top_slice;
      cur_task->output_offset =
         calc_line_stride(operation->output_width) * output_height_processed;

      cur_task->input_banks = available_input_banks;
      cur_task->weights_banks = available_weights_banks;
      cur_task->input_data_entries = cur_task->input_banks * operation->cbuf_entries_per_bank;

      output_height_processed += cur_task->output_height;
   }
}
