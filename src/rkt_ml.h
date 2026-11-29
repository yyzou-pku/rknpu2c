/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#ifndef RKT_ML_H
#define RKT_ML_H

#include "rkt_base.h"

#include "rkt_device.h"

// http://nvdla.org/hw/v1/ias/unit_description.html#convolution-buffer
// CBUF (convolution buffer) bank count and entries-per-bank differ by SoC and
// are selected at runtime (screen->cbuf_*, copied onto each rkt_operation):
//   RK3588: 12 banks x 256 entries (384 KiB);  RK3576: 16 banks x 512 (1 MiB).
// The entry width is the 128-byte HW atomic on both, so it stays a constant.
#define CBUF_ENTRY_SIZE       128
#define FEATURE_ATOMIC_SIZE   16
#define WEIGHT_ATOMIC_SIZE    32
#define ATOMIC_K_SIZE         16

struct split_task {
   unsigned num;

   unsigned top_slice;
   unsigned bottom_slice;
   unsigned num_overlap_slices;
   unsigned num_retain_slices;
   unsigned convolutions;

   unsigned pad_top;
   unsigned pad_bottom;
   unsigned pad_left;
   unsigned pad_right;

   unsigned stride_x;
   unsigned stride_y;

   unsigned input_width;
   unsigned input_height;
   unsigned input_channels;
   unsigned input_channels_real;
   int32_t input_zero_point;
   float input_scale;
   unsigned input_data_entries;
   int input_line_stride;
   int input_surface_stride;
   unsigned input_offset;
   /* RK3576 row-window: cumulative staged input rows of the windows before this
    * one (-> CNA CBUF input offset, 0x1040 low) and this window's first real
    * input row (-> CNA DATA_REUSE base, 0x103c low). */
   unsigned cbuf_input_row_start;
   unsigned cbuf_reuse_row;

   /*
    * Input rows this task actually STAGES, which is not the same as the rows
    * its window covers once a window overlaps the one before it.
    *
    * The vendor's capture of a 112x112 stride-1 depthwise writes both numbers
    * for its second window and they differ: 0x102c carries 23, the rows the
    * window spans, while 0x1028, 0x1078 and 0x1098 all carry 21, the rows it
    * brings in. The first two of the 23 are already in the CBUF from the
    * window before, and the reuse base at 0x103c points back at them.
    */
   unsigned staged_rows;

   unsigned output_width;
   unsigned output_height;
   unsigned output_channels;
   unsigned output_channels_real;
   int32_t output_zero_point;
   float output_scale;
   int output_surface_stride;
   unsigned output_offset;

   unsigned weights_width;
   unsigned weights_height;
   unsigned weights_kernels;
   unsigned weights_zero_point;
   float weights_scale;

   unsigned input_banks;
   unsigned weights_banks;

   unsigned atomic_count;
   unsigned surfaces_per_row;

   unsigned regcfg_amount;
   uint32_t regcfg_addr;
};

enum rkt_act_type {
      RKT_ACT_NONE = 0,
      RKT_ACT_RELU,   /* Fused hardware ReLU via DPU_OUT_CLIP_MIN = out_zp */
      RKT_ACT_SILU,   /* Fused hardware SiLU via DPU LUT 0x4108..0x4194 */
   };

enum rkt_op_kind {
      RKT_OP_CONV2D = 0,
      RKT_OP_ADD,
      RKT_OP_MAXPOOL,
      RKT_OP_CONCAT,
      RKT_OP_RESIZE,
      RKT_OP_LUT_INIT,
      RKT_OP_FP16_TO_I8,
   };

struct rkt_operation {
   struct pipe_resource *regcmd;
   struct pipe_resource *weights;
   struct pipe_resource *biases;

   bool depthwise;
   bool reuse_weights_cbuf;
   unsigned truncate_bits;
   bool padding_same;
   unsigned stride;

   bool addition_input;
   int addition_offset;
   float addition_scale;

   unsigned input_index;
   unsigned input_width;
   unsigned input_height;
   unsigned input_channels;
   int32_t input_zero_point;
   float input_scale;
   bool input_signed;

   unsigned output_index;
   unsigned output_width;
   unsigned output_height;
   unsigned output_channels;
   int32_t output_zero_point;
   float output_scale;
   bool output_signed;

   unsigned weights_width;
   unsigned weights_height;
   int32_t weights_zero_point;
   float weights_scale;

   int add_tensor;

   /* SoC + CBUF geometry, copied from the screen so the per-operation task
    * splitter and register encoders can branch without a screen handle. */
   enum rkt_soc soc;
   unsigned cbuf_banks;
   unsigned cbuf_entries_per_bank;
   unsigned cbuf_bank_size;

   /* YOLOv5 operator extensions (ReLU/SiLU fusion, Add, PPU MaxPool) */
   enum rkt_op_kind op_kind;
   uint32_t bn_offset;
   float    add_a_scale, add_b_scale;
   int32_t  add_a_zp, add_b_zp;
   unsigned concat_count;
   unsigned concat_inputs[8];
   unsigned concat_channels[8];
   bool concat_aliased;
   enum rkt_act_type act;
   unsigned pool_kw, pool_kh, pool_stride;
   unsigned pool_pad_left, pool_pad_right, pool_pad_top, pool_pad_bottom;
   int32_t  pool_pad_val;

   struct util_dynarray tasks; /* struct split_task */
};

struct rkt_ml_subgraph {
   struct pipe_ml_subgraph base;

   struct util_dynarray operations; /* rkt_operation */
   struct util_dynarray tensors;
   struct util_dynarray tensor_offsets;    /* pipe_resource* */

   /*
    * RK3576 whole-graph dispatch: the vendor submits every task of every layer
    * as ONE PC job (task_number = total tasks, uniform per-task regcmd stride,
    * a single OP_EN). All operations' per-task regcmds are repacked contiguously
    * at that uniform stride into this one buffer; each split_task.regcfg_addr is
    * rewritten to point into it. NULL on RK3588 (per-operation dispatch).
    */
   struct pipe_resource *graph_regcmd;
   unsigned graph_task_count;
   unsigned graph_stride_amount;
   uint32_t ext_out_handles[16];
   unsigned ext_out_count; /* uniform per-task regcmd u64 count (== stride) */
};

bool
rkt_ml_operation_supported(struct pipe_context *pcontext, const struct pipe_ml_operation *operation);

struct pipe_ml_subgraph *
rkt_ml_subgraph_create(struct pipe_context *pcontext,
                       const struct pipe_ml_operation *poperations,
                       unsigned count);

void rkt_ml_subgraph_invoke(struct pipe_context *pcontext,
                            struct pipe_ml_subgraph *psubgraph,
                            unsigned inputs_count, unsigned input_idxs[],
                            void *inputs[], bool is_signed[]);

void rkt_ml_subgraph_read_outputs(struct pipe_context *pcontext,
                                  struct pipe_ml_subgraph *psubgraph,
                                  unsigned outputs_count,
                                  unsigned output_idxs[], void *outputs[],
                                  bool is_signed[]);

void rkt_ml_subgraph_destroy(struct pipe_context *context,
                             struct pipe_ml_subgraph *psubgraph);

struct rkt_resource *rkt_get_tensor(struct rkt_ml_subgraph *subgraph,
                                    unsigned idx);
static inline uint32_t
rkt_get_tensor_addr(struct rkt_ml_subgraph *subgraph, unsigned idx)
{
   uint32_t off = (idx < util_dynarray_num_elements(&subgraph->tensor_offsets, uint32_t))
                     ? *util_dynarray_element(&subgraph->tensor_offsets, uint32_t, idx)
                     : 0u;
   return rkt_get_tensor(subgraph, idx)->phys_addr + off;
}

bool rkt_is_depthwise(const struct pipe_ml_operation *poperation);

void rkt_dump_buffer(const uint8_t *ptr, const char *name, int operation_nr,
                     int suboperation_nr, int offset, unsigned size);

/*
 * The RK3576 first conv's right hand edge.
 *
 * Board measurement, rounds 94 to 97: the last output column is the only one
 * that reads a padded tap, and the byte it is fed is a raw zero, before the
 * CNA's per-lane values are applied. With those set to -128, which is what the
 * input's zero point of 128 requires for real pixels, that pad contributes
 * -128 * w instead of nothing, and it is the whole of conv0's residual.
 *
 * Nothing steers that byte. 0x1084 was swept over 0x00, 0x40 and 0x80 and only
 * the row pad moved; 0x1060 is inert; of the two trailing pad fields in 0x1080
 * one is load bearing and the other changes nothing at all.
 *
 * So do not use the hardware's right pad. Widen the input in memory to a whole
 * number of 16 byte units past what the last window reads, fill the extra
 * columns with the input zero point, and tell the CNA the image is that wide.
 * The last window then reads real bytes and no pad is generated. 240 is the
 * first such width for a 224 wide image: 240 * 3 is 720, a whole 45 units, and
 * the 0x1044 low field stays at the 15 the capture already held.
 *
 * ROCKET_FC_WIDE=0 restores the narrow input, which is the control.
 */
static inline bool
rkt_fc_wide(void)
{
   const char *s = getenv("ROCKET_FC_WIDE");
   return s ? atoi(s) != 0 : true;
}

static inline unsigned
rkt_fc_width(unsigned input_width)
{
   return rkt_fc_wide() ? align(input_width + 1, FEATURE_ATOMIC_SIZE)
                        : input_width;
}

/*
 * The 64 byte units one input row occupies in the CBUF, which is what the CNA
 * carries in 0x103c, 0x1044 and the high half of 0x1028.
 *
 * A column costs DIV_ROUND_UP(ic, 16) feature atomics of 16 bytes, so four to
 * a unit, EXCEPT that when the last unit of a column would hold exactly three
 * atomics nothing is packed at all and the row costs a whole unit per column.
 *
 * rkt_task.c has always carried that same trailing-three rule, in units of the
 * 128 byte CBUF entry it banks with, and this file used a plain division for
 * the register instead. The two agree unless the atomic count is 3 modulo 4,
 * that is unless the layer has 33 to 48 input channels, or 113 to 128, and so
 * on.
 *
 * The vendor sides with the rule. Across 87 compiled .rknn it reproduces
 * 0x103c wherever the geometry can be read back cleanly, while the division is
 * wrong on every such layer: c_48 at 80 wide reads 80 against 60, pw48 at 56
 * wide reads 56 against 42, dwbig_112 at 7 wide reads 14 against 13.
 */
static inline unsigned
rkt_entries_per_slice(unsigned input_width, unsigned input_channels)
{
   const unsigned atomics_per_unit = 4;     /* 64 bytes of 16 byte atomics */
   unsigned total = DIV_ROUND_UP(input_channels, FEATURE_ATOMIC_SIZE);
   unsigned last = total % atomics_per_unit;

   return (total / atomics_per_unit) * input_width
          + (last == 3 ? input_width
                       : DIV_ROUND_UP(last * input_width, atomics_per_unit));
}

void rkt_export_rknn_v1004(struct rkt_ml_subgraph *subgraph,
                           const struct pipe_ml_operation *poperations,
                           unsigned pop_count,
                           const char *out_path);

#endif /* RKT_ML_H */
