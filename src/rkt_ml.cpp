/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#include "rkt_base.h"



#include "rkt_coefs.h"
#include "rkt_ml.h"
#include <time.h>

#include "rkt_regcmd.h"
#include "rkt_task.h"

void
rkt_dump_buffer(const uint8_t *ptr, const char *name, int operation_nr,
                int suboperation_nr, int offset, unsigned size)
{
   char buffer[255];

   snprintf(buffer, sizeof(buffer), "mesa-%s-%03u-%03u.bin", name, operation_nr,
            suboperation_nr);

   FILE *f = fopen(buffer, "wb");
   assert(f);
   fwrite(ptr + offset, 1, size, f);
   if (ferror(f)) {
      DBG("Error in writing to file: %s\n", strerror(errno));
   }
   fflush(f);
   fclose(f);
}

static void
create_tensor(struct rkt_ml_subgraph *subgraph, unsigned idx,
              unsigned size)
{
   struct pipe_context *context = subgraph->base.context;
   struct pipe_resource **tensors = (struct pipe_resource **)util_dynarray_begin(&subgraph->tensors);

   assert(idx < util_dynarray_num_elements(&subgraph->tensors,
                                           struct pipe_resource *));

   struct pipe_resource *res = tensors[idx];

   if (res != NULL) {
      assert(size == pipe_buffer_size(res));
      return;
   }

   res = pipe_buffer_create(context->screen, 0, PIPE_USAGE_DEFAULT, size);
   tensors[idx] = res;
}

struct rkt_resource *
rkt_get_tensor(struct rkt_ml_subgraph *subgraph,
               unsigned idx)
{
   return rkt_resource(
      *util_dynarray_element(&subgraph->tensors, struct pipe_resource *, idx));
}

bool
rkt_is_depthwise(const struct pipe_ml_operation *poperation)
{
   unsigned input_channels = poperation->input_tensors[0]->dims[3];
   unsigned output_channels = poperation->output_tensors[0]->dims[3];

   return poperation->conv.depthwise && input_channels > 1 &&
          output_channels > 1;
}

static unsigned
calc_raw_output_size(struct rkt_operation *operation)
{
   unsigned output_channels_1 =
      DIV_ROUND_UP(operation->output_channels, FEATURE_ATOMIC_SIZE) * 2;
   unsigned output_channels_2 = FEATURE_ATOMIC_SIZE;

   return operation->output_width * operation->output_height *
          output_channels_1 * output_channels_2;
}

/*
 * RK3576: repack every operation's per-task regcmds into ONE subgraph buffer at a
 * uniform stride, so rkt_ml_subgraph_invoke can dispatch the whole graph as a
 * single PC job (task_number = total tasks, one OP_EN) the way the vendor does.
 *
 * The PC sequencer, given PC_DATA_ADDR = first task's regcmd and task_number = N,
 * runs N tasks back-to-back by striding a fixed (pc_data_amount+1)*scale u64 each
 * time; pc_data_amount is derived (in the kernel) from task[0]'s regcmd_count. So
 * every task must occupy the SAME stride. We size the stride from the largest task
 * and zero-pad the rest (the PC reads padding entries as NOPs: tgt=0/reg=0/val=0).
 *
 * Each per-task regcmd ends with an in-stream broadcast OP_EN (target 0x81, reg
 * 0x08 = 0x1d). The vendor's per-task regcmd has none because the vendor PC reads
 * a per-task enable_mask from its DMA task descriptor; rocket does NOT replicate
 * that descriptor path, so this in-stream broadcast OP_EN is what actually engages
 * the CNA/CORE/DPU units for each task. Keep it (dropping it leaves every task
 * configured-but-never-running: STAT=0, no bit16 engage, all-zero output).
 */
static void
rkt_pack_graph_regcmd(struct rkt_ml_subgraph *subgraph)
{
   struct pipe_context *pcontext = subgraph->base.context;
   unsigned total_tasks = 0;

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation) {
      if (!operation->regcmd)
         continue;
      total_tasks += util_dynarray_num_elements(&operation->tasks, struct split_task);
   }
   if (total_tasks == 0)
      return;

   /* Pass 1: compute per-task tight packed u64 length (even-aligned, room for 4-word trailer) */
   unsigned *task_packed = (unsigned *)calloc(total_tasks, sizeof(unsigned));
   unsigned *task_offs   = (unsigned *)calloc(total_tasks, sizeof(unsigned));
   unsigned total_u64 = 0;
   unsigned g = 0;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation) {
      if (!operation->regcmd)
         continue;
      util_dynarray_foreach (&operation->tasks, struct split_task, task) {
         /* Non-conv ops emit 1 broadcast OP_EN (+3 trailer slots); conv emits 4 unit OP_ENs (replaced in place) */
         unsigned need = (operation->op_kind == RKT_OP_CONV2D)
                            ? task->regcfg_amount
                            : (task->regcfg_amount + 3u);
         unsigned packed = ((need + 1u) / 2u) * 2u;
         task_offs[g] = total_u64 * sizeof(uint64_t);
         task_packed[g] = packed;
         total_u64 += packed;
         g++;
      }
   }

   subgraph->graph_regcmd =
      pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT,
                         total_u64 * sizeof(uint64_t));
   subgraph->graph_task_count = total_tasks;
   subgraph->graph_stride_amount = 0;

   struct pipe_transfer *wtransfer = NULL;
   uint8_t *dst = (uint8_t *)pipe_buffer_map(pcontext, subgraph->graph_regcmd,
                                  PIPE_MAP_WRITE, &wtransfer);
   memset(dst, 0, total_u64 * sizeof(uint64_t));

   uint64_t graph_addr = rkt_resource(subgraph->graph_regcmd)->phys_addr;
   g = 0;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation) {
      if (!operation->regcmd || util_dynarray_num_elements(&operation->tasks, struct split_task) == 0)
         continue;
      struct pipe_transfer *rtransfer = NULL;
      uint8_t *src = (uint8_t *)pipe_buffer_map(pcontext, operation->regcmd,
                                     PIPE_MAP_READ, &rtransfer);
      uint64_t op_addr = rkt_resource(operation->regcmd)->phys_addr;

      util_dynarray_foreach (&operation->tasks, struct split_task, task) {
         unsigned src_off = task->regcfg_addr - op_addr;
         unsigned packed = task_packed[g];
         uint64_t *task_dst = (uint64_t *)(dst + task_offs[g]);
         memcpy(task_dst, src + src_off, task->regcfg_amount * sizeof(uint64_t));

         uint32_t next_addr =
            (g + 1 < total_tasks) ? (uint32_t)(graph_addr + task_offs[g + 1]) : 0u;
         uint32_t next_amt =
            (g + 1 < total_tasks) ? (task_packed[g + 1] / 2u - 1u) : 0u;

         for (unsigned e = 0; e < task->regcfg_amount; e++) {
            uint16_t etgt = (uint16_t)((task_dst[e] >> 48) & 0xffff);
            uint16_t ereg = (uint16_t)(task_dst[e] & 0xffff);
            bool is_open = (etgt == 0x81 && ereg == 0x08) ||
                           ereg == 0x1008 || ereg == 0x3008 ||
                           ereg == 0x4008 || ereg == 0x5008;
            if (!is_open)
               continue;
            if (e + 3 < packed) {
               uint32_t en_mask = (operation->op_kind == RKT_OP_MAXPOOL) ? 0x60u :
                                  ((operation->op_kind == RKT_OP_CONCAT || operation->op_kind == RKT_OP_RESIZE || operation->op_kind == RKT_OP_LUT_INIT || operation->op_kind == RKT_OP_ADD || operation->op_kind == RKT_OP_FP16_TO_I8) ? 0x18u : 0x1du);
               task_dst[e + 0] = ((uint64_t)0x0101 << 48) | ((uint64_t)next_addr << 16) | 0x0010;
               task_dst[e + 1] = ((uint64_t)0x0101 << 48) | ((uint64_t)next_amt << 16) | 0x0014;
               task_dst[e + 2] = ((uint64_t)0x0041 << 48);
               task_dst[e + 3] = ((uint64_t)0x0081 << 48) | ((uint64_t)en_mask << 16) | 0x0008;
            }
            break;
         }

         task->regcfg_addr = graph_addr + task_offs[g];
         /* Encode explicit PPU flag in bit 31 so shim needs no count heuristic */
         task->regcfg_amount = packed | ((operation->op_kind == RKT_OP_MAXPOOL) ? 0x80000000u : 0u);
         g++;
      }
      pipe_buffer_unmap(pcontext, rtransfer);
   }

   pipe_buffer_unmap(pcontext, wtransfer);
   free(task_packed);
   free(task_offs);
}

static void
compile_operation(struct rkt_ml_subgraph *subgraph,
                  struct rkt_operation *operation)
{
   struct pipe_context *pcontext = subgraph->base.context;
   unsigned regcfg_total_size = 0;
   struct util_dynarray *regcfgs;
   struct pipe_transfer *transfer = NULL;
   unsigned num_tasks =
      util_dynarray_num_elements(&operation->tasks, struct split_task);

   regcfgs = (struct util_dynarray *)calloc(num_tasks, sizeof(struct util_dynarray));

   for (int i = 0; i < num_tasks; i++) {
      util_dynarray_init(&regcfgs[i], NULL);
      rkt_fill_regcmd(subgraph, operation, &regcfgs[i], i);

      unsigned size =
         util_dynarray_num_elements(&regcfgs[i], uint64_t) * sizeof(uint64_t);
      regcfg_total_size += ALIGN(size, 64);
   }

   operation->regcmd = pipe_buffer_create(pcontext->screen, 0,
                                          PIPE_USAGE_DEFAULT, regcfg_total_size);
   uint8_t *regcmd =
      (uint8_t *)pipe_buffer_map(pcontext, operation->regcmd, PIPE_MAP_WRITE, &transfer);

   unsigned regcmd_offset = 0;
   for (int i = 0; i < num_tasks; i++) {
      unsigned size = util_dynarray_num_elements(&regcfgs[i], uint64_t);
      struct split_task *task =
         util_dynarray_element(&operation->tasks, struct split_task, i);

      if (i < num_tasks - 1 && !rkt_soc_is_f2_family(operation->soc)) {
         /*
          * RK3588 chains tasks inside one PC run by patching the next task's
          * regcmd address into the trailing PC_BASE_ADDRESS/PC_REGISTER_AMOUNTS
          * slots. RK3576 instead dispatches each task as its own PC submit (the
          * kernel iterates the drm_rocket_task array), and the per-window regcmd
          * ends in real unit registers — so this patch would corrupt them.
          *
          * Patch next address and amount of regs to fetch, positions are relative
          * to end */
         unsigned reg_count = util_dynarray_num_elements(&regcfgs[i], uint64_t);
         uint64_t *next_address_reg =
            util_dynarray_element(&regcfgs[i], uint64_t, reg_count - 4);
         uint64_t *reg_count_reg =
            util_dynarray_element(&regcfgs[i], uint64_t, reg_count - 3);

         uint64_t addr = rkt_resource(operation->regcmd)->phys_addr +
                         regcmd_offset + ALIGN(size * sizeof(uint64_t), 64);
         *next_address_reg |= addr << 16;

         unsigned regs_to_fetch =
            util_dynarray_num_elements(&regcfgs[i + 1], uint64_t);
         regs_to_fetch -= 4;
         regs_to_fetch = ALIGN(regs_to_fetch / 2, 2);
         *reg_count_reg |= regs_to_fetch << 16;
      }

      memcpy(regcmd + regcmd_offset, util_dynarray_begin(&regcfgs[i]),
             size * sizeof(uint64_t));
      util_dynarray_fini(&regcfgs[i]);

      task->regcfg_amount = size;
      task->regcfg_addr =
         rkt_resource(operation->regcmd)->phys_addr + regcmd_offset;

      if (DBG_ENABLED(ROCKET_DBG_DUMP_BOS))
         rkt_dump_buffer(regcmd, "regcmd", 0, i, regcmd_offset,
                         (size + 4) * sizeof(uint64_t));

      /*
       * ROCKET_DUMP_REGCMD=1 prints the assembled register stream to stderr,
       * one entry per line, so two runs that differ in one model parameter can
       * be diffed from the console log alone. dump_bos writes files, which do
       * not come back from the board.
       *
       * The same ordered-write diff against the vendor is what found the
       * PC_TASK_CON field layout; this is the same instrument pointed at two
       * of our own runs instead.
       */
      if (getenv("ROCKET_DUMP_REGCMD")) {
         const uint64_t *rc = (const uint64_t *)(regcmd + regcmd_offset);
         for (unsigned e = 0; e < size; e++) {
            uint64_t w = rc[e];
            fprintf(stderr, "RC t%u %02u t=%04x r=%04x v=%08x\n", i, e,
                    (unsigned)(w >> 48), (unsigned)(w & 0xffff),
                    (unsigned)((w >> 16) & 0xffffffff));
         }
      }

      regcmd_offset += ALIGN(size * sizeof(uint64_t), 64);
   }

   pipe_buffer_unmap(pcontext, transfer);

   for (int i = 0; i < num_tasks; i++) {
      util_dynarray_fini(&regcfgs[i]);
   }

   free(regcfgs);
}

static struct rkt_operation *find_producer(struct rkt_ml_subgraph *subgraph, unsigned tensor_idx);

static void
lower_convolution(struct rkt_ml_subgraph *subgraph,
                  const struct pipe_ml_operation *poperation,
                  struct rkt_operation *operation)
{
   util_dynarray_init(&operation->tasks, NULL);

   struct rkt_screen *screen = rkt_screen(subgraph->base.context->screen);
   operation->soc = screen->soc;
   operation->cbuf_banks = screen->cbuf_banks;
   operation->cbuf_entries_per_bank = screen->cbuf_entries_per_bank;
   operation->cbuf_bank_size = screen->cbuf_bank_size;
   operation->op_kind = RKT_OP_CONV2D;
   operation->act = poperation->conv.relu ? RKT_ACT_RELU : RKT_ACT_NONE;

   operation->depthwise = rkt_is_depthwise(poperation);
   operation->padding_same = poperation->conv.padding_same;
   operation->stride = poperation->conv.stride_x;

   operation->input_index = poperation->input_tensors[0]->index;
   operation->input_height = poperation->input_tensors[0]->dims[1];
   operation->input_width = poperation->input_tensors[0]->dims[2];
   operation->input_channels = poperation->input_tensors[0]->dims[3];
   operation->input_zero_point = poperation->input_tensors[0]->zero_point;
   operation->input_scale = poperation->input_tensors[0]->scale;
   operation->input_signed = poperation->input_tensors[0]->is_signed;

   operation->output_index = poperation->output_tensors[0]->index;
   operation->output_height = poperation->output_tensors[0]->dims[1];
   operation->output_width = poperation->output_tensors[0]->dims[2];
   operation->output_channels = poperation->output_tensors[0]->dims[3];
   operation->output_zero_point = poperation->output_tensors[0]->zero_point;
   operation->output_scale = poperation->output_tensors[0]->scale;
   operation->output_signed = poperation->output_tensors[0]->is_signed;

   operation->weights_width = poperation->conv.weight_tensor->dims[3];
   operation->weights_height = poperation->conv.weight_tensor->dims[2];
   /*
    * ROCKET_PW_AS_3X3: rkt_fill_weights synthesises a 3x3 kernel for a 1x1
    * conv, with the outer ring at the weight zero point so it contributes
    * nothing to the MAC. Widen the geometry here too so every derived value
    * follows: the weight DMA counts, the CBUF weight bytes per kernel, the
    * kernel word in 0x1024, and the SAME padding, which becomes 1 on each side
    * and cancels against the ring.
    */
   if (getenv("ROCKET_PW_AS_3X3") && rkt_soc_is_f2_family(screen->soc) &&
       !operation->depthwise &&
       operation->input_channels > 4 &&
       operation->weights_width == 1 && operation->weights_height == 1) {
      operation->weights_width = 3;
      operation->weights_height = 3;
      operation->padding_same = true;
   }
   operation->weights_zero_point = poperation->conv.weight_tensor->zero_point;
   /*
    * MobileNet conv/depthwise weights are PER-AXIS quantized: the real scales
    * live in weight_tensor->scales[output_channel], while the singular
    * ->scale field is left ~1.0. Using the singular scale made the OUT_CVT
    * requant multiplier ~320x too large, so every normal-path layer saturated
    * to the output offset (depthwise -> 0x80, pointwise -> 0x00) and the whole
    * graph after the first conv came out constant/zero. The DPU OUT_CVT is a
    * single global scale, so collapse the per-channel scales to their mean as
    * a first-order requant (per-channel correction belongs in the weight-buffer
    * tail, like the vendor, and is a TODO).
    */
   if (poperation->conv.weight_tensor->scales) {
      unsigned n = poperation->output_tensors[0]->dims[3];
      float mx = n ? poperation->conv.weight_tensor->scales[0] : poperation->conv.weight_tensor->scale;
      for (unsigned c = 1; c < n; c++)
         if (poperation->conv.weight_tensor->scales[c] > mx)
            mx = poperation->conv.weight_tensor->scales[c];
      operation->weights_scale = mx;
   } else {
      operation->weights_scale = poperation->conv.weight_tensor->scale;
   }

   struct rkt_operation *in_prod =
      find_producer(subgraph, poperation->input_tensors[0]->index);
   if (in_prod && in_prod->op_kind == RKT_OP_CONCAT &&
       operation->weights_width == 1 &&
       operation->weights_height == 1) {
      operation->input_channels = in_prod->output_channels;
   }
   operation->weights = rkt_fill_weights(subgraph, poperation);
   operation->biases =
      rkt_fill_biases(subgraph, poperation, &operation->truncate_bits);
}

static struct rkt_operation *
find_first_consumer(struct rkt_ml_subgraph *subgraph, unsigned tensor_index)
{
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      if (operation->input_index == tensor_index)
         return operation;
   }

   return NULL;
}

static struct rkt_operation *
find_producer(struct rkt_ml_subgraph *subgraph,
              unsigned tensor_index)
{
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      if (operation->output_index == tensor_index)
         return operation;
   }

   return NULL;
}

static unsigned
count_tensors(const struct pipe_ml_operation *poperations,
              unsigned count)
{
   unsigned tensor_count = 0;

   for (unsigned i = 0; i < count; i++) {
      const struct pipe_ml_operation *poperation = &poperations[i];
      tensor_count = MAX2(tensor_count, poperation->input_tensors[0]->index);
      tensor_count = MAX2(tensor_count, poperation->output_tensors[0]->index);
      switch (poperation->type) {
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION:
         tensor_count = MAX2(tensor_count, poperation->conv.weight_tensor->index);
         tensor_count = MAX2(tensor_count, poperation->conv.bias_tensor->index);
         break;
      case PIPE_ML_OPERATION_TYPE_ADD:
      case PIPE_ML_OPERATION_TYPE_MUL:
         tensor_count = MAX2(tensor_count, poperation->input_tensors[1]->index);
         break;
      case PIPE_ML_OPERATION_TYPE_POOLING:
      case PIPE_ML_OPERATION_TYPE_RESIZE:
      case PIPE_ML_OPERATION_TYPE_LOGISTIC:
         break;
      case PIPE_ML_OPERATION_TYPE_CONCATENATION:
         for (unsigned k = 0; k < poperation->input_count; k++)
            tensor_count = MAX2(tensor_count, poperation->input_tensors[k]->index);
         break;
      default:
         DBG("poperation->type %d\n", poperation->type);
         UNREACHABLE("Unsupported ML operation type");
      }
   }

   return tensor_count + 1;
}

static bool
tensor_quantization_supported(struct pipe_tensor *tensor)
{
   /*
    * Per-axis quantization not supported, for details see:
    * https://ai.google.dev/edge/litert/models/quantization_spec#per-axis_vs_per-tensor
    */
   return tensor->scales == NULL && tensor->zero_points == NULL;
}

bool
rkt_ml_operation_supported(struct pipe_context *pcontext,
                           const struct pipe_ml_operation *operation)
{
   bool supported = false;

   switch (operation->type) {
   case PIPE_ML_OPERATION_TYPE_CONVOLUTION: {
      struct pipe_tensor *input_tensor = operation->input_tensors[0];
      struct pipe_tensor *weight_tensor = operation->conv.weight_tensor;
      struct pipe_tensor *bias_tensor = operation->conv.bias_tensor;
      struct pipe_tensor *output_tensor = operation->output_tensors[0];

      // Dilation not yet implemented. Per-axis WEIGHTS/BIAS are now handled
      // (rkt_coefs.c emits the per-channel C[oc] from weight_tensor->scales[],
      // validated byte-exact on the board); activations stay per-tensor.
      (void) weight_tensor;
      (void) bias_tensor;
      if (tensor_quantization_supported(input_tensor) &&
          tensor_quantization_supported(output_tensor) &&
          operation->conv.dilation_width_factor == 1 &&
          operation->conv.dilation_height_factor == 1)
         supported = true;

      break;
   }
   case PIPE_ML_OPERATION_TYPE_ADD:
      supported = operation->input_tensors[0]->resource == NULL &&
                  operation->input_tensors[1]->resource == NULL;
      break;
   case PIPE_ML_OPERATION_TYPE_POOLING: {
      struct pipe_tensor *in_t = operation->input_tensors[0];
      struct pipe_tensor *out_t = operation->output_tensors[0];
      supported = rkt_soc_is_f2_family(rkt_screen(pcontext->screen)->soc) &&
                  operation->pooling.type == PIPE_ML_POOLING_TYPE_MAX &&
                  operation->pooling.filter_width >= 2 && operation->pooling.filter_width <= 7 &&
                  operation->pooling.filter_height >= 2 && operation->pooling.filter_height <= 7 &&
                  operation->pooling.stride_x >= 1 && operation->pooling.stride_x <= 4 &&
                  operation->pooling.stride_x == operation->pooling.stride_y &&
                  in_t->is_signed && out_t->is_signed &&
                  (in_t->dims[3] % 16 == 0);
      break;
   }
   case PIPE_ML_OPERATION_TYPE_CONCATENATION: {
      struct pipe_tensor *out_t = operation->output_tensors[0];
      bool ok = rkt_soc_is_f2_family(rkt_screen(pcontext->screen)->soc) &&
                (operation->conc.axis == 3 || operation->conc.axis == -1) &&
                operation->input_count >= 2 && operation->input_count <= 8 &&
                out_t->is_signed;
      for (unsigned k = 0; ok && k < operation->input_count; k++) {
         struct pipe_tensor *in_t = operation->input_tensors[k];
         if (!in_t->is_signed ||
             in_t->zero_point != out_t->zero_point ||
             fabsf(in_t->scale - out_t->scale) > 1e-6f)
            ok = false;
      }
      supported = ok;
      break;
   }
   case PIPE_ML_OPERATION_TYPE_RESIZE: {
      struct pipe_tensor *in_t = operation->input_tensors[0];
      struct pipe_tensor *out_t = operation->output_tensors[0];
      supported = rkt_soc_is_f2_family(rkt_screen(pcontext->screen)->soc) &&
                  in_t->is_signed && out_t->is_signed &&
                  (in_t->dims[3] % 16 == 0) &&
                  out_t->dims[1] == in_t->dims[1] * 2 &&
                  out_t->dims[2] == in_t->dims[2] * 2 &&
                  out_t->dims[3] == in_t->dims[3] &&
                  in_t->zero_point == out_t->zero_point &&
                  fabsf(in_t->scale - out_t->scale) <= 1e-6f;
      break;
   }
   case PIPE_ML_OPERATION_TYPE_LOGISTIC:
   case PIPE_ML_OPERATION_TYPE_MUL:
      supported = rkt_soc_is_f2_family(rkt_screen(pcontext->screen)->soc) &&
                  operation->input_tensors[0]->is_signed &&
                  operation->output_tensors[0]->is_signed;
      break;
   default:
      supported = false;
   }

   return supported;
}

struct pipe_ml_subgraph *
rkt_ml_subgraph_create(struct pipe_context *pcontext,
                       const struct pipe_ml_operation *poperations,
                       unsigned count)
{
   struct rkt_ml_subgraph *subgraph;
   unsigned tensor_count;

   subgraph = (struct rkt_ml_subgraph *)calloc(1, sizeof(*subgraph));
   subgraph->base.context = pcontext;

   tensor_count = count_tensors(poperations, count);
   util_dynarray_init(&subgraph->tensors, NULL);
   util_dynarray_init(&subgraph->tensor_offsets, NULL);
   util_dynarray_init(&subgraph->operations, NULL);
   if (!util_dynarray_resize(&subgraph->tensors, struct pipe_resource *,
                             tensor_count))
      return NULL;
   memset(util_dynarray_begin(&subgraph->tensors), 0, subgraph->tensors.size);
   if (!util_dynarray_resize(&subgraph->tensor_offsets, uint32_t, tensor_count))
      return NULL;
   memset(util_dynarray_begin(&subgraph->tensor_offsets), 0, subgraph->tensor_offsets.size);

   /* Lower */
   for (int i = 0; i < count; i++) {
      struct rkt_operation operation = {0};
      operation.add_tensor = -1;

      switch (poperations[i].type) {
      case PIPE_ML_OPERATION_TYPE_CONVOLUTION:
         lower_convolution(subgraph, &poperations[i], &operation);
         /* Fuse Conv2D(act=NONE) -> LOGISTIC -> MUL(conv, logistic) into hardware DPU LUT SiLU */
         if (operation.act == RKT_ACT_NONE &&
             i + 2 < (int)count &&
             poperations[i + 1].type == PIPE_ML_OPERATION_TYPE_LOGISTIC &&
             poperations[i + 2].type == PIPE_ML_OPERATION_TYPE_MUL &&
             poperations[i + 1].input_tensors[0]->index == operation.output_index) {
            unsigned c_idx = operation.output_index;
            unsigned s_idx = poperations[i + 1].output_tensors[0]->index;
            unsigned m0 = poperations[i + 2].input_tensors[0]->index;
            unsigned m1 = poperations[i + 2].input_tensors[1]->index;
            if ((m0 == c_idx && m1 == s_idx) || (m0 == s_idx && m1 == c_idx)) {
               struct pipe_tensor *mout = poperations[i + 2].output_tensors[0];
               operation.act = RKT_ACT_SILU;
               operation.output_index = mout->index;
               operation.output_scale = mout->scale;
               operation.output_zero_point = mout->zero_point;
               operation.output_signed = mout->is_signed;
               /* Write 64-byte NRDMA BN scalar record into operation.biases right past coef+scale tables */
               unsigned tb = rkt_coef_table_bytes(operation.depthwise, operation.output_channels);
               unsigned sb = rkt_scale_table_bytes(operation.output_channels);
               uint32_t bn_off = ALIGN(tb + sb + 64u, 64u);
               operation.bn_offset = bn_off;
               double bn_ratio = (double)operation.input_scale * (double)operation.weights_scale * (16384.0 / 5.80);
               int bn_shift = 0;
               while (bn_shift < 30 && bn_ratio * (double)(1ULL << bn_shift) < 16384.0)
                  bn_shift++;
               while (bn_shift > 0 && bn_ratio * (double)(1ULL << bn_shift) >= 32768.0)
                  bn_shift--;
               uint16_t bn_mul = (uint16_t)llround(bn_ratio * (double)(1ULL << bn_shift));
               if (bn_mul > 0x7fffu) bn_mul = 0x7fffu;
               struct pipe_transfer *bt = NULL;
               uint8_t *bm = (uint8_t *)pipe_buffer_map(pcontext, operation.biases,
                                             PIPE_MAP_READ | PIPE_MAP_WRITE, &bt);
               memset(bm + bn_off, 0, 64);
               memcpy(bm + bn_off + 0x20, &bn_mul, 2);
               uint16_t sh_w = (uint16_t)(((bn_shift & 0xff) << 8) | (bn_shift & 0xff));
               memcpy(bm + bn_off + 0x30, &sh_w, 2);
               pipe_buffer_unmap(pcontext, bt);
               i += 2;
            }
         }
         if (getenv("ROCKET_FP16_IO") &&
             rkt_soc_is_f2_family(rkt_screen(pcontext->screen)->soc) &&
             !operation.depthwise && operation.input_channels == 1 &&
             operation.weights_width == 3 && operation.weights_height == 3 &&
             operation.stride == 2) {
            unsigned orig_out = operation.output_index;
            unsigned fp16_tid = util_dynarray_num_elements(&subgraph->tensors, struct pipe_resource *);
            struct pipe_resource *null_res = NULL;
            util_dynarray_append(&subgraph->tensors, struct pipe_resource *, null_res);
            unsigned zero_off = 0;
            util_dynarray_append(&subgraph->tensor_offsets, unsigned, zero_off);
            operation.output_index = fp16_tid;
            util_dynarray_append(&subgraph->operations, struct rkt_operation, operation);

            struct rkt_operation cvt = {0};
            cvt.soc = operation.soc;
            cvt.op_kind = RKT_OP_FP16_TO_I8;
            cvt.input_index = fp16_tid;
            cvt.output_index = orig_out;
            cvt.input_height = operation.output_height;
            cvt.input_width = operation.output_width;
            cvt.input_channels = operation.output_channels;
            cvt.output_height = operation.output_height;
            cvt.output_width = operation.output_width;
            cvt.output_channels = operation.output_channels;
            cvt.output_zero_point = operation.output_zero_point;
            cvt.output_scale = operation.output_scale;
            cvt.output_signed = operation.output_signed;
            cvt.add_tensor = -1;
            util_dynarray_init(&cvt.tasks, NULL);
            util_dynarray_append(&subgraph->operations, struct rkt_operation, cvt);
         } else {
            util_dynarray_append(&subgraph->operations, struct rkt_operation,
                                 operation);
         }
         break;
      case PIPE_ML_OPERATION_TYPE_POOLING: {
         const struct pipe_ml_operation *pop = &poperations[i];
         operation.soc = rkt_screen(pcontext->screen)->soc;
         operation.op_kind = RKT_OP_MAXPOOL;
         operation.input_index = pop->input_tensors[0]->index;
         operation.output_index = pop->output_tensors[0]->index;
         operation.input_height = pop->input_tensors[0]->dims[1];
         operation.input_width = pop->input_tensors[0]->dims[2];
         operation.input_channels = pop->input_tensors[0]->dims[3];
         operation.output_height = pop->output_tensors[0]->dims[1];
         operation.output_width = pop->output_tensors[0]->dims[2];
         operation.output_channels = pop->output_tensors[0]->dims[3];
         operation.input_signed = pop->input_tensors[0]->is_signed;
         operation.output_signed = pop->output_tensors[0]->is_signed;
         operation.input_zero_point = pop->input_tensors[0]->zero_point;
         operation.output_zero_point = pop->output_tensors[0]->zero_point;
         operation.input_scale = pop->input_tensors[0]->scale;
         operation.output_scale = pop->output_tensors[0]->scale;
         operation.pool_kw = pop->pooling.filter_width;
         operation.pool_kh = pop->pooling.filter_height;
         operation.pool_stride = pop->pooling.stride_x;
         if (pop->pooling.padding_same) {
            unsigned pad_w = MAX2((int)((operation.output_width - 1) * operation.pool_stride + operation.pool_kw) - (int)operation.input_width, 0);
            unsigned pad_h = MAX2((int)((operation.output_height - 1) * operation.pool_stride + operation.pool_kh) - (int)operation.input_height, 0);
            operation.pool_pad_left = pad_w / 2;
            operation.pool_pad_right = pad_w - operation.pool_pad_left;
            operation.pool_pad_top = pad_h / 2;
            operation.pool_pad_bottom = pad_h - operation.pool_pad_top;
         }
         /* INT8 minimum (-128) is the universal identity element for signed MaxPool */
         operation.pool_pad_val = 0x7ff80;
         util_dynarray_init(&operation.tasks, NULL);
         util_dynarray_append(&subgraph->operations, struct rkt_operation,
                              operation);
         break;
      }
      case PIPE_ML_OPERATION_TYPE_CONCATENATION: {
         const struct pipe_ml_operation *pop = &poperations[i];
         operation.soc = rkt_screen(pcontext->screen)->soc;
         operation.op_kind = RKT_OP_CONCAT;
         operation.input_index = pop->input_tensors[0]->index;
         operation.output_index = pop->output_tensors[0]->index;
         operation.input_height = pop->input_tensors[0]->dims[1];
         operation.input_width = pop->input_tensors[0]->dims[2];
         operation.input_channels = pop->input_tensors[0]->dims[3];
         operation.output_height = pop->output_tensors[0]->dims[1];
         operation.output_width = pop->output_tensors[0]->dims[2];
         unsigned total_phys_ch = 0;
         for (unsigned k = 0; k < pop->input_count; k++)
            total_phys_ch += ALIGN(pop->input_tensors[k]->dims[3], FEATURE_ATOMIC_SIZE);
         operation.output_channels = total_phys_ch;
         operation.input_signed = pop->input_tensors[0]->is_signed;
         operation.output_signed = pop->output_tensors[0]->is_signed;
         operation.input_zero_point = pop->input_tensors[0]->zero_point;
         operation.output_zero_point = pop->output_tensors[0]->zero_point;
         operation.input_scale = pop->input_tensors[0]->scale;
         operation.output_scale = pop->output_tensors[0]->scale;
         operation.concat_count = pop->input_count;
         for (unsigned k = 0; k < pop->input_count; k++) {
            operation.concat_inputs[k] = pop->input_tensors[k]->index;
            operation.concat_channels[k] = pop->input_tensors[k]->dims[3];
         }
         util_dynarray_init(&operation.tasks, NULL);
         util_dynarray_append(&subgraph->operations, struct rkt_operation,
                              operation);
         break;
      }
      case PIPE_ML_OPERATION_TYPE_RESIZE: {
         const struct pipe_ml_operation *pop = &poperations[i];
         operation.soc = rkt_screen(pcontext->screen)->soc;
         operation.op_kind = RKT_OP_RESIZE;
         operation.input_index = pop->input_tensors[0]->index;
         operation.output_index = pop->output_tensors[0]->index;
         operation.input_height = pop->input_tensors[0]->dims[1];
         operation.input_width = pop->input_tensors[0]->dims[2];
         operation.input_channels = pop->input_tensors[0]->dims[3];
         operation.output_height = pop->output_tensors[0]->dims[1];
         operation.output_width = pop->output_tensors[0]->dims[2];
         operation.output_channels = pop->output_tensors[0]->dims[3];
         operation.input_signed = pop->input_tensors[0]->is_signed;
         operation.output_signed = pop->output_tensors[0]->is_signed;
         operation.input_zero_point = pop->input_tensors[0]->zero_point;
         operation.output_zero_point = pop->output_tensors[0]->zero_point;
         operation.input_scale = pop->input_tensors[0]->scale;
         operation.output_scale = pop->output_tensors[0]->scale;
         util_dynarray_init(&operation.tasks, NULL);
         util_dynarray_append(&subgraph->operations, struct rkt_operation,
                              operation);
         break;
      }
      case PIPE_ML_OPERATION_TYPE_ADD: {
         /* Fuse tensor addition into the LATER-scheduled producer convolution */
         struct pipe_tensor *t0 = poperations[i].input_tensors[0];
         struct pipe_tensor *t1 = poperations[i].input_tensors[1];
         struct pipe_tensor *tout = poperations[i].output_tensors[0];
         struct rkt_operation *op0 = find_producer(subgraph, t0->index);
         struct rkt_operation *op1 = find_producer(subgraph, t1->index);
         struct rkt_operation *conv_op = NULL;
         struct rkt_operation *skip_op = NULL;
         struct pipe_tensor *skip_t = NULL;

         if (op0 && op1) {
            if (op1 > op0) {
               conv_op = op1; skip_op = op0; skip_t = t0;
            } else {
               conv_op = op0; skip_op = op1; skip_t = t1;
            }
         } else if (op0) {
            conv_op = op0; skip_t = t1;
         } else if (op1) {
            conv_op = op1; skip_t = t0;
         }
         assert(conv_op);

         if (conv_op && conv_op->op_kind == RKT_OP_CONV2D && conv_op->act != RKT_ACT_SILU && !rkt_soc_is_f2_family(rkt_screen(pcontext->screen)->soc)) {
            if (skip_op)
               skip_op->addition_input = true;
            conv_op->add_tensor = skip_t->index;
            conv_op->output_index = tout->index;
            conv_op->output_scale = tout->scale;
            conv_op->output_zero_point = tout->zero_point;
            conv_op->output_signed = tout->is_signed;
            conv_op->addition_offset =
               skip_t->is_signed ? (-skip_t->zero_point) : (0x80 - skip_t->zero_point);
            conv_op->addition_scale = skip_t->scale;
         } else {
            /* Standalone DPU EW Add (e.g. after Conv+SiLU where EW LUT is already occupied).
             * Order inputs so a_scale <= b_scale so mul_a <= 16384 * 2^shift_a cleanly. */
            struct pipe_tensor *ta = t0, *tb = t1;
            if (ta->scale > tb->scale) {
               ta = t1; tb = t0;
            }
            operation.soc = rkt_screen(pcontext->screen)->soc;
            operation.op_kind = RKT_OP_ADD;
            operation.input_index = ta->index;
            operation.add_tensor = tb->index;
            operation.output_index = tout->index;
            operation.input_height = ta->dims[1];
            operation.input_width = ta->dims[2];
            operation.input_channels = ta->dims[3];
            operation.output_height = tout->dims[1];
            operation.output_width = tout->dims[2];
            operation.output_channels = tout->dims[3];
            operation.input_signed = ta->is_signed;
            operation.output_signed = tout->is_signed;
            operation.input_zero_point = ta->zero_point;
            operation.output_zero_point = tout->zero_point;
            operation.input_scale = ta->scale;
            operation.output_scale = tout->scale;
            operation.add_a_scale = ta->scale;
            operation.add_b_scale = tb->scale;
            operation.add_a_zp = ta->zero_point;
            operation.add_b_zp = tb->zero_point;
            /* Allocate 64-byte BRDMA scalar record for input A */
            operation.biases = pipe_buffer_create(pcontext->screen, 0, PIPE_USAGE_DEFAULT, 64);
            struct pipe_transfer *bt = NULL;
            uint8_t *bm = (uint8_t *)pipe_buffer_map(pcontext, operation.biases, PIPE_MAP_WRITE, &bt);
            memset(bm, 0, 64);
            int32_t alu_a = -ta->zero_point;
            double ratio_a = 16384.0 * ((double)ta->scale / (double)tb->scale);
            int sh_a = 0;
            while (sh_a < 15 && ratio_a * (double)(1ULL << sh_a) < 16384.0)
               sh_a++;
            while (sh_a > 0 && ratio_a * (double)(1ULL << sh_a) >= 32768.0)
               sh_a--;
            uint16_t mul_a = (uint16_t)llround(ratio_a * (double)(1ULL << sh_a));
            if (mul_a > 0x7fffu) mul_a = 0x7fffu;
            uint16_t sh_w = (uint16_t)(((sh_a & 0xff) << 8) | (sh_a & 0xff));
            memcpy(bm + 0x00, &alu_a, 4);
            memcpy(bm + 0x10, &alu_a, 4);
            memcpy(bm + 0x20, &mul_a, 2);
            memcpy(bm + 0x30, &sh_w, 2);
            pipe_buffer_unmap(pcontext, bt);
            util_dynarray_init(&operation.tasks, NULL);
            util_dynarray_append(&subgraph->operations, struct rkt_operation, operation);
         }

         break;
      }
      default:
         DBG("poperation->type %d\n", poperations[i].type);
         UNREACHABLE("Unsupported ML operation type");
      }
   }

   /* If any op uses hardware SiLU LUT, prepend ONE universal LUT upload task (Task 0) */
   {
      bool need_silu_lut = false;
      unsigned scratch_idx = 0;
      util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
         if (op->act == RKT_ACT_SILU) {
            need_silu_lut = true;
            scratch_idx = op->output_index;
            break;
         }
      }
      if (need_silu_lut) {
         struct rkt_operation lut_op = {0};
         lut_op.soc = rkt_screen(pcontext->screen)->soc;
         lut_op.op_kind = RKT_OP_LUT_INIT;
         lut_op.add_tensor = -1;
         lut_op.input_index = scratch_idx;
         lut_op.output_index = scratch_idx;
         lut_op.input_width = 1;
         lut_op.input_height = 1;
         lut_op.input_channels = 16;
         lut_op.output_width = 1;
         lut_op.output_height = 1;
         lut_op.output_channels = 16;
         util_dynarray_init(&lut_op.tasks, NULL);
         unsigned nops = util_dynarray_num_elements(&subgraph->operations, struct rkt_operation);
         util_dynarray_resize(&subgraph->operations, struct rkt_operation, nops + 1);
         struct rkt_operation *arr = (struct rkt_operation *)util_dynarray_begin(&subgraph->operations);
         memmove(arr + 1, arr, nops * sizeof(struct rkt_operation));
         arr[0] = lut_op;
      }
   }

   /* Create input tensors */
   enum rkt_soc soc = rkt_screen(subgraph->base.context->screen)->soc;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      if (operation->op_kind == RKT_OP_LUT_INIT)
         continue;
      unsigned input_size;

      if (rkt_soc_is_f2_family(soc) && !operation->depthwise &&
          operation->input_channels == 3 &&
          operation->weights_width == 4 && operation->weights_height == 4 &&
          operation->stride == 4 &&
          (operation->input_width % 16 == 0) && (operation->input_height % 4 == 0)) {
         input_size = operation->input_width * operation->input_height * 3;
      } else if (rkt_soc_is_f2_family(soc) && !operation->depthwise &&
          operation->input_channels <= 4 &&
          operation->weights_width == 3 && operation->weights_height == 3 &&
          operation->stride == 2 &&
          operation->input_width == 224 && operation->input_height == 224) {
         input_size = rkt_fc_width(operation->input_width) *
                      operation->input_height * operation->input_channels;
      } else {
         unsigned input_channels_1 =
            DIV_ROUND_UP(operation->input_channels, FEATURE_ATOMIC_SIZE) * 2;
         unsigned input_channels_2 = FEATURE_ATOMIC_SIZE;
         input_size = operation->input_width * operation->input_height *
                      input_channels_1 * input_channels_2;
      }

      if (operation->op_kind == RKT_OP_CONCAT) {
         for (unsigned k = 0; k < operation->concat_count; k++) {
            unsigned c1 = DIV_ROUND_UP(operation->concat_channels[k], FEATURE_ATOMIC_SIZE) * 2;
            unsigned sz = operation->input_width * operation->input_height * c1 * FEATURE_ATOMIC_SIZE;
            create_tensor(subgraph, operation->concat_inputs[k], sz);
         }
      } else {
         create_tensor(subgraph, operation->input_index, input_size);
      }
   }

   /* Create output tensors */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      if (operation->op_kind == RKT_OP_LUT_INIT)
         continue;
      struct rkt_resource *res =
         rkt_get_tensor(subgraph, operation->output_index);
      if (res != NULL)
         continue;

      create_tensor(subgraph, operation->output_index,
                    calc_raw_output_size(operation));
   }

   /* Zero-copy CONCAT buffer aliasing: redirect each concat input tensor to
    * point directly at concat_out_bo + ch_offset, eliminating all 12 DPU copy tasks. */
   if (!getenv("ROCKET_NO_CONCAT_ALIAS")) {
      util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
         if (op->op_kind != RKT_OP_CONCAT)
            continue;
         bool ok = true;
         for (unsigned k = 0; k < op->concat_count; k++) {
            unsigned in_idx = op->concat_inputs[k];
            if (!find_producer(subgraph, in_idx)) { ok = false; break; }
            if (*util_dynarray_element(&subgraph->tensor_offsets, uint32_t, in_idx) != 0) {
               ok = false; break;
            }
            for (unsigned j = 0; j < k; j++)
               if (op->concat_inputs[j] == in_idx) { ok = false; break; }
         }
         if (!ok)
            continue;
         struct pipe_resource *out_prsc = &rkt_get_tensor(subgraph, op->output_index)->base;
         unsigned ch_off = 0;
         for (unsigned k = 0; k < op->concat_count; k++) {
            unsigned in_idx = op->concat_inputs[k];
            struct pipe_resource **slot =
               util_dynarray_element(&subgraph->tensors, struct pipe_resource *, in_idx);
            pipe_resource_reference(slot, out_prsc);
            *util_dynarray_element(&subgraph->tensor_offsets, uint32_t, in_idx) =
               ch_off * op->output_height * op->output_width;
            ch_off += ALIGN(op->concat_channels[k], FEATURE_ATOMIC_SIZE);
         }
         op->concat_aliased = true;
      }
   }

   /* Compile */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation,
                          operation) {
      rkt_split_tasks(subgraph, operation);
      if (util_dynarray_num_elements(&operation->tasks, struct split_task) > 0)
         compile_operation(subgraph, operation);
   }

   /*
    * RK3576 whole-graph single-job dispatch -- DISABLED again. Re-enabling it
    * (even with the per-resume soft-reset now in place) made the kernel re-kick
    * each task from a mid-graph regcmd address and mis-stride the PC: ALL layers,
    * conv0 included, went to distinct=1. The vendor runs the whole graph in ONE
    * PC submit (task_number=N) and its PC iterates task_number off ONE OP_EN with
    * a commit sequence byte-identical to rocket's -- but rocket's PC stops after
    * ~1 task. Per-op keeps conv0 working (distinct=163); the chain breaks because
    * intermediate layers in their own submit don't read their DRAM input. The
    * remaining work is making rocket's PC actually iterate task_number off one
    * OP_EN (true whole-graph), not the per-task re-kick. Keep per-op for now.
    */
   /*
    * RK3576 whole-graph single-job dispatch -- DISABLED (back to per-op).
    * Whole-graph needs the PC to iterate task_number tasks off one OP_EN, but
    * rocket's units only engage via an in-stream broadcast OP_EN (target 0x81 ->
    * all units' reg 0x08 = 0x1d), which ALSO hits the PC's reg 0x08 and restarts
    * the PC each task -> PC_TASK_STATUS stays 0/N, nothing iterates. Stripping
    * the in-stream OP_EN and pulsing PC_OP_EN=0x1d from the kernel does NOT
    * engage the units (a plain pc_writel only writes the PC, not the broadcast),
    * so all units stay at exec_ever=0. The vendor's units engage straight from
    * the S_POINTER arming (EXECUTER_PP_EN) with NO in-stream OP_EN; rocket's do
    * not -- that executer-engages-from-arming gap is the single root of both the
    * whole-graph PC stall AND the per-op first-job ping-pong race, and it is
    * undocumented HW state. Keep per-op (conv0 computes occasionally) until it's
    * cracked. The kernel rocket.multitask_poll path + the strip in
    * rkt_pack_graph_regcmd remain for the next attempt.
    */
   /*
    * RK3576 whole-graph, gated on ROCKET_WHOLE_GRAPH so the DEFAULT stays the
    * known-good per-op path (normal inference still runs without the env).
    * The vendor-exact test: ROCKET_WHOLE_GRAPH=1 (this strips the in-stream
    * OP_EN) + kernel rocket.multitask_poll=1 + rocket.perjob_ppinit=0 (the vendor
    * never re-inits the PP state per job) + rocket.wg_open=0x1 (vendor PC_OP_EN
    * pulse) -- let the units engage from the arming the way the vendor's do,
    * instead of the in-stream broadcast that restarts the PC.
    */
   {
      const char *wg = getenv("ROCKET_WHOLE_GRAPH");
      if (wg ? (atoi(wg) != 0) : rkt_soc_is_f2_family(soc))
         rkt_pack_graph_regcmd(subgraph);
      const char *exp_path = getenv("ROCKET_EXPORT_RKNN");
      if (exp_path && exp_path[0])
         rkt_export_rknn_v1004(subgraph, poperations, count, exp_path);
   }

   return &subgraph->base;
}

static void
free_operation(struct rkt_operation *operation)
{
   pipe_resource_reference(&operation->regcmd, NULL);
   pipe_resource_reference(&operation->weights, NULL);
   pipe_resource_reference(&operation->biases, NULL);
   util_dynarray_fini(&operation->tasks);
}

void
rkt_ml_subgraph_destroy(struct pipe_context *context,
                        struct pipe_ml_subgraph *psubgraph)
{
   struct rkt_ml_subgraph *subgraph = (struct rkt_ml_subgraph *)(psubgraph);

   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, operation)
      free_operation(operation);
   util_dynarray_fini(&subgraph->operations);

   pipe_resource_reference(&subgraph->graph_regcmd, NULL);

   util_dynarray_foreach (&subgraph->tensors, struct pipe_resource *, tensor)
      if (tensor)
         pipe_resource_reference(tensor, NULL);
   util_dynarray_fini(&subgraph->tensors);
   util_dynarray_fini(&subgraph->tensor_offsets);

   free(subgraph);
}
