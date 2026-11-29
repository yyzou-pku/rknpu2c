/*
 * Export a compiled Mesa Rocket F2/F3 (RV1126B / RK3576) subgraph to a
 * standard mini-RKNN v0x1004 binary compatible with rknnmrt.
 *
 * Triggered when ROCKET_EXPORT_RKNN=/path/to/out.rknn is set in the environment.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rkt_base.h"
#include "rkt_ml.h"
#include "rkt_regcmd.h"
#include "rkt_coefs.h"

#define ALIGN_UP(x, a) (((x) + ((a) - 1u)) & ~((a) - 1u))

/* ---- Minimal backward-growing FlatBuffer builder ---- */
struct fb_builder {
   uint8_t *buf;
   size_t cap;
   size_t head;
};

static void fb_init(struct fb_builder *fb, size_t cap)
{
   fb->buf = (uint8_t *)calloc(1, cap);
   fb->cap = cap;
   fb->head = cap;
}

static void fb_fini(struct fb_builder *fb)
{
   free(fb->buf);
   fb->buf = NULL;
}

static uint32_t fb_off(const struct fb_builder *fb)
{
   return (uint32_t)(fb->cap - fb->head);
}

static void fb_pad(struct fb_builder *fb, size_t align)
{
   size_t cur = fb->cap - fb->head;
   size_t pad = (align - (cur % align)) % align;
   fb->head -= pad;
   memset(fb->buf + fb->head, 0, pad);
}

static void fb_push_bytes(struct fb_builder *fb, const void *data, size_t n)
{
   fb->head -= n;
   memcpy(fb->buf + fb->head, data, n);
}

static void fb_push_u8(struct fb_builder *fb, uint8_t v)
{
   fb->buf[--fb->head] = v;
}

static void fb_push_u16(struct fb_builder *fb, uint16_t v)
{
   fb_push_bytes(fb, &v, 2);
}

static void fb_push_u32(struct fb_builder *fb, uint32_t v)
{
   fb_push_bytes(fb, &v, 4);
}

static void fb_push_i32(struct fb_builder *fb, int32_t v)
{
   fb_push_bytes(fb, &v, 4);
}

static void fb_push_ref(struct fb_builder *fb, uint32_t target_off)
{
   uint32_t cur = fb_off(fb) + 4u;
   uint32_t rel = cur - target_off;
   fb_push_u32(fb, rel);
}

static uint32_t fb_string(struct fb_builder *fb, const char *s)
{
   size_t len = strlen(s);
   fb_pad(fb, 4);
   fb_push_u8(fb, 0);
   fb_push_bytes(fb, s, len);
   /* align string body + length to 4 */
   size_t extra = (4 - ((len + 1) % 4)) % 4;
   /* Note: in FlatBuffers, length (u32) must be 4-byte aligned, followed by bytes + NUL */
   /* Simpler: compute exact padded size first */
   fb->head += len + 1; /* undo */
   (void)extra;
   size_t padded = ALIGN_UP(len + 1, 4);
   fb_pad(fb, 4);
   fb->head -= padded;
   memset(fb->buf + fb->head, 0, padded);
   memcpy(fb->buf + fb->head, s, len);
   fb_push_u32(fb, (uint32_t)len);
   return fb_off(fb);
}

static uint32_t fb_u32_vec(struct fb_builder *fb, const uint32_t *vals, size_t n)
{
   fb_pad(fb, 4);
   for (size_t i = n; i > 0; i--)
      fb_push_u32(fb, vals[i - 1]);
   fb_push_u32(fb, (uint32_t)n);
   return fb_off(fb);
}

static uint32_t fb_i32_vec(struct fb_builder *fb, const int32_t *vals, size_t n)
{
   fb_pad(fb, 4);
   for (size_t i = n; i > 0; i--)
      fb_push_i32(fb, vals[i - 1]);
   fb_push_u32(fb, (uint32_t)n);
   return fb_off(fb);
}

static uint32_t fb_f32_vec(struct fb_builder *fb, const float *vals, size_t n)
{
   fb_pad(fb, 4);
   for (size_t i = n; i > 0; i--)
      fb_push_bytes(fb, &vals[i - 1], 4);
   fb_push_u32(fb, (uint32_t)n);
   return fb_off(fb);
}

static uint32_t fb_ref_vec(struct fb_builder *fb, const uint32_t *refs, size_t n)
{
   fb_pad(fb, 4);
   for (size_t i = n; i > 0; i--)
      fb_push_ref(fb, refs[i - 1]);
   fb_push_u32(fb, (uint32_t)n);
   return fb_off(fb);
}

struct fb_field {
   uint16_t slot;
   uint8_t kind; /* 1=u8, 2=u32, 3=ref */
   uint32_t val;
};

static uint32_t fb_table(struct fb_builder *fb, const struct fb_field *fields,
                         size_t nfields, unsigned max_slot)
{
   /* Align object end to 4 */
   fb_pad(fb, 4);
   uint32_t obj_end = fb_off(fb);
   uint32_t vtable_offs[32];
   memset(vtable_offs, 0, sizeof(vtable_offs));

   /* Write fields from end toward start (all 4-byte aligned for simplicity) */
   for (size_t i = nfields; i > 0; i--) {
      const struct fb_field *f = &fields[i - 1];
      if (f->kind == 1) {
         fb_pad(fb, 4);
         fb->head -= 3;
         memset(fb->buf + fb->head, 0, 3);
         fb_push_u8(fb, (uint8_t)f->val);
      } else if (f->kind == 2) {
         fb_pad(fb, 4);
         fb_push_u32(fb, f->val);
      } else {
         fb_pad(fb, 4);
         fb_push_ref(fb, f->val);
      }
      vtable_offs[f->slot] = fb_off(fb); /* temporary: off from buf end */
   }

   fb_pad(fb, 4);
   /* Placeholder for soffset_t (i32) to vtable */
   fb_push_i32(fb, 0);
   uint32_t obj_start = fb_off(fb);
   uint16_t obj_size = (uint16_t)(obj_start - obj_end);

   /* Convert temporary offsets to offsets relative to obj_start */
   for (unsigned s = 0; s <= max_slot; s++) {
      if (vtable_offs[s] != 0)
         vtable_offs[s] = obj_start - vtable_offs[s];
   }

   /* Emit vtable right before obj_start (so displacement = obj_start - vtable_start > 0) */
   uint16_t vtable_size = (uint16_t)(4 + (max_slot + 1) * 2);
   for (int s = (int)max_slot; s >= 0; s--)
      fb_push_u16(fb, (uint16_t)vtable_offs[s]);
   fb_push_u16(fb, obj_size);
   fb_push_u16(fb, vtable_size);
   uint32_t vtable_start = fb_off(fb);

   /* Patch soffset at obj_start: in FlatBuffers, vtable_pos = obj_pos - soffset,
    * where obj_pos = cap - obj_start, vtable_pos = cap - vtable_start,
    * so soffset = obj_pos - vtable_pos = vtable_start - obj_start (> 0). */
   int32_t soff = (int32_t)(vtable_start - obj_start);
   memcpy(fb->buf + (fb->cap - obj_start), &soff, 4);
   return obj_start;
}

static void fb_finish(struct fb_builder *fb, uint32_t root_off, const char id[4])
{
   fb_pad(fb, 4);
   fb_push_bytes(fb, id, 4);
   uint32_t root_pos = fb_off(fb) + 4u - root_off;
   fb_push_u32(fb, root_pos);
}

/* ---- RKNN v0x1004 packed task descriptor (40 bytes) ---- */
struct rknn_task_desc {
   uint32_t flags;
   uint32_t op_idx;
   uint32_t enable_mask;
   uint32_t int_mask;
   uint32_t int_clear;
   uint32_t int_status;
   uint32_t regcfg_amount;
   uint32_t regcfg_offset;
   uint64_t regcmd_addr;
};

struct rknn_io_info {
   unsigned tensor_idx;
   const struct pipe_tensor *pt;
   bool is_input;
   bool is_tight_rgb;
   uint32_t scratch_off;
   uint32_t byte_size;
};

void
rkt_export_rknn_v1004(struct rkt_ml_subgraph *subgraph,
                      const struct pipe_ml_operation *poperations,
                      unsigned pop_count,
                      const char *out_path)
{
   struct pipe_context *pcontext = subgraph->base.context;
   unsigned num_tensors = util_dynarray_num_elements(&subgraph->tensors, struct pipe_resource *);
   if (num_tensors == 0 || !subgraph->graph_regcmd)
      return;

   /* 1. Identify external inputs and outputs from poperations */
   bool *is_produced = (bool *)calloc(num_tensors, sizeof(bool));
   bool *is_consumed = (bool *)calloc(num_tensors, sizeof(bool));
   const struct pipe_tensor **pt_by_idx = (const struct pipe_tensor **)calloc(num_tensors, sizeof(*pt_by_idx));

   for (unsigned i = 0; i < pop_count; i++) {
      const struct pipe_ml_operation *pop = &poperations[i];
      for (unsigned k = 0; k < pop->input_count; k++) {
         if (!pop->input_tensors[k] || pop->input_tensors[k]->resource != NULL) continue;
         unsigned idx = pop->input_tensors[k]->index;
         if (idx < num_tensors) {
            is_consumed[idx] = true;
            if (!pt_by_idx[idx]) pt_by_idx[idx] = pop->input_tensors[k];
         }
      }
      if (pop->type == PIPE_ML_OPERATION_TYPE_CONVOLUTION) {
         unsigned idx = pop->input_tensors[0]->index;
         if (idx < num_tensors) {
            is_consumed[idx] = true;
            pt_by_idx[idx] = pop->input_tensors[0];
         }
      }
      unsigned oidx = pop->output_tensors[0]->index;
      if (oidx < num_tensors) {
         is_produced[oidx] = true;
         pt_by_idx[oidx] = pop->output_tensors[0];
      }
   }

   struct rknn_io_info io_list[32];
   unsigned io_count = 0;
   unsigned in_io_indices[16], out_io_indices[16];
   unsigned n_in = 0, n_out = 0;

   for (unsigned idx = 0; idx < num_tensors; idx++) {
      if (!pt_by_idx[idx])
         continue;
      if (is_consumed[idx] && !is_produced[idx] && io_count < 32 && n_in < 16) {
         io_list[io_count].tensor_idx = idx;
         io_list[io_count].pt = pt_by_idx[idx];
         io_list[io_count].is_input = true;
         io_list[io_count].is_tight_rgb = false;
         in_io_indices[n_in++] = io_count++;
      } else if (is_produced[idx] && !is_consumed[idx] && io_count < 32 && n_out < 16) {
         io_list[io_count].tensor_idx = idx;
         io_list[io_count].pt = pt_by_idx[idx];
         io_list[io_count].is_input = false;
         io_list[io_count].is_tight_rgb = false;
         out_io_indices[n_out++] = io_count++;
      }
   }

   /* Detect tight 3-ch RGB firstconv inputs */
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      if (op->op_kind == RKT_OP_CONV2D && !op->depthwise &&
          op->input_channels == 3 && op->weights_width == 4 &&
          op->weights_height == 4 && op->stride == 4) {
         for (unsigned k = 0; k < io_count; k++) {
            if (io_list[k].is_input && io_list[k].tensor_idx == op->input_index)
               io_list[k].is_tight_rgb = true;
         }
      }
   }

   /* 2. Collect unique BOs for misc (biases), weights, and scratch (tensors),
    * saving original phys_addr so we can restore them cleanly afterwards. */
   struct bo_save {
      struct rkt_resource *rsc;
      uint64_t orig_phys;
      uint32_t arena_off;
      uint32_t size;
   };
   unsigned max_bos = num_tensors + util_dynarray_num_elements(&subgraph->operations, struct rkt_operation) * 2 + 4;
   struct bo_save *misc_bos = (struct bo_save *)calloc(max_bos, sizeof(*misc_bos));
   struct bo_save *wt_bos   = (struct bo_save *)calloc(max_bos, sizeof(*wt_bos));
   struct bo_save *scr_bos  = (struct bo_save *)calloc(max_bos, sizeof(*scr_bos));
   unsigned n_misc = 0, n_wt = 0, n_scr = 0;

   /* Pass A: measure regcmd size */
   unsigned total_tasks = 0;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      total_tasks += util_dynarray_num_elements(&op->tasks, struct split_task);
   }
   unsigned *task_packed = (unsigned *)calloc(total_tasks, sizeof(unsigned));
   unsigned *task_offs   = (unsigned *)calloc(total_tasks, sizeof(unsigned));
   unsigned total_u64 = 0, g = 0;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      util_dynarray_foreach (&op->tasks, struct split_task, task) {
         /* Extract packed length from existing compiled task */
         unsigned raw_cnt = task->regcfg_amount & 0x7fffffffu;
         unsigned packed = ((raw_cnt + 1u) / 2u) * 2u;
         task_offs[g] = total_u64 * 8u;
         task_packed[g] = packed;
         total_u64 += packed;
         g++;
      }
   }
   uint32_t regcmd_size = ALIGN_UP(total_u64 * 8u, 64u);

   /* Pass B: lay out misc (biases) */
   uint32_t misc_cursor = 0;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      if (!op->biases) continue;
      struct rkt_resource *r = rkt_resource(op->biases);
      bool seen = false;
      for (unsigned i = 0; i < n_misc; i++) if (misc_bos[i].rsc == r) seen = true;
      if (!seen) {
         misc_bos[n_misc].rsc = r;
         misc_bos[n_misc].orig_phys = r->phys_addr;
         misc_bos[n_misc].arena_off = regcmd_size + misc_cursor;
         uint32_t used_misc = ALIGN_UP(rkt_coef_table_bytes(op->depthwise, op->output_channels) +
                                       rkt_scale_table_bytes(op->output_channels) + 64u, 64u) + 64u;
         uint32_t msz = (used_misc < r->base.width0) ? used_misc : r->base.width0;
         misc_bos[n_misc].size = msz;
         misc_cursor += ALIGN_UP(msz, 64u);
         n_misc++;
      }
   }
   uint32_t misc_size = ALIGN_UP(misc_cursor, 64u);

   /* Pass C: lay out weights */
   uint32_t wt_cursor = 0;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      if (!op->weights) continue;
      struct rkt_resource *r = rkt_resource(op->weights);
      bool seen = false;
      for (unsigned i = 0; i < n_wt; i++) if (wt_bos[i].rsc == r) seen = true;
      if (!seen) {
         wt_bos[n_wt].rsc = r;
         wt_bos[n_wt].orig_phys = r->phys_addr;
         wt_bos[n_wt].arena_off = regcmd_size + misc_size + wt_cursor;
         wt_bos[n_wt].size = r->base.width0;
         wt_cursor += ALIGN_UP(r->base.width0, 64u);
         n_wt++;
      }
   }
   uint32_t weight_size = ALIGN_UP(wt_cursor, 64u);
   uint32_t scratch_offset = regcmd_size + misc_size + weight_size;

   /* Pass D: lay out scratch (all unique tensor BOs) */
   uint32_t scr_cursor = 0;
   for (unsigned idx = 0; idx < num_tensors; idx++) {
      struct pipe_resource *pr = *util_dynarray_element(&subgraph->tensors, struct pipe_resource *, idx);
      if (!pr) continue;
      struct rkt_resource *r = rkt_resource(pr);
      if (!r) continue;
      bool seen = false;
      for (unsigned i = 0; i < n_scr; i++) if (scr_bos[i].rsc == r) seen = true;
      if (!seen) {
         scr_bos[n_scr].rsc = r;
         scr_bos[n_scr].orig_phys = r->phys_addr;
         scr_bos[n_scr].arena_off = scratch_offset + scr_cursor;
         scr_bos[n_scr].size = r->base.width0;
         scr_cursor += ALIGN_UP(r->base.width0, 64u);
         n_scr++;
      }
   }
   uint32_t internal_size = ALIGN_UP(scr_cursor, 64u);

   /* 3. Temporarily patch all BO phys_addr to Arena-relative offsets */
   for (unsigned i = 0; i < n_misc; i++) misc_bos[i].rsc->phys_addr = misc_bos[i].arena_off;
   for (unsigned i = 0; i < n_wt; i++)   wt_bos[i].rsc->phys_addr   = wt_bos[i].arena_off;
   for (unsigned i = 0; i < n_scr; i++)  scr_bos[i].rsc->phys_addr  = scr_bos[i].arena_off;

   /* Record I/O scratch offsets & byte sizes */
   for (unsigned k = 0; k < io_count; k++) {
      unsigned idx = io_list[k].tensor_idx;
      if (!*util_dynarray_element(&subgraph->tensors, struct pipe_resource *, idx)) continue;
      uint32_t abs_off = rkt_get_tensor_addr(subgraph, idx);
      io_list[k].scratch_off = abs_off - scratch_offset;
      const struct pipe_tensor *pt = io_list[k].pt;
      if (io_list[k].is_tight_rgb) {
         io_list[k].byte_size = pt->dims[1] * pt->dims[2] * 3u;
      } else {
         unsigned c1 = DIV_ROUND_UP(pt->dims[3], FEATURE_ATOMIC_SIZE);
         io_list[k].byte_size = c1 * pt->dims[1] * pt->dims[2] * FEATURE_ATOMIC_SIZE;
      }
   }

   /* 4. Re-emit all regcmds directly with Arena-relative addresses + build tasks[] */
   uint8_t *regcmd_buf = (uint8_t *)calloc(1, regcmd_size);
   uint32_t task_size = ALIGN_UP(total_tasks * (uint32_t)sizeof(struct rknn_task_desc), 64u);
   struct rknn_task_desc *tasks_buf = (struct rknn_task_desc *)calloc(1, task_size);

   g = 0;
   unsigned op_i = 0;
   util_dynarray_foreach (&subgraph->operations, struct rkt_operation, op) {
      unsigned n_t = util_dynarray_num_elements(&op->tasks, struct split_task);
      for (unsigned t = 0; t < n_t; t++) {
         struct util_dynarray regs = {0};
         util_dynarray_init(&regs, NULL);
         rkt_fill_regcmd(subgraph, op, &regs, t);

         unsigned raw_u64 = util_dynarray_num_elements(&regs, uint64_t);
         unsigned packed = task_packed[g];
         uint64_t *task_dst = (uint64_t *)(regcmd_buf + task_offs[g]);
         memcpy(task_dst, util_dynarray_begin(&regs), raw_u64 * sizeof(uint64_t));

         uint32_t next_addr = (g + 1 < total_tasks) ? task_offs[g + 1] : 0u;
         uint32_t next_amt  = (g + 1 < total_tasks) ? (task_packed[g + 1] / 2u - 1u) : 0u;
         uint32_t en_mask = (op->op_kind == RKT_OP_MAXPOOL) ? 0x60u :
                            ((op->op_kind == RKT_OP_CONCAT || op->op_kind == RKT_OP_RESIZE || op->op_kind == RKT_OP_LUT_INIT || (op->op_kind == RKT_OP_ADD || op->op_kind == RKT_OP_FP16_TO_I8)) ? 0x18u : 0x1du);
         uint32_t imask = (op->op_kind == RKT_OP_MAXPOOL) ? 0xC00u : 0x300u;

         for (unsigned e = 0; e < raw_u64; e++) {
            uint16_t etgt = (uint16_t)((task_dst[e] >> 48) & 0xffff);
            uint16_t ereg = (uint16_t)(task_dst[e] & 0xffff);
            bool is_open = (etgt == 0x81 && ereg == 0x08) ||
                           ereg == 0x1008 || ereg == 0x3008 ||
                           ereg == 0x4008 || ereg == 0x5008;
            if (!is_open) continue;
            if (e + 3 < packed) {
               task_dst[e + 0] = ((uint64_t)0x0101 << 48) | ((uint64_t)next_addr << 16) | 0x0010;
               task_dst[e + 1] = ((uint64_t)0x0101 << 48) | ((uint64_t)next_amt << 16) | 0x0014;
               task_dst[e + 2] = ((uint64_t)0x0041 << 48);
               task_dst[e + 3] = ((uint64_t)0x0081 << 48) | ((uint64_t)en_mask << 16) | 0x0008;
            }
            break;
         }

         tasks_buf[g].flags = 0;
         tasks_buf[g].op_idx = op_i + 1;
         tasks_buf[g].enable_mask = en_mask;
         tasks_buf[g].int_mask = imask;
         tasks_buf[g].int_clear = 0x1FFFFu;
         tasks_buf[g].int_status = 0;
         tasks_buf[g].regcfg_amount = (packed > 4u) ? (packed - 4u) : packed;
         tasks_buf[g].regcfg_offset = 0;
         tasks_buf[g].regcmd_addr = task_offs[g];

         util_dynarray_fini(&regs);
         g++;
      }
      op_i++;
   }

   /* 5. Copy misc (biases) and weights contents into contiguous buffers */
   uint8_t *misc_buf = (uint8_t *)calloc(1, misc_size ? misc_size : 64);
   for (unsigned i = 0; i < n_misc; i++) {
      struct pipe_transfer *tr = NULL;
      uint8_t *src = (uint8_t *)pipe_buffer_map(pcontext, &misc_bos[i].rsc->base, PIPE_MAP_READ, &tr);
      memcpy(misc_buf + (misc_bos[i].arena_off - regcmd_size), src, misc_bos[i].size);
      pipe_buffer_unmap(pcontext, tr);
   }

   uint8_t *wt_buf = (uint8_t *)calloc(1, weight_size ? weight_size : 64);
   for (unsigned i = 0; i < n_wt; i++) {
      struct pipe_transfer *tr = NULL;
      uint8_t *src = (uint8_t *)pipe_buffer_map(pcontext, &wt_bos[i].rsc->base, PIPE_MAP_READ, &tr);
      memcpy(wt_buf + (wt_bos[i].arena_off - regcmd_size - misc_size), src, wt_bos[i].size);
      pipe_buffer_unmap(pcontext, tr);
   }

   /* 6. Restore original BO phys_addr immediately */
   for (unsigned i = 0; i < n_misc; i++) misc_bos[i].rsc->phys_addr = misc_bos[i].orig_phys;
   for (unsigned i = 0; i < n_wt; i++)   wt_bos[i].rsc->phys_addr   = wt_bos[i].orig_phys;
   for (unsigned i = 0; i < n_scr; i++)  scr_bos[i].rsc->phys_addr  = scr_bos[i].orig_phys;

   /* 7. Build config FlatBuffer matching rknnmrt/src/lib.rs schema */
   struct fb_builder fb;
   fb_init(&fb, 65536);

   bool fp16_io = getenv("ROCKET_FP16_IO") != NULL;
   uint32_t tensor_refs[32];
   for (unsigned k = 0; k < io_count; k++) {
      const struct pipe_tensor *pt = io_list[k].pt;
      char tname[64];
      if (fp16_io) {
         if (io_list[k].is_input)
            snprintf(tname, sizeof(tname), "%s", getenv("ROCKET_IN_NAME") ? getenv("ROCKET_IN_NAME") : "x");
         else
            snprintf(tname, sizeof(tname), "%s", getenv("ROCKET_OUT_NAME") ? getenv("ROCKET_OUT_NAME") : "linear_1");
      } else {
         if (io_list[k].is_input)
            snprintf(tname, sizeof(tname), "images");
         else
            snprintf(tname, sizeof(tname), "output%u", (unsigned)(k - n_in));
      }

      uint32_t s_name = fb_string(&fb, tname);
      uint32_t v_phys, v_log, v_sc, v_zp;
      uint8_t fmt, dtype;
      uint32_t byte_size = io_list[k].byte_size;

      if (fp16_io) {
         dtype = 10u; /* Float16 */
         v_sc = fb_f32_vec(&fb, NULL, 0);
         v_zp = fb_i32_vec(&fb, NULL, 0);
         if (io_list[k].is_input) {
            uint32_t phys_shape[5] = { 1u, 1u, pt->dims[1], pt->dims[2], pt->dims[3] };
            uint32_t log_shape[4]  = { 1u, pt->dims[3], pt->dims[1], pt->dims[2] };
            v_phys = fb_u32_vec(&fb, phys_shape, 5);
            v_log  = fb_u32_vec(&fb, log_shape, 4);
            fmt = 64u; /* Nc1hwc2 */
            byte_size = pt->dims[1] * pt->dims[2] * pt->dims[3] * 2u;
         } else {
            uint32_t phys_shape[2] = { 1u, pt->dims[3] };
            uint32_t log_shape[2]  = { 1u, pt->dims[3] };
            v_phys = fb_u32_vec(&fb, phys_shape, 2);
            v_log  = fb_u32_vec(&fb, log_shape, 2);
            fmt = 0u; /* Undefined */
            byte_size = ALIGN_UP(pt->dims[3] * 2u, 64u);
         }
      } else {
         uint32_t phys_shape[5];
         uint32_t log_shape[4] = { 1u, pt->dims[3], pt->dims[1], pt->dims[2] };
         if (io_list[k].is_tight_rgb) {
            phys_shape[0] = 1u; phys_shape[1] = 1u;
            phys_shape[2] = pt->dims[1]; phys_shape[3] = pt->dims[2]; phys_shape[4] = 3u;
            fmt = 1u; /* Nhwc */
         } else {
            phys_shape[0] = 1u; phys_shape[1] = DIV_ROUND_UP(pt->dims[3], FEATURE_ATOMIC_SIZE);
            phys_shape[2] = pt->dims[1]; phys_shape[3] = pt->dims[2]; phys_shape[4] = FEATURE_ATOMIC_SIZE;
            fmt = 64u; /* Nc1hwc2 */
         }
         dtype = pt->is_signed ? 3u : 2u; /* Int8=3, Uint8=2 */
         v_phys = fb_u32_vec(&fb, phys_shape, 5);
         v_log  = fb_u32_vec(&fb, log_shape, 4);
         float sc = pt->scale;
         int32_t zp = pt->zero_point;
         v_sc = fb_f32_vec(&fb, &sc, 1);
         v_zp = fb_i32_vec(&fb, &zp, 1);
      }

      struct fb_field tf[] = {
         { 0, 1, dtype },
         { 1, 1, fmt },
         { 2, 1, io_list[k].is_input ? 1u : 2u }, /* Input=1, Output=2 */
         { 3, 3, v_phys },
         { 4, 3, v_log },
         { 5, 3, s_name },
         { 6, 3, v_sc },
         { 7, 3, v_zp },
         { 8, 2, byte_size },
         { 9, 2, io_list[k].scratch_off },
         { 12, 2, 1u },
      };
      tensor_refs[k] = fb_table(&fb, tf, sizeof(tf)/sizeof(tf[0]), 12);
   }

   /* Single fused operator covering all tasks */
   uint32_t s_optype = fb_string(&fb, "RocketGraph");
   uint32_t s_opname = fb_string(&fb, "subgraph_0");
   uint32_t v_op_in  = fb_u32_vec(&fb, in_io_indices, n_in);
   uint32_t v_op_out = fb_u32_vec(&fb, out_io_indices, n_out);
   uint32_t tc_val   = total_tasks;
   uint32_t tf_val   = 0u;
   uint32_t v_tc     = fb_u32_vec(&fb, &tc_val, 1);
   uint32_t v_tf     = fb_u32_vec(&fb, &tf_val, 1);
   struct fb_field opf[] = {
      { 1, 3, s_optype },
      { 2, 3, s_opname },
      { 3, 1, 0u },
      { 4, 3, v_op_in },
      { 5, 3, v_op_out },
      { 9, 3, v_tc },
      { 10, 3, v_tf },
   };
   uint32_t op_ref = fb_table(&fb, opf, sizeof(opf)/sizeof(opf[0]), 10);

   uint32_t v_tensors = fb_ref_vec(&fb, tensor_refs, io_count);
   uint32_t v_ops     = fb_ref_vec(&fb, &op_ref, 1);
   uint32_t v_sg_in   = fb_u32_vec(&fb, in_io_indices, n_in);
   uint32_t v_sg_out  = fb_u32_vec(&fb, out_io_indices, n_out);
   struct fb_field sgf[] = {
      { 0, 3, v_tensors },
      { 1, 3, v_ops },
      { 2, 3, v_sg_in },
      { 3, 3, v_sg_out },
   };
   uint32_t sg_ref = fb_table(&fb, sgf, sizeof(sgf)/sizeof(sgf[0]), 3);

   uint32_t s_target = fb_string(&fb, "rv1126b");
   uint32_t s_comp   = fb_string(&fb, "mesa-rocket-teflon");
   uint32_t s_plat   = fb_string(&fb, "rv1126b");
   uint32_t s_src    = fb_string(&fb, "tflite");
   uint32_t v_sgs    = fb_ref_vec(&fb, &sg_ref, 1);
   struct fb_field rf[] = {
      { 0, 2, 1u },
      { 1, 3, s_target },
      { 2, 3, v_sgs },
      { 5, 3, s_comp },
      { 6, 3, s_plat },
      { 7, 3, s_src },
   };
   uint32_t root_ref = fb_table(&fb, rf, sizeof(rf)/sizeof(rf[0]), 7);
   fb_finish(&fb, root_ref, "RKNN");

   uint32_t config_size = (uint32_t)(fb.cap - fb.head);

   /* 8. Write 128-byte header + sections to out_path */
   uint8_t header[128];
   memset(header, 0, sizeof(header));
   memcpy(header, "RKNN\0\0\0\0", 8);
   uint64_t version = 0x1004ULL;
   uint64_t declared_size = 64ULL + task_size + regcmd_size + misc_size + weight_size + config_size;
   memcpy(header + 8, &version, 8);
   memcpy(header + 16, &declared_size, 8);

   uint32_t mh[7] = {
      config_size, task_size, total_tasks, regcmd_size,
      internal_size, weight_size, misc_size
   };
   memcpy(header + 64, mh, sizeof(mh));

   FILE *fp = fopen(out_path, "wb");
   if (fp) {
      fwrite(header, 1, sizeof(header), fp);
      fwrite(tasks_buf, 1, task_size, fp);
      fwrite(regcmd_buf, 1, regcmd_size, fp);
      fwrite(misc_buf, 1, misc_size, fp);
      fwrite(wt_buf, 1, weight_size, fp);
      fwrite(fb.buf + fb.head, 1, config_size, fp);
      fclose(fp);
      fprintf(stderr,
              "[rocket-rknn] Exported %s: tasks=%u regcmd=%uB misc=%uB weights=%uB scratch=%uB config=%uB (total=%lluB)\n",
              out_path, total_tasks, regcmd_size, misc_size, weight_size, internal_size, config_size,
              (unsigned long long)(64ULL + declared_size));
   } else {
      fprintf(stderr, "[rocket-rknn] ERROR: failed to open %s for writing\n", out_path);
   }

   fb_fini(&fb);
   free(tasks_buf);
   free(regcmd_buf);
   free(misc_buf);
   free(wt_buf);
   free(task_packed);
   free(task_offs);
   free(misc_bos);
   free(wt_bos);
   free(scr_bos);
   free(is_produced);
   free(is_consumed);
   free(pt_by_idx);
}
