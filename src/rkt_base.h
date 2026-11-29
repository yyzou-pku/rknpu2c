#ifndef RKT_BASE_H
#define RKT_BASE_H

#include <assert.h>
#include <errno.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ---- Basic math / bit helpers ---- */
#define MIN2(a, b) ((a) < (b) ? (a) : (b))
#define MAX2(a, b) ((a) > (b) ? (a) : (b))
#define MIN3(a, b, c) MIN2(MIN2(a, b), c)
#define MAX3(a, b, c) MAX2(MAX2(a, b), c)
#define CLAMP(x, lo, hi) ((x) < (lo) ? (lo) : ((x) > (hi) ? (hi) : (x)))
#define ARRAY_SIZE(x) (sizeof(x) / sizeof((x)[0]))
#define DIV_ROUND_UP(a, b) (((a) + (b) - 1) / (b))
#define ALIGN(v, a) (((v) + (a) - 1) & ~((a) - 1))
#define ALIGN_POT(v, a) ALIGN(v, a)
#define BITFIELD_BIT(b) (1u << (b))
#define likely(x) __builtin_expect(!!(x), 1)
#define unlikely(x) __builtin_expect(!!(x), 0)
#define UNREACHABLE(msg) do { assert(!(msg)); __builtin_unreachable(); } while (0)
#define util_logbase2(n) ((n) ? (31u - (unsigned)__builtin_clz((unsigned)(n))) : 0u)
#define util_logbase2_ceil(n) ((n) <= 1 ? 0u : (32u - (unsigned)__builtin_clz((unsigned)((n) - 1))))
#define util_next_power_of_two(n) ((n) <= 1 ? 1u : (1u << util_logbase2_ceil(n)))

static inline uintptr_t align(uintptr_t v, uintptr_t a) { return (v + a - 1) & ~(a - 1); }
static inline uint32_t fui(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

#define mesa_logd(fmt, ...) fprintf(stderr, "[rocket] " fmt "\n", ##__VA_ARGS__)
#define mesa_loge(fmt, ...) fprintf(stderr, "[rocket ERROR] " fmt "\n", ##__VA_ARGS__)

#define ralloc(ctx, T) ((T *)malloc(sizeof(T)))
#define rzalloc(ctx, T) ((T *)calloc(1, sizeof(T)))
#define ralloc_array(ctx, T, n) ((T *)malloc(sizeof(T) * (n)))
#define rzalloc_array(ctx, T, n) ((T *)calloc((n), sizeof(T)))
static inline void ralloc_free(void *ptr) { free(ptr); }

/* ---- IEEE-754 FP16 (round-to-nearest-even) ---- */
static inline uint16_t _mesa_float_to_half(float val) {
   uint32_t u;
   memcpy(&u, &val, 4);
   uint32_t sign = (u >> 16) & 0x8000u;
   int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
   uint32_t mant = u & 0x007fffffu;
   if (exp <= 0) {
      if (exp < -10) return (uint16_t)sign;
      mant |= 0x00800000u;
      unsigned shift = (unsigned)(14 - exp);
      uint32_t lsb = (mant >> shift) & 1u;
      uint32_t round_bias = (1u << (shift - 1)) - 1u + lsb;
      return (uint16_t)(sign | ((mant + round_bias) >> shift));
   } else if (exp == 0xff - 127 + 15) {
      if (mant == 0) return (uint16_t)(sign | 0x7c00u);
      return (uint16_t)(sign | 0x7c00u | (mant >> 13) | 1u);
   } else if (exp >= 31) {
      return (uint16_t)(sign | 0x7c00u);
   }
   uint32_t lsb = (mant >> 13) & 1u;
   mant += 0x00000fffu + lsb;
   if (mant & 0x00800000u) { mant = 0; exp++; if (exp >= 31) return (uint16_t)(sign | 0x7c00u); }
   return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static inline float _mesa_half_to_float(uint16_t h) {
   uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
   uint32_t exp = (h >> 10) & 0x1fu;
   uint32_t mant = h & 0x03ffu;
   uint32_t u;
   if (exp == 0) {
      if (mant == 0) u = sign;
      else {
         exp = 1;
         while (!(mant & 0x0400u)) { mant <<= 1; exp--; }
         mant &= 0x03ffu;
         u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
      }
   } else if (exp == 31) {
      u = sign | 0x7f800000u | (mant << 13);
   } else {
      u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
   }
   float f;
   memcpy(&f, &u, 4);
   return f;
}

/* ---- Dynamic array ---- */
struct util_dynarray {
   void *mem_ctx;
   void *data;
   unsigned size;
   unsigned capacity;
};

static inline void util_dynarray_init(struct util_dynarray *buf, void *mem_ctx) {
   buf->mem_ctx = mem_ctx; buf->data = NULL; buf->size = 0; buf->capacity = 0;
}
static inline void util_dynarray_fini(struct util_dynarray *buf) {
   free(buf->data); buf->data = NULL; buf->size = 0; buf->capacity = 0;
}
static inline void util_dynarray_clear(struct util_dynarray *buf) { buf->size = 0; }
static inline void *util_dynarray_ensure_cap(struct util_dynarray *buf, unsigned newcap) {
   if (newcap > buf->capacity) {
      unsigned cap = buf->capacity ? buf->capacity * 2 : 64;
      while (cap < newcap) cap *= 2;
      void *nd = realloc(buf->data, cap);
      if (!nd) return NULL;
      buf->data = nd; buf->capacity = cap;
   }
   return (char *)buf->data + buf->size;
}
static inline void *util_dynarray_grow_bytes(struct util_dynarray *buf, unsigned ngrow, size_t eltsize) {
   unsigned grow = ngrow * (unsigned)eltsize;
   if (!util_dynarray_ensure_cap(buf, buf->size + grow)) return NULL;
   void *p = (char *)buf->data + buf->size;
   buf->size += grow;
   return p;
}
static inline void *util_dynarray_resize_bytes(struct util_dynarray *buf, unsigned nelts, size_t eltsize) {
   unsigned newsize = nelts * (unsigned)eltsize;
   if (newsize > buf->capacity && !util_dynarray_ensure_cap(buf, newsize)) return NULL;
   buf->size = newsize;
   return buf->data;
}
#define util_dynarray_grow(buf, type, ngrow) ((type *)util_dynarray_grow_bytes((buf), (ngrow), sizeof(type)))
#define util_dynarray_resize(buf, type, nelts) util_dynarray_resize_bytes((buf), (nelts), sizeof(type))
#define util_dynarray_append(buf, type, v) do { type *__p = util_dynarray_grow((buf), type, 1); *__p = (v); } while (0)
#define util_dynarray_begin(buf) ((buf)->data)
#define util_dynarray_end(buf) ((void *)((char *)(buf)->data + (buf)->size))
#define util_dynarray_num_elements(buf, type) ((buf)->size / sizeof(type))
#define util_dynarray_element(buf, type, idx) ((type *)(buf)->data + (idx))
#define util_dynarray_top_ptr(buf, type) ((type *)((char *)(buf)->data + (buf)->size - sizeof(type)))
#define util_dynarray_top(buf, type) (*util_dynarray_top_ptr(buf, type))
#define util_dynarray_pop_ptr(buf, type) ((buf)->size -= sizeof(type), (type *)((char *)(buf)->data + (buf)->size))
#define util_dynarray_foreach(buf, type, elem) \
   for (type *elem = (type *)(buf)->data; elem < (type *)((char *)(buf)->data + (buf)->size); elem++)
#define util_dynarray_foreach_reverse(buf, type, elem) \
   for (type *elem = (buf)->size ? (type *)((char *)(buf)->data + (buf)->size - sizeof(type)) : NULL; elem && elem >= (type *)(buf)->data; elem--)

/* ---- Graph IR & in-memory buffer types ---- */
#define PIPE_USAGE_DEFAULT 0
#define PIPE_MAP_READ  (1u << 0)
#define PIPE_MAP_WRITE (1u << 1)
#define PIPE_MAP_READ_WRITE (PIPE_MAP_READ | PIPE_MAP_WRITE)

struct pipe_screen { int dummy; };
struct pipe_context { struct pipe_screen *screen; };
struct pipe_ml_subgraph { struct pipe_context *context; };
struct pipe_resource { struct pipe_screen *screen; unsigned width0; unsigned refcount; uint8_t *data; };
struct pipe_transfer { struct pipe_resource *resource; };

struct pipe_tensor {
   struct pipe_resource *resource;
   unsigned index;
   unsigned dims[4];
   float scale;
   float *scales;
   int zero_point;
   int *zero_points;
   bool is_signed;
};

enum pipe_ml_operation_type {
   PIPE_ML_OPERATION_TYPE_ADD,
   PIPE_ML_OPERATION_TYPE_CONVOLUTION,
   PIPE_ML_OPERATION_TYPE_POOLING,
   PIPE_ML_OPERATION_TYPE_CONCATENATION,
   PIPE_ML_OPERATION_TYPE_SPLIT,
   PIPE_ML_OPERATION_TYPE_PAD,
   PIPE_ML_OPERATION_TYPE_FULLY_CONNECTED,
   PIPE_ML_OPERATION_TYPE_RESHAPE,
   PIPE_ML_OPERATION_TYPE_RELU,
   PIPE_ML_OPERATION_TYPE_ABSOLUTE,
   PIPE_ML_OPERATION_TYPE_LOGISTIC,
   PIPE_ML_OPERATION_TYPE_SUBTRACT,
   PIPE_ML_OPERATION_TYPE_TRANSPOSE,
   PIPE_ML_OPERATION_TYPE_STRIDED_SLICE,
   PIPE_ML_OPERATION_TYPE_RESIZE,
   PIPE_ML_OPERATION_TYPE_MUL,
};

enum pipe_ml_pooling_type { PIPE_ML_POOLING_TYPE_AVG, PIPE_ML_POOLING_TYPE_MAX };

struct pipe_ml_operation {
   enum pipe_ml_operation_type type;
   struct pipe_tensor **input_tensors;
   unsigned input_count;
   struct pipe_tensor **output_tensors;
   unsigned output_count;
   union {
      struct {
         struct pipe_tensor *weight_tensor, *bias_tensor;
         unsigned stride_x, stride_y;
         bool padding_same, pointwise, depthwise, relu;
         unsigned dilation_width_factor, dilation_height_factor;
      } conv;
      struct {
         enum pipe_ml_pooling_type type;
         unsigned stride_x, stride_y, filter_width, filter_height;
         bool padding_same;
      } pooling;
      struct { unsigned before_x, after_x, before_y, after_y, before_z, after_z; } pad;
      struct { struct pipe_tensor *weight_tensor, *bias_tensor; bool relu; } fcon;
      struct { int axis; } conc;
   };
};

extern struct pipe_resource *rkt_offline_buf_create(struct pipe_screen *s, unsigned size);
extern void rkt_offline_buf_unref(struct pipe_resource **ptr);

static inline struct pipe_resource *pipe_buffer_create(struct pipe_screen *s, unsigned b, unsigned u, unsigned sz) {
   (void)b; (void)u; return rkt_offline_buf_create(s, sz);
}
static inline struct pipe_resource *pipe_buffer_create_with_data(struct pipe_context *c, unsigned b, unsigned u, unsigned sz, const void *d) {
   struct pipe_resource *r = pipe_buffer_create(c->screen, b, u, sz);
   if (r && d && sz) memcpy(r->data, d, sz);
   return r;
}
static inline unsigned pipe_buffer_size(const struct pipe_resource *r) { return r ? r->width0 : 0; }
static inline void *pipe_buffer_map(struct pipe_context *c, struct pipe_resource *r, unsigned u, struct pipe_transfer **out) {
   (void)c; (void)u; static struct pipe_transfer dummy; if (out) *out = &dummy; return r ? r->data : NULL;
}
static inline void pipe_buffer_unmap(struct pipe_context *c, struct pipe_transfer *t) { (void)c; (void)t; }
static inline void pipe_resource_reference(struct pipe_resource **dst, struct pipe_resource *src) {
   if (src) src->refcount++;
   if (*dst) rkt_offline_buf_unref(dst);
   *dst = src;
}
#endif /* RKT_BASE_H */
