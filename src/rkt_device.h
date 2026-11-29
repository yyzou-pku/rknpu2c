/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * Copyright (c) 2026 Jiaxing Hu <gahing@gahingwoo.com>
 * SPDX-License-Identifier: MIT
 */

#include "rkt_base.h"

#ifndef RKT_SCREEN_H
#define RKT_SCREEN_H

enum rkt_dbg {
   ROCKET_DBG_MSGS = BITFIELD_BIT(0),
   ROCKET_DBG_DUMP_BOS = BITFIELD_BIT(1),
   ROCKET_DBG_ZERO = BITFIELD_BIT(2),
};

extern int rocket_debug;

#define DBG_ENABLED(flag) unlikely(rocket_debug &(flag))

#define DBG(fmt, ...)                                 \
   do {                                               \
      if (DBG_ENABLED(ROCKET_DBG_MSGS))               \
         mesa_logd("%s:%d: " fmt, __func__, __LINE__, \
                   ##__VA_ARGS__);                    \
   } while (0)

/*
 * The rocket driver supports two NVDLA-derived NPUs with different register
 * maps and CBUF geometry. The SoC is detected at screen creation; all
 * SoC-specific behaviour (register encoders, CBUF banking, the row-window split)
 * branches on screen->soc so a single binary works on both.
 */
enum rkt_soc {
   RKT_SOC_RK3588 = 0,   /* original mainline target */
   RKT_SOC_RK3576,
   RKT_SOC_RV1126B,
};

static inline bool
rkt_soc_is_f2_family(enum rkt_soc soc)
{
   return soc == RKT_SOC_RK3576 || soc == RKT_SOC_RV1126B;
}

struct rkt_screen {
   struct pipe_screen pscreen;

   int fd;

   enum rkt_soc soc;
   /* CBUF (convolution buffer) geometry, selected per SoC. */
   unsigned cbuf_banks;
   unsigned cbuf_entries_per_bank;
   unsigned cbuf_bank_size;
};

static inline struct rkt_screen *
rkt_screen(struct pipe_screen *p)
{
   return (struct rkt_screen *)p;
}

struct rkt_context {
   struct pipe_context base;
};

static inline struct rkt_context *
rkt_context(struct pipe_context *pctx)
{
   return (struct rkt_context *)pctx;
}

struct rkt_resource {
   struct pipe_resource base;

   uint32_t handle;
   uint64_t phys_addr;
   uint64_t obj_addr;
   uint64_t fake_offset;
   uint64_t bo_size;
};

static inline struct rkt_resource *
rkt_resource(struct pipe_resource *p)
{
   return (struct rkt_resource *)p;
}


#endif /* RKT_SCREEN_H */
