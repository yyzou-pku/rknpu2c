/*
 * Copyright (c) 2024 Tomeu Vizoso <tomeu@tomeuvizoso.net>
 * SPDX-License-Identifier: MIT
 */

#ifndef RKT_COEFS_H
#define RKT_COEFS_H

#include <stdlib.h>

#include "rkt_ml.h"

struct pipe_resource *
rkt_fill_weights(struct rkt_ml_subgraph *subgraph,
                 const struct pipe_ml_operation *poperation);

struct pipe_resource *
rkt_fill_biases(struct rkt_ml_subgraph *subgraph,
                const struct pipe_ml_operation *poperation,
                unsigned *truncate_bits);

/*
 * Bytes of the per-channel coefficient table that sits at the start of the
 * 0x5020 surface, before the fp16 weight scale table.
 *
 * Decoded from the vendor runtime capture of sv_rgu and sv_dwu, which differ
 * only in `groups`. Both surfaces are [table][oc x fp16 weight scale] with
 * 0x5024 pointing just past the fp16 entries, and the address registers give
 * the sizes directly: the regular conv's 0x5024 is 320 bytes past its 0x5020
 * and the depthwise one's is 448, with 32 output channels either way. Minus
 * the 64 bytes of fp16 that leaves 256 and 384, that is four 64 byte records
 * and eight 48 byte ones.
 *
 * Eight records for 32 channels is twice what a record per eight channels
 * would give, and this geometry CANNOT tell the doubling apart from a padding
 * of the channel count up to 64: both give eight. The doubling is what is
 * written here because it is the same doubling this driver already applies to
 * the depthwise channel atomic in rkt_fill_weights. A depthwise capture at
 * some other channel count would settle it; ROCKET_DW_RECS overrides the
 * record count so the alternative can be tested from the board without a
 * rebuild.
 */
static inline unsigned
rkt_coef_table_bytes(bool depthwise, unsigned output_channels)
{
   unsigned groups = DIV_ROUND_UP(output_channels, 8);

   if (!depthwise)
      return groups * 64;

   const char *recs = getenv("ROCKET_DW_RECS");
   if (recs)
      groups = (unsigned)strtoul(recs, NULL, 0) / 2;

   return groups * 2 * 48;
}

/*
 * Bytes the fp16 per-channel scale table occupies, which is what separates the
 * record table from the second operand the DPU_RDMA is pointed at.
 *
 * One entry per output channel, PADDED TO A WHOLE GROUP OF EIGHT. The padding
 * is the point: the record table in front is always a multiple of 64 bytes, so
 * an unpadded table puts the second operand at a 16 byte boundary only when the
 * channel count happens to be a multiple of 8, and at an odd address when it is
 * odd.
 *
 * Board, round 136 and again in 137, with 64 input channels at 56 wide: 40 and
 * 64 output channels compute and 33, 34, 36, 41 and 47 are EMPTY convolutions,
 * every channel at the output zero point. Those are exactly the counts whose
 * unpadded table leaves the operand unaligned. MobileNet's last operator has
 * 1001 output channels, and its output is empty too.
 *
 * ROCKET_SCALE_NOPAD restores the unpadded form, which is the control.
 */
static inline unsigned
rkt_scale_table_bytes(unsigned output_channels)
{
   if (getenv("ROCKET_SCALE_NOPAD"))
      return output_channels * 2;

   return ALIGN(output_channels, 8) * 2;
}

#endif /* RKT_COEFS_H */