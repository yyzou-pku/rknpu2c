/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef _RKNPU_PROFILER_H
#define _RKNPU_PROFILER_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define RKNPU_PROFILER_DEV "/dev/rknpu-profiler"

struct rknpu_profiler_start {
	__s32 dmabuf_fd;   /* dma-buf fd (e.g. from /dev/dma_heap/system-uncached) */
	__u32 offset;      /* 4-byte-aligned byte offset inside dma-buf for 32-bit timer slot */
	__u32 timer_hz;    /* out: hardware timer frequency in Hz (24000000 on RV1126B) */
	__u32 flags;       /* reserved, must be 0 */
};

#define RKNPU_PROFILER_IOC_START _IOWR('T', 0x01, struct rknpu_profiler_start)
#define RKNPU_PROFILER_IOC_STOP  _IO('T', 0x02)

#endif /* _RKNPU_PROFILER_H */
