// SPDX-License-Identifier: GPL-2.0-only
#ifndef RV1126B_TIMER_H
#define RV1126B_TIMER_H

#include <linux/delay.h>
#include <linux/io.h>

/* RV1126B TRM part 1, sections 14.4 and 14.5. Channel 0 is Linux's clockevent. */
#define RV1126B_TIMER_BASE(ch)	(0x20c00000ULL + (ch) * 0x10000ULL)
#define TIMER_REG_SIZE		0x28
#define TIMER_LOAD_COUNT0	0x00
#define TIMER_LOAD_COUNT1	0x04
#define TIMER_CURRENT_VALUE0	0x08
#define TIMER_CTRL_REG		0x10
#define TIMER_INT_STATUS	0x18
#define TIMER_INIT_COUNT0	0x20
#define TIMER_INIT_COUNT1	0x24
#define TIMER_ENABLE		BIT(0)
#define TIMER_COUNT_DOWN	BIT(3)

static inline void rv1126b_timer_start(void __iomem *base)
{
	writel(0, base + TIMER_CTRL_REG);
	writel_relaxed(1, base + TIMER_INT_STATUS);
	writel_relaxed(TIMER_COUNT_DOWN, base + TIMER_CTRL_REG);
	writel_relaxed(0, base + TIMER_INIT_COUNT1);
	writel_relaxed(U32_MAX, base + TIMER_INIT_COUNT0);
	writel_relaxed(0, base + TIMER_LOAD_COUNT1);
	writel_relaxed(U32_MAX, base + TIMER_LOAD_COUNT0);
	writel(TIMER_COUNT_DOWN | TIMER_ENABLE, base + TIMER_CTRL_REG);
	/* CURR can still show the previous run until the timer clock samples CTRL. */
	readl(base + TIMER_CTRL_REG);
	udelay(1);
}

static inline void rv1126b_timer_stop(void __iomem *base)
{
	writel(0, base + TIMER_CTRL_REG);
	writel(1, base + TIMER_INT_STATUS);
}

#endif
