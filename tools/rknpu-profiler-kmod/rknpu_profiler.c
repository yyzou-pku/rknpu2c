// SPDX-License-Identifier: GPL-2.0-only
/*
 * RV1126B zero-CPU hardware timer -> DDR cyclic DMA feeder (/dev/rknpu-profiler).
 *
 * Uses the unused 24 MHz hardware timer1 (0x20c10000) as a free-running 32-bit
 * down-counter and a cyclic rk-dma (20b80000.dma-controller) LLI descriptor to
 * continuously mirror TIMER1_CUR0 (0x20c10008, 4 bytes atomic) into a userspace-
 * provided uncached dma-buf slot so NPU RegCmd DDR markers can capture sub-us
 * hardware timestamps with 0% CPU polling.
 */
#include <linux/clk.h>
#include <linux/delay.h>
#include <linux/dma-buf.h>
#include <linux/dma-mapping.h>
#include <linux/dmaengine.h>
#include <linux/io.h>
#include <linux/ioport.h>
#include <linux/miscdevice.h>
#include <linux/module.h>
#include <linux/mutex.h>
#include <linux/of.h>
#include <linux/scatterlist.h>
#include <linux/uaccess.h>
#include <dt-bindings/clock/rockchip,rv1126b-cru.h>
#include "virt-dma.h"
#include "rknpu_profiler.h"
#include "rv1126b_timer.h"

#define RV1126B_TIMER1_BASE	RV1126B_TIMER_BASE(1)
static_assert(RV1126B_TIMER1_BASE + TIMER_CURRENT_VALUE0 == 0x20c10008ULL);

/* Must match drivers/dma/rockchip-dma.c in LeafKVM Linux 6.1.141 */
#define TRF_CTL0_LLI_LAST	BIT(1)
#define TRF_CTL0_CNT_CLR	BIT(4)

struct rk_desc_hw {
	u32 trf_ctl0;
	u32 trf_ctl1;
	u32 sar;
	u32 dar;
	u32 block_ts;
	u32 llp_nxt;
	u16 sar_high;
	u16 dar_high;
	u16 llp_nxt_high;
	u16 lli_idx;
	u32 trf_cfg;
	u32 block_cs;
	u32 sar_reload;
	u32 dar_reload;
	u16 sar_reload_high;
	u16 dar_reload_high;
	u8  stride_ch_num;
	u8  stride_ch_size;
	u16 rsv0;
	u32 stride_inc;
	u32 rsv1;
} __aligned(32);

struct rk_dma_desc_sw {
	struct virt_dma_desc	vd;
	struct rk_desc_hw	*desc_hw;
	dma_addr_t		desc_hw_lli;
	size_t			desc_num;
	size_t			size;
	enum dma_transfer_direction dir;
};

struct rknpu_prof_session {
	struct dma_chan *chan;
	struct dma_buf *dmabuf;
	struct dma_buf_attachment *attach;
	struct sg_table *sgt;
	bool running;
};

static DEFINE_MUTEX(timer_lock);
static void __iomem *timer1_va;
static struct clk *pclk_timer;
static struct clk *clk_timer1;
static u32 timer1_hz;
static bool active_session;

/* The LLI layout below is private to the Rockchip DMA driver. */
static bool is_rk_dma(struct dma_chan *chan, void *param)
{
	return of_device_is_compatible(chan->device->dev->of_node, "rockchip,rv1126b-dma");
}

static int resolve_dmabuf_dma_addr(struct sg_table *sgt, u32 offset, dma_addr_t *out)
{
	struct scatterlist *sg;
	unsigned int i;
	u64 cur = 0;

	for_each_sgtable_dma_sg(sgt, sg, i) {
		u32 len = sg_dma_len(sg);
		if (offset >= cur && (u64)offset + 4 <= cur + len) {
			*out = sg_dma_address(sg) + (offset - cur);
			return 0;
		}
		cur += len;
	}
	return -EINVAL;
}

static void stop_session_locked(struct rknpu_prof_session *s)
{
	if (!s->running)
		return;
	dmaengine_terminate_sync(s->chan);
	rv1126b_timer_stop(timer1_va);
	dma_buf_unmap_attachment(s->attach, s->sgt, DMA_FROM_DEVICE);
	dma_buf_detach(s->dmabuf, s->attach);
	dma_buf_put(s->dmabuf);
	dma_release_channel(s->chan);
	s->chan = NULL;
	s->dmabuf = NULL;
	s->attach = NULL;
	s->sgt = NULL;
	s->running = false;
	active_session = false;
}

static long rknpu_prof_ioctl(struct file *filp, unsigned int cmd, unsigned long arg)
{
	struct rknpu_prof_session *s = filp->private_data;
	struct rknpu_profiler_start req;
	struct dma_async_tx_descriptor *tx;
	struct rk_dma_desc_sw *ds;
	dma_cap_mask_t mask;
	dma_addr_t dst_dma;
	dma_cookie_t cookie;
	int rc = 0;

	if (cmd == RKNPU_PROFILER_IOC_STOP) {
		mutex_lock(&timer_lock);
		stop_session_locked(s);
		mutex_unlock(&timer_lock);
		return 0;
	}
	if (cmd != RKNPU_PROFILER_IOC_START)
		return -ENOTTY;

	if (copy_from_user(&req, (void __user *)arg, sizeof(req)))
		return -EFAULT;
	if (req.flags || (req.offset & 3))
		return -EINVAL;

	mutex_lock(&timer_lock);
	if (s->running || active_session) {
		rc = -EBUSY;
		goto out_unlock;
	}

	dma_cap_zero(mask);
	dma_cap_set(DMA_MEMCPY, mask);
	s->chan = dma_request_channel(mask, is_rk_dma, NULL);
	if (!s->chan) {
		rc = -ENODEV;
		goto out_unlock;
	}

	s->dmabuf = dma_buf_get(req.dmabuf_fd);
	if (IS_ERR(s->dmabuf)) {
		rc = PTR_ERR(s->dmabuf);
		goto err_chan;
	}
	if ((u64)req.offset + 4 > s->dmabuf->size) {
		rc = -EINVAL;
		goto err_put;
	}
	s->attach = dma_buf_attach(s->dmabuf, s->chan->device->dev);
	if (IS_ERR(s->attach)) {
		rc = PTR_ERR(s->attach);
		goto err_put;
	}
	s->sgt = dma_buf_map_attachment(s->attach, DMA_FROM_DEVICE);
	if (IS_ERR(s->sgt)) {
		rc = PTR_ERR(s->sgt);
		goto err_detach;
	}
	rc = resolve_dmabuf_dma_addr(s->sgt, req.offset, &dst_dma);
	if (rc)
		goto err_unmap;

	/* Prepare a 4-byte MEM_TO_MEM copy from TIMER1_CUR0 -> DDR slot, then
	 * turn LLI[1] into a self-looping hardware cyclic descriptor (0 CPU, 0 IRQ). */
	tx = dmaengine_prep_dma_memcpy(s->chan, dst_dma,
				       (dma_addr_t)(RV1126B_TIMER1_BASE + TIMER_CURRENT_VALUE0),
				       4, 0);
	if (!tx) {
		rc = -EIO;
		goto err_unmap;
	}
	ds = container_of(tx, struct rk_dma_desc_sw, vd.tx);
	if (ds->desc_num < 2 || !ds->desc_hw) {
		rc = -EIO;
		goto err_unmap;
	}
	ds->desc_hw[1].trf_ctl0 &= ~TRF_CTL0_LLI_LAST;
	ds->desc_hw[1].trf_ctl0 |= TRF_CTL0_CNT_CLR;
	ds->desc_hw[1].llp_nxt = lower_32_bits(ds->desc_hw_lli + sizeof(struct rk_desc_hw));
	ds->desc_hw[1].llp_nxt_high = upper_32_bits(ds->desc_hw_lli + sizeof(struct rk_desc_hw));
	wmb();

	cookie = dmaengine_submit(tx);
	if (dma_submit_error(cookie)) {
		rc = -EIO;
		goto err_unmap;
	}
	rv1126b_timer_start(timer1_va);
	dma_async_issue_pending(s->chan);

	s->running = true;
	active_session = true;
	req.timer_hz = timer1_hz;
	if (copy_to_user((void __user *)arg, &req, sizeof(req))) {
		stop_session_locked(s);
		rc = -EFAULT;
		goto out_unlock;
	}
	pr_info("rknpu-profiler: started %s cyclic 24MHz timer1 -> dst_dma=0x%llx\n",
		dma_chan_name(s->chan), (u64)dst_dma);
	goto out_unlock;

err_unmap:
	dma_buf_unmap_attachment(s->attach, s->sgt, DMA_FROM_DEVICE);
err_detach:
	dma_buf_detach(s->dmabuf, s->attach);
err_put:
	dma_buf_put(s->dmabuf);
err_chan:
	dma_release_channel(s->chan);
	s->chan = NULL;
out_unlock:
	mutex_unlock(&timer_lock);
	return rc;
}

static int rknpu_prof_open(struct inode *inode, struct file *filp)
{
	struct rknpu_prof_session *s = kzalloc(sizeof(*s), GFP_KERNEL);
	if (!s)
		return -ENOMEM;
	filp->private_data = s;
	return 0;
}

static int rknpu_prof_release(struct inode *inode, struct file *filp)
{
	struct rknpu_prof_session *s = filp->private_data;
	mutex_lock(&timer_lock);
	stop_session_locked(s);
	mutex_unlock(&timer_lock);
	kfree(s);
	return 0;
}

static const struct file_operations rknpu_prof_fops = {
	.owner = THIS_MODULE,
	.open = rknpu_prof_open,
	.release = rknpu_prof_release,
	.unlocked_ioctl = rknpu_prof_ioctl,
};

static struct miscdevice rknpu_prof_misc = {
	.minor = MISC_DYNAMIC_MINOR,
	.name = "rknpu-profiler",
	.mode = 0660,
	.fops = &rknpu_prof_fops,
};

static int __init rknpu_profiler_init(void)
{
	struct device_node *cru_np;
	struct of_phandle_args clkspec = {};
	u32 t0, t1, ctrl, load0;
	int rc;

	if (!of_machine_is_compatible("rockchip,rv1126b"))
		return -ENODEV;
	cru_np = of_find_compatible_node(NULL, NULL, "rockchip,rv1126b-cru");
	if (!cru_np)
		return -ENODEV;

	clkspec.np = cru_np;
	clkspec.args_count = 1;
	clkspec.args[0] = PCLK_TIMER;
	pclk_timer = of_clk_get_from_provider(&clkspec);
	if (IS_ERR(pclk_timer)) {
		of_node_put(cru_np);
		return PTR_ERR(pclk_timer);
	}
	clkspec.args[0] = CLK_TIMER1;
	clk_timer1 = of_clk_get_from_provider(&clkspec);
	of_node_put(cru_np);
	if (IS_ERR(clk_timer1)) {
		clk_put(pclk_timer);
		return PTR_ERR(clk_timer1);
	}

	rc = clk_prepare_enable(pclk_timer);
	if (rc)
		goto err_put_clks;
	rc = clk_prepare_enable(clk_timer1);
	if (rc)
		goto err_dis_pclk;

	timer1_hz = (u32)clk_get_rate(clk_timer1);
	if (!request_mem_region(RV1126B_TIMER1_BASE, TIMER_REG_SIZE, KBUILD_MODNAME)) {
		rc = -EBUSY;
		goto err_dis_clk1;
	}
	timer1_va = ioremap(RV1126B_TIMER1_BASE, TIMER_REG_SIZE);
	if (!timer1_va) {
		rc = -ENOMEM;
		goto err_region;
	}

	if (readl(timer1_va + TIMER_CTRL_REG) & TIMER_ENABLE) {
		rc = -EBUSY;
		goto err_unmap;
	}

	/* Quick 10 us self-check: verify timer1 actually ticks before registering. */
	rv1126b_timer_start(timer1_va);
	t0 = readl_relaxed(timer1_va + TIMER_CURRENT_VALUE0);
	udelay(10);
	t1 = readl_relaxed(timer1_va + TIMER_CURRENT_VALUE0);
	ctrl = readl_relaxed(timer1_va + TIMER_CTRL_REG);
	load0 = readl_relaxed(timer1_va + TIMER_LOAD_COUNT0);
	rv1126b_timer_stop(timer1_va);
	pr_info("rknpu-profiler: timer1 probe rate=%u load0=0x%x ctrl=0x%x cur=0x%x->0x%x (dt=%u)\n",
		timer1_hz, load0, ctrl, t0, t1, t0 - t1);
	if (!timer1_hz || (s32)(t0 - t1) <= 0) {
		pr_err("rknpu-profiler: timer1 did not count down!\n");
		rc = -EIO;
		goto err_unmap;
	}

	rc = misc_register(&rknpu_prof_misc);
	if (rc)
		goto err_unmap;
	return 0;

err_unmap:
	iounmap(timer1_va);
	timer1_va = NULL;
err_region:
	release_mem_region(RV1126B_TIMER1_BASE, TIMER_REG_SIZE);
err_dis_clk1:
	clk_disable_unprepare(clk_timer1);
err_dis_pclk:
	clk_disable_unprepare(pclk_timer);
err_put_clks:
	clk_put(clk_timer1);
	clk_put(pclk_timer);
	clk_timer1 = NULL;
	pclk_timer = NULL;
	return rc;
}

static void __exit rknpu_profiler_exit(void)
{
	misc_deregister(&rknpu_prof_misc);
	if (timer1_va) {
		iounmap(timer1_va);
		release_mem_region(RV1126B_TIMER1_BASE, TIMER_REG_SIZE);
	}
	if (clk_timer1) {
		clk_disable_unprepare(clk_timer1);
		clk_put(clk_timer1);
	}
	if (pclk_timer) {
		clk_disable_unprepare(pclk_timer);
		clk_put(pclk_timer);
	}
}

module_init(rknpu_profiler_init);
module_exit(rknpu_profiler_exit);
MODULE_IMPORT_NS(DMA_BUF);
MODULE_LICENSE("GPL");
