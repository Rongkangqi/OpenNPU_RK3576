// SPDX-License-Identifier: GPL-2.0-only
// Standalone two-core RK3576 NPU platform driver for the DshanPi A1.
// No DRM, vendor NPU symbols, runtime library or userspace register commands.
#include <linux/capability.h>
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/fs.h>
#include <linux/io.h>
#include <linux/iommu.h>
#include <linux/module.h>
#include <linux/mm.h>
#include <linux/dma-buf.h>
#include <linux/dma-resv.h>
#include <linux/scatterlist.h>
#include <linux/of_platform.h>
#include <linux/platform_device.h>
#include <linux/pm_domain.h>
#include <linux/pm_runtime.h>
#include <linux/regulator/consumer.h>
#include <linux/slab.h>
#include <linux/uaccess.h>
#include "internal.h"

static void destroy(struct kref *refs)
{
    struct onpu *n = container_of(refs, struct onpu, refs);

    kfree(n);
}

static int onpu_open(struct inode *inode, struct file *file)
{
    struct miscdevice *misc = file->private_data;
    struct onpu *n = container_of(misc, struct onpu, misc);

    struct onpu_file *ctx;

    if (!capable(CAP_SYS_RAWIO))
        return -EPERM;
    ctx = kzalloc(sizeof(*ctx), GFP_KERNEL);
    if (!ctx)
        return -ENOMEM;
    mutex_init(&ctx->lock);
    ctx->n = n;
    /* The misc core excludes misc_deregister during this callback. */
    kref_get(&n->refs);
    file->private_data = ctx;
    return nonseekable_open(inode, file);
}

/* A file-backed VMA retains the file and module until the last munmap.
 * Slots never resize. No mapping exposes command buffers or device addresses. */
static int onpu_mmap(struct file *file, struct vm_area_struct *vma)
{
    struct onpu_file *ctx = file->private_data;
    struct onpu *n = ctx->n;
    size_t len = vma->vm_end - vma->vm_start;
    unsigned long pages = ONPU_STRIDE >> PAGE_SHIFT;
    unsigned long i = vma->vm_pgoff / pages;
    struct onpu_buffer *b;
    int rc = 0;

    if (!capable(CAP_SYS_RAWIO))
        return -EPERM;
    if (i >= ONPU_SLOTS || vma->vm_pgoff % pages || len > ONPU_STRIDE ||
        !(vma->vm_flags & VM_SHARED) || (vma->vm_flags & VM_EXEC))
        return -EINVAL;
    b = &ctx->slot[i];
    mutex_lock(&ctx->lock);
    mutex_lock(&n->lock);
    if (!n->online || n->poisoned)
        rc = -EIO;
    mutex_unlock(&n->lock);
    if (rc)
        goto out;
    if (b->cpu || b->attach) {
        rc = -EBUSY;
        goto out;
    }
    b->bytes = len;
    b->cpu = dma_alloc_coherent(n->dev, len, &b->dma, GFP_KERNEL);
    if (!b->cpu) {
        rc = -ENOMEM;
        goto out;
    }
    rc = -ERANGE;
    if (b->dma && (u64)b->dma + len <= BIT_ULL(32)) {
        vma->vm_pgoff = 0;
        vma->vm_flags |= VM_DONTEXPAND | VM_DONTDUMP | VM_DONTCOPY;
        vma->vm_flags &= ~VM_MAYEXEC;
        rc = dma_mmap_coherent(n->dev, vma, b->cpu, b->dma, len);
    }
    if (rc) {
        dma_free_coherent(n->dev, len, b->cpu, b->dma);
        b->cpu = NULL;
    }
out:
    mutex_unlock(&ctx->lock);
    return rc;
}

/* Accept a linear device-visible address range, including physically scattered
 * pages coalesced by the IOMMU. Never expose a device address to the caller. */
static int import_input(struct onpu_file *ctx, const struct onpu_import *req)
{
    struct dma_buf *db;
    struct dma_buf_attachment *att;
    struct sg_table *sgt;
    struct scatterlist *sg;
    struct onpu_buffer *b;
    unsigned int i;
    u64 base, end;
    int rc = -EINVAL;

    if (req->slot >= ONPU_SLOTS)
        return -EINVAL;
    db = dma_buf_get(req->fd);
    if (IS_ERR(db))
        return PTR_ERR(db);
    b = &ctx->slot[req->slot];
    mutex_lock(&ctx->lock);
    if (!db->size || db->size > ONPU_STRIDE)
        goto put;
    if (b->cpu || b->attach) {
        rc = -EBUSY;
        goto put;
    }
    att = dma_buf_attach(db, ctx->n->dev);
    if (IS_ERR(att)) {
        rc = PTR_ERR(att);
        goto put;
    }
    sgt = dma_buf_map_attachment(att, DMA_TO_DEVICE);
    if (IS_ERR(sgt)) {
        rc = PTR_ERR(sgt);
        goto detach;
    }
    base = end = sg_dma_address(sgt->sgl);
    rc = -ERANGE;
    if (!base || !IS_ALIGNED(base, 64))
        goto unmap;
    for_each_sgtable_dma_sg(sgt, sg, i) {
        if (sg_dma_address(sg) != end || end > U32_MAX ||
            !sg_dma_len(sg) || (end += sg_dma_len(sg)) > BIT_ULL(32))
            goto unmap;
    }
    if (end - base < db->size)
        goto unmap;
    b->attach = att;
    b->sgt = sgt;
    b->dma = base;
    b->bytes = db->size;
    mutex_unlock(&ctx->lock);
    return 0;
unmap:
    dma_buf_unmap_attachment(att, sgt, DMA_TO_DEVICE);
detach:
    dma_buf_detach(db, att);
put:
    mutex_unlock(&ctx->lock);
    dma_buf_put(db);
    return rc;
}

static void free_slots(struct onpu_file *ctx)
{
    unsigned int i;

    for (i = 0; i < ONPU_SLOTS; i++) {
        struct onpu_buffer *b = &ctx->slot[i];
        if (b->attach) {
            struct dma_buf *db = b->attach->dmabuf;

            dma_buf_unmap_attachment(b->attach, b->sgt, DMA_TO_DEVICE);
            dma_buf_detach(db, b->attach);
            dma_buf_put(db);
        }
        if (b->cpu)
            dma_free_coherent(ctx->n->dev, b->bytes, b->cpu, b->dma);
    }
    kfree(ctx);
}

static int onpu_close(struct inode *inode, struct file *file)
{
    struct onpu_file *ctx = file->private_data;
    struct onpu *n = ctx->n;

    mutex_lock(&n->lock);
    if (n->poisoned)
        list_add(&ctx->link, &n->quarantine);
    else
        free_slots(ctx);
    mutex_unlock(&n->lock);
    kref_put(&n->refs, destroy);
    return 0;
}

static long onpu_ioctl(struct file *file, unsigned int cmd, unsigned long arg)
{
    struct onpu_file *ctx = file->private_data;
    struct onpu *n = ctx->n;
    void __user *p = (void __user *)arg;
    struct onpu_info info = { .abi = ONPU_ABI, .cores = ONPU_CORES };
    struct onpu_run run;
    struct onpu_pair pair;
    int rc = 0, i;

    if (!capable(CAP_SYS_RAWIO))
        return -EPERM;
    if (cmd == ONPU_IMPORT) {
        struct onpu_import req;

        if (copy_from_user(&req, p, sizeof(req)))
            return -EFAULT;
        return import_input(ctx, &req);
    }
    if (cmd == ONPU_I8_MM || cmd == ONPU_W4_MM) {
        struct onpu_direct req = { .count = 1 };

        if (copy_from_user(req.tile, p, sizeof(req.tile[0])))
            return -EFAULT;
        return onpu_direct_run(ctx, &req, cmd == ONPU_I8_MM ? ONPU_W8A8 : ONPU_W4A16);
    }
    if (cmd == ONPU_DIRECT || cmd == ONPU_I8_PAIR || cmd == ONPU_W4_PAIR) {
        struct onpu_direct req;

        if (copy_from_user(&req, p, sizeof(req)))
            return -EFAULT;
        if (cmd == ONPU_DIRECT)
            return onpu_direct_run(ctx, &req, ONPU_FP16);
        if (req.count != 2)
            return -EINVAL;
        return onpu_direct_run(ctx, &req, cmd == ONPU_I8_PAIR ? ONPU_W8A8 : ONPU_W4A16);
    }
    if (cmd == ONPU_PAIR) {
        if (copy_from_user(&pair, p, sizeof(pair)))
            return -EFAULT;
        rc = onpu_run_jobs(n, pair.job, &pair);
        if (rc)
            return rc;
        return copy_to_user(p, &pair, sizeof(pair)) ? -EFAULT : 0;
    }
    if (cmd == ONPU_RUN) {
        if (copy_from_user(&run, p, sizeof(run)))
            return -EFAULT;
        rc = onpu_run_jobs(n, &run, NULL);
        if (rc)
            return rc;
        return copy_to_user(p, &run, sizeof(run)) ? -EFAULT : 0;
    }
    if (cmd != ONPU_INFO)
        return -ENOTTY;
    if (mutex_lock_interruptible(&n->lock))
        return -ERESTARTSYS;
    if (!n->online) {
        rc = -ENODEV;
    } else {
        for (i = 0; i < ONPU_CORES; i++) {
            info.hw[i] = n->cores[i].version;
            info.completed[i] = n->cores[i].completed;
        }
        info.poisoned = n->poisoned;
    }
    mutex_unlock(&n->lock);
    if (rc)
        return rc;
    return copy_to_user(p, &info, sizeof(info)) ? -EFAULT : 0;
}

static const struct file_operations onpu_fops = {
    .owner = THIS_MODULE,
    .open = onpu_open,
    .mmap = onpu_mmap,
    .release = onpu_close,
    .unlocked_ioctl = onpu_ioctl,
    .llseek = no_llseek,
};

static void detach_domains(struct onpu *n)
{
    int i;

    for (i = ONPU_CORES - 1; i >= 0; i--)
        if (n->pd[i])
            dev_pm_domain_detach(n->pd[i], true);
}

/* Keep the supplier awake until the consumer has suspended. The MMU shares
 * NPU power domains and must finish its own MMIO before their clocks stop.
 */
static void power_down(struct onpu *n)
{
    int i;

    pm_runtime_put_sync_suspend(n->dev);
    pm_runtime_put_sync_suspend(&n->mmu->dev);
    pm_runtime_barrier(&n->mmu->dev);
    for (i = ONPU_CORES - 1; i >= 0; i--)
        pm_runtime_put_sync_suspend(n->pd[i]);
    clk_bulk_disable_unprepare(n->nclks, n->clks);
    regulator_disable(n->supply);
    pm_runtime_disable(n->dev);
    detach_domains(n);
}

static int power_up(struct onpu *n)
{
    const char * const names[] = { "npu0", "npu1" };
    int i, rc;

    for (i = 0; i < ONPU_CORES; i++) {
        struct device *pd = dev_pm_domain_attach_by_name(n->dev, names[i]);

        if (IS_ERR_OR_NULL(pd)) {
            rc = pd ? PTR_ERR(pd) : -ENODEV;
            goto detach;
        }
        n->pd[i] = pd;
    }
    pm_runtime_enable(n->dev);
    rc = regulator_enable(n->supply);
    if (rc)
        goto disable_pm;
    rc = clk_bulk_prepare_enable(n->nclks, n->clks);
    if (rc)
        goto regulator_off;
    for (i = 0; i < ONPU_CORES; i++) {
        rc = pm_runtime_resume_and_get(n->pd[i]);
        if (rc < 0)
            goto pd_off;
    }
    rc = reset_control_deassert(n->reset);
    if (rc)
        goto pd_off;
    rc = pm_runtime_resume_and_get(&n->mmu->dev);
    if (rc < 0)
        goto pd_off;
    rc = pm_runtime_resume_and_get(n->dev);
    if (rc >= 0)
        return 0;
    pm_runtime_put_sync_suspend(&n->mmu->dev);
pd_off:
    while (i--)
        pm_runtime_put_sync_suspend(n->pd[i]);
    clk_bulk_disable_unprepare(n->nclks, n->clks);
regulator_off:
    regulator_disable(n->supply);
disable_pm:
    pm_runtime_disable(n->dev);
detach:
    detach_domains(n);
    return rc;
}

/* The 0x8000-byte DT ranges contain MMU regions at +0x2000 and +0x2100.
 * Reserve only PC/CNA and CORE pages, leaving every MMU range alone.
 */
static int map_core(struct platform_device *pdev, int id, struct onpu_core *c)
{
    struct resource *mem = platform_get_resource(pdev, IORESOURCE_MEM, id);
    struct resource pc, core;

    if (!mem || resource_size(mem) < 0x4000)
        return -ENODEV;
    pc = (struct resource)DEFINE_RES_MEM(mem->start, 0x2000);
    core = (struct resource)DEFINE_RES_MEM(mem->start + 0x3000, 0x1000);
    c->regs = devm_ioremap_resource(&pdev->dev, &pc);
    if (IS_ERR(c->regs))
        return PTR_ERR(c->regs);
    c->core_cfg = devm_ioremap_resource(&pdev->dev, &core);
    if (IS_ERR(c->core_cfg))
        return PTR_ERR(c->core_cfg);
    mutex_init(&c->lane);
    spin_lock_init(&c->irq_lock);
    init_completion(&c->done);
    c->irq = platform_get_irq(pdev, id);
    return c->irq < 0 ? c->irq : 0;
}

static int resources(struct platform_device *pdev, struct onpu *n)
{
    struct device *dev = &pdev->dev;
    struct device_node *node;
    struct iommu_domain *domain;
    int i, rc;

    domain = iommu_get_domain_for_dev(dev);
    if (!domain || !(domain->type & __IOMMU_DOMAIN_DMA_API))
        return dev_err_probe(dev, -ENODEV, "translated DMA domain required\n");
    for (i = 0; i < ONPU_CORES; i++) {
        rc = map_core(pdev, i, &n->cores[i]);
        if (rc)
            return rc;
    }
    n->supply = devm_regulator_get(dev, "rknpu");
    if (IS_ERR(n->supply))
        return PTR_ERR(n->supply);
    n->nclks = devm_clk_bulk_get_all(dev, &n->clks);
    if (n->nclks < 1)
        return n->nclks ?: -ENODEV;
    n->reset = devm_reset_control_array_get_exclusive(dev);
    if (IS_ERR(n->reset))
        return PTR_ERR(n->reset);
    node = of_parse_phandle(dev->of_node, "iommus", 0);
    if (!node)
        return -ENODEV;
    n->mmu = of_find_device_by_node(node);
    of_node_put(node);
    return n->mmu ? 0 : -EPROBE_DEFER;
}

static void init_banks(struct onpu *n)
{
    void __iomem *base = n->cores[0].regs;
    int bank;

    /* Select direct writes and initialize the two CNA configuration banks.
     * See the RK3576-specific sequence cited in docs/kernel.md. */
    writel(1, base + PC_DATA);
    for (bank = 0; bank < 2; bank++) {
        writel(bank, base + 0x1004);
        writel(BIT(31), base + 0x1024);
    }
    writel(0x1e, base + 0x1004);
}

static void free_irqs(struct onpu *n, int count)
{
    while (count--) {
        struct onpu_core *c = &n->cores[count];

        free_irq(c->irq, c);
    }
}

static void restore_masks(struct onpu *n)
{
    dma_set_mask(n->dev, n->old_mask);
    dma_set_coherent_mask(n->dev, n->old_coherent);
}

static int onpu_probe(struct platform_device *pdev)
{
    struct device *dev = &pdev->dev;
    struct onpu *n;
    int i, rc;
    unsigned long rate;
    int uv;

    static_assert(sizeof(struct onpu_pair) == 192);
    static_assert(sizeof(struct onpu_run) == 72);
    static_assert(sizeof(struct onpu_info) == 40);
    n = kzalloc(sizeof(*n), GFP_KERNEL);
    if (!n)
        return -ENOMEM;
    n->dev = dev;
    kref_init(&n->refs);
    mutex_init(&n->lock);
    INIT_LIST_HEAD(&n->quarantine);
    rc = resources(pdev, n);
    if (rc)
        goto fail;
    n->old_mask = *dev->dma_mask;
    n->old_coherent = dev->coherent_dma_mask;
    rc = dma_set_mask_and_coherent(dev, DMA_BIT_MASK(32));
    if (rc)
        goto masks;
    rc = power_up(n);
    if (rc)
        goto masks;

    /* The boot firmware may leave the DSU clock near 786 MHz. Limit the
     * active rate to the board's lowest advertised operating point. */
    rate = clk_get_rate(n->clks[0].clk);
    if (rate > 300000000) {
        rc = clk_set_rate(n->clks[0].clk, 300000000);
        if (rc)
            goto shutdown;
        rate = clk_get_rate(n->clks[0].clk);
    }
    uv = regulator_get_voltage(n->supply);
    dev_info(dev, "%d clocks, rate=%lu supply=%duV, IOMMU DMA32\n",
             n->nclks, rate, uv);
    /* No voltage changes, no devfreq governor. */
    if (!rate || rate > 300000000 || uv < 725000) {
        rc = -ERANGE;
        goto shutdown;
    }
    for (i = 0; i < ONPU_CORES; i++) {
        struct onpu_core *c = &n->cores[i];

        c->version = readl(c->regs) + (readl(c->regs + 4) & 0xffff);
        dev_info(dev, "core%d hw=%#x IRQ=%d\n", i, c->version, c->irq);
        if (c->version != 0x46495247) {
            rc = -ENODEV;
            goto shutdown;
        }
    }
    init_banks(n);
    for (i = 0; i < ONPU_CORES; i++) {
        struct onpu_core *c = &n->cores[i];

        writel(0, c->regs + INT_MASK);
        writel(IRQ_CLEAR_ALL, c->regs + INT_CLEAR);
        rc = request_irq(c->irq, onpu_interrupt, IRQF_SHARED,
                         i ? "opennpu1" : "opennpu0", c);
        if (rc)
            goto irqs;
    }

    n->misc = (struct miscdevice) {
        .name = "opennpu0", .minor = MISC_DYNAMIC_MINOR, .mode = 0600,
        .parent = dev, .fops = &onpu_fops,
    };
    n->online = true;
    platform_set_drvdata(pdev, n);
    rc = misc_register(&n->misc);
    if (!rc) {
        dev_info(dev, "OpenNPU ABI %d ready\n", ONPU_ABI);
        return 0;
    }
    platform_set_drvdata(pdev, NULL);
irqs:
    free_irqs(n, i);
shutdown:
    power_down(n);
masks:
    restore_masks(n);
    put_device(&n->mmu->dev);
fail:
    kref_put(&n->refs, destroy);
    return dev_err_probe(dev, rc, "OpenNPU probe failed\n");
}

static int onpu_remove(struct platform_device *pdev)
{
    struct onpu *n = platform_get_drvdata(pdev);

    misc_deregister(&n->misc);
    mutex_lock(&n->cores[0].lane);
    mutex_lock_nested(&n->cores[1].lane, SINGLE_DEPTH_NESTING);
    mutex_lock(&n->lock);
    n->online = false;
    free_irqs(n, ONPU_CORES);
    power_down(n);
    onpu_free_buffers(n);
    while (!list_empty(&n->quarantine)) {
        struct onpu_file *ctx = list_first_entry(&n->quarantine, struct onpu_file, link);

        list_del(&ctx->link);
        free_slots(ctx);
    }
    restore_masks(n);
    put_device(&n->mmu->dev);
    dev_info(n->dev, "removed, completed=%llu,%llu poisoned=%d\n",
             n->cores[0].completed, n->cores[1].completed, n->poisoned);
    mutex_unlock(&n->lock);
    mutex_unlock(&n->cores[1].lane);
    mutex_unlock(&n->cores[0].lane);
    platform_set_drvdata(pdev, NULL);
    kref_put(&n->refs, destroy);
    return 0;
}

/* This bring-up driver holds a powered session. Unbind before system sleep. */
static int onpu_suspend(struct device *dev)
{
    return -EBUSY;
}

static DEFINE_SIMPLE_DEV_PM_OPS(onpu_pm, onpu_suspend, NULL);

static const struct of_device_id onpu_match[] = {
    { .compatible = "rockchip,rk3576-rknpu" },
    {}
};
MODULE_DEVICE_TABLE(of, onpu_match);

static struct platform_driver onpu_driver = {
    .probe = onpu_probe,
    .remove = onpu_remove,
    .driver = {
        .name = "opennpu-rk3576",
        .of_match_table = onpu_match,
        .suppress_bind_attrs = true,
        .pm = pm_sleep_ptr(&onpu_pm),
    },
};

/* In this 6.1 tree an unbound NPU can retain a runtime-PM link to an
 * unpowered MMU. driver_probe_device() would resume that supplier *before*
 * our probe can enable the two NPU domains. Only register on a fresh boot.
 */
static int __init onpu_init(void)
{
    struct device_node *np;
    struct platform_device *pdev;
    int rc;

    np = of_find_compatible_node(NULL, NULL, onpu_match[0].compatible);
    if (!np)
        return -ENODEV;
    pdev = of_find_device_by_node(np);
    of_node_put(np);
    if (!pdev)
        return -ENODEV;
    device_lock(&pdev->dev);
    rc = pdev->dev.driver || device_iommu_mapped(&pdev->dev) ? -EBUSY : 0;
    device_unlock(&pdev->dev);
    if (rc) {
        dev_err(&pdev->dev, "OpenNPU needs a fresh boot without a previous NPU driver\n");
        goto out;
    }
    rc = platform_driver_register(&onpu_driver);
    if (rc)
        goto out;
    device_lock(&pdev->dev);
    if (pdev->dev.driver != &onpu_driver.driver)
        rc = -ENODEV;
    device_unlock(&pdev->dev);
    if (rc)
        platform_driver_unregister(&onpu_driver);
out:
    put_device(&pdev->dev);
    return rc;
}

static void __exit onpu_exit(void)
{
    platform_driver_unregister(&onpu_driver);
}

module_init(onpu_init);
module_exit(onpu_exit);

MODULE_IMPORT_NS(DMA_BUF);
MODULE_LICENSE("GPL");
MODULE_DESCRIPTION("OpenNPU RK3576 bounded operator driver for DshanPi A1");
