// SPDX-License-Identifier: GPL-2.0-only
// RK3576 command construction and synchronous execution.
// MIT register encoders and their original notices are in ../src.
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/io.h>
#include <linux/ktime.h>
#include <linux/sizes.h>
#include <linux/uaccess.h>
#include "internal.h"
#include "../src/program.h"

struct layout {
    u32 x, w, y, coef, irq;
};

/* Check the factors before any product. The largest tensor is 16 MiB.
 * Shapes are already padded, and not a single address is taken from a
 * command stream supplied by an application.
 */
static int validate(const struct onpu_run *r, struct layout *s)
{
    u32 m = r->m, k = r->k, n = r->n, w = r->width, f = r->kernel;

    if (r->core >= ONPU_CORES || !m || !k || m > 2048 || k > 2048 ||
        n > 2048 || r->irq || r->words || r->elapsed_ns)
        return -EINVAL;
    if (r->op != ONPU_FP16 && r->core)
        return -EINVAL;
    if (r->op != ONPU_CONV8 && (r->relu || f))
        return -EINVAL;
    if (r->op != ONPU_CONV8 && r->op != ONPU_POOL8 && w)
        return -EINVAL;

    s->irq = 0x300;
    switch (r->op) {
    case ONPU_FP16:
        if (k % 32 || n < 64 || n % 16 || m * k > 131072)
            return -EINVAL;
        s->x = m * k * 2;
        s->w = k * n * 2;
        s->y = m * n * 4;
        break;
    case ONPU_W8A8:
    case ONPU_W4A16:
        if (m != 1 || k % 64 || n < 64 || n % 32)
            return -EINVAL;
        s->x = r->op == ONPU_W4A16 ? k * 2 : k;
        s->w = r->op == ONPU_W4A16 ? k * n / 2 : k * n;
        s->y = n * 4;
        s->coef = r->op == ONPU_W8A8 ? n * 8 : 0;
        break;
    case ONPU_CONV8:
        if ((f != 1 && f != 3) || m < f || m > 128 || w < f ||
            w > 128 || w % 2 || k > 128 || k % 32 || !n || n > 128 ||
            n % 32 || r->relu > 1 || m * w * k > 262144)
            return -EINVAL;
        s->x = m * w * k;
        s->w = f * f * k * n;
        s->y = m * w * n;
        s->coef = n * 8;
        break;
    case ONPU_POOL8:
        if (!w || w > 256 || w % 4 || m > 256 || m % 4 ||
            k > 256 || k % 16 || n || r->weights)
            return -EINVAL;
        s->x = m * w * k;
        s->y = s->x / 4;
        s->irq = 0xc00;
        break;
    default:
        return -EINVAL;
    }
    if (!r->x || !r->y || (s->w && !r->weights) ||
        !access_ok(u64_to_user_ptr(r->x), s->x) ||
        !access_ok(u64_to_user_ptr(r->y), s->y) ||
        (s->w && !access_ok(u64_to_user_ptr(r->weights), s->w)))
        return -EFAULT;
    return 0;
}

static void drop(struct onpu *n, struct onpu_buffer *b)
{
    if (b->cpu)
        dma_free_coherent(n->dev, b->bytes, b->cpu, b->dma);
    *b = (struct onpu_buffer){};
}

void onpu_free_buffers(struct onpu *n)
{
    int i;

    for (i = 0; i < BUF_COUNT; i++)
        drop(n, &n->buf[i]);
}

static int reserve(struct onpu *n, enum onpu_buffer_id id, size_t bytes)
{
    struct onpu_buffer *b = &n->buf[id];
    size_t total;

    if (!bytes)
        return 0;
    /* Leave a zero tail for aligned reads and the coefficient shift table. */
    total = PAGE_ALIGN(bytes) + SZ_4K;
    if (total > b->bytes) {
        drop(n, b);
        b->cpu = dma_alloc_coherent(n->dev, total, &b->dma, GFP_KERNEL);
        if (!b->cpu)
            return -ENOMEM;
        b->bytes = total;
        if (!b->dma || (u64)b->dma + total > BIT_ULL(32)) {
            drop(n, b);
            return -ERANGE;
        }
    }
    memset((u8 *)b->cpu + bytes, 0, total - bytes);
    return 0;
}

static int prepare(struct onpu *n, struct onpu_run *r, const struct layout *s)
{
    struct onpu_buffer *b = n->buf;
    struct a1_addrs a;
    u64 *cmd;
    u32 i;
    int rc;
    u32 sizes[BUF_COUNT] = { SZ_4K, s->x, s->w, s->y, s->coef };

    for (i = 0; i < BUF_COUNT; i++) {
        rc = reserve(n, i, sizes[i]);
        if (rc)
            return rc;
    }
    if (copy_from_user(b[BUF_X].cpu, u64_to_user_ptr(r->x), s->x) ||
        (s->w && copy_from_user(b[BUF_W].cpu, u64_to_user_ptr(r->weights), s->w)))
        return -EFAULT;

    memset(b[BUF_Y].cpu, 0xff, s->y);
    if (s->coef) {
        u16 *scale = b[BUF_COEF].cpu;

        memset(scale, 0, s->coef);
        for (i = 0; i < r->n; i++)
            scale[(i / 8) * 32 + 24 + i % 8] = 1;
    }
    a = (struct a1_addrs){ b[BUF_X].dma, b[BUF_W].dma, b[BUF_Y].dma,
                           b[BUF_COEF].dma };
    cmd = b[BUF_CMD].cpu;
    memset(cmd, 0, SZ_4K);
    switch (r->op) {
    case ONPU_FP16:
        r->words = fp16_program(cmd, r->m, r->k, r->n, a.x, a.w, a.y, r->core);
        break;
    case ONPU_W4A16:
    case ONPU_W8A8:
        r->words = vector_program(cmd, a, r->k, r->n,
                                  r->op == ONPU_W4A16 ? 4 : 8);
        break;
    case ONPU_CONV8:
        r->words = conv_program(cmd, a, r->m, r->width, r->k, r->n,
                                r->kernel, r->relu);
        break;
    case ONPU_POOL8:
        r->words = pool_program(cmd, a, r->m, r->width, r->k);
        break;
    default:
        return -EINVAL;
    }
    return 0;
}

/* IRQ lines are shared with the system IOMMU. Only acknowledge NPU status. */
irqreturn_t onpu_interrupt(int irq, void *arg)
{
    struct onpu_core *c = arg;
    u32 status;

    spin_lock(&c->irq_lock);
    status = readl(c->regs + INT_STATUS) & IRQ_CLEAR_ALL;
    if (!status) {
        spin_unlock(&c->irq_lock);
        return IRQ_NONE;
    }
    writel(status, c->regs + INT_CLEAR);
    if (c->armed) {
        c->armed = false;
        c->status = status;
        complete(&c->done);
    }
    spin_unlock(&c->irq_lock);
    return IRQ_HANDLED;
}

/* PC boot protocol for one self-contained command buffer, without chaining. */
static int execute(struct onpu *n, struct onpu_run *r, u32 mask)
{
    struct onpu_core *c = &n->cores[r->core];
    void __iomem *base = c->regs;
    unsigned long flags, left;
    u32 group = 0xe | (r->core << 28);
    u64 start = ktime_get_ns();

    dma_wmb();
    spin_lock_irqsave(&c->irq_lock, flags);
    reinit_completion(&c->done);
    c->status = 0;
    writel(1, base + PC_DATA);
    writel(group, base + 0x1004);
    writel(group, c->core_cfg + 4);
    writel(lower_32_bits(n->buf[BUF_CMD].dma), base + PC_DATA);
    writel(DIV_ROUND_UP(r->words, 2) - 1, base + PC_AMOUNT);
    writel(mask, base + INT_MASK);
    writel(IRQ_CLEAR_ALL, base + INT_CLEAR);
    writel((7 << 16) | 1, base + PC_CONTROL);
    writel(0, base + PC_DMA_BASE);
    c->armed = true;
    writel(1, base + PC_START);
    writel(0, base + PC_START);
    spin_unlock_irqrestore(&c->irq_lock, flags);

    left = wait_for_completion_timeout(&c->done, msecs_to_jiffies(2000));
    spin_lock_irqsave(&c->irq_lock, flags);
    c->armed = false;
    r->irq = c->status;
    spin_unlock_irqrestore(&c->irq_lock, flags);
    r->elapsed_ns = ktime_get_ns() - start;
    if (!left || !(r->irq & mask) || (r->irq & ~mask)) {
        int rc;

        /* Never recycle a possibly active mapping. Quarantine the device
         * until removal; the four resets are shared by both NPU lanes. */
        n->poisoned = true;
        writel(0, base + INT_MASK);
        rc = reset_control_assert(n->reset);
        dev_err(n->dev, "job stopped: core=%u irq=%#x timeout=%d reset=%d\n",
                r->core, r->irq, !left, rc);
        return left ? -EIO : -ETIMEDOUT;
    }
    dma_rmb();
    c->completed++;
    return 0;
}

int onpu_run_job(struct onpu *n, struct onpu_run *r)
{
    struct layout s = {};
    int rc;

    if (n->poisoned)
        return -EIO;
    rc = validate(r, &s);
    if (rc)
        return rc;
    rc = prepare(n, r, &s);
    if (rc)
        return rc;
    rc = execute(n, r, s.irq);
    if (rc)
        return rc;
    if (copy_to_user(u64_to_user_ptr(r->y), n->buf[BUF_Y].cpu, s.y))
        return -EFAULT;
    return 0;
}
