// SPDX-License-Identifier: GPL-2.0-only
// RK3576 command construction and two-lane execution.
// MIT register encoders and their original notices are in ../src.
#include <linux/delay.h>
#include <linux/dma-mapping.h>
#include <linux/io.h>
#include <linux/dma-buf.h>
#include <linux/dma-resv.h>
#include <linux/ktime.h>
#include <linux/sizes.h>
#include <linux/uaccess.h>
#include "internal.h"
#include "../src/program.h"

struct layout {
    u32 x, w, y, coef, irq;
    struct a1_addrs mapped;
};

/* Check the factors before any product. The largest tensor is 16 MiB.
 * Shapes are already padded, and not a single address is taken from a
 * command stream supplied by an application.
 */
static int validate(const struct onpu_run *r, struct layout *s, bool direct)
{
    u32 m = r->m, k = r->k, n = r->n, w = r->width, f = r->kernel;

    if (r->core >= ONPU_CORES || !m || !k || m > 2048 || k > 2048 ||
        n > 2048 || r->irq || r->words || r->elapsed_ns)
        return -EINVAL;
    if (r->op != ONPU_FP16 && r->core &&
        !(direct && (r->op == ONPU_W8A8 || r->op == ONPU_W4A16)))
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
        if (direct && r->op == ONPU_W8A8) {
            if (m % 4 || m > 1024 || k % 64 || k > 768 || n < 64 ||
                n % 32 || n > 1024 || m * k > 131072 || m * n > 262144)
                return -EINVAL;
            s->x = m * k;
            s->w = k * n;
            s->y = m * n * 4;
            s->coef = n * 8;
            break;
        }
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
    if (direct) /* offsets have a separate validation path */
        return 0;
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
    int i, lane;

    for (lane = 0; lane < ONPU_CORES; lane++)
        for (i = 0; i < BUF_COUNT; i++)
            drop(n, &n->cores[lane].buf[i]);
}

static int reserve(struct onpu *n, struct onpu_buffer *b, size_t bytes)
{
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
    struct onpu_buffer *b = n->cores[r->core].buf;
    struct a1_addrs a;
    u64 *cmd;
    u32 i;
    int rc;
    u32 sizes[BUF_COUNT] = { SZ_4K, s->x, s->w, s->y, s->coef };

    if (s->mapped.x) {
        rc = reserve(n, &b[BUF_CMD], SZ_4K);
        if (rc)
            return rc;
        cmd = b[BUF_CMD].cpu;
        memset(cmd, 0, SZ_4K);
        a = s->mapped;
        if (r->op == ONPU_W8A8) {
            u16 *scale;

            rc = reserve(n, &b[BUF_COEF], s->coef);
            if (rc)
                return rc;
            scale = b[BUF_COEF].cpu;
            memset(scale, 0, s->coef);
            for (i = 0; i < r->n; i++)
                scale[(i / 8) * 32 + 24 + i % 8] = 1;
            a.coef = b[BUF_COEF].dma;
            r->words = i8_matrix_program(cmd, a, r->m, r->k, r->n);
        } else if (r->op == ONPU_W4A16) {
            r->words = vector_program(cmd, a, r->k, r->n, 4);
        } else {
            r->words = fp16_program(cmd, r->m, r->k, r->n, a.x, a.w, a.y, r->core);
        }
        if (r->core && r->op != ONPU_FP16)
            r->words = quant_second_lane(cmd, r->words, r->op == ONPU_W4A16);
        return 0;
    }
    for (i = 0; i < BUF_COUNT; i++) {
        rc = reserve(n, &b[i], sizes[i]);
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
        c->irq_ns = ktime_get_ns();
        complete(&c->done);
    }
    spin_unlock(&c->irq_lock);
    return IRQ_HANDLED;
}

/* Program a lane with its IRQ lock held. The two phases let a pair start
 * back-to-back after all copies and register configuration have finished. */
static void configure(struct onpu_core *c, unsigned int id, u32 words, u32 mask)
{
    void __iomem *base = c->regs;
    u32 group = 0xe | (id << 28);

    reinit_completion(&c->done);
    c->status = 0;
    c->irq_ns = 0;
    writel(1, base + PC_DATA);
    writel(group, base + 0x1004);
    writel(group, c->core_cfg + 4);
    writel(lower_32_bits(c->buf[BUF_CMD].dma), base + PC_DATA);
    writel(DIV_ROUND_UP(words, 2) - 1, base + PC_AMOUNT);
    writel(mask, base + INT_MASK);
    writel(IRQ_CLEAR_ALL, base + INT_CLEAR);
    writel((7 << 16) | 1, base + PC_CONTROL);
    writel(0, base + PC_DMA_BASE);
}

static void kick(struct onpu_core *c)
{
    c->armed = true;
    c->start_ns = ktime_get_ns();
    writel(1, c->regs + PC_START);
    writel(0, c->regs + PC_START);
}

/* n->lock excludes a simultaneous shared reset. Lock both IRQ handlers
 * only for a pair and only across the short launch and status snapshot. */
static int launch(struct onpu *n, struct onpu_run *r, struct layout *s,
                  bool dual, struct onpu_pair *pair)
{
    struct onpu_core *a = &n->cores[r->core], *b = &n->cores[1];
    unsigned long flags;
    int rc = 0;

    mutex_lock(&n->lock);
    if (!n->online || n->poisoned) {
        rc = n->online ? -EIO : -ENODEV;
        goto out;
    }
    dma_wmb();
    spin_lock_irqsave(&a->irq_lock, flags);
    if (dual)
        spin_lock_nested(&b->irq_lock, SINGLE_DEPTH_NESTING);
    configure(a, r->core, r->words, s->irq);
    if (dual)
        configure(b, 1, r[1].words, s[1].irq);
    kick(a);
    if (dual)
        kick(b);
    if (pair)
        pair->post_start[r->core] = readl(a->regs + INT_STATUS) & IRQ_CLEAR_ALL;
    if (dual) {
        pair->post_start[1] = readl(b->regs + INT_STATUS) & IRQ_CLEAR_ALL;
        spin_unlock(&b->irq_lock);
    }
    spin_unlock_irqrestore(&a->irq_lock, flags);
out:
    mutex_unlock(&n->lock);
    return rc;
}

static int finish(struct onpu *n, struct onpu_run *r, u32 mask, struct onpu_pair *pair)
{
    struct onpu_core *c = &n->cores[r->core];
    unsigned long flags, left;
    int rc = 0;

    left = wait_for_completion_timeout(&c->done, msecs_to_jiffies(2000));
    spin_lock_irqsave(&c->irq_lock, flags);
    c->armed = false;
    r->irq = c->status;
    if (pair) {
        pair->start_ns[r->core] = c->start_ns;
        pair->irq_ns[r->core] = c->irq_ns;
    }
    spin_unlock_irqrestore(&c->irq_lock, flags);
    r->elapsed_ns = ktime_get_ns() - c->start_ns;
    mutex_lock(&n->lock);
    if (n->poisoned) {
        rc = -EIO;
    } else if (!left || !(r->irq & mask) || (r->irq & ~mask)) {
        int reset;

        /* Both lanes share reset lines. Block all subsequent launches,
         * abort the peer wait and retain both DMA mappings until removal. */
        n->poisoned = true;
        writel(0, n->cores[0].regs + INT_MASK);
        writel(0, n->cores[1].regs + INT_MASK);
        reset = reset_control_assert(n->reset);
        complete_all(&n->cores[1 - r->core].done);
        dev_err(n->dev, "job stopped: core=%u irq=%#x timeout=%d reset=%d\n",
                r->core, r->irq, !left, reset);
        rc = left ? -EIO : -ETIMEDOUT;
    } else {
        c->completed++;
    }
    mutex_unlock(&n->lock);
    return rc;
}

static int dispatch(struct onpu *n, struct onpu_run *r, struct onpu_pair *pair,
                    struct layout *s, unsigned int count)
{
    bool dual = pair && !pair->serial;
    unsigned int i;
    int rc, other;

    mutex_lock(&n->lock);
    rc = !n->online ? -ENODEV : n->poisoned ? -EIO : 0;
    mutex_unlock(&n->lock);
    if (rc)
        return rc;
    for (i = 0; i < count; i++) {
        rc = prepare(n, &r[i], &s[i]);
        if (rc)
            return rc;
    }
    rc = launch(n, r, s, dual, pair);
    if (rc)
        return rc;
    rc = finish(n, r, s->irq, pair);
    if (pair) {
        if (!dual) {
            if (rc)
                return rc;
            rc = launch(n, r + 1, s + 1, false, pair);
            if (rc)
                return rc;
        }
        other = finish(n, r + 1, s[1].irq, pair);
        if (!rc)
            rc = other;
    }
    if (rc)
        return rc;
    dma_rmb();
    if (s->mapped.x)
        return 0;
    for (i = 0; i < count; i++) {
        void *y = n->cores[r[i].core].buf[BUF_Y].cpu;

        if (copy_to_user(u64_to_user_ptr(r[i].y), y, s[i].y))
            return -EFAULT;
    }
    return 0;
}

/* Lock order: lane 0, lane 1, device, IRQ 0, IRQ 1. Independent FP16
 * submits take just their own lane. Other operations remain exclusive. */
int onpu_run_jobs(struct onpu *n, struct onpu_run *r, struct onpu_pair *pair)
{
    struct layout s[ONPU_CORES] = {};
    unsigned int count = pair ? 2 : 1;
    bool both = pair || r->op != ONPU_FP16;
    struct mutex *first;
    int rc, i;

    if (pair && (pair->reserved || pair->serial > 1))
        return -EINVAL;
    for (i = 0; i < count; i++) {
        if (pair && (r[i].core != i || r[i].op != ONPU_FP16 ||
                     pair->start_ns[i] || pair->irq_ns[i] || pair->post_start[i]))
            return -EINVAL;
        rc = validate(&r[i], &s[i], false);
        if (rc)
            return rc;
    }
    first = &n->cores[both ? 0 : r->core].lane;
    if (mutex_lock_interruptible(first))
        return -ERESTARTSYS;
    if (both && mutex_lock_interruptible_nested(&n->cores[1].lane, SINGLE_DEPTH_NESTING)) {
        mutex_unlock(first);
        return -ERESTARTSYS;
    }
    rc = dispatch(n, r, pair, s, count);
    if (both)
        mutex_unlock(&n->cores[1].lane);
    mutex_unlock(first);
    return rc;
}

/* All offsets are relative to this fd. The same input or weights can be read
 * by both cores, but no output may intersect any other live range. */
int onpu_direct_run(struct onpu_file *ctx, const struct onpu_direct *req, u32 op)
{
    bool exclusive = req->count == 2 || op != ONPU_FP16;
    struct onpu_pair pair = {};
    struct layout s[2] = {};
    struct onpu *n = ctx->n;
    u32 start[6], len[6];
    unsigned int i, j, k;
    int rc = 0;

    if (!req->count || req->count > 2 || req->reserved)
        return -EINVAL;
    mutex_lock(&ctx->lock);
    for (i = 0; i < req->count; i++) {
        const struct onpu_tile *t = &req->tile[i];
        u32 off[] = { t->x, t->w, t->y };
        u32 *addr[] = { &s[i].mapped.x, &s[i].mapped.w, &s[i].mapped.y };
        u32 sizes[3];

        pair.job[i] = (struct onpu_run){ .op = op, .core = i,
            .m = t->m, .k = t->k, .n = t->n };
        rc = validate(&pair.job[i], &s[i], true);
        if (rc)
            goto out;
        sizes[0] = s[i].x;
        sizes[1] = s[i].w;
        sizes[2] = s[i].y;
        for (j = 0; j < 3; j++) {
            unsigned int slot = off[j] / ONPU_STRIDE;
            unsigned int local = off[j] % ONPU_STRIDE;
            struct onpu_buffer *b;

            rc = -EINVAL;
            if (slot >= ONPU_SLOTS || !IS_ALIGNED(local, 64))
                goto out;
            b = &ctx->slot[slot];
            if ((!b->cpu && !b->attach) || local + sizes[j] > b->bytes)
                goto out;
            if (b->attach) {
                long ready;

                if (j != 0)
                    goto out;
                ready = dma_resv_wait_timeout(b->attach->dmabuf->resv,
                          DMA_RESV_USAGE_WRITE, true, msecs_to_jiffies(2000));
                if (ready <= 0) {
                    rc = ready ? (int)ready : -ETIMEDOUT;
                    goto out;
                }
                dma_sync_sgtable_for_device(n->dev, b->sgt, DMA_TO_DEVICE);
            }
            for (k = 0; k < 3*i+j; k++)
                if ((k % 3 == 2 || j == 2) && start[k] < off[j] + sizes[j] &&
                    off[j] < start[k] + len[k])
                    goto out;
            start[3*i+j] = off[j];
            len[3*i+j] = sizes[j];
            *addr[j] = b->dma + local;
        }
    }
    rc = 0;
out:
    mutex_unlock(&ctx->lock);
    if (rc)
        return rc;
    if (mutex_lock_interruptible(&n->cores[0].lane))
        return -ERESTARTSYS;
    if (exclusive)
        mutex_lock_nested(&n->cores[1].lane, SINGLE_DEPTH_NESTING);
    rc = dispatch(n, pair.job, req->count == 2 ? &pair : NULL, s, req->count);
    if (exclusive)
        mutex_unlock(&n->cores[1].lane);
    mutex_unlock(&n->cores[0].lane);
    return rc;
}
