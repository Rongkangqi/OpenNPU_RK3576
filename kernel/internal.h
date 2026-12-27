/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef OPENNPU_INTERNAL_H
#define OPENNPU_INTERNAL_H

#include <linux/clk.h>
#include <linux/completion.h>
#include <linux/device.h>
#include <linux/interrupt.h>
#include <linux/kref.h>
#include <linux/miscdevice.h>
#include <linux/mutex.h>
#include <linux/reset.h>
#include <linux/spinlock.h>
#include "opennpu_uapi.h"

#define ONPU_CORES 2
#define PC_START        0x0008
#define PC_DATA         0x0010
#define PC_AMOUNT       0x0014
#define INT_MASK        0x0020
#define INT_CLEAR       0x0024
#define INT_STATUS      0x0028
#define PC_CONTROL      0x0030
#define PC_DMA_BASE     0x0034
#define IRQ_CLEAR_ALL   0x1ffff

struct onpu_buffer {
    void *cpu;
    dma_addr_t dma;
    size_t bytes;
    struct dma_buf_attachment *attach;
    struct sg_table *sgt;
};

enum onpu_buffer_id { BUF_CMD, BUF_X, BUF_W, BUF_Y, BUF_COEF, BUF_COUNT };

struct onpu_file {
    struct onpu *n;
    struct mutex lock;
    struct list_head link;
    struct onpu_buffer slot[ONPU_SLOTS];
};

struct onpu_core {
    struct mutex lane;
    struct onpu_buffer buf[BUF_COUNT];
    u64 start_ns, irq_ns;
    void __iomem *regs;
    void __iomem *core_cfg;
    int irq;
    u32 version;
    struct completion done;
    spinlock_t irq_lock;
    bool armed;
    u32 status;
    u64 completed;
};

struct onpu {
    struct device *dev;
    struct miscdevice misc;
    struct kref refs;
    struct mutex lock; /* device state, shared reset and PC programming only */
    struct list_head quarantine;
    bool online, poisoned;
    struct onpu_core cores[ONPU_CORES];
    struct clk_bulk_data *clks;
    int nclks;
    struct reset_control *reset;
    struct regulator *supply;
    struct device *pd[ONPU_CORES];
    struct platform_device *mmu;
    u64 old_mask, old_coherent;
};

irqreturn_t onpu_interrupt(int irq, void *arg);
int onpu_run_jobs(struct onpu *n, struct onpu_run *r, struct onpu_pair *pair);
int onpu_direct_run(struct onpu_file *ctx, const struct onpu_direct *request, u32 op);
void onpu_free_buffers(struct onpu *n);
#endif
