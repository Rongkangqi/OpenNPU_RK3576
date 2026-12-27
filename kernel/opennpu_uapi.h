/* SPDX-License-Identifier: GPL-2.0 WITH Linux-syscall-note OR MIT */
#ifndef OPENNPU_RK3576_UAPI_H
#define OPENNPU_RK3576_UAPI_H

#include <linux/ioctl.h>
#include <linux/types.h>

#define ONPU_ABI 1
#define ONPU_FP16 1
#define ONPU_W8A8 2
#define ONPU_W4A16 3
#define ONPU_CONV8 4
#define ONPU_POOL8 5

/* Fixed-width fields for a 64-bit little-endian process. No physical addresses,
 * command words, or register offsets are accepted from userspace.
 */
struct onpu_info {
    __u32 abi, cores, hw[2];
    __aligned_u64 completed[2];
    __u32 poisoned, reserved;
};

struct onpu_run {
    __u32 op, core, m, k, n, width, kernel, relu;
    __aligned_u64 x, weights, y;       /* addresses in the calling process */
    __aligned_u64 elapsed_ns;          /* output, includes IRQ wakeup */
    __u32 irq, words;                   /* outputs */
};

/* Two FP16 jobs, ordered by core ID. Zero every output before submission.
 * serial=1 runs a reference pair with identical staging, one core at a time.
 * post_start[] samples INT_STATUS before acknowledging either parallel job.
 */
struct onpu_pair {
    struct onpu_run job[2];
    __aligned_u64 start_ns[2], irq_ns[2];
    __u32 post_start[2];
    __u32 serial, reserved;
};

/* Direct FP16. mmap offset = slot * ONPU_STRIDE. These offsets refer only
 * to data within the same open file. count=1 uses core 0, count=2 both. */
#define ONPU_STRIDE (16U << 20)
#define ONPU_SLOTS 96
struct onpu_tile {
    __u32 m, k, n, x, w, y;
};
struct onpu_direct {
    __u32 count, reserved;
    struct onpu_tile tile[2];
};
/* Input-only DMA-BUF import. Producer ownership must be handed over before
 * submission. The import remains attached until release of this open file. */
struct onpu_import { __s32 fd; __u32 slot; };
#define ONPU_IMPORT _IOW('N', 0x34, struct onpu_import)
#define ONPU_I8_MM  _IOW('N', 0x35, struct onpu_tile)
#define ONPU_W4_MM  _IOW('N', 0x36, struct onpu_tile)
/* Two quantized tiles ordered by core, validated together before either kick. */
#define ONPU_I8_PAIR _IOW('N', 0x37, struct onpu_direct)
#define ONPU_W4_PAIR _IOW('N', 0x38, struct onpu_direct)
#define ONPU_DIRECT _IOW('N', 0x33, struct onpu_direct)
#define ONPU_PAIR _IOWR('N', 0x32, struct onpu_pair)
#define ONPU_INFO _IOR('N', 0x30, struct onpu_info)
#define ONPU_RUN  _IOWR('N', 0x31, struct onpu_run)
#endif
