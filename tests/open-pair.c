// SPDX-License-Identifier: MIT
// Compare one pair at a time, with identical inputs and buffer staging.
#include "../kernel/opennpu_uapi.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

enum { M = 128, K = 512, N = 512, ROUNDS = 64 };
static __fp16 x[2][M*K], w[2][K*N];
static float y[2][M*N], ref[2][M*N];
static uint32_t seed = 17;
_Static_assert(sizeof(struct onpu_pair) == 192, "pair ABI");

static int sample(void)
{
    seed = seed * 1664525u + 1013904223u;
    return (int)(seed >> 28) - 8;
}

static void init(struct onpu_pair *p)
{
    static int8_t a[M*K], b[K*N];
    for (int c = 0; c < 2; ++c) {
        for (int i = 0; i < M*K; ++i) {
            a[i] = sample();
            x[c][i] = a[i] / 8.f;
        }
        for (int j = 0; j < N; ++j)
            for (int k = 0; k < K; ++k) {
                b[j*K+k] = sample();
                int pos = (j/16)*K*16 + (k/32)*512 + (j%16)*32 + k%32;
                w[c][pos] = b[j*K+k] / 8.f;
            }
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < N; ++j) {
                int sum = 0;
                for (int k = 0; k < K; ++k)
                    sum += a[i*K+k] * b[j*K+k];
                ref[c][i*N+j] = sum / 64.f;
            }
        p->job[c] = (struct onpu_run) {
            .op = ONPU_FP16, .core = c, .m = M, .k = K, .n = N,
            .x = (uintptr_t)x[c], .weights = (uintptr_t)w[c], .y = (uintptr_t)y[c]
        };
    }
}

static unsigned long long now_ns(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return 1000000000ULL*t.tv_sec + t.tv_nsec;
}

static int invalid(int fd, const struct onpu_pair *base)
{
    struct onpu_info before, after;
    if (ioctl(fd, ONPU_INFO, &before)) return 1;
    for (int i = 0; i < 8; ++i) {
        struct onpu_pair p = *base;
        switch (i) {
        case 0: p.job[1].core = 0; break;
        case 1: p.job[1].op = ONPU_CONV8; break;
        case 2: p.job[1].k = K-1; break;
        case 3: p.serial = 2; break;
        case 4: p.reserved = 1; break;
        case 5: p.start_ns[1] = 1; break;
        case 6: p.post_start[0] = 1; break;
        case 7: p.job[1].weights = 1; break; // second copy must fail before either kick
        }
        if (ioctl(fd, ONPU_PAIR, &p) != -1 || errno != (i == 7 ? EFAULT : EINVAL))
            return 1;
    }
    if (ioctl(fd, ONPU_INFO, &after) || memcmp(&before, &after, sizeof(after)))
        return 1;
    puts("pair rejected=8 completed_delta=0 PASS");
    return 0;
}

static int measure(int fd, const struct onpu_pair *base, int t, int serial)
{
    struct onpu_pair p = *base;
    p.serial = serial;
    memset(y, 0xff, sizeof(y));
    unsigned long long begin = now_ns();
    if (ioctl(fd, ONPU_PAIR, &p)) {
        perror("ONPU_PAIR");
        return 1;
    }
    unsigned long long elapsed = now_ns() - begin;
    for (int c = 0; c < 2; ++c) {
        const struct onpu_run *r = &p.job[c];
        if (r->words != (c ? 127 : 122) || (r->irq != 0x100 && r->irq != 0x200) ||
            !p.start_ns[c] || p.irq_ns[c] <= p.start_ns[c]) return 1;
        for (int i = 0; i < M*N; ++i) {
            float v = (t & 1) ? -ref[c][i] : ref[c][i];
            if (y[c][i] != v) {
                fprintf(stderr, "FAIL round=%d core=%d i=%d got=%g ref=%g\n",
                        t, c, i, y[c][i], v);
                return 1;
            }
        }
    }
    printf("pair %d %s %llu %llu %llu %llu %#x %#x %#x %#x %llu\n", t,
           serial ? "serial" : "parallel", p.start_ns[0], p.irq_ns[0],
           p.start_ns[1], p.irq_ns[1], p.post_start[0], p.post_start[1],
           p.job[0].irq, p.job[1].irq, elapsed);
    return 0;
}

int main(int argc, char **argv)
{
    int rounds = argc == 1 ? ROUNDS : atoi(argv[1]);
    struct onpu_info before, after;
    struct onpu_pair base = {0};
    if (rounds <= 0 || rounds > 1000) return 2;
    int fd = open("/dev/opennpu0", O_RDWR | O_CLOEXEC);
    if (fd < 0) { perror("open"); return 1; }
    init(&base);
    if (ioctl(fd, ONPU_INFO, &before) || before.poisoned || invalid(fd, &base)) return 1;
    printf("shape=%dx%dx%d rounds=%d\n", M, K, N, rounds);
    puts("# round mode start0_ns irq0_ns start1_ns irq1_ns status0 status1 irq0 irq1 ioctl_ns");
    for (int t = 0; t < rounds; ++t) {
        if (t)
            for (int c = 0; c < 2; ++c)
                for (int j = 0; j < M*K; ++j) x[c][j] = -x[c][j];
        if (measure(fd, &base, t, !(t & 1)) || measure(fd, &base, t, t & 1))
            return 1;
    }
    if (ioctl(fd, ONPU_INFO, &after) || after.poisoned) return 1;
    for (int c = 0; c < 2; ++c)
        if (after.completed[c]-before.completed[c] != 2u*rounds) return 1;
    printf("jobs=%d checked=%d PAIR_PASS\n", 4*rounds, 4*rounds*M*N);
    close(fd);
    return 0;
}
