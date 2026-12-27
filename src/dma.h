// SPDX-License-Identifier: MIT
#pragma once
#include "../kernel/opennpu_uapi.h"
#include <stdint.h>
#include <stddef.h>

// One owner. Slot 0 holds X, Y and scratch W, others hold immutable weights.
typedef struct {
    int fd, dual;
    unsigned slots, used, cursor, tiles;
    unsigned jobs[2], rows, cols;
    unsigned char *map[ONPU_SLOTS];
    uint32_t cache[4608];
    size_t loaded;
} A1Dma;

int a1_dma_mode(void);
int a1_quant_dual(const A1Dma *d);
int a1_quant_run(A1Dma *d,unsigned bits,const struct onpu_tile *tiles,unsigned count);
int a1_dma_init(A1Dma *d, int dual);
void a1_dma_close(A1Dma *d);
int a1_dma_weight(A1Dma *d, const void *data, size_t bytes, uint32_t *offset);
int a1_dma_run(A1Dma *d, unsigned m, unsigned k, unsigned n, uint32_t w);
unsigned a1_dma_left(const A1Dma *d, unsigned m, unsigned n);
void a1_dma_stats(const A1Dma *d);
#define A1_Y (512u*1024)
#define A1_W (8u*1024*1024)
#define A1_INPUT(d) ((__fp16 *)((d)->map[0]))
#define A1_OUTPUT(d) ((float *)((d)->map[0]+A1_Y))
#define A1_WEIGHT(d) ((__fp16 *)((d)->map[0]+A1_W))
