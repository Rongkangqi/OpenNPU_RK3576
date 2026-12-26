// SPDX-License-Identifier: MIT
#pragma once
#include "../kernel/opennpu_uapi.h"
enum {TASK,CMD,X,W,Y,COEF,NBO};
#ifdef A1_OPEN
#include <stddef.h>
#include <stdint.h>
struct bo { void *ptr; size_t size; };
int a1_device(int verbose);
int a1_alloc(int fd,struct bo *b,size_t bytes,int task);
void a1_release(int fd,struct bo *buf,int n);
int a1_open_run(int fd,struct bo *b,struct onpu_run r);
#else
#include "bsp.h"
#include "program.h"
static inline struct a1_addrs a1_addrs_of(struct bo *b){
    return (struct a1_addrs){b[X].desc.dma,b[W].desc.dma,b[Y].desc.dma,b[COEF].desc.dma};
}
#endif
