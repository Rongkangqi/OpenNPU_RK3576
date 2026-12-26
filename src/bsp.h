// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <stddef.h>
#include <sys/ioctl.h>
typedef uint32_t u32;
typedef uint64_t u64;
struct action { u32 id,value; };
struct create { u32 handle,flags; u64 size,object,dma,sram; u32 domain,cores; };
struct mapping { u32 handle,pad; u64 offset; };
struct task { u32 flags,index,enable,irq,clear,status,count,offset; u64 cmds; };
struct job {
    u32 flags,timeout,start,count,completed,priority;
    u64 task_object;
    u32 domain,pad;
    u64 base,elapsed;
    u32 cores;
    int fence;
    struct {u32 start,count;} split[5];
};
_Static_assert(sizeof(struct create)==48 && sizeof(struct task)==40 && sizeof(struct job)==104,"ABI");
#define QUERY _IOWR('d',0x40,struct action)
#define SUBMIT _IOWR('d',0x41,struct job)
#define CREATE _IOWR('d',0x42,struct create)
#define MAP _IOWR('d',0x43,struct mapping)
struct bo { struct create desc; void *ptr; };

int a1_device(int verbose);
int a1_alloc(int fd,struct bo *b,size_t bytes,int task);
void a1_release(int fd,struct bo *buf,int n);
int a1_submit(int fd,struct bo *task,struct bo *cmd,unsigned words,unsigned enable,unsigned irq,unsigned core);
