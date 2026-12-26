// SPDX-License-Identifier: MIT
#pragma once
#include "bsp.h"
#include "encode.h"
enum {TASK,CMD,X,W,Y,COEF,NBO};
static u64 wr(u32 tag,u32 offset,u32 value){
    return ((u64)tag<<48)|((u64)value<<16)|offset;
}

// One pixel, K input channels, N output channels. Use the complete 32-bit writer.
static unsigned vector_program(u64 *dst,struct bo *b,unsigned k,unsigned n,int bits){
    const int w4=bits==4;
    const u32 bytes=k*bits/8, entries=w4?k/32:k/64;
    u64 fp[RK3576_MM_FP16_OPS];
    emit(fp,1,k,n,b[X].desc.dma,b[W].desc.dma,b[Y].desc.dma);
    unsigned q=0;
    for(unsigned i=0;i<RK3576_MM_FP16_OPS-4;i++){
        unsigned reg=(uint16_t)fp[i];
        u32 v=fp[i]>>16;
        switch(reg){
        case 0x100c:v=w4?0x20600120:0;break;
        case 0x101c:v=bytes*n;break;
        case 0x1020:v=bytes;break;
        case 0x1028:v=(entries<<16)|(k-1);break;
        case 0x1030:v=(w4?bytes:2*bytes)<<16;break;
        case 0x103c:v=entries<<16;break;
        case 0x1044:v=0x10000|entries;break;
        case 0x1090:v=4;break;
        case 0x3018:v=w4?0x10000200:0x10000001;break;
        case 0x4028:v=0;break;
        }
        dst[q++]=wr(fp[i]>>48,reg,v);
        if(reg==0x4004 && !w4)dst[q++]=wr(0x2001,0x5004,14);
        if(reg==0x118c && w4)
            for(unsigned r=0x2810;r<=0x2820;r+=4)dst[q++]=wr(0x401,r,0);
    }
    if(!w4){
        // DPU_RDMA: unity per-channel multipliers and a separate zero shift word.
        u32 base=b[COEF].desc.dma;
        const uint16_t regs[]={0x500c,0x5010,0x5014,0x5018,0x501c,0x5020,0x5024,0x5028,
          0x502c,0x5030,0x5034,0x5038,0x5040,0x5044,0x5048,0x504c,0x5064,0x506c,0x5078,0x507c};
        const u32 values[]={0,0,n-1,0,0x710,base,base+n*8,0,0,0,0x41,0,0,0x40000010,0,0,0,0,0,0};
        for(unsigned i=0;i<sizeof regs/sizeof regs[0];i++)dst[q++]=wr(0x2001,regs[i],values[i]);
    }
    dst[q++]=0;
    dst[q++]=wr(0x101,0x14,0);
    dst[q++]=wr(0x41,0,0);
    dst[q++]=wr(0x81,8,w4?0xd:0x1d);
    return q;
}
