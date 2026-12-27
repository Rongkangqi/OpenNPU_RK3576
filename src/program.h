// SPDX-License-Identifier: MIT
#pragma once
#include "encode.h"
struct a1_addrs { u32 x, w, y, coef; };
static u64 wr(u32 tag,u32 offset,u32 value){
    return ((u64)tag<<48)|((u64)value<<16)|offset;
}

// One pixel, K input channels, N output channels. Use the complete 32-bit writer.
static inline unsigned vector_program(u64 *dst,struct a1_addrs b,unsigned k,unsigned n,int bits){
    const int w4=bits==4;
    const u32 bytes=k*bits/8, entries=w4?k/32:k/64;
    u64 fp[RK3576_MM_FP16_OPS];
    unsigned q=0;
    emit(fp,1,k,n,b.x,b.w,b.y);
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
        u32 base=b.coef;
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

// Direct convolution and pooling layouts adapted from rocket-userspace.
// Copyright (c) 2026 The rocket-userspace authors. See licenses/rocket-userspace.txt.
static inline unsigned conv_program(u64 *cmd,struct a1_addrs b,unsigned h,unsigned w,unsigned ci,unsigned co,
                             unsigned k,int relu){
    // The same coefficient reader as the integer projection. Change the geometry
    // and restore the byte writer, including its channel advance and final clamp.
    unsigned len=vector_program(cmd,b,ci,co,8);
    u32 row=w*ci/64,area=w*h,kernel=k*k*ci;
    for(unsigned i=0;i<len;i++){
        unsigned reg=(uint16_t)cmd[i];
        u32 value=cmd[i]>>16;
        switch(reg){
        case 0x101c:value=co*kernel;break;
        case 0x1020:value=kernel;break;
        case 0x1024:value=(k-1)*0x01010000u+co-1;break;
        case 0x1028:value=(row*h<<16)|(ci-1);break;
        case 0x102c:case 0x1078:value=((w-1)<<16)|(h-1);break;
        case 0x1030:value=(2*kernel<<16)|(w-1);break;
        case 0x1034:value=area-1;break;
        case 0x103c:value=row<<16;break;
        case 0x1044:value=(w<<16)|row;break;
        case 0x1080:value=k==3?0x01010101:0;break;
        case 0x1090:value=w*4;break;
        case 0x1094:case 0x401c:case 0x40b8:value=area;break;
        case 0x1098:value=(area+3)&~3u;break;
        case 0x118c:value=(w-1)*0x10001;break;
        case 0x301c:case 0x4034:value=((h-1)<<16)|(w-1);break;
        case 0x4010:value=0;break;
        case 0x4020:case 0x500c:value=w-1;break;
        case 0x4024:case 0x5010:value=h-1;break;
        case 0x4030:value=((co-1)<<16)|0x710;break;
        case 0x4038:value=0x120080;break;
        case 0x4044:value=1;break;
        case 0x4050:value=0x80011111;break;
        case 0x4060:value=relu?0x902:0x903;break;
        case 0x406c:case 0x4074:value=relu?0:0x80000000;break;
        }
        cmd[i]=wr(cmd[i]>>48,reg,value);
    }
    return len;
}

// INT8 1x1 convolution over a 4-wide input cube with the full INT32 writer.
// Layout and output configuration adapted from rocket-userspace (MIT).
static inline unsigned i8_matrix_program(u64 *cmd,struct a1_addrs b,unsigned m,unsigned k,unsigned n){
    unsigned len=conv_program(cmd,b,m/4,4,k,n,1,0);
    for(unsigned i=0;i<len;i++){
        unsigned reg=(uint16_t)cmd[i];
        u32 v=cmd[i]>>16;
        switch(reg){
        case 0x4010:v=0xa0000002;break;
        case 0x4030:v=((n-1)<<16)|0x310;break;
        case 0x4038:v=0x53;break;
        case 0x4044:v=2;break;
        case 0x4050:v=0x23333;break;
        case 0x40b8:v=3*m;break;
        }
        cmd[i]=wr(cmd[i]>>48,reg,v);
    }
    return len;
}

static inline unsigned pool_program(u64 *cmd,struct a1_addrs b,unsigned h,unsigned w,unsigned channels){
    unsigned area=w*h;
    const u32 dest=area/4*16;
    const u32 config[][2]={
      {0x6004,14},{0x600c,w-1},{0x6010,h-1},{0x6014,channels-1},
      {0x6018,w/2-1},{0x601c,h/2-1},{0x6020,channels-1},{0x6024,0x11},
      {0x6034,0x110101},{0x6038,0},{0x603c,0},{0x6040,0},
      {0x6044,0x7ff80},{0x6048,0x7ff80},{0x604c,0x7ff80},{0x6050,0x7ff80},
      {0x6054,0},{0x6058,0},{0x605c,0},{0x6070,b.y},
      {0x607c,dest},{0x6084,dest},{0x60dc,0},
      {0x7004,14},{0x700c,w-1},{0x7010,h-1},{0x7014,channels-1},
      {0x701c,b.x},{0x7024,w*16},{0x7028,area*16},{0x7030,0x40}
    };
    unsigned q=0;
    for(unsigned i=0;i<sizeof config/sizeof config[0];i++){
        u32 r=config[i][0];
        cmd[q++]=wr(r<0x7000?0x4001:0x8001,r,config[i][1]);
    }
    cmd[q++]=0;cmd[q++]=wr(0x101,0x14,0);cmd[q++]=wr(0x41,0,0);cmd[q++]=wr(0x81,8,0x60);
    return q;
}

// Apply the same core-1 SRAM partition as FP16 to the quantized programs.
// W4 already contains the five 0x28xx writes; INT8 needs them inserted.
// At most 148 words are used in the 4 KiB kernel-owned command page.
static inline unsigned quant_second_lane(u64 *cmd, unsigned count, int w4){
    for(unsigned i=0;i<count;i++){
        unsigned reg=(uint16_t)cmd[i];
        u32 val=cmd[i]>>16;
        switch(reg){
        case 0x1018:val=0x4000040b;break;
        case 0x1038:val=0x10e;break;
        case 0x103c:val|=0x1c00;break;
        case 0x1040:val=0x2c001c00;break;
        case 0x118c:
            if(!w4){
                for(unsigned p=count;p>i+1;p--)cmd[p+4]=cmd[p-1];
                for(unsigned j=0;j<5;j++)cmd[i+1+j]=wr(0x401,0x2810+4*j,0);
                count+=5;
            }
            break;
        case 0x2818:val=0x1c000000;break;
        case 0x2820:val=0x38;break;
        }
        cmd[i]=wr(cmd[i]>>48,reg,val);
    }
    return count;
}

// Core 1 gets a disjoint window. This does not change the core-0 122-word template.
static inline unsigned fp16_program(u64 *out,unsigned rows,unsigned k,unsigned n,
                                    u32 x,u32 w,u32 y,unsigned core){
    u64 raw[RK3576_MM_FP16_OPS];
    unsigned q=0;
    if(!core){emit(out,rows,k,n,x,w,y);return RK3576_MM_FP16_OPS;}
    emit(raw,rows,k,n,x,w,y);
    for(unsigned i=0;i<RK3576_MM_FP16_OPS;i++){
        u32 r=(uint16_t)raw[i],v=raw[i]>>16;
        switch(r){
        case 0x1018:v=0x4000040b;break;
        case 0x1038:v=0x10e;break;
        case 0x103c:v|=0x1c00;break;
        case 0x1040:v=0x2c001c00;break;
        }
        out[q++]=(raw[i]&0xffff00000000ffffULL)|((u64)v<<16);
        if(r==0x118c)for(u32 off=0x2810;off<=0x2820;off+=4){
            u32 value=off==0x2818?0x1c000000:off==0x2820?0x38:0;
            out[q++]=(0x0401ULL<<48)|((u64)value<<16)|off;
        }
    }
    return q;
}
