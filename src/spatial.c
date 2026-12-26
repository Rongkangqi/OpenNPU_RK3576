// SPDX-License-Identifier: MIT
// Direct convolution and pooling register layouts adapted from rocket-userspace
// Copyright (c) 2026 The rocket-userspace authors. See licenses/rocket-userspace.txt.
#include "program.h"
#include "spatial.h"
#include <string.h>
#include <stdlib.h>

static size_t cube(unsigned pixels,unsigned i,unsigned c){
    return ((size_t)(c/16)*pixels+i)*16+c%16;
}
static void pack(int8_t *dst,const int8_t *x,unsigned pixels,unsigned c){
    for(unsigned i=0;i<pixels;i++)for(unsigned j=0;j<c;j++)
        dst[cube(pixels,i,j)]=x[i*c+j];
}
static void unpack(int8_t *y,const int8_t *src,unsigned pixels,unsigned c){
    for(unsigned i=0;i<pixels;i++)for(unsigned j=0;j<c;j++)
        y[i*c+j]=src[cube(pixels,i,j)];
}

static unsigned conv_program(struct bo *b,unsigned h,unsigned w,unsigned ci,unsigned co,
                             unsigned k,int relu){
    // The same coefficient reader as the integer projection. Change the geometry
    // and restore the byte writer, including its channel advance and final clamp.
    u64 *cmd=b[CMD].ptr;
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

int a1_conv8(unsigned h,unsigned w,unsigned in,unsigned out,unsigned k,int relu,
             const int8_t *x,const int8_t *filter,int8_t *y){
    if(!x||!filter||!y||h<k||w<k||h>128||w>128||w%2||!in||!out||
       in>128||out>128||(k!=1&&k!=3))return -1;
    unsigned ci=(in+31)&~31u,co=(out+31)&~31u,area=w*h;
    if(area*ci>4096*64||ci*co*k*k>192*1024)return -1;
    int fd=a1_device(0);
    if(fd<0)return -1;
    int rc=-1;
    struct bo b[NBO]={0};
    size_t sizes[]={4096,4096,area*ci+4096,co*ci*k*k+4096,area*co+4096,co*8+4096};
    for(int i=0;i<NBO;i++)if(a1_alloc(fd,b+i,sizes[i],i==TASK))goto done;
    pack(b[X].ptr,x,area,in);
    for(unsigned o=0;o<co;o++)((int16_t*)b[COEF].ptr)[32*(o/8)+24+o%8]=1;
    for(unsigned o=0;o<out;o++)for(unsigned t=0;t<k*k;t++)for(unsigned c=0;c<in;c++){
        size_t index=(((o/32)*(ci/32)+c/32)*k*k+t)*1024+(o%32)*32+c%32;
        ((int8_t*)b[W].ptr)[index]=filter[(o*k*k+t)*in+c];
    }
    memset(b[Y].ptr,0xa5,area*co);
    unsigned count=conv_program(b,h,w,ci,co,k,relu);
    if(a1_submit(fd,b+TASK,b+CMD,count,0x1d,0x300,0))goto done;
    unpack(y,b[Y].ptr,area,out);
    rc=0;
done:
    a1_release(fd,b,NBO);return rc;
}

int a1_relu8(unsigned h,unsigned w,unsigned c,const int8_t *x,int8_t *y){
    if(!c||c>128)return -1;
    int8_t *id=calloc(c,c);
    if(!id)return -1;
    for(unsigned j=0;j<c;j++)id[j*c+j]=1;
    int rc=a1_conv8(h,w,c,c,1,1,x,id,y);
    free(id);return rc;
}

// 2x2 maximum, stride 2, no padding. Each 16-channel group starts on a 64-byte boundary.
int a1_maxpool8(unsigned h,unsigned w,unsigned c,const int8_t *x,int8_t *y){
    if(!h||!w||h%4||w%4||!c||h>256||w>256||c>256||!x||!y)return -1;
    unsigned area=h*w,channels=(c+15)&~15u;
    int fd=a1_device(0);
    if(fd<0)return -1;
    struct bo b[NBO]={0};
    int rc=-1;
    if(a1_alloc(fd,b+TASK,4096,1)||a1_alloc(fd,b+CMD,4096,0)||
       a1_alloc(fd,b+X,area*channels+4096,0)||a1_alloc(fd,b+Y,area/4*channels+4096,0))goto done;
    pack(b[X].ptr,x,area,c);
    memset(b[Y].ptr,0xa5,area/4*channels);
    const u32 dest=area/4*16;
    const u32 config[][2]={
      {0x6004,14},{0x600c,w-1},{0x6010,h-1},{0x6014,channels-1},
      {0x6018,w/2-1},{0x601c,h/2-1},{0x6020,channels-1},{0x6024,0x11},
      {0x6034,0x110101},{0x6038,0},{0x603c,0},{0x6040,0},
      {0x6044,0x7ff80},{0x6048,0x7ff80},{0x604c,0x7ff80},{0x6050,0x7ff80},
      {0x6054,0},{0x6058,0},{0x605c,0},{0x6070,b[Y].desc.dma},
      {0x607c,dest},{0x6084,dest},{0x60dc,0},
      {0x7004,14},{0x700c,w-1},{0x7010,h-1},{0x7014,channels-1},
      {0x701c,b[X].desc.dma},{0x7024,w*16},{0x7028,area*16},{0x7030,0x40}
    };
    u64 *cmd=b[CMD].ptr;
    unsigned q=0;
    for(unsigned i=0;i<sizeof config/sizeof config[0];i++){
        u32 r=config[i][0];
        cmd[q++]=wr(r<0x7000?0x4001:0x8001,r,config[i][1]);
    }
    cmd[q++]=0;cmd[q++]=wr(0x101,0x14,0);cmd[q++]=wr(0x41,0,0);cmd[q++]=wr(0x81,8,0x60);
    if(a1_submit(fd,b+TASK,b+CMD,q,0x60,0xc00,0))goto done;
    unpack(y,b[Y].ptr,area/4,c);
    rc=0;
done:
    a1_release(fd,b,NBO);return rc;
}
