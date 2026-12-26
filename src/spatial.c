// SPDX-License-Identifier: MIT
// Direct convolution and pooling register layouts adapted from rocket-userspace
// Copyright (c) 2026 The rocket-userspace authors. See licenses/rocket-userspace.txt.
#include "transport.h"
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
#ifdef A1_OPEN
    struct onpu_run r={.op=ONPU_CONV8,.m=h,.width=w,.k=ci,.n=co,.kernel=k,.relu=!!relu};
    if(a1_open_run(fd,b,r))goto done;
#else
    unsigned count=conv_program(b[CMD].ptr,a1_addrs_of(b),h,w,ci,co,k,relu);
    if(a1_submit(fd,b+TASK,b+CMD,count,0x1d,0x300,0))goto done;
#endif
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
#ifdef A1_OPEN
    struct onpu_run r={.op=ONPU_POOL8,.m=h,.width=w,.k=channels};
    if(a1_open_run(fd,b,r))goto done;
#else
    unsigned q=pool_program(b[CMD].ptr,a1_addrs_of(b),h,w,channels);
    if(a1_submit(fd,b+TASK,b+CMD,q,0x60,0xc00,0))goto done;
#endif
    unpack(y,b[Y].ptr,area/4,c);
    rc=0;
done:
    a1_release(fd,b,NBO);return rc;
}
