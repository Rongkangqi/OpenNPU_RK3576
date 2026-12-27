// SPDX-License-Identifier: MIT
// Qwen2.5-0.5B. One KV group per lane, seven query heads per group.
// Slot zero: X at 0, Y at 512 KiB, packed FP16 cache from 8 MiB.
#pragma once
#include <sys/ioctl.h>
static unsigned span, attention_jobs;
static size_t kv_word(unsigned k,unsigned row,unsigned col){
    return (((col/16)*(k/32)+row/32)*16+col%16)*32+row%32;
}
static int groups(unsigned rows,unsigned k,unsigned n,unsigned w0,unsigned w1){
    struct onpu_direct cmd={.count=2,.tile={
        {rows,k,n,0,w0,A1_Y},
        {rows,k,n,2*rows*k,w1,A1_Y+4*rows*n}
    }};
    if(ioctl(dma.fd,ONPU_DIRECT,&cmd)){perror("GQA");return -1;}
    dma.jobs[0]++;dma.jobs[1]++;attention_jobs+=2;
    return 0;
}
static int gqa(int layer,int start,int m,const float *key,const float *val){
    unsigned rows=m*7, stride=span*(64+80);
    unsigned base=2*layer*stride;
    __fp16 *cache=A1_WEIGHT(&dma),*a=A1_INPUT(&dma);
    float *r=A1_OUTPUT(&dma);
    for(int g=0;g<2;g++){
        __fp16 *kt=cache+base+stride*g,*v=kt+span*64;
        for(int i=0;i<m;i++){
            for(int j=0;j<64;j++){
                kt[kv_word(64,j,start+i)]=key[i*KV+64*g+j];
                v[kv_word(span,start+i,j)]=val[i*KV+64*g+j];
            }
            v[kv_word(span,start+i,64)]=1;
            for(int j=0;j<7*64;j++)
                a[(g*m+i)*7*64+j]=query[i*D+g*7*64+j];
        }
    }
    unsigned w=A1_W+2*base;
    if(groups(rows,64,span,w,w+2*stride))return -1;
    for(unsigned i=0;i<rows*2;i++){
        float scores[CTX],mx=-INFINITY;
        unsigned valid=start+i%rows/7+1;
        // Read the non-cacheable DMA result sequentially once.
        memcpy(scores,r+i*span,valid*sizeof(float));
        for(unsigned t=0;t<valid;t++)mx=fmaxf(mx,scores[t]);
        for(unsigned t=0;t<span;t++)
            a[i*span+t]=t<valid?expf((scores[t]-mx)*.125f):0;
    }
    // Column 64 sums the unnormalised probabilities in the same GEMM as PV.
    w+=2*span*64;
    if(groups(rows,span,80,w,w+2*stride))return -1;
    for(unsigned i=0;i<rows*2;i++){
        float p[65];
        memcpy(p,r+i*80,sizeof p);
        float *out=context+(i%rows/7)*D+((i/rows)*7+i%7)*64;
        if(!isfinite(p[64])||p[64]<1)return -1;
        float inv=1/p[64];
        for(int j=0;j<64;j++)out[j]=p[j]*inv;
    }
    return 0;
}
