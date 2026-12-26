// SPDX-License-Identifier: MIT
#include "plan.h"
#include "bsp.h"
#include "encode.h"
#include <pthread.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

enum {TASK,CMD,X,W,Y,COUNT};
struct A1Plan {
    unsigned rows,k,n,K,N,core,m;
    int fd,busy,result;
    struct bo b[COUNT];
    pthread_t worker;
    const float *x;
    float *y;
};
// Serialize competing plans on each physical core in this process.
static pthread_mutex_t lane[2]={PTHREAD_MUTEX_INITIALIZER,PTHREAD_MUTEX_INITIALIZER};

void a1_plan_free(A1Plan *p){
    if(!p)return;
    if(p->busy)a1_plan_wait(p);
    if(p->fd>=0)a1_release(p->fd,p->b,COUNT);
    free(p);
}
A1Plan *a1_plan_new(unsigned rows,unsigned k,unsigned n,const float *weights,unsigned core){
    if(!rows||!k||!n||rows>2048||k>2048||n>2048||!weights||core>1)return NULL;
    unsigned K=(k+31)&~31u,N=n<64?64:(n+15)&~15u;
    if(K*rows>131072)return NULL;
    A1Plan *p=calloc(1,sizeof *p);
    if(!p)return NULL;
    p->rows=rows;p->K=K;p->N=N;p->k=k;p->n=n;p->core=core;
    p->fd=a1_device(0);
    if(p->fd<0)goto fail;
    size_t size[]={4096,4096,2*rows*K+4096,2*K*N+4096,4*rows*N+4096};
    for(unsigned i=0;i<COUNT;i++)if(a1_alloc(p->fd,p->b+i,size[i],i==TASK))goto fail;
    // Reorder in cacheable host memory, then write linearly to the DMA mapping.
    __fp16 *tmp=calloc((size_t)K*N,sizeof *tmp);
    if(!tmp)goto fail;
    for(unsigned z=0;z<k;z++)for(unsigned j=0;j<n;j++){
        size_t dst=(j/16)*K*16+(z/32)*512+(j%16)*32+z%32;
        tmp[dst]=weights[z*n+j];
        if(!isfinite((float)tmp[dst])){free(tmp);goto fail;}
    }
    memcpy(p->b[W].ptr,tmp,2*K*N);free(tmp);
    return p;
fail:
    a1_plan_free(p);return NULL;
}
// Core 1 gets a disjoint window. This does not change the core-0 122-word template.
static unsigned configure(A1Plan *p,unsigned rows){
    struct bo *b=p->b;
    u64 raw[RK3576_MM_FP16_OPS],*out=b[CMD].ptr;
    emit(raw,rows,p->K,p->N,b[X].desc.dma,b[W].desc.dma,b[Y].desc.dma);
    if(!p->core){memcpy(out,raw,sizeof raw);return RK3576_MM_FP16_OPS;}
    unsigned q=0;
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
static int execute(A1Plan *p,unsigned m,const float *x,float *y){
    __fp16 *a=p->b[X].ptr;
    for(unsigned i=0;i<m;i++)for(unsigned j=0;j<p->k;j++){
        a[i*p->K+j]=x[i*p->k+j];
        if(!isfinite((float)a[i*p->K+j]))return -1;
    }
    float *c=p->b[Y].ptr;
    memset(c,0xff,m*p->N*4);
    unsigned words=configure(p,m);
    pthread_mutex_lock(lane+p->core);
    int rc=a1_submit(p->fd,p->b+TASK,p->b+CMD,words,0xd,0x300,p->core);
    pthread_mutex_unlock(lane+p->core);
    if(rc)return rc;
    for(unsigned i=0;i<m;i++)for(unsigned j=0;j<p->n;j++){
        float v=c[i*p->N+j];
        if(!isfinite(v))return -1;
        y[i*p->n+j]=v;
    }
    return 0;
}
int a1_plan_run(A1Plan *p,unsigned m,const float *x,float *y){
    if(!p||p->busy||!x||!y||!m||m>p->rows)return -1;
    return execute(p,m,x,y);
}
static void *worker_main(void *opaque){
    A1Plan *p=opaque;
    p->result=execute(p,p->m,p->x,p->y);
    return NULL;
}
int a1_plan_start(A1Plan *p,unsigned m,const float *x,float *y){
    if(!p||p->busy||!x||!y||!m||m>p->rows)return -1;
    p->m=m;p->x=x;p->y=y;
    if(pthread_create(&p->worker,NULL,worker_main,p))return -1;
    p->busy=1;
    return 0;
}
int a1_plan_wait(A1Plan *p){
    if(!p||!p->busy||pthread_join(p->worker,NULL))return -1;
    p->busy=0;
    return p->result;
}
