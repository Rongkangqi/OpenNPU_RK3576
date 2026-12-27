// SPDX-License-Identifier: MIT
#include "dma.h"
#include "transport.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <unistd.h>

int a1_dma_mode(void){
    const char *v=getenv("A1_MODE");
    if(!v || !strcmp(v,"auto"))return 2;
    if(!strcmp(v,"single"))return 1;
    if(!strcmp(v,"copy"))return 0;
    fprintf(stderr,"A1_MODE must be copy, single or auto\n");
    return -1;
}

// A1_Q_SINGLE isolates quantized scheduling without changing GQA or FP16.
int a1_quant_dual(const A1Dma *d){
    const char *v=getenv("A1_Q_SINGLE");
    return d->dual&&(!v||!strcmp(v,"0"));
}
int a1_quant_run(A1Dma *d,unsigned bits,const struct onpu_tile *t,unsigned count){
    if((bits!=4&&bits!=8)||!count||count>2)return -1;
    int rc;
    if(count==2){
        struct onpu_direct req={.count=2,.tile={t[0],t[1]}};
        rc=ioctl(d->fd,bits==4?ONPU_W4_PAIR:ONPU_I8_PAIR,&req);
    }else rc=ioctl(d->fd,bits==4?ONPU_W4_MM:ONPU_I8_MM,t);
    if(rc){perror("quant submit");return -1;}
    d->jobs[0]++;d->jobs[1]+=count-1;
    return 0;
}

static int grow(A1Dma *d){
    if(d->slots==ONPU_SLOTS){errno=ENOSPC;return -1;}
    void *mem=mmap(NULL,ONPU_STRIDE,PROT_READ|PROT_WRITE,MAP_SHARED,
                   d->fd,(off_t)d->slots*ONPU_STRIDE);
    if(mem==MAP_FAILED){perror("mmap OpenNPU");return -1;}
    d->map[d->slots++]=mem;
    d->used=0;
    return 0;
}
int a1_dma_init(A1Dma *d,int dual){
    *d=(A1Dma){.fd=a1_device(0),.dual=dual};
    if(d->fd<0)return -1;
    if(grow(d)){a1_dma_close(d);return -1;}
    return 0;
}
void a1_dma_close(A1Dma *d){
    while(d->slots)munmap(d->map[--d->slots],ONPU_STRIDE);
    if(d->fd>=0)close(d->fd);
    d->fd=-1;
}

// Replay the same immutable model in the same order on every token.
int a1_dma_weight(A1Dma *d,const void *data,size_t bytes,uint32_t *offset){
    if(!bytes||bytes>ONPU_STRIDE||d->cursor>=sizeof(d->cache)/sizeof(d->cache[0])||d->cursor>d->tiles)return -1;
    if(d->cursor==d->tiles){
        if((d->slots==1||d->used+bytes>ONPU_STRIDE)&&grow(d))return -1;
        unsigned id=d->slots-1;
        memcpy(d->map[id]+d->used,data,bytes);
        d->cache[d->tiles++]=id*ONPU_STRIDE+d->used;
        d->used+=(bytes+63)&~(size_t)63;
        d->loaded+=bytes;
    }
    *offset=d->cache[d->cursor++];
    return 0;
}

// Column splits produce two consecutive row-major rectangles. Row splits
// already form a single matrix. Never divide the reduction dimension.
unsigned a1_dma_left(const A1Dma *d,unsigned m,unsigned n){
    return d->dual && n>=128 && (m<2 || n>=256) ? (n/32)*16 : n;
}
int a1_dma_run(A1Dma *d,unsigned m,unsigned k,unsigned n,uint32_t w){
    if(!m||!k||m>2048||k>2048||k%32||n<64||n>2048||n%16||
       m*k>131072||4*m*n>A1_W-A1_Y||w>ONPU_STRIDE*ONPU_SLOTS-2*k*n)return -1;
    unsigned left=a1_dma_left(d,m,n);
    struct onpu_direct req={.count=1,.tile={{m,k,n,0,w,A1_Y}}};
    if(left<n){
        req.tile[0].n=left;
        req.tile[1]=(struct onpu_tile){m,k,n-left,0,w+2*k*left,A1_Y+4*m*left};
        req.count=2;
        d->cols++;
    }else if(d->dual && m>=2){
        unsigned top=m/2;
        req.tile[0].m=top;
        req.tile[1]=(struct onpu_tile){m-top,k,n,2*top*k,w,A1_Y+4*top*n};
        req.count=2;
        d->rows++;
    }
    if(ioctl(d->fd,ONPU_DIRECT,&req)){perror("ONPU_DIRECT");return -1;}
    d->jobs[0]++;
    d->jobs[1]+=req.count-1;
    return 0;
}
void a1_dma_stats(const A1Dma *d){
    printf("DMA mode=%s jobs=%u,%u rows=%u cols=%u resident=%zu slots=%u\n",
           d->dual?"auto":"single",d->jobs[0],d->jobs[1],d->rows,d->cols,
           d->loaded,d->slots);
}
