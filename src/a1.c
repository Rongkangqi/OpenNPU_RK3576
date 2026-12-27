// SPDX-License-Identifier: MIT
// DshanPi A1, Linux BSP 6.1.75, RKNPU 0.9.7. Minimal DRM userspace ABI.
// See rockchip-linux/kernel drivers/rknpu/include/rknpu_ioctl.h and rknpu_job.c.
// Task flow informed by OpenNPU (licenses/opennpu.txt).
#include "a1.h"
#include "transport.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <errno.h>
#include <math.h>

static size_t packed(unsigned z,unsigned j,unsigned k){
    // Weight order [N/16][K/32][16][32].
    return (((size_t)(j/16)*(k/32)+z/32)*16+j%16)*32+z%32;
}
#ifdef A1_OPEN
#include "dma.h"
// Pack directly from row-major FP32 and unpack the two disjoint rectangles.
static int mapped_mm(unsigned m,unsigned k,unsigned n,unsigned K,unsigned N,
                     unsigned rows,const float *a,const float *b,float *c,int dual){
    A1Dma d;
    if(a1_dma_init(&d,dual))return -1;
    int rc=-1;
    __fp16 *w=A1_WEIGHT(&d),*x=A1_INPUT(&d);
    float *y=A1_OUTPUT(&d);
    unsigned cap=(A1_W-A1_Y)/(4*N);
    if(rows>cap)rows=cap;
    for(unsigned j=0;j<N;j+=16)for(unsigned z=0;z<K;z+=32)
        for(unsigned u=j;u<j+16;u++)for(unsigned v=z;v<z+32;v++){
            float val=u<n&&v<k?b[v*n+u]:0;
            if(!isfinite(val)||fabsf(val)>65504)goto done;
            *w++=val;
        }
    for(unsigned first=0;first<m;first+=rows){
        unsigned r=m-first<rows?m-first:rows;
        for(unsigned i=0;i<r;i++)for(unsigned z=0;z<K;z++){
            float val=z<k?a[(first+i)*k+z]:0;
            if(!isfinite(val)||fabsf(val)>65504)goto done;
            x[i*K+z]=val;
        }
        if(a1_dma_run(&d,r,K,N,A1_W))goto done;
        unsigned left=a1_dma_left(&d,r,N);
        for(unsigned i=0;i<r;i++)for(unsigned j=0;j<n;j++){
            float val=y[j<left?i*left+j:r*left+i*(N-left)+j-left];
            if(!isfinite(val))goto done;
            c[(first+i)*n+j]=val;
        }
    }
    if(getenv("A1_TRACE"))a1_dma_stats(&d);
    rc=0;
done:
    a1_dma_close(&d);
    return rc;
}
#endif

int a1_mm(unsigned m,unsigned k,unsigned n,const float *a,const float *b,float *c){
    if(!m||!k||!n||m>2048||k>2048||n>2048||!a||!b||!c){errno=EINVAL;return -1;}
    unsigned K=(k+31)&~31u, N=n<64?64:(n+15)&~15u;
    unsigned rows=4096/(K/32); // limit on the number of CBUF entries
    if(rows>m)rows=m;
#ifdef A1_OPEN
    int mode=a1_dma_mode();
    if(mode<0)return -1;
    if(mode)return mapped_mm(m,k,n,K,N,rows,a,b,c,mode==2);
#endif
    int fd=a1_device(0);
    if(fd<0)return -1;
    enum {BO_COUNT=Y+1};
    struct bo bo[BO_COUNT]={0};
    int ret=-1;
    if(a1_alloc(fd,&bo[TASK],4096,1)||a1_alloc(fd,&bo[CMD],4096,0)||
       a1_alloc(fd,&bo[X],rows*K*2+4096,0)||a1_alloc(fd,&bo[W],K*N*2+4096,0)||
       a1_alloc(fd,&bo[Y],rows*N*4+4096,0))goto done;
    __fp16 *x=bo[X].ptr,*w=bo[W].ptr;
    float *y=bo[Y].ptr;
    for(unsigned j=0;j<n;j++)for(unsigned z=0;z<k;z++)
        w[packed(z,j,K)]=b[z*n+j];
    for(unsigned first=0;first<m;first+=rows){
        unsigned r=m-first<rows?m-first:rows;
        for(unsigned i=0;i<r;i++)for(unsigned z=0;z<k;z++)
            x[i*K+z]=a[(first+i)*k+z];
        memset(y,0xff,r*N*4); // unwritten words remain NaNs
#ifdef A1_OPEN
        if(a1_open_run(fd,bo,(struct onpu_run){.op=ONPU_FP16,.m=r,.k=K,.n=N}))goto done;
#else
        emit(bo[CMD].ptr,r,K,N,bo[X].desc.dma,bo[W].desc.dma,bo[Y].desc.dma);
        struct task *t=bo[TASK].ptr;
        *t=(struct task){.enable=0xd,.irq=0x300,.clear=0x1ffff,
            .count=RK3576_MM_FP16_OPS-4,.cmds=bo[CMD].desc.dma};
        struct job job={.flags=5,.timeout=2000,.count=1,.task_object=bo[TASK].desc.object,
                        .cores=1,.fence=-1,.split={{0,1}}};
        __asm__ volatile("dsb sy":::"memory");
        // 读即将提交的缓冲区，保留实际 IOVA。只读，不访问硬件 MMIO。
        if(getenv("A1_DUMP")){
            volatile const u64 *words=bo[CMD].ptr;
            fprintf(stderr,"BEGIN_FP16 m=%u K=%u N=%u first=%u count=%u\n",r,K,N,first,t->count);
            for(int i=0;i<RK3576_MM_FP16_OPS;i++)
                fprintf(stderr,"%03d %016llx\n",i+1,(unsigned long long)words[i]);
            fprintf(stderr,"END_FP16\n");
        }
        if(ioctl(fd,SUBMIT,&job)){perror("SUBMIT");goto done;}
        __asm__ volatile("dsb sy":::"memory");
        if(getenv("A1_TRACE"))fprintf(stderr,"M=%u K=%u N=%u tasks=%u irq=0x%x hw_ns=%llu\n",
            r,K,N,job.completed,t->status,(unsigned long long)job.elapsed);
        if(job.completed!=1){fprintf(stderr,"incomplete task\n");goto done;}
#endif
        for(unsigned i=0;i<r;i++)for(unsigned j=0;j<n;j++){
            float f=y[i*N+j];
            if(!isfinite(f)){fprintf(stderr,"nonfinite or unwritten output\n");goto done;}
            c[(first+i)*n+j]=f;
        }
    }
    ret=0;
done:
    a1_release(fd,bo,BO_COUNT);return ret;
}
