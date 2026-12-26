// SPDX-License-Identifier: MIT
// Single-vector RK3576 programs derived from our FP16 emitter.
// See docs/quant.md for hardware references, assumptions and measured cases.
#include "bsp.h"
#include "encode.h"
#include "quant.h"
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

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

static int run(unsigned k,unsigned n,const void *x,const int8_t *w,void *y,int bits){
    if(!x||!w||!y||k%64||n%32||k<64||k>2048||n<64||n>2048)return -1;
    int fd=a1_device(0);
    if(fd<0)return -1;
    int status=-1,w4=bits==4;
    struct bo b[NBO]={0};
    size_t sizes[]={4096,4096,k*2+4096,k*n*bits/8+4096,n*4+4096,n*8+4096};
    for(int i=0;i<NBO;i++)if(a1_alloc(fd,b+i,sizes[i],i==TASK))goto done;
    if(w4){
        __fp16 *half=b[X].ptr;
        for(unsigned z=0;z<k;z++){
            half[z]=((const float*)x)[z];
            if(!isfinite((float)half[z]))goto done;
        }
    }else memcpy(b[X].ptr,x,k);
    const unsigned group=w4?16:32;
    uint8_t *packed=b[W].ptr;
    for(unsigned j=0;j<n;j++){
        ((int16_t*)b[COEF].ptr)[32*(j/8)+24+j%8]=1;
        for(unsigned z=0;z<k;z++){
            unsigned off=(((j/group)*(k/32)+z/32)*group+j%group)*32+z%32;
            int code=w[z*n+j];
            if(!w4)packed[off]=(uint8_t)code;
            else{
                if(code < -8 || code > 7)goto done;
                packed[off/2]|=(code&15)<<(4*(off%2));
            }
        }
    }
    memset(b[Y].ptr,0xff,n*4);
    if(!w4)for(unsigned j=0;j<n;j++)((int32_t*)b[Y].ptr)[j]=INT32_MIN;
    unsigned len=vector_program(b[CMD].ptr,b,k,n,bits);
    if(a1_submit(fd,b+TASK,b+CMD,len,w4?0xd:0x1d,0x300,0))goto done;
    for(unsigned j=0;j<n;j++){
        if(w4?!isfinite(((float*)b[Y].ptr)[j]):((int32_t*)b[Y].ptr)[j]==INT32_MIN)goto done;
    }
    memcpy(y,b[Y].ptr,n*4);
    status=0;
done:
    a1_release(fd,b,NBO);
    return status;
}

int a1_i8(unsigned k,unsigned n,const int8_t *x,const int8_t *w,int32_t *y){
    return run(k,n,x,w,y,8);
}
int a1_w4(unsigned k,unsigned n,const float *x,const int8_t *w,float *y){
    return run(k,n,x,w,y,4);
}

static int verify(unsigned k,unsigned n,int bits){
    int8_t *w=malloc(k*n),x[2048];
    float a[2048],y[2048];
    int32_t b[2048];
    if(!w)return 1;
    u32 state=3576;
    for(unsigned i=0;i<k*n;i++){
        state=1664525u*state+1013904223u;
        w[i]=(int)(state>>(32-bits))-(1<<(bits-1));
    }
    for(unsigned i=0;i<k;i++){
        x[i]=(int)((i*43+5)%256)-128;
        a[i]=x[i]/32.f;
    }
    int rc=bits==4?a1_w4(k,n,a,w,y):a1_i8(k,n,x,w,b);
    if(rc){free(w);fprintf(stderr,"W%d submit/read failed\n",bits);return 1;}
    int errors=0;
    for(unsigned j=0;j<n;j++){
        int32_t ref=0;
        for(unsigned z=0;z<k;z++)ref+=x[z]*w[z*n+j];
        double got=bits==4?(double)y[j]*32:b[j];
        if(got!=ref && errors++<3)printf("j=%u ref=%d got=%g\n",j,ref,got);
    }
    printf("W%dA%d 1x%ux%u bytes=%u errors=%d %s\n",bits,bits==4?16:8,k,n,k*n*bits/8,
           errors,errors?"FAIL":"PASS");
    free(w);
    return errors!=0;
}

// Symmetric quantization. The raw kernels accept full two's complement codes.
static float scale_for(const float *p,unsigned count,unsigned step,int bound){
    float max=0;
    for(unsigned i=0;i<count;i++){
        if(!isfinite(p[i*step]))return NAN;
        max=fmaxf(max,fabsf(p[i*step]));
    }
    return max==0?1:max/bound;
}
int a1_qmm(unsigned m,unsigned k,unsigned n,int bits,const float *x,const float *w,float *y){
    if(!x||!w||!y||!m||!k||!n||m>2048||k>2048||n>2048||(bits!=4 && bits!=8))return -1;
    unsigned K=(k+63)&~63u,N=n<64?64:(n+31)&~31u;
    float scales[2048]={0},row[2048]={0},result[2048];
    int8_t codes[2048]={0},*q=calloc(K,N);
    int32_t acc[2048];
    if(!q)return -1;
    int rc=-1;
    for(unsigned j=0;j<n;j++){
        float s=scale_for(w+j,k,n,bits==4?7:127);
        if(!(s>0))goto done;
        scales[j]=s;
        for(unsigned z=0;z<k;z++)q[z*N+j]=(int8_t)roundf(w[z*n+j]/s);
    }
    for(unsigned i=0;i<m;i++){
        const float *a=x+i*k;
        if(bits==8){
            float s=scale_for(a,k,1,127);
            if(!(s>0))goto done;
            for(unsigned z=0;z<k;z++)codes[z]=(int8_t)roundf(a[z]/s);
            if(a1_i8(K,N,codes,q,acc))goto done;
            for(unsigned j=0;j<n;j++)result[j]=acc[j]*s;
        }else{
            memcpy(row,a,k*sizeof *a);
            if(a1_w4(K,N,row,q,result))goto done;
        }
        for(unsigned j=0;j<n;j++){
            float v=result[j]*scales[j];
            if(!isfinite(v))goto done;
            y[i*n+j]=v;
        }
    }
    rc=0;
done:
    free(q);return rc;
}

static int check_scaled(int bits){
    enum {M=4,K=95,N=37};
    float x[M*K],w[K*N],y[M*N];
    unsigned rng=9547;
    for(unsigned i=0;i<M*K;i++){
        rng=rng*1664525u+1013904223u;
        x[i]=i<K?0:((int)(rng>>16)-32768)/31007.f;
    }
    for(unsigned i=0;i<K*N;i++){
        rng=rng*1664525u+1013904223u;
        w[i]=((int)(rng>>16)-32768)/45000.f*(i%N)/N;
    }
    if(a1_qmm(M,K,N,bits,x,w,y))return 1;
    double noise=0,energy=0,err=0;
    for(unsigned i=0;i<M;i++)for(unsigned j=0;j<N;j++){
        double raw=0,ref=0,xmax=0,wmax=0;
        for(unsigned t=0;t<K;t++){
            xmax=fmax(xmax,fabs(x[i*K+t]));
            wmax=fmax(wmax,fabs(w[t*N+j]));
        }
        float sx=xmax?xmax/127:1,sw=wmax?wmax/(bits==4?7:127):1;
        for(unsigned t=0;t<K;t++){
            float a=x[i*K+t],b=w[t*N+j];
            raw+=(double)a*b;
            ref+=(bits==4?(double)(__fp16)a:round(a/sx)*sx)*round(b/sw)*sw;
        }
        double value=y[i*N+j];
        if((!i||!j)&&value!=0)return 1;
        err=fmax(err,fabs(value-ref));
        noise+=(value-raw)*(value-raw);
        energy+=raw*raw;
    }
    double rel=sqrt(noise/energy);
    int fail=err>0.0001||rel>(bits==4?0.15:0.02);
    printf("W%d scaled 4x95x37 max_vs_quant_cpu=%.8g rel_L2_vs_float=%.6g %s\n",
            bits,err,rel,fail?"FAIL":"PASS");
    return fail;
}

int quant_demo(int bits){
    return verify(64,64,bits)||verify(128,96,bits)||verify(768,768,bits)||check_scaled(bits);
}
