// SPDX-License-Identifier: MIT
// Included by yolo.c. Quantize each feature map once before window gathering.
// The complete dot fits in int32 (max K=9216). Fold BN into the channel
// scale/bias and apply leaky ReLU as the final slice is written.
#pragma once
#include "cube.h"
#include <arm_neon.h>
#include <sys/ioctl.h>
// Avoid repeated strided loads from the uncached coherent output mapping.
static int32_t cached_y[2*262144];
static int8_t cached_x[262144];
static int8_t cached_w[768*1024];
static float channel_scale[13][1024];
static int8_t code8(float v){
    return (int8_t)fmaxf(-127,fminf(127,roundf(v)));
}
// Preserve scalar division and ties-away rounding. A reciprocal multiply
// can change a single quantized weight and thus the whole detection head.
static float peak8(const float *p,int n){
    float32x4_t high=vdupq_n_f32(0);
    int i=0;
    for(;i+4<=n;i+=4)high=vmaxq_f32(high,vabsq_f32(vld1q_f32(p+i)));
    float max=vmaxvq_f32(high);
    for(;i<n;i++)max=fmaxf(max,fabsf(p[i]));
    return max;
}
static void pack8(int8_t *dst,const float *src,float step,int n){
    float32x4_t scale=vdupq_n_f32(step);
    int i=0;
    for(;i+8<=n;i+=8){
        int32x4_t lo=vcvtaq_s32_f32(vdivq_f32(vld1q_f32(src+i),scale));
        int32x4_t hi=vcvtaq_s32_f32(vdivq_f32(vld1q_f32(src+i+4),scale));
        int8x8_t q=vqmovn_s16(vcombine_s16(vqmovn_s32(lo),vqmovn_s32(hi)));
        vst1_s8(dst+i,vmax_s8(q,vdup_n_s8(-127)));
    }
    for(;i<n;i++)dst[i]=code8(src[i]/step);
}
static void quant_conv(Map a,Map y,const float *w,int f,float *bias,float *scale,float *mean){
    int c=a.c,k=c*f*f,n=y.c,d=a.d,m=d*a.h,N=n<64?64:(n+31)&~31;
    float max=peak8(a.p,m*c);
    int spatial=f==3;
    float sx=max?max/127:1;
    int pitch=d+f-1;
    int8_t *pixels=calloc((size_t)pitch*(a.h+f-1),c);
    int32_t *acc=k>768?calloc((size_t)m*n,4):NULL;
    if(!pixels||(!acc&&k>768))exit(2);
    for(int i=0;i<a.h;i++)
        pack8(pixels+((i+f/2)*pitch+f/2)*c,a.p+i*d*c,sx,d*c);
    float *sw=channel_scale[layers],mult[1024];
    for(int j=0;j<n;j++){
        if(w){
            float peak=peak8(w+j*k,k);
            sw[j]=peak?peak/127:1;
        }
        mult[j]=sx*sw[j];
        if(n!=255){bias[j]-=scale[j]*mean[j];mult[j]*=scale[j];}
    }
    for(int off=0;off<k;off+=768){
        int kk=k-off<768?k-off:768;
        int K=(kk+63)&~63,tile=131072/K;
        if(tile>1024)tile=1024;
        if(tile*N>262144)tile=262144/N;
        tile&=~3;
        if(dma.dual)tile*=2;
        int8_t *packed=cached_w;
        if(w){
            memset(packed,0,K*N);
            // Move the permutation from every image window to one weight row.
            int order[768];
            for(int t=0;t<kk;t++)order[t]=(off+t)%c*9+(off+t)/c;
            for(int j=0;j<n;j++){
                float tmp[768];
                const float *src=w+j*k;
                if(spatial)for(int t=0;t<kk;t++)tmp[t]=src[order[t]];
                for(int t=0;t<kk;t+=32)
                    pack8(packed+i8w(K,j,t),(spatial?tmp:src+off)+t,sw[j],kk-t<32?kk-t:32);
            }
        }
        uint32_t wo;
        if(a1_dma_weight(&dma,packed,K*N,&wo))exit(2);
        int index[768];
        for(int t=0;t<kk;t++){
            int z=off+t;
            index[t]=spatial?((z/c/f)*pitch+z/c%f)*c+z%c:z;
        }
        for(int start=0;start<m;start+=tile){
            int r=m-start<tile?m-start:tile,R=(r+3)&~3;
            // Columns are stored in groups of 32 in both W and Y. Narrow
            // layers use independent row cubes when there are enough rows.
            int top=dma.dual&&R>tile/2?tile/2:R;
            int left=dma.dual&&top==R&&N>=128?(N/64)*32:N;
            int8_t *dst=cached_x;
            if(R!=r||K!=kk)memset(dst,0,R*K);
            for(int t=0;t<kk;t+=16){
                for(int i=0;i<r;i++){
                    const int8_t *src=pixels+(((start+i)/d)*pitch+(start+i)%d)*c;
                    int8_t *to=i<top?dst+i8x(top,i,t):dst+top*K+i8x(R-top,i-top,t);
                    if(c!=3)memcpy(to,src+index[t],16);
                    else if(!t){
                        memcpy(to,src,9);memcpy(to+9,src+pitch*3,7);
                    }else{
                        memcpy(to,src+pitch*3+7,2);memcpy(to+2,src+pitch*6,9);
                    }
                }
            }
            memcpy(A1_INPUT(&dma),dst,R*K);
            struct onpu_tile req[2]={{top,K,left,0,wo,A1_Y}};
            if(left<N){
                req[1]=(struct onpu_tile){R,K,N-left,0,wo+K*left,A1_Y+4*R*left};
                dma.cols++;
            }else if(top<R){
                req[1]=(struct onpu_tile){R-top,K,N,top*K,wo,A1_Y+4*top*N};
                dma.rows++;
            }
            if(a1_quant_run(&dma,8,req,1+(left<N||top<R)))exit(2);
            int32_t *raw=cached_y;
            if(n<64){
                for(int base=0;base<R;){
                    int size=base?R-top:top;
                    memcpy(raw+base*N,A1_OUTPUT(&dma)+base*N,4*size*32);
                    base+=size;
                }
            }else memcpy(raw,A1_OUTPUT(&dma),4*R*N);
            for(int i=0;i<r;i++)for(int j=0;j<n;j+=16){
                int at=(start+i)*n+j;
                unsigned idx=i<top?i8y(top,i,j):top*N+i8y(R-top,i-top,j);
                int plane=4*(i<top?top:R-top);
                int len=n-j<16?n-j:16;
                int u=0;
                for(;u+4<=len;u+=4){
                    int32x4_t v=vld1q_s32(raw+idx+plane*(u/4));
                    if(off)v=vaddq_s32(v,vld1q_s32(acc+at+u));
                    if(off+kk<k)vst1q_s32(acc+at+u,v);
                    else{
                        float32x4_t x=vfmaq_f32(vld1q_f32(bias+j+u),vcvtq_f32_s32(v),vld1q_f32(mult+j+u));
                        if(vminvq_u32(vcltq_f32(vabsq_f32(x),vdupq_n_f32(INFINITY)))==0)exit(2);
                        if(n!=255)x=vbslq_f32(vcltzq_f32(x),vmulq_n_f32(x,.1f),x);
                        vst1q_f32(y.p+at+u,x);
                    }
                }
                for(;u<len;u++){
                    int32_t v=raw[idx+plane*(u/4)+u%4]+(off?acc[at+u]:0);
                    if(off+kk<k)acc[at+u]=v;
                    else{
                        float x=v*mult[j+u]+bias[j+u];
                        if(!isfinite(x))exit(2);
                        y.p[at+u]=(n!=255&&x<0)?x*.1f:x;
                    }
                }
            }
        }
    }
    free(acc);free(pixels);
}
