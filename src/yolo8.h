// SPDX-License-Identifier: MIT
// Included by yolo.c. Quantize each feature map once before window gathering.
// The complete dot fits in int32 (max K=9216). Fold BN into the channel
// scale/bias and apply leaky ReLU as the final slice is written.
#pragma once
#include "cube.h"
#include <sys/ioctl.h>
// Avoid repeated strided loads from the uncached coherent output mapping.
static int32_t cached_y[2*262144];
static int8_t cached_x[262144];
static int8_t cached_w[768*1024];
static float channel_scale[13][1024];
static int8_t code8(float v){
    return (int8_t)fmaxf(-127,fminf(127,roundf(v)));
}
static void quant_conv(Map a,Map y,const float *w,int f,float *bias,float *scale,float *mean){
    int c=a.c,k=c*f*f,n=y.c,d=a.d,m=d*a.h,N=n<64?64:(n+31)&~31;
    float max=0;
    for(int i=0;i<m*c;i++)max=fmaxf(max,fabsf(a.p[i]));
    float sx=max?max/127:1;
    int pitch=d+f-1;
    int8_t *pixels=calloc((size_t)pitch*(a.h+f-1),c);
    int32_t *acc=k>768?calloc((size_t)m*n,4):NULL;
    if(!pixels||(!acc&&k>768))exit(2);
    for(int i=0;i<a.h;i++)for(int j=0;j<d*c;j++)
        pixels[((i+f/2)*pitch+f/2)*c+j]=code8(a.p[i*d*c+j]/sx);
    float *sw=channel_scale[layers],mult[1024];
    for(int j=0;j<n;j++){
        if(w){
            float peak=0;
            for(int t=0;t<k;t++)peak=fmaxf(peak,fabsf(w[j*k+t]));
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
            for(int j=0;j<n;j++)for(int t=0;t<kk;t++)
                packed[i8w(K,j,t)]=code8(w[j*k+off+t]/sw[j]);
        }
        uint32_t wo;
        if(a1_dma_weight(&dma,packed,K*N,&wo))exit(2);
        int index[768];
        for(int t=0;t<kk;t++){
            int z=off+t;
            index[t]=((z/f%f)*pitch+z%f)*c+z/(f*f);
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
                int len=kk-t<16?kk-t:16;
                for(int i=0;i<r;i++){
                    const int8_t *src=pixels+(((start+i)/d)*pitch+(start+i)%d)*c;
                    int8_t *to=i<top?dst+i8x(top,i,t):dst+top*K+i8x(R-top,i-top,t);
                    if(f==1)memcpy(to,src+off+t,len);
                    else for(int z=0;z<len;z++)to[z]=src[index[t+z]];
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
            memcpy(raw,A1_OUTPUT(&dma),4*R*N);
            for(int i=0;i<r;i++)for(int j=0;j<n;j+=16){
                int at=(start+i)*n+j;
                unsigned idx=i<top?i8y(top,i,j):top*N+i8y(R-top,i-top,j);
                int plane=4*(i<top?top:R-top);
                int len=n-j<16?n-j:16;
                for(int u=0;u<len;u++){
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
