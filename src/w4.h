// SPDX-License-Identifier: MIT
// One scale per 128 input channels per output. The W4 hardware consumes two
// signed nibbles per byte and returns FP32 dot products before rescaling.
#pragma once
#include <sys/ioctl.h>
static int w4;
static unsigned w4_jobs;
static void embedding4(const unsigned char *p,int id,float *out){
    p+=id*(D/128)*68;
    for(int g=0;g<D/128;g++,p+=68){
        float scale;
        memcpy(&scale,p,4);
        for(int z=0;z<128;z++){
            int q=(p[4+z/2]>>(4*(z%2)))&15;
            *out++=scale*(q>=8?q-16:q);
        }
    }
}
static int dense4(int m,int k,int n,const float *a,float *out){
    __fp16 *x4=A1_INPUT(&dma);
    // Adjacent groups are independent integer-weight dot products. Keep
    // their scales separate and accumulate in the original group order.
    int lanes=a1_quant_dual(&dma)?2:1;
    float y4[2*TILE];
    for(int j=0;j<n;j+=TILE){
        int cols=min(TILE,n-j);
        for(int z=0;z<k;z+=128*lanes){
            int count=min(lanes,(k-z)/128);
            const float *scale[2];
            struct onpu_tile tile[2];
            for(int lane=0;lane<count;lane++){
                scale[lane]=take(cols*4);
                uint32_t offset;
                if(a1_dma_weight(&dma,take(cols*64),cols*64,&offset))return -1;
                tile[lane]=(struct onpu_tile){1,128,cols,lane*256,offset,A1_Y+lane*cols*4};
            }
            for(int i=0;i<m;i++){
                for(int t=0;t<128*count;t++){
                    float value=a[i*k+z+t];
                    if(!isfinite(value)||fabsf(value)>65504)return -1;
                    x4[t]=value;
                }
                if(a1_quant_run(&dma,4,tile,count))return -1;
                w4_jobs+=count;
                memcpy(y4,A1_OUTPUT(&dma),count*cols*4);
                for(int lane=0;lane<count;lane++)for(int t=0;t<cols;t++){
                    float v=y4[lane*cols+t]*scale[lane][t],*p=out+i*n+j+t;
                    if(!isfinite(v))return -1;
                    *p=(z||lane)?*p+v:v;
                }
            }
        }
    }
    return 0;
}
