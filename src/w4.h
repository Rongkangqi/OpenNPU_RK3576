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
static int narrow4(int m,int k,int n,const float *a,float *out){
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

// Join adjacent output tiles without regrouping K. The file is still
// [tile][group][scale|codes]. Only the immutable DMA copy is reordered.
static int dense4(int m,int k,int n,const float *a,float *out){
    if(!a1_quant_dual(&dma)||getenv("A1_W4_NARROW"))return narrow4(m,k,n,a,out);
    enum { WIDTH=2*TILE };
    static unsigned char packed[WIDTH*64];
    float result[2*WIDTH];
    __fp16 *x4=A1_INPUT(&dma);
    int groups=k/128;
    for(int j=0;j<n;j+=WIDTH){
        int cols=min(WIDTH,n-j),lo=min(TILE,cols),hi=cols-lo;
        const unsigned char *p=take((size_t)cols*groups*68);
        const unsigned char *next=p+lo*groups*68;
        for(int g=0;g<groups;g+=2){
            int count=min(2,groups-g);
            struct onpu_tile t[2];
            const float *scale[2][2];
            for(int l=0;l<count;l++){
                const unsigned char *first=p+(g+l)*lo*68;
                const unsigned char *second=next+(g+l)*hi*68;
                scale[l][0]=(const float *)first;
                scale[l][1]=(const float *)second;
                const void *codes=first+lo*4;
                if(hi&&dma.cursor==dma.tiles){
                    memcpy(packed,codes,lo*64);
                    memcpy(packed+lo*64,second+hi*4,hi*64);
                    codes=packed;
                }
                uint32_t w;
                if(a1_dma_weight(&dma,codes,cols*64,&w))return -1;
                t[l]=(struct onpu_tile){1,128,cols,l*256,w,A1_Y+l*cols*4};
            }
            for(int i=0;i<m;i++){
                for(int z=0;z<count*128;z++){
                    float v=a[i*k+128*g+z];
                    if(!isfinite(v)||fabsf(v)>65504)return -1;
                    x4[z]=v;
                }
                if(a1_quant_run(&dma,4,t,count))return -1;
                w4_jobs+=count;
                memcpy(result,A1_OUTPUT(&dma),count*cols*4);
                for(int l=0;l<count;l++)for(int part=0;part<=!!hi;part++){
                    int start=part?lo:0;
                    float *dst=out+i*n+j+start;
                    const float *src=result+l*cols+start;
                    for(int u=0;u<(part?hi:lo);u++){
                        float v=src[u]*scale[l][part][u];
                        if(!isfinite(v))return -1;
                        dst[u]=(g||l)?dst[u]+v:v;
                    }
                }
            }
        }
    }
    return 0;
}
