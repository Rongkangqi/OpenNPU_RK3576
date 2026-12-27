// SPDX-License-Identifier: MIT
// Included only by the independent tensor backend.
#pragma once
#include "dma.h"
#include "cube.h"
static int mapped_qmm(unsigned m,unsigned k,unsigned n,unsigned K,unsigned N,int bits,
                      const float *x,const int8_t *q,const float *sw,float *y,int mode){
    A1Dma d;
    if(a1_dma_init(&d,mode==2))return -1;
    int dual=a1_quant_dual(&d),rc=-1;
    unsigned char *weight=(void*)A1_WEIGHT(&d);
    if(bits==4){
        memset(weight,0,K*N/2);
        for(unsigned j=0;j<N;j++)for(unsigned z=0;z<K;z++){
            unsigned off=((j/16*(K/32)+z/32)*16+j%16)*32+z%32;
            weight[off/2]|=(q[z*N+j]&15)<<(4*(off%2));
        }
        for(unsigned i=0;i<m;){
            unsigned rows=dual&&i+1<m?2:1;
            __fp16 *input=A1_INPUT(&d);
            for(unsigned l=0;l<rows;l++)for(unsigned z=0;z<K;z++){
                float v=z<k?x[(i+l)*k+z]:0;
                if(!isfinite(v)||fabsf(v)>65504)goto done;
                input[l*K+z]=v;
            }
            struct onpu_tile t[2]={{1,K,N,0,A1_W,A1_Y}};
            unsigned count=rows;
            if(rows==2){
                t[1]=(struct onpu_tile){1,K,N,2*K,A1_W,A1_Y+4*N};
            }else if(dual&&N>=128){
                unsigned left=N/64*32;
                t[0].n=left;
                t[1]=(struct onpu_tile){1,K,N-left,0,A1_W+K*left/2,A1_Y+4*left};
                count=2;
            }
            if(a1_quant_run(&d,4,t,count))goto done;
            for(unsigned l=0;l<rows;l++)for(unsigned j=0;j<n;j++){
                float v=A1_OUTPUT(&d)[l*N+j]*sw[j];
                if(!isfinite(v))goto done;
                y[(i+l)*n+j]=v;
            }
            i+=rows;
        }
    }else{
        // Accumulate K slices as int32 before the single final scale.
        float sx[2048];
        for(unsigned i=0;i<m;i++)if(!((sx[i]=scale_for(x+i*k,k,1,127))>0))goto done;
        for(unsigned first=0;first<N;){
            unsigned width=N-first;
            if(width>1024&&!dual)width=width==1056?992:1024;
            unsigned left=dual&&width>=128?width/64*32:width;
            // When N/32 is odd, the right tile has 32 more columns.
            unsigned widest=width-left>left?width-left:left;
            unsigned block=262144/widest;
            if(block>131072/(K<768?K:768))block=131072/(K<768?K:768);
            if(block>1024)block=1024;
            block&=~3u;
            int32_t *sums=malloc(4*block*width);
            if(!sums)goto done;
            for(unsigned row=0;row<m;row+=block){
                unsigned rows=m-row<block?m-row:block,R=(rows+3)&~3u;
                unsigned top=dual&&left==width&&R>=8?(R/8)*4:R;
                memset(sums,0,4*R*width);
                for(unsigned off=0;off<K;off+=768){
                    unsigned depth=K-off<768?K-off:768;
                    for(unsigned j=0;j<width;j++)for(unsigned z=0;z<depth;z++)
                        weight[i8w(depth,j,z)]=q[(off+z)*N+first+j];
                    int8_t *in=(void*)A1_INPUT(&d);
                    memset(in,0,R*depth);
                    for(unsigned i=0;i<rows;i++)for(unsigned z=0;z<depth&&off+z<k;z++){
                        unsigned ix=i<top?i8x(top,i,z):top*depth+i8x(R-top,i-top,z);
                        in[ix]=(int8_t)roundf(x[(row+i)*k+off+z]/sx[row+i]);
                    }
                    struct onpu_tile t[2]={{top,depth,left,0,A1_W,A1_Y}};
                    if(left<width)t[1]=(struct onpu_tile){R,depth,width-left,0,A1_W+depth*left,A1_Y+4*R*left};
                    if(top<R)t[1]=(struct onpu_tile){R-top,depth,width,top*depth,A1_W,A1_Y+4*top*width};
                    if(a1_quant_run(&d,8,t,1+(left<width||top<R))){free(sums);goto done;}
                    int32_t *raw=(void*)A1_OUTPUT(&d);
                    for(unsigned i=0;i<R*width;i++)sums[i]+=raw[i];
                }
                for(unsigned i=0;i<rows;i++)for(unsigned j=0;j<width&&first+j<n;j++){
                    unsigned ix=i<top?i8y(top,i,j):top*width+i8y(R-top,i-top,j);
                    float v=sums[ix]*sx[row+i]*sw[first+j];
                    if(!isfinite(v)){free(sums);goto done;}
                    y[(row+i)*n+first+j]=v;
                }
            }
            free(sums);
            first+=width;
        }
    }
    rc=0;
done:
    a1_dma_close(&d);
    return rc;
}
