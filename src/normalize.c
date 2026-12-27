// SPDX-License-Identifier: MIT
#include "inference.h"
#include "a1.h"
#include <math.h>
#include <stdlib.h>

// FP16 inputs, FP32 accumulation. Scale each row before conversion.
// Tiling the Gram matrix avoids an R x R allocation for long sequences.
int a1_normalize(A1Norm op,unsigned rows,unsigned cols,float eps,
                 const float *x,const float *gain,const float *bias,float *y){
    if(!rows||!cols||rows>1048576||cols>2048||rows*cols>16777216||
       !x||!y||!isfinite(eps)||eps<=0||(unsigned)op>A1N_RMS||
       (op==A1N_SOFTMAX&&(gain||bias)))return -1;
    enum { B=16 };
    float *tmp=malloc(sizeof(float)*(2*B+1)*cols);
    if(!tmp)return -1;
    float *w=tmp+B*cols,*ones=w+B*cols;
    for(unsigned j=0;j<cols;j++)ones[j]=1;
    int calls=0;
    for(unsigned base=0;base<rows;base+=B){
        unsigned m=rows-base<B?rows-base:B;
        float sums[B],gram[B*B];
        const float *src=x+base*cols;
        for(unsigned i=0;i<m;i++){
            float pivot=src[i*cols],peak=0;
            for(unsigned j=0;j<cols;j++){
                float v=src[i*cols+j];
                if(!isfinite(v))goto bad;
                if(op==A1N_SOFTMAX)pivot=fmaxf(pivot,v);
            }
            if(op==A1N_RMS)pivot=0;
            for(unsigned j=0;j<cols;j++){
                float d=src[i*cols+j]-pivot;
                float v=op==A1N_SOFTMAX?expf(d):d;
                if(!isfinite(v))goto bad;
                tmp[i*cols+j]=v;peak=fmaxf(peak,fabsf(v));
            }
            // Shift LayerNorm by its first value before the hardware sum.
            if(op==A1N_LAYER&&peak>0)
                for(unsigned j=0;j<cols;j++)tmp[i*cols+j]/=peak;
            sums[i]=peak;
        }
        float reduce[B];
        if(op!=A1N_RMS){
            if(a1_mm(m,cols,1,tmp,ones,reduce))goto bad;
            calls++;
        }
        if(op!=A1N_SOFTMAX){
            for(unsigned i=0;i<m;i++){
                float peak=0;
                for(unsigned j=0;j<cols;j++){
                    float v=tmp[i*cols+j];
                    if(op==A1N_LAYER)v=(v-reduce[i]/cols)*sums[i];
                    if(!isfinite(v))goto bad;
                    tmp[i*cols+j]=v;
                    peak=fmaxf(peak,fabsf(v));
                }
                sums[i]=peak;
                for(unsigned j=0;j<cols;j++){
                    float v=peak?tmp[i*cols+j]/peak:0;
                    w[j*m+i]=tmp[i*cols+j]=v;
                }
            }
            if(a1_mm(m,cols,m,tmp,w,gram))goto bad;
            calls++;
        }
        for(unsigned i=0;i<m;i++){
            double peak=sums[i];
            double factor=op==A1N_SOFTMAX?1.0/reduce[i]:
                peak/sqrt(peak*peak*gram[i*m+i]/cols+eps);
            for(unsigned j=0;j<cols;j++){
                float v=tmp[i*cols+j]*factor;
                if(gain)v*=gain[j];
                if(bias)v+=bias[j];
                if(!isfinite(v))goto bad;
                y[(base+i)*cols+j]=v;
            }
        }
    }
    free(tmp);return calls;
bad:
    free(tmp);return -1;
}
