// SPDX-License-Identifier: MIT
#include "tensor.h"
#include "a1.h"
#include "quant.h"
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

// Non-overlapping dense storage, optionally permuted. No zero-stride mutable views.
static size_t elements(A1Tensor t){
    if(!t.p||!t.rank||t.rank>A1_RANK||t.capacity>SIZE_MAX/sizeof(float))return 0;
    size_t n=1;
    unsigned axes=0;
    for(unsigned k=0;k<t.rank;k++){
        unsigned i=0;
        // Size-one dimensions do not consume storage and can share strides.
        for(;i<t.rank;i++)if(!(axes>>i&1)&&t.dim[i]==1)break;
        if(i==t.rank)for(i=0;i<t.rank;i++)if(!(axes>>i&1)&&t.stride[i]==n)break;
        if(i==t.rank||!t.dim[i]||t.dim[i]>t.capacity/n)return 0;
        axes|=1u<<i;n*=t.dim[i];
    }
    return n;
}
static int dense(A1Tensor t){
    if(!elements(t))return 0;
    size_t s=1;
    for(unsigned k=t.rank;k-- >0;){
        if(t.dim[k]>1&&t.stride[k]!=s)return 0;
        s*=t.dim[k];
    }
    return 1;
}
static int same(A1Tensor a,A1Tensor b){
    return a.rank==b.rank && !memcmp(a.dim,b.dim,a.rank*sizeof(size_t));
}
static int overlaps(A1Tensor a,A1Tensor b){
    uintptr_t x=(uintptr_t)a.p,y=(uintptr_t)b.p;
    return x<=y ? y-x<elements(a)*sizeof(float) : x-y<elements(b)*sizeof(float);
}
int a1_view(A1Tensor *out,float *p,size_t cap,unsigned rank,const size_t *dim){
    if(!p||!out||!dim||!rank||rank>A1_RANK||cap>SIZE_MAX/sizeof(float))return -1;
    A1Tensor t={.p=p,.capacity=cap,.rank=rank};
    size_t n=1;
    for(unsigned i=rank;i-- >0;){
        if(!dim[i]||dim[i]>cap/n)return -1;
        t.stride[i]=n;t.dim[i]=dim[i];n*=dim[i];
    }
    *out=t;return 0;
}
int a1_reshape(A1Tensor *out,A1Tensor t,unsigned rank,const size_t *d){
    A1Tensor v;
    if(!out||!dense(t)||a1_view(&v,t.p,t.capacity,rank,d)||elements(v)!=elements(t))return -1;
    *out=v;return 0;
}
int a1_swap_axes(A1Tensor *out,A1Tensor t,unsigned i,unsigned j){
    if(!out||!elements(t)||i>=t.rank||j>=t.rank)return -1;
    *out=t;
    out->dim[i]=t.dim[j];out->stride[i]=t.stride[j];
    out->dim[j]=t.dim[i];out->stride[j]=t.stride[i];return 0;
}
static size_t addr(A1Tensor t,size_t i){
    size_t off=0;
    for(unsigned k=t.rank;k-- >0;){
        off+=i%t.dim[k]*t.stride[k];
        i/=t.dim[k];
    }
    return off;
}
int a1_copy(A1Tensor out,A1Tensor t){
    size_t n=elements(t);
    if(!n||!dense(out)||!same(out,t)||overlaps(out,t))return -1;
    for(size_t i=0;i<n;i++)out.p[i]=t.p[addr(t,i)];
    return 0;
}
int a1_binary(A1Tensor out,A1Tensor a,A1Tensor b,A1Op op){
    if(!dense(out)||!elements(a)||!elements(b)||overlaps(out,a)||overlaps(out,b)||
       (op!=A1_ADD&&op!=A1_MUL)||out.rank!=(a.rank>b.rank?a.rank:b.rank))return -1;
    size_t sa[A1_RANK]={0},sb[A1_RANK]={0};
    for(unsigned d=0;d<out.rank;d++){
        int i=(int)d+(int)a.rank-(int)out.rank,j=(int)d+(int)b.rank-(int)out.rank;
        size_t m=i<0?1:a.dim[i],n=j<0?1:b.dim[j];
        if((m!=n&&m!=1&&n!=1)||out.dim[d]!=(m>n?m:n))return -1;
        if(m!=1)sa[d]=a.stride[i];
        if(n!=1)sb[d]=b.stride[j];
    }
    size_t len=elements(out);
    for(size_t l=0;l<len;l++){
        size_t x=0,y=0,r=l;
        for(unsigned d=out.rank;d-- >0;){
            size_t idx=r%out.dim[d];r/=out.dim[d];
            x+=sa[d]*idx;y+=sb[d]*idx;
        }
        out.p[l]=op==A1_ADD?a.p[x]+b.p[y]:a.p[x]*b.p[y];
    }
    return 0;
}
int a1_unary(A1Tensor out,A1Tensor t,A1Op op,float eps){
    if(!dense(out)||!elements(t)||!same(out,t)||overlaps(out,t)||
       op<A1_RELU||op>A1_RMSNORM||(op==A1_RMSNORM&&(!(eps>0)||!isfinite(eps))))return -1;
    size_t n=elements(t),w=t.dim[t.rank-1];
    for(size_t row=0;row<n;row+=w){
        float peak=-INFINITY;
        double ss=0;
        for(size_t j=row;j<row+w;j++){
            float v=t.p[addr(t,j)];
            if(!isfinite(v))return -1;
            out.p[j]=v;peak=fmaxf(peak,v);
            if(op==A1_RMSNORM)ss+=(double)v*v;
        }
        if(op==A1_SOFTMAX)for(size_t j=row;j<row+w;j++){
            out.p[j]=expf(out.p[j]-peak);ss+=out.p[j];
        }
        double divisor=op==A1_RMSNORM?sqrt(ss/w+eps):ss;
        for(size_t j=row;j<row+w;j++){
            float v=out.p[j];
            if(op==A1_RELU)out.p[j]=fmaxf(v,0);
            else if(op==A1_SILU)out.p[j]=v/(1+expf(-v));
            else out.p[j]=(float)(v/divisor);
        }
    }
    return 0;
}
static float *materialize(A1Tensor t){
    if(dense(t))return t.p;
    size_t n=elements(t);
    float *p=malloc(n*sizeof(float));
    if(p)for(size_t i=0;i<n;i++)p[i]=t.p[addr(t,i)];
    return p;
}
int a1_matmul(A1Tensor out,A1Tensor a,A1Tensor b,A1Backend backend){
    if(out.rank!=2||a.rank!=2||b.rank!=2||!dense(out)||!elements(a)||!elements(b)||
       overlaps(out,a)||overlaps(out,b)||a.dim[1]!=b.dim[0]||out.dim[0]!=a.dim[0]||
       out.dim[1]!=b.dim[1]||backend<A1_CPU||backend>A1_W4A16)return -1;
    size_t m=a.dim[0],k=a.dim[1],n=b.dim[1];
    if(backend!=A1_CPU&&(m>2048||n>2048||k>2048))return -1;
    float *x=materialize(a),*y=materialize(b);
    int rc=-1;
    if(x&&y){
        if(backend==A1_CPU){
            for(size_t i=0;i<m;i++)for(size_t j=0;j<n;j++){
                double sum=0;
                for(size_t z=0;z<k;z++)sum+=(double)x[i*k+z]*y[z*n+j];
                out.p[i*n+j]=(float)sum;
            }
            rc=0;
        }else if(backend==A1_FP16)rc=a1_mm(m,k,n,x,y,out.p);
        else rc=a1_qmm(m,k,n,backend==A1_W8A8?8:4,x,y,out.p);
    }
    if(x!=a.p)free(x);
    if(y!=b.p)free(y);
    return rc;
}
