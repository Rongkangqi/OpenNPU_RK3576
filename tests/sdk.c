// SPDX-License-Identifier: MIT
#include "inference.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#define OK(cond) do{if(!(cond)){fprintf(stderr,"FAIL line=%d\n",__LINE__);exit(2);}}while(0)
static double now(void){
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1e3+t.tv_nsec*1e-6;
}
static void norm_check(int op,int m,int k){
    float x[32*1024],y[32*1024],gain[1024],bias[1024];
    for(int j=0;j<k;j++){gain[j]=1+j%7*.1f;bias[j]=j%4*.05f;}
    for(int i=0;i<m*k;i++)x[i]=i<k?0:i<2*k?12345.f:
        sinf(i*.0031f)*4+i%17*.001f+(i/k==2?1000.f:0);
    int calls=a1_normalize(op,m,k,1e-5f,x,op?gain:NULL,op?bias:NULL,y);
    OK(calls>0);
    double err=0;
    for(int i=0;i<m;i++){
        double pivot=op?0:-INFINITY,s=0;
        for(int j=0;j<k;j++){
            double v=x[i*k+j];
            if(!op)pivot=fmax(pivot,v);
            if(op==1)pivot+=v/k;
        }
        for(int j=0;j<k;j++){
            double v=x[i*k+j]-pivot;
            s+=op?v*v:exp(v);
        }
        for(int j=0;j<k;j++){
            double v=x[i*k+j]-pivot;
            double ref=op?v/sqrt(s/k+1e-5)*gain[j]+bias[j]:exp(v)/s;
            OK(isfinite(y[i*k+j]));
            err=fmax(err,fabs(ref-y[i*k+j]));
        }
    }
    printf("NORM op=%d m=%d k=%d calls=%d max_abs=%.8f\n",op,m,k,calls,err);
    OK(err<(op?.006:.001));
}
enum { M=128,K=256,N=256,R=48 };
static float w[K*N],x[M*K],out[M*N],reference[R][M*N];
static unsigned char image[M*K];
static void prepare(int t){
    // CPU preprocessing: map an 8-bit frame into log intensity.
    for(int i=0;i<M*K;i++)x[i]=log1pf(image[(i+t)%(M*K)]/255.f);
}
static double pipeline(int depth){
    A1Queue *q=a1q_open(M,K,N,16,depth,w);
    OK(q);
    uint64_t tag;
    OK(a1q_take(q,out,&tag,0)==1);
    int submitted=0,ready=0;
    double start=now();
    for(int i=0;i<R;i++){
        while(submitted<R&&submitted-i<depth){
            prepare(submitted);
            OK(!a1q_submit(q,x,submitted));submitted++;
        }
        if(!i)OK(a1q_submit(q,x,900)==1);
        int rc=a1q_take(q,out,&tag,0);
        if(rc==1)rc=a1q_take(q,out,&tag,1);else ready++;
        OK(!rc&&tag==(unsigned)i);
        if(depth==1)memcpy(reference[i],out,sizeof out);
        else OK(!memcmp(reference[i],out,sizeof out));
    }
    double ms=now()-start;
    printf("PIPE depth=%d frames=%d ready=%d ms=%.3f\n",depth,R,ready,ms);
    a1q_close(q);return ms;
}
int main(void){
    for(int op=0;op<3;op++){
        norm_check(op,7,65);norm_check(op,19,896);norm_check(op,32,1024);
    }
    for(int i=0;i<K;i++)w[i*N+i]=1;
    for(int i=0;i<M*K;i++)image[i]=(i*7+i/549)&255;
    for(int i=0;i<4;i++){
        if(i%2==0){pipeline(1);pipeline(3);}
        else{pipeline(3);pipeline(1);}
    }
    for(int bits=4;bits<=16;bits*=2){
        A1Queue *q=a1q_open(4,K,N,bits,2,w);
        OK(q);
        uint64_t tag;
        x[0]=NAN;
        OK(!a1q_submit(q,x,1));
        for(int j=0;j<4*K;j++)x[j]=j%3-1;
        OK(!a1q_submit(q,x,2));
        memset(x,0,sizeof x);
        OK(a1q_take(q,out,&tag,1)==-1&&tag==1);
        OK(!a1q_take(q,out,&tag,1)&&tag==2);
        for(int j=0;j<4*N;j++)OK(fabsf(out[j]-(j%3-1))<.0001f);
        OK(!a1q_submit(q,x,3)); // closing drains a pending job
        a1q_close(q);
    }
    puts("SDK_PASS");
}
