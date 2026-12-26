// SPDX-License-Identifier: MIT
#include "../src/plan.h"
#include "../src/a1.h"
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <time.h>
#include <math.h>
enum {M=16,K=512,N=256,REPS=100};
static float w[2][K*N],x[2][M*K],y[2][M*N],ref[2][M*N];
static double ms(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1000.+t.tv_nsec/1e6;
}
static int check(int c,int flip){
    for(unsigned i=0;i<M*N;i++)if(!isfinite(y[c][i])||y[c][i]!=(flip?-ref[c][i]:ref[c][i])){
        printf("core=%d i=%u got=%g ref=%g flip=%d FAIL\n",c,i,y[c][i],ref[c][i],flip);
        return 1;
    }
    return 0;
}
int dual_demo(void){
    A1Plan *p[2]={0};
    int rc=1;
    uint32_t seed=7;
    for(int c=0;c<2;c++){
        for(unsigned i=0;i<K*N;i++){seed=1664525*seed+1013904223;w[c][i]=((int)(seed>>28)-8)/8.f;}
        for(unsigned i=0;i<M*K;i++){seed=1664525*seed+1013904223;x[c][i]=((int)(seed>>28)-8)/8.f;}
        for(unsigned i=0;i<M;i++)for(unsigned j=0;j<N;j++){
            float sum=0;
            for(unsigned z=0;z<K;z++)sum+=x[c][i*K+z]*w[c][z*N+j];
            ref[c][i*N+j]=sum;
        }
        p[c]=a1_plan_new(M,K,N,w[c],c);
        if(!p[c]||a1_plan_run(p[c],M,x[c],y[c])||check(c,0))goto done;
        printf("core=%d cold PASS\n",c);
    }
    double start=ms();
    for(int r=0;r<10;r++)
        if(a1_mm(M,K,N,x[0],w[0],y[0])||check(0,0))goto done;
    double cold=ms()-start;
    start=ms();
    for(int r=0;r<10;r++)
        if(a1_plan_run(p[0],M,x[0],y[0])||check(0,0))goto done;
    printf("10 calls core0 recreate_ms=%.3f cached_ms=%.3f\n",cold,ms()-start);
    start=ms();
    for(int r=0;r<REPS;r++){
        for(int c=0;c<2;c++)for(unsigned i=0;i<M*K;i++)x[c][i]=-x[c][i];
        if(a1_plan_start(p[0],M,x[0],y[0])||a1_plan_start(p[1],M,x[1],y[1]))goto done;
        if(!a1_plan_start(p[0],M,x[0],y[0]))goto done;
        if(a1_plan_wait(p[0])||a1_plan_wait(p[1])||check(0,!(r%2))||check(1,!(r%2)))goto done;
    }
    if(!a1_plan_wait(p[0])||!a1_plan_start(p[1],M+1,x[1],y[1]))goto done;
    printf("async pairs=%d shape=%dx%dx%d checked=%d elapsed_ms=%.3f PASS\n",REPS,M,K,N,
           REPS*2*M*N,ms()-start);
    rc=0;
done:
    a1_plan_free(p[0]);a1_plan_free(p[1]);return rc;
}
