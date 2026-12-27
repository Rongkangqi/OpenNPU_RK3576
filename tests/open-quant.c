// SPDX-License-Identifier: MIT
// Native INT8 and INT4 jobs. Compare every lane and every output against CPU.
#include "cube.h"
#include "dma.h"
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failed at %d errno=%d\n",__LINE__,errno);exit(1);}}while(0)
static double now(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec+t.tv_nsec*1e-9;
}
static int weight(int lane,int j,int z,int bits){
    int w=(j*13+z*71+j*z+lane*5)%(1<<bits);
    return w-(1<<(bits-1));
}
static int input(int lane,int i,int z){
    return (i*37+lane*17+z*29+i*z)%237-118;
}
static void run(A1Dma *d,int bits,int m,int k,int n){
    struct onpu_direct req={.count=2};
    unsigned long pair=bits==8?ONPU_I8_PAIR:ONPU_W4_PAIR;
    unsigned long one=bits==8?ONPU_I8_MM:ONPU_W4_MM;
    unsigned char *base=d->map[0];
    for(int l=0;l<2;l++){
        struct onpu_tile t={m,k,n,l*262144,A1_W+l*2097152,A1_Y+l*2097152};
        req.tile[l]=t;
        for(int i=0;i<m;i++)for(int z=0;z<k;z++){
            int v=input(l,i,z);
            if(bits==8)base[t.x+i8x(m,i,z)]=(uint8_t)v;
            else ((__fp16*)(base+t.x))[z]=v/32.f;
        }
        memset(base+t.w,0,k*n*bits/8);
        for(int j=0;j<n;j++)for(int z=0;z<k;z++){
            int v=weight(l,j,z,bits);
            if(bits==8)base[t.w+i8w(k,j,z)]=(uint8_t)v;
            else{
                int u=((j/16*(k/32)+z/32)*16+j%16)*32+z%32;
                base[t.w+u/2]|=(v&15)<<(4*(u%2));
            }
        }
        memset(base+t.y,0xa5,m*n*4+64);
    }
    struct onpu_info a,b;
    CHECK(!ioctl(d->fd,ONPU_INFO,&a));
    for(int i=0;i<5;i++){
        struct onpu_direct bad=req;
        if(!i)bad.count=1;
        if(i==1)bad.tile[1].y=bad.tile[0].y;
        if(i==2)bad.tile[1].k=31;
        if(i==3)bad.tile[0].w=ONPU_STRIDE;
        if(i==4)bad.tile[1].x=bad.tile[0].y;
        CHECK(ioctl(d->fd,pair,&bad)<0&&errno==EINVAL);
    }
    CHECK(!ioctl(d->fd,ONPU_INFO,&b)&&!memcmp(&a,&b,sizeof a));
    CHECK(!ioctl(d->fd,pair,&req));
    int errors=0;
    for(int l=0;l<2;l++){
        void *y=base+req.tile[l].y;
        for(int i=0;i<m;i++)for(int j=0;j<n;j++){
            int ref=0;
            for(int z=0;z<k;z++)ref+=input(l,i,z)*weight(l,j,z,bits);
            double v=bits==8?((int32_t*)y)[i8y(m,i,j)]:32.*((float*)y)[j];
            if(v!=ref&&errors++<3)printf("core=%d i=%d j=%d got=%g ref=%d\n",l,i,j,v,ref);
        }
        for(int i=0;i<64;i++)CHECK(((unsigned char*)y)[4*m*n+i]==0xa5);
    }
    printf("PAIR W%d %dx%dx%d checked=%d errors=%d\n",bits,m,k,n,2*m*n,errors);
    CHECK(!errors);
    double elapsed[2]={0};
    for(int r=0;r<64;r++)for(int i=0;i<2;i++){
        int dual=(r+i)%2;
        double start=now();
        if(dual)CHECK(!ioctl(d->fd,pair,&req));
        else for(int j=0;j<2;j++)CHECK(!ioctl(d->fd,one,&req.tile[j]));
        elapsed[dual]+=now()-start;
    }
    CHECK(!ioctl(d->fd,ONPU_INFO,&b)&&!b.poisoned&&b.completed[0]-a.completed[0]==193&&b.completed[1]-a.completed[1]==65);
    printf("TIMING W%d serial_us=%.2f dual_us=%.2f ratio=%.3f\n",bits,elapsed[0]*15625,elapsed[1]*15625,elapsed[0]/elapsed[1]);
}
int main(void){
    A1Dma d;
    CHECK(!a1_dma_init(&d,1));
    run(&d,4,1,128,128);
    run(&d,8,16,64,64);
    run(&d,4,1,128,1024);
    run(&d,8,168,768,512);
    run(&d,8,960,64,64);
    a1_dma_close(&d);
    puts("QUANT_PAIR_PASS");
    return 0;
}
