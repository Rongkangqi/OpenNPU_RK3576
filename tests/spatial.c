// SPDX-License-Identifier: MIT
#include "../src/spatial.h"
#include <stdio.h>
#include <stdlib.h>
static int check(int h,int w,int ci,int co,int k){
    int8_t *x=malloc(h*w*ci),*y=malloc(h*w*co),*f=malloc(co*ci*k*k);
    int8_t *act=malloc(h*w*co),*pool=malloc(h*w*co/4);
    if(!x||!y||!f||!act||!pool)exit(2);
    unsigned state=3576;
    for(int i=0;i<h*w*ci;i++){state=1664525u*state+1013904223u;x[i]=(int)(state>>28)-8;}
    for(int i=0;i<co*k*k*ci;i++){state=1664525u*state+1013904223u;f[i]=(int)(state>>30)-2;}
    int rc=1,bad=0,neg=0;
    for(int relu=0;relu<2;relu++){
        if(a1_conv8(h,w,ci,co,k,relu,x,f,relu?act:y))goto done;
        for(int i=0;i<h*w;i++)for(int o=0;o<co;o++){
            int dot=0;
            for(int t=0;t<k*k;t++){
                int r=i/w+t/k-k/2,s=i%w+t%k-k/2;
                if(r<0||s<0||r>=h||s>=w)continue;
                for(int c=0;c<ci;c++)dot+=x[(r*w+s)*ci+c]*f[(o*k*k+t)*ci+c];
            }
            int lo=relu?0:-128;
            int ref=dot<lo?lo:dot>127?127:dot;
            int actual=(relu?act:y)[i*co+o];
            if(actual!=ref&&bad++<3)printf("pixel=%d ch=%d ref=%d got=%d\n",i,o,ref,actual);
            if(ref<0)neg++;
        }
        printf("conv%dx%d %dx%dx%d -> %d relu=%d mismatches=%d\n",k,k,h,w,ci,co,relu,bad);
        if(bad||!neg)goto done;
    }
    if(a1_relu8(h,w,co,y,act))goto done;
    for(int i=0;i<h*w*co;i++)if(act[i]!=(y[i]<0?0:y[i]))bad++;
    if(bad)goto done;
    if(a1_maxpool8(h,w,co,y,pool))goto done;
    for(int r=0;r<h/2;r++)for(int s=0;s<w/2;s++)for(int o=0;o<co;o++){
        int best=-128;
        for(int dy=0;dy<2;dy++)for(int dx=0;dx<2;dx++){
            int v=y[((2*r+dy)*w+2*s+dx)*co+o];
            if(v>best)best=v;
        }
        if(pool[(r*w/2+s)*co+o]!=best)bad++;
    }
    rc=bad!=0;
    printf("DPU ReLU negatives=%d PPU MaxPool checked=%d errors=%d %s\n",neg,h*w*co/4,bad,rc?"FAIL":"PASS");
done:
    free(x);free(y);free(f);free(act);free(pool);return rc;
}
int spatial_demo(void){
    return check(8,8,32,32,3)||check(12,16,3,17,3)||check(16,12,35,47,1);
}
