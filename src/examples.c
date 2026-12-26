// SPDX-License-Identifier: MIT
#include "a1.h"
#include "models.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

static int argmax(const float *x,int n) {
    int best=0;
    for(int i=1;i<n;i++)if(x[i]>x[best])best=i;
    return best;
}

// An independent renderer for the synthetic 8x8 LED display.
static void render(float *image,int d,unsigned *seed) {
    static const unsigned mask[]={63,6,91,79,102,109,125,7,127,111};
    for(int y=0;y<8;y++)for(int x=0;x<8;x++){
        unsigned bits=0;
        if(x>=1 && x<=6)bits=(y==0?1:y==7?8:y==3?64:0);
        if(y>=1 && y<=6){
            if(x==1)bits|=y<=3?32:16;
            if(x==6)bits|=y<=3?2:4;
        }
        *seed=1664525u*(*seed)+1013904223u;
        image[y*8+x]=!!(mask[d]&bits)+((float)(*seed>>24)-128)/640;
    }
}

int digits(void) {
    enum {B=10};
    float pixels[64], patches[B*36*9], act[B*144], scores[B*10];
    unsigned seed=2468;
    int ok=0;
    for(int batch=0;batch<10;batch++){
        for(int i=0;i<B;i++){
            render(pixels,(i*7+batch)%10,&seed);
            // im2col: each row contains one 3x3 receptive field.
            for(int p=0;p<36;p++)for(int u=0;u<9;u++)
                patches[(i*36+p)*9+u]=pixels[(p/6+u/3)*8+p%6+u%3];
        }
        if(a1_mm(B*36,9,4,patches,conv_w,act))return 1;
        for(int i=0;i<B*144;i++)act[i]=fmaxf(0,act[i]+conv_b[i%4]);
        if(a1_mm(B,144,10,act,head_w,scores))return 1;
        for(int i=0;i<B*10;i++)scores[i]+=head_b[i%10];
        for(int i=0;i<B;i++)ok+=argmax(scores+i*10,10)==(i*7+batch)%10;
    }
    printf("CNN synthetic 7-segment digits: %d/100 %s\n",ok,ok==100?"PASS":"FAIL");
    return ok!=100;
}

// Next-token inference recomputes the whole prefix. Only the last query is
// evaluated, so every visible key is in the past or present. No future tokens.
static int next(const int *tokens,int len) {
    float x[5*16],q[5*48],kt[16*5],v[5*16],s[5],h[16],logits[VOCAB];
    for(int i=0;i<len;i++)for(int j=0;j<16;j++)
        x[16*i+j]=emb[tokens[i]*16+j]+pos[16*i+j];
    if(a1_mm(len,16,48,x,qkv,q))return -1;
    for(int i=0;i<len;i++)for(int j=0;j<16;j++){
        kt[j*len+i]=q[48*i+16+j]; v[16*i+j]=q[48*i+32+j];
    }
    if(a1_mm(1,16,len,q+(len-1)*48,kt,s))return -1;
    float mx=s[argmax(s,len)],den=0;
    for(int i=0;i<len;i++){s[i]=expf((s[i]-mx)*.25f);den+=s[i];}
    for(int i=0;i<len;i++)s[i]/=den;
    if(a1_mm(1,len,16,s,v,h))return -1;
    for(int i=0;i<16;i++)h[i]+=x[16*(len-1)+i];
    if(a1_mm(1,16,VOCAB,h,lm_head,logits))return -1;
    return argmax(logits,VOCAB);
}
int language(void) {
    int ok=0;
    for(int sample=0;sample<4;sample++){
        int tokens[6]={targets[sample][0]},match=1;
        printf("prompt [%s] ->",words[tokens[0]]);
        for(int i=1;i<=5;i++){
            int w=next(tokens,i);
            if(w<0)return 1;
            tokens[i]=w;
            printf(" %s",words[w]);
            match &= (w==targets[sample][i]);
            if(!strcmp(words[w],"."))break;
        }
        puts("");ok+=match;
    }
    printf("Tiny causal LM training sequences: %d/4 %s\n",ok,ok==4?"PASS":"FAIL");
    return ok!=4;
}

int fir(void) {
    // Causal smoothing FIR and first difference of a synthetic waveform.
    const float filters[10]={1.f/16,1,4.f/16,-1,6.f/16,0,4.f/16,0,1.f/16,0};
    float wave[256],windows[256*5],y[256*2],maxerr=0;
    for(int i=0;i<256;i++){
        wave[i]=(i%32-16)*.0625f+(i%2?.25f:-.25f);
        for(int j=0;j<5;j++)windows[5*i+j]=i<j?0:wave[i-j];
    }
    if(a1_mm(256,5,2,windows,filters,y))return 1;
    for(int i=0;i<256;i++)for(int c=0;c<2;c++){
        float ref=0;
        for(int j=0;j<5 && j<=i;j++)ref+=wave[i-j]*filters[j*2+c];
        maxerr=fmaxf(maxerr,fabsf(ref-y[2*i+c]));
    }
    printf("FIR 2 filters x 256 samples: max_abs=%g %s\n",maxerr,maxerr?"FAIL":"PASS");
    return maxerr!=0;
}
