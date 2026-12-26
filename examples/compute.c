// SPDX-License-Identifier: MIT
// External C client. Build against liba1.so and public headers only.
#include "graph.h"
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <time.h>

static double now_ms(void){
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return t.tv_sec*1e3+t.tv_nsec*1e-6;
}

static int residual(A1Backend backend,unsigned core){
    enum {M=4,D=64,S=M*D};
    float x[S],y[S],w[D*D]={0},b[D];
    for(int j=0;j<D;j++){w[j*D+j]=(j&1)?-1:1;b[j]=(j%3-1)*.25f;}
    A1Node nodes[]={
        {.kind=A1_G_INPUT,.rows=M,.cols=D},
        {.kind=A1_G_CONST,.rows=D,.cols=D,.data=w,.capacity=D*D},
        {.kind=A1_G_CONST,.rows=1,.cols=D,.data=b,.capacity=D},
        {.kind=A1_G_MM,.lhs=0,.rhs=1,.backend=backend,.core=core},
        {.kind=A1_G_ADD,.lhs=3,.rhs=2},
        {.kind=A1_G_RELU,.lhs=4},
        {.kind=A1_G_ADD,.lhs=5,.rhs=0},
        {.kind=A1_G_SOFTMAX,.lhs=6}
    };
    A1Graph *g=a1_graph_new(nodes,8);
    unsigned m,n;
    int rc=1;
    double worst=0;
    if(a1_graph_shape(g,&m,&n)||m!=M||n!=D)goto done;
    memset(w,0,sizeof w); // Check that the graph owns its constants.
    for(int trial=0;trial<3;trial++){
        for(int i=0;i<S;i++)x[i]=((i*7+trial)%5)<2?-1:1;
        if(!a1_graph_run(g,x,S-1,y,S)||!a1_graph_run(g,x,S,y,S-1))goto done;
        if(a1_graph_run(g,x,S,y,S))goto done;
        for(int row=0;row<M;row++){
            double e[D],sum=0;
            for(int j=0;j<D;j++){
                float a=x[row*D+j];
                e[j]=exp(fmax(0,(j&1?-a:a)+b[j])+a);
                sum+=e[j];
            }
            for(int j=0;j<D;j++)worst=fmax(worst,fabs(y[row*D+j]-e[j]/sum));
        }
    }
    if(worst>1e-6)goto done;
    printf("residual backend=%d core=%u checked=%d max_abs=%.8g PASS\n",backend,core,3*S,worst);
    rc=0;
done:
    a1_graph_free(g);
    return rc;
}

static int invalid(void){
    float w[6]={0};
    A1Node nodes[]={
        {.kind=A1_G_INPUT,.rows=3,.cols=2},
        {.kind=A1_G_CONST,.rows=2,.cols=3,.data=w,.capacity=6},
        {.kind=A1_G_MM,.lhs=0,.rhs=2}
    };
    for(int i=0;i<4;i++){
        A1Graph *g=a1_graph_new(nodes,3);
        if(g){a1_graph_free(g);return 1;}
        if(i==0){nodes[2].rhs=1;nodes[1].capacity=5;}
        if(i==1){nodes[1].capacity=6;nodes[0].cols=3;}
        if(i==2){nodes[0].cols=2;nodes[2].core=1;}
    }
    puts("cycle, truncated constant, shape, invalid backend/core PASS");
    return 0;
}

// A causal 5-tap smoothing filter and a first difference. Each call gets 64 new
// samples. Four saved values supply the history at the boundary of each block.
static int stream(A1Backend backend){
    enum {B=64, BLOCKS=32};
    float coeff[]={1.f/16,0, 4.f/16,0, 6.f/16,0, 4.f/16,-1, 1.f/16,1};
    float seq[B*BLOCKS+4]={0},buf[B+4]={0},x[B*5],y[2*B];
    for(int i=0;i<B*BLOCKS;i++)seq[i+4]=(float)((i*139+31)%127-63)/64;
    A1Node nodes[]={
        {.kind=A1_G_INPUT,.rows=B,.cols=5},
        {.kind=A1_G_CONST,.rows=5,.cols=2,.data=coeff,.capacity=10},
        {.kind=A1_G_MM,.lhs=0,.rhs=1,.backend=backend}
    };
    A1Graph *g=a1_graph_new(nodes,3);
    if(!g)return 1;
    int rc=1;
    double elapsed=0;
    for(int b=0;b<BLOCKS;b++){
        double start=now_ms();
        memcpy(buf+4,seq+4+B*b,B*sizeof(float));
        for(int i=0;i<B;i++)memcpy(x+i*5,buf+i,5*sizeof(float));
        if(a1_graph_run(g,x,B*5,y,B*2))goto done;
        memcpy(buf,buf+B,4*sizeof(float));
        elapsed+=now_ms()-start;
        for(int i=0;i<B;i++){
            const float *p=seq+B*b+i;
            float ref=(p[0]+4*p[1]+6*p[2]+4*p[3]+p[4])/16;
            if(y[i*2]!=ref||y[i*2+1]!=p[4]-p[3])goto done;
        }
    }
    printf("FIR backend=%d blocks=%d checked=%d time_ms=%.4f PASS\n",backend,BLOCKS,2*B*BLOCKS,elapsed);
    rc=0;
done:
    a1_graph_free(g);
    return rc;
}

int main(void){
    return invalid()||residual(A1_CPU,0)||residual(A1_FP16,0)||residual(A1_FP16,1)||
           residual(A1_W8A8,0)||residual(A1_W4A16,0)||stream(A1_CPU)||stream(A1_FP16);
}
