// SPDX-License-Identifier: MIT
#include "../src/tensor.h"
#include <math.h>
#include <stdio.h>
#include <stdint.h>
#define CHECK(e) do{if(!(e)){fprintf(stderr,"FAIL %s:%d %s\n",__FILE__,__LINE__,#e);return 1;}}while(0)
#define VIEW(t,p,...) CHECK(!a1_view(&(t),p,sizeof(p)/sizeof(float),sizeof((size_t[]){__VA_ARGS__})/sizeof(size_t),(size_t[]){__VA_ARGS__}))
int tensor_demo(void){
    A1Tensor x,y,z,T,b,o,tmp;
    float a[]={1,2,3,-1,0,1},bt[]={1,0,1,0,1,1},c[4],bias[]={10,20},v[4],r[6];
    VIEW(x,a,2,3); VIEW(y,bt,2,3); VIEW(z,c,2,2); VIEW(b,bias,2);VIEW(o,v,2,2);
    CHECK(!a1_swap_axes(&T,y,0,1));
    CHECK(a1_reshape(&tmp,T,1,(size_t[]){6}));
    VIEW(tmp,r,3,2); CHECK(!a1_copy(tmp,T));
    CHECK(r[0]==1&&r[1]==0&&r[2]==0&&r[3]==1&&r[4]==1&&r[5]==1);
    for(int d=A1_CPU;d<=A1_W4A16;d++){
        CHECK(!a1_matmul(z,x,T,d));
        const float ref[]={4,5,0,1};
        float err=0;
        for(int i=0;i<4;i++){CHECK(isfinite(c[i]));err=fmaxf(err,fabsf(c[i]-ref[i]));}
        CHECK(err<=(d==A1_W8A8?.025f:0));
        printf("backend=%s 2x3 @ transpose(2x3) max_abs=%g PASS\n",
               ((const char*[]){"CPU","FP16","W8A8","W4A16"})[d],err);
    }
    CHECK(!a1_binary(o,z,b,A1_ADD)&&v[0]==14&&v[1]==25&&v[2]==10&&v[3]==21);
    CHECK(!a1_binary(o,z,b,A1_MUL)&&v[0]==40&&v[1]==100);
    CHECK(!a1_reshape(&tmp,z,3,(size_t[]){2,1,2}));
    float u[8];A1Tensor u3,other;
    VIEW(u3,u,2,2,2);VIEW(other,bias,1,2,1);
    CHECK(!a1_binary(u3,tmp,other,A1_ADD)&&u[0]==14&&u[3]==25&&u[7]==21);
    c[0]=1000;c[1]=1000;c[2]=-3;c[3]=4;
    CHECK(!a1_unary(o,z,A1_SOFTMAX,0)&&v[0]==.5f&&v[1]==.5f&&fabsf(v[2]+v[3]-1)<1e-6);
    CHECK(!a1_unary(o,z,A1_RELU,0)&&v[2]==0&&v[3]==4);
    CHECK(!a1_unary(o,z,A1_SILU,0)&&fabsf(v[2]+.14227762f)<1e-5);
    CHECK(!a1_unary(o,z,A1_RMSNORM,1e-6f)&&fabsf(v[3]-4/sqrtf(12.5f))<1e-5);
    CHECK(a1_view(&tmp,c,4,2,(size_t[]){2,SIZE_MAX}));
    CHECK(a1_view(&tmp,c,4,1,(size_t[]){0}));
    CHECK(a1_binary(o,x,b,A1_ADD)&&a1_matmul(z,x,y,A1_CPU));
    CHECK(a1_unary(z,z,A1_RELU,0)&&a1_unary(o,z,A1_RMSNORM,0));
    puts("views, copy, reshape, broadcast, unary, shape and alias guards PASS");
    return 0;
}
