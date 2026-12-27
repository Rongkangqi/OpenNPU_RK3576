// SPDX-License-Identifier: MIT
#include "inference.hpp"
#include <stdio.h>
int main(int argc,char **argv){
    if(argc==4){
        const char *inputs[]={argv[2]};
        return opennpu::infer(argv[1],argv[3],1,inputs,8);
    }
    if(argc!=1)return 5;
    float w[64*64]={},x[4*64],out[4*64];
    for(int i=0;i<64;i++)w[i*64+i]=1;
    for(int i=0;i<256;i++)x[i]=(i%11-5)*.25f;
    opennpu::Queue q(4,64,64,16,2,w);
    uint64_t tag;
    if(!q||q.submit(x,42)||q.take(out,tag)||tag!=42)return 1;
    for(int i=0;i<256;i++)if(x[i]!=out[i])return 2;
    if(opennpu::normalize(A1N_SOFTMAX,4,64,x,out)<=0)return 3;
    for(int i=0;i<4;i++){
        float sum=0;
        for(int j=0;j<64;j++)sum+=out[i*64+j];
        if(!(sum>.999f&&sum<1.001f))return 4;
    }
    puts("CPP_PASS tag=42 exact=256");
}
