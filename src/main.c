// SPDX-License-Identifier: MIT
#include "a1.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
static int test(int m,int k,int n,int seed){
    float *a=malloc(m*k*4),*b=malloc(k*n*4),*c=malloc(m*n*4);
    if(!a||!b||!c)exit(2);
    unsigned state=seed;
    for(int i=0;i<m*k;i++){state=1664525u*state+1013904223u;a[i]=((int)(state>>28)-8)*0.125f;}
    for(int i=0;i<k*n;i++){state=1664525u*state+1013904223u;b[i]=((int)(state>>28)-8)*0.125f;}
    int rc=a1_mm(m,k,n,a,b,c);
    if(rc==0){
        float err=0;
        for(int i=0;i<m;i++)for(int j=0;j<n;j++){
            float ref=0;
            for(int z=0;z<k;z++)ref+=a[i*k+z]*b[z*n+j];
            float e=fabsf(ref-c[i*n+j]);
            if(e>err)err=e;
        }
        printf("GEMM %dx%dx%d checked=%d max_abs=%g first=%g %s\n",m,k,n,m*n,err,c[0],err?"FAIL":"PASS");
        rc=err!=0;
    }
    free(a);free(b);free(c);return rc;
}
int digits(void),language(void),fir(void);
int tensor_demo(void);
int spatial_demo(void);
int dual_demo(void);
int yolo_demo(const char *,const char *);
int qwen_demo(const char *,const char *,const char *);
int main(int argc,char **argv){
#ifdef A1_OPEN
    int chat_main(const char *,const char *,const char *);
    if(argc==5&&!strcmp(argv[1],"chat"))return chat_main(argv[2],argv[3],argv[4]);
    if(argc==3&&!strcmp(argv[1],"tokenize"))return chat_main(NULL,argv[2],NULL);
    int gqa_test(void);
    if(argc==2&&!strcmp(argv[1],"gqa"))return gqa_test();
    int camera_demo(const char *,const char *,const char *,int);
    if(argc==5&&(!strcmp(argv[1],"camera")||!strcmp(argv[1],"replay")))
        return camera_demo(argv[2],argv[3],argv[4],!strcmp(argv[1],"replay"));
#endif
    if((argc==5&&!strcmp(argv[1],"qwen"))||(argc==4&&!strcmp(argv[1],"yolo"))){
        struct timespec a,b;
        clock_gettime(CLOCK_MONOTONIC,&a);
        int rc=argc==5?qwen_demo(argv[2],argv[3],argv[4]):yolo_demo(argv[2],argv[3]);
        clock_gettime(CLOCK_MONOTONIC,&b);
        if(!rc&&getenv("A1_PROOF"))printf("DEMO_MS %.3f\n",
            (b.tv_sec-a.tv_sec)*1000.+(b.tv_nsec-a.tv_nsec)/1e6);
        return rc;
    }
    if(argc==2 && !strcmp(argv[1],"dual"))return dual_demo();
    if(argc==2 && !strcmp(argv[1],"spatial"))return spatial_demo();
    if(argc==2 && !strcmp(argv[1],"tensor"))return tensor_demo();
    if(argc==2 && !strcmp(argv[1],"int4"))return quant_demo(4);
    if(argc==2 && !strcmp(argv[1],"int8"))return quant_demo(8);
    if(argc==2 && !strcmp(argv[1],"split")){
        return test(1,32,17,5)||test(7,33,65,6)||test(1,65,143,7)||
               test(29,63,257,8)||test(173,768,255,9);
    }
    if(argc==2 && !strcmp(argv[1],"digits"))return digits();
    if(argc==2 && !strcmp(argv[1],"lm"))return language();
    if(argc==2 && !strcmp(argv[1],"fir"))return fir();
    if(argc==2 && !strcmp(argv[1],"probe"))return a1_probe()!=0;
    if(argc==2 && !strcmp(argv[1],"smoke"))return test(64,64,64,76)!=0;
    if(argc==2 && !strcmp(argv[1],"test")){
        return test(64,64,64,1)||test(1,768,768,2)||test(13,37,19,3)||test(173,768,80,4);
    }
    puts("a1 probe | smoke | test | split | digits | lm | fir | int8 | tensor | spatial | dual | int4\nIndependent backend also supports chat Q4 BPE STEPS | tokenize BPE | gqa and camera WEIGHTS DEVICE FRAMES | replay WEIGHTS CLIP FRAMES\n | yolo WEIGHTS RGB | qwen MODEL IDS STEPS");return 2;
}
