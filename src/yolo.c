// SPDX-License-Identifier: MIT
// YOLOv3-tiny. Standard Darknet weights, 416 x 416 RGB, one image, two heads.
#include "plan.h"
#include "proof.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
typedef struct { int d,c; float *p; int h; } Map;
static unsigned calls,layers;
static int side=416,height=416,letterbox;
static float threshold=.25f;
void yolo_letterbox(int h){letterbox=1;height=h;}
void yolo_threshold(float value){threshold=value;}
#ifdef A1_OPEN
#include "dma.h"
static A1Dma dma;
static int mode,streaming,int8;
#include "yolo8.h"
void yolo_stream(int active){
    if(!active&&streaming)a1_dma_close(&dma);
    streaming=active;
}

// Pack the original Darknet [N,K] tensor directly into the DMA window.
// One K slice is reused across all image positions in the layer.
static float cached_fp[262144];
static __fp16 windows[131072];
static void direct_conv(Map a,Map y,const float *w,int f,int off,int kk,int tile){
    int c=a.c,k=c*f*f,n=y.c,d=a.d,m=d*a.h;
    int K=(kk+31)&~31,N=n<64?64:(n+15)&~15;
    __fp16 *packed=A1_WEIGHT(&dma),*x=windows;
    // Streamed convolutions traverse (dy,dx,channel), so each run of
    // neighbouring channels can be converted without a scalar gather.
    int spatial=streaming&&f==3&&c>=16;
    float *result=cached_fp;
    uint32_t wo=A1_W;
    if(w){
        for(int j=0;j<N;j+=16)
            for(int z=0;z<K;z+=32)
                for(int u=j;u<j+16;u++)
                    for(int v=z;v<z+32;v++)
                        if(u<n&&v<kk){
                            int t=off+v;
                            *packed++=w[u*k+(spatial?(t%c)*9+t/c:t)];
                        }else *packed++=0;
    }
    if(streaming&&a1_dma_weight(&dma,A1_WEIGHT(&dma),2*K*N,&wo))exit(2);
    // Each output pixel samples one or nine adjacent points per channel.
    // Precompute the gather indices once per K slice, including split channels.
    int gather[768];
    for(int t=0;t<kk;t++){
        int z=off+t;
        gather[t]=((z/f)%f-f/2)*d*c+(z%f-f/2)*c+z/(f*f);
    }
    for(int start=0;start<m;start+=tile){
        int r=m-start<tile?m-start:tile;
        for(int i=0;i<r;i++){
            int row=(start+i)/d,col=(start+i)%d;
            __fp16 *dst=x+i*K;
            const float *src=a.p+(start+i)*c;
            if(f==1){
                for(int t=0;t<kk;t++)dst[t]=src[off+t];
            }else if(spatial){
                for(int t=0;t<kk;){
                    int z=off+t,h=z/c,ch=z%c,len=c-ch;
                    if(len>kk-t)len=kk-t;
                    int py=row+h/3-1,px=col+h%3-1;
                    if((unsigned)py>=(unsigned)a.h||(unsigned)px>=(unsigned)d)
                        memset(dst+t,0,len*2);
                    else{
                        const float *v=a.p+(py*d+px)*c+ch;
                        for(int j=0;j<len;j++)dst[t+j]=v[j];
                    }
                    t+=len;
                }
            }else if(row&&col&&row+1<a.h&&col+1<d){
                for(int t=0;t<kk;t++)dst[t]=src[gather[t]];
            }else{
                for(int t=0;t<kk;t++){
                    int z=off+t,py=row+(z/3)%3-1,px=col+z%3-1;
                    dst[t]=(py<0||py>=a.h||px<0||px>=d)?0:src[gather[t]];
                }
            }
            for(int t=kk;t<K;t++)dst[t]=0;
        }
        memcpy(A1_INPUT(&dma),x,r*K*2);
        if(a1_dma_run(&dma,r,K,N,wo))exit(2);
        memcpy(result,A1_OUTPUT(&dma),4*r*N);
        int left=a1_dma_left(&dma,r,N);
        for(int i=0;i<r;i++){
            float *dst=y.p+(start+i)*n;
            for(int j=0;j<n&&j<left;j++)dst[j]+=result[i*left+j];
            for(int j=left;j<n;j++)dst[j]+=result[r*left+i*(N-left)+j-left];
        }
    }
}
#endif
static void *array(size_t count){
    void *p=calloc(count,sizeof(float));
    if(!p){perror("allocation");exit(2);}
    return p;
}
static void readn(FILE *f,void *p,size_t bytes){
    if(fread(p,1,bytes,f)!=bytes){fprintf(stderr,"short file\n");exit(2);}
}
static Map alloc_map(int d,int h,int c){
    return (Map){d,c,array((size_t)d*h*c),h};
}
// Lower a convolution to small matrices. No full-frame im2col allocation.
// Preserve raw convolution weights. BN and leaky ReLU run once after all K slices.
static Map conv(FILE *f,Map a,int n,int kernel){
    int d=a.d,c=a.c,k=c*kernel*kernel,m=d*a.h;
    Map y=alloc_map(d,a.h,n);
    float bias[1024],scale[1024],mean[1024],var[1024];
    readn(f,bias,4*n);
    if(n!=255){
        readn(f,scale,4*n);readn(f,mean,4*n);readn(f,var,4*n);
        for(int j=0;j<n;j++)scale[j]/=sqrtf(var[j]+1e-5f);
    }
    float *w=NULL;
#ifdef A1_OPEN
    if(streaming&&mode&&dma.cursor<dma.tiles){
        if(fseek(f,(long)k*n*4,SEEK_CUR))exit(2);
    }else
#endif
    {
        w=array((size_t)k*n);
        readn(f,w,(size_t)k*n*4);
    }
#ifdef A1_OPEN
    if(int8){
        quant_conv(a,y,w,kernel,bias,scale,mean);
        free(w);layers++;return y;
    }
#endif
    for(int off=0;off<k;off+=768){
        int kk=k-off<768?k-off:768;
        int tile=131072/((kk+31)&~31);
        if(tile>1024)tile=1024;
        if(tile>m)tile=m;
        if(tile*n>262144)tile=262144/n;
#ifdef A1_OPEN
        if(mode){direct_conv(a,y,w,kernel,off,kk,tile);continue;}
#endif
        float *wt=array(kk*n),*x=array(tile*kk),*out=array(tile*n);
        for(int j=0;j<n;j++)for(int t=0;t<kk;t++)wt[t*n+j]=w[j*k+off+t];
        A1Plan *plan=a1_plan_new(tile,kk,n,wt,0);
        free(wt);
        if(!plan){fprintf(stderr,"plan failed, layer %u\n",layers);exit(2);}
        for(int start=0;start<m;start+=tile){
            int r=m-start<tile?m-start:tile;
            if(kernel==1&&kk==c)memcpy(x,a.p+start*c,4*r*c);
            else for(int i=0;i<r;i++){
                int row=(start+i)/d,col=(start+i)%d;
                for(int t=0;t<kk;t++){
                    int z=off+t,dy=(z/kernel)%kernel,dx=z%kernel;
                    int py=row+dy-kernel/2,px=col+dx-kernel/2;
                    x[i*kk+t]=(py<0||py>=a.h||px<0||px>=d)?0:
                        a.p[(py*d+px)*c+z/(kernel*kernel)];
                }
            }
            if(a1_plan_run(plan,r,x,out)){fprintf(stderr,"conv failed at %u\n",layers);exit(2);}
            calls++;
            for(int i=0;i<r*n;i++)y.p[start*n+i]+=out[i];
        }
        a1_plan_free(plan);
        free(x);free(out);
    }
    for(int base=0;base<m*n;base+=n)for(int j=0;j<n;j++){
        int i=base+j;
        float v=y.p[i];
        if(n==255)v+=bias[j];
        else{
            v=(v-mean[j])*scale[j]+bias[j];
            if(v<0)v*=.1f;
        }
        if(!isfinite(v)){fprintf(stderr,"nonfinite layer output\n");exit(2);}
        y.p[i]=v;
    }
    free(w);layers++;
    return y;
}
static Map pool(Map a,int stride){
    int d=a.d/stride;
    Map y=alloc_map(d,a.h/stride,a.c);
    if(stride==2){
        for(int i=0;i<d*y.h;i++){
            const float *u=a.p+((i/d)*2*a.d+(i%d)*2)*a.c,*v=u+a.d*a.c;
            for(int j=0;j<a.c;j++)
                y.p[i*a.c+j]=fmaxf(fmaxf(u[j],u[j+a.c]),fmaxf(v[j],v[j+a.c]));
        }
        return y;
    }
    for(int i=0;i<d*y.h;i++)for(int j=0;j<a.c;j++){
        float v=-INFINITY;
        for(int k=0;k<4;k++){
            int r=(i/d)*stride+k/2,s=(i%d)*stride+k%2;
            if(r<a.h&&s<a.d)v=fmaxf(v,a.p[(r*a.d+s)*a.c+j]);
        }
        y.p[i*a.c+j]=v;
    }
    return y;
}
typedef struct { float x1,y1,x2,y2,score;int cls; } Box;
static int order(const void *a,const void *b){
    float diff=((const Box*)b)->score-((const Box*)a)->score;
    return (diff>0)-(diff<0);
}
static float area(Box b){return (b.x2-b.x1)*(b.y2-b.y1);}
static float iou(Box a,Box b){
    float u=fmaxf(0,fminf(a.x2,b.x2)-fmaxf(a.x1,b.x1));
    float v=fmaxf(0,fminf(a.y2,b.y2)-fmaxf(a.y1,b.y1));
    return u*v/(area(a)+area(b)-u*v+1e-10f);
}
static float sig(float x){return 1/(1+expf(-x));}
static float clip(float x){return fminf(1,fmaxf(x,0));}
static void detect(Map a,Box *boxes,int *count){
    const int anchors[][2]={{10,14},{23,27},{37,58},{81,82},{135,169},{344,319}};
    int d=a.d;
    for(int i=0;i<d*a.h;i++)for(int j=0;j<3;j++){
        float *p=a.p+255*i+85*j;
        int cls=0;
        for(int c=1;c<80;c++)if(p[5+c]>p[5+cls])cls=c;
        float score=sig(p[4])*sig(p[5+cls]);
        if(score<threshold)continue;
        float cx=(i%d+sig(p[0]))/d,cy=(i/d+sig(p[1]))/a.h;
        const int *anchor=anchors[j+(d==side/32?3:0)];
        float hw=anchor[0]*expf(p[2])/(2*side),hh=anchor[1]*expf(p[3])/(2*height);
        // Camera frames are 4:3. Undo the two horizontal padding strips
        // before clipping and class-aware NMS in source-frame coordinates.
        if(letterbox){
            float ratio=.75f*side/height;
            cy=(cy-.5f)/ratio+.5f;hh/=ratio;
        }
        Box box={clip(cx-hw),clip(cy-hh),clip(cx+hw),clip(cy+hh),score,cls};
        if(!letterbox||(box.x2>box.x1&&box.y2>box.y1))boxes[(*count)++]=box;
    }
}
int yolo_size(int n){
    if(n<128||n>416||n%32)return -1;
    height=side=n;return 0;
}
int yolo_frame(const char *weights,const unsigned char *im){
    FILE *f=fopen(weights,"rb");
    if(!f){perror("weights");return 2;}
    uint32_t hdr[5];
    readn(f,hdr,20);
    if(hdr[0]!=0||hdr[1]!=2){fclose(f);return 2;}
    Map a=alloc_map(side,height,3),skip={0},neck={0};
    for(int i=0;i<side*height*3;i++)a.p[i]=im[i]/255.f;
    struct timespec t0,t1;
    clock_gettime(CLOCK_MONOTONIC,&t0);
    calls=layers=0;
#ifdef A1_OPEN
    mode=a1_dma_mode();
    int8=getenv("A1_YOLO8")&&strcmp(getenv("A1_YOLO8"),"0");
    if(mode<0||(int8&&!mode)){fprintf(stderr,"INT8 YOLO needs DMA\n");exit(2);}
    if(mode&&(!streaming||!dma.slots)&&a1_dma_init(&dma,mode==2))exit(2);
    if(int8)dma.dual=a1_quant_dual(&dma);
    dma.cursor=dma.rows=dma.cols=dma.jobs[0]=dma.jobs[1]=0;
#endif
    for(int i=0;i<6;i++){
        Map b=conv(f,a,16<<i,3);free(a.p);
        if(i==4)skip=b;
        a=pool(b,i==5?1:2);
        if(i!=4)free(b.p);
    }
    Map b=conv(f,a,1024,3);free(a.p);
    neck=conv(f,b,256,1);free(b.p);
    Map t=conv(f,neck,512,3);
    Map h1=conv(f,t,255,1);free(t.p);
    Map low=conv(f,neck,128,1);free(neck.p);
    int size=side/16;
    Map cat=alloc_map(size,height/16,384);
    for(int i=0;i<size*cat.h;i++){
        memcpy(cat.p+i*384,low.p+(i/(2*size)*(size/2)+(i%size)/2)*128,128*4);
        memcpy(cat.p+i*384+128,skip.p+i*256,256*4);
    }
    free(low.p);free(skip.p);
    t=conv(f,cat,256,3);free(cat.p);
    Map h2=conv(f,t,255,1);free(t.p);
    if(fgetc(f)!=EOF){fprintf(stderr,"wrong weight size\n");return 2;}
    fclose(f);
    Box boxes[2535];
    int count=0,kept=0;
    if(getenv("A1_PROOF")){
        uint64_t h=fingerprint(FP_INITIAL,h1.p,4*h1.d*h1.h*h1.c);
        h=fingerprint(h,h2.p,4*h2.d*h2.h*h2.c);
        printf("HEADS %016llx\n",(unsigned long long)h);
    }
    detect(h1,boxes,&count);detect(h2,boxes,&count);free(h1.p);free(h2.p);
    qsort(boxes,count,sizeof(Box),order);
    for(int i=0;i<count;i++){
        Box box=boxes[i];
        if(box.score==0)continue;
        for(int j=i+1;j<count;j++)if(box.cls==boxes[j].cls&&iou(box,boxes[j])>.45f)
            boxes[j].score=0;
        printf("BOX %d %.7f %.7f %.7f %.7f %.7f\n",box.cls,box.score,box.x1,box.y1,box.x2,box.y2);
        kept++;
    }
#ifdef A1_OPEN
    if(mode){
        calls=dma.jobs[0]+dma.jobs[1];
        a1_dma_stats(&dma);
        if(int8)puts("W8A8 layers=13 affine_activation_fused=11");
        if(!streaming)a1_dma_close(&dma);
    }
#endif
    clock_gettime(CLOCK_MONOTONIC,&t1);
    printf("YOLOv3-tiny layers=%u npu_tasks=%u boxes=%d elapsed_ms=%.2f\n",
       layers,calls,kept,(t1.tv_sec-t0.tv_sec)*1000.+(t1.tv_nsec-t0.tv_nsec)/1e6);
    return layers!=13;
}
int yolo_demo(const char *weights,const char *rgb){
    FILE *g=fopen(rgb,"rb");
    if(!g){perror("rgb");return 2;}
    unsigned char *im=malloc(416*416*3);
    if(!im)exit(2);
    readn(g,im,416*416*3);
    int rc=fgetc(g)==EOF?yolo_frame(weights,im):2;
    fclose(g);
    free(im);
    return rc;
}
