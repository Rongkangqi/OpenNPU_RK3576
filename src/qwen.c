// SPDX-License-Identifier: MIT
// Fixed Qwen2.5 0.5B Instruct, FP16 weights packed by tools/qwen.py.
// Single CLI stream. The DMA backend distributes projections, including the LM head.
#include "transport.h"
#include "proof.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

enum { D=896, KV=128, H=4864, V=151936, L=24, CTX=128, TILE=1024 };
enum { NB=Y+1 };
static struct bo bo[NB];
static int fd;
#ifdef A1_OPEN
#include "dma.h"
static A1Dma dma;
static int mode;
#endif
static unsigned tasks;
static const unsigned char *cursor;
static float (*keys)[CTX*KV],(*values)[CTX*KV];
static int use_gqa;
static float x[CTX*D], normed[CTX*D], query[CTX*D], context[CTX*D], delta[CTX*D];
static float gate[CTX*H], up[CTX*H], logits[V];
static const void *take(size_t bytes){
    const void *p=cursor;
    cursor+=bytes;
    return p;
}
static int min(int a,int b){return a<b?a:b;}
static double now(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec + ts.tv_nsec*1e-9;
}
#ifdef A1_OPEN
#include "w4.h"
#include "gqa.h"
#endif
// Each weight tile is already in [N/16,K/32,16,32] order.
// The mapped model is read-only. DMA addresses always refer to driver-owned BOs.
static int dense(int m,int k,int n,const float *a,float *out){
#ifdef A1_OPEN
    if(w4)return dense4(m,k,n,a,out);
#endif
    __fp16 *in=bo[X].ptr;
    float *res=bo[Y].ptr;
#ifdef A1_OPEN
    if(mode){in=A1_INPUT(&dma);res=A1_OUTPUT(&dma);}
#endif
    for(int j=0;j<n;j+=TILE){
        int cols=min(TILE,n-j);
        for(int z=0;z<k;z+=TILE){
            int depth=min(TILE,k-z);
            if(!j||k>TILE){
                for(int row=0;row<m;row++)for(int u=0;u<depth;u++){
                    float v=a[row*k+z+u];
                    if(!isfinite(v)||fabsf(v)>65504)return -1;
                    in[row*depth+u]=v;
                }
            }
            size_t bytes=2*depth*cols;
            unsigned left=cols;
#ifdef A1_OPEN
            if(mode){
                uint32_t offset;
                if(a1_dma_weight(&dma,take(bytes),bytes,&offset) ||
                   a1_dma_run(&dma,m,depth,cols,offset))return -1;
                left=a1_dma_left(&dma,m,cols);
            }else
#endif
            {
                memcpy(bo[W].ptr,take(bytes),bytes);
                memset(res,0xff,m*cols*4);
#ifdef A1_OPEN
                if(a1_open_run(fd,bo,(struct onpu_run){
                    .op=ONPU_FP16,.m=m,.k=depth,.n=cols}))return -1;
#else
                emit(bo[CMD].ptr,m,depth,cols,bo[X].desc.dma,bo[W].desc.dma,bo[Y].desc.dma);
                if(a1_submit(fd,bo+TASK,bo+CMD,RK3576_MM_FP16_OPS,0xd,0x300,0))return -1;
#endif
            }
            tasks++;
            for(int row=0;row<m;row++)for(unsigned u=0;u<(unsigned)cols;u++){
                float v=res[u<left ? row*left+u : m*left+row*(cols-left)+u-left];
                if(!isfinite(v))return -1;
                float *p=out+row*n+j+u;
                *p=z?*p+v:v;
            }
        }
    }
    return 0;
}
static void norm(int m,const float *a,const float *w,float *out){
    for(int i=0;i<m;i++){
        float s=0;
        for(int j=0;j<D;j++)s+=a[i*D+j]*a[i*D+j];
        float r=1/sqrtf(s/D+1e-6f);
        for(int j=0;j<D;j++)out[i*D+j]=a[i*D+j]*r*w[j];
    }
}
// Qwen uses split-half RoPE. Rotate K once before it enters the cache.
static void rotate(float *p,int heads,int pos){
    for(int i=0;i<32;i++){
        float angle=pos*powf(1e6f,-i/32.f),c=cosf(angle),s=sinf(angle);
        for(int h=0;h<heads;h++){
            float *u=p+h*64+i,a=u[0],b=u[32];
            u[0]=a*c-b*s;u[32]=a*s+b*c;
        }
    }
}
static void attention(int layer,int pos,const float *q,float *out){
    for(int h=0;h<14;h++){
        int offset=(h/7)*64;
        float scores[CTX],max=-INFINITY,sum=0;
        for(int t=0;t<=pos;t++){
            const float *k=keys[layer]+t*KV+offset;
            float dot=0;
            for(int j=0;j<64;j++)dot+=q[h*64+j]*k[j];
            scores[t]=dot*.125f;
            max=fmaxf(max,scores[t]);
        }
        for(int t=0;t<=pos;t++)sum+=(scores[t]=expf(scores[t]-max));
        for(int j=0;j<64;j++){
            float s=0;
            for(int t=0;t<=pos;t++)s+=scores[t]*values[layer][t*KV+offset+j];
            out[h*64+j]=s/sum;
        }
    }
}
#ifdef A1_OPEN
// Compare QK, causal masking, softmax denominator and PV with the unfused CPU path.
// Use an already populated prefix followed by a small decode, then a full prefill.
int gqa_test(void){
    static float k[CTX*KV],v[CTX*KV],ref[CTX*D];
    keys=&k;values=&v;
    if(a1_dma_init(&dma,1))return 2;
    span=128;
    unsigned state=42;
    for(int i=0;i<CTX*KV;i++){
        state=1664525u*state+1013904223u;k[i]=((int)(state>>24)-128)/64.f;
        state=1664525u*state+1013904223u;v[i]=((int)(state>>24)-128)/64.f;
    }
    for(int i=0;i<CTX*D;i++){
        state=1664525u*state+1013904223u;query[i]=((int)(state>>24)-128)/64.f;
    }
    int rc=2;
    const int sizes[]={63,1,64,128};
    int start=0;
    for(int s=0;s<4;s++){
        int m=sizes[s],repeat=8;
        double t=now();
        for(int r=0;r<repeat;r++)
            for(int i=0;i<m;i++)attention(0,start+i,query+i*D,ref+i*D);
        double cpu=now()-t;
        t=now();
        for(int r=0;r<repeat;r++)
            if(gqa(0,start,m,k+start*KV,v+start*KV))goto done;
        double elapsed=now()-t;
        float err=0;
        for(int j=0;j<m*D;j++){
            if(!isfinite(context[j]))goto done;
            err=fmaxf(err,fabsf(ref[j]-context[j]));
        }
        printf("GQA_TEST start=%d rows=%d max_abs=%.7f cpu_us=%.1f hybrid_us=%.1f speedup=%.3f\n",
               start,m,err,1e6*cpu/repeat,1e6*elapsed/repeat,cpu/elapsed);
        if(err>.003f)goto done;
        start=(start+m)%128;
    }
    puts("GQA_PASS");rc=0;
done:
    a1_dma_close(&dma);
    return rc;
}
#endif
static int forward(const unsigned char *file,const int *ids,int start,int m){
    cursor=file+8;
#ifdef A1_OPEN
    dma.cursor=0;
#endif
#ifdef A1_OPEN
    if(w4){
        const unsigned char *table=take((D/128)*68u*V);
        for(int i=0;i<m;i++)embedding4(table,ids[i],x+i*D);
    }else
#endif
    {
        const __fp16 *embedding=take(2u*D*V);
        for(int i=0;i<m;i++)for(int j=0;j<D;j++)x[i*D+j]=embedding[ids[i]*D+j];
    }
    for(int l=0;l<L;l++){
        const float *wa=take(4*D),*wf=take(4*D);
        const float *bq=take(4*D),*bk=take(4*KV),*bv=take(4*KV);
        float *kp=use_gqa?keys[0]:keys[l]+start*KV;
        float *vp=use_gqa?values[0]:values[l]+start*KV;
        norm(m,x,wa,normed);
        if(dense(m,D,D,normed,query)||
           dense(m,D,KV,normed,kp)||
           dense(m,D,KV,normed,vp))return -1;
        for(int i=0;i<m;i++){
            int pos=start+i;
            float *q=query+i*D,*k=kp+i*KV,*v=vp+i*KV;
            for(int j=0;j<D;j++)q[j]+=bq[j];
            for(int j=0;j<KV;j++){k[j]+=bk[j];v[j]+=bv[j];}
            rotate(q,14,pos);rotate(k,2,pos);
            if(!use_gqa)attention(l,pos,q,context+i*D);
        }
#ifdef A1_OPEN
        if(use_gqa&&gqa(l,start,m,kp,vp))return -1;
#endif
        if(dense(m,D,D,context,delta))return -1;
        for(int i=0;i<m*D;i++)x[i]+=delta[i];
        norm(m,x,wf,normed);
        if(dense(m,D,H,normed,gate)||dense(m,D,H,normed,up))return -1;
        for(int i=0;i<m*H;i++)gate[i]=up[i]*gate[i]/(1+expf(-gate[i]));
        if(dense(m,H,D,gate,delta))return -1;
        for(int i=0;i<m*D;i++)x[i]+=delta[i];
    }
    norm(1,x+(m-1)*D,take(4*D),normed);
    if(dense(1,D,V,normed,logits))return -1;
    int next=0;
    for(int i=1;i<V;i++)if(logits[i]>logits[next])next=i;
    return next;
}
static size_t model_size;
#ifdef A1_OPEN
#include "chat.h"
#endif
static int generate(const unsigned char *file,int *ids,int count,int limit){
    printf("PROMPT");
    for(int i=0;i<count;i++)printf(" %d",ids[i]);
    puts("");
    int start=0,m=count,done=0;
    double begin=now();
    while(done<limit){
        double t=now();
        int next=forward(file,ids+start,start,m);
        if(next<0||(size_t)(cursor-file)!=model_size){
            fprintf(stderr,"forward failed at step=%d tasks=%u\n",done,tasks);
            return 2;
        }
        if(getenv("A1_PROOF"))
            printf("LOGITS %d %016llx\n",done,(unsigned long long)fingerprint(FP_INITIAL,logits,sizeof(logits)));
        start+=m;
        ids[start]=next;
        printf("STEP %d pos=%d id=%d logit=%.6f input_rows=%d ms=%.2f\n",
               done,start-1,next,logits[next],m,1000*(now()-t));
        fflush(stdout);
        done++;m=1;
        if(next==151645||next==151643)break;
    }
    printf("Qwen2.5-0.5B layers=%d generated=%d cached=%d kv_bytes=%d npu_tasks=%u ms=%.2f\n",
           L,done,start,2*L*start*(use_gqa?144*2:KV*4),
#ifdef A1_OPEN
           mode?dma.jobs[0]+dma.jobs[1]:tasks,
#else
           tasks,
#endif
           1000*(now()-begin));
    return 0;
}
int qwen_demo(const char *model,const char *prompt,const char *steps){
    int ids[CTX],count=0,rc=2;
    char *end;
    long limit=strtol(steps,&end,10);
    if(*end||limit<1||limit>=CTX)return 2;
    FILE *f=fopen(prompt,"r");
    if(!f){perror(prompt);return 2;}
    int r=0;
    char token[12];
    while(count<CTX&&(r=fscanf(f,"%11s",token))==1){
        long id=strtol(token,&end,10);
        if(*end||strlen(token)>6||id<0||id>=V){fclose(f);return 2;}
        ids[count++]=(int)id;
    }
    fclose(f);
    if(!count||count+limit>CTX||r!=EOF){
        fprintf(stderr,"need valid prompt IDs and prompt + steps <= %d\n",CTX);return 2;
    }
    int file=open(model,O_RDONLY);
    struct stat info;
    if(file<0){perror(model);return 2;}
    if(fstat(file,&info)){close(file);return 2;}
    model_size=info.st_size;
#ifdef A1_OPEN
    w4=model_size==335024648;
    if(!w4)
#endif
    if(model_size!=1260477960){
        fprintf(stderr,"invalid model size\n");close(file);return 2;
    }
    const unsigned char *data=mmap(NULL,info.st_size,PROT_READ,MAP_PRIVATE,file,0);
    close(file);
    if(data==MAP_FAILED){perror("model mmap");return 2;}
    tasks=0;
    const char *magic="A1QW2501";
#ifdef A1_OPEN
    if(w4)magic="A1QW4G01";
    use_gqa=getenv("A1_GQA")&&strcmp(getenv("A1_GQA"),"0");
    w4_jobs=attention_jobs=0;
    span=(count+limit+31)&~31;
    if(span<64)span=64;
#endif
    keys=calloc(use_gqa?1:L,sizeof *keys);
    values=calloc(use_gqa?1:L,sizeof *values);
    if(!keys||!values||memcmp(data,magic,8))goto unmap;
#ifdef A1_OPEN
    mode=a1_dma_mode();
    if(mode<0||(!mode&&w4)||(mode!=2&&use_gqa)){
        fprintf(stderr,"W4 needs DMA, GQA needs auto mode\n");goto unmap;
    }
    if(mode){
        if(a1_dma_init(&dma,mode==2))goto unmap;
        rc=generate(data,ids,count,(int)limit);
        if(w4)printf("W4 groups=%u jobs=%u model=%zu\n",dma.tiles,w4_jobs,model_size);
        if(use_gqa)printf("GQA jobs=%u span=%u packed_bytes=%u\n",attention_jobs,span,2*L*span*144*2);
        a1_dma_stats(&dma);
        a1_dma_close(&dma);
        goto unmap;
    }
#endif
    if((fd=a1_device(0))<0)goto unmap;
    size_t bytes[]={4096,4096,2*CTX*TILE+4096,2*TILE*TILE+4096,4*CTX*TILE+4096};
    for(int i=0;i<NB;i++)if(a1_alloc(fd,bo+i,bytes[i],i==TASK))goto release;
    rc=generate(data,ids,count,(int)limit);
release:
    a1_release(fd,bo,NB);
unmap:
    free(keys);free(values);
    munmap((void *)data,info.st_size);
    return rc;
}
