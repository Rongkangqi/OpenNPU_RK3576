// SPDX-License-Identifier: MIT
// Standalone ARM64 ONNX executor. One trusted local model per process.
#include "a1.h"
#include "inference.h"
#include "quant.h"
#include "spatial.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <sys/stat.h>

static _Noreturn void fail(const char *s){
    fprintf(stderr,"a1-onnx: %s\n",s);
    exit(2);
}
static void check(int ok,const char *s){if(!ok)fail(s);}
#include "onnx_wire.h"

enum { LIMIT=1<<24, MAX_VALUES=1024, MAX_NODES=512, RANK=4 };
typedef struct {
    Bytes name;
    int rank,dim[RANK],count,uses,shape_vector;
    float *p;
} Tensor;
static Tensor values[MAX_VALUES];
static int nvalues,bits,dispatches;
static size_t live,peak;
static const char *route;
// Exact size matching avoids fragmentation within a slot. Never alias
// graph outputs or still-live skip connections. Keep at most 32 MiB cached.
static struct {float *p;size_t n;} pool[64];
static size_t cached,hits,allocs,reused;
static int raw_plan;
static float *reserve(size_t n){
    check(n&&n<=LIMIT&&live+n<=8*LIMIT,"tensor memory limit");
    float *p=NULL;
    if(!raw_plan)for(int i=0;i<64;i++)if(pool[i].p&&pool[i].n==n){
        p=pool[i].p;pool[i].p=NULL;cached-=n;hits++;reused+=n;
        memset(p,0,n*4);break;
    }
    if(!p){p=calloc(n,sizeof(float));allocs++;}
    check(p!=NULL,"allocation");
    live+=n;if(live>peak)peak=live;
    return p;
}
static void release(float *p,int n){
    live-=n;
    if(!raw_plan&&cached+n<=8388608)for(int i=0;i<64;i++)if(!pool[i].p){
        pool[i].p=p;pool[i].n=n;cached+=n;return;
    }
    free(p);
}
static int product(const int *dims,int rank){
    int n=1;
    for(int i=0;i<rank;i++){
        check(dims[i]>0&&dims[i]<=1048576&&n<=LIMIT/dims[i],"invalid or oversized tensor");
        n*=dims[i];
    }
    return n;
}
static void shape(Tensor *t,int rank,const int *dims){
    check(rank>=0&&rank<=RANK&&!t->p,"tensor rank or duplicate output");
    t->rank=rank;
    if(rank)memcpy(t->dim,dims,rank*sizeof(int));
    t->count=product(t->dim,rank);
    t->p=reserve(t->count);
}
static Tensor *lookup(Bytes key,int create){
    check(key.size>0&&key.size<=4096,"missing or long tensor name");
    for(int i=0;i<nvalues;i++)if(equals(key,values[i].name)){
        check(!create,"duplicate tensor definition");
        return values+i;
    }
    if(!create)return NULL;
    check(nvalues<MAX_VALUES,"too many tensors");
    values[nvalues].name=key;
    return values+nvalues++;
}
static Tensor *require(Bytes name){
    Tensor *t=lookup(name,0);
    check(t&&t->p,"missing tensor or graph not topologically ordered");
    return t;
}
static void finite_tensor(Tensor *t){
    for(int i=0;i<t->count;i++)check(isfinite(t->p[i]),"nonfinite tensor");
}
static void initializer(Tensor *t,Bytes b){
    int dims=number(b,2)==7;
    check((dims||number(b,2)==1)&&!data(b,3).p&&!number(b,14),"need inline FP32 weights or INT64 shape");
    int dim[RANK],rank=integers(b,1,dim,RANK);
    if(dims)check(rank==1&&dim[0]<=RANK,"only short INT64 shape vectors supported");
    shape(t,rank,dim);
    if(dims){
        int v[RANK];
        Bytes raw=data(b,9);
        if(raw.p){
            check(raw.size==8u*t->count,"shape payload");
            for(int i=0;i<t->count;i++){
                int64_t value;memcpy(&value,raw.p+8*i,8);v[i]=narrow(value);
            }
        }else check(integers(b,7,v,RANK)==t->count,"shape payload");
        for(int i=0;i<t->count;i++)t->p[i]=v[i];
        t->shape_vector=1;return;
    }
    int n=0;
    EACH(f,b){
        check(f.id!=13,"external tensors not supported");
        if(f.id==4||f.id==9){
            check((f.wire==2||(f.id==4&&f.wire==5))&&f.data.size%4==0&&
                  f.data.size<=4u*(t->count-n),"bad weight payload");
            memcpy(t->p+n,f.data.p,f.data.size);
            n+=f.data.size/4;
        }
    }
    check(n==t->count,"wrong weight count");
    finite_tensor(t);
}
static Bytes read_file(const char *path,size_t max){
    FILE *f=fopen(path,"rb");
    check(f!=NULL&&!fseek(f,0,SEEK_END),"cannot open input");
    long n=ftell(f);
    check(n>0&&(size_t)n<=max&&!fseek(f,0,SEEK_SET),"input size");
    uint8_t *p=malloc(n);
    check(p&&fread(p,1,n,f)==(size_t)n&&!fclose(f),"read failed");
    return (Bytes){p,n};
}
static Bytes symbols[64];
static int sizes[64],nsymbols;
// A single unknown dimension per input can be inferred from file length.
static void signature(Tensor *t,Bytes value,int count,int input){
    Bytes type=data(data(value,2),1),s=data(type,2),names[RANK]={0};
    check(number(type,1)==1&&s.p,"expected FP32 tensor with shape");
    int dims[RANK],rank=0,unknown=-1;
    EACH(f,s)if(f.id==1){
        check(rank<RANK&&f.wire==2,"unsupported rank");
        Field v=one(f.data,1,0);
        names[rank]=data(f.data,2);
        if(v.id)dims[rank]=narrow(v.number);
        else if(!input)dims[rank]=t->dim[rank];
        else{
            check(unknown<0,"more than one dynamic input dimension");
            unknown=rank;dims[rank]=1;
        }
        rank++;
    }
    int length=product(dims,rank);
    if(unknown>=0)dims[unknown]=count/length;
    check(product(dims,rank)==count,"tensor length mismatch");
    if(input)shape(t,rank,dims);
    else check(rank==t->rank&&!memcmp(dims,t->dim,rank*sizeof(int)),"output shape mismatch");
    for(int i=0;i<rank;i++)if(names[i].size){
        int j=0;
        while(j<nsymbols&&!equals(names[i],symbols[j]))j++;
        if(j==nsymbols){
            check(j<64,"symbol table");
            symbols[j]=names[i];sizes[j]=dims[i];nsymbols++;
        }
        check(sizes[j]==dims[i],"inconsistent dimension symbol");
    }
}

#include "onnx_ops.h"

#include "schedule.h"
#include "detect.h"
static void execute(Step *s){
    Bytes node=s->node,op=s->op;
    Tensor **args=s->in;
    int n=s->n;
    for(int i=0;i<n;i++)if(args[i])check(args[i]->p!=NULL,"unavailable input");
    for(int i=0;i<n;i++)if(args[i]&&args[i]->shape_vector&&!is(op,"Slice"))
        check(i==1&&is(op,"Reshape"),"INT64 only allowed in Reshape");
    check((n>0&&args[0])||is(op,"Constant"),"operator input");
    Tensor *y=s->out;
    check(y&&!y->p,"missing output");
    Tensor *x=args[0],*w=args[1];
    route="cpu";
    int before=dispatches;
    if(is(op,"Constant")){
        check(!n,"Constant inputs");allow(node,"value");
        initializer(y,data(attr(node,"value",4),5));route="constant";
    }else if(is(op,"Reshape")){
        check(n==2&&w&&w->shape_vector,"Reshape needs INT64 shape");allow(node,"allowzero");
        check(!integer(node,"allowzero",0),"allowzero not supported");
        int d[RANK],unknown=-1;
        for(int i=0;i<w->count;i++){
            int size=(int)w->p[i];
            if(!size){check(i<x->rank,"Reshape zero axis");size=x->dim[i];}
            if(size==-1){check(unknown<0,"duplicate inferred dim");unknown=i;size=1;}
            d[i]=size;
        }
        if(unknown>=0)d[unknown]=x->count/product(d,w->count);
        check(product(d,w->count)==x->count,"Reshape element count");
        shape(y,w->count,d);memcpy(y->p,x->p,x->count*4);
    }else if(is(op,"Slice")||is(op,"Concat")||is(op,"Resize")){
        channels(s);
    }else if(is(op,"LayerNormalization")||(is(op,"Softmax")&&getenv("A1_NORM"))){
        int layer=is(op,"LayerNormalization");
        allow(node,layer?"axis epsilon stash_type":"axis");
        int axis=integer(node,"axis",-1);
        check(x->rank>0&&(axis==-1||axis==x->rank-1)&&integer(node,"stash_type",1)==1,"normalization axis");
        int c=x->dim[x->rank-1];
        check(layer?(n>=2&&n<=3&&w&&w->rank==1&&w->count==c&&
              (!args[2]||(args[2]->rank==1&&args[2]->count==c))):n==1,"normalization inputs");
        shape(y,x->rank,x->dim);
        int calls=a1_normalize(layer?A1N_LAYER:A1N_SOFTMAX,x->count/c,c,real(node,"epsilon",1e-5f),
            x->p,w?w->p:NULL,args[2]?args[2]->p:NULL,y->p);
        check(calls>0,"normalization failed");
        dispatches+=calls;route="npu-reduction";
    }else if(is(op,"Conv")||is(op,"Gemm")){
        check(n>=2&&w,"need weights");
        if(is(op,"Conv"))convolution(node,x,w,args[2],y);
        else matrix(node,x,w,args[2],y,1);
    }else if(is(op,"MatMul")||is(op,"Add")||is(op,"Sub")||is(op,"Mul")){
        check(n==2&&w,"binary inputs");allow(node,"");
        if(is(op,"MatMul"))matrix(node,x,w,NULL,y,0);
        else binary(op,x,w,y);
    }else{
        check(n==1,"unary input");
        if(is(op,"MaxPool")||is(op,"AveragePool")||is(op,"GlobalAveragePool"))
            pooling(node,op,x,y);
        else unary(node,op,x,y);
    }
    if(s->activation)for(int i=0;i<y->count;i++){
        float z=y->p[i];
        y->p[i]=s->activation==1?fmaxf(0,z):z*(1/(1+expf(-z)));
    }
    finite_tensor(y);
    printf("NODE %.*s %s calls=%d elements=%d\n",(int)op.size,op.p,route,dispatches-before,y->count);
    for(int i=0;i<n;i++)if(args[i]&&!--args[i]->uses){
        release(args[i]->p,args[i]->count);args[i]->p=NULL;
    }
}
int main(int argc,char **argv){
    if(argc<5)fail("usage: a1-onnx fp16|int8|int4 model.onnx NEW_DIR input0.f32 [input1.f32 ...]");
    bits=!strcmp(argv[1],"fp16")?16:!strcmp(argv[1],"int8")?8:!strcmp(argv[1],"int4")?4:0;
    check(bits,"invalid precision");
    raw_plan=getenv("A1_RAW")!=NULL;
    Bytes model=read_file(argv[2],256u<<20);
    uint64_t opset=number(data(model,8),2);
    check(!data(data(model,8),1).size&&opset>=13&&opset<=21&&
          number(model,1)>=7&&number(model,1)<=10,"need standard opset 13..21 and IR 7..10");
    Bytes graph=data(model,7);
    EACH(f,model)check(f.id!=25&&f.id!=20,"functions/training not supported");
    int inputs=0,outputs=0,nodes=0;
    EACH(f,graph){
        check(f.id!=15,"sparse weights not supported");
        if(f.id==5)initializer(lookup(data(f.data,8),1),f.data);
    }
    EACH(f,graph)if(f.id==11){
        Bytes name=data(f.data,1);
        check(4+inputs<argc,"missing input file");
        Tensor *t=lookup(name,1);
        Bytes in=read_file(argv[4+inputs++],4u*LIMIT);
        check(!(in.size%4),"input byte count");
        signature(t,f.data,in.size/4,1);
        memcpy(t->p,in.p,in.size);free((void*)in.p);
        finite_tensor(t);
    }
    check(4+inputs==argc,"extra inputs");
    // First pass records use counts. Retain graph outputs until serialization.
    EACH(f,graph)if(f.id==1){
        check(++nodes<=MAX_NODES&&f.wire==2,"node limit");
        EACH(a,f.data)if(a.id==1&&a.data.size){
            Tensor *t=lookup(a.data,0);check(t!=NULL,"unbound input");t->uses++;
        }
        lookup(data(f.data,2),1);
    }
    EACH(f,graph)if(f.id==12){
        Tensor *t=lookup(data(f.data,1),0);
        check(t&&++outputs<=32,"invalid output");t->uses++;
    }
    check(nodes&&outputs,"empty graph");
    int steps=compile_steps(graph);
    for(int i=0;i<steps;i++)execute(plan+i);
    printf("PLAN nodes=%d steps=%d allocs=%zu reuse=%zu reused_bytes=%zu\n",nodes,steps,allocs,hits,4*reused);
    check(dispatches>0,"no NPU operations");
    EACH(f,graph)if(f.id==12){
        Tensor *t=require(data(f.data,1));
        check(!t->shape_vector,"output must be FP32");
        signature(t,f.data,t->count,0);
    }
    if(getenv("A1_DETECT"))detect_heads(graph,outputs);
    check(!mkdir(argv[3],0700),"output directory must be new");
    int index=0;
    EACH(f,graph)if(f.id==12){
        Tensor *t=require(data(f.data,1));
        char path[1024];
        int n=snprintf(path,sizeof path,"%s/%d.f32",argv[3],index);
        check(n>0&&n<(int)sizeof path,"output path");
        FILE *out=fopen(path,"wbx");
        check(out&&fwrite(t->p,4,t->count,out)==(size_t)t->count&&!fclose(out),"write output");
        printf("OUTPUT %d shape",index++);
        for(int i=0;i<t->rank;i++)printf(" %d",t->dim[i]);
        printf(" elements=%d\n",t->count);
        if(getenv("A1_TOP1")&&t->rank==2){
            printf("TOP1");
            for(int r=0;r<t->dim[0];r++){
                const float *p=t->p+r*t->dim[1];
                int best=0;
                for(int j=1;j<t->dim[1];j++)if(p[j]>p[best])best=j;
                printf(" %d",best);
            }
            puts("");
        }
    }
    printf("ONNX_PASS bits=%d nodes=%d calls=%d peak_tensor_bytes=%zu\n",bits,nodes,dispatches,peak*4);
    for(int i=0;i<nvalues;i++)free(values[i].p);
    for(int i=0;i<64;i++)free(pool[i].p);
    free((void*)model.p);
    return 0;
}
