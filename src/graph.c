// SPDX-License-Identifier: MIT
#include "graph.h"
#include "plan.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

struct slot {
    A1Node op;
    A1Tensor value;
    A1Plan *plan;
    size_t length;
};
struct A1Graph {
    unsigned count;
    struct slot slots[];
};

void a1_graph_free(A1Graph *g){
    if(!g)return;
    for(unsigned i=0;i<g->count;i++){
        a1_plan_free(g->slots[i].plan);
        free(g->slots[i].value.p);
    }
    free(g);
}

static int infer(A1Graph *g,unsigned i,A1Node op){
    struct slot *s=g->slots+i;
    if((op.kind==A1_G_INPUT)!=(i==0)||op.kind<A1_G_INPUT||op.kind>A1_G_ADD_RELU)return -1;
    if(op.kind!=A1_G_MM&&(op.backend!=A1_CPU||op.core))return -1;
    size_t dim[]={op.rows,op.cols};
    if(op.kind<=A1_G_CONST){
        if(!op.rows||!op.cols||op.rows>2048||op.cols>2048)return -1;
        if(op.kind==A1_G_CONST&&(!op.data||op.capacity<dim[0]*dim[1]))return -1;
    }else{
        if(op.lhs>=i||op.rhs>=i)return -1;
        const A1Tensor *a=&g->slots[op.lhs].value,*b=&g->slots[op.rhs].value;
        dim[0]=a->dim[0];dim[1]=a->dim[1];
        if(op.kind==A1_G_MM){
            if(op.backend<A1_CPU||op.backend>A1_W4A16||op.core>1||a->dim[1]!=b->dim[0])return -1;
            int cache=op.backend==A1_FP16&&g->slots[op.rhs].op.kind==A1_G_CONST;
            if(op.core&&!cache)return -1;
            if(cache&&dim[0]*((dim[1]+31)&~(size_t)31)>131072)return -1;
            dim[1]=b->dim[1];
        }else if(op.kind<=A1_G_MUL||op.kind==A1_G_ADD_RELU){
            for(unsigned axis=0;axis<2;axis++){
                size_t x=a->dim[axis],y=b->dim[axis];
                if(x!=y&&x!=1&&y!=1)return -1;
                dim[axis]=x>y?x:y;
            }
        }
    }
    s->op=op;s->op.data=NULL;
    s->length=dim[0]*dim[1];
    float *p=calloc(s->length,sizeof *p);
    if(!p||a1_view(&s->value,p,s->length,2,dim)){free(p);return -1;}
    if(op.kind==A1_G_CONST){
        for(size_t j=0;j<s->length;j++)if(!isfinite(op.data[j]))return -1;
        memcpy(p,op.data,s->length*sizeof *p);
    }
    return 0;
}

A1Graph *a1_graph_new(const A1Node *nodes,unsigned count){
    if(!nodes||!count||count>128)return NULL;
    A1Graph *g=calloc(1,sizeof *g+count*sizeof(struct slot));
    if(!g)return NULL;
    g->count=count;
    for(unsigned i=0;i<count;i++)if(infer(g,i,nodes[i]))goto fail;
    // Only after checking the entire DAG do we allocate any NPU resources.
    for(unsigned i=0;i<count;i++){
        A1Node op=nodes[i];
        if(op.kind!=A1_G_MM||op.backend!=A1_FP16||nodes[op.rhs].kind!=A1_G_CONST)continue;
        A1Tensor a=g->slots[op.lhs].value,b=g->slots[op.rhs].value;
        g->slots[i].plan=a1_plan_new(a.dim[0],b.dim[0],b.dim[1],b.p,op.core);
        if(!g->slots[i].plan)goto fail;
    }
    return g;
fail:
    a1_graph_free(g);
    return NULL;
}

int a1_graph_shape(const A1Graph *g,unsigned *rows,unsigned *cols){
    if(!g||!rows||!cols)return -1;
    const A1Tensor *v=&g->slots[g->count-1].value;
    *rows=v->dim[0];*cols=v->dim[1];return 0;
}

int a1_graph_run(A1Graph *g,const float *input,size_t in_len,float *output,size_t out_len){
    if(!g||!input||!output)return -1;
    struct slot *s=g->slots,*last=s+g->count-1;
    if(in_len<s->length||out_len<last->length)return -1;
    for(size_t i=0;i<s->length;i++)if(!isfinite(input[i]))return -1;
    memcpy(s->value.p,input,s->length*sizeof(float));
    for(unsigned i=1;i<g->count;i++){
        A1Node op=s[i].op;
        if(op.kind==A1_G_CONST)continue;
        A1Tensor a=s[op.lhs].value,b=s[op.rhs].value,y=s[i].value;
        int rc;
        switch(op.kind){
        case A1_G_MM:
            rc=s[i].plan?a1_plan_run(s[i].plan,a.dim[0],a.p,y.p):
                a1_matmul(y,a,b,op.backend);
            break;
        case A1_G_ADD: case A1_G_MUL:
            rc=a1_binary(y,a,b,op.kind==A1_G_ADD?A1_ADD:A1_MUL);
            break;
        case A1_G_ADD_RELU:
            // Graph-owned slots are dense two-dimensional arrays.
            for(size_t row=0;row<y.dim[0];row++)for(size_t col=0;col<y.dim[1];col++){
                float av=a.p[(a.dim[0]==1?0:row)*a.dim[1]+(a.dim[1]==1?0:col)];
                float bv=b.p[(b.dim[0]==1?0:row)*b.dim[1]+(b.dim[1]==1?0:col)];
                if(!isfinite(av+bv))return -1;
                y.p[row*y.dim[1]+col]=fmaxf(0,av+bv);
            }
            rc=0;break;
        case A1_G_RELU: rc=a1_unary(y,a,A1_RELU,0);break;
        case A1_G_SILU: rc=a1_unary(y,a,A1_SILU,0);break;
        case A1_G_SOFTMAX: rc=a1_unary(y,a,A1_SOFTMAX,0);break;
        case A1_G_RMSNORM: rc=a1_unary(y,a,A1_RMSNORM,1e-6f);break;
        default:return -1;
        }
        if(rc)return -1;
        for(size_t j=0;j<s[i].length;j++)if(!isfinite(y.p[j]))return -1;
    }
    memcpy(output,last->value.p,last->length*sizeof(float));
    return 0;
}
