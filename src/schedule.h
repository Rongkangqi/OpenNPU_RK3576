// SPDX-License-Identifier: MIT
// Lower each ONNX edge to a Tensor pointer once. Only fuse adjacent nodes
// when the intermediate has exactly one consumer (including graph outputs).
typedef struct {
    Bytes node,op;
    Tensor *in[8],*out;
    int n,activation;
} Step;
static Step plan[MAX_NODES];
static int compile_steps(Bytes graph){
    int size=0;
    EACH(f,graph)if(f.id==1){
        Step *s=plan+size++;
        s->node=f.data;s->op=data(f.data,4);
        check(s->op.size&&s->op.size<=64&&!data(f.data,7).size&&!data(f.data,8).size,"unsupported op/domain");
        EACH(a,f.data)if(a.id==1){
            check(s->n<8,"too many inputs");
            if(a.data.size){
                s->in[s->n]=lookup(a.data,0);
                check(s->in[s->n]!=NULL,"input binding");
            }
            s->n++;
        }
        s->out=lookup(data(f.data,2),0);
    }
    if(raw_plan)return size;
    int count=0;
    for(int i=0;i<size;i++){
        Step s=plan[i];
        if((is(s.op,"Conv")||is(s.op,"Gemm")||is(s.op,"MatMul"))&&
           s.out->uses==1&&i+1<size){
            Step a=plan[i+1];
            if(a.n==1&&a.in[0]==s.out&&is(a.op,"Relu")){
                allow(a.node,"");s.activation=1;s.out=a.out;i++;
            }
        }
        if(!s.activation&&is(s.op,"Conv")&&s.out->uses==2&&i+2<size){
            Step a=plan[i+1],b=plan[i+2];
            if(is(a.op,"Sigmoid")&&a.n==1&&a.in[0]==s.out&&a.out->uses==1&&
               is(b.op,"Mul")&&b.n==2&&
               ((b.in[0]==s.out&&b.in[1]==a.out)||(b.in[1]==s.out&&b.in[0]==a.out))){
                allow(a.node,"");allow(b.node,"");
                s.activation=2;s.out=b.out;i+=2;
            }
        }
        plan[count++]=s;
    }
    return count;
}
static void channels(Step *s){
    Tensor *x=s->in[0],*y=s->out;
    int d[RANK];
    memcpy(d,x->dim,sizeof d);
    if(is(s->op,"Concat")){
        allow(s->node,"axis");
        int axis=integer(s->node,"axis",RANK);
        if(axis<0)axis+=x->rank;
        check(axis>=0&&axis<x->rank,"concat axis");
        d[axis]=0;
        for(int i=0;i<s->n;i++){
            Tensor *a=s->in[i];check(a&&a->rank==x->rank,"concat rank");
            for(int j=0;j<x->rank;j++)if(j!=axis)check(d[j]==a->dim[j],"concat dimensions");
            d[axis]+=a->dim[axis];
        }
        shape(y,x->rank,d);
        int rows=product(d,axis),at=0;
        for(int i=0;i<rows;i++)for(int j=0;j<s->n;j++){
            Tensor *a=s->in[j];int len=a->count/rows;
            memcpy(y->p+at,a->p+i*len,4*len);at+=len;
        }
    }else if(is(s->op,"Slice")){
        allow(s->node,"");
        check(s->n==4,"only single axis slice");
        for(int i=1;i<4;i++)check(s->in[i]&&s->in[i]->shape_vector&&s->in[i]->count==1,"slice argument");
        int start=s->in[1]->p[0],end=s->in[2]->p[0],axis=s->in[3]->p[0];
        if(axis<0)axis+=x->rank;
        check(axis>=0&&axis<x->rank&&start>=0&&start<end,"slice bounds");
        if(end>d[axis])end=d[axis];
        d[axis]=end-start;
        shape(y,x->rank,d);
        int rows=product(d,axis),block=product(d+axis+1,x->rank-axis-1);
        for(int i=0;i<rows;i++)memcpy(y->p+i*(y->count/rows),
            x->p+(i*x->dim[axis]+start)*block,4*(y->count/rows));
    }else{
        allow(s->node,"mode nearest_mode coordinate_transformation_mode cubic_coeff_a exclude_outside extrapolation_value");
        Tensor *scale=s->in[2];
        check(x->rank==4&&s->n==3&&!s->in[1]&&scale&&scale->count==4&&
              is(data(attr(s->node,"mode",3),4),"nearest")&&
              is(data(attr(s->node,"nearest_mode",3),4),"floor")&&
              is(data(attr(s->node,"coordinate_transformation_mode",3),4),"asymmetric")&&
              scale->p[0]==1&&scale->p[1]==1&&scale->p[2]==2&&scale->p[3]==2,"only NCHW nearest 2x");
        d[2]*=2;d[3]*=2;shape(y,4,d);
        for(int r=0;r<y->count/d[3];r++)for(int j=0;j<d[3];j++)
            y->p[r*d[3]+j]=x->p[(r/2)*x->dim[3]+j/2];
    }
}
