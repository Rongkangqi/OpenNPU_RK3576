// SPDX-License-Identifier: MIT
// Bounded NCHW lowering. Only explicit host operations run on the CPU.
#pragma once
static int smaller(int a,int b){return a<b?a:b;}
static int broadcast(int a,int b){
    check(a==b||a==1||b==1,"incompatible broadcast");
    return a==1?b:a;
}
// Flatten the broadcast coordinates, skipping trailing matrix dimensions.
static int offset(const Tensor *t,int skip,const Tensor *out,int flat){
    int pos=0,stride=1;
    for(int i=t->rank-skip-1;i>=0;i--){
        int d=out->dim[out->rank-t->rank+i];
        if(t->dim[i]!=1)pos+=(flat%d)*stride;
        flat/=d;stride*=t->dim[i];
    }
    return pos;
}
static void multiply(int m,int k,int n,const float *x,const float *w,float *y){
    check(n<=2048,"N above 2048");
    for(int z=0;z<k;z+=2048){
        int depth=smaller(2048,k-z);
        for(int i=0;i<m;i+=2048){
            int rows=smaller(2048,m-i);
            float *block=NULL,*part=NULL;
            const float *src=x+i*k+z;
            float *dst=y+i*n;
            if(depth!=k){
                block=reserve(rows*depth);
                for(int a=0;a<rows;a++)memcpy(block+a*depth,src+a*k,depth*4);
                src=block;
            }
            if(z)part=reserve(rows*n);
            int rc=bits==16?a1_mm(rows,depth,n,src,w+z*n,z?part:dst):
                            a1_qmm(rows,depth,n,bits,src,w+z*n,z?part:dst);
            check(!rc,"NPU matrix call failed");
            dispatches++;
            if(part){
                for(int u=0;u<rows*n;u++)dst[u]+=part[u];
                release(part,rows*n);
            }
            if(block)release(block,rows*depth);
        }
    }
    route=bits==16?"npu-mm-fp16":bits==8?"npu-mm-w8":"npu-mm-w4";
}
static float *transpose(Tensor *x){
    float *p=reserve(x->count);
    for(int i=0;i<x->dim[0];i++)for(int j=0;j<x->dim[1];j++)
        p[j*x->dim[0]+i]=x->p[i*x->dim[1]+j];
    return p;
}
static void matrix(Bytes node,Tensor *x,Tensor *w,Tensor *bias,Tensor *y,int gemm){
    if(gemm)allow(node,"alpha beta transA transB");
    int a=integer(node,"transA",0),b=integer(node,"transB",0);
    int rx=x->rank,rw=w->rank;
    check(rx>=2&&rw>=2&&(!gemm||(rx==2&&rw==2))&&
          (a==0||a==1)&&(b==0||b==1),"matrix rank/transpose");
    int rank=rx>rw?rx:rw,d[RANK];
    for(int i=0;i<rank-2;i++){
        int ia=i+rx-rank,ib=i+rw-rank;
        d[i]=broadcast(ia<0?1:x->dim[ia],ib<0?1:w->dim[ib]);
    }
    int m=d[rank-2]=x->dim[rx-2+a],k=x->dim[rx-1-a],n=d[rank-1]=w->dim[rw-1-b];
    check(k==w->dim[rw-2+b],"K mismatch");
    shape(y,rank,d);
    float *A=a?transpose(x):x->p,*B=b?transpose(w):w->p;
    for(int i=0;i<product(d,rank-2);i++)
        multiply(m,k,n,A+offset(x,2,y,i)*m*k,B+offset(w,2,y,i)*k*n,y->p+i*m*n);
    if(a)release(A,x->count);
    if(b)release(B,w->count);
    if(gemm){
        float alpha=real(node,"alpha",1),beta=real(node,"beta",1);
        if(bias){
            check(bias->rank<=2,"Gemm bias rank");
            for(int i=0;i<bias->rank;i++){
                int dim=d[2-bias->rank+i];
                check(broadcast(dim,bias->dim[i])==dim,"Gemm bias shape");
            }
        }
        for(int i=0;i<y->count;i++)
            y->p[i]=alpha*y->p[i]+(bias?beta*bias->p[offset(bias,0,y,i)]:0);
    }
}
static int exact8(Tensor *t,int bound){
    for(int i=0;i<t->count;i++){
        float v=t->p[i];
        if(fabsf(v)>bound||v!=truncf(v))return 0;
    }
    return 1;
}
static int spatial_ok(Tensor *x,int maxc){
    return x->rank==4&&x->dim[1]<=maxc&&x->dim[2]>=4&&x->dim[2]<=128&&
           x->dim[3]>=4&&x->dim[3]<=128&&!(x->dim[3]%2)&&
           x->dim[2]*x->dim[3]*((maxc+31)&~31)<=262144;
}
static int8_t *bytes8(int n){
    int8_t *p=calloc(n,1);
    check(p!=NULL,"spatial scratch");
    return p;
}
static void hwc(const Tensor *x,int batch,int8_t *p,int stride,int base){
    int c=x->dim[1],area=x->dim[2]*x->dim[3];
    for(int i=0;i<area;i++)for(int j=0;j<c;j++)
        p[i*stride+base+j]=(int8_t)x->p[(batch*c+j)*area+i];
}
static void nchw(Tensor *y,int batch,const int8_t *p){
    int c=y->dim[1],area=y->dim[2]*y->dim[3];
    for(int i=0;i<area;i++)for(int j=0;j<c;j++)
        y->p[(batch*c+j)*area+i]=p[i*c+j];
}
// Lower residual add/sub to a 1x1 convolution [I | +/-I]. Refuse lossy
// saturation: the selected FP32 inputs must be small exact integers.
static void residual(Tensor *x,Tensor *w,Tensor *y,int sign){
    int c=x->dim[1],h=x->dim[2],d=x->dim[3];
    int8_t *src=bytes8(h*d*c*2),*filter=bytes8(c*c*2),*dst=bytes8(h*d*c);
    for(int j=0;j<c;j++){
        filter[j*2*c+j]=1;
        filter[j*2*c+c+j]=sign;
    }
    for(int b=0;b<x->dim[0];b++){
        hwc(x,b,src,2*c,0);hwc(w,b,src,2*c,c);
        check(!a1_conv8(h,d,2*c,c,1,0,src,filter,dst),"NPU residual failed");
        nchw(y,b,dst);dispatches++;
    }
    route=sign==1?"npu-add-conv8":"npu-sub-conv8";
    free(src);free(filter);free(dst);
}
static void binary(Bytes op,Tensor *x,Tensor *w,Tensor *y){
    int rank=x->rank>w->rank?x->rank:w->rank,d[RANK];
    for(int i=0;i<rank;i++){
        int a=i+x->rank-rank,b=i+w->rank-rank;
        d[i]=broadcast(a<0?1:x->dim[a],b<0?1:w->dim[b]);
    }
    shape(y,rank,d);
    if(bits==8&&!is(op,"Mul")&&spatial_ok(x,64)&&w->rank==4&&
       !memcmp(x->dim,w->dim,sizeof d)&&exact8(x,63)&&exact8(w,63)){
        residual(x,w,y,is(op,"Add")?1:-1);return;
    }
    for(int i=0;i<y->count;i++){
        float a=x->p[offset(x,0,y,i)],b=w->p[offset(w,0,y,i)];
        y->p[i]=is(op,"Add")?a+b:is(op,"Sub")?a-b:a*b;
    }
}
static void unary(Bytes node,Bytes op,Tensor *x,Tensor *y){
    if(is(op,"Transpose")){
        allow(node,"perm");
        int rank=x->rank,perm[RANK],dims[RANK],seen=0;
        for(int i=0;i<rank;i++)perm[i]=rank-1-i;
        vector(node,"perm",perm,rank);
        for(int i=0;i<rank;i++){
            int a=perm[i];
            check(a>=0&&a<rank&&!(seen&(1<<a)),"invalid permutation");
            seen|=1<<a;dims[i]=x->dim[a];
        }
        shape(y,rank,dims);
        for(int pos=0;pos<y->count;pos++){
            int index[RANK],rem=pos,src=0;
            for(int j=rank-1;j>=0;j--){index[perm[j]]=rem%dims[j];rem/=dims[j];}
            for(int j=0;j<rank;j++)src=src*x->dim[j]+index[j];
            y->p[pos]=x->p[src];
        }
        return;
    }
    if(is(op,"Flatten")){
        allow(node,"axis");
        int axis=integer(node,"axis",1);
        if(axis<0)axis+=x->rank;
        check(axis>=0&&axis<=x->rank,"Flatten axis");
        shape(y,2,(int[]){product(x->dim,axis),product(x->dim+axis,x->rank-axis)});
        memcpy(y->p,x->p,4*x->count);
        return;
    }
    shape(y,x->rank,x->dim);
    if(is(op,"Softmax")){
        allow(node,"axis");
        int axis=integer(node,"axis",-1);
        check(x->rank&&(axis==-1||axis==x->rank-1),"Softmax needs final axis");
        int n=x->dim[x->rank-1];
        for(int i=0;i<x->count;i+=n){
            float max=x->p[i],sum=0;
            for(int j=1;j<n;j++)max=fmaxf(max,x->p[i+j]);
            for(int j=0;j<n;j++)sum+=(y->p[i+j]=expf(x->p[i+j]-max));
            for(int j=0;j<n;j++)y->p[i+j]/=sum;
        }
        return;
    }
    allow(node,"");
    if(is(op,"Relu")&&bits==8&&spatial_ok(x,128)&&exact8(x,127)){
        int c=x->dim[1],h=x->dim[2],d=x->dim[3];
        int8_t *a=bytes8(c*h*d),*b=bytes8(c*h*d);
        for(int i=0;i<x->dim[0];i++){
            hwc(x,i,a,c,0);
            check(!a1_relu8(h,d,c,a,b),"NPU ReLU failed");
            nchw(y,i,b);dispatches++;
        }
        route="npu-relu8";free(a);free(b);return;
    }
    check(is(op,"Relu")||is(op,"Identity")||is(op,"Sigmoid"),"unsupported operator");
    for(int i=0;i<x->count;i++){
        float v=x->p[i];
        y->p[i]=is(op,"Relu")?fmaxf(v,0):is(op,"Identity")?v:1/(1+expf(-v));
    }
}

// Expand [C,1,3,3] into an OHWI diagonal filter for the native convolution.
// The absolute sum bound guarantees that the DPU never clips its result.
static int depthwise(Tensor *x,Tensor *w,Tensor *y){
    if(!exact8(x,127)||!exact8(w,127))return 0;
    int c=x->dim[1],h=x->dim[2],d=x->dim[3];
    float max=0;
    for(int i=0;i<x->count;i++)max=fmaxf(max,fabsf(x->p[i]));
    for(int j=0;j<c;j++){
        float norm=0;
        for(int k=0;k<9;k++)norm+=fabsf(w->p[j*9+k]);
        if(norm*max>127)return 0;
    }
    int8_t *src=bytes8(c*h*d),*f=bytes8(c*9*c),*dst=bytes8(c*h*d);
    for(int j=0;j<c;j++)for(int k=0;k<9;k++)f[(j*9+k)*c+j]=w->p[j*9+k];
    for(int i=0;i<x->dim[0];i++){
        hwc(x,i,src,c,0);
        check(!a1_conv8(h,d,c,c,3,0,src,f,dst),"NPU depthwise failed");
        nchw(y,i,dst);dispatches++;
    }
    free(src);free(f);free(dst);route="npu-depthwise-conv8";return 1;
}
static void convolution(Bytes node,Tensor *x,Tensor *w,Tensor *bias,Tensor *y){
    allow(node,"group kernel_shape strides dilations pads auto_pad");
    check(x->rank==4&&w->rank==4,"need NCHW convolution");
    int batch=x->dim[0],c=x->dim[1],h=x->dim[2],width=x->dim[3];
    int outputs=w->dim[0],depth=w->dim[1],kh=w->dim[2],kw=w->dim[3];
    int groups=integer(node,"group",1);
    check(groups>0&&c%groups==0&&depth==c/groups&&outputs%groups==0&&
          (!bias||(bias->rank==1&&bias->count==outputs)),"Conv channels or bias");
    int kernel[2]={kh,kw},s[2]={1,1},d[2]={1,1},p[4]={0};
    vector(node,"kernel_shape",kernel,2);
    vector(node,"strides",s,2);vector(node,"dilations",d,2);vector(node,"pads",p,4);
    check(kernel[0]==kh&&kernel[1]==kw,"kernel size");
    Bytes pad=data(attr(node,"auto_pad",3),4);
    int out[4]={batch,outputs};
    for(int i=0;i<2;i++){
        check(s[i]>0&&s[i]<=1024&&d[i]>0&&d[i]<=1024&&kernel[i]<=256&&
              p[i]>=0&&p[i+2]>=0,"invalid convolution geometry");
        int extent=d[i]*(kernel[i]-1)+1,len=x->dim[i+2];
        if(is(pad,"SAME_UPPER")||is(pad,"SAME_LOWER")){
            check(!attr(node,"pads",7).p,"ambiguous pads");
            int total=(len-1)/s[i]*s[i]+extent-len;
            if(total<0)total=0;
            p[i]=(total+is(pad,"SAME_LOWER"))/2;p[i+2]=total-p[i];
        }else check(!pad.size||is(pad,"NOTSET")||(is(pad,"VALID")&&!p[i]&&!p[i+2]),"auto_pad");
        int span=len+p[i]+p[i+2]-extent;
        check(span>=0,"no Conv output");
        out[2+i]=span/s[i]+1;
    }
    shape(y,4,out);
    if(bits==8&&!bias&&groups==c&&outputs==c&&kh==3&&kw==3&&
       p[0]==1&&p[1]==1&&p[2]==1&&p[3]==1&&s[0]==1&&s[1]==1&&
       d[0]==1&&d[1]==1&&spatial_ok(x,128)&&depthwise(x,w,y))return;
    int rows=batch*out[2]*out[3],area=out[2]*out[3],k=depth*kh*kw,n=outputs/groups;
    // For FP16 depthwise convolution, process sixteen independent channels
    // as a block diagonal matrix, keeping K small enough for the CBUF.
    int bundle=bits==16&&!raw_plan&&groups==c&&outputs==c&&c%16==0&&kh*kw<=9?16:1;
    if(bundle>1){depth*=bundle;groups/=bundle;k*=bundle;n*=bundle;}
    check(k<=16384&&n<=2048,"Conv matrix size");
    int block=smaller(rows,smaller(2048,1048576/k));
    float *a=reserve(block*k),*b=reserve(k*n),*r=reserve(block*n);
    for(int g=0;g<groups;g++){
        for(int j=0;j<n;j++)for(int z=0;z<k;z++){
            int group_k=k/bundle;
            b[z*n+j]=bundle==1||z/group_k==j?w->p[(g*n+j)*group_k+z%group_k]:0;
        }
        for(int start=0;start<rows;start+=block){
            int m=smaller(block,rows-start);
            for(int i=0;i<m;i++){
                int pos=start+i,channel=pos/area*c+g*depth;
                int top=pos%area/out[3]*s[0]-p[0],left=pos%out[3]*s[1]-p[1];
                for(int z=0;z<k;z++){
                    int u=top+z/kw%kh*d[0],v=left+z%kw*d[1];
                    a[i*k+z]=(u<0||v<0||u>=h||v>=width)?0:
                        x->p[((channel+z/(kh*kw))*h+u)*width+v];
                }
            }
            multiply(m,k,n,a,b,r);
            for(int i=0;i<m;i++)for(int j=0;j<n;j++){
                int pos=start+i,col=g*n+j;
                y->p[(pos/area*outputs+col)*area+pos%area]=r[i*n+j]+(bias?bias->p[col]:0);
            }
        }
    }
    release(a,block*k);release(b,k*n);release(r,block*n);
}

// Gather the four phases of each 2x2 cell into channels. A 1x1
// convolution sums them, then a power-of-two division restores the mean.
// Pad to at least 4x4 sites for the direct convolution template.
static int mean4(Tensor *x,Tensor *y){
    int c=x->dim[1],h=x->dim[2],w=x->dim[3],area=h*w/4;
    if(c>32||h>128||w>128||h%2||w%2||!exact8(x,127))return 0;
    float high=0;
    for(int i=0;i<x->count;i++)high=fmaxf(high,fabsf(x->p[i]));
    if(high>31)return 0;
    int rows=(area+31)/32;
    if(rows<4)rows=4;
    if(rows*32*((4*c+31)&~31)>262144)return 0;
    int8_t *a=bytes8(rows*32*c*4),*b=bytes8(rows*32*c),*f=bytes8(c*c*4);
    for(int j=0;j<c;j++)for(int k=0;k<4;k++)f[(j*c+j)*4+k]=1;
    for(int n=0;n<x->dim[0];n++){
        for(int j=0;j<c;j++)for(int i=0;i<area;i++){
            int base=(n*c+j)*h*w+i/(w/2)*2*w+i%(w/2)*2;
            for(int z=0;z<4;z++)a[(i*c+j)*4+z]=(int8_t)x->p[base+(z/2)*w+z%2];
        }
        check(!a1_conv8(rows,32,4*c,c,1,0,a,f,b),"NPU AveragePool failed");
        for(int j=0;j<c;j++)for(int i=0;i<area;i++)y->p[(n*c+j)*area+i]=b[i*c+j]*.25f;
        dispatches++;
    }
    free(a);free(b);free(f);route="npu-mean-conv8";return 1;
}
static void pooling(Bytes node,Bytes op,Tensor *x,Tensor *y){
    check(x->rank==4,"pool needs NCHW");
    int batch=x->dim[0],c=x->dim[1],h=x->dim[2],d=x->dim[3];
    int max=is(op,"MaxPool"),global=is(op,"GlobalAveragePool");
    int k[2]={h,d},s[2]={1,1},p[4]={0};
    if(global)allow(node,"");
    else{
        allow(node,"kernel_shape strides pads ceil_mode count_include_pad auto_pad storage_order");
        Bytes ap=data(attr(node,"auto_pad",3),4);
        check((!ap.size||is(ap,"NOTSET"))&&!integer(node,"storage_order",0),"pool options");
        check(attr(node,"kernel_shape",7).p&&!integer(node,"ceil_mode",0),"pool attributes");
        vector(node,"kernel_shape",k,2);vector(node,"strides",s,2);vector(node,"pads",p,4);
        if(max&&k[0]==5&&k[1]==5&&s[0]==1&&s[1]==1&&p[0]==2&&p[1]==2&&p[2]==2&&p[3]==2){
            shape(y,4,x->dim);
            for(int i=0;i<x->count;i++){
                int row=i/d%h,col=i%d;
                float v=-INFINITY;
                for(int u=-2;u<=2;u++)if(row+u>=0&&row+u<h)
                    for(int t=-2;t<=2;t++)if(col+t>=0&&col+t<d)
                        v=fmaxf(v,x->p[i+u*d+t]);
                y->p[i]=v;
            }
            return;
        }
        for(int i=0;i<4;i++)check(!p[i],"pool padding");
    }
    check(k[0]>0&&k[1]>0&&k[0]<=h&&k[1]<=d&&s[0]>0&&s[1]>0,"pool geometry");
    int oh=(h-k[0])/s[0]+1,ow=(d-k[1])/s[1]+1,depth=k[0]*k[1];
    shape(y,4,(int[]){batch,c,oh,ow});
    if(!max&&bits==8&&k[0]==2&&k[1]==2&&s[0]==2&&s[1]==2&&mean4(x,y))return;
    if(max&&bits==8&&k[0]==2&&k[1]==2&&s[0]==2&&s[1]==2&&
       h%4==0&&d%4==0&&h<=128&&d<=128&&c<=128&&h*d*((c+15)&~15)<=262144&&exact8(x,127)){
        int8_t *a=bytes8(h*d*c),*b=bytes8(h*d*c/4);
        for(int i=0;i<batch;i++){
            hwc(x,i,a,c,0);
            check(!a1_maxpool8(h,d,c,a,b),"NPU MaxPool failed");
            nchw(y,i,b);dispatches++;
        }
        free(a);free(b);route="npu-maxpool8";return;
    }
    check(depth<=1048576,"pool window too large");
    int block=smaller(2048,1048576/depth);
    float *windows=max?NULL:reserve(block*depth),*ones=max?NULL:reserve(depth);
    if(!max)for(int j=0;j<depth;j++)ones[j]=1;
    for(int start=0;start<y->count;start+=block){
        int rows=smaller(block,y->count-start);
        for(int i=0;i<rows;i++){
            int pos=start+i;
            int base=(pos/(oh*ow)*h+pos/ow%oh*s[0])*d+pos%ow*s[1];
            float v=-INFINITY;
            for(int j=0;j<depth;j++){
                float z=x->p[base+j/k[1]*d+j%k[1]];
                if(max)v=fmaxf(z,v);
                else windows[i*depth+j]=z;
            }
            if(max)y->p[pos]=v;
        }
        if(!max){
            multiply(rows,depth,1,windows,ones,y->p+start);
            for(int i=0;i<rows;i++)y->p[start+i]/=depth;
        }
    }
    if(!max){
        release(windows,block*depth);release(ones,depth);
        route="npu-mean-dot";
    }
}
