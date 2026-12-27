// SPDX-License-Identifier: MIT
#pragma once
#include "inference.h"
namespace opennpu {
inline int infer(const char *model,const char *output,unsigned count,const char *const *inputs,
                 int bits=16,const char *runner="./a1-onnx"){
    return a1_infer_files(runner,bits,model,output,count,inputs);
}
class Queue final {
    A1Queue *q_;
public:
    Queue(unsigned m,unsigned k,unsigned n,int bits,unsigned depth,const float *weights)
        : q_(a1q_open(m,k,n,bits,depth,weights)) {}
    ~Queue(){ a1q_close(q_); }
    Queue(const Queue&)=delete;
    Queue& operator=(const Queue&)=delete;
    Queue(Queue&& other) noexcept : q_(other.q_){other.q_=nullptr;}
    explicit operator bool() const noexcept {return q_!=nullptr;}
    int submit(const float *input,uint64_t tag){return a1q_submit(q_,input,tag);}
    int take(float *output,uint64_t &tag,bool wait=true){return a1q_take(q_,output,&tag,wait);}
};
inline int normalize(A1Norm op,unsigned m,unsigned n,const float *x,float *y,float eps=1e-5f,
                     const float *gain=nullptr,const float *bias=nullptr){
    return a1_normalize(op,m,n,eps,x,gain,bias,y);
}
}
