// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
#define A1_RANK 4
// Borrowed FP32 view. Strides and capacity are measured in elements.
// Use constructors. The caller owns the memory and supplies disjoint output buffers.
typedef struct {
    float *p;
    size_t capacity,dim[A1_RANK],stride[A1_RANK];
    unsigned rank;
} A1Tensor;
typedef enum { A1_ADD,A1_MUL,A1_RELU,A1_SILU,A1_SOFTMAX,A1_RMSNORM } A1Op;
typedef enum { A1_CPU,A1_FP16,A1_W8A8,A1_W4A16 } A1Backend;
int a1_view(A1Tensor *out,float *data,size_t capacity,unsigned rank,const size_t *dims);
int a1_reshape(A1Tensor *out,A1Tensor in,unsigned rank,const size_t *dims);
int a1_swap_axes(A1Tensor *out,A1Tensor in,unsigned i,unsigned j);
int a1_copy(A1Tensor out,A1Tensor in);
int a1_binary(A1Tensor out,A1Tensor a,A1Tensor b,A1Op op);
int a1_unary(A1Tensor out,A1Tensor in,A1Op op,float eps);
int a1_matmul(A1Tensor out,A1Tensor a,A1Tensor b,A1Backend backend);
