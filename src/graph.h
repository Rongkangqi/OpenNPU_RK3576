// SPDX-License-Identifier: MIT
#pragma once
#include "tensor.h"

// A static matrix graph, in topological order. Node zero is the only input.
// CONST data is copied at creation. Capacity and lengths count floats, not bytes.
typedef enum {
    A1_G_INPUT, A1_G_CONST, A1_G_MM, A1_G_ADD, A1_G_MUL,
    A1_G_RELU, A1_G_SILU, A1_G_SOFTMAX, A1_G_RMSNORM, A1_G_ADD_RELU
} A1Kind;
typedef struct {
    A1Kind kind;
    unsigned lhs,rhs;
    A1Backend backend;      // only MM supports non-CPU backends
    unsigned core;          // only FP16 with constant RHS supports core 1
    unsigned rows,cols;     // INPUT, CONST only
    const float *data;      // CONST only, row-major
    size_t capacity;
} A1Node;
typedef struct A1Graph A1Graph;
// Single owner. Rejects forward references and shape mismatches before submission.
A1Graph *a1_graph_new(const A1Node *nodes,unsigned count);
int a1_graph_shape(const A1Graph *g,unsigned *rows,unsigned *cols);
int a1_graph_run(A1Graph *g,const float *input,size_t in_len,float *output,size_t out_len);
void a1_graph_free(A1Graph *g);
