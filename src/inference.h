// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef enum { A1N_SOFTMAX, A1N_LAYER, A1N_RMS } A1Norm;
// Last axis. Optional affine transformation for LayerNorm and RMSNorm.
// On success returns the number of FP16 matrix calls, otherwise -1.
int a1_normalize(A1Norm op,unsigned rows,unsigned cols,float epsilon,
                 const float *input,const float *gain,const float *bias,float *out);

// Launch the standalone executor directly, without shell interpretation.
// output must name a new directory. Input files follow ONNX signature order.
int a1_infer_files(const char *runner,int bits,const char *model,const char *output,
                   unsigned count,const char *const *inputs);
typedef struct A1Queue A1Queue;
// One fixed [K,N] weight, [M,K] input, [M,N] output. All arrays FP32.
// depth=1..16. Copies weights and submissions. One producer, one consumer.
A1Queue *a1q_open(unsigned m,unsigned k,unsigned n,int bits,unsigned depth,const float *weights);
// Returns 0 on success, 1 when full, -1 on invalid argument.
int a1q_submit(A1Queue *q,const float *input,uint64_t tag);
// FIFO. Returns 1 if empty or not ready in nonblocking mode, -1 on failure.
// A failed job is consumed and returns its tag. Do not read output on error.
int a1q_take(A1Queue *q,float *result,uint64_t *tag,int wait);
// Stop access from other threads before closing. Outstanding jobs drain.
void a1q_close(A1Queue *q);
#ifdef __cplusplus
}
#endif
