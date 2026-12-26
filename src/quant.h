// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
// One input row, B[K,N] in ordinary signed codes. For W4 each value is -8..7.
// K multiple of 64, N multiple of 32, both 64..2048. No implicit rescaling.
int a1_i8(unsigned k,unsigned n,const int8_t *x,const int8_t *w,int32_t *y);
int a1_w4(unsigned k,unsigned n,const float *x,const int8_t *w,float *y);
int quant_demo(int bits);
// Float matrix interface. Symmetric per-column weights, per-row activations for W8.
int a1_qmm(unsigned m,unsigned k,unsigned n,int bits,const float *x,const float *w,float *y);
