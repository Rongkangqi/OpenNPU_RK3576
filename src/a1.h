// SPDX-License-Identifier: MIT
#pragma once
// Inputs are row-major floats converted to FP16, result is row-major FP32.
// A[m,k] * B[k,n] -> C[m,n]. Use separate arrays. Returns -1 on error.
// No CPU fallback. Synchronous. Independent backend auto-splits by default. Intended for one caller at a time.
int a1_mm(unsigned m,unsigned k,unsigned n,const float *a,const float *b,float *c);
int a1_probe(void);
