// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
// Signed HWC, OHWI filters. 1 or 3 square kernel, stride 1, SAME, optional fused ReLU.
// Unit scales and saturating int8 output. Padded channels are private to the implementation.
int a1_conv8(unsigned h,unsigned w,unsigned in,unsigned out,unsigned kernel,int relu,
             const int8_t *x,const int8_t *filter,int8_t *y);
int a1_maxpool8(unsigned h,unsigned w,unsigned c,const int8_t *x,int8_t *y);
int a1_relu8(unsigned h,unsigned w,unsigned c,const int8_t *x,int8_t *y);
