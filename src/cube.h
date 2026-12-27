// SPDX-License-Identifier: MIT
// RK3576 INT32 output permutation adapted from rocket-userspace.
// Copyright (c) 2026 The rocket-userspace authors. See licenses/rocket-userspace.txt.
#pragma once
#include <stdint.h>
static inline unsigned i8x(unsigned m,unsigned i,unsigned k){
    return (k/16*m+i)*16+k%16;
}
static inline unsigned i8w(unsigned k,unsigned j,unsigned z){
    return ((j/32*(k/32)+z/32)*32+j%32)*32+z%32;
}
static inline unsigned i8y(unsigned m,unsigned i,unsigned j){
    unsigned p=2*i+(j%32)/16;
    unsigned plane=(j/32)*8+4*(p/m)+(j%16)/4;
    return (plane*m+p%m)*4+j%4;
}
