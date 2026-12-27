// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>
#include <stddef.h>
// A reproducibility fingerprint of the raw FP32 results before selection.
static inline uint64_t fingerprint(uint64_t h,const void *data,size_t size){
    const unsigned char *p=data;
    for(size_t i=0;i<size;i++)h=(h^p[i])*UINT64_C(1099511628211);
    return h;
}
#define FP_INITIAL UINT64_C(14695981039346656037)
