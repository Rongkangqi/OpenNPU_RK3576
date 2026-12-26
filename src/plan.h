// SPDX-License-Identifier: MIT
#pragma once
typedef struct A1Plan A1Plan;
// A plan owns a copy of the packed weights and all five BOs. B is row major [k,n].
// For large models limit rows to the CBUF budget. Pass core=0 or 1.
A1Plan *a1_plan_new(unsigned rows,unsigned k,unsigned n,const float *b,unsigned core);
void a1_plan_free(A1Plan *p);
// Single owner. Only one outstanding job per plan. Keep x,y alive until wait.
// While an async job runs do not write x or access y. One plan per physical core in flight.
int a1_plan_start(A1Plan *p,unsigned m,const float *x,float *y);
int a1_plan_wait(A1Plan *p);
int a1_plan_run(A1Plan *p,unsigned m,const float *x,float *y);
