// SPDX-License-Identifier: MIT
// Read the board's device tree. Never map registers or change driver bindings.
#include "a1.h"
#include "plan.h"
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <endian.h>
#define DT "/sys/class/drm/card1/device/of_node/"

static int read_prop(const char *path,void *buf,size_t size){
    FILE *f=fopen(path,"rb");
    if(!f)return -1;
    int ok=fread(buf,1,size,f)==size && fgetc(f)==EOF;
    fclose(f);
    return ok?0:-1;
}
int main(void){
    char name[sizeof("rockchip,rk3576-rknpu")];
    uint64_t reg[4];
    uint32_t irq[6];
    if(read_prop(DT "compatible",name,sizeof name)||memcmp(name,"rockchip,rk3576-rknpu",sizeof name)||
       read_prop(DT "reg",reg,sizeof reg)||read_prop(DT "interrupts",irq,sizeof irq)){
        fputs("unexpected device tree layout\n",stderr);return 1;
    }
    for(unsigned c=0;c<2;c++){
        printf("DT core=%u base=%#llx length=%#llx irq_cells=%u,%u,%u\n",c,
               (unsigned long long)be64toh(reg[2*c]),(unsigned long long)be64toh(reg[2*c+1]),
               be32toh(irq[c*3]),be32toh(irq[c*3+1]),be32toh(irq[c*3+2]));
    }
    if(a1_probe())return 1;
    float x[64],w[4096]={0},y[64];
    for(int i=0;i<64;i++)w[i*64+i]=1;
    for(unsigned core=0;core<2;core++){
        A1Plan *p=a1_plan_new(1,64,64,w,core);
        if(!p)return 1;
        for(int i=0;i<64;i++)x[i]=(core?-1:1)*(i+1);
        int rc=a1_plan_run(p,1,x,y);
        a1_plan_free(p);
        if(rc||memcmp(x,y,sizeof y))return 1;
        printf("identity core=%u checked=64 PASS\n",core);
    }
    return 0;
}
