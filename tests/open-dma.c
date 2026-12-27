// SPDX-License-Identifier: MIT
// Exercise ONPU_DIRECT without the userspace library.
#include "../kernel/opennpu_uapi.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define CHECK(expr) do { if(!(expr)){fprintf(stderr,"FAIL line %d errno=%d\n",__LINE__,errno);return 1;} } while(0)
enum { SIZE=32768, X=0, W=4096, Y=16384 };
static void *map_slot(int fd, size_t len, int flags, off_t off){
    return mmap(NULL,len,PROT_READ|PROT_WRITE,flags,fd,off);
}
int main(void){
    int a=open("/dev/opennpu0",O_RDWR|O_CLOEXEC);
    int b=open("/dev/opennpu0",O_RDWR|O_CLOEXEC);
    CHECK(a>=0 && b>=0);
    unsigned char *p=map_slot(a,SIZE,MAP_SHARED,0);
    CHECK(p!=MAP_FAILED);
    CHECK(map_slot(a,SIZE,MAP_SHARED,0)==MAP_FAILED && errno==EBUSY);
    CHECK(map_slot(a,SIZE,MAP_PRIVATE,ONPU_STRIDE)==MAP_FAILED && errno==EINVAL);
    CHECK(map_slot(a,SIZE,MAP_SHARED,4096)==MAP_FAILED && errno==EINVAL);
    CHECK(map_slot(a,SIZE,MAP_SHARED,(off_t)ONPU_STRIDE*ONPU_SLOTS)==MAP_FAILED && errno==EINVAL);
    CHECK(map_slot(a,ONPU_STRIDE+4096,MAP_SHARED,ONPU_STRIDE)==MAP_FAILED && errno==EINVAL);
    struct onpu_info start,end;
    struct onpu_direct req={.count=2,.tile={{1,64,64,X,W,Y},{1,64,64,X+128,W,Y+256}}};
    CHECK(!ioctl(a,ONPU_INFO,&start));
    CHECK(ioctl(b,ONPU_DIRECT,&req)==-1 && errno==EINVAL);
    for(int i=0;i<9;i++){
        struct onpu_direct bad=req;
        switch(i){
        case 0: bad.count=0; break;
        case 1: bad.count=3; break;
        case 2: bad.reserved=1; break;
        case 3: bad.tile[1].x=2; break;
        case 4: bad.tile[1].w=SIZE-64; break;
        case 5: bad.tile[1].y=Y; break;
        case 6: bad.tile[0].y=X+128; break;
        case 7: bad.tile[1].n=63; break;
        case 8: bad.tile[1].w=0xffffffc0; break;
        }
        CHECK(ioctl(a,ONPU_DIRECT,&bad)==-1 && errno==EINVAL);
    }
    CHECK(!ioctl(a,ONPU_INFO,&end)&&!memcmp(&start,&end,sizeof(end)));
    puts("mapping=5 foreign_fd=1 malformed=9 completed_delta=0 PASS");
    unsigned char *q=map_slot(b,SIZE,MAP_SHARED,0);
    CHECK(q!=MAP_FAILED);
    memset(q,0xa5,SIZE);
    memset(p,0,SIZE);
    __fp16 *x=(__fp16 *)(p+X),*w=(__fp16 *)(p+W);
    float *y=(float *)(p+Y);
    for(int i=0;i<64;i++)w[(i/16)*1024+(i/32)*512+(i%16)*32+i%32]=1;
    for(int t=0;t<128;t++){
        for(int i=0;i<128;i++)x[i]=(t-64)*2+i;
        memset(y,0xff,512);
        CHECK(!ioctl(a,ONPU_DIRECT,&req));
        for(int i=0;i<128;i++)CHECK(y[i]==(float)x[i]);
    }
    CHECK(!ioctl(a,ONPU_INFO,&end)&&!end.poisoned);
    CHECK(end.completed[0]-start.completed[0]==128&&end.completed[1]-start.completed[1]==128);
    for(int i=0;i<SIZE;i++)CHECK(q[i]==0xa5);
    CHECK(!close(a));
    CHECK(y[127]==253.f);
    CHECK(!munmap(p,SIZE));
    CHECK(!munmap(q,SIZE)&&!close(b));
    puts("shared_weights=128 pairs=128 outputs=16384 isolation=ok close_before_unmap=ok DMA_PASS");
    return 0;
}
