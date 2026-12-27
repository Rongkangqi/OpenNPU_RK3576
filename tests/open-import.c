// SPDX-License-Identifier: MIT
#include "dma.h"
#include "cube.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/dma-heap.h>
#include <linux/dma-buf.h>
#include <fcntl.h>
#include <unistd.h>

#define CHECK(x) do{if(!(x)){fprintf(stderr,"FAIL line=%d errno=%d\n",__LINE__,errno);exit(1);}}while(0)
static int a(int i,int z){return (i*17+z*7+i*z)%213-106;}
static int b(int z,int j){return (z*31+j*3+j*z)%173-86;}
static void check(A1Dma *d,int fd,int8_t *x,unsigned m,unsigned k,unsigned n){
    struct dma_buf_sync sync={DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE};
    CHECK(!ioctl(fd,DMA_BUF_IOCTL_SYNC,&sync));
    int8_t *w=(void*)A1_WEIGHT(d);
    int32_t *y=(void*)A1_OUTPUT(d);
    for(unsigned i=0;i<m;i++)for(unsigned z=0;z<k;z++)x[i8x(m,i,z)]=a(i,z);
    sync.flags=DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE;
    CHECK(!ioctl(fd,DMA_BUF_IOCTL_SYNC,&sync));
    for(unsigned j=0;j<n;j++)for(unsigned z=0;z<k;z++)w[i8w(k,j,z)]=b(z,j);
    memset(y,0x5a,4*m*n+4096);
    struct onpu_tile t={m,k,n,ONPU_STRIDE,A1_W,A1_Y};
    CHECK(!ioctl(d->fd,ONPU_I8_MM,&t));
    unsigned errors=0;
    for(unsigned i=0;i<m;i++)for(unsigned j=0;j<n;j++){
        int ref=0;
        for(unsigned z=0;z<k;z++)ref+=a(i,z)*b(z,j);
        int got=y[i8y(m,i,j)];
        if(got!=ref && errors++<3)printf("bad i=%u j=%u got=%d ref=%d\n",i,j,got,ref);
    }
    for(unsigned i=0;i<1024;i++)CHECK(y[m*n+i]==0x5a5a5a5a);
    printf("IMPORTED W8A8 %ux%ux%u outputs=%u errors=%u guard=ok\n",m,k,n,m*n,errors);
    CHECK(!errors);
}
int main(void){
    A1Dma d;
    CHECK(!a1_dma_init(&d,0));
    int heap=open("/dev/dma_heap/system",O_RDWR);
    struct dma_heap_allocation_data mem={.len=262144,.fd_flags=O_RDWR|O_CLOEXEC};
    CHECK(heap>=0&&!ioctl(heap,DMA_HEAP_IOCTL_ALLOC,&mem));
    close(heap);
    int fd=mem.fd;
    int8_t *x=mmap(NULL,mem.len,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
    CHECK(x!=MAP_FAILED);
    struct onpu_import imp={-1,1};
    CHECK(ioctl(d.fd,ONPU_IMPORT,&imp)<0);
    imp.fd=fd;
    CHECK(!ioctl(d.fd,ONPU_IMPORT,&imp));
    CHECK(ioctl(d.fd,ONPU_IMPORT,&imp)<0&&errno==EBUSY);
    struct onpu_tile bad={4,64,64,0,A1_W,ONPU_STRIDE};
    CHECK(ioctl(d.fd,ONPU_I8_MM,&bad)<0&&errno==EINVAL);
    bad.x=ONPU_STRIDE+mem.len-64;bad.y=A1_Y;
    CHECK(ioctl(d.fd,ONPU_I8_MM,&bad)<0&&errno==EINVAL);
    check(&d,fd,x,4,64,64);
    check(&d,fd,x,100,128,96);
    check(&d,fd,x,1024,64,64);
    check(&d,fd,x,168,768,1024);
    munmap(x,mem.len);
    close(fd);
    a1_dma_close(&d);
    puts("IMPORT_PASS");
    return 0;
}
