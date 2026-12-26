// SPDX-License-Identifier: MIT
// The standalone backend uses normal host memory. No DRM or vendor ioctls.
#include "a1.h"
#include "transport.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <unistd.h>
_Static_assert(sizeof(struct onpu_run)==72 && sizeof(struct onpu_info)==40,"OpenNPU ABI");

int a1_device(int verbose){
    int fd=open("/dev/opennpu0",O_RDWR|O_CLOEXEC);
    if(fd<0){perror("opennpu0");return -1;}
    struct onpu_info info={0};
    if(ioctl(fd,ONPU_INFO,&info)){
        perror("ONPU_INFO");close(fd);return -1;
    }
    if(verbose)printf("OpenNPU abi=%u cores=%u hw=%#x,%#x completed=%llu,%llu poisoned=%u\n",
        info.abi,info.cores,info.hw[0],info.hw[1],(unsigned long long)info.completed[0],
        (unsigned long long)info.completed[1],info.poisoned);
    if(info.abi!=ONPU_ABI||info.cores!=2||info.poisoned){close(fd);return -1;}
    return fd;
}

int a1_probe(void){
    int fd=a1_device(1);
    if(fd<0)return -1;
    close(fd);return 0;
}

int a1_alloc(int fd,struct bo *b,size_t bytes,int task){
    (void)fd;(void)task;
    b->size=bytes;
    b->ptr=calloc(1,bytes);
    return b->ptr?0:-1;
}

void a1_release(int fd,struct bo *b,int count){
    for(int i=0;i<count;i++)free(b[i].ptr);
    close(fd);
}

int a1_open_run(int fd,struct bo *b,struct onpu_run r){
    r.x=(uintptr_t)b[X].ptr;
    r.weights=(uintptr_t)b[W].ptr;
    r.y=(uintptr_t)b[Y].ptr;
    if(ioctl(fd,ONPU_RUN,&r)){perror("ONPU_RUN");return -1;}
    if(getenv("A1_TRACE"))
        fprintf(stderr,"open op=%u core=%u words=%u irq=%#x elapsed_ns=%llu\n",
            r.op,r.core,r.words,r.irq,(unsigned long long)r.elapsed_ns);
    return 0;
}
