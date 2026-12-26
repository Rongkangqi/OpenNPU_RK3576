// SPDX-License-Identifier: MIT
// Exercise the public ioctl contract independently of the tensor library.
#include "../kernel/opennpu_uapi.h"
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <unistd.h>

enum { D=64, CHILDREN=4, REPS=32 };
static __fp16 x[D], w[D*D];
static float y[D];

static int refused(int fd,struct onpu_run r,int expected){
    errno=0;
    if(ioctl(fd,ONPU_RUN,&r)!=-1 || errno!=expected){
        fprintf(stderr,"expected errno %d, got %d\n",expected,errno);
        return 1;
    }
    return 0;
}

static int check_rejections(int fd,struct onpu_run base){
    struct onpu_info before={0},after={0};
    if(ioctl(fd,ONPU_INFO,&before)||before.poisoned||before.abi!=ONPU_ABI)return 1;
    if(ioctl(fd,_IO('N',0x60),0)!=-1||errno!=ENOTTY)return 1;
    if(ioctl(fd,ONPU_RUN,NULL)!=-1||errno!=EFAULT)return 1;
    struct onpu_run r;
#define BAD(field,value,err) do {r=base; r.field=value; if(refused(fd,r,err))return 1;} while(0)
    BAD(core,2,EINVAL);
    BAD(m,UINT32_MAX,EINVAL);
    BAD(m,0,EINVAL);
    BAD(n,63,EINVAL);
    BAD(k,31,EINVAL);
    BAD(op,99,EINVAL);
    BAD(width,1,EINVAL);
    BAD(words,1,EINVAL);
    BAD(x,0,EFAULT);
    BAD(weights,1,EFAULT);
    BAD(y,0,EFAULT);
#undef BAD
    r=base;r.k=2048;r.m=65;
    if(refused(fd,r,EINVAL))return 1;
    r=base;r.op=ONPU_CONV8;r.m=4;r.width=4;r.kernel=5;
    if(refused(fd,r,EINVAL))return 1;
    r=base;r.op=ONPU_POOL8;r.m=4;r.width=3;r.n=0;r.weights=0;
    if(refused(fd,r,EINVAL))return 1;
    if(ioctl(fd,ONPU_INFO,&after)||after.poisoned||
       after.completed[0]!=before.completed[0]||after.completed[1]!=before.completed[1])return 1;
    puts("invalid requests=16 completed_delta=0 PASS");
    return 0;
}

static int client(int id,struct onpu_run base){
    int fd=open("/dev/opennpu0",O_RDWR|O_CLOEXEC);
    if(fd<0)return 1;
    for(int t=0;t<REPS;t++){
        struct onpu_run r=base;
        r.core=(id+t)%2;
        for(int i=0;i<D;i++)x[i]=(float)(id*256+t*2+i-300)/16;
        if(ioctl(fd,ONPU_RUN,&r)||r.words!=(r.core?127:122)||
           (r.irq!=0x100&&r.irq!=0x200))return 1;
        for(int i=0;i<D;i++)if(y[i]!=(float)x[i])return 1;
    }
    close(fd);
    return 0;
}

int main(void){
    struct onpu_run base={.op=ONPU_FP16,.m=1,.k=D,.n=D,.x=(uintptr_t)x,
                          .weights=(uintptr_t)w,.y=(uintptr_t)y};
    // [N/16][K/32][16][32] identity weight.
    for(int i=0;i<D;i++)w[(i/16)*D*16+(i/32)*512+(i%16)*32+i%32]=1;
    int fd=open("/dev/opennpu0",O_RDWR|O_CLOEXEC);
    if(fd<0||check_rejections(fd,base))return 1;
    close(fd);
    fflush(stdout);
    int count=0,rc=0;
    for(int i=0;i<CHILDREN;i++){
        pid_t pid=fork();
        if(pid<0){rc=1;break;}
        if(!pid)_exit(client(i,base));
        count++;
    }
    while(count--){
        int status;
        if(wait(&status)<0||!WIFEXITED(status)||WEXITSTATUS(status))rc=1;
    }
    if(!rc)printf("processes=%d jobs=%d checked=%d PASS\n",CHILDREN,REPS*CHILDREN,REPS*CHILDREN*D);
    return rc;
}
