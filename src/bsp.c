// SPDX-License-Identifier: MIT
// DshanPi A1, Linux BSP 6.1.75, RKNPU 0.9.7. Minimal DRM userspace ABI.
// See rockchip-linux/kernel drivers/rknpu/include/rknpu_ioctl.h and rknpu_job.c.
// Task flow informed by OpenNPU (licenses/opennpu.txt).
#include "a1.h"
#include "bsp.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <errno.h>
#include <math.h>

int a1_device(int verbose) {
    char model[512]={0},link[512];
    int dt=open("/proc/device-tree/compatible",O_RDONLY);
    if(dt<0) {perror("device-tree");return -1;}
    int len=read(dt,model,sizeof(model)-1);
    close(dt);
    int match=0;
    for(int i=0;i<len;i+=strlen(model+i)+1)
        if(!strcmp(model+i,"rockchip,rk3576")) match=1;
    ssize_t bytes=readlink("/sys/class/drm/card1/device/driver",link,sizeof(link)-1);
    if(!match || bytes<1) {fprintf(stderr,"Need RK3576 and card1\n");return -1;}
    link[bytes]=0;
    if(!strrchr(link,'/') || strcmp(strrchr(link,'/'),"/RKNPU")) {
        fprintf(stderr,"card1 is not RKNPU\n");return -1;
    }
    int fd=open("/dev/dri/card1",O_RDWR|O_CLOEXEC);
    if(fd<0){perror("card1");return -1;}
    struct action v={1,0}, hw={0,0}, iommu={18,0};
    if(ioctl(fd,QUERY,&v)||ioctl(fd,QUERY,&hw)||ioctl(fd,QUERY,&iommu)){
        perror("QUERY");close(fd);return -1;
    }
    if(verbose) printf("RK3576 card1 driver=%u hw=0x%x iommu=%u\n",v.value,hw.value,iommu.value);
    if(v.value!=907 || iommu.value!=1){fprintf(stderr,"Unexpected ABI or IOMMU\n");close(fd);return -1;}
    return fd;
}

// Use default non-cacheable CPU mappings. Only the task needs a kernel mapping.
// Let close(fd) release every GEM handle, including partially constructed sets.
int a1_alloc(int fd,struct bo *b,size_t bytes,int task) {
    b->desc=(struct create){.size=(bytes+4095)&~(size_t)4095,.flags=0x80u|(task?8u:0u),.cores=1};
    if(ioctl(fd,CREATE,&b->desc)){perror("CREATE");return -1;}
    if(!b->desc.object || !b->desc.dma || b->desc.dma>UINT32_MAX ||
       b->desc.size>0x100000000ULL-b->desc.dma || b->desc.size<bytes) {
        fprintf(stderr,"Unsupported buffer address/size\n");return -1;
    }
    struct mapping map={.handle=b->desc.handle};
    if(ioctl(fd,MAP,&map)){perror("MAP");return -1;}
    b->ptr=mmap(NULL,b->desc.size,PROT_READ|PROT_WRITE,MAP_SHARED,fd,map.offset);
    if(b->ptr==MAP_FAILED){b->ptr=NULL;perror("mmap");return -1;}
    memset(b->ptr,0,b->desc.size);
    return 0;
}
void a1_release(int fd,struct bo *buf,int n){
    for(int i=0;i<n;i++) if(buf[i].ptr) munmap(buf[i].ptr,buf[i].desc.size);
    close(fd);
}
int a1_probe(void) {
    int fd=a1_device(1);
    if(fd<0)return -1;
    struct bo t={0};
    int rc=a1_alloc(fd,&t,4096,1);
    if(!rc){
        volatile u32 *p=t.ptr; p[0]=0x3576;
        if(p[0]!=0x3576)rc=-1;
        printf("GEM create/map/readback %s (no submit)\n",rc?"FAIL":"PASS");
    }
    a1_release(fd,&t,1);return rc;
}

// Independent blocking job. The last four words form the PC trailer.
int a1_submit(int fd,struct bo *task,struct bo *cmd,unsigned words,unsigned enable,unsigned irq,unsigned core){
    if(core>1 || words<4 || words>cmd->desc.size/8)return -1;
    struct task *t=task->ptr;
    *t=(struct task){.enable=enable,.irq=irq,.clear=0x1ffff,
                      .count=words-4,.cmds=cmd->desc.dma};
    struct job j={.flags=5,.timeout=2000,.count=1,.task_object=task->desc.object,
                  .cores=1u<<core,.fence=-1};
    j.split[core].count=1;
    if(getenv("A1_ABI_TRACE")){
        fprintf(stderr,"ABI create=%zu task=%zu job=%zu flags=%#x cores=%#x split=%u count=%u mask=%#x cmd_bytes=%u\n",
            sizeof(struct create),sizeof *t,sizeof j,j.flags,j.cores,j.split[core].count,t->count,t->irq,words*8);
    }
    __asm__ volatile("dsb sy":::"memory");
    if(ioctl(fd,SUBMIT,&j)){perror("SUBMIT");return -1;}
    __asm__ volatile("dsb sy":::"memory");
    if(getenv("A1_TRACE"))fprintf(stderr,"core=%u words=%u enable=%#x tasks=%u irq=%#x hw_ns=%llu\n",
        core,words,enable,j.completed,t->status,(unsigned long long)j.elapsed);
    return j.completed==1?0:-1;
}
