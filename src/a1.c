// SPDX-License-Identifier: MIT
// DshanPi A1, Linux BSP 6.1.75, RKNPU 0.9.7. Minimal DRM userspace ABI.
// See rockchip-linux/kernel drivers/rknpu/include/rknpu_ioctl.h and rknpu_job.c.
// Task flow informed by OpenNPU (licenses/opennpu.txt).
#include "a1.h"
#include "encode.h"
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <fcntl.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <errno.h>
#include <math.h>

typedef uint32_t u32;
typedef uint64_t u64;
struct action { u32 id,value; };
struct create { u32 handle,flags; u64 size,object,dma,sram; u32 domain,cores; };
struct mapping { u32 handle,pad; u64 offset; };
struct task { u32 flags,index,enable,irq,clear,status,count,offset; u64 cmds; };
struct job {
    u32 flags,timeout,start,count,completed,priority;
    u64 task_object;
    u32 domain,pad;
    u64 base,elapsed;
    u32 cores;
    int fence;
    struct {u32 start,count;} split[5];
};
_Static_assert(sizeof(struct create)==48 && sizeof(struct task)==40 && sizeof(struct job)==104,"ABI");
#define QUERY _IOWR('d',0x40,struct action)
#define SUBMIT _IOWR('d',0x41,struct job)
#define CREATE _IOWR('d',0x42,struct create)
#define MAP _IOWR('d',0x43,struct mapping)
struct bo { struct create desc; void *ptr; };

static int device(int verbose) {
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
static int alloc_bo(int fd,struct bo *b,size_t bytes,int task) {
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
static void release(int fd,struct bo *buf,int n){
    for(int i=0;i<n;i++) if(buf[i].ptr) munmap(buf[i].ptr,buf[i].desc.size);
    close(fd);
}
int a1_probe(void) {
    int fd=device(1);
    if(fd<0)return -1;
    struct bo t={0};
    int rc=alloc_bo(fd,&t,4096,1);
    if(!rc){
        volatile u32 *p=t.ptr; p[0]=0x3576;
        if(p[0]!=0x3576)rc=-1;
        printf("GEM create/map/readback %s (no submit)\n",rc?"FAIL":"PASS");
    }
    release(fd,&t,1);return rc;
}
static size_t packed(unsigned z,unsigned j,unsigned k){
    // Weight order [N/16][K/32][16][32].
    return (((size_t)(j/16)*(k/32)+z/32)*16+j%16)*32+z%32;
}
int a1_mm(unsigned m,unsigned k,unsigned n,const float *a,const float *b,float *c){
    if(!m||!k||!n||m>2048||k>2048||n>2048||!a||!b||!c){errno=EINVAL;return -1;}
    unsigned K=(k+31)&~31u, N=n<64?64:(n+15)&~15u;
    unsigned rows=4096/(K/32); // limit on the number of CBUF entries
    if(rows>m)rows=m;
    int fd=device(0);
    if(fd<0)return -1;
    enum {TASK,CMD,X,W,Y,BO_COUNT};
    struct bo bo[BO_COUNT]={0};
    int ret=-1;
    if(alloc_bo(fd,&bo[TASK],4096,1)||alloc_bo(fd,&bo[CMD],4096,0)||
       alloc_bo(fd,&bo[X],rows*K*2+4096,0)||alloc_bo(fd,&bo[W],K*N*2+4096,0)||
       alloc_bo(fd,&bo[Y],rows*N*4+4096,0))goto done;
    __fp16 *x=bo[X].ptr,*w=bo[W].ptr;
    float *y=bo[Y].ptr;
    for(unsigned j=0;j<n;j++)for(unsigned z=0;z<k;z++)
        w[packed(z,j,K)]=b[z*n+j];
    for(unsigned first=0;first<m;first+=rows){
        unsigned r=m-first<rows?m-first:rows;
        for(unsigned i=0;i<r;i++)for(unsigned z=0;z<k;z++)
            x[i*K+z]=a[(first+i)*k+z];
        memset(y,0xff,r*N*4); // unwritten words remain NaNs
        emit(bo[CMD].ptr,r,K,N,bo[X].desc.dma,bo[W].desc.dma,bo[Y].desc.dma);
        struct task *t=bo[TASK].ptr;
        *t=(struct task){.enable=0xd,.irq=0x300,.clear=0x1ffff,
            .count=RK3576_MM_FP16_OPS-4,.cmds=bo[CMD].desc.dma};
        struct job job={.flags=5,.timeout=2000,.count=1,.task_object=bo[TASK].desc.object,
                        .cores=1,.fence=-1,.split={{0,1}}};
        __asm__ volatile("dsb sy":::"memory");
        // 读即将提交的缓冲区，保留实际 IOVA。只读，不访问硬件 MMIO。
        if(getenv("A1_DUMP")){
            volatile const u64 *words=bo[CMD].ptr;
            fprintf(stderr,"BEGIN_FP16 m=%u K=%u N=%u first=%u count=%u\n",r,K,N,first,t->count);
            for(int i=0;i<RK3576_MM_FP16_OPS;i++)
                fprintf(stderr,"%03d %016llx\n",i+1,(unsigned long long)words[i]);
            fprintf(stderr,"END_FP16\n");
        }
        if(ioctl(fd,SUBMIT,&job)){perror("SUBMIT");goto done;}
        __asm__ volatile("dsb sy":::"memory");
        if(getenv("A1_TRACE"))fprintf(stderr,"M=%u K=%u N=%u tasks=%u irq=0x%x hw_ns=%llu\n",
            r,K,N,job.completed,t->status,(unsigned long long)job.elapsed);
        if(job.completed!=1){fprintf(stderr,"incomplete task\n");goto done;}
        for(unsigned i=0;i<r;i++)for(unsigned j=0;j<n;j++){
            float f=y[i*N+j];
            if(!isfinite(f)){fprintf(stderr,"nonfinite or unwritten output\n");goto done;}
            c[(first+i)*n+j]=f;
        }
    }
    ret=0;
done:
    release(fd,bo,BO_COUNT);return ret;
}
