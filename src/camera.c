// SPDX-License-Identifier: MIT
// Single-plane UVC YUYV -> DMA-BUF -> NPU deinterleave -> RGB -> detector.
#include "dma.h"
#include "cube.h"
#include <linux/dma-heap.h>
#include <linux/videodev2.h>
#include <linux/dma-buf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

int yolo_size(int);
void yolo_stream(int);
int yolo_frame(const char *weights,const unsigned char *rgb);
static int side=416;
enum {W=640,H=480,SIZE=W*H*2,COUNT=4,M=960};
static double stamp(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}
static uint8_t sat(int x){return x<0?0:x>255?255:x;}
static int submit(A1Dma *d,unsigned slot,uint8_t *rgb,const uint8_t *verify){
    // Each 64-byte feature vector contains four spatially separated 16-byte
    // groups. Demultiplex it into [32 Y,16 U,16 V] without reading the raw
    // capture buffer on the CPU in normal operation.
    int8_t *w=(void*)A1_WEIGHT(d);
    memset(w,0,4096);
    for(int j=0;j<64;j++){
        int z=j<32?2*j:4*(j%16)+(j<48?1:3);
        w[i8w(64,j,z)]=1;
    }
    int32_t *out=(void*)A1_OUTPUT(d);
    for(unsigned base=0;base<SIZE;base+=M*64){
        struct onpu_tile t={M,64,64,slot*ONPU_STRIDE+base,A1_W,A1_Y+4*base};
        if(ioctl(d->fd,ONPU_I8_MM,&t))return -1;
        if(verify)for(int i=0;i<M;i++)for(int j=0;j<64;j++){
            int z=j<32?2*j:4*(j%16)+(j<48?1:3);
            if((uint8_t)out[base+i8y(M,i,j)]!=verify[base+i8x(M,i,z)]){
                errno=EIO;return -1;
            }
        }
    }
    for(int y=0;y<side;y++)for(int x=0;x<side;x++){
        int off=2*((y*H/side)*W+x*W/side);
        int base=off/(M*64)*(M*64),p=(off-base)/16,i=p%M;
        int z=(p/M)*16+off%16;
        int a=(uint8_t)out[base+i8y(M,i,z/2)]-16;
        int b=(uint8_t)out[base+i8y(M,i,32+z/4)]-128;
        int c=(uint8_t)out[base+i8y(M,i,48+z/4)]-128;
        *rgb++=sat((298*a+409*c+128)>>8);
        *rgb++=sat((298*a-100*b-208*c+128)>>8);
        *rgb++=sat((298*a+516*b+128)>>8);
    }
    return 0;
}
static int queue(int fd,int index,int buf){
    struct v4l2_buffer v={.type=V4L2_BUF_TYPE_VIDEO_CAPTURE,.memory=V4L2_MEMORY_DMABUF,
                          .index=index,.m.fd=buf,.length=SIZE};
    return ioctl(fd,VIDIOC_QBUF,&v);
}
#define REQUIRE(cond,why) do{if(!(cond)){perror(why);goto done;}}while(0)
int camera_demo(const char *weights,const char *device,const char *count){
    char *end;
    long frames=strtol(count,&end,10);
    if(*end||frames<1||frames>1000000)return 2;
    if(getenv("A1_SIDE")){
        long size=strtol(getenv("A1_SIDE"),&end,10);
        if(*end||size<128||size>416||yolo_size(size))return 2;
        side=size;
    }
    int fd=-1,heap=-1,stream=0,rc=2,buffers[COUNT]={-1,-1,-1,-1};
    int type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
    A1Dma d={.fd=-1};
    uint8_t *rgb=malloc(416*416*3);
    REQUIRE(rgb&&a1_dma_init(&d,0)==0,"camera init");
    fd=open(device,O_RDWR|O_NONBLOCK|O_CLOEXEC);
    REQUIRE(fd>=0,"open capture node");
    struct v4l2_format fmt={.type=type,.fmt.pix={.width=W,.height=H,
                            .pixelformat=V4L2_PIX_FMT_YUYV,.field=V4L2_FIELD_NONE}};
    REQUIRE(ioctl(fd,VIDIOC_S_FMT,&fmt)==0,"S_FMT");
    struct v4l2_pix_format *p=&fmt.fmt.pix;
    if(p->width!=W||p->height!=H||p->pixelformat!=V4L2_PIX_FMT_YUYV||
       p->bytesperline!=2*W||p->sizeimage!=SIZE){fprintf(stderr,"need tight 640x480 YUYV\n");goto done;}
    struct v4l2_requestbuffers req={.type=type,.memory=V4L2_MEMORY_DMABUF,.count=COUNT};
    REQUIRE(!ioctl(fd,VIDIOC_REQBUFS,&req)&&req.count>=COUNT,"REQBUFS DMABUF");
    heap=open("/dev/dma_heap/system",O_RDWR|O_CLOEXEC);
    REQUIRE(heap>=0,"system heap");
    for(int i=0;i<COUNT;i++){
        struct dma_heap_allocation_data a={.len=SIZE,.fd_flags=O_RDWR|O_CLOEXEC};
        REQUIRE(!ioctl(heap,DMA_HEAP_IOCTL_ALLOC,&a),"DMA heap");
        buffers[i]=a.fd;
        struct onpu_import imp={buffers[i],1+i};
        REQUIRE(!ioctl(d.fd,ONPU_IMPORT,&imp),"IMPORT");
        REQUIRE(!queue(fd,i,buffers[i]),"QBUF");
    }
    REQUIRE(!ioctl(fd,VIDIOC_STREAMON,&type),"STREAMON");
    stream=1;
    yolo_stream(1);
    printf("UVC 640x480 YUYV DMABUF side=%d\n",side);
    unsigned dropped=0;
    double start=stamp();
    for(int frame=0;frame<frames;frame++){
        struct pollfd poller={.fd=fd,.events=POLLIN};
        REQUIRE(poll(&poller,1,3000)>0,"poll timeout");
        struct v4l2_buffer v={.type=type,.memory=req.memory};
        REQUIRE(!ioctl(fd,VIDIOC_DQBUF,&v)&&v.index<COUNT,"DQBUF");
        // Bound the drain loop even when the producer is faster than inference.
        for(int i=1;i<COUNT;i++){
            struct v4l2_buffer next={.type=type,.memory=req.memory};
            if(ioctl(fd,VIDIOC_DQBUF,&next)){
                if(errno==EAGAIN)break;
                perror("drain");goto done;
            }
            REQUIRE(next.index<COUNT&&!queue(fd,v.index,buffers[v.index]),"skip");
            dropped++;
            v=next;
        }
        if(v.bytesused!=SIZE||(v.flags&V4L2_BUF_FLAG_ERROR)){fprintf(stderr,"bad frame\n");goto done;}
        double t=stamp();
        int buf=buffers[v.index];
        const uint8_t *ref=NULL;
        struct dma_buf_sync sync={DMA_BUF_SYNC_START|DMA_BUF_SYNC_READ};
        if(!frame&&getenv("A1_VERIFY_CAMERA")){
            ref=mmap(NULL,SIZE,PROT_READ,MAP_SHARED,buf,0);
            REQUIRE(ref!=MAP_FAILED&&!ioctl(buf,DMA_BUF_IOCTL_SYNC,&sync),"verify map");
        }
        int status=submit(&d,v.index+1,rgb,ref);
        if(ref){
            munmap((void*)ref,SIZE);
            sync.flags=DMA_BUF_SYNC_END|DMA_BUF_SYNC_READ;
            REQUIRE(!ioctl(buf,DMA_BUF_IOCTL_SYNC,&sync),"sync");
            if(!status)puts("YUYV checked=614400 errors=0");
        }
        REQUIRE(!status,"deinterleave");
        REQUIRE(!queue(fd,v.index,buf),"requeue");
        printf("FRAME %d seq=%u npu_unpack=10 prepare_ms=%.2f\n",frame,v.sequence,1000*(stamp()-t));
        if(yolo_frame(weights,rgb))goto done;
        fflush(stdout);
    }
    printf("CAMERA_PASS frames=%ld dropped_queued=%u fps=%.3f\n",frames,dropped,frames/(stamp()-start));
    rc=0;
done:
    yolo_stream(0);
    if(stream)ioctl(fd,VIDIOC_STREAMOFF,&type);
    if(fd>=0)close(fd);
    a1_dma_close(&d);
    for(int i=0;i<COUNT;i++)if(buffers[i]>=0)close(buffers[i]);
    if(heap>=0)close(heap);
    free(rgb);
    return rc;
}
