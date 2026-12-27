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
void yolo_letterbox(int);
void yolo_threshold(float);
int yolo_frame(const char *weights,const unsigned char *rgb);
static int side=160,legacy,net_h;
static int32_t cache[640*480*2];
enum {W=640,H=480,SIZE=W*H*2,COUNT=4,M=960};
static double stamp(void){
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC,&ts);
    return ts.tv_sec+ts.tv_nsec*1e-9;
}
static uint8_t sat(int x){return x<0?0:x>255?255:x;}
// Read one separated channel from the NPU's INT32 output cube.
static inline int sample(const int32_t *out,int x,int y,int ch){
    int off=2*(y*W+x),base=off/(M*64)*(M*64),p=(off-base)/16;
    int z=(p/M)*16+off%16;
    return (uint8_t)out[base+i8y(M,p%M,ch?16+16*ch+z/4:z/2)];
}
// Bilinear interpolation at pixel centres. fx,fy are Q8 fractional parts.
static inline int interp(int ul,int ur,int dl,int dr,int fx,int fy){
    return ((ul*(256-fx)+ur*fx)*(256-fy)+(dl*(256-fx)+dr*fx)*fy+32768)>>16;
}
static void convert(uint8_t *rgb){
    int height=side*3/4,pad=(net_h-height)/2;
    memset(rgb,128,3*side*pad);
    memset(rgb+3*side*(height+pad),128,3*side*pad);
    rgb+=3*side*pad;
    for(int i=0;i<height;i++){
        int py=(2*i+1)*128*H/height-128,y=py>>8;
        for(int j=0;j<side;j++){
            int px=(2*j+1)*128*W/side-128,x=px>>8;
            int v[3];
            for(int c=0;c<3;c++){
                // At widths above 320 the first pixel centre lies left of
                // the first chroma sample. Replicate that edge, never x=-2.
                int q=c?(px>128?(px-128)/2:0):px,step=c?2:1;
                int a=c?(q>>8)*2:x;
                int b=a+step<W?a+step:a;
                v[c]=interp(sample(cache,a,y,c),sample(cache,b,y,c),
                            sample(cache,a,y+1,c),sample(cache,b,y+1,c),q&255,py&255);
            }
            int a=v[0]-16,b=v[1]-128,c=v[2]-128;
            *rgb++=sat((298*a+409*c+128)>>8);
            *rgb++=sat((298*a-100*b-208*c+128)>>8);
            *rgb++=sat((298*a+516*b+128)>>8);
        }
    }
}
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
    unsigned lanes=legacy||!a1_quant_dual(d)?1:2;
    for(unsigned base=0;base<SIZE;base+=lanes*M*64){
        struct onpu_tile t[2];
        for(unsigned l=0;l<lanes;l++){
            unsigned off=base+l*M*64;
            t[l]=(struct onpu_tile){M,64,64,slot*ONPU_STRIDE+off,A1_W,A1_Y+4*off};
        }
        if(a1_quant_run(d,8,t,lanes))return -1;
    }
    if(!legacy){memcpy(cache,out,sizeof cache);out=cache;}
    if(verify)for(unsigned base=0;base<SIZE;base+=M*64){
        for(int i=0;i<M;i++)for(int j=0;j<64;j++){
            int z=j<32?2*j:4*(j%16)+(j<48?1:3);
            if((uint8_t)out[base+i8y(M,i,j)]!=verify[base+i8x(M,i,z)]){
                errno=EIO;return -1;
            }
        }
    }
    if(!legacy){convert(rgb);return 0;}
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
// Offline YUYV clips follow the same importer and colour path as live frames.
static int replay(const char *weights,const char *file,int frames){
    FILE *f=fopen(file,"rb");
    int heap=-1,buf=-1,rc=2;
    A1Dma d={.fd=-1};
    unsigned char *raw=MAP_FAILED,*rgb=malloc(3*side*side);
    REQUIRE(f&&rgb&&!a1_dma_init(&d,a1_dma_mode()==2),"replay");
    heap=open("/dev/dma_heap/system",O_RDWR|O_CLOEXEC);
    struct dma_heap_allocation_data a={.len=SIZE,.fd_flags=O_RDWR|O_CLOEXEC};
    REQUIRE(heap>=0&&!ioctl(heap,DMA_HEAP_IOCTL_ALLOC,&a),"allocation");
    buf=a.fd;
    struct onpu_import imp={buf,1};
    REQUIRE(!ioctl(d.fd,ONPU_IMPORT,&imp),"replay import");
    raw=mmap(NULL,SIZE,PROT_WRITE|PROT_READ,MAP_SHARED,buf,0);
    REQUIRE(raw!=MAP_FAILED,"replay map");
    yolo_stream(1);
    for(int i=0;i<frames;i++){
        struct dma_buf_sync sync={DMA_BUF_SYNC_START|DMA_BUF_SYNC_WRITE};
        REQUIRE(!ioctl(buf,DMA_BUF_IOCTL_SYNC,&sync),"write begin");
        size_t bytes=fread(raw,1,SIZE,f);
        sync.flags=DMA_BUF_SYNC_END|DMA_BUF_SYNC_WRITE;
        REQUIRE(!ioctl(buf,DMA_BUF_IOCTL_SYNC,&sync),"write end");
        if(bytes!=SIZE){fprintf(stderr,"short YUYV file\n");goto done;}
        double t=stamp();
        REQUIRE(!submit(&d,1,rgb,NULL),"replay submit");
        printf("FRAME %d prepare_ms=%.3f\n",i,1000*(stamp()-t));
        if(yolo_frame(weights,rgb))goto done;
    }
    puts("REPLAY_PASS");
    rc=0;
done:
    yolo_stream(0);
    if(raw!=MAP_FAILED)munmap(raw,SIZE);
    if(f)fclose(f);
    if(heap>=0)close(heap);
    if(buf>=0)close(buf);
    a1_dma_close(&d);free(rgb);
    return rc;
}
int camera_demo(const char *weights,const char *device,const char *count,int offline){
    char *end;
    long frames=strtol(count,&end,10);
    if(*end||frames<1||frames>1000000)return 2;
    if(getenv("A1_SIDE")){
        long size=strtol(getenv("A1_SIDE"),&end,10);
        if(*end||size<128||size>416||yolo_size(size))return 2;
        side=size;
    }
    legacy=getenv("A1_STRETCH")&&strcmp(getenv("A1_STRETCH"),"0");
    if(yolo_size(side))return 2;
    net_h=legacy?side:((side*3/4+31)&~31);
    if(!legacy)yolo_letterbox(net_h);
    float conf=legacy?.25f:.35f;
    if(getenv("A1_CONF")){
        conf=strtof(getenv("A1_CONF"),&end);
        if(*end||!(conf>0&&conf<=1))return 2;
    }
    yolo_threshold(conf);
    printf("INPUT %dx%d resize=%s threshold=%.3f\n",side,net_h,legacy?"stretch":"letterbox",conf);
    if(offline)return replay(weights,device,frames);
    int fd=-1,heap=-1,stream=0,rc=2,buffers[COUNT]={-1,-1,-1,-1};
    int type=V4L2_BUF_TYPE_VIDEO_CAPTURE;
    A1Dma d={.fd=-1};
    uint8_t *rgb=malloc(416*416*3);
    REQUIRE(rgb&&a1_dma_init(&d,a1_dma_mode()==2)==0,"camera init");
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
