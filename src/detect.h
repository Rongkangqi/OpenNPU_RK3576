// SPDX-License-Identifier: MIT
// Raw COCO detection heads: 4 x 16 distance logits followed by 80 class logits.
// Coordinates in the padded 320x320 input frame.
#pragma once
typedef struct { float x,y,r,b,score;int cls; } Detection;
static int higher(const void *a,const void *b){
    float d=((const Detection*)b)->score-((const Detection*)a)->score;
    return (d>0)-(d<0);
}
static float overlap(Detection a,Detection b){
    float dx=fmaxf(0,fminf(a.r,b.r)-fmaxf(a.x,b.x));
    float dy=fmaxf(0,fminf(a.b,b.b)-fmaxf(a.y,b.y));
    return dx*dy/fmaxf(1e-9f,(a.r-a.x)*(a.b-a.y)+(b.r-b.x)*(b.b-b.y)-dx*dy);
}
static void detect_heads(Bytes graph,int count){
    check(count==3,"need 3 COCO heads");
    Detection boxes[2100];
    int len=0,step=8;
    EACH(f,graph)if(f.id==12){
        Tensor *t=require(data(f.data,1));
        int side=320/step,plane=side*side;
        check(t->rank==4&&t->dim[0]==1&&t->dim[1]==144&&
              t->dim[2]==side&&t->dim[3]==side,"invalid raw head");
        for(int p=0;p<plane;p++){
            int best=0;
            float *x=t->p+p;
            for(int c=1;c<80;c++)if(x[(64+c)*plane]>x[(64+best)*plane])best=c;
            float score=1/(1+expf(-x[(64+best)*plane]));
            if(score<.25f)continue;
            float dist[4];
            for(int j=0;j<4;j++){
                float peak=-INFINITY,sum=0,total=0;
                for(int k=0;k<16;k++)peak=fmaxf(peak,x[(16*j+k)*plane]);
                for(int k=0;k<16;k++){
                    float v=expf(x[(16*j+k)*plane]-peak);
                    sum+=v;total+=k*v;
                }
                dist[j]=total/sum;
            }
            float u=p%side+.5f,v=p/side+.5f;
            boxes[len++]=(Detection){(u-dist[0])*step,(v-dist[1])*step,
                                     (u+dist[2])*step,(v+dist[3])*step,score,best};
        }
        step*=2;
    }
    qsort(boxes,len,sizeof(*boxes),higher);
    int kept=0;
    for(int i=0;i<len&&kept<300;i++)if(boxes[i].score>0){
        Detection a=boxes[i];
        for(int j=i+1;j<len;j++)if(a.cls==boxes[j].cls&&overlap(a,boxes[j])>.45f)
            boxes[j].score=0;
        printf("DETECT %d %.7f %.4f %.4f %.4f %.4f\n",a.cls,a.score,a.x,a.y,a.r,a.b);
        kept++;
    }
    printf("COCO boxes=%d\n",kept);
}
