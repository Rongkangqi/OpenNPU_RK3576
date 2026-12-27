// SPDX-License-Identifier: MIT
#include "inference.h"
#include "a1.h"
#include "quant.h"
#include <stdlib.h>
#include <pthread.h>
#include <string.h>
#include <spawn.h>
#include <sys/wait.h>
#include <errno.h>
extern char **environ;
int a1_infer_files(const char *runner,int bits,const char *model,const char *output,
                   unsigned count,const char *const *inputs){
    if(!runner||!model||!output||!inputs||count<1||count>32)return -1;
    char *precision=bits==16?"fp16":bits==8?"int8":bits==4?"int4":NULL;
    if(!precision)return -1;
    char *args[37]={(char*)runner,precision,(char*)model,(char*)output};
    for(unsigned i=0;i<count;i++){
        if(!inputs[i])return -1;
        args[i+4]=(char*)inputs[i];
    }
    pid_t pid;
    if(posix_spawn(&pid,runner,NULL,NULL,args,environ))return -1;
    int status;
    while(waitpid(pid,&status,0)<0)if(errno!=EINTR)return -1;
    return WIFEXITED(status)?WEXITSTATUS(status):-1;
}

struct slot { float *x,*y; uint64_t tag; int rc; };
struct A1Queue {
    pthread_mutex_t lock;
    pthread_cond_t changed;
    pthread_t worker;
    unsigned m,k,n,depth;
    int bits,closing;
    uint64_t head,done,tail;
    float *w;
    struct slot slots[16];
};
static void *run(void *arg){
    A1Queue *q=arg;
    pthread_mutex_lock(&q->lock);
    for(;;){
        while(!q->closing&&q->done==q->tail)pthread_cond_wait(&q->changed,&q->lock);
        if(q->closing&&q->done==q->tail)break;
        struct slot *s=q->slots+q->done%q->depth;
        pthread_mutex_unlock(&q->lock);
        s->rc=q->bits==16?a1_mm(q->m,q->k,q->n,s->x,q->w,s->y):
            a1_qmm(q->m,q->k,q->n,q->bits,s->x,q->w,s->y);
        pthread_mutex_lock(&q->lock);
        q->done++;
        pthread_cond_broadcast(&q->changed);
    }
    pthread_mutex_unlock(&q->lock);
    return NULL;
}
static void dispose(A1Queue *q){
    for(unsigned i=0;i<q->depth;i++){free(q->slots[i].x);free(q->slots[i].y);}
    free(q->w);free(q);
}
A1Queue *a1q_open(unsigned m,unsigned k,unsigned n,int bits,unsigned depth,const float *w){
    if(!w||!m||!k||!n||m>2048||k>2048||n>2048||!depth||depth>16||
       (bits!=4&&bits!=8&&bits!=16)||depth*m*(k+n)+k*n>33554432)return NULL;
    A1Queue *q=calloc(1,sizeof *q);
    if(!q)return NULL;
    q->m=m;q->k=k;q->n=n;q->bits=bits;q->depth=depth;
    q->w=malloc(k*n*4);
    if(!q->w)goto bad;
    memcpy(q->w,w,k*n*4);
    for(unsigned i=0;i<depth;i++){
        q->slots[i].x=malloc(m*k*4);q->slots[i].y=malloc(m*n*4);
        if(!q->slots[i].x||!q->slots[i].y)goto bad;
    }
    if(pthread_mutex_init(&q->lock,NULL))goto bad;
    if(pthread_cond_init(&q->changed,NULL))goto mutex;
    if(!pthread_create(&q->worker,NULL,run,q))return q;
    pthread_cond_destroy(&q->changed);
mutex:
    pthread_mutex_destroy(&q->lock);
bad:
    dispose(q);return NULL;
}
int a1q_submit(A1Queue *q,const float *x,uint64_t tag){
    if(!q||!x)return -1;
    pthread_mutex_lock(&q->lock);
    int rc=1;
    if(q->tail-q->head<q->depth){
        struct slot *s=q->slots+q->tail%q->depth;
        memcpy(s->x,x,4*q->m*q->k);s->tag=tag;
        q->tail++;rc=0;
        pthread_cond_broadcast(&q->changed);
    }
    pthread_mutex_unlock(&q->lock);
    return rc;
}
int a1q_take(A1Queue *q,float *y,uint64_t *tag,int wait){
    if(!q||!y||!tag)return -1;
    pthread_mutex_lock(&q->lock);
    while(wait&&q->head!=q->tail&&q->head==q->done)pthread_cond_wait(&q->changed,&q->lock);
    int rc=1;
    if(q->head!=q->done){
        struct slot *s=q->slots+q->head%q->depth;
        *tag=s->tag;rc=s->rc?-1:0;
        if(!rc)memcpy(y,s->y,4*q->m*q->n);
        q->head++;
    }
    pthread_mutex_unlock(&q->lock);
    return rc;
}
void a1q_close(A1Queue *q){
    if(!q)return;
    pthread_mutex_lock(&q->lock);
    q->closing=1;
    pthread_cond_broadcast(&q->changed);
    pthread_mutex_unlock(&q->lock);
    pthread_join(q->worker,NULL);
    pthread_cond_destroy(&q->changed);pthread_mutex_destroy(&q->lock);
    dispose(q);
}
