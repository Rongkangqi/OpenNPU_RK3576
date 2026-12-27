// SPDX-License-Identifier: MIT
// One process owns the model, KV DMA area and the user-assistant transcript.
#pragma once
#include "bpe.h"
static void show_ids(const char *label,int *ids,int n){
    printf("%s",label);
    for(int i=0;i<n;i++)printf(" %d",ids[i]);
    puts("");
}
static int converse(const unsigned char *model,int limit){
    char line[LINE+2];
    int ids[CTX],tokens[CTX],used=0,cached=0,turn=0;
    const int prefix[]={151644,872,198},suffix[]={151645,198,151644,77091,198};
    int replay=getenv("A1_CHAT_REPLAY")!=NULL;
    while(fgets(line,sizeof line,stdin)){
        size_t len=strcspn(line,"\r\n");
        if(len>LINE)return 2;
        line[len]=0;
        if(!len)continue;
        if(!strcmp(line,"/quit"))break;
        if(!strcmp(line,"/reset")){
            used=cached=turn=0;
            memset(A1_WEIGHT(&dma),0,2*L*span*144*2);
            puts("RESET");fflush(stdout);continue;
        }
        int n=encode_text(line,tokens,CTX);
        if(!model){
            if(n<0)return 2;
            show_ids("TOKENS",tokens,n);continue;
        }
        if(n<=0||used+8+n+limit+2>CTX){
            puts("CONTEXT_FULL use /reset");fflush(stdout);continue;
        }
        memcpy(ids+used,prefix,sizeof prefix);used+=3;
        memcpy(ids+used,tokens,4*n);used+=n;
        memcpy(ids+used,suffix,sizeof suffix);used+=5;
        if(replay){
            cached=0;
            memset(A1_WEIGHT(&dma),0,2*L*span*144*2);
        }
        printf("TURN %d cached=%d prefill=%d total=%d\n",++turn,cached,used-cached,used);
        if(getenv("A1_PROOF"))show_ids("HISTORY",ids,used);
        int begin=used;
        printf("ASSISTANT ");fflush(stdout);
        for(int step=0;step<limit;step++){
            int next=forward(model,ids+cached,cached,used-cached);
            if(next<0||(size_t)(cursor-model)!=model_size)return 2;
            cached=used;
            if(next>=VOCAB)break;
            ids[used++]=next;
            print_word(next);
        }
        puts("");
        if(getenv("A1_PROOF"))show_ids("ANSWER",ids+begin,used-begin);
        // The last generated token isn't in KV until the following forward.
        // Append the role delimiter once, including after an early stop.
        ids[used++]=151645;ids[used++]=198;
        fflush(stdout);
    }
    return ferror(stdin)?2:0;
}
int chat_main(const char *model,const char *vocab,const char *steps){
    if(tokenizer_open(vocab)){
        fprintf(stderr,"need qwen.bpe, libpcre2-8.so.0 and libunistring.so.5\n");return 2;
    }
    if(!model)return converse(NULL,0);
    char *end;long limit=strtol(steps,&end,10);
    if(*end||limit<1||limit>96)return 2;
    int f=open(model,O_RDONLY),rc=2;
    struct stat st;
    if(f<0)return 2;
    model_size=335024648;
    if(fstat(f,&st)||st.st_size!=(off_t)model_size){close(f);return 2;}
    const unsigned char *file=mmap(NULL,model_size,PROT_READ,MAP_PRIVATE,f,0);
    close(f);
    if(file==MAP_FAILED)return 2;
    if(memcmp(file,"A1QW4G01",8))goto done;
    keys=calloc(1,sizeof *keys);values=calloc(1,sizeof *values);
    w4=use_gqa=1;mode=2;span=CTX;
    if(!keys||!values||a1_dma_init(&dma,1))goto done;
    rc=converse(file,limit);
    a1_dma_stats(&dma);
    a1_dma_close(&dma);
done:
    free(keys);free(values);munmap((void*)file,model_size);return rc;
}
