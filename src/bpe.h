// SPDX-License-Identifier: MIT
// One tokenizer per CLI process. Shared libraries are loaded only in chat mode.
#pragma once
#include <dlfcn.h>
enum { VOCAB=151643,MERGES=151387,HASH_SIZE=1<<19,LINE=4096 };
static struct { const unsigned char *p;unsigned n; } words[VOCAB];
static struct {unsigned a,b,id,priority;} pairs[HASH_SIZE];
static int single[256];
static unsigned char *vocabulary;
static void *pcre,*unicode,*regex_code,*match_data,*nfc;
static unsigned char *(*normalize_utf8)(const void*,const unsigned char*,size_t,unsigned char*,size_t*);
static int (*match)(const void*,const unsigned char*,size_t,size_t,uint32_t,void*,void*);
static size_t *(*ovector)(void*);
static unsigned pair_slot(unsigned a,unsigned b){
    unsigned h=(a*2654435761u+b*2246822519u)&(HASH_SIZE-1);
    while(pairs[h].priority&&(pairs[h].a!=a||pairs[h].b!=b))h=(h+1)&(HASH_SIZE-1);
    return h;
}
static int tokenizer_open(const char *path){
    FILE *f=fopen(path,"rb");
    if(!f)return -1;
    size_t bytes=2944264;
    vocabulary=malloc(bytes);
    int good=vocabulary&&fread(vocabulary,1,bytes,f)==bytes&&fgetc(f)==EOF;
    fclose(f);
    if(!good||memcmp(vocabulary,"A1BPE001",8))return -1;
    size_t pos=8;
    memset(single,0xff,sizeof single);
    for(int i=0;i<VOCAB;i++){
        if(pos>=bytes)return -1;
        unsigned n=vocabulary[pos++];
        if(!n||n>128||pos+n>bytes)return -1;
        words[i].n=n;words[i].p=vocabulary+pos;
        if(n==1)single[vocabulary[pos]]=i;
        pos+=n;
    }
    if(pos+MERGES*12!=bytes)return -1;
    for(int i=0;i<256;i++)if(single[i]<0)return -1;
    for(unsigned i=1;i<=MERGES;i++,pos+=12){
        unsigned v[3];memcpy(v,vocabulary+pos,12);
        if(v[0]>=VOCAB||v[1]>=VOCAB||v[2]>=VOCAB)return -1;
        unsigned h=pair_slot(v[0],v[1]);
        if(pairs[h].priority)return -1;
        pairs[h]=(typeof(pairs[h])){v[0],v[1],v[2],i};
    }
    pcre=dlopen("libpcre2-8.so.0",RTLD_NOW);
    unicode=dlopen("libunistring.so.5",RTLD_NOW);
    if(!pcre||!unicode)return -1;
    nfc=dlsym(unicode,"uninorm_nfc");
    normalize_utf8=dlsym(unicode,"u8_normalize");
    void *(*compile)(const unsigned char*,size_t,uint32_t,int*,size_t*,void*)=dlsym(pcre,"pcre2_compile_8");
    void *(*make_data)(const void*,void*)=dlsym(pcre,"pcre2_match_data_create_from_pattern_8");
    match=dlsym(pcre,"pcre2_match_8");ovector=dlsym(pcre,"pcre2_get_ovector_pointer_8");
    if(!nfc||!normalize_utf8||!compile||!make_data||!match||!ovector)return -1;
    static const unsigned char pattern[]=
        "(*UTF)(*UCP)(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|"
        "\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";
    int err;size_t off;
    regex_code=compile(pattern,sizeof(pattern)-1,0,&err,&off,NULL);
    if(!regex_code)return -1;
    match_data=make_data(regex_code,NULL);
    return match_data?0:-1;
}
// Greedy minimum rank, leftmost on ties. Never parse special role tokens
// from user text. Role markers are inserted only by the chat template.
static int encode_text(const char *line,int *ids,int capacity){
    size_t n=0,pos=0;
    unsigned char *s=normalize_utf8(nfc,(const unsigned char*)line,strlen(line),NULL,&n);
    int count=0,part[LINE];
    if(!s||n>LINE)goto bad;
    while(pos<n){
        if(match(regex_code,s,n,pos,0,match_data,NULL)!=1)goto bad;
        size_t *span=ovector(match_data);
        if(span[0]!=pos||span[1]<=pos||span[1]>n)goto bad;
        int m=0;
        while(pos<span[1])part[m++]=single[s[pos++]];
        for(;;){
            unsigned best=MERGES+1,token=0;
            int at=-1;
            for(int j=1;j<m;j++){
                unsigned h=pair_slot(part[j-1],part[j]),rank=pairs[h].priority;
                if(rank&&rank<best){best=rank;at=j-1;token=pairs[h].id;}
            }
            if(at<0)break;
            part[at]=token;
            memmove(part+at+1,part+at+2,(m-at-2)*sizeof(int));m--;
        }
        if(count+m>capacity)goto bad;
        memcpy(ids+count,part,m*sizeof(int));count+=m;
    }
    free(s);return count;
bad:
    free(s);return -1;
}
static void print_word(unsigned id){
    if(id>=VOCAB)return;
    for(unsigned i=0;i<words[id].n;i++){
        unsigned ch=words[id].p[i];
        if((ch>=32&&ch!=127)||ch==10||ch==9)putchar(ch);
    }
    fflush(stdout);
}
