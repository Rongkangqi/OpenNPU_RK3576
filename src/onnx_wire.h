// SPDX-License-Identifier: MIT
// Read-only protobuf cursor for the supported subset of ONNX. No recursion,
// external data, code loading or path construction from ONNX strings.
#pragma once
typedef struct { const uint8_t *p; size_t size; } Bytes;
typedef struct { unsigned id,wire; uint64_t number; Bytes data; } Field;
static Bytes pop(Bytes *s,uint64_t n){
    check(n<=s->size,"truncated protobuf");
    Bytes b={s->p,n};
    s->size-=n;s->p+=n;
    return b;
}
static uint64_t varint(Bytes *s){
    uint64_t x=0;
    for(int i=0;i<=63;i+=7){
        unsigned c=*pop(s,1).p;
        check(i<63||c<=1,"varint overflow");
        x|=(uint64_t)(c&127)<<i;
        if(c<128)return x;
    }
    fail("invalid varint");
}
static Field field(Bytes *s){
    uint64_t tag=varint(s);
    check(tag>=8&&tag<=UINT32_MAX,"invalid tag");
    Field f={.id=tag>>3,.wire=tag&7};
    switch(f.wire){
    case 0:f.number=varint(s);break;
    case 1:f.data=pop(s,8);break;
    case 2:f.data=pop(s,varint(s));break;
    case 5:f.data=pop(s,4);break;
    default:fail("unsupported protobuf wire type");
    }
    return f;
}
#define EACH(it,source) for(Bytes it##_rest=(source);it##_rest.size;) \
    for(Field it=field(&it##_rest);it.id;it.id=0)
static Field one(Bytes b,unsigned id,unsigned wire){
    Field out={0};
    EACH(f,b)if(f.id==id){
        check(!out.id&&f.wire==wire,"duplicate or invalid field");
        out=f;
    }
    return out;
}
static Bytes data(Bytes b,unsigned id){return one(b,id,2).data;}
static uint64_t number(Bytes b,unsigned id){return one(b,id,0).number;}
static int equals(Bytes a,Bytes b){
    return a.size==b.size&&(!a.size||!memcmp(a.p,b.p,a.size));
}
static int is(Bytes a,const char *s){
    return equals(a,(Bytes){(const uint8_t*)s,strlen(s)});
}
static int narrow(int64_t v){
    check(v>=-1048576&&v<=1048576,"integer outside supported range");
    return (int)v;
}
static int integers(Bytes b,unsigned id,int *values,int capacity){
    int n=0;
    EACH(f,b)if(f.id==id){
        if(f.wire==0){
            check(n<capacity,"too many integers");
            values[n++]=narrow(f.number);
        }else{
            check(f.wire==2,"invalid packed field");
            while(f.data.size){
                check(n<capacity,"too many packed integers");
                values[n++]=narrow(varint(&f.data));
            }
        }
    }
    return n;
}
static Bytes attr(Bytes node,const char *name,int type){
    Bytes found={0};
    EACH(f,node)if(f.id==5&&is(data(f.data,1),name)){
        check(!found.p&&number(f.data,20)==(unsigned)type,"invalid attribute");
        found=f.data;
    }
    return found;
}
static int integer(Bytes node,const char *name,int fallback){
    Bytes b=attr(node,name,2);
    if(!b.p)return fallback;
    Field f=one(b,3,0);
    check(f.id,"missing integer");
    return narrow(f.number);
}
static float real(Bytes node,const char *name,float fallback){
    Bytes b=attr(node,name,1);
    if(!b.p)return fallback;
    Field f=one(b,2,5);
    check(f.id,"missing float");
    float v;
    memcpy(&v,f.data.p,4);
    check(isfinite(v),"nonfinite attribute");
    return v;
}
static void vector(Bytes node,const char *name,int *v,int n){
    Bytes b=attr(node,name,7);
    if(b.p)check(integers(b,8,v,n)==n,"attribute length");
}
// Fail closed for attributes that could change operator semantics.
static void allow(Bytes node,const char *names){
    EACH(f,node)if(f.id==5){
        Bytes key=data(f.data,1);
        int ok=0;
        for(const char *p=names;*p;){
            size_t n=strcspn(p," ");
            if(equals(key,(Bytes){(const uint8_t*)p,n}))ok=1;
            p+=n;if(*p)p++;
        }
        check(ok,"unsupported attribute");
    }
}
