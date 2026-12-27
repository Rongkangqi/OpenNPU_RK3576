// SPDX-License-Identifier: MIT
// A1GRAPH1, little-endian ARM64. No pointers or executable code in the file.
#include "graph.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(x) do{if(!(x)){fprintf(stderr,"graph rejected at %d\n",__LINE__);goto done;}}while(0)
int main(int argc,char **argv){
    if(argc!=3)return 2;
    FILE *file=fopen(argv[1],"rb"),*input=fopen(argv[2],"rb");
    A1Node nodes[128]={0};
    A1Graph *graph=NULL;
    float *x=NULL,*y=NULL;
    int rc=2;
    char magic[8];
    uint32_t count,rows,cols;
    size_t constants=0;
    REQUIRE(file&&input&&fread(magic,1,8,file)==8&&!memcmp(magic,"A1GRAPH1",8));
    REQUIRE(fread(&count,4,1,file)==1&&count&&count<=128);
    for(unsigned i=0;i<count;i++){
        uint32_t v[7];
        REQUIRE(fread(v,4,7,file)==7&&v[0]<=A1_G_ADD_RELU&&v[3]<=A1_W4A16&&v[4]<=1);
        A1Node *op=nodes+i;
        *op=(A1Node){.kind=v[0],.lhs=v[1],.rhs=v[2],.backend=v[3],.core=v[4],.rows=v[5],.cols=v[6]};
        REQUIRE((op->kind==A1_G_INPUT)==(i==0));
        if(op->kind<=A1_G_CONST){
            REQUIRE(op->rows&&op->cols&&op->rows<=2048&&op->cols<=2048&&!op->lhs&&!op->rhs);
            if(op->kind==A1_G_CONST){
                size_t len=(size_t)op->rows*op->cols;
                constants+=len;
                REQUIRE(constants<=16777216);
                float *p=malloc(4*len);
                op->data=p;op->capacity=len;
                REQUIRE(p&&fread(p,4,len,file)==len);
            }
        }else REQUIRE(!op->rows&&!op->cols&&op->lhs<i&&op->rhs<i);
    }
    REQUIRE(fgetc(file)==EOF&&!ferror(file));
    size_t size=(size_t)nodes[0].rows*nodes[0].cols;
    x=malloc(4*size);
    REQUIRE(x&&fread(x,4,size,input)==size&&fgetc(input)==EOF&&!ferror(input));
    graph=a1_graph_new(nodes,count);
    REQUIRE(graph&&!a1_graph_shape(graph,&rows,&cols));
    size_t n=(size_t)rows*cols;
    y=malloc(4*n);
    REQUIRE(y&&!a1_graph_run(graph,x,size,y,n));
    REQUIRE(fwrite("A1OUT001",1,8,stdout)==8&&fwrite(&rows,4,1,stdout)==1&&
            fwrite(&cols,4,1,stdout)==1&&fwrite(y,4,n,stdout)==n&&!fflush(stdout));
    rc=0;
done:
    if(file)fclose(file);
    if(input)fclose(input);
    for(unsigned i=0;i<128;i++)free((void*)nodes[i].data);
    a1_graph_free(graph);
    free(x);free(y);
    return rc;
}
