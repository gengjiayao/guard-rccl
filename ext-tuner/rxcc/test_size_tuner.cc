#include "size_tuner.cc"
#include <cassert>
static void call(void* c,ncclFunc_t fn,size_t bytes,float t[6][3],int& ch,int pipe=1){assert(get(c,fn,bytes,pipe,(float**)t,6,3,&ch)==ncclSuccess);}
int main(){
 unsetenv("NCCL_ALGO");unsetenv("NCCL_PROTO");unsetenv("NCCL_MIN_NCHANNELS");unsetenv("NCCL_MAX_NCHANNELS");unsetenv("RCCL_RXCC_TUNER_RULES");
 void* c;assert(init(40,5,nullptr,&c)==ncclSuccess);float t[6][3];auto reset=[&](){for(auto& row:t)for(float& v:row)v=7;};int ch=0;
 reset();call(c,ncclFuncAllReduce,8192,t,ch);assert(t[0][0]==0&&t[1][0]==7&&ch==0);
 reset();t[0][0]=-1;call(c,ncclFuncAllReduce,8192,t,ch);assert(t[0][0]==-1&&t[0][2]==7);
 reset();call(c,ncclFuncAllReduce,33554432,t,ch);assert(t[1][2]==0&&t[0][0]==7);
 reset();call(c,ncclFuncAllReduce,65536,t,ch);assert(t[0][0]==7&&t[1][2]==7);
 reset();call(c,ncclFuncAllGather,8192,t,ch);assert(t[0][0]==7);
 reset();call(c,ncclFuncAllReduce,8192,t,ch,2);assert(t[0][0]==7);destroy(c);
 init(8,1,nullptr,&c);reset();call(c,ncclFuncAllReduce,8192,t,ch);assert(t[0][0]==7);destroy(c);
 setenv("NCCL_ALGO","Ring",1);init(40,5,nullptr,&c);reset();call(c,ncclFuncAllReduce,8192,t,ch);assert(t[0][0]==7);destroy(c);unsetenv("NCCL_ALGO");
 for(const char* invalid:{"0:10:0:0:8","0:10:0:0:0,10:20:1:2:0","4:3:0:0:0","garbage"}){setenv("RCCL_RXCC_TUNER_RULES",invalid,1);init(40,5,nullptr,&c);reset();call(c,ncclFuncAllReduce,4,t,ch);assert(t[0][0]==7);destroy(c);}
 puts("size tuner ABI/eligibility/masked entry/range checks passed");
}
