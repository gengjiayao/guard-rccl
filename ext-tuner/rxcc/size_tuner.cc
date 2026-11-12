// Opt-in measured profile for the five-node, forty-rank experiment.
// RCCL's v3 cost table is contiguous, despite the float** ABI spelling.
#include "../example/nccl/tuner.h"
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>
#include <string>
#include <sstream>
#include <cmath>
struct Rule {size_t lo,hi;int algo,proto,channels;};
struct Context {bool enabled=false;std::vector<Rule> rules;ncclDebugLogger_t log=nullptr;};
static ncclResult_t init(size_t ranks,size_t nodes,ncclDebugLogger_t log,void** ptr) {
  auto* c=new(std::nothrow) Context;if(!c)return ncclSystemError;*ptr=c;c->log=log;
  if(ranks!=40 || nodes!=5 || getenv("NCCL_ALGO") || getenv("NCCL_PROTO"))return ncclSuccess;
  const char* env=getenv("RCCL_RXCC_TUNER_RULES");
  std::string rules=env?env:"0:32768:0:0:0,8388608:33554432:1:2:0";
  // Channels are never increased beyond the communicator's explicit capacity.
  int capacity=4;
  const char* minc=getenv("NCCL_MIN_NCHANNELS");const char* maxc=getenv("NCCL_MAX_NCHANNELS");
  if(minc&&maxc&&atoi(minc)==atoi(maxc)&&atoi(minc)>0)capacity=atoi(minc);
  std::stringstream ss(rules);std::string row;
  while(std::getline(ss,row,',')) {
    Rule r{};unsigned long long lo,hi;char extra;
    if(sscanf(row.c_str(),"%llu:%llu:%d:%d:%d%c",&lo,&hi,&r.algo,&r.proto,&r.channels,&extra)!=5 ||
       lo>hi || r.algo<0 || r.algo>=NCCL_NUM_ALGORITHMS || r.proto<0 || r.proto>=NCCL_NUM_PROTOCOLS ||
       r.channels<0 || r.channels>capacity) {c->rules.clear();return ncclSuccess;}
    r.lo=lo;r.hi=hi;
    for(const auto& old:c->rules) if(r.lo<=old.hi&&old.lo<=r.hi){c->rules.clear();return ncclSuccess;}
    c->rules.push_back(r);
  }
  c->enabled=!c->rules.empty();
  if(log)log(NCCL_LOG_INFO,NCCL_TUNING,__FILE__,__LINE__,"RXCC size tuner enabled=%d rules=%s",c->enabled,rules.c_str());
  return ncclSuccess;
}
static ncclResult_t get(void* ptr,ncclFunc_t type,size_t bytes,int pipe,float** raw,int na,int np,int* channels) {
  auto* c=static_cast<Context*>(ptr);
  if(!c || !c->enabled || type!=ncclFuncAllReduce || pipe!=1 || !raw || !channels || na!=NCCL_NUM_ALGORITHMS || np!=NCCL_NUM_PROTOCOLS)return ncclSuccess;
  auto* table=reinterpret_cast<float*>(raw);
  for(const auto& r:c->rules)if(bytes>=r.lo&&bytes<=r.hi){
    float& cost=table[r.algo*np+r.proto];
    if(!std::isfinite(cost)||cost<0)return ncclSuccess; // Respect unsupported/masked entries.
    cost=0; if(r.channels)*channels=r.channels;
    if(c->log)c->log(NCCL_LOG_INFO,NCCL_TUNING,__FILE__,__LINE__,"RXCC size tuner bytes=%zu algo=%d proto=%d channels=%d",bytes,r.algo,r.proto,r.channels);
    break;
  }
  return ncclSuccess;
}
static ncclResult_t destroy(void* ptr){delete static_cast<Context*>(ptr);return ncclSuccess;}
extern "C" { ncclTuner_v3_t ncclTunerPlugin_v3={"RXCC measured size profile v1",init,get,destroy}; }
