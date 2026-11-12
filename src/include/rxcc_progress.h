#ifndef RCCL_RXCC_PROGRESS_H_
#define RCCL_RXCC_PROGRESS_H_

#include <algorithm>
#include <cstdint>

// Completion feedback is deliberately independent of NIC CNP/ECN telemetry.
// Samples include sender/GPU/proxy dependencies; they are not network RTTs.
struct RxccProgressController {
  int mode=0, floor=1, ceiling=1, window=1, savedWindow=1;
  uint64_t epochNs=2000000, lastNs=0, activeNs=0, bytes=0, samples=0;
  uint64_t inFlight=0, completions=0, epochs=0, changes=0, pressureEpochs=0;
  uint64_t probes=0, accepted=0, rejected=0, windowSamples[9]={};
  double latencySum=0, minLatency=0, peakRate=0, stableRate=0, stableLatency=0;
  double referenceRate=0, referenceLatency=0, probeRate=0, probeLatency=0;
  int pressure=0, clean=0, sinceChange=0, probePhase=0, direction=-1;
  double delayRatio=2.0;

  void init(int m,int initial,int low,int high,uint64_t period,double ratio) {
    mode=m; floor=std::max(1,low); ceiling=std::max(floor,high);
    window=std::max(floor,std::min(ceiling,initial)); savedWindow=window;
    epochNs=std::max<uint64_t>(100000,period); delayRatio=std::max(1.1,ratio);
  }
  void account(uint64_t now) {
    if (lastNs && inFlight && now>=lastNs) activeNs+=now-lastNs;
    lastNs=now;
  }
  void grant(uint64_t now) { account(now); ++inFlight; }
  void setWindow(int next) {
    next=std::max(floor,std::min(ceiling,next));
    if(next!=window){window=next;++changes;}
    sinceChange=0;pressure=0;clean=0;
  }
  void complete(uint64_t now,uint64_t count,uint64_t residence) {
    account(now);
    if(inFlight) --inFlight;
    bytes+=count;
    // Normalize for payload length; exclude tiny sync/tail requests.
    if(count>=16384 && residence) {
      latencySum+=double(residence)*131072.0/double(count);++samples;
    }
    ++completions;
    ++windowSamples[std::max(0,std::min(8,window))];
    if(activeNs<epochNs || samples<16)return;
    double rate=double(bytes)/double(activeNs),latency=latencySum/double(samples);
    activeNs=bytes=samples=0;latencySum=0;++epochs;++sinceChange;
    minLatency=minLatency ? std::min(latency,minLatency*1.001) : latency;
    peakRate=std::max(rate,peakRate*0.995);
    bool congested=latency>minLatency*delayRatio && rate<peakRate*0.90;
    if(congested){++pressure;clean=0;++pressureEpochs;}else{pressure=0;++clean;}
    if(mode<=1)return;
    if(mode==2) {
      if(pressure>=2 && sinceChange>=2 && window>floor)setWindow(window-1);
      else if(clean>=8 && sinceChange>=8 && window<ceiling)setWindow(window+1);
      return;
    }
    // A changed window gets one settling epoch and two measurement epochs.
    if(probePhase) {
      if(probePhase==1){probePhase=2;return;}
      probeRate+=rate;probeLatency+=latency;
      if(probePhase++<3)return;
      double trialRate=probeRate/2.0,trialLatency=probeLatency/2.0;
      bool better=trialRate>referenceRate*1.03 ||
        (trialRate>=referenceRate*0.99 && trialLatency<referenceLatency*0.80);
      if(better){++accepted;stableRate=trialRate;stableLatency=trialLatency;}
      else{++rejected;setWindow(savedWindow);direction=-direction;}
      probePhase=0;sinceChange=pressure=clean=0;return;
    }
    stableRate=stableRate ? 0.75*stableRate+0.25*rate : rate;
    stableLatency=stableLatency ? 0.75*stableLatency+0.25*latency : latency;
    if(sinceChange<8 || epochs<8 || floor==ceiling)return;
    bool down=pressure>=2 && window>floor;
    bool recovery=clean>=8 && window<ceiling;
    if(mode==3 && !down && !recovery)return;
    if(mode==3)direction=down ? -1 : 1;
    int next=window+direction;
    if(next<floor || next>ceiling){direction=-direction;next=window+direction;}
    if(next<floor || next>ceiling)return;
    savedWindow=window;referenceRate=stableRate;referenceLatency=stableLatency;
    probeRate=probeLatency=0;probePhase=1;++probes;setWindow(next);
  }
};

#endif
