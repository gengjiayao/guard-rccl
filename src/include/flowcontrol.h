/*************************************************************************
 * Copyright (c) 2026. All rights reserved.
 *
 * Receiver-driven flow control for RCCL point-to-point network traffic.
 ************************************************************************/

#ifndef RCCL_FLOWCONTROL_H_
#define RCCL_FLOWCONTROL_H_

#include "nccl.h"
#include <stdint.h>
#include <sys/types.h>
#include <mutex>

#define NCCL_FC_MAX_FLOWS 512
#define NCCL_FC_MAX_NICS 16

#define NCCL_FC_RATE_MSG_MAGIC 0x52464352u /* "RFCR" */
#define NCCL_FC_RATE_MSG_VERSION 1

enum ncclFcRateMsgType : uint16_t {
  NCCL_FC_RATE_UPDATE = 1,
  NCCL_FC_FLOW_REMOVE = 2,
  NCCL_FC_FLOW_BYPASS = 3
};

// Fixed-size message carried by the per-NET-connection TCP control stream.
// A zero rate in an UPDATE means pause; REMOVE is a distinct operation.
struct ncclFcRateMsg {
  uint32_t magic;
  uint16_t version;
  uint16_t type;
  uint64_t opCount;
  double authorizedRate;
  int32_t senderRank;
  int32_t channelId;
};

typedef void (*ncclFcRateChangeCallback_t)(
    void* context, void* route, const struct ncclFcRateMsg* msg);

enum ncclFlowState {
  NCCL_FLOW_FREE = 0,
  NCCL_FLOW_ACTIVE = 1,
  NCCL_FLOW_PENDING = 2,
  NCCL_FLOW_OFFLOAD = 3
};

struct ncclFlowEntry {
  void* route;
  int senderRank;
  int channelId;
  int netDev;
  uint64_t opCount;
  double authorizedRate;
  ssize_t totalBytes;
  ssize_t completedBytes;
  ssize_t remainingQuota;
  enum ncclFlowState state;
  uint64_t arrivalOrder;
  double estimatedRate;
  uint64_t lastProgressNs;
  bool proactiveReleased;
  bool bypass;
};

struct ncclRecvFlowControl {
  struct ncclFlowEntry flows[NCCL_FC_MAX_FLOWS];
  int numActive;
  int numPending;
  int maxConcurrent;
  ssize_t quotaPerRound;
  int tpRank;
  uint64_t nextArrivalOrder;

  bool enabled;
  bool bandwidthFromEnv;
  double configuredBandwidth;
  double fallbackBandwidth;
  int rankShare;
  int minSenders;
  int numNics;
  int nicDev[NCCL_FC_MAX_NICS];
  double nicBandwidth[NCCL_FC_MAX_NICS];

  ssize_t bdpBytes;
  bool proactiveRelease;
  double baseRttSec;

  ncclFcRateChangeCallback_t rateChangeCallback;
  void* rateChangeContext;
  std::mutex mutex;
};

// Global enable switch. Disabled by default to preserve stock RCCL behavior.
bool ncclFlowControlEnabled();

ncclResult_t ncclFlowControlInit(struct ncclRecvFlowControl* fc, int tpRank,
                                 int localRankShare, double fallbackBandwidth);
ncclResult_t ncclFlowControlRegisterNic(struct ncclRecvFlowControl* fc,
                                        int netDev, int speedMbps);
void ncclFlowControlSetCallback(struct ncclRecvFlowControl* fc,
                                ncclFcRateChangeCallback_t callback,
                                void* context);

ncclResult_t ncclFlowControlAddFlow(struct ncclRecvFlowControl* fc, void* route,
                                    int senderRank, int channelId,
                                    uint64_t opCount, int netDev,
                                    ssize_t totalBytes, double* authorizedRate);
ncclResult_t ncclFlowControlReportProgress(
    struct ncclRecvFlowControl* fc, void* route, uint64_t opCount,
    ssize_t additionalBytes);
ncclResult_t ncclFlowControlRemoveFlow(struct ncclRecvFlowControl* fc,
                                       void* route, uint64_t opCount);
ncclResult_t ncclFlowControlRemoveRoute(struct ncclRecvFlowControl* fc,
                                        void* route);
ncclResult_t ncclFlowControlDestroy(struct ncclRecvFlowControl* fc);

#endif // RCCL_FLOWCONTROL_H_
