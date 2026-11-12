/*************************************************************************
 * Copyright (c) 2026. All rights reserved.
 *
 * Receiver-driven flow control for RCCL point-to-point network traffic.
 ************************************************************************/

#include "flowcontrol.h"
#include "debug.h"
#include "param.h"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstring>
#include <time.h>

NCCL_PARAM(RecvFlowControlEnable, "RECV_FC_ENABLE", 0);
NCCL_PARAM(RecvFlowControlBandwidthGBs, "RECV_FC_BW_GBS", -1);
NCCL_PARAM(RecvFlowControlRankShare, "RECV_FC_RANK_SHARE", 0);
NCCL_PARAM(RecvFlowControlMaxConcurrent, "RECV_FC_MAX_CONCURRENT", 0);
NCCL_PARAM(RecvFlowControlQuotaMB, "RECV_FC_QUOTA_MB", 4);
NCCL_PARAM(RecvFlowControlBdpBytes, "RECV_FC_BDP_BYTES", 0);
NCCL_PARAM(RecvFlowControlProactiveRelease, "RECV_FC_PROACTIVE_RELEASE", 0);
NCCL_PARAM(RecvFlowControlBaseRttUs, "RECV_FC_BASE_RTT_US", 22);
NCCL_PARAM(RecvFlowControlRateHysteresisPct, "RECV_FC_RATE_HYSTERESIS_PCT", 2);
NCCL_PARAM(RecvFlowControlQuotaRttMultiplier, "RECV_FC_QUOTA_RTT_MULTIPLIER", 8);
NCCL_PARAM(RecvFlowControlMinSenders, "RECV_FC_MIN_SENDERS", 2);

static constexpr double kEwmaOldWeight = 0.125;
static constexpr double kMinRateUpdateDelta = 16.0 * 1024.0 * 1024.0;
static constexpr ssize_t kMaxAdaptiveQuota = 64 * 1024 * 1024;

static inline uint64_t monotonicNs() {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
}

bool ncclFlowControlEnabled() {
  return ncclParamRecvFlowControlEnable() != 0;
}

static inline bool flowMatches(const struct ncclFlowEntry* flow, void* route,
                               uint64_t opCount) {
  return flow->state != NCCL_FLOW_FREE && flow->route == route &&
         flow->opCount == opCount;
}

static double bandwidthForNetDev(const struct ncclRecvFlowControl* fc,
                                 int netDev) {
  if (fc->bandwidthFromEnv) return fc->configuredBandwidth;
  for (int i = 0; i < fc->numNics; i++) {
    if (fc->nicDev[i] == netDev) return fc->nicBandwidth[i];
  }
  return fc->fallbackBandwidth;
}

static int activeOnNetDev(const struct ncclRecvFlowControl* fc, int netDev) {
  int count = 0;
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    if (fc->flows[i].state == NCCL_FLOW_ACTIVE &&
        fc->flows[i].netDev == netDev) {
      count++;
    }
  }
  return count;
}

static int activeSendersOnNetDev(const struct ncclRecvFlowControl* fc,
                                 int netDev) {
  int count = 0;
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    const struct ncclFlowEntry* flow = &fc->flows[i];
    if (flow->state != NCCL_FLOW_ACTIVE || flow->netDev != netDev) continue;
    bool seen = false;
    for (int j = 0; j < i; j++) {
      const struct ncclFlowEntry* prior = &fc->flows[j];
      if (prior->state == NCCL_FLOW_ACTIVE &&
          prior->netDev == netDev &&
          prior->senderRank == flow->senderRank) {
        seen = true;
        break;
      }
    }
    if (!seen) count++;
  }
  return count;
}

static int activeFlowsForSender(const struct ncclRecvFlowControl* fc,
                                int netDev, int senderRank) {
  int count = 0;
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    const struct ncclFlowEntry* flow = &fc->flows[i];
    if (flow->state == NCCL_FLOW_ACTIVE && flow->netDev == netDev &&
        flow->senderRank == senderRank) {
      count++;
    }
  }
  return count;
}

static ssize_t quotaForRate(const struct ncclRecvFlowControl* fc,
                            double rate) {
  if (fc->quotaPerRound <= 0 || rate <= 0.0) return fc->quotaPerRound;
  int64_t multiplier = ncclParamRecvFlowControlQuotaRttMultiplier();
  if (multiplier < 1) multiplier = 1;
  double adaptive = rate * fc->baseRttSec * (double)multiplier;
  adaptive = std::min(adaptive, (double)kMaxAdaptiveQuota);
  return std::max(fc->quotaPerRound, (ssize_t)adaptive);
}

static struct ncclFcRateMsg makeRateMessage(
    const struct ncclFlowEntry* flow, enum ncclFcRateMsgType type) {
  struct ncclFcRateMsg msg = {};
  msg.magic = NCCL_FC_RATE_MSG_MAGIC;
  msg.version = NCCL_FC_RATE_MSG_VERSION;
  msg.type = type;
  msg.opCount = flow->opCount;
  msg.authorizedRate =
      (type == NCCL_FC_RATE_UPDATE || type == NCCL_FC_FLOW_BYPASS)
          ? flow->authorizedRate
          : 0.0;
  msg.senderRank = flow->senderRank;
  msg.channelId = flow->channelId;
  return msg;
}

// The callback only enqueues a fixed-size message and must not block.
static void notifyFlow(struct ncclRecvFlowControl* fc,
                       const struct ncclFlowEntry* flow,
                       enum ncclFcRateMsgType type) {
  if (fc->rateChangeCallback == nullptr || flow->route == nullptr) return;
  struct ncclFcRateMsg msg = makeRateMessage(flow, type);
  fc->rateChangeCallback(fc->rateChangeContext, flow->route, &msg);
}

static void recalculateNetDev(struct ncclRecvFlowControl* fc, int netDev) {
  int active = activeOnNetDev(fc, netDev);
  if (active == 0) return;

  int senders = activeSendersOnNetDev(fc, netDev);
  if (senders == 0) return;
  // One sender cannot create receiver incast. Keep it registered so the
  // receiver can activate pacing as soon as a competitor arrives, while the
  // sender runs on the bypass fast path in the uncontended case.
  bool bypass = fc->maxConcurrent == 0 && senders < fc->minSenders;
  double senderRate = bandwidthForNetDev(fc, netDev) / (double)senders;
  int64_t hysteresisPct = ncclParamRecvFlowControlRateHysteresisPct();
  if (hysteresisPct < 0) hysteresisPct = 0;

  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    struct ncclFlowEntry* flow = &fc->flows[i];
    if (flow->state != NCCL_FLOW_ACTIVE || flow->netDev != netDev) continue;
    int senderFlows = activeFlowsForSender(fc, netDev, flow->senderRank);
    double fairRate = senderRate / (double)std::max(senderFlows, 1);
    bool newlyActive = flow->authorizedRate < 0.0;
    if (bypass) {
      if (newlyActive || !flow->bypass) {
        flow->authorizedRate = bandwidthForNetDev(fc, netDev);
        flow->bypass = true;
        notifyFlow(fc, flow, NCCL_FC_FLOW_BYPASS);
      }
      continue;
    }
    double updateDelta =
        std::max(kMinRateUpdateDelta,
                 std::fabs(fairRate) * (double)hysteresisPct / 100.0);
    if (newlyActive || flow->bypass ||
        std::fabs(flow->authorizedRate - fairRate) > updateDelta) {
      flow->authorizedRate = fairRate;
      flow->bypass = false;
      if (newlyActive) flow->remainingQuota = quotaForRate(fc, fairRate);
      notifyFlow(fc, flow, NCCL_FC_RATE_UPDATE);
    }
  }

  INFO(NCCL_NET,
       "FlowControl rank %d netDev %d: %d active flows from %d senders, %.3f GiB/s per sender, %d pending",
       fc->tpRank, netDev, active, senders,
       senderRate / (1024.0 * 1024.0 * 1024.0), fc->numPending);
}

// Promotes the oldest pending flow on a NIC. Each NIC has an independent
// concurrency budget so an idle NIC never waits behind another NIC's queue.
static int promotePending(struct ncclRecvFlowControl* fc, int netDev) {
  if (fc->numPending == 0) return -1;
  if (fc->maxConcurrent > 0 &&
      activeOnNetDev(fc, netDev) >= fc->maxConcurrent) {
    return -1;
  }

  int oldest = -1;
  uint64_t order = UINT64_MAX;
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    if (fc->flows[i].state == NCCL_FLOW_PENDING &&
        fc->flows[i].netDev == netDev &&
        fc->flows[i].arrivalOrder < order) {
      oldest = i;
      order = fc->flows[i].arrivalOrder;
    }
  }
  if (oldest < 0) return -1;

  struct ncclFlowEntry* flow = &fc->flows[oldest];
  flow->state = NCCL_FLOW_ACTIVE;
  flow->remainingQuota = fc->quotaPerRound;
  flow->authorizedRate = -1.0; // Force an UPDATE after promotion.
  flow->bypass = false;
  fc->numPending--;
  fc->numActive++;
  INFO(NCCL_NET,
       "FlowControl rank %d: promoted sender %d ch %d op %lu, active=%d pending=%d",
       fc->tpRank, flow->senderRank, flow->channelId, flow->opCount,
       fc->numActive, fc->numPending);
  return oldest;
}

static void recalculateAfterActiveChange(struct ncclRecvFlowControl* fc,
                                         int oldNetDev) {
  promotePending(fc, oldNetDev);
  recalculateNetDev(fc, oldNetDev);
}

static void removeFlowByIndex(struct ncclRecvFlowControl* fc, int index,
                              bool notifySender) {
  struct ncclFlowEntry* flow = &fc->flows[index];
  enum ncclFlowState oldState = flow->state;
  int oldNetDev = flow->netDev;

  if (notifySender) notifyFlow(fc, flow, NCCL_FC_FLOW_REMOVE);
  flow->state = NCCL_FLOW_FREE;
  flow->route = nullptr;

  if (oldState == NCCL_FLOW_ACTIVE) {
    fc->numActive--;
    recalculateAfterActiveChange(fc, oldNetDev);
  } else if (oldState == NCCL_FLOW_PENDING) {
    fc->numPending--;
  }
}

static void proactiveRelease(struct ncclRecvFlowControl* fc, int index) {
  struct ncclFlowEntry* flow = &fc->flows[index];
  int oldNetDev = flow->netDev;
  flow->state = NCCL_FLOW_OFFLOAD;
  flow->proactiveReleased = true;
  fc->numActive--;
  flow->authorizedRate = bandwidthForNetDev(fc, oldNetDev);
  flow->bypass = true;
  notifyFlow(fc, flow, NCCL_FC_FLOW_BYPASS);

  INFO(NCCL_NET,
       "FlowControl rank %d: proactive release sender %d ch %d op %lu, remain=%ld",
       fc->tpRank, flow->senderRank, flow->channelId, flow->opCount,
       (long)(flow->totalBytes - flow->completedBytes));
  recalculateAfterActiveChange(fc, oldNetDev);
}

static void rotateActive(struct ncclRecvFlowControl* fc, int index) {
  struct ncclFlowEntry* flow = &fc->flows[index];
  int oldNetDev = flow->netDev;
  flow->state = NCCL_FLOW_PENDING;
  flow->authorizedRate = 0.0;
  flow->bypass = false;
  flow->arrivalOrder = fc->nextArrivalOrder++;
  fc->numActive--;
  fc->numPending++;
  notifyFlow(fc, flow, NCCL_FC_RATE_UPDATE);

  promotePending(fc, oldNetDev);
  recalculateNetDev(fc, oldNetDev);
}

ncclResult_t ncclFlowControlInit(struct ncclRecvFlowControl* fc, int tpRank,
                                 int localRankShare,
                                 double fallbackBandwidth) {
  if (fc == nullptr) return ncclInvalidArgument;

  memset(fc->flows, 0, sizeof(fc->flows));
  fc->numActive = 0;
  fc->numPending = 0;
  fc->tpRank = tpRank;
  fc->nextArrivalOrder = 0;
  fc->enabled = ncclFlowControlEnabled();
  fc->rateChangeCallback = nullptr;
  fc->rateChangeContext = nullptr;
  fc->numNics = 0;
  memset(fc->nicDev, -1, sizeof(fc->nicDev));
  memset(fc->nicBandwidth, 0, sizeof(fc->nicBandwidth));

  int64_t configuredRankShare = ncclParamRecvFlowControlRankShare();
  fc->rankShare = configuredRankShare > 0
                      ? (int)configuredRankShare
                      : (localRankShare > 0 ? localRankShare : 1);
  int64_t minSenders = ncclParamRecvFlowControlMinSenders();
  fc->minSenders = minSenders > 1 ? (int)minSenders : 1;

  int64_t bandwidthGBs = ncclParamRecvFlowControlBandwidthGBs();
  fc->bandwidthFromEnv = bandwidthGBs > 0;
  fc->configuredBandwidth =
      fc->bandwidthFromEnv
          ? (double)bandwidthGBs * 1024.0 * 1024.0 * 1024.0
          : 0.0;
  fc->fallbackBandwidth =
      fallbackBandwidth > 0 ? fallbackBandwidth : 1024.0 * 1024.0 * 1024.0;

  int64_t maxConcurrent = ncclParamRecvFlowControlMaxConcurrent();
  fc->maxConcurrent = maxConcurrent > 0 ? (int)maxConcurrent : 0;

  int64_t quotaMB = ncclParamRecvFlowControlQuotaMB();
  fc->quotaPerRound =
      quotaMB > 0 ? (ssize_t)quotaMB * 1024 * 1024 : 0;

  int64_t bdpBytes = ncclParamRecvFlowControlBdpBytes();
  fc->bdpBytes = bdpBytes > 0 ? (ssize_t)bdpBytes : 0;
  fc->proactiveRelease = ncclParamRecvFlowControlProactiveRelease() != 0;
  int64_t baseRttUs = ncclParamRecvFlowControlBaseRttUs();
  fc->baseRttSec = (baseRttUs > 0 ? (double)baseRttUs : 22.0) * 1e-6;

  if (fc->enabled) {
    INFO(NCCL_NET,
         "FlowControl rank %d enabled: bandwidth=%s, rankShare=%d, minSenders=%d, maxConcurrent=%d, quota=%ld MiB, bdp=%ld, proactive=%d",
         fc->tpRank, fc->bandwidthFromEnv ? "environment" : "NIC discovery",
         fc->rankShare, fc->minSenders, fc->maxConcurrent,
         (long)(fc->quotaPerRound / (1024 * 1024)), (long)fc->bdpBytes,
         fc->proactiveRelease ? 1 : 0);
  }
  return ncclSuccess;
}

ncclResult_t ncclFlowControlRegisterNic(struct ncclRecvFlowControl* fc,
                                        int netDev, int speedMbps) {
  if (fc == nullptr || !fc->enabled || netDev < 0) return ncclSuccess;
  std::lock_guard<std::mutex> lock(fc->mutex);

  for (int i = 0; i < fc->numNics; i++) {
    if (fc->nicDev[i] == netDev) return ncclSuccess;
  }
  if (fc->numNics == NCCL_FC_MAX_NICS) {
    WARN("FlowControl rank %d: NIC table is full, ignoring netDev %d",
         fc->tpRank, netDev);
    return ncclSuccess;
  }

  double bandwidth = speedMbps > 0
                         ? (double)speedMbps * 1.0e6 / 8.0 /
                               (double)fc->rankShare
                         : fc->fallbackBandwidth;
  int slot = fc->numNics++;
  fc->nicDev[slot] = netDev;
  fc->nicBandwidth[slot] = bandwidth;

  INFO(NCCL_NET,
       "FlowControl rank %d: netDev %d speed=%d Mbps, per-rank budget=%.3f GiB/s",
       fc->tpRank, netDev, speedMbps,
       bandwidthForNetDev(fc, netDev) / (1024.0 * 1024.0 * 1024.0));
  recalculateNetDev(fc, netDev);
  return ncclSuccess;
}

void ncclFlowControlSetCallback(struct ncclRecvFlowControl* fc,
                                ncclFcRateChangeCallback_t callback,
                                void* context) {
  if (fc == nullptr) return;
  std::lock_guard<std::mutex> lock(fc->mutex);
  fc->rateChangeCallback = callback;
  fc->rateChangeContext = context;
}

ncclResult_t ncclFlowControlAddFlow(struct ncclRecvFlowControl* fc, void* route,
                                    int senderRank, int channelId,
                                    uint64_t opCount, int netDev,
                                    ssize_t totalBytes,
                                    double* authorizedRate) {
  if (fc == nullptr || authorizedRate == nullptr) return ncclInvalidArgument;
  if (!fc->enabled) {
    *authorizedRate = 0.0;
    return ncclSuccess;
  }

  std::lock_guard<std::mutex> lock(fc->mutex);
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    if (flowMatches(&fc->flows[i], route, opCount)) {
      *authorizedRate = fc->flows[i].authorizedRate;
      return ncclSuccess;
    }
  }

  int slot = -1;
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    if (fc->flows[i].state == NCCL_FLOW_FREE) {
      slot = i;
      break;
    }
  }
  if (slot < 0) {
    WARN("FlowControl rank %d: exhausted %d flow slots", fc->tpRank,
         NCCL_FC_MAX_FLOWS);
    return ncclInternalError;
  }

  struct ncclFlowEntry* flow = &fc->flows[slot];
  memset(flow, 0, sizeof(*flow));
  flow->route = route;
  flow->senderRank = senderRank;
  flow->channelId = channelId;
  flow->netDev = netDev;
  flow->opCount = opCount;
  flow->totalBytes = totalBytes;
  flow->arrivalOrder = fc->nextArrivalOrder++;

  if (fc->bdpBytes > 0 && totalBytes > 0 && totalBytes <= fc->bdpBytes) {
    flow->state = NCCL_FLOW_OFFLOAD;
    flow->authorizedRate = bandwidthForNetDev(fc, netDev);
    flow->bypass = true;
    notifyFlow(fc, flow, NCCL_FC_FLOW_BYPASS);
  } else if (fc->maxConcurrent == 0 ||
             activeOnNetDev(fc, netDev) < fc->maxConcurrent) {
    flow->state = NCCL_FLOW_ACTIVE;
    flow->authorizedRate = -1.0;
    flow->remainingQuota = fc->quotaPerRound;
    fc->numActive++;
    recalculateNetDev(fc, netDev);
  } else {
    flow->state = NCCL_FLOW_PENDING;
    flow->authorizedRate = 0.0;
    fc->numPending++;
    notifyFlow(fc, flow, NCCL_FC_RATE_UPDATE);
  }

  *authorizedRate = flow->authorizedRate;
  INFO(NCCL_NET,
       "FlowControl rank %d: add sender %d ch %d op %lu bytes=%ld state=%d rate=%.3f GiB/s",
       fc->tpRank, senderRank, channelId, opCount, (long)totalBytes,
       (int)flow->state,
       flow->authorizedRate / (1024.0 * 1024.0 * 1024.0));
  return ncclSuccess;
}

ncclResult_t ncclFlowControlReportProgress(
    struct ncclRecvFlowControl* fc, void* route, uint64_t opCount,
    ssize_t additionalBytes) {
  if (fc == nullptr || !fc->enabled || additionalBytes <= 0) {
    return ncclSuccess;
  }
  // Progress accounting only drives DRR rotation or early release. Avoid a
  // mutex and flow-table scan for every receive in the common configuration.
  if (fc->maxConcurrent == 0 && !fc->proactiveRelease) return ncclSuccess;
  std::lock_guard<std::mutex> lock(fc->mutex);

  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    struct ncclFlowEntry* flow = &fc->flows[i];
    if (!flowMatches(flow, route, opCount)) continue;

    flow->completedBytes += additionalBytes;
    if (flow->totalBytes > 0 &&
        flow->completedBytes >= flow->totalBytes) {
      removeFlowByIndex(fc, i, true);
      return ncclSuccess;
    }

    if (flow->state == NCCL_FLOW_ACTIVE && fc->proactiveRelease) {
      uint64_t now = monotonicNs();
      if (flow->lastProgressNs != 0 && now > flow->lastProgressNs) {
        double interval = (double)(now - flow->lastProgressNs) * 1e-9;
        double instantRate = (double)additionalBytes / interval;
        flow->estimatedRate =
            kEwmaOldWeight * flow->estimatedRate +
            (1.0 - kEwmaOldWeight) * instantRate;
      }
      flow->lastProgressNs = now;

      ssize_t remaining = flow->totalBytes - flow->completedBytes;
      double threshold = flow->estimatedRate * fc->baseRttSec;
      if (!flow->proactiveReleased && remaining > 0 &&
          (double)remaining < threshold) {
        proactiveRelease(fc, i);
        return ncclSuccess;
      }
    }

    if (flow->state == NCCL_FLOW_ACTIVE && fc->quotaPerRound > 0) {
      flow->remainingQuota -= additionalBytes;
      if (flow->remainingQuota <= 0 && fc->numPending > 0) {
        rotateActive(fc, i);
      }
    }
    return ncclSuccess;
  }
  return ncclSuccess;
}

ncclResult_t ncclFlowControlRemoveFlow(struct ncclRecvFlowControl* fc,
                                       void* route, uint64_t opCount) {
  if (fc == nullptr || !fc->enabled) return ncclSuccess;
  std::lock_guard<std::mutex> lock(fc->mutex);
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    if (flowMatches(&fc->flows[i], route, opCount)) {
      removeFlowByIndex(fc, i, true);
      return ncclSuccess;
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclFlowControlRemoveRoute(struct ncclRecvFlowControl* fc,
                                        void* route) {
  if (fc == nullptr || !fc->enabled || route == nullptr) return ncclSuccess;
  std::lock_guard<std::mutex> lock(fc->mutex);
  for (int i = 0; i < NCCL_FC_MAX_FLOWS; i++) {
    if (fc->flows[i].state != NCCL_FLOW_FREE &&
        fc->flows[i].route == route) {
      removeFlowByIndex(fc, i, false);
    }
  }
  return ncclSuccess;
}

ncclResult_t ncclFlowControlDestroy(struct ncclRecvFlowControl* fc) {
  if (fc == nullptr) return ncclSuccess;
  std::lock_guard<std::mutex> lock(fc->mutex);
  memset(fc->flows, 0, sizeof(fc->flows));
  fc->numActive = 0;
  fc->numPending = 0;
  fc->rateChangeCallback = nullptr;
  fc->rateChangeContext = nullptr;
  return ncclSuccess;
}
