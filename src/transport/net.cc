/*************************************************************************
 * Copyright (c) 2016-2022, NVIDIA CORPORATION. All rights reserved.
 * Modifications Copyright (c) 2019-2023 Advanced Micro Devices, Inc. All rights reserved.
 * Modifications Copyright (c) Microsoft Corporation. Licensed under the MIT License.
 *
 * See LICENSE.txt for license information
 ************************************************************************/

#include "comm.h"
#include "net.h"
#include "graph.h"
#include "proxy.h"
#include "collectives.h"
#include "gdrwrap.h"
#include "shm.h"
#include "p2p.h"
#include "profiler.h"
#include "transport.h"
#include "flowcontrol.h"
#include "rxcc_budget.h"
#include "rxcc_progress.h"
#include "rxcc_semantic.h"
#include <unordered_map>
#include "graph.h"
#include "graph/topo.h"
#if defined(ENABLE_NPKIT)
#include "npkit/npkit.h"
#endif
#include "msccl/msccl_lifecycle.h"
#include <errno.h>
#include <limits>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>

static_assert(sizeof(ncclNetHandle_t) <= CONNECT_SIZE, "NET Connect info is too large");
static_assert(sizeof(ncclNetHandle_t) + sizeof(union ncclSocketAddress) + sizeof(int) <= CONNECT_SIZE,
              "NET connect info is too small for the flow-control endpoint");

#define NCCL_NET_MAP_HOSTMEM 0
#define NCCL_NET_MAP_DEVMEM 1
#define NCCL_NET_MAP_SHARED_HOSTMEM 2
#define NCCL_NET_MAP_SHARED_DEVMEM 3
#define NCCL_NET_MAP_GDCMEM 4
#define NCCL_NET_MAP_MEMS 5

#define NCCL_NET_MAP_MASK_DEVMEM 0x40000000
#define NCCL_NET_MAP_MASK_SHARED 0x80000000
#define NCCL_NET_MAP_MASK_USED   0x20000000
#define NCCL_NET_MAP_MASK_OFFSET 0x1fffffff

#define NCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName) \
  ((mapStruct)->offsets.offsetName >> 30)

#define NCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) \
  (((mapStruct)->offsets.offsetName >> 29) == 0)

#define NCCL_NET_MAP_GET_POINTER(mapStruct, cpuOrGpu, offsetName) \
  (NCCL_NET_MAP_OFFSET_NULL(mapStruct, offsetName) ? NULL : \
   (mapStruct)->mems[NCCL_NET_MAP_OFFSET_BANK(mapStruct, offsetName)].cpuOrGpu##Ptr + ((mapStruct)->offsets.offsetName & NCCL_NET_MAP_MASK_OFFSET))

#define NCCL_NET_MAP_DEV_MEM(mapStruct, offsetName) \
  (((mapStruct)->offsets.offsetName & NCCL_NET_MAP_MASK_DEVMEM) != 0)

#define NCCL_NET_MAP_ADD_POINTER(mapStruct, shared, dev, memSize, offsetName) do { \
    int bank = NCCL_NET_MAP_MASK_USED + (dev)*NCCL_NET_MAP_MASK_DEVMEM + (shared)*NCCL_NET_MAP_MASK_SHARED; \
    if ((shared) == 0) { \
      if (dev) { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[NCCL_NET_MAP_DEVMEM].size; \
        (mapStruct)->mems[NCCL_NET_MAP_DEVMEM].size += memSize; \
      } else { \
        (mapStruct)->offsets.offsetName = bank + (mapStruct)->mems[NCCL_NET_MAP_HOSTMEM].size; \
        (mapStruct)->mems[NCCL_NET_MAP_HOSTMEM].size += memSize; \
      } \
    } else { \
      (mapStruct)->offsets.offsetName = bank; \
    } \
} while (0);

struct connectMapMem{
  char* gpuPtr;
  char* cpuPtr;
  int size;
  ncclIpcDesc ipcDesc;
  char shmPath[PATH_MAX];
  ncclShmHandle_t attachHandle;
  ncclShmHandle_t createHandle;
};

struct connectMap {
  int sameProcess;
  int shared;
  int cudaDev;
  // First 3 bits of offsets determine the mem bank. 001 is host mem, 011 is dev mem, 101 is shared host mem and 111 is shared dev mem.
  struct connectMapMem mems[NCCL_NET_MAP_MEMS];
  // Offsets. 3 MSBs indicate mem bank, 111 indicates NULL.
  struct {
    uint32_t sendMem;
    uint32_t recvMem;
    uint32_t buffs[NCCL_NUM_PROTOCOLS];
  } offsets;
};

#define NCCL_FC_SENDER_MAX_FLOWS 32
#define NCCL_FC_TX_QUEUE_DEPTH 8

struct ncclFcSenderFlow {
  uint64_t localOpCount;
  uint64_t feedbackOpCount;
  uint64_t localOrder;
  uint64_t feedbackOrder;
  double rate;
  double tokens;
  double burstSize;
  uint64_t lastRefillNs;
  bool inUse;
  bool hasLocalKey;
  bool hasFeedbackKey;
  bool hasRate;
  bool localDone;
  bool feedbackDone;
  bool bypass;
};

struct ncclFcSenderState {
  struct ncclSocket controlSock;
  bool hasControlSock;
  uint8_t rxBuffer[sizeof(struct ncclFcRateMsg)];
  size_t rxOffset;
  uint64_t nextLocalOrder;
  uint64_t nextFeedbackOrder;
  uint32_t pollCounter;
  struct ncclFcSenderFlow flows[NCCL_FC_SENDER_MAX_FLOWS];
};

struct ncclFcTxItem {
  struct ncclFcRateMsg msg;
  size_t offset;
};

struct ncclFcTxState {
  struct ncclFcTxItem items[NCCL_FC_TX_QUEUE_DEPTH];
  int head;
  int count;
};

struct sendNetResources {
  struct connectMap map;
  void* netSendComm;
  struct ncclSendMem* sendMem;
  struct ncclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int netDev;
  int useGdr;
  int useDmaBuf;
  int maxRecvs;
  uint64_t* gdcSync;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  char* buffers[NCCL_NUM_PROTOCOLS];
  int buffSizes[NCCL_NUM_PROTOCOLS];
  void* mhandles[NCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  ncclNetDeviceType netDeviceType;
  ncclNetDeviceHandle_t* netDeviceHandle;
  volatile uint32_t* curr_hdp_reg;  // Curr GPU in ring (for rdma transport use only)
  bool isP2p;
  bool fcEligible;
  struct ncclFcSenderState fcState;
};

struct recvNetResources {
  struct connectMap map;
  void* netListenComm;
  void* netRecvComm;
  struct ncclSendMem* sendMem;
  struct ncclRecvMem* recvMem;

  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int tpRemoteProxyRank;
  int netDev;
  int useGdr;
  int useDmaBuf;
  int needFlush;
  int maxRecvs;
  uint64_t* gdcSync;
  uint64_t* gdcFlush;
  void* gdrDesc;
  int shared;
  int channelId;
  int connIndex;
  char* buffers[NCCL_NUM_PROTOCOLS];
  int buffSizes[NCCL_NUM_PROTOCOLS];
  void* mhandles[NCCL_NUM_PROTOCOLS];
  uint64_t step;
  uint64_t llLastCleaning;
  int netDeviceVersion;
  ncclNetDeviceType netDeviceType;
  ncclNetDeviceHandle_t* netDeviceHandle;
  volatile uint32_t* curr_hdp_reg;  // Curr GPU in ring (for rdma transport use only)
  bool isP2p;
  bool fcEligible;
  struct ncclSocket fcListenSock;
  struct ncclSocket fcControlSock;
  bool hasFcListener;
  bool hasFcControlSock;
  struct ncclFcTxState fcTx;
};

/* Determine if two peers can communicate with NET */
static ncclResult_t canConnect(int* ret, struct ncclTopoSystem* topo, struct ncclTopoGraph* graph, struct ncclPeerInfo* info1, struct ncclPeerInfo* info2) {
  *ret = 1;
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#else
  if (info1->hostHash == info2->hostHash) {
    // If on the same host, check intra-node net is not disabled.
    NCCLCHECK(ncclTopoCheckNet(topo, info1->busId, info2->busId, ret));
  }
#endif
  return ncclSuccess;
}

NCCL_PARAM(NetSharedBuffers, "NET_SHARED_BUFFERS", -2);
NCCL_PARAM(NetSharedComms, "NET_SHARED_COMMS", 1);
NCCL_PARAM(RecvFcDebug, "RECV_FC_DEBUG", 0);
NCCL_PARAM(RecvFcCollectiveEnable, "RECV_FC_COLLECTIVE_ENABLE", 0);
NCCL_PARAM(RecvFcMinBytes, "RECV_FC_MIN_BYTES", 8 * 1024 * 1024);
NCCL_PARAM(RecvFcCollectiveMinBytes, "RECV_FC_COLLECTIVE_MIN_BYTES", -1);
NCCL_PARAM(RecvFcPollInterval, "RECV_FC_POLL_INTERVAL", 8);

#if defined(HIP_CONTIGUOUS_MEMORY)
RCCL_PARAM(NetContiguousMem, "NET_CONTIGUOUS_MEM", 0);
#endif

struct setupReq {
  int tpRank;
  int tpLocalRank;
  int tpRemoteRank;
  int shared;
  int netDev;
  int useGdr;
  int needFlush;
  int channelId;
  int connIndex;
  uint32_t* curr_hdp_reg;
  int isP2p;
  int fcEligible;
};

// Opt-in, gfx936-specific transport policy. Collective connector 0 has private
// buffers; generic Send/Recv (including AllToAll) uses connector 1 and retains
// the deployment's host-staged send fallback. No runtime environment mutation.
RCCL_PARAM(RxccCollectiveGdr, "RXCC_COLLECTIVE_GDR", 0);
RCCL_PARAM(RxccCollectiveGdrRing, "RXCC_COLLECTIVE_GDR_RING", 1);
static ncclResult_t rxccCollectiveGdr(struct ncclComm* comm, struct ncclTopoGraph* graph,
    struct ncclPeerInfo* info, int64_t netId, int connIndex, int shared,
    int proxyRank, int send, int* useGdr) {
  const int policy = rcclParamRxccCollectiveGdr(); // bit 0: send, bit 1: receive
  if (policy < 1 || policy > 3 || !(policy & (send ? 1 : 2)) ||
      !graph || shared || connIndex != 0 ||
      proxyRank != info->rank || comm->nNodes < 2) return ncclSuccess;
  if (graph->pattern==NCCL_TOPO_PATTERN_RING && !rcclParamRxccCollectiveGdrRing())
    return ncclSuccess;
  int g, n;
  NCCLCHECK(ncclTopoIdToIndex(comm->topo, GPU, info->busId, &g));
  NCCLCHECK(ncclTopoIdToIndex(comm->topo, NET, netId, &n));
  auto* gpu = comm->topo->nodes[GPU].nodes + g;
  auto* net = comm->topo->nodes[NET].nodes + n;
  if (!IsArchMatch(gpu->gpu.gcn, "gfx936") || !gpu->gpu.gdrSupport ||
      !net->net.gdrSupport || gpu->paths[NET][n].type > PATH_SYS ||
      gpu->paths[NET][n].type == PATH_PXN) return ncclSuccess;
  *useGdr = 1;
  INFO(NCCL_NET, "RXCC collective GDR rank=%d send=%d channel connector=%d distance=%d shared=%d",
       info->rank, send, connIndex, gpu->paths[NET][n].type, shared);
  return ncclSuccess;
}

// Forward declaration
static ncclResult_t sendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args);

/* Determine if we will use this transport for this peer and return connect
 * information for this peer */
static ncclResult_t sendSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo, struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* send, int channelId, int connIndex) {
  struct setupReq req = { 0 };
  int tpProxyRank;

  send->conn.shared = req.shared = (graph || mscclIsCaller()) ? 0 : ncclParamNetSharedBuffers() != -2 ? ncclParamNetSharedBuffers() : 1;
  req.channelId = channelId;
  req.connIndex = connIndex;
  req.isP2p = graph == NULL && !mscclIsCaller();
  req.fcEligible =
      req.isP2p || (graph != NULL && !mscclIsCaller() &&
                    ncclParamRecvFcCollectiveEnable());
  req.curr_hdp_reg = 0;
  req.netDev = -1;

  int proxyRank = myInfo->rank;
  int64_t netId;
  if (connIndex == NCCL_CONN_IDX_P2P_NET) NCCLCHECK(ncclTopoGetIntraNetDev(comm->topo, myInfo->rank, graph, channelId, 1, &netId, &req.netDev));
  if (req.netDev < 0) NCCLCHECK(ncclTopoGetNetDev(comm, myInfo->rank, graph, channelId, peerInfo->rank, &netId, &req.netDev, &proxyRank));
  NCCLCHECK(ncclTopoCheckGdr(comm->topo, myInfo->busId, netId, 1, &req.useGdr));
  NCCLCHECK(rxccCollectiveGdr(comm, graph, myInfo, netId, connIndex, req.shared, proxyRank, 1, &req.useGdr));
  send->conn.flags |= req.useGdr ? NCCL_DIRECT_NIC : 0;
  if (req.useGdr && !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx90a") && !IsArchMatch(comm->topo->nodes[GPU].nodes[0].gpu.gcn, "gfx94")) {
    CUDACHECK(hipDeviceGetAttribute((int*)&req.curr_hdp_reg, hipDeviceAttributeHdpMemFlushCntl, myInfo->cudaDev));
    send->conn.curr_hdp_reg = req.curr_hdp_reg;
  }

  tpProxyRank = comm->topParentRanks[proxyRank];
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 1, tpProxyRank, &send->proxyConn));
  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  NCCLCHECK(ncclProxyCallBlocking(comm, &send->proxyConn, ncclProxyMsgSetup, &req, sizeof(req), NULL, 0));

  if (proxyRank == myInfo->rank) {
    INFO(NCCL_INIT|NCCL_NET,"Channel %02d/%d : %d[%lx] -> %d[%lx] [send] via NET/%s/%d%s%s comm %p nRanks %02d", channelId, connIndex, myInfo->rank, myInfo->busId, peerInfo->rank, peerInfo->busId, comm->ncclNet->name, req.netDev,
        req.useGdr ? "/GDRDMA" : "", req.shared ? "/Shared" : "", comm, comm->nRanks);
  } else {
    INFO(NCCL_INIT|NCCL_NET,"Channel %02d/%d : %d[%lx] -> %d[%lx] [send] via NET/%s/%d(%d)%s%s comm %p nRanks %02d", channelId, connIndex, myInfo->rank, myInfo->busId, peerInfo->rank, peerInfo->busId, comm->ncclNet->name, req.netDev,
        proxyRank, req.useGdr ? "/GDRDMA" : "", req.shared ? "/Shared" : "", comm, comm->nRanks);
  }
  *((int*)connectInfo) = tpProxyRank;
  return ncclSuccess;
}

// GDRCOPY support: TAIL_ENABLE When enabled locates the RX proxy tail in CUDA memory
NCCL_PARAM(GdrCopySyncEnable, "GDRCOPY_SYNC_ENABLE", 1);
// GDRCOPY support: FLUSH_ENABLE When enabled uses a PCI-E read to flush GDRDMA buffers
NCCL_PARAM(GdrCopyFlushEnable, "GDRCOPY_FLUSH_ENABLE", 0);

/* Setup recv connector */
static ncclResult_t recvSetup(struct ncclComm* comm, struct ncclTopoGraph* graph, struct ncclPeerInfo* myInfo, struct ncclPeerInfo* peerInfo, struct ncclConnect* connectInfo, struct ncclConnector* recv, int channelId, int connIndex) {
  struct setupReq req = { 0 };

  recv->conn.shared = req.shared = (graph || mscclIsCaller()) ? 0 : ncclParamNetSharedBuffers() != -2 ? ncclParamNetSharedBuffers() : 1;
  req.channelId = channelId;
  req.connIndex = connIndex;
  req.isP2p = graph == NULL && !mscclIsCaller();
  req.fcEligible =
      req.isP2p || (graph != NULL && !mscclIsCaller() &&
                    ncclParamRecvFcCollectiveEnable());
  req.netDev = -1;

  // Use myInfo->rank as the receiver uses its own NIC
  int proxyRank = myInfo->rank, tpProxyRank;
  int64_t netId;
  if (connIndex == NCCL_CONN_IDX_P2P_NET) NCCLCHECK(ncclTopoGetIntraNetDev(comm->topo, myInfo->rank, graph, channelId, 0, &netId, &req.netDev));
  if (req.netDev < 0) NCCLCHECK(ncclTopoGetNetDev(comm, myInfo->rank, graph, channelId, myInfo->rank, &netId, &req.netDev, &proxyRank));
  NCCLCHECK(ncclTopoCheckGdr(comm->topo, myInfo->busId, netId, 0, &req.useGdr));
  NCCLCHECK(rxccCollectiveGdr(comm, graph, myInfo, netId, connIndex, req.shared, proxyRank, 0, &req.useGdr));

  // Determine whether we need to flush the GDR buffer on recv or not
  if (req.useGdr) {
    NCCLCHECK(ncclTopoNeedFlush(comm->topo, myInfo->busId, &req.needFlush));
    CUDACHECK(hipDeviceGetAttribute((int*)&req.curr_hdp_reg, hipDeviceAttributeHdpMemFlushCntl, myInfo->cudaDev));
    recv->conn.curr_hdp_reg = req.curr_hdp_reg;
  }

  // We don't support PXN on receive yet
  tpProxyRank = comm->topParentRanks[myInfo->rank];
  NCCLCHECK(ncclProxyConnect(comm, TRANSPORT_NET, 0, tpProxyRank, &recv->proxyConn));

  req.tpLocalRank = comm->topParentLocalRanks[comm->localRank];
  req.tpRank = comm->topParentRanks[myInfo->rank];
  req.tpRemoteRank = comm->topParentRanks[peerInfo->rank];
  char setupResponse[sizeof(ncclNetHandle_t) +
                     sizeof(union ncclSocketAddress) + sizeof(int)] = {};
  NCCLCHECK(ncclProxyCallBlocking(comm, &recv->proxyConn, ncclProxyMsgSetup,
                                  &req, sizeof(req), setupResponse,
                                  sizeof(setupResponse)));
  memcpy(connectInfo, setupResponse, sizeof(setupResponse));
  INFO(NCCL_INIT|NCCL_NET,"Channel %02d/%d : %d[%lx] -> %d[%lx] [receive] via NET/%s/%d%s%s comm %p nRanks %02d", channelId, connIndex, peerInfo->rank, peerInfo->busId, myInfo->rank, myInfo->busId, comm->ncclNet->name, req.netDev,
      req.useGdr ? "/GDRDMA" : "", req.shared ? "/Shared" : "", comm, comm->nRanks);
  return ncclSuccess;
}

static ncclResult_t netMapShm(struct connectMapMem* mem) {
  mem->cpuPtr = NULL;
  mem->gpuPtr = NULL;
  NCCLCHECK(ncclShmOpen(mem->shmPath, mem->size, (void**)&mem->cpuPtr, (void**)&mem->gpuPtr, -1, &mem->attachHandle));
  return ncclSuccess;
}
static ncclResult_t netCreateShm(struct connectMapMem* mem) {
  mem->shmPath[0] = '\0'; // Let ncclShmOpen create a tmp file
  NCCLCHECK(ncclShmOpen(mem->shmPath, mem->size, (void**)&mem->cpuPtr, NULL, 1, &mem->createHandle));
  return ncclSuccess;
}

static ncclResult_t netDumpMap(struct connectMap* map) {
  printf("Dump map same process %d shared %d\n", map->sameProcess, map->shared);
  struct connectMapMem *mem = map->mems+NCCL_NET_MAP_HOSTMEM;
  printf("Mem 0: Host mem %s (%x B) CPU %p GPU %p\n", mem->shmPath, mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems+NCCL_NET_MAP_DEVMEM;
  printf("Mem 1: Vid  mem (%x B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems+NCCL_NET_MAP_SHARED_HOSTMEM;
  printf("Mem 2: Shared Host mem %s (%x B) CPU %p GPU %p\n", mem->shmPath, mem->size, mem->cpuPtr, mem->gpuPtr);
  mem = map->mems+NCCL_NET_MAP_SHARED_DEVMEM;
  printf("Mem 3: Shared Vid mem (%x B) CPU %p GPU %p\n", mem->size, mem->cpuPtr, mem->gpuPtr);
  printf("SendMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n",
      map->offsets.sendMem & NCCL_NET_MAP_MASK_USED ? 1 : 0,
      NCCL_NET_MAP_OFFSET_BANK(map, sendMem), map->offsets.sendMem & NCCL_NET_MAP_MASK_OFFSET,
      NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem), NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem));
  printf("RecvMem -> Used %d Bank %d Offset %x, cpu %p gpu %p\n",
      map->offsets.recvMem & NCCL_NET_MAP_MASK_USED ? 1 : 0,
      NCCL_NET_MAP_OFFSET_BANK(map, recvMem), map->offsets.recvMem & NCCL_NET_MAP_MASK_OFFSET,
      NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem), NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem));
  for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
    printf("Proto %d -> Used %d Bank %d Offset %x, cpu %p, gpu %p\n", p,
        map->offsets.buffs[p] & NCCL_NET_MAP_MASK_USED ? 1 : 0,
        NCCL_NET_MAP_OFFSET_BANK(map, buffs[p]), map->offsets.buffs[p] & NCCL_NET_MAP_MASK_OFFSET,
        NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]), NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]));
  }
  printf("End of dump\n");
  return ncclSuccess;
}

struct netSendConnectArgs {
  ncclNetHandle_t handle;
  union ncclSocketAddress fcControlAddr;
  int hasFcControl;
};

struct netRecvConnectArgs {
  int proxyRank;
};

static ncclResult_t sendConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank, struct ncclConnector* send) {
  struct connectMap* map = (connectMap*) send->transportResources;

  void* opId;

  // map isn't allocated thus this op hasn't been submitted yet
  if (!map) {
    // Setup device pointers
    NCCLCHECK(ncclCalloc(&map, 1));
    send->transportResources = map;
    opId = send;
    INFO(NCCL_PROXY, "sendConnect ncclProxyCallAsync opId=%p", opId);
    netSendConnectArgs args = {0};
    memcpy(&args.handle, connectInfo, sizeof(ncclNetHandle_t));
    memcpy(&args.fcControlAddr,
           (uint8_t*)connectInfo + sizeof(ncclNetHandle_t),
           sizeof(args.fcControlAddr));
    memcpy(&args.hasFcControl,
           (uint8_t*)connectInfo + sizeof(ncclNetHandle_t) +
               sizeof(args.fcControlAddr),
           sizeof(args.hasFcControl));
    NCCLCHECK(ncclProxyCallAsync(comm, &send->proxyConn, ncclProxyMsgConnect, &args, sizeof(netSendConnectArgs), sizeof(struct connectMap), opId));
  } else {
    opId =  send;
  }

  ncclResult_t ret;
  ret = ncclPollProxyResponse(comm, &send->proxyConn, map, opId);
  if (ret != ncclSuccess) {
    if (ret != ncclInProgress) {
      free(map);
      send->transportResources = NULL;
    }
    return ret;
  }
  INFO(NCCL_PROXY, "sendConnect ncclPollProxyResponse opId=%p", opId);

  if (map->sameProcess && !ncclCuMemEnable()) {
    if (map->cudaDev != comm->cudaDev) {
      // Enable P2P access for Legacy IPC
      cudaError_t err = cudaDeviceEnablePeerAccess(map->cudaDev, 0);
      if (err == cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
      } else if (err != cudaSuccess) {
        WARN("failed to peer with device %d: %d %s", map->cudaDev, err, cudaGetErrorString(err));
        return ncclInternalError;
      }
    }
  } else if (!(map->sameProcess && map->cudaDev == comm->cudaDev)) {
    if (!map->sameProcess) NCCLCHECK(netMapShm(map->mems+NCCL_NET_MAP_HOSTMEM));
    if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
      map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr = NULL;
      NCCLCHECK(ncclP2pImportShareableBuffer(comm, send->proxyConn.tpRank,
                                             map->mems[NCCL_NET_MAP_DEVMEM].size,
                                             &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                             (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = NULL;
    }
    if (map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size) {
      void** sharedDevMemPtr = comm->proxyState->sharedDevMems + send->proxyConn.tpLocalRank;
      if (*sharedDevMemPtr == NULL) {
        map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = NULL;
        NCCLCHECK(ncclP2pImportShareableBuffer(comm, send->proxyConn.tpRank,
                                               map->mems[NCCL_NET_MAP_SHARED_DEVMEM].size,
                                               &map->mems[NCCL_NET_MAP_SHARED_DEVMEM].ipcDesc,
                                               sharedDevMemPtr));
      }
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].gpuPtr = (char*)(*sharedDevMemPtr);
      map->mems[NCCL_NET_MAP_SHARED_DEVMEM].cpuPtr = NULL;
    }
  }
  //NCCLCHECK(netDumpMap(map));

  struct ncclSendMem *sendMem = (struct ncclSendMem*) NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  void* gdcMem = map->mems[NCCL_NET_MAP_GDCMEM].gpuPtr;
  send->conn.head = gdcMem ? (uint64_t*)gdcMem : &sendMem->head;

  struct ncclRecvMem *recvMem = (struct ncclRecvMem*) NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  send->conn.tail = &recvMem->tail;
  send->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE]/NCCL_STEPS;
  send->conn.connFifo = recvMem->connFifo;
  struct ncclRecvMem *recvMemCpu = (struct ncclRecvMem*) NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  for (int i=0; i<NCCL_STEPS; i++) {
    recvMemCpu->connFifo[i].offset = -1;
    recvMemCpu->connFifo[i].mode = map->shared ? NCCL_MODE_OFFSET : NCCL_MODE_NORMAL;
  }

  for (int p=0; p<NCCL_NUM_PROTOCOLS; p++)
    send->conn.buffs[p] = NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (send->proxyConn.sameProcess) {
    if (send->proxyConn.connection->netDeviceHandle) {
      send->conn.netDeviceHandle = *send->proxyConn.connection->netDeviceHandle;

      for (int p=0; p<NCCL_NUM_PROTOCOLS; p++)
        send->conn.mhandles[p] = send->proxyConn.connection->mhandles[p];
    }

    if (send->proxyConn.connection->needsProxyProgress) {
      send->proxyConn.proxyProgress = sendProxyProgress;
    } else {
      send->proxyConn.proxyProgress = NULL;
    }
  } else {
    send->proxyConn.proxyProgress = sendProxyProgress;
  }

  return ncclSuccess;
}

// Forward declare
static ncclResult_t recvProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args);

/* Connect to this peer */
static ncclResult_t recvConnect(struct ncclComm* comm, struct ncclConnect* connectInfo, int nranks, int rank, struct ncclConnector* recv) {
  struct connectMap* map = (connectMap*) recv->transportResources;
  void* opId;
  if (!map) {
    NCCLCHECK(ncclCalloc(&map, 1));
    recv->transportResources = map;
    // Use recv connector as unique identifier
    opId = recv;
    INFO(NCCL_PROXY, "recvConnect ncclProxyCallAsync opId=%p &recv->proxyConn=%p connectInfo=%p",
       opId, &recv->proxyConn, connectInfo);
    netRecvConnectArgs args = {0};
    args.proxyRank = *((int*)connectInfo);
    NCCLCHECK(ncclProxyCallAsync(comm, &recv->proxyConn, ncclProxyMsgConnect, &args, sizeof(netRecvConnectArgs), sizeof(struct connectMap), opId));
  } else {
    opId = recv;
  }

  ncclResult_t ret;
  NCCLCHECK(ret = ncclPollProxyResponse(comm, &recv->proxyConn, map, opId));
  if (ret != ncclSuccess) {
    if (ret != ncclInProgress) {
      free(map);
      recv->transportResources = NULL;
    }
    return ret;
  }
  INFO(NCCL_PROXY, "recvConnect ncclPollProxyResponse opId=%p", opId);
  //NCCLCHECK(netDumpMap(map));

  struct ncclSendMem *sendMem = (struct ncclSendMem*) NCCL_NET_MAP_GET_POINTER(map, gpu, sendMem);
  recv->conn.head = &sendMem->head;

  struct ncclRecvMem *recvMem = (struct ncclRecvMem*) NCCL_NET_MAP_GET_POINTER(map, gpu, recvMem);
  void* gdcMem = map->mems[NCCL_NET_MAP_GDCMEM].gpuPtr;
  recv->conn.tail = gdcMem ? (uint64_t*)gdcMem : &recvMem->tail;
  recv->conn.stepSize = comm->buffSizes[NCCL_PROTO_SIMPLE]/NCCL_STEPS;
  recv->conn.connFifo = recvMem->connFifo;
  // Only fuse P2P buffers, continue to allocate dedicated buffers for ring/tree
  for (int i=0; i<NCCL_STEPS; i++) {
    recvMem->connFifo[i].mode = map->shared ? NCCL_MODE_OFFSET : NCCL_MODE_NORMAL;
  }

  for (int p=0; p<NCCL_NUM_PROTOCOLS; p++)
    recv->conn.buffs[p] = NCCL_NET_MAP_GET_POINTER(map, gpu, buffs[p]);

  if (recv->proxyConn.sameProcess) {
    if (recv->proxyConn.connection->netDeviceHandle) {
      recv->conn.netDeviceHandle = *recv->proxyConn.connection->netDeviceHandle;

      for (int p=0; p<NCCL_NUM_PROTOCOLS; p++)
        recv->conn.mhandles[p] = recv->proxyConn.connection->mhandles[p];
    }

    if (recv->proxyConn.connection->needsProxyProgress) {
      recv->proxyConn.proxyProgress = recvProxyProgress;
    } else {
      recv->proxyConn.proxyProgress = NULL;
    }
  } else {
    recv->proxyConn.proxyProgress = recvProxyProgress;
  }

  return ncclSuccess;
}

static ncclResult_t sendFree(struct ncclConnector* send) {
  struct connectMap* map = (struct connectMap*)(send->transportResources);
  if (map) {
    int cudaDev;
    CUDACHECK(cudaGetDevice(&cudaDev));
    if (map->sameProcess && map->cudaDev == cudaDev) {
      // Our own GPU, so it wasn't mapped in
      free(map);
      return ncclSuccess;
    }
    if (!map->sameProcess || ncclCuMemEnable()) {
      if (!map->sameProcess) NCCLCHECK(ncclShmClose(map->mems[NCCL_NET_MAP_HOSTMEM].attachHandle));
      if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
        if (ncclCuMemEnable()) {
          // cuMem API support
          NCCLCHECK(ncclP2pFreeShareableBuffer(&map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
          NCCLCHECK(ncclCuMemFree(map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));
        } else {
          // Legacy CUDA IPC support
          CUDACHECK(cudaIpcCloseMemHandle(map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));
        }
      }
    }
    free(map);
  }

  return ncclSuccess;
}

static ncclResult_t recvFree(struct ncclConnector* recv) {
  if (recv->transportResources) free(recv->transportResources);
  return ncclSuccess;
}

#define NCCL_SHARED_STEPS 16
static ncclResult_t sharedNetBuffersInit(struct ncclProxyState* proxyState, int cuda, int tpLocalRank, int type, int sameProcess,
    int nChannels, char** gpuPtr, char** cpuPtr, int* size, ncclIpcDesc *ipcDesc) {
  if (cuda == 0 && sameProcess == 0) {
      WARN("PXN should not use host buffers for data");
      return ncclInternalError;
  }
  struct ncclProxyProgressState* progressState = &proxyState->progressState;
  if (progressState->localPeers == NULL) {
    NCCLCHECK(ncclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
  }
  struct ncclProxyPeer** localPeers = progressState->localPeers;
  if (localPeers[tpLocalRank] == NULL) {
    NCCLCHECK(ncclCalloc(localPeers + tpLocalRank, 1));
  }
  struct ncclProxyPeer* peer = localPeers[tpLocalRank];
  struct ncclProxySharedP2p* state = type == 0 ? &peer->send : &peer->recv;
  state->refcount++;
  if (state->size == 0) {
    state->size = (int64_t)nChannels * NCCL_SHARED_STEPS * proxyState->p2pChunkSize;

  }

  if (size) *size = state->size;

  if (cuda && state->cudaBuff == NULL) {
    if (sameProcess == 0 || ncclCuMemEnable()) {
      NCCLCHECK(ncclP2pAllocateShareableBuffer(state->size, &state->ipcDesc, (void**)&state->cudaBuff));
    } else {
#if defined(HIP_UNCACHED_MEMORY)
#if defined(HIP_CONTIGUOUS_MEMORY)
      NCCLCHECK(ncclCudaCalloc(&state->cudaBuff, state->size, nullptr,
        cuda ? (rcclParamNetContiguousMem() ? hipDeviceMallocContiguous : hipDeviceMallocUncached) : hipDeviceMallocDefault));
#else
      NCCLCHECK(ncclCudaCalloc(&state->cudaBuff, state->size, nullptr,
        cuda ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#endif
#else
      NCCLCHECK(ncclCudaCalloc(&state->cudaBuff, state->size, nullptr,
        cuda ? hipDeviceMallocFinegrained : hipDeviceMallocDefault));
#endif
    }
  }
  if (!cuda && state->hostBuff == NULL) {
    NCCLCHECK(ncclCudaHostCalloc(&state->hostBuff, state->size));
  }
  if (cpuPtr) *cpuPtr = cuda ? state->cudaBuff : state->hostBuff;
  if (gpuPtr) *gpuPtr = sameProcess ? *cpuPtr : NULL;
  if (ipcDesc) memcpy(ipcDesc, &state->ipcDesc, sizeof(state->ipcDesc));
  return ncclSuccess;
}

static ncclResult_t sharedBuffersGet(struct ncclProxyState* proxyState, int channel, int slot, int* offset, int* size) {
  // Use different pools for different channels and also separate send/recv.
  int globalSlot = (channel*NCCL_SHARED_STEPS)+slot;
  *offset = proxyState->p2pChunkSize * globalSlot;
  if (size) *size = proxyState->p2pChunkSize;
  return ncclSuccess;
}

static ncclResult_t sharedNetBuffersDestroy(struct ncclProxyState* proxyState, int tpLocalRank, int type, struct ncclProxyConnection* connection) {
  if (proxyState->progressState.localPeers == NULL) NCCLCHECK(ncclInternalError);
  struct ncclProxyPeer* peer = proxyState->progressState.localPeers[tpLocalRank];
  if (peer == NULL) NCCLCHECK(ncclInternalError;)
  struct ncclProxySharedP2p* state = type == 0 ? &peer->send : &peer->recv;
  if (state->size == 0) NCCLCHECK(ncclInternalError);
  if (ncclAtomicRefCountDecrement(&state->refcount) == 0) {
    if (state->cudaBuff) {
      if (!connection->sameProcess || ncclCuMemEnable()) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&state->ipcDesc));
      }
      NCCLCHECK(ncclCudaFree(state->cudaBuff));
    }
    if (state->hostBuff) NCCLCHECK(ncclCudaHostFree(state->hostBuff));
  }

  if (peer->send.refcount || peer->recv.refcount) return ncclSuccess;

  free(peer);
  proxyState->progressState.localPeers[tpLocalRank] = NULL;
  for (int r = 0; r < proxyState->tpLocalnRanks; r++) {
    if (proxyState->progressState.localPeers[r]) return ncclSuccess;
  }
  // All peers are freed, free array
  free(proxyState->progressState.localPeers);
  proxyState->progressState.localPeers = NULL;
  return ncclSuccess;
}

static ncclResult_t proxySharedInit(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState, int nChannels) {
  static int is_wsl2 = -1;
  if (is_wsl2 == -1)
    is_wsl2 = (access("/dev/dxg", F_OK) == -1) ? 0 : 1;
  NCCLCHECK(sharedNetBuffersInit(proxyState, is_wsl2 == 0 ? 1 : 0, connection->tpLocalRank, 0, connection->sameProcess, nChannels, NULL, NULL, NULL, NULL));
  return ncclSuccess;
}

static ncclResult_t sendProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*) reqBuff;
  if (reqSize != sizeof(struct setupReq)) return ncclInternalError;

  struct sendNetResources* resources;
  NCCLCHECK(ncclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  resources->curr_hdp_reg = req->curr_hdp_reg;
  resources->isP2p = req->isP2p != 0;
  resources->fcEligible = req->fcEligible != 0;
  ncclNetProperties_t props;
  NCCLCHECK(proxyState->ncclNet->getProperties(req->netDev, &props));
  /* DMA-BUF support */
  resources->useDmaBuf = resources->useGdr && proxyState->dmaBufSupport && (props.ptrSupport & NCCL_PTR_DMABUF);
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;

  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;

  // We don't return any data
  if (respSize != 0) return ncclInternalError;
  *done = 1;
  return ncclSuccess;
}

static ncclResult_t recvProxySetup(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct setupReq* req = (struct setupReq*) reqBuff;
  if (reqSize != sizeof(struct setupReq)) return ncclInternalError;

  struct recvNetResources* resources;
  NCCLCHECK(ncclCalloc(&resources, 1));
  connection->transportResources = resources;

  resources->tpRank = req->tpRank;
  resources->tpLocalRank = req->tpLocalRank;
  resources->tpRemoteRank = req->tpRemoteRank;
  resources->netDev = req->netDev;
  resources->shared = connection->shared = req->shared;
  resources->useGdr = req->useGdr;
  resources->needFlush = req->needFlush;
  resources->channelId = req->channelId;
  resources->connIndex = req->connIndex;
  resources->curr_hdp_reg = req->curr_hdp_reg;
  resources->isP2p = req->isP2p != 0;
  resources->fcEligible = req->fcEligible != 0;
  ncclNetProperties_t props;
  NCCLCHECK(proxyState->ncclNet->getProperties(req->netDev, &props));
  /* DMA-BUF support */
  resources->useDmaBuf = resources->useGdr && proxyState->dmaBufSupport && (props.ptrSupport & NCCL_PTR_DMABUF);
  resources->maxRecvs = props.maxRecvs;
  resources->netDeviceVersion = props.netDeviceVersion;
  resources->netDeviceType = props.netDeviceType;

  if (proxyState->recvFlowControl && resources->fcEligible) {
    NCCLCHECK(ncclFlowControlRegisterNic(proxyState->recvFlowControl,
                                         req->netDev, props.speed));
  }

  const int expectedRespSize =
      sizeof(ncclNetHandle_t) + sizeof(union ncclSocketAddress) + sizeof(int);
  if (respSize != expectedRespSize) return ncclInternalError;
  NCCLCHECK(proxyState->ncclNet->listen(req->netDev, respBuff, &resources->netListenComm));

  union ncclSocketAddress controlAddr = {};
  int hasControl = 0;
  resources->fcListenSock.fd = -1;
  resources->fcListenSock.acceptFd = -1;
  if (proxyState->recvFlowControl && resources->fcEligible &&
      proxyState->listenSock != NULL) {
    union ncclSocketAddress bindAddr;
    ncclResult_t fcResult =
        ncclSocketGetAddr(proxyState->listenSock, &bindAddr);
    if (fcResult == ncclSuccess) {
      if (bindAddr.sa.sa_family == AF_INET) {
        bindAddr.sin.sin_port = htons(0);
      } else if (bindAddr.sa.sa_family == AF_INET6) {
        bindAddr.sin6.sin6_port = htons(0);
      } else {
        fcResult = ncclInternalError;
      }
    }
    if (fcResult == ncclSuccess) {
      fcResult = ncclSocketInit(&resources->fcListenSock, &bindAddr,
                                NCCL_SOCKET_MAGIC, ncclSocketTypeProxy,
                                proxyState->abortFlag, 0);
    }
    if (fcResult == ncclSuccess) {
      fcResult = ncclSocketListen(&resources->fcListenSock);
    }
    if (fcResult == ncclSuccess) {
      fcResult = ncclSocketGetAddr(&resources->fcListenSock, &controlAddr);
    }
    if (fcResult == ncclSuccess) {
      resources->hasFcListener = true;
      hasControl = 1;
    } else {
      ncclSocketClose(&resources->fcListenSock);
      WARN("FlowControl rank %d: unable to create feedback socket for ch %d",
           resources->tpRank, resources->channelId);
    }
  }

  memcpy((uint8_t*)respBuff + sizeof(ncclNetHandle_t), &controlAddr,
         sizeof(controlAddr));
  memcpy((uint8_t*)respBuff + sizeof(ncclNetHandle_t) + sizeof(controlAddr),
         &hasControl, sizeof(hasControl));
  *done = 1;

  return ncclSuccess;
}

// This function embeds plugin-specific rules given the current versions
static ncclResult_t ncclNetGetDeviceHandle(ncclNetDeviceType type, int version, bool isRecv, ncclNetDeviceHandle_t** handle) {
  bool needsDeviceHandle  = false;

  if (type == NCCL_NET_DEVICE_UNPACK) {
    if (version == NCCL_NET_DEVICE_UNPACK_VERSION && isRecv) {
      needsDeviceHandle  = true;
    }
  }

  // Don't re-alloc netDeviceHandles
  if (needsDeviceHandle && (*handle == NULL)) {
    NCCLCHECK(ncclCalloc(handle, 1));
    (*handle)->netDeviceType = type;
    (*handle)->netDeviceVersion = version;
  } else if (!needsDeviceHandle) {
    *handle = NULL;
  }

  return ncclSuccess;
}

static ncclResult_t sendProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  if (reqSize != sizeof(netSendConnectArgs)) return ncclInternalError;
  ncclResult_t ret = ncclSuccess;
  netSendConnectArgs* req = (netSendConnectArgs*) reqBuff;
  NCCLCHECK(ncclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, false /*isRecv*/, &resources->netDeviceHandle));
  if (resources->shared) {
    // Shared buffers
    struct ncclProxyProgressState* progressState = &proxyState->progressState;
    if (progressState->localPeers == NULL) {
      NCCLCHECK(ncclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
    }
    struct ncclProxyPeer** localPeers = progressState->localPeers;
    if (localPeers[resources->tpLocalRank] == NULL) {
      NCCLCHECK(ncclCalloc(localPeers + resources->tpLocalRank, 1));
    }
    connection->proxyAppendPtr = localPeers[resources->tpLocalRank]->send.proxyAppend + resources->channelId;

    if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
      // Connect or reuse connection for a netdev/remote rank.
      if (progressState->netComms[resources->netDev] == NULL) {
        NCCLCHECK(ncclCalloc(progressState->netComms + resources->netDev, proxyState->tpnRanks));
      }
      struct ncclSharedNetComms* comms = progressState->netComms[resources->netDev] + resources->tpRemoteRank;
      if (comms->sendComm[resources->channelId] == NULL) ret = proxyState->ncclNet->connect(resources->netDev, req->handle, comms->sendComm + resources->channelId, &resources->netDeviceHandle);
      resources->netSendComm = comms->sendComm[resources->channelId];
      if (comms->sendComm[resources->channelId]) comms->sendRefCount[resources->channelId]++;
    } else {
      ret = proxyState->ncclNet->connect(resources->netDev, req->handle, &resources->netSendComm, &resources->netDeviceHandle);
    }
  } else {
    // Connect to remote peer
    ret = proxyState->ncclNet->connect(resources->netDev, req->handle, &resources->netSendComm, &resources->netDeviceHandle);
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  NCCLCHECK(ret);
  if (resources->netSendComm == NULL) {
    *done = 0;
    return ncclInProgress;
  }
  *done = 1;

  if (req->hasFcControl && resources->fcEligible) {
    NCCLCHECK(ncclSocketInit(&resources->fcState.controlSock,
                             &req->fcControlAddr, NCCL_SOCKET_MAGIC,
                             ncclSocketTypeProxy, proxyState->abortFlag, 0));
    NCCLCHECK(ncclSocketConnect(&resources->fcState.controlSock));
    resources->fcState.hasControlSock = true;
    INFO(NCCL_NET,
         "FlowControl sender rank %d: connected feedback stream to rank %d ch %d",
         resources->tpRank, resources->tpRemoteRank, resources->channelId);
  }

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  map->shared = resources->shared;
  CUDACHECK(cudaGetDevice(&map->cudaDev));

  if (resources->shared == 0) { // Only allocate dedicated buffers for ring/tree, not for p2p
    for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
      NCCL_NET_MAP_ADD_POINTER(map, 0, p!= NCCL_PROTO_LL && resources->useGdr, proxyState->buffSizes[p], buffs[p]);
      resources->buffSizes[p] = proxyState->buffSizes[p];
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? NCCL_NET_MAP_SHARED_DEVMEM : NCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems+bank;
    NCCLCHECK(sharedNetBuffersInit(
          proxyState, resources->useGdr, resources->tpLocalRank, 0, map->sameProcess, proxyState->p2pnChannels,
          &mapMem->gpuPtr, &mapMem->cpuPtr, &mapMem->size, &mapMem->ipcDesc));
    resources->buffSizes[NCCL_PROTO_SIMPLE] = mapMem->size;

    if (proxyState->allocP2pNetLLBuffers) {
      NCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*p == NCCL_PROTO_LL*/, proxyState->buffSizes[NCCL_PROTO_LL], buffs[NCCL_PROTO_LL]);
      resources->buffSizes[NCCL_PROTO_LL] = proxyState->buffSizes[NCCL_PROTO_LL];
    }

    NCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr, mapMem->size, buffs[NCCL_PROTO_SIMPLE]);
  }

  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclSendMem), sendMem);
  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclRecvMem), recvMem);

  if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
    if (resources->shared == 0) {
      if (!map->sameProcess || ncclCuMemEnable()) {
        ALIGN_SIZE(map->mems[NCCL_NET_MAP_DEVMEM].size, CUDA_IPC_MIN);
        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));
      } else {
#if defined(HIP_UNCACHED_MEMORY)
#if defined(HIP_CONTIGUOUS_MEMORY)
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size, nullptr,
          resources->useGdr ? (rcclParamNetContiguousMem() ? hipDeviceMallocContiguous : hipDeviceMallocUncached) : hipDeviceMallocDefault));
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size, nullptr,
          resources->useGdr ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#endif
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size, nullptr,
          resources->useGdr ? hipDeviceMallocFinegrained : hipDeviceMallocDefault));
#endif
      }
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr;
    }
  }
  if (map->sameProcess) {
    NCCLCHECK(ncclCudaHostCalloc(&map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[NCCL_NET_MAP_HOSTMEM].size));
    map->mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr;
  } else {
    NCCLCHECK(netCreateShm(map->mems+NCCL_NET_MAP_HOSTMEM));
  }
  if (ncclGdrCopy && map->sameProcess && ncclParamGdrCopySyncEnable()) {
    uint64_t *cpuPtr, *gpuPtr;
    NCCLCHECK(ncclGdrCudaCalloc(&cpuPtr, &gpuPtr, 1, &resources->gdrDesc, nullptr));

    resources->gdcSync = cpuPtr;
    struct connectMapMem* gdcMem = map->mems+NCCL_NET_MAP_GDCMEM;
    gdcMem->cpuPtr = (char*)cpuPtr;
    gdcMem->gpuPtr = (char*)gpuPtr;
    gdcMem->size = sizeof(uint64_t); // sendMem->head
  }

  resources->sendMem = (struct ncclSendMem*) NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct ncclRecvMem*) NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);

  // Don't give credits yet in shared mode.
  (resources->gdcSync ? *resources->gdcSync : resources->sendMem->head) =
    (map->shared ? -NCCL_STEPS : 0);
  for (int i=0; i<NCCL_STEPS; i++) resources->recvMem->connFifo[i].size = -1;

  for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (resources->buffers[p]) {
#if CUDA_VERSION >= 11070
      /* DMA-BUF support */
      int type = NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
      if (type == NCCL_PTR_CUDA && resources->useDmaBuf) {
        int dmabuf_fd;
        CUCHECK(cuMemGetHandleForAddressRange((void *)&dmabuf_fd, (CUdeviceptr)resources->buffers[p], resources->buffSizes[p], CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
        NCCLCHECK(proxyState->ncclNet->regMrDmaBuf(resources->netSendComm, resources->buffers[p], resources->buffSizes[p], type, 0ULL, dmabuf_fd, &resources->mhandles[p]));
        (void)close(dmabuf_fd);
      } else // FALL-THROUGH to nv_peermem GDR path
#else
      /* DMA-BUF support */
      int type = NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
      if (type == NCCL_PTR_CUDA && proxyState->dmaBufSupport && pfn_hsa_amd_portable_export_dmabuf) {
        int dmabuf_fd;
        uint64_t offset;
        CUCHECK(hsa_amd_portable_export_dmabuf((const void*)resources->buffers[p], resources->buffSizes[p], &dmabuf_fd, &offset));
        NCCLCHECK(proxyState->ncclNet->regMrDmaBuf(resources->netSendComm, resources->buffers[p], resources->buffSizes[p], type, offset, dmabuf_fd, &resources->mhandles[p]));
        (void)close(dmabuf_fd);
        TRACE(NCCL_INIT|NCCL_NET, "hsa_amd_portable_export_dmabuf buffer %p size %d handle %x offset %ld",
          (const void*)resources->buffers[p], resources->buffSizes[p], dmabuf_fd, offset);
      } else // FALL-THROUGH to nv_peermem GDR path
#endif
      {
        NCCLCHECK(proxyState->ncclNet->regMr(resources->netSendComm, resources->buffers[p], resources->buffSizes[p], NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST, &resources->mhandles[p]));
      }

      // Copy the mhandle dptr, if implemented
      if (resources->netDeviceHandle && proxyState->ncclNet->getDeviceMr)
        NCCLCHECK(proxyState->ncclNet->getDeviceMr(resources->netSendComm, resources->mhandles[p], &connection->mhandles[p]));
    }
  }

  //NCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return ncclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return ncclSuccess;
}

static ncclResult_t recvProxyConnect(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState, void* reqBuff, int reqSize, void* respBuff, int respSize, int* done) {
  if (reqSize != sizeof(netRecvConnectArgs)) return ncclInternalError;
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  netRecvConnectArgs* req = (netRecvConnectArgs*) reqBuff;
  resources->tpRemoteProxyRank = req->proxyRank;
  ncclResult_t ret = ncclSuccess;

  NCCLCHECK(ncclNetGetDeviceHandle(resources->netDeviceType, resources->netDeviceVersion, true /*isRecv*/, &resources->netDeviceHandle));
  // Finish connection establishment from remote peer
  if (resources->shared) {
    // Shared buffers
    struct ncclProxyProgressState* progressState = &proxyState->progressState;
    if (progressState->localPeers == NULL) {
      NCCLCHECK(ncclCalloc(&progressState->localPeers, proxyState->tpLocalnRanks));
    }
    struct ncclProxyPeer** localPeers = progressState->localPeers;
    if (localPeers[resources->tpLocalRank] == NULL) {
      NCCLCHECK(ncclCalloc(localPeers + resources->tpLocalRank, 1));
    }
    connection->proxyAppendPtr = localPeers[resources->tpLocalRank]->recv.proxyAppend + resources->channelId;

    if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
      // Connect or reuse connection for a netdev/remote rank.
      if (progressState->netComms[resources->netDev] == NULL) {
        NCCLCHECK(ncclCalloc(progressState->netComms + resources->netDev, proxyState->tpnRanks));
      }
      struct ncclSharedNetComms* comms = progressState->netComms[resources->netDev] + resources->tpRemoteProxyRank;
      if (comms->recvComm[resources->channelId] == NULL) ret = proxyState->ncclNet->accept(resources->netListenComm, comms->recvComm+resources->channelId, &resources->netDeviceHandle);
      resources->netRecvComm = comms->recvComm[resources->channelId];
      if (comms->recvComm[resources->channelId]) comms->recvRefCount[resources->channelId]++;
    } else {
      ret = proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
    }
  } else {
    // Connect to remote peer
    ret = proxyState->ncclNet->accept(resources->netListenComm, &resources->netRecvComm, &resources->netDeviceHandle);
    connection->proxyAppendPtr = &connection->proxyAppend;
  }

  NCCLCHECK(ret);
  if (resources->netRecvComm == NULL) {
    *done = 0;
    return ncclInProgress;
  }
  *done = 1;

  if (resources->netDeviceHandle) {
    connection->netDeviceHandle = resources->netDeviceHandle;
    connection->needsProxyProgress = connection->netDeviceHandle->needsProxyProgress;
  } else {
    connection->needsProxyProgress = 1;
  }

  NCCLCHECK(proxyState->ncclNet->closeListen(resources->netListenComm));

  if (resources->hasFcListener) {
    NCCLCHECK(ncclSocketInit(&resources->fcControlSock));
    NCCLCHECK(ncclSocketAccept(&resources->fcControlSock,
                               &resources->fcListenSock));
    resources->hasFcControlSock = true;
    NCCLCHECK(ncclSocketClose(&resources->fcListenSock));
    resources->hasFcListener = false;
    INFO(NCCL_NET,
         "FlowControl receiver rank %d: accepted feedback stream from rank %d ch %d",
         resources->tpRank, resources->tpRemoteRank, resources->channelId);
  }

  // Create structures
  struct connectMap* map = &resources->map;
  map->sameProcess = connection->sameProcess;
  if (map->sameProcess == 0) return ncclInternalError; // We don't support remote proxy for recv
  map->shared = resources->shared;

  if (resources->shared == 0) { // Only allocate dedicated buffers for ring/tree, not for p2p
    for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
      NCCL_NET_MAP_ADD_POINTER(map, 0, resources->useGdr, proxyState->buffSizes[p], buffs[p]);
      resources->buffSizes[p] = proxyState->buffSizes[p];
    }
  } else {
    // Get shared buffers
    int bank = resources->useGdr ? NCCL_NET_MAP_SHARED_DEVMEM : NCCL_NET_MAP_SHARED_HOSTMEM;
    struct connectMapMem* mapMem = map->mems+bank;
    NCCLCHECK(sharedNetBuffersInit(
          proxyState, resources->useGdr, resources->tpLocalRank, 1, 1, proxyState->p2pnChannels,
          &mapMem->gpuPtr, &mapMem->cpuPtr, &mapMem->size, NULL));
    resources->buffSizes[NCCL_PROTO_SIMPLE] = mapMem->size;
    NCCL_NET_MAP_ADD_POINTER(map, 1, resources->useGdr, mapMem->size, buffs[NCCL_PROTO_SIMPLE]);
  }

  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclSendMem), sendMem);
  NCCL_NET_MAP_ADD_POINTER(map, 0, 0, sizeof(struct ncclRecvMem), recvMem);

  if (proxyState->allocP2pNetLLBuffers) {
    NCCL_NET_MAP_ADD_POINTER(map, 0, 0 /*resources->useGdr*/, proxyState->buffSizes[NCCL_PROTO_LL], buffs[NCCL_PROTO_LL]);
    resources->buffSizes[NCCL_PROTO_LL] = proxyState->buffSizes[NCCL_PROTO_LL];
  }

  if (map->mems[NCCL_NET_MAP_DEVMEM].size) {
    if (resources->shared == 0) {
      if (ncclCuMemEnable()) {
        NCCLCHECK(ncclP2pAllocateShareableBuffer(map->mems[NCCL_NET_MAP_DEVMEM].size, &map->mems[NCCL_NET_MAP_DEVMEM].ipcDesc,
                                                 (void**)&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr));
      } else {
#if defined(HIP_UNCACHED_MEMORY)
#if defined(HIP_CONTIGUOUS_MEMORY)
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size, nullptr,
          resources->useGdr ? (rcclParamNetContiguousMem() ? hipDeviceMallocContiguous : hipDeviceMallocUncached) : hipDeviceMallocDefault));
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size, nullptr,
          resources->useGdr ? hipDeviceMallocUncached : hipDeviceMallocDefault));
#endif
#else
        NCCLCHECK(ncclCudaCalloc(&map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr, map->mems[NCCL_NET_MAP_DEVMEM].size, nullptr,
          resources->useGdr ? hipDeviceMallocFinegrained : hipDeviceMallocDefault));
#endif
      }
      map->mems[NCCL_NET_MAP_DEVMEM].cpuPtr = map->mems[NCCL_NET_MAP_DEVMEM].gpuPtr;
    }
  }
  NCCLCHECK(ncclCudaHostCalloc(&map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr, map->mems[NCCL_NET_MAP_HOSTMEM].size));
  map->mems[NCCL_NET_MAP_HOSTMEM].gpuPtr = map->mems[NCCL_NET_MAP_HOSTMEM].cpuPtr;
  if (ncclGdrCopy && map->sameProcess) {
    uint64_t *cpuPtr, *gpuPtr;
    NCCLCHECK(ncclGdrCudaCalloc(&cpuPtr, &gpuPtr, 2, &resources->gdrDesc, nullptr));

    if (ncclParamGdrCopySyncEnable()) {
      resources->gdcSync = cpuPtr;
      struct connectMapMem* gdcMem = map->mems+NCCL_NET_MAP_GDCMEM;
      gdcMem->cpuPtr = (char*)cpuPtr;
      gdcMem->gpuPtr = (char*)gpuPtr;
      gdcMem->size = sizeof(uint64_t);
    }
    if (ncclParamGdrCopyFlushEnable()) resources->gdcFlush = cpuPtr + 1;
  }

  resources->sendMem = (struct ncclSendMem*) NCCL_NET_MAP_GET_POINTER(map, cpu, sendMem);
  resources->recvMem = (struct ncclRecvMem*) NCCL_NET_MAP_GET_POINTER(map, cpu, recvMem);
  for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
    resources->buffers[p] = NCCL_NET_MAP_GET_POINTER(map, cpu, buffs[p]);
    if (resources->buffers[p]) {
#if CUDA_VERSION >= 11070
      /* DMA-BUF support */
      int type = NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
      if (type == NCCL_PTR_CUDA && resources->useDmaBuf) {
        int dmabuf_fd;
        CUCHECK(cuMemGetHandleForAddressRange((void *)&dmabuf_fd, (CUdeviceptr)resources->buffers[p], resources->buffSizes[p], CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0));
        NCCLCHECK(proxyState->ncclNet->regMrDmaBuf(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p], type, 0ULL, dmabuf_fd, &resources->mhandles[p]));
        (void)close(dmabuf_fd);
      } else // FALL-THROUGH to nv_peermem GDR path
#else
      /* DMA-BUF support */
      int type = NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST;
      if (type == NCCL_PTR_CUDA && proxyState->dmaBufSupport && pfn_hsa_amd_portable_export_dmabuf) {
        int dmabuf_fd;
        uint64_t offset;
        CUCHECK(hsa_amd_portable_export_dmabuf((const void*)resources->buffers[p], resources->buffSizes[p], &dmabuf_fd, &offset));
        NCCLCHECK(proxyState->ncclNet->regMrDmaBuf(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p], type, offset, dmabuf_fd, &resources->mhandles[p]));
        (void)close(dmabuf_fd);
        TRACE(NCCL_INIT|NCCL_NET, "hsa_amd_portable_export_dmabuf buffer %p size %d handle %x offset %ld",
          (const void*)resources->buffers[p], resources->buffSizes[p], dmabuf_fd, offset);
      } else // FALL-THROUGH to nv_peermem GDR path
#endif
      {
        NCCLCHECK(proxyState->ncclNet->regMr(resources->netRecvComm, resources->buffers[p], resources->buffSizes[p], NCCL_NET_MAP_DEV_MEM(map, buffs[p]) ? NCCL_PTR_CUDA : NCCL_PTR_HOST, &resources->mhandles[p]));
      }

      // Copy the mhandle dptr
      if (resources->netDeviceType != NCCL_NET_DEVICE_HOST && proxyState->ncclNet->getDeviceMr)
        NCCLCHECK(proxyState->ncclNet->getDeviceMr(resources->netRecvComm, resources->mhandles[p], &connection->mhandles[p]));
    }
  }

  //NCCLCHECK(netDumpMap(map));
  if (respSize != sizeof(struct connectMap)) return ncclInternalError;
  memcpy(respBuff, map, sizeof(struct connectMap));
  return ncclSuccess;
}

static ncclResult_t sendProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  struct sendNetResources* resources = (struct sendNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) { // NVB Preconnect
    NCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 0, connection));
    return ncclSuccess;
  }

  if (connection->state == connConnected) {
    for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
      if (resources->buffers[p]) {
        NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    if (resources->map.sameProcess) {
      NCCLCHECK(ncclCudaHostFree(mems[NCCL_NET_MAP_HOSTMEM].cpuPtr));
    } else {
      NCCLCHECK(ncclShmClose(mems[NCCL_NET_MAP_HOSTMEM].createHandle));
    }
    NCCLCHECK(ncclCudaFree(mems[NCCL_NET_MAP_DEVMEM].cpuPtr));
    if (!resources->map.sameProcess || ncclCuMemEnable()) {
      // cuMem API support
      if (mems[NCCL_NET_MAP_DEVMEM].size) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (mems[NCCL_NET_MAP_GDCMEM].cpuPtr) NCCLCHECK(ncclGdrCudaFree(resources->gdrDesc));
    if (resources->shared) {
      NCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->tpLocalRank, 0, connection));
      if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
        struct ncclSharedNetComms* comms = proxyState->progressState.netComms[resources->netDev]+resources->tpRemoteRank;
        comms->sendRefCount[resources->channelId]--;
        if (comms->sendRefCount[resources->channelId] == 0) NCCLCHECK(proxyState->ncclNet->closeSend(comms->sendComm[resources->channelId]));
      } else {
        NCCLCHECK(proxyState->ncclNet->closeSend(resources->netSendComm));
      }
    } else {
      NCCLCHECK(proxyState->ncclNet->closeSend(resources->netSendComm));
    }
  }

  if (resources && resources->fcState.hasControlSock) {
    NCCLCHECK(ncclSocketClose(&resources->fcState.controlSock));
    resources->fcState.hasControlSock = false;
  }
  if (resources) free(resources);
  return ncclSuccess;
}

static ncclResult_t recvProxyFree(struct ncclProxyConnection* connection, struct ncclProxyState* proxyState) {
  struct recvNetResources* resources = (struct recvNetResources*)(connection->transportResources);
  if (connection->state == connSharedInitialized) { // NVB Preconnect
    NCCLCHECK(sharedNetBuffersDestroy(proxyState, connection->tpLocalRank, 1, connection));
    return ncclSuccess;
  }

  if (connection->state == connConnected) {
    for (int p=0; p<NCCL_NUM_PROTOCOLS; p++) {
      if (resources->buffers[p]) {
        NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, resources->mhandles[p]));
      }
    }
    struct connectMapMem* mems = resources->map.mems;
    NCCLCHECK(ncclCudaHostFree(mems[NCCL_NET_MAP_HOSTMEM].cpuPtr));
    NCCLCHECK(ncclCudaFree(mems[NCCL_NET_MAP_DEVMEM].cpuPtr));
    if (!resources->map.sameProcess || ncclCuMemEnable()) {
      // cuMem API support
      if (mems[NCCL_NET_MAP_DEVMEM].size) {
        NCCLCHECK(ncclP2pFreeShareableBuffer(&mems[NCCL_NET_MAP_DEVMEM].ipcDesc));
      }
    }
    if (mems[NCCL_NET_MAP_GDCMEM].cpuPtr) NCCLCHECK(ncclGdrCudaFree(resources->gdrDesc));
    if (resources->shared) {
      NCCLCHECK(sharedNetBuffersDestroy(proxyState, resources->tpLocalRank, 1, connection));
      if (resources->maxRecvs > 1 && ncclParamNetSharedComms()) {
        struct ncclSharedNetComms* comms = proxyState->progressState.netComms[resources->netDev] + resources->tpRemoteProxyRank;
        comms->recvRefCount[resources->channelId]--;
        if (comms->recvRefCount[resources->channelId] == 0) NCCLCHECK(proxyState->ncclNet->closeRecv(comms->recvComm[resources->channelId]));
      } else {
        NCCLCHECK(proxyState->ncclNet->closeRecv(resources->netRecvComm));
      }
    } else {
      NCCLCHECK(proxyState->ncclNet->closeRecv(resources->netRecvComm));
    }
  }

  if (resources && proxyState->recvFlowControl) {
    NCCLCHECK(ncclFlowControlRemoveRoute(proxyState->recvFlowControl,
                                         resources));
  }
  if (resources && resources->hasFcControlSock) {
    NCCLCHECK(ncclSocketClose(&resources->fcControlSock));
    resources->hasFcControlSock = false;
  }
  if (resources && resources->hasFcListener) {
    NCCLCHECK(ncclSocketClose(&resources->fcListenSock));
    resources->hasFcListener = false;
  }
  if (resources) free(resources);
  return ncclSuccess;
}

static_assert(NCCL_STEPS <= NCCL_NET_MAX_REQUESTS, "Not enough net requests to cover for steps");
#define MAX_NET_SIZE (1024*1024*1024L) // Rather than send INT_MAX which is 2G-1, send a power of two.

static inline uint64_t fcNowNs() {
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (uint64_t)now.tv_sec * 1000000000ull + (uint64_t)now.tv_nsec;
}

static ssize_t fcFlowBytes(const struct ncclProxySubArgs* sub) {
  if (sub->flowBytes > 0) return sub->flowBytes;
  if (sub->nbytes <= 0 || sub->nsteps <= 0) return 0;

  // For non-registered operations nbytes is the maximum bytes per step, not
  // the total transfer size. The final step may be shorter, so this is a
  // conservative upper bound; explicit completion removes any remainder.
  const ssize_t maxValue = std::numeric_limits<ssize_t>::max();
  if (sub->nbytes > maxValue / sub->nsteps) return maxValue;
  return sub->nbytes * sub->nsteps;
}

static bool fcPatternEligible(const struct ncclProxyArgs* args) {
  if (args->pattern == ncclPatternSend ||
      args->pattern == ncclPatternRecv) {
    return true;
  }
  if (!ncclParamRecvFcCollectiveEnable() ||
      args->coll != ncclFuncAllReduce) {
    return false;
  }
  return args->pattern == ncclPatternRing ||
         args->pattern == ncclPatternRingTwice;
}

static bool fcShouldTrack(const struct ncclProxyArgs* args,
                          const struct ncclProxySubArgs* sub,
                          bool fcEligible) {
  if (!fcEligible || sub->nbytes <= 0 || !fcPatternEligible(args)) {
    return false;
  }

  int64_t minBytes = ncclParamRecvFcMinBytes();
  int64_t collectiveMinBytes = ncclParamRecvFcCollectiveMinBytes();
  if (args->coll == ncclFuncAllReduce && collectiveMinBytes >= 0) {
    minBytes = collectiveMinBytes;
  }
  return minBytes <= 0 || fcFlowBytes(sub) >= minBytes;
}

static struct ncclFcSenderFlow* fcFindSenderFlow(
    struct ncclFcSenderState* state, uint64_t opCount) {
  for (int i = 0; i < NCCL_FC_SENDER_MAX_FLOWS; i++) {
    if (state->flows[i].inUse && state->flows[i].hasLocalKey &&
        state->flows[i].localOpCount == opCount) {
      return &state->flows[i];
    }
  }
  return nullptr;
}

static struct ncclFcSenderFlow* fcFindFeedbackFlow(
    struct ncclFcSenderState* state, uint64_t opCount) {
  for (int i = 0; i < NCCL_FC_SENDER_MAX_FLOWS; i++) {
    if (state->flows[i].inUse && state->flows[i].hasFeedbackKey &&
        state->flows[i].feedbackOpCount == opCount) {
      return &state->flows[i];
    }
  }
  return nullptr;
}

static void fcMaybeReleaseSenderFlow(struct ncclFcSenderFlow* flow) {
  if (flow->localDone && flow->feedbackDone) *flow = {};
}

static ncclResult_t fcSenderBeginFlow(struct ncclFcSenderState* state,
                                      uint64_t opCount) {
  if (!state->hasControlSock || fcFindSenderFlow(state, opCount) != nullptr) {
    return ncclSuccess;
  }

  // A receiver can publish its first rate before the matching local proxy op
  // reaches Ready. Attach the oldest buffered feedback entry in FIFO order.
  struct ncclFcSenderFlow* oldest = nullptr;
  for (int i = 0; i < NCCL_FC_SENDER_MAX_FLOWS; i++) {
    struct ncclFcSenderFlow* candidate = &state->flows[i];
    if (candidate->inUse && !candidate->hasLocalKey &&
        (oldest == nullptr ||
         candidate->feedbackOrder < oldest->feedbackOrder)) {
      oldest = candidate;
    }
  }
  if (oldest != nullptr) {
    oldest->localOpCount = opCount;
    oldest->localOrder = state->nextLocalOrder++;
    oldest->hasLocalKey = true;
    if (ncclParamRecvFcDebug()) {
      INFO(NCCL_NET,
           "FlowControl sender: begin local op %lu -> buffered feedback op %lu",
           opCount, oldest->feedbackOpCount);
    }
    return ncclSuccess;
  }

  for (int i = 0; i < NCCL_FC_SENDER_MAX_FLOWS; i++) {
    if (!state->flows[i].inUse) {
      state->flows[i] = {};
      state->flows[i].inUse = true;
      state->flows[i].localOpCount = opCount;
      state->flows[i].localOrder = state->nextLocalOrder++;
      state->flows[i].hasLocalKey = true;
      // Start fail-open. The receiver can replace this optimistic bypass with
      // a paced rate as soon as it observes competing senders.
      state->flows[i].hasRate = true;
      state->flows[i].bypass = true;
      if (ncclParamRecvFcDebug()) {
        INFO(NCCL_NET, "FlowControl sender: begin local op %lu", opCount);
      }
      return ncclSuccess;
    }
  }
  WARN("FlowControl sender: exhausted flow table for op %lu", opCount);
  return ncclInternalError;
}

static void fcApplyRateMessage(struct ncclFcSenderState* state,
                               const struct ncclFcRateMsg* msg) {
  struct ncclFcSenderFlow* flow =
      fcFindFeedbackFlow(state, msg->opCount);
  if (msg->type == NCCL_FC_FLOW_REMOVE) {
    if (flow) {
      flow->feedbackDone = true;
      if (ncclParamRecvFcDebug()) {
        INFO(NCCL_NET,
             "FlowControl sender: remove feedback op %lu -> local op %lu done=%d",
             msg->opCount, flow->localOpCount, (int)flow->localDone);
      }
      fcMaybeReleaseSenderFlow(flow);
    }
    return;
  }
  if (msg->type != NCCL_FC_RATE_UPDATE &&
      msg->type != NCCL_FC_FLOW_BYPASS) {
    return;
  }

  if (flow == nullptr) {
    // Proxy opCounts are local bookkeeping values and are not guaranteed to
    // match across ranks. The control stream is per connection, so bind the
    // first unpaired local flow to the receiver's key in stream order.
    struct ncclFcSenderFlow* oldest = nullptr;
    for (int i = 0; i < NCCL_FC_SENDER_MAX_FLOWS; i++) {
      struct ncclFcSenderFlow* candidate = &state->flows[i];
      if (candidate->inUse && candidate->hasLocalKey &&
          !candidate->hasFeedbackKey &&
          (oldest == nullptr ||
           candidate->localOrder < oldest->localOrder)) {
        oldest = candidate;
      }
    }
    if (oldest != nullptr) {
      oldest->feedbackOpCount = msg->opCount;
      oldest->feedbackOrder = state->nextFeedbackOrder++;
      oldest->hasFeedbackKey = true;
      flow = oldest;
    }
  }
  if (flow == nullptr) {
    for (int i = 0; i < NCCL_FC_SENDER_MAX_FLOWS; i++) {
      if (!state->flows[i].inUse) {
        state->flows[i] = {};
        state->flows[i].inUse = true;
        state->flows[i].feedbackOpCount = msg->opCount;
        state->flows[i].feedbackOrder = state->nextFeedbackOrder++;
        state->flows[i].hasFeedbackKey = true;
        flow = &state->flows[i];
        break;
      }
    }
  }
  if (flow == nullptr) {
    WARN("FlowControl sender: unable to store rate update for op %lu",
         msg->opCount);
    return;
  }

  // A paused flow must not accumulate credits at the rate it receives when
  // it is resumed. Anchor refill time at every rate transition; otherwise a
  // DRR flow earns a fresh burst during each pending interval and can exceed
  // the receiver's aggregate budget by almost one burst per round.
  if (flow->burstSize > 0.0) flow->lastRefillNs = fcNowNs();
  flow->rate = msg->authorizedRate;
  flow->hasRate = true;
  flow->bypass = msg->type == NCCL_FC_FLOW_BYPASS;
  if (ncclParamRecvFcDebug()) {
    INFO(NCCL_NET,
         "FlowControl sender: feedback op %lu -> local op %lu rate %.3f GiB/s localDone=%d",
         msg->opCount, flow->localOpCount,
         msg->authorizedRate / (1024.0 * 1024.0 * 1024.0),
         (int)flow->localDone);
  }
  TRACE(NCCL_NET,
        "FlowControl sender: ch %d op %lu update %.3f GiB/s",
        msg->channelId, msg->opCount,
        msg->authorizedRate / (1024.0 * 1024.0 * 1024.0));
}

// Incrementally assembles fixed-size messages, so partial TCP reads never
// desynchronize the feedback stream.
static void fcPollRateUpdates(struct ncclFcSenderState* state) {
  if (!state->hasControlSock) return;
  int64_t pollInterval = ncclParamRecvFcPollInterval();
  // Rate changes are much less frequent than proxy progress calls. Polling
  // every paced pass turns the TCP control socket into a hot-path syscall and
  // hurts FCT even when the cached authorization remains valid.
  if (pollInterval > 1 && ++state->pollCounter < (uint32_t)pollInterval) {
    return;
  }
  state->pollCounter = 0;
  int fd = -1;
  if (ncclSocketGetFd(&state->controlSock, &fd) != ncclSuccess || fd < 0) {
    state->hasControlSock = false;
    return;
  }

  while (state->hasControlSock) {
    size_t remaining = sizeof(struct ncclFcRateMsg) - state->rxOffset;
    ssize_t received =
        recv(fd, state->rxBuffer + state->rxOffset, remaining, MSG_DONTWAIT);
    if (received > 0) {
      state->rxOffset += (size_t)received;
      if (state->rxOffset != sizeof(struct ncclFcRateMsg)) continue;

      struct ncclFcRateMsg msg;
      memcpy(&msg, state->rxBuffer, sizeof(msg));
      state->rxOffset = 0;
      if (msg.magic != NCCL_FC_RATE_MSG_MAGIC ||
          msg.version != NCCL_FC_RATE_MSG_VERSION) {
        WARN("FlowControl sender: invalid feedback message");
        continue;
      }
      fcApplyRateMessage(state, &msg);
      continue;
    }
    if (received == 0) {
      WARN("FlowControl sender: feedback stream closed; failing open");
      ncclSocketClose(&state->controlSock);
      state->hasControlSock = false;
      return;
    }
    if (errno == EINTR) continue;
    if (errno == EAGAIN || errno == EWOULDBLOCK) return;
    WARN("FlowControl sender: feedback recv failed: %s; failing open",
         strerror(errno));
    ncclSocketClose(&state->controlSock);
    state->hasControlSock = false;
    return;
  }
}

static bool fcSenderCanSend(struct ncclFcSenderState* state, uint64_t opCount,
                            int bytes, int stepSize) {
  if (!state->hasControlSock) return true;
  struct ncclFcSenderFlow* flow = fcFindSenderFlow(state, opCount);
  if (flow == nullptr) return false;
  if (flow->bypass) return true;
  if (!flow->hasRate || flow->rate <= 0.0) return false;

  uint64_t now = fcNowNs();
  if (flow->burstSize == 0.0) {
    flow->burstSize =
        (double)std::max(bytes, stepSize * 4);
    flow->tokens = flow->burstSize;
    flow->lastRefillNs = now;
  } else if (now > flow->lastRefillNs) {
    double elapsed = (double)(now - flow->lastRefillNs) * 1e-9;
    flow->tokens =
        std::min(flow->burstSize, flow->tokens + flow->rate * elapsed);
    flow->lastRefillNs = now;
  }
  return flow->tokens >= (double)bytes;
}

static void fcSenderConsume(struct ncclFcSenderState* state, uint64_t opCount,
                            int bytes) {
  if (!state->hasControlSock) return;
  struct ncclFcSenderFlow* flow = fcFindSenderFlow(state, opCount);
  if (flow && !flow->bypass) {
    flow->tokens = std::max(0.0, flow->tokens - (double)bytes);
  }
}

static void fcSenderEndFlow(struct ncclFcSenderState* state,
                            uint64_t opCount) {
  struct ncclFcSenderFlow* flow = fcFindSenderFlow(state, opCount);
  if (flow) {
    flow->localDone = true;
    if (ncclParamRecvFcDebug()) {
      INFO(NCCL_NET,
           "FlowControl sender: end local op %lu feedback=%lu received=%d done=%d",
           opCount, flow->feedbackOpCount, (int)flow->hasFeedbackKey,
           (int)flow->feedbackDone);
    }
    fcMaybeReleaseSenderFlow(flow);
  }
}

static void fcDisableReceiverStream(struct recvNetResources* resources,
                                    const char* reason) {
  WARN("FlowControl receiver rank %d ch %d: %s; disabling feedback",
       resources->tpRank, resources->channelId, reason);
  if (resources->hasFcControlSock) {
    ncclSocketClose(&resources->fcControlSock);
    resources->hasFcControlSock = false;
  }
  resources->fcTx = {};
}

static void fcQueueRateMessage(struct recvNetResources* resources,
                               const struct ncclFcRateMsg* msg) {
  if (!resources->hasFcControlSock) return;
  struct ncclFcTxState* tx = &resources->fcTx;

  // Coalesce any full message that has not started writing yet.
  for (int i = tx->count - 1; i >= 0; i--) {
    int index = (tx->head + i) % NCCL_FC_TX_QUEUE_DEPTH;
    if (tx->items[index].offset == 0 &&
        tx->items[index].msg.opCount == msg->opCount) {
      tx->items[index].msg = *msg;
      return;
    }
  }
  if (tx->count == NCCL_FC_TX_QUEUE_DEPTH) {
    fcDisableReceiverStream(resources, "feedback queue overflow");
    return;
  }

  int tail = (tx->head + tx->count) % NCCL_FC_TX_QUEUE_DEPTH;
  tx->items[tail].msg = *msg;
  tx->items[tail].offset = 0;
  tx->count++;
}

static void fcRateChangeCallback(void*, void* route,
                                 const struct ncclFcRateMsg* msg) {
  fcQueueRateMessage((struct recvNetResources*)route, msg);
}

// Handles short writes and keeps the unsent suffix queued for the next
// progress iteration.
static void fcFlushRateUpdates(struct recvNetResources* resources) {
  if (!resources->hasFcControlSock) return;
  int fd = -1;
  if (ncclSocketGetFd(&resources->fcControlSock, &fd) != ncclSuccess ||
      fd < 0) {
    fcDisableReceiverStream(resources, "invalid feedback descriptor");
    return;
  }

  struct ncclFcTxState* tx = &resources->fcTx;
  while (tx->count > 0 && resources->hasFcControlSock) {
    struct ncclFcTxItem* item = &tx->items[tx->head];
    const uint8_t* bytes = (const uint8_t*)&item->msg;
    size_t remaining = sizeof(item->msg) - item->offset;
    ssize_t sent = send(fd, bytes + item->offset, remaining,
                        MSG_NOSIGNAL | MSG_DONTWAIT);
    if (sent > 0) {
      item->offset += (size_t)sent;
      if (item->offset == sizeof(item->msg)) {
        item->offset = 0;
        tx->head = (tx->head + 1) % NCCL_FC_TX_QUEUE_DEPTH;
        tx->count--;
      }
      continue;
    }
    if (sent < 0 && errno == EINTR) continue;
    if (sent < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) return;
    fcDisableReceiverStream(resources, "feedback send failed");
    return;
  }
}

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
static int g_npkit_net_poll_cnt = 0;
#endif

RCCL_PARAM_DECLARE(RxccEnable);
RCCL_PARAM_DECLARE(RxccScheduleReport);
RCCL_PARAM(RxccArSendMode, "RXCC_AR_SEND_MODE", 0);
RCCL_PARAM(RxccArTailSlices, "RXCC_AR_TAIL_SLICES", 2);
RCCL_PARAM(RxccArPhaseMode, "RXCC_AR_PHASE_MODE", 0);
RCCL_PARAM(RxccArReduceWindow, "RXCC_AR_REDUCE_WINDOW", 2);
RCCL_PARAM(RxccArGatherWindow, "RXCC_AR_GATHER_WINDOW", 8);
RCCL_PARAM(RxccArTailWindow, "RXCC_AR_TAIL_WINDOW", 0);

struct RxccSemanticPhaseStats {
  uint64_t decisions[3]={}, blocked[3]={}, tailDecisions=0;
  ~RxccSemanticPhaseStats() {
    if (rcclParamRxccScheduleReport() && (decisions[1] || decisions[2]))
      fprintf(stderr,"RXCC_SEMANTIC_PHASE reduce_decisions=%lu gather_decisions=%lu reduce_blocked=%lu gather_blocked=%lu tail_decisions=%lu reduce_window=%ld gather_window=%ld tail_window=%ld\n",
        decisions[1],decisions[2],blocked[1],blocked[2],tailDecisions,
        rcclParamRxccArReduceWindow(),rcclParamRxccArGatherWindow(),rcclParamRxccArTailWindow());
  }
};
static thread_local RxccSemanticPhaseStats rxccSemanticPhaseStats;

struct RxccSemanticSendStats {
  uint64_t creditPriority=0, completionPriority=0, tailVisits=0;
  ~RxccSemanticSendStats() {
    if (rcclParamRxccScheduleReport() && (creditPriority || completionPriority || tailVisits))
      fprintf(stderr,"RXCC_SEMANTIC_SEND credit_priority=%lu completion_priority=%lu tail_visits=%lu mode=%ld tail_slices=%ld\n",
        creditPriority,completionPriority,tailVisits,rcclParamRxccArSendMode(),rcclParamRxccArTailSlices());
  }
};
static thread_local RxccSemanticSendStats rxccSemanticSendStats;

static ncclResult_t sendProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
  g_npkit_net_poll_cnt++;
#endif
  bool useFlowControl = fcPatternEligible(args);
  const int arSendMode=(rcclParamRxccEnable() && args->coll==ncclFuncAllReduce &&
    args->protocol==NCCL_PROTO_SIMPLE) ? rcclParamRxccArSendMode() : 0;
  if (args->state == ncclProxyOpReady) {
    for (int s=0; s<args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs+s;
      struct sendNetResources* resources = (struct sendNetResources*) (sub->connection->transportResources);
      sub->fcTracked =
          useFlowControl && resources->fcState.hasControlSock &&
          fcShouldTrack(args, sub, resources->fcEligible);
      // Synchronization-only proxy ops have no receiver-side data flow.
      // Tracking them would consume the next FIFO feedback update and leave
      // the real data op permanently waiting for a rate.
      if (sub->fcTracked) {
        NCCLCHECK(fcSenderBeginFlow(&resources->fcState, args->opCount));
      }
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->transmitted = sub->done = 0;
      for (uint64_t step=0; step<sub->nsteps; step++) ncclProfilingRecord(args, s, step, ncclProxyProfileBegin);
      if (sub->reg && sub->nbytes > 0) {
        NCCLCHECK(proxyState->ncclNet->regMr(resources->netSendComm, sub->recvbuff, sub->nbytes, NCCL_PTR_CUDA, &sub->mhandle));
      } else {
        sub->mhandle = resources->mhandles[args->protocol];
      }
    }
    args->state = ncclProxyOpProgress;
    args->hdp_flushed = 0;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    if (useFlowControl) {
      for (int s = 0; s < args->nsubs; s++) {
        struct sendNetResources* resources =
            (struct sendNetResources*)args->subs[s].connection->transportResources;
        if (args->subs[s].fcTracked) {
          fcPollRateUpdates(&resources->fcState);
        }
      }
    }
    int p = args->protocol;
    int maxDepth = std::min(NCCL_STEPS, NCCL_SHARED_STEPS/args->nsubs);
    for (int s=0; s<args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs+s;
      if (sub->done == sub->nsteps) continue;
      const bool sendPriority=arSendMode &&
        (rxccArSendPriority(arSendMode,sub->nsteps-sub->done,
          uint64_t(std::max<int64_t>(1,rcclParamRxccArTailSlices()))*args->sliceSteps) ||
         (arSendMode==3 && rxccArStageAt(sub->rxccArStage,sub->rxccArPhaseSteps,sub->transmitted)==2));
      if (sendPriority && arSendMode==1) rxccSemanticSendStats.tailVisits++;
      struct sendNetResources* resources = (struct sendNetResources*) (sub->connection->transportResources);
      volatile struct ncclConnFifo* connFifo = (volatile struct ncclConnFifo*)resources->recvMem->connFifo;
      int stepSize = resources->buffSizes[p] / NCCL_STEPS;
      char* localBuff = NCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
      // Post buffers to the GPU
      if (sub->posted < sub->nsteps && sub->posted < sub->done + maxDepth) {
        int buffSlot = (sub->base+sub->posted)%NCCL_STEPS;
        if (resources->shared) {
          if (!sub->reg) {
            int sharedBuffSlot = sub->posted%maxDepth;
            int offset;
            NCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot*args->nsubs+s, &offset, NULL));
            __atomic_store_n(&resources->recvMem->connFifo[buffSlot].offset, offset, __ATOMIC_RELAXED);
            __sync_synchronize();
          }
          volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
          sub->posted += args->sliceSteps;
          // Only post one credit for registered buffer
          if (sub->reg == 0 || sub->posted == args->sliceSteps) *sendHead = sub->base + sub->posted - NCCL_STEPS;
          if (resources->gdcSync) wc_store_fence(); // Flush out WC write
        } else sub->posted += args->sliceSteps;
        for (uint64_t step=sub->posted-args->sliceSteps; step<sub->posted; step++) {
          ncclProfilingRecord(args, s, step, ncclProxyProfileSendGPUWait);
        }
        args->idle = 0;
        // Forward newly ready AllReduce data without waiting for another
        // full proxy sweep to finish preposting future buffer credits.
        if (!sendPriority) continue;
        rxccSemanticSendStats.creditPriority++;
      }
      // Check whether we received data from the GPU and send it to the network
      if (sub->transmitted < sub->posted && sub->transmitted < sub->done + NCCL_STEPS) {
        int buffSlot = (sub->base+sub->transmitted)%NCCL_STEPS;
        volatile uint64_t* recvTail = &resources->recvMem->tail;
        uint64_t tail = sub->base + (sub->reg ? 0 : sub->transmitted);
        if ((sub->reg || connFifo[buffSlot].size != -1) && ((*recvTail > tail) || p == NCCL_PROTO_LL)) {
          // We have something to receive, let's check if it's completely ready.
          int size = sub->reg ? std::min(MAX_NET_SIZE, sub->nbytes) : connFifo[buffSlot].size;
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_SEND_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_SEND_EXIT)
          sub->npKitSizesFifo[buffSlot] = size;
#endif
          bool shared = (p == NCCL_PROTO_SIMPLE) && resources->shared;
          char* buff = shared ? localBuff+connFifo[buffSlot].offset : localBuff+buffSlot*stepSize;
          int ready = 1;
          if (p == NCCL_PROTO_LL128) {
            ready = resources->useGdr;
            if (!ready) {
              // When data is in sysmem, we need to wait until all flags are correct since the GPU only
              // called threadfence()
              uint64_t flag = sub->base+sub->transmitted+1;
              int nFifoLines = DIVUP(connFifo[buffSlot].size, sizeof(uint64_t)*NCCL_LL128_LINEELEMS);
              volatile uint64_t* lines = (volatile uint64_t*)buff;
              ready = 1;
              for (int i=0; i<nFifoLines; i++) {
                if (lines[i*NCCL_LL128_LINEELEMS+NCCL_LL128_DATAELEMS] != flag) { ready = 0; break; }
              }
            }
          } else if (p == NCCL_PROTO_LL) {
            uint32_t flag = NCCL_LL_FLAG(sub->base+sub->transmitted+1);
            int nFifoLines = DIVUP(size, sizeof(union ncclLLFifoLine));
            union ncclLLFifoLine* lines = (union ncclLLFifoLine*)buff;
            for (int i=0; i<nFifoLines; i++) {
              volatile uint32_t *f1 = &lines[i].flag1;
              volatile uint32_t *f2 = &lines[i].flag2;
              if (f1[0] != flag || f2[0] != flag) { ready = 0; break; }
            }
          } else if (p == NCCL_PROTO_SIMPLE && resources->shared) {
            buff = sub->reg ? (char*)sub->recvbuff : localBuff+resources->recvMem->connFifo[buffSlot].offset;
          }
          if (ready) {
            // flush HDP if not done
            if (resources->curr_hdp_reg && args->hdp_flushed < *recvTail) {
              args->hdp_flushed = *recvTail;
              *resources->curr_hdp_reg = 1;
            }
            // Zero-byte protocol steps carry synchronization only. They have
            // no matching receiver data flow and must never wait for tokens.
            if (sub->fcTracked && size > 0 &&
                !fcSenderCanSend(&resources->fcState, args->opCount,
                                 size, stepSize)) {
              continue;
            }
            // Data is ready, try to send.
            NCCLCHECK(proxyState->ncclNet->isend(resources->netSendComm, buff, size, resources->tpRank, sub->mhandle, sub->requests+buffSlot));
            if (sub->requests[buffSlot] != NULL) {
              if (sub->fcTracked && size > 0) {
                fcSenderConsume(&resources->fcState, args->opCount,
                                size);
              }

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_SEND_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_SEND_EXIT)
              NpKit::CollectCpuEvent(
                  NPKIT_EVENT_NET_SEND_ENTRY,
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
                  g_npkit_net_poll_cnt,
#else
                  size,
#endif
                  uint64_t(sub->requests+buffSlot)/sizeof(void*),
                  *(volatile uint64_t*)NpKit::GetCpuTimestamp(), sub->channelId);
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
              g_npkit_net_poll_cnt = 0;
#endif
              sub->timestamp[buffSlot] = 0;
#endif

              TRACE(NCCL_NET, "sendProxy [%ld/%d] Isend posted, req %p, size %d, proto %d, myRank %d, channelId %d", sub->transmitted, buffSlot, sub->requests[buffSlot], size, p, proxyState->tpRank, sub->channelId);
              sub->transmitted += args->sliceSteps;
              for (uint64_t step=sub->transmitted-args->sliceSteps; step<sub->transmitted; step++) ncclProfilingRecord(args, s, step, ncclProxyProfileSendWait);
              args->idle = 0;
              // Completion of the last slices releases the collective's
              // dependency chain; check it in this pass when prioritized.
              if (!sendPriority) continue;
              rxccSemanticSendStats.completionPriority++;
            }
          }
        }
      }
      // Check whether the network has completed some send operations.
      if (sub->done < sub->transmitted) {
        int done;
        int size;
        int buffSlot = (sub->base+sub->done)%NCCL_STEPS;
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_SEND_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_SEND_EXIT)
        if (sub->timestamp[buffSlot] == 0)
          sub->timestamp[buffSlot] = *(volatile uint64_t*)NpKit::GetCpuTimestamp();
#endif
        NCCLCHECK(proxyState->ncclNet->test(sub->requests[buffSlot], &done, &size));
        if (done) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_SEND_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_SEND_EXIT)
          NpKit::CollectCpuEvent(
              NPKIT_EVENT_NET_SEND_EXIT,
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
              g_npkit_net_poll_cnt,
#else
              sub->npKitSizesFifo[buffSlot],
#endif
              uint64_t(sub->requests+buffSlot)/sizeof(void*),
              sub->timestamp[buffSlot], sub->channelId);
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
          g_npkit_net_poll_cnt = 0;
#endif
#endif
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_TEST_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_TEST_EXIT)
          NpKit::CollectCpuEvent(
              NPKIT_EVENT_NET_TEST_ENTRY,
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
              g_npkit_net_poll_cnt,
#else
              sub->npKitSizesFifo[buffSlot],
#endif
              uint64_t(sub->requests+buffSlot)/sizeof(void*),
              sub->timestamp[buffSlot], sub->channelId);
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
          g_npkit_net_poll_cnt = 0;
#endif
#endif
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_TEST_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_TEST_EXIT)
          NpKit::CollectCpuEvent(
              NPKIT_EVENT_NET_TEST_EXIT,
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
              g_npkit_net_poll_cnt,
#else
              sub->npKitSizesFifo[buffSlot],
#endif
              uint64_t(sub->requests+buffSlot)/sizeof(void*),
              *(volatile uint64_t*)NpKit::GetCpuTimestamp(), sub->channelId);
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
          g_npkit_net_poll_cnt = 0;
#endif
#endif
            if (sub->reg) {
              if (size < sub->nbytes) {
                sub->recvbuff += size;
                sub->nbytes -= size;
                // Do one more step (at least)
                sub->nsteps++;
              } else {
                // Signal the GPU the send is complete and it can return.
                connFifo[sub->base%NCCL_STEPS].size = -1;
              }
            }
            // Make sure size is reset to -1 before we update the head.
            if (sub->reg == 0) connFifo[buffSlot].size = -1;
            __sync_synchronize();
            TRACE(NCCL_NET, "sendProxy [%ld/%d] request %p done", sub->done, buffSlot, sub->requests[buffSlot]);
            sub->done += args->sliceSteps;
            for (uint64_t step=sub->done-args->sliceSteps; step<sub->done; step++) ncclProfilingRecord(args, s, step, ncclProxyProfileEnd);

            if (resources->shared == 0) {
              volatile uint64_t* sendHead = resources->gdcSync ? resources->gdcSync : &resources->sendMem->head;
              if (sub->reg) {
                // We may have added more net steps, but reg operations only have a single step w.r.t. the GPU.
                if (sub->done == sub->nsteps) *sendHead = sub->base + args->sliceSteps;
              } else {
                *sendHead = sub->base + sub->done;
              }
              if (resources->gdcSync) wc_store_fence(); // Flush out WC write
            }
            args->idle = 0;
            if (sub->done == sub->nsteps) {
              if (sub->reg && sub->nbytes > 0) {
                NCCLCHECK(proxyState->ncclNet->deregMr(resources->netSendComm, sub->mhandle));
              }
              if (sub->fcTracked) {
                fcSenderEndFlow(&resources->fcState, args->opCount);
              }
              args->done++;
            }
          }
        }
      }
      if (args->done == args->nsubs) {
        args->state = ncclProxyOpNone;
      }
    }
  return ncclSuccess;
}

RCCL_PARAM(NetHdpFlush, "NET_HDP_FLUSH", 0);

RCCL_PARAM(RxccEnable, "RXCC_ENABLE", 0);
RCCL_PARAM(RxccA2aWindow, "RXCC_A2A_WINDOW", 2);
RCCL_PARAM(RxccArWindow, "RXCC_AR_WINDOW", NCCL_STEPS);
RCCL_PARAM(RxccArEager, "RXCC_AR_EAGER", 1);
RCCL_PARAM(RxccA2aEager, "RXCC_A2A_EAGER", 0);
RCCL_PARAM(RxccTrace, "RXCC_TRACE", 0);
RCCL_PARAM(RxccA2aAdaptive, "RXCC_A2A_ADAPTIVE", 0);
RCCL_PARAM(RxccBudgetBytes, "RXCC_BUDGET_BYTES", 0);
RCCL_PARAM(RxccBudgetArReserve, "RXCC_BUDGET_AR_RESERVE", 0);
RCCL_PARAM(RxccUnified, "RXCC_UNIFIED", 0);
RCCL_PARAM(RxccArAdaptive, "RXCC_AR_ADAPTIVE", 0);
RCCL_PARAM(RxccProgressMode, "RXCC_PROGRESS_MODE", 0);
RCCL_PARAM(RxccProgressEpochUs, "RXCC_PROGRESS_EPOCH_US", 2000);
RCCL_PARAM(RxccProgressDelayPercent, "RXCC_PROGRESS_DELAY_PERCENT", 200);
RCCL_PARAM(RxccProgressReport, "RXCC_PROGRESS_REPORT", 0);

struct RxccProgressBucket {
  RxccProgressController control;
  int kind=0,bin=0,pattern=0,native=0,initial=0;
};
struct RxccProgressOp {
  RxccProgressBucket* bucket=nullptr;
  uint64_t postedNs[NCCL_PROXY_MAX_SUBS][NCCL_STEPS]={};
};
struct RxccProgressLocal {
  std::unordered_map<ncclProxyArgs*,RxccProgressOp> ops;
  std::unordered_map<uint64_t,RxccProgressBucket> buckets;
  RxccProgressBucket* bucket(bool ar,uint64_t bytes,int pattern,int native,int initial) {
    int bin=bytes ? 63-__builtin_clzll(bytes) : 0;
    uint64_t key=(uint64_t(ar)<<24)|(uint64_t(pattern)<<16)|(uint64_t(bin)<<8)|
      (uint64_t(native)<<4)|uint64_t(initial);
    auto& b=buckets[key];
    if(!b.control.mode) {
      b.kind=ar?0:1;b.bin=bin;b.pattern=pattern;b.native=native;b.initial=initial;
      int mode=rcclParamRxccProgressMode();
      int floor=std::min(native,ar?2:1),ceiling=mode==4?std::min(native,4):initial;
      b.control.init(mode,initial,floor,ceiling,
        uint64_t(std::max<int64_t>(100,rcclParamRxccProgressEpochUs()))*1000,
        double(rcclParamRxccProgressDelayPercent())/100.0);
    }
    return &b;
  }
  ~RxccProgressLocal() {
    if(!rcclParamRxccProgressReport())return;
    for(const auto& entry:buckets) {
      const auto& b=entry.second;const auto& c=b.control;
      fprintf(stderr,"RXCC_PROGRESS pid=%d primitive=%s bin=%d pattern=%d native=%d initial=%d mode=%d completions=%lu epochs=%lu pressure=%lu changes=%lu probes=%lu accepted=%lu rejected=%lu remaining=%lu final=%d windows=%lu,%lu,%lu,%lu,%lu,%lu,%lu,%lu\n",
        getpid(),b.kind==0?"ar":"a2a",b.bin,b.pattern,b.native,b.initial,c.mode,
        c.completions,c.epochs,c.pressureEpochs,c.changes,c.probes,c.accepted,c.rejected,c.inFlight,c.window,
        c.windowSamples[1],c.windowSamples[2],c.windowSamples[3],c.windowSamples[4],
        c.windowSamples[5],c.windowSamples[6],c.windowSamples[7],c.windowSamples[8]);
    }
  }
};
static thread_local RxccProgressLocal rxccProgress;
static uint64_t rxccProgressNow() {
  struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);
  return uint64_t(ts.tv_sec)*1000000000+ts.tv_nsec;
}

// RXCC_WINDOW_HELPER_BEGIN
// Passive feedback caps the native budget; it does not multiply a budget that
// proactive control already reduced. Preserve two AR slices where possible.
static int rxccUnifiedWindow(int configured, int native, int scale, bool ar) {
  int proactive = std::max(1, std::min(native, configured));
  int floor = std::min(native, ar ? 2 : 1);
  int passive = std::max(floor, std::min(native, 8*scale/256));
  return std::min(proactive, passive);
}
// RXCC_WINDOW_HELPER_END

struct RxccSizeTrace {
  uint64_t minBytes=0, maxBytes=0, decisions=0, activeBlocks=0, feedbackCaps=0, feedbackBlocks=0;
};

// A node-local sampler writes this 64-byte record. The data path never reads
// sysfs. Missing/stale telemetry restores the configured proactive window.
struct RxccTelemetry {
  uint64_t updatedNs;
  uint32_t scaleQ8;
  uint32_t valid;
  uint64_t reserved[6];
};
struct RxccLocal {
  RxccBudget budget;
  RxccSizeTrace sizes[2][64];
  const RxccTelemetry* telemetry = nullptr;
  bool initialized = false;
  uint32_t polls = 0;
  int scale = 256;
  uint64_t a2aOps = 0, arOps = 0, grants = 0, blocked = 0, feedbackPolls = 0;
  void initialize() {
    if (initialized) return;
    initialized = true;
    if (rcclParamRxccBudgetBytes() > 0) budget.initialize(getenv("RCCL_RXCC_BUDGET_PATH"));
    const char* path = getenv("RCCL_RXCC_STATE_PATH");
    if (!path || !*path) return;
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size >= (off_t)sizeof(RxccTelemetry)) {
      void* p = mmap(nullptr, sizeof(RxccTelemetry), PROT_READ, MAP_SHARED, fd, 0);
      if (p != MAP_FAILED) telemetry = (const RxccTelemetry*)p;
    }
    close(fd);
  }
  int getScale() {
    initialize();
    if (!telemetry || (polls++ & 1023)) return scale;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    uint64_t now = uint64_t(ts.tv_sec)*1000000000 + ts.tv_nsec;
    uint64_t updated = __atomic_load_n(&telemetry->updatedNs, __ATOMIC_ACQUIRE);
    uint32_t value = __atomic_load_n(&telemetry->scaleQ8, __ATOMIC_RELAXED);
    uint32_t valid = __atomic_load_n(&telemetry->valid, __ATOMIC_RELAXED);
    if (valid && now >= updated && now-updated < 250000000 && value >= 32 && value <= 256) {
      scale = value;
      if (scale < 256) feedbackPolls++;
    } else scale = 256;
    return scale;
  }
  ~RxccLocal() {
    if (initialized && rcclParamRxccTrace())
      fprintf(stderr, "RXCC pid=%d a2a_ops=%lu ar_ops=%lu grants=%lu blocked=%lu feedback_polls=%lu\n",
              getpid(), a2aOps, arOps, grants, blocked, feedbackPolls);
    if (rcclParamRxccTrace()) for (int kind=0; kind<2; kind++) for (int bin=0; bin<64; bin++) {
      const auto& t=sizes[kind][bin];
      if (t.decisions) fprintf(stderr,"RXCC_SIZE pid=%d primitive=%s min_bytes=%lu max_bytes=%lu decisions=%lu active_blocks=%lu feedback_caps=%lu feedback_blocks=%lu\n",
          getpid(),kind==0?"ar":"a2a",t.minBytes,t.maxBytes,t.decisions,t.activeBlocks,t.feedbackCaps,t.feedbackBlocks);
    }
    if (telemetry) munmap((void*)telemetry, sizeof(RxccTelemetry));
  }
};
static thread_local RxccLocal rxccLocal;

static ncclResult_t recvProxyProgress(struct ncclProxyState* proxyState, struct ncclProxyArgs* args) {
#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
  g_npkit_net_poll_cnt++;
#endif
  bool useFlowControl = fcPatternEligible(args);
  const bool rxcc = rcclParamRxccEnable() && args->protocol == NCCL_PROTO_SIMPLE;
  const bool rxccAr = rxcc && args->coll == ncclFuncAllReduce &&
    args->pattern != ncclPatternRecv && args->pattern != ncclPatternSend;
  bool rxccA2a = false;
  if (rxcc) for (int s=0; s<args->nsubs; s++) rxccA2a |= args->subs[s].rxccAllToAll;
  const bool eager = (rxccAr && rcclParamRxccArEager()) || (rxccA2a && rcclParamRxccA2aEager());
  const int scale = rxcc ? rxccLocal.getScale() : 256;
  const bool sharedBudget = rxcc && rxccLocal.budget.state != nullptr;
  const bool progressFeedback=rxcc && (rxccAr||rxccA2a) && rcclParamRxccProgressMode()>0;
  const bool phaseControl=rxccAr && rcclParamRxccArPhaseMode();
  RxccProgressOp* progressOp=nullptr;
  uint64_t progressNow=0;
  if(progressFeedback) {
    progressNow=rxccProgressNow();
    if(args->state==ncclProxyOpReady)rxccProgress.ops[args]=RxccProgressOp{};
    auto it=rxccProgress.ops.find(args);
    if(it!=rxccProgress.ops.end())progressOp=&it->second;
  }
  if (args->state == ncclProxyOpReady) {
    if (rxccAr) rxccLocal.arOps++;
    if (rxccA2a) rxccLocal.a2aOps++;
    if (useFlowControl && proxyState->recvFlowControl) {
      ncclFlowControlSetCallback(proxyState->recvFlowControl,
                                 fcRateChangeCallback, nullptr);
    }
    // Initialize subs and group them by same recvComm.
    void* recvComm;
    int groupSize = 0;
    int maxRecvs = 1;
    for (int s=0; s<args->nsubs; s++) {
      struct ncclProxySubArgs* sub = args->subs+s;
      if (groupSize == maxRecvs) {
        groupSize = 0;
      } else if (s>0) { // Find next sub with the same recvComm
        int next;
        for (next=s; next<args->nsubs; next++) {
          struct recvNetResources* nextRes = (struct recvNetResources*) (args->subs[next].connection->transportResources);
          if (nextRes->netRecvComm == recvComm) break;
        }
        if (next == args->nsubs) { // Not found
          groupSize = 0;
        } else if (s != next) { // We found a sub later with the same recvComm ; swap subs
          struct ncclProxySubArgs temp;
          memcpy(&temp, sub, sizeof(struct ncclProxySubArgs));
          memcpy(sub, args->subs+next, sizeof(struct ncclProxySubArgs));
          memcpy(args->subs+next, &temp, sizeof(struct ncclProxySubArgs));
        }
      }
      groupSize++;
      struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
      sub->fcTracked =
          useFlowControl && resources->hasFcControlSock &&
          proxyState->recvFlowControl &&
          fcShouldTrack(args, sub, resources->fcEligible);
      if (sub->fcTracked) {
        double initialRate = 0.0;
        NCCLCHECK(ncclFlowControlAddFlow(
            proxyState->recvFlowControl, resources, resources->tpRemoteRank,
            resources->channelId, args->opCount, resources->netDev,
            fcFlowBytes(sub), &initialRate));
      }
      maxRecvs = resources->maxRecvs;
      recvComm = resources->netRecvComm;
      // Round to next multiple of sliceSteps
      sub->base = ROUNDUP(resources->step, args->chunkSteps);
      // Set step base for next op
      resources->step = sub->base + sub->nsteps;
      sub->posted = sub->received = sub->transmitted = sub->done = 0;
      for (int i=0; i<groupSize; i++) sub[-i].groupSize = groupSize;
      for (uint64_t step=0; step<sub->nsteps; step++) ncclProfilingRecord(args, s, step, ncclProxyProfileBegin);
      if (sub->reg && sub->nbytes > 0) {
        // Register buffer
        NCCLCHECK(proxyState->ncclNet->regMr(resources->netRecvComm, sub->recvbuff, sub->nbytes, NCCL_PTR_CUDA, &sub->mhandle));
      } else {
        sub->mhandle = resources->mhandles[args->protocol];
      }
    }
    if (useFlowControl) {
      for (int s = 0; s < args->nsubs; s++) {
        struct recvNetResources* resources =
            (struct recvNetResources*)args->subs[s].connection->transportResources;
        if (args->subs[s].fcTracked) fcFlushRateUpdates(resources);
      }
    }
    args->state = ncclProxyOpProgress;
  }
  args->idle = 1;
  if (args->state == ncclProxyOpProgress) {
    if (useFlowControl) {
      for (int s = 0; s < args->nsubs; s++) {
        struct recvNetResources* resources =
            (struct recvNetResources*)args->subs[s].connection->transportResources;
        if (args->subs[s].fcTracked) fcFlushRateUpdates(resources);
      }
    }
    int p = args->protocol;
    int maxDepth = std::min(NCCL_STEPS, NCCL_SHARED_STEPS/args->nsubs);
    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs+s;
      int subCount = 0;
      void* ptrs[NCCL_PROXY_MAX_SUBS];
      int sizes[NCCL_PROXY_MAX_SUBS];
      int tags[NCCL_PROXY_MAX_SUBS];
      void* mhandles[NCCL_PROXY_MAX_SUBS];
      for (int i=0; i<subGroup->groupSize; i++) {
        struct ncclProxySubArgs* sub = subGroup + i;
        if (sub->posted < sub->nsteps) {
          if (sub->posted >= sub->done + maxDepth) { subCount = 0; break; }
          // Bound outstanding network grants, without changing shared buffer
          // indices or gating zero-byte synchronization and registered buffers.
          if (rxcc && !sub->reg && sub->nbytes > 0 && (rxccAr || sub->rxccAllToAll)) {
            int configured = rxccAr ? rcclParamRxccArWindow() : rcclParamRxccA2aWindow();
            int semanticStage=0;
            if (rxccAr && rcclParamRxccArAdaptive()) {
              // Calibrated Tree region only; Ring and bandwidth-bound messages
              // retain native depth. No rank-local feedback changes algorithms.
              uint64_t bytes=sub->rxccPeerBytes;
              configured=(args->pattern==ncclPatternTreeUpDown && bytes>=(2ULL<<20) && bytes<=(6ULL<<20)) ? 2 : NCCL_STEPS;
            }
            if (phaseControl) {
              semanticStage=rxccArStageAt(sub->rxccArStage,sub->rxccArPhaseSteps,sub->posted);
              if (semanticStage) {
                configured=std::max<int64_t>(1,std::min<int64_t>(NCCL_STEPS,
                  semanticStage==1 ? rcclParamRxccArReduceWindow() : rcclParamRxccArGatherWindow()));
                if (rcclParamRxccArTailWindow()>0 && sub->nsteps-sub->done<=
                    uint64_t(std::max<int64_t>(1,rcclParamRxccArTailSlices()))*args->sliceSteps) {
                  configured=std::max<int64_t>(1,std::min<int64_t>(NCCL_STEPS,rcclParamRxccArTailWindow()));
                  rxccSemanticPhaseStats.tailDecisions++;
                }
                rxccSemanticPhaseStats.decisions[semanticStage]++;
              }
            }
            if (sub->rxccAllToAll && rcclParamRxccA2aAdaptive()) {
              // Per-peer demand before channel partitioning, not a 48-rank
              // total-size threshold. Tiny exchanges retain native depth.
              uint64_t bytes = sub->rxccPeerBytes;
              configured = bytes < (128ULL << 10) ? NCCL_STEPS :
                           bytes < (512ULL << 10) ? 1 :
                           bytes <= (4ULL << 20) ? 2 : 1;
            }
            // Feedback changes one aggregate budget when available. Avoid
            // multiplying every independent flow window by the same signal.
            int slices = std::max(1, std::min(NCCL_STEPS, configured)*(sharedBudget ? 256 : scale)/256);
            int nativeSlices=std::max(1,maxDepth/args->sliceSteps);
            int activeSlices=std::max(1,std::min(nativeSlices,configured));
            if (rcclParamRxccUnified()) slices=rxccUnifiedWindow(configured,nativeSlices,sharedBudget?256:scale,rxccAr);
            if(progressOp) {
              if(!progressOp->bucket)progressOp->bucket=rxccProgress.bucket(
                rxccAr,sub->rxccPeerBytes,args->pattern,nativeSlices,activeSlices);
              if(rcclParamRxccProgressMode()>1)
                slices=std::max(1,std::min(nativeSlices,progressOp->bucket->control.window));
            }
            uint64_t outstanding=sub->posted-sub->received;
            if (rcclParamRxccTrace()) {
              uint64_t bytes=sub->rxccPeerBytes;
              int bin=bytes ? 63-__builtin_clzll(bytes) : 0;
              auto& t=rxccLocal.sizes[rxccAr?0:1][bin];
              if (!t.decisions || bytes<t.minBytes) t.minBytes=bytes;
              if (bytes>t.maxBytes) t.maxBytes=bytes;
              t.decisions++;
              if (activeSlices<nativeSlices && outstanding>=uint64_t(activeSlices*args->sliceSteps)) t.activeBlocks++;
              if (slices<activeSlices) t.feedbackCaps++;
              if (slices<activeSlices && outstanding>=uint64_t(slices*args->sliceSteps) && outstanding<uint64_t(activeSlices*args->sliceSteps)) t.feedbackBlocks++;
            }
            if (outstanding >= uint64_t(slices*args->sliceSteps)) {
              if (semanticStage) rxccSemanticPhaseStats.blocked[semanticStage]++;
              rxccLocal.blocked++;
              subCount = 0;
              break;
            }
          }
          struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
          if (sub->reg) maxDepth = 1;
          int stepSize = resources->buffSizes[p] / NCCL_STEPS;
          char* localBuff = NCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
          int buffSlot = (sub->base+sub->posted)%NCCL_STEPS;
          volatile struct ncclConnFifo* connFifo = (volatile struct ncclConnFifo*)resources->recvMem->connFifo;
          if (p == NCCL_PROTO_SIMPLE && resources->shared) {
            if (sub->reg) {
              // Wait until CUDA kernel has started before we access the user buffer directly.
              if (connFifo[sub->base%NCCL_STEPS].size == -1) continue;
              ptrs[subCount] = sub->recvbuff;
              sizes[subCount] = std::min(MAX_NET_SIZE, sub->nbytes);
            } else {
              int sharedBuffSlot = sub->posted%maxDepth;
              int offset;
              NCCLCHECK(sharedBuffersGet(proxyState, sub->channelId, sharedBuffSlot*args->nsubs+s+i, &offset, sizes+subCount));
              __atomic_store_n(&connFifo[buffSlot].offset, offset, __ATOMIC_RELAXED);
              ptrs[subCount] = localBuff+offset;
            }
          } else {
            ptrs[subCount] = localBuff+buffSlot*stepSize;
            sizes[subCount] = stepSize*args->sliceSteps;
          }
          if (sub->nbytes < sizes[subCount]) sizes[subCount] = sub->nbytes;
          tags[subCount] = resources->tpRemoteRank;
          mhandles[subCount] = sub->mhandle;
          subCount++;
        }
      }
      if (subCount) {
        uint64_t step = subGroup->posted;
        struct recvNetResources* resources = (struct recvNetResources*) (subGroup->connection->transportResources);
        void** requestPtr = subGroup->requests+(step%NCCL_STEPS);
        uint64_t* held = subGroup->rxccReserved+(step%NCCL_STEPS);
        bool eligible = sharedBudget;
        for (int i=0; i<subGroup->groupSize; i++)
          eligible &= !subGroup[i].reg && (rxccAr || subGroup[i].rxccAllToAll);
        if (eligible) {
          uint64_t capacity = 0;
          for (int i=0; i<subCount; i++) capacity += sizes[i];
          uint64_t limit = uint64_t(rcclParamRxccBudgetBytes())*scale/256;
          // Optional AllReduce headroom. The progress floor applies to both
          // collectives, so this is a soft admission budget, not a hard cap.
          uint64_t headroom = std::max<int64_t>(0, rcclParamRxccBudgetArReserve());
          if (!rxccAr) limit -= std::min(limit, headroom);
          bool progressFloor = subGroup->posted == subGroup->received;
          if (!rxccLocal.budget.acquire(capacity, limit, progressFloor, rxccAr, held)) continue;
        }
        ncclResult_t recvResult = proxyState->ncclNet->irecv(resources->netRecvComm, subCount, ptrs, sizes, tags, mhandles, requestPtr);
        if (recvResult != ncclSuccess || !*requestPtr) rxccLocal.budget.release(held);
        NCCLCHECK(recvResult);
        if (*requestPtr) {
          if(progressOp && progressOp->bucket) {
            progressOp->postedNs[s][step%NCCL_STEPS]=progressNow;
            progressOp->bucket->control.grant(progressNow);
          }
          subGroup->recvRequestsCache[step%NCCL_STEPS] = *requestPtr;
          subGroup->recvRequestsSubCount = subCount;
          if (rxcc) rxccLocal.grants += subCount;
          for (int i=0; i<subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup+i;

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_RECV_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_RECV_EXIT)
            NpKit::CollectCpuEvent(
                NPKIT_EVENT_NET_RECV_ENTRY,
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
                g_npkit_net_poll_cnt,
#else
                sizes[i],
#endif
                uint64_t(sub->requests+(step%NCCL_STEPS))/sizeof(void*),
                *(volatile uint64_t*)NpKit::GetCpuTimestamp(), sub->channelId);
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
            g_npkit_net_poll_cnt = 0;
#endif
#endif

            sub->posted += args->sliceSteps;
            for (uint64_t step=sub->posted-args->sliceSteps; step<sub->posted; step++) ncclProfilingRecord(args, s+i, step, ncclProxyProfileRecvWait);
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0 && !eager) return ncclSuccess;

    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs+s;
      if (subGroup->posted > subGroup->received) {
        uint64_t step = subGroup->received;
        int done;
        void* ptrs[NCCL_PROXY_MAX_SUBS];
        int sizes[NCCL_PROXY_MAX_SUBS];
        void* mhandles[NCCL_PROXY_MAX_SUBS];
        for (int i=0; i<NCCL_PROXY_MAX_SUBS; i++) sizes[i] = 0;
        NCCLCHECK(proxyState->ncclNet->test(subGroup->requests[step%NCCL_STEPS], &done, sizes));
        if (done) {
          rxccLocal.budget.release(subGroup->rxccReserved+(step%NCCL_STEPS));
          int needFlush = 0;
          int totalSize = 0;
          int subIndex = 0;
          for (int i=0; i<NCCL_PROXY_MAX_SUBS; i++) totalSize += sizes[i];
          if(progressOp && progressOp->bucket) {
            uint64_t& posted=progressOp->postedNs[s][step%NCCL_STEPS];
            if(posted) {
              progressOp->bucket->control.complete(progressNow,std::max(0,totalSize),
                progressNow>=posted?progressNow-posted:0);
              posted=0;
            }
          }
          for (int i=0; i<subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;

#if defined(ENABLE_NPKIT) && defined(ENABLE_NPKIT_EVENT_NET_RECV_ENTRY) && defined(ENABLE_NPKIT_EVENT_NET_RECV_EXIT)
            NpKit::CollectCpuEvent(
                NPKIT_EVENT_NET_RECV_EXIT,
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
                g_npkit_net_poll_cnt,
#else
                sizes[i],
#endif
                uint64_t(sub->requests+(step%NCCL_STEPS))/sizeof(void*),
                *(volatile uint64_t*)NpKit::GetCpuTimestamp(), sub->channelId);
#if defined(ENABLE_NPKIT_NET_COLLECT_POLL_CNT)
            g_npkit_net_poll_cnt = 0;
#endif
#endif

            int completedSize = 0;
            bool completedReceive = false;
            if (sub->received < sub->nsteps) {
              int size = sizes[subIndex++];
              completedSize = size;
              completedReceive = true;
              if (sub->reg) {
                if (size < sub->nbytes) {
                  sub->recvbuff += size;
                  sub->nbytes -= size;
                  // Do one more step (at least)
                  sub->nsteps++;
                } else {
                  // Reset connFifo size indicating the GPU was ready to receive.
                  // There is a __sync_synchronize() later to ensure it is reset before it is set again by the GPU.
                  struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
                  volatile struct ncclConnFifo* connFifo = (volatile struct ncclConnFifo*)resources->recvMem->connFifo;
                  connFifo[sub->base%NCCL_STEPS].size = -1;
                }
              }
            }
            sub->received += args->sliceSteps;
            for (uint64_t step=sub->received-args->sliceSteps; step<sub->received; step++) ncclProfilingRecord(args, s+i, step, ncclProxyProfileRecvFlushWait);
            if (sub->fcTracked && completedReceive) {
              struct recvNetResources* resources =
                  (struct recvNetResources*)sub->connection->transportResources;
              NCCLCHECK(ncclFlowControlReportProgress(
                  proxyState->recvFlowControl, resources, args->opCount,
                  completedSize));
              fcFlushRateUpdates(resources);
            }
            if (step < sub->nsteps) {
              struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
              if (resources->useGdr) needFlush |= resources->needFlush;
            }
          }
          subGroup->requests[step%NCCL_STEPS] = NULL;
          if (totalSize > 0 && p == NCCL_PROTO_SIMPLE && needFlush) {
            // GDRCOPY support
            struct recvNetResources* resources = (struct recvNetResources*) (subGroup->connection->transportResources);
            if (rcclParamNetHdpFlush() && resources->curr_hdp_reg) {
              static bool once = true;
              *resources->curr_hdp_reg = 0x1;
              __sync_synchronize();
              if (once) {
                once = false;
                INFO(NCCL_INIT, "%s: flushed HDP %p", __func__, resources->curr_hdp_reg);
              }
            }
            if (resources->gdcFlush) {
#if defined (__x86_64__)
              // Force a PCI-E read from GPU memory
              static bool once = true;
              asm volatile ("mov (%0), %%eax" :: "l"(resources->gdcFlush) : "%eax");
              if (once) {
                once = false;
                INFO(NCCL_INIT, "%s: issued GDC flush", __func__);
              }
#else
              WARN("NET: GDR Flush only supported on x86_64");
              return ncclInternalError;
#endif
            } else {
              int subCount = 0;
              static bool once = true;
              for (int i=0; i<subGroup->groupSize; i++) {
                struct ncclProxySubArgs* sub = subGroup + i;
                if (step < sub->nsteps) {
                  struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
                  int stepSize = resources->buffSizes[p] / NCCL_STEPS;
                  char* localBuff = NCCL_NET_MAP_GET_POINTER(&resources->map, cpu, buffs[p]);
                  int buffSlot = (sub->base+sub->received-args->sliceSteps)%NCCL_STEPS;
                  ptrs[subCount] = resources->shared ?
                    (sub->reg ? (char*)sub->recvbuff : localBuff+resources->recvMem->connFifo[buffSlot].offset) :
                    localBuff+buffSlot*stepSize;
                  mhandles[subCount] = sub->mhandle;
                  subCount++;
                }
              }
              struct recvNetResources* resources = (struct recvNetResources*) (subGroup->connection->transportResources);
              NCCLCHECK(proxyState->ncclNet->iflush(resources->netRecvComm, subCount, ptrs, sizes, mhandles, subGroup->requests+(step%NCCL_STEPS)));
              if (once) {
                once = false;
                INFO(NCCL_INIT, "%s: issued GDR flush", __func__);
              }
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0 && !eager) return ncclSuccess;

    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs+s;
      if (subGroup->received > subGroup->transmitted) {
        uint64_t step = subGroup->transmitted;
        int done = 1;
        void* request = subGroup->requests[step%NCCL_STEPS];
        if (request) NCCLCHECK(proxyState->ncclNet->test(request, &done, NULL));
        if (done) {
          for (int i=0; i<subGroup->groupSize; i++) {
            struct ncclProxySubArgs* sub = subGroup + i;

            sub->transmitted += args->sliceSteps;
            for (uint64_t step=sub->transmitted-args->sliceSteps; step<sub->transmitted; step++) ncclProfilingRecord(args, s+i, step, ncclProxyProfileRecvGPUWait);
            if (step < sub->nsteps) {
              __sync_synchronize();
              struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
              volatile uint64_t* recvTail = resources->gdcSync ? resources->gdcSync : &resources->recvMem->tail;
              if (sub->reg) {
                // We may have added more net steps, but reg operations only have a single step w.r.t. the GPU.
                if (sub->transmitted == sub->nsteps) *recvTail = sub->base + args->sliceSteps;
              } else
                *recvTail = sub->base + sub->transmitted;
              if (resources->gdcSync) wc_store_fence(); // Flush out WC write
            }
          }
          args->idle = 0;
        }
      }
    }
    if (args->idle == 0 && !eager) return ncclSuccess;

    for (int s=0; s<args->nsubs; s+=args->subs[s].groupSize) {
      struct ncclProxySubArgs* subGroup = args->subs+s;
      for (int i=0; i<subGroup->groupSize; i++) {
        struct ncclProxySubArgs* sub = subGroup + i;
        if (sub->done == sub->nsteps) continue;
        if (sub->transmitted > sub->done) {
          struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
          volatile uint64_t* sendHead = &resources->sendMem->head;
          uint64_t done = sub->reg ? sub->base + sub->nsteps : *sendHead;
          while (done > sub->base + sub->done &&
              // LL and LL128 can acknowledge 0-bytes send before they even happen. Don't go past what we transmitted.
              sub->transmitted > sub->done) {
            if (subGroup->recvRequestsCache[sub->done%NCCL_STEPS]) {
              // the multirecv requests are only cached in the first sub.
              if (proxyState->ncclNet->irecvConsumed)
                NCCLCHECK(proxyState->ncclNet->irecvConsumed(resources->netRecvComm, subGroup->recvRequestsSubCount, subGroup->recvRequestsCache[sub->done%NCCL_STEPS]));
              subGroup->recvRequestsCache[sub->done%NCCL_STEPS] = NULL;
            }
            sub->done += args->sliceSteps;
            for (uint64_t step=sub->done-args->sliceSteps; step<sub->done; step++) ncclProfilingRecord(args, s+i, step, ncclProxyProfileEnd);
            args->idle = 0;
            if (sub->done == sub->nsteps) {
              struct recvNetResources* resources = (struct recvNetResources*) (sub->connection->transportResources);
              if (sub->reg && sub->nbytes > 0) {
                NCCLCHECK(proxyState->ncclNet->deregMr(resources->netRecvComm, sub->mhandle));
              }
              if (sub->fcTracked) {
                NCCLCHECK(ncclFlowControlRemoveFlow(
                    proxyState->recvFlowControl, resources, args->opCount));
                fcFlushRateUpdates(resources);
              }
              args->done++;
              break;
            }
          }
        }
      }
    }
    if (args->done == args->nsubs) {
      args->state = ncclProxyOpNone;
      if(progressOp)rxccProgress.ops.erase(args);
    }
  }
  return ncclSuccess;
}

struct ncclTransport netTransport = {
  "NET",
  canConnect,
  { sendSetup, sendConnect, sendFree, proxySharedInit, sendProxySetup, sendProxyConnect, sendProxyFree, sendProxyProgress, NULL },
  { recvSetup, recvConnect, recvFree, proxySharedInit, recvProxySetup, recvProxyConnect, recvProxyFree, recvProxyProgress, NULL }
};
