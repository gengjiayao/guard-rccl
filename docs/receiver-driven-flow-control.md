# Receiver-driven flow control

This branch adds receiver-driven rate allocation for RCCL network traffic.
The receiver divides a NIC budget among active senders and sends rate updates
over a per-connection control stream. The sender enforces the rate with a token
bucket.

## Optimizations

- P2P Send/Recv and large Ring AllReduce network operations can use flow
  control.
- Bandwidth is shared by sender rank first, then among that sender's channels.
- Rate-update hysteresis and an RTT-aware quota reduce control-message churn.
- BDP-sized flows can bypass token accounting and avoid per-step clock reads.
- Small operations use a configurable fast path.
- AllToAll and AllToAllv use rank-rotated peer ordering for communicators with
  at most 16 ranks, avoiding synchronized incast. Larger communicators retain
  RCCL's original P2P ordering.

## Configuration

Flow control is disabled by default.

```bash
export NCCL_RECV_FC_ENABLE=1
export NCCL_RECV_FC_COLLECTIVE_ENABLE=1
export NCCL_RECV_FC_MIN_BYTES=$((8 * 1024 * 1024))
export NCCL_RECV_FC_RANK_SHARE=8
```

Important optional settings:

- `NCCL_RECV_FC_BW_GBS`: explicit per-proxy bandwidth budget in GiB/s.
- `NCCL_RECV_FC_MAX_CONCURRENT`: maximum active flows per NIC.
- `NCCL_RECV_FC_QUOTA_MB`: minimum DRR quota.
- `NCCL_RECV_FC_BDP_BYTES`: flows at or below this size bypass pacing.
- `NCCL_RECV_FC_PROACTIVE_RELEASE`: release near-complete flows early.
- `NCCL_RECV_FC_RATE_HYSTERESIS_PCT`: relative rate-update threshold.
- `NCCL_RECV_FC_QUOTA_RTT_MULTIPLIER`: RTT multiplier for adaptive quota.

## Performance validation

Tests used 128 MiB messages, 400G RoCE, eight GPUs per node, and the
out-of-place rccl-tests path. Correctness checks reported zero errors.

Two nodes:

- Eight concurrent Ring AllReduce groups: native median bus bandwidth was
  0.76 GB/s; optimized median was 0.91 GB/s, approximately 20% higher.
- One 16-rank AllToAll communicator: native median bus bandwidth was
  1.29 GB/s; optimized median was 1.67 GB/s, approximately 29% higher.

Four nodes:

- Eight concurrent Ring AllReduce groups: 0.896 GB/s native and
  0.915 GB/s optimized.
- Eight concurrent four-rank AllToAll groups: 0.883 GB/s native and
  1.150 GB/s optimized, approximately 30% higher.

The custom RCCL baseline differs from the preinstalled RCCL build, so the
AllReduce delta cannot be attributed solely to flow control. A single 32-rank
AllToAll communicator also remains slower on this source baseline; the measured
AllToAll gain applies to the targeted multi-flow congestion workloads.

## Reproducing the A/B test

`tools/run-flowcontrol-ab.sh` switches between the preinstalled and custom
RCCL libraries while keeping the test binary and network settings constant.

```bash
# Native, eight concurrent groups
OUT_OF_PLACE=1 RUN_CYCLES=5 MIN_BYTES=128M MAX_BYTES=128M \
  tools/run-flowcontrol-ab.sh native all_reduce_perf "MOD 8"

# Custom collective flow control
NCCL_RECV_FC_COLLECTIVE_ENABLE=1 NCCL_RECV_FC_RANK_SHARE=8 \
  OUT_OF_PLACE=1 RUN_CYCLES=5 MIN_BYTES=128M MAX_BYTES=128M \
  tools/run-flowcontrol-ab.sh custom all_reduce_perf "MOD 8"
```
