#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?usage: $0 <native|custom> <test> [none|split-expression]}"
TEST="${2:-all_reduce_perf}"
SPLIT="${3:-none}"

source /home/xujing/guard/dtk-env.sh

HOSTS="${HOSTS:-node168,node170}"
MIN_BYTES="${MIN_BYTES:-8M}"
MAX_BYTES="${MAX_BYTES:-512M}"
STEP_FACTOR="${STEP_FACTOR:-2}"
ITERS="${ITERS:-20}"
WARMUP_ITERS="${WARMUP_ITERS:-5}"
CHECK_ITERS="${CHECK_ITERS:-1}"
RUN_CYCLES="${RUN_CYCLES:-1}"
OUT_OF_PLACE="${OUT_OF_PLACE:-0}"
OUTPUT_FILE="${OUTPUT_FILE:-}"

case "$MODE" in
  native)
    export LD_LIBRARY_PATH="${DTKROOT}/rccl/lib:${DTKROOT}/lib:${LD_LIBRARY_PATH:-}"
    export NCCL_RECV_FC_ENABLE=0
    ;;
  custom)
    export LD_LIBRARY_PATH="/home/xujing/guard/rccl/install-flowcontrol/lib:${DTKROOT}/rccl/lib:${DTKROOT}/lib:${LD_LIBRARY_PATH:-}"
    export NCCL_RECV_FC_ENABLE="${NCCL_RECV_FC_ENABLE:-1}"
    ;;
  *)
    echo "unknown mode: ${MODE}" >&2
    exit 2
    ;;
esac

export HIP_VISIBLE_DEVICES="${AB_HIP_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export HSA_FORCE_FINE_GRAIN_PCIE="${AB_HSA_FORCE_FINE_GRAIN_PCIE:-1}"
export RCCL_USE_ROCM_SMI_LIB="${AB_RCCL_USE_ROCM_SMI_LIB:-1}"
export NCCL_SOCKET_IFNAME="${AB_NCCL_SOCKET_IFNAME:-ens61np0}"
MPI_SOCKET_IFNAME="${MPI_SOCKET_IFNAME:-10.0.1.0/16}"
export NCCL_IB_DISABLE="${AB_NCCL_IB_DISABLE:-0}"
export NCCL_IB_GID_INDEX="${AB_NCCL_IB_GID_INDEX:-3}"
export NCCL_IB_ROCE_VERSION_NUM="${AB_NCCL_IB_ROCE_VERSION_NUM:-2}"
export NCCL_IB_HCA="${AB_NCCL_IB_HCA:-=mlx5_0:1}"
export NCCL_IB_TIMEOUT="${AB_NCCL_IB_TIMEOUT:-22}"
export NCCL_IB_RETRY_CNT="${AB_NCCL_IB_RETRY_CNT:-7}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export NCCL_ALGO="${NCCL_ALGO:-Ring}"
export RCCL_ALL_TO_ALL_PIVOT_ENABLE="${RCCL_ALL_TO_ALL_PIVOT_ENABLE:-0}"

if [[ "$SPLIT" == "none" ]]; then
  unset NCCL_TESTS_SPLIT
else
  export NCCL_TESTS_SPLIT="$SPLIT"
fi

IFS=',' read -r -a nodes <<< "$HOSTS"
host_arg=""
for node in "${nodes[@]}"; do
  host_arg+="${node}:8,"
done
host_arg="${host_arg%,}"
np=$(( ${#nodes[@]} * 8 ))

exports=(
  -x PATH
  -x LD_LIBRARY_PATH
  -x HIP_VISIBLE_DEVICES
  -x HSA_FORCE_FINE_GRAIN_PCIE
  -x RCCL_USE_ROCM_SMI_LIB
  -x NCCL_SOCKET_IFNAME
  -x NCCL_IB_DISABLE
  -x NCCL_IB_GID_INDEX
  -x NCCL_IB_ROCE_VERSION_NUM
  -x NCCL_IB_HCA
  -x NCCL_IB_TIMEOUT
  -x NCCL_IB_RETRY_CNT
  -x NCCL_DEBUG
  -x NCCL_ALGO
  -x RCCL_ALL_TO_ALL_PIVOT_ENABLE
  -x NCCL_RECV_FC_ENABLE
)

optional_exports=(
  NCCL_TESTS_SPLIT
  NCCL_RECV_FC_BW_GBS
  NCCL_RECV_FC_RANK_SHARE
  NCCL_RECV_FC_MAX_CONCURRENT
  NCCL_RECV_FC_QUOTA_MB
  NCCL_RECV_FC_BDP_BYTES
  NCCL_RECV_FC_PROACTIVE_RELEASE
  NCCL_RECV_FC_BASE_RTT_US
  NCCL_RECV_FC_RATE_HYSTERESIS_PCT
  NCCL_RECV_FC_QUOTA_RTT_MULTIPLIER
  NCCL_RECV_FC_DEBUG
  NCCL_RECV_FC_COLLECTIVE_ENABLE
  NCCL_RECV_FC_MIN_BYTES
  NCCL_NCHANNELS_PER_PEER
  NCCL_NCHANNELS_PER_NET_PEER
  NCCL_MIN_P2P_NCHANNELS
  NCCL_MAX_P2P_NCHANNELS
  NCCL_P2P_PXN_LEVEL
)
for name in "${optional_exports[@]}"; do
  if [[ -v "$name" ]]; then exports+=(-x "$name"); fi
done

cmd=(
  mpirun -np "$np"
  -H "$host_arg"
  --map-by ppr:8:node
  --bind-to none
  --mca btl_tcp_if_include "$MPI_SOCKET_IFNAME"
  --mca oob_tcp_if_include "$MPI_SOCKET_IFNAME"
  "${exports[@]}"
  "/home/xujing/guard/rccl-tests/build/${TEST}"
  -b "$MIN_BYTES"
  -e "$MAX_BYTES"
  -f "$STEP_FACTOR"
  -g 1
  -n "$ITERS"
  -w "$WARMUP_ITERS"
  -N "$RUN_CYCLES"
  -c "$CHECK_ITERS"
  -O "$OUT_OF_PLACE"
)

if [[ -n "$OUTPUT_FILE" ]]; then
  "${cmd[@]}" 2>&1 | tee "$OUTPUT_FILE"
else
  "${cmd[@]}"
fi
