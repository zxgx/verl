#!/usr/bin/env bash
set -euo pipefail
set -x
export NCCL_DEBUG=WARN

MODEL_PATH="${MODEL_PATH:-/mnt/model}"

NNODES="${ARNOLD_WORKER_NUM:-${NNODES:-1}}"
NODE_RANK="${ARNOLD_ID:-${NODE_RANK:-0}}"

HEAD_ADDR="${ARNOLD_WORKER_0_HOST:-${MASTER_ADDR:-127.0.0.1}}"
DP_RPC_PORT="${ARNOLD_PORT_0:-13345}"
API_PORT="${API_PORT:-8000}"

DP_PER_NODE="${DP_PER_NODE:-1}"
TP_SIZE="${TP_SIZE:-8}"

DP_SIZE=$((NNODES * DP_PER_NODE))
DP_START_RANK=$((NODE_RANK * DP_PER_NODE))

ARGS=(
  "${MODEL_PATH}"
  --host 0.0.0.0
  --port "${API_PORT}"
  --tensor-parallel-size "${TP_SIZE}"
)

if (( DP_SIZE > 1 )); then
  ARGS+=(
    --data-parallel-size "${DP_SIZE}"
    --data-parallel-size-local "${DP_PER_NODE}"
    --data-parallel-start-rank "${DP_START_RANK}"
    --data-parallel-address "${HEAD_ADDR}"
    --data-parallel-rpc-port "${DP_RPC_PORT}"
  )
fi

if (( NNODES > 1 && NODE_RANK > 0 )); then
  ARGS+=(--headless)
fi

exec vllm serve "${ARGS[@]}" "$@"
