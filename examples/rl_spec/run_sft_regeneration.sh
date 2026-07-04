#!/usr/bin/env bash
# This script is the entrypoint script for merlin jobs.
# Per-node serving variant: each node runs its own vLLM (TP=8, no cross-node DP/EP).
# rank 0 also runs the regen client, fanning requests to all per-node servers.

set -euo pipefail
export MODEL_PATH=/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B

# --- per-node-serving topology --------------------------------------------
# Force run_vllm_server.sh into its single-node branch on every node:
# DP_SIZE = NNODES * DP_PER_NODE = 1 * 1 = 1, so the script will NOT add
# --data-parallel-* or --headless. Every node ends up running an independent
# `vllm serve` with TP=8, listening on $API_PORT.
ORIG_NNODES="${ARNOLD_WORKER_NUM:-${NNODES:-1}}"
ORIG_NODE_RANK="${ARNOLD_ID:-${NODE_RANK:-0}}"
export NNODES=1
export NODE_RANK=0
export TP_SIZE=8
export DP_PER_NODE=1

API_PORT="${API_PORT:-8000}"
POLL_SEC="${POLL_SEC:-5}"

NEMOTRON_PATH="${NEMOTRON_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/Nemotron-Post-Training-Dataset-v2}"
CODEALPACA_PATH="${CODEALPACA_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/CodeAlpaca-20K}"
OUTPUT_PATH="${OUTPUT_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/reproduced-dflash-dataset-regen-qwen3_5_35b-a3b-thinking}"
REGEN_MODEL="${REGEN_MODEL:-model}"
REGEN_CONCURRENCY="${REGEN_CONCURRENCY:-2048}"
REGEN_TIMEOUT="${REGEN_TIMEOUT:-3600.0}"

# rank 0 launches its local vLLM, waits for ALL nodes' vLLM to be ready,
# then runs the regen client. rank>0 just keeps its local vLLM alive.
is_worker() { (( ORIG_NNODES > 1 && ORIG_NODE_RANK > 0 )); }

echo "Node ${ORIG_NODE_RANK}/${ORIG_NNODES}: launching local vLLM (TP=${TP_SIZE}, no DP, no EP)..."
ARNOLD_WORKER_NUM= \
ARNOLD_ID= \
ARNOLD_WORKER_0_HOST= \
ARNOLD_PORT_0= \
MASTER_ADDR=127.0.0.1 \
NNODES=1 \
NODE_RANK=0 \
TP_SIZE=4 \
DP_PER_NODE=2 \
bash "examples/rl_spec/run_vllm_server.sh" \
  --reasoning-parser qwen3 \
  --served-model-name model \
  --gpu-memory-utilization 0.90 \
  --enable-expert-parallel \
  --host "::" \
  "$@" &
VLLM_PID=$!
trap 'kill "${VLLM_PID}" 2>/dev/null; wait "${VLLM_PID}" 2>/dev/null' EXIT

if is_worker; then
  # Worker nodes: stay alive until the local vLLM exits (rank 0 will SIGTERM
  # the whole job when client finishes, which tears down this pod too).
  wait "${VLLM_PID}"
  exit $?
fi

# ---- rank 0 only --------------------------------------------------------
# Build the per-node server URL list from Arnold-injected env vars.
# IPv6 literals must be bracketed in URLs: http://[240e:...]:8000 .
format_http_endpoint() {
  local host="$1"
  local port="$2"

  # Strip a possible URI scheme if the platform ever injects one.
  host="${host#http://}"
  host="${host#https://}"

  if [[ "${host}" == \[*\] ]]; then
    echo "http://${host}:${port}"
  elif [[ "${host}" == *:* ]]; then
    echo "http://[${host}]:${port}"
  else
    echo "http://${host}:${port}"
  fi
}

SERVERS=()
for ((i=0; i<ORIG_NNODES; i++)); do
  host_var="ARNOLD_WORKER_${i}_HOST"
  host="${!host_var:-}"
  if [[ -z "${host}" ]]; then
    echo "Missing ${host_var}; falling back to localhost for node ${i}" >&2
    host="127.0.0.1"
  fi
  SERVERS+=("$(format_http_endpoint "${host}" "${API_PORT}")")
done
SERVERS_CSV="$(IFS=,; echo "${SERVERS[*]}")"
echo "Per-node vLLM endpoints: ${SERVERS_CSV}"

# Wait until EVERY node's /v1/models is reachable. Abort if our local vLLM dies.
wait_one() {
  local url="$1"
  until curl -sf "${url}/v1/models" >/dev/null; do
    kill -0 "${VLLM_PID}" 2>/dev/null || { echo "local vLLM exited before all servers ready" >&2; exit 1; }
    sleep "${POLL_SEC}"
  done
  echo "ready: ${url}"
}
for url in "${SERVERS[@]}"; do
  wait_one "${url}"
done
echo "All ${#SERVERS[@]} vLLM servers are ready."

python examples/rl_spec/build_dflash_dataset.py \
  --nemotron_post_training_dataset_v2_path "${NEMOTRON_PATH}" \
  --codealpaca_20k_path "${CODEALPACA_PATH}" \
  --openai_compatible_servers "${SERVERS_CSV}" \
  --regen_model "${REGEN_MODEL}" \
  --regen_concurrency "${REGEN_CONCURRENCY}" \
  --regen_timeout "${REGEN_TIMEOUT}" \
  --regen-generation-config '{
      "enable_thinking": true,
      "max_tokens": 32768
  }' \
  --output_path "${OUTPUT_PATH}"
