#!/usr/bin/env bash
set -euo pipefail

API_PORT="${API_PORT:-8000}"
ENDPOINT="http://localhost:${API_PORT}"
HEALTH_CHECK_INTERVAL_SEC="${HEALTH_CHECK_INTERVAL_SEC:-5}"

NEMOTRON_PATH="${NEMOTRON_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/Nemotron-Post-Training-Dataset-v2}"
CODEALPACA_PATH="${CODEALPACA_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/CodeAlpaca-20K}"
OUTPUT_PATH="${OUTPUT_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/reproduced-dflash-dataset-regen-qwen3_5_35b_a3b-thinking}"
REGEN_MODEL="${REGEN_MODEL:-model}"
REGEN_CONCURRENCY="${REGEN_CONCURRENCY:-2048}"

VLLM_SERVER_PID=""

cleanup() {
  if [[ -n "${VLLM_SERVER_PID}" ]] && kill -0 "${VLLM_SERVER_PID}" 2>/dev/null; then
    echo "Stopping vLLM server (pid=${VLLM_SERVER_PID})..."
    kill "${VLLM_SERVER_PID}" 2>/dev/null || true
    wait "${VLLM_SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "Launching vLLM server in background..."
bash "examples/rl_spec/run_vllm_server.sh" "$@" &
VLLM_SERVER_PID=$!
echo "vLLM server pid=${VLLM_SERVER_PID}"

echo "Waiting for vLLM server at ${ENDPOINT}/v1/models ..."
while true; do
  if curl -sf "${ENDPOINT}/v1/models" >/dev/null; then
    echo "vLLM server is ready."
    break
  fi
  if ! kill -0 "${VLLM_SERVER_PID}" 2>/dev/null; then
    echo "vLLM server exited before becoming ready." >&2
    wait "${VLLM_SERVER_PID}" || true
    exit 1
  fi
  sleep "${HEALTH_CHECK_INTERVAL_SEC}"
done

python examples/rl_spec/build_dflash_dataset.py \
  --nemotron_post_training_dataset_v2_path "${NEMOTRON_PATH}" \
  --codealpaca_20k_path "${CODEALPACA_PATH}" \
  --openai_compatible_server "${ENDPOINT}" \
  --regen_model "${REGEN_MODEL}" \
  --regen_concurrency "${REGEN_CONCURRENCY}" \
  --regen-generation-config '{
      "enable_thinking": true
  }' \
  --output_path "${OUTPUT_PATH}"
