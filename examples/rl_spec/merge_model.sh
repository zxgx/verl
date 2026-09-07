#!/usr/bin/env bash
set -xeuo pipefail

local_dir=${local_dir:-/mnt/hdfs/__MERLIN_USER_DIR__/target_sft/qwen3_5_35b_a3b/global_step_1000}
target_dir=${target_dir:-checkpoints/qwen3_5_35b_a3b_sft_step1000}

python -m verl.model_merger merge \
    --backend fsdp \
    --no-save-original-format \
    --local_dir "$local_dir" \
    --target_dir "$target_dir"
