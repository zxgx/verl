#!/usr/bin/env bash

python -m verl.model_merger merge \
    --backend fsdp \
    --local_dir /mnt/hdfs/__MERLIN_USER_DIR__/drafter_warmup/qwen3_5_35b_a3b_mtp_e2e_tv/global_step_3000 \
    --target_dir checkpoints/drafter_warmup/qwen3_5_35b_a3b_mtp_e2e_tv/merged_model/global_step_3000
