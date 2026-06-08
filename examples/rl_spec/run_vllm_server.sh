#!/bin/bash

export NCCL_DEBUG=WARN

vllm serve \
    /mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B --served-model-name Qwen/Qwen3.5-35B-A3B \
    --tensor-parallel-size 8 --enable-expert-parallel \
    --max-model-len 262144 --reasoning-parser qwen3 \
    --speculative-config '{"method": "dflash", "model": "z-lab/Qwen3.5-35B-A3B-DFlash", "num_speculative_tokens": 15}' \
    --attention-backend flash_attn \
    --max-num-batched-tokens 32768 
