#!/bin/bash

# export no_proxy="*"
endpoint="http://localhost:8000"

python examples/rl_spec/build_dflash_dataset.py \
    --nemotron_post_training_dataset_v2_path /mnt/hdfs/__MERLIN_USER_DIR__/datasets/Nemotron-Post-Training-Dataset-v2 \
    --codealpaca_20k_path /mnt/hdfs/__MERLIN_USER_DIR__/datasets/CodeAlpaca-20K \
    --openai_compatible_server $endpoint \
    --regen_model model \
    --regen_concurrency 2048 \
    --regen-generation-config '{
        "enable_thinking": true
    }' \
    --output_path /mnt/hdfs/__MERLIN_USER_DIR__/datasets/reproduced-dflash-dataset-regen-qwen3_5_35b_a3b
