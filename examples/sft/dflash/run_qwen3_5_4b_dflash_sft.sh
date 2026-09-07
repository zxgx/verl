#!/usr/bin/env bash
# SFT the DFlash diffusion drafter from scratch (or warm-started) with a chosen
# supervision loss (ce / kl / tv / e2e_tv).
#
# This is the *offline drafter-SFT* stage that precedes RL co-training: the base
# verifier is FROZEN (dflash.freeze_base=True) and only the draft is trained, so
# the resulting drafter carries no objective-specific prior from the official
# (CE-trained) checkpoint. The exported drafter feeds the co-train via
# dflash.draft_model_path.
#
# Engine: defaults to **veomni** (same engine as the RL co-train; required for MoE
# expert parallelism). Set ENGINE=fsdp for a veomni-free dense run (no EP); FSDP
# requires strategy fsdp2 (the draft is attached after wrapping via in-place
# fully_shard). The DFlash draft loss is added on top of the (no-grad, frozen-base)
# SFT loss inside the engine -- watch actor/dflash/* metrics.
#
# Examples:
#   # CE drafter SFT (default), veomni, 8 GPUs, from scratch
#   bash run_qwen3_5_4b_dflash_sft.sh 8 /tmp/dflash-sft-ce
#
#   # TV drafter SFT (acceptance-optimal objective)
#   DFLASH_LOSS_TYPE=tv EXPERIMENT_NAME=dflash-sft-tv \
#     bash run_qwen3_5_4b_dflash_sft.sh 8 /tmp/dflash-sft-tv
#
#   # MoE base (Qwen3.5-35B-A3B) with expert parallel = 8
#   MODEL_PATH=/path/Qwen3.5-35B-A3B EP_SIZE=8 SP_SIZE=2 \
#     bash run_qwen3_5_4b_dflash_sft.sh 8 /tmp/dflash-sft-moe
#
#   # Dense local test without veomni
#   ENGINE=fsdp bash run_qwen3_5_4b_dflash_sft.sh 8 /tmp/dflash-sft-fsdp

set -xeuo pipefail

if [ "$#" -lt 2 ]; then
    echo "Usage: run_qwen3_5_4b_dflash_sft.sh <nproc_per_node> <save_path> [extra hydra overrides...]"
    exit 1
fi

nproc_per_node=$1
save_path=$2
shift 2

# ---- user-adjustable ----
ENGINE=${ENGINE:-veomni}            # veomni (MoE + expert parallel) | fsdp (dense, no EP)
MODEL_PATH=${MODEL_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B}
# Directory with the DFlash draft config.json (a `dflash_config` block defining
# block_size / mask_token_id / target_layer_ids). Weights are OPTIONAL: with none
# present the draft is randomly initialized ("from scratch"); to warm-start, point
# this at a directory that also contains the draft weights.
DFLASH_DRAFT_PATH=${DFLASH_DRAFT_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B-DFlash}

TRAIN_FILES=${TRAIN_FILES:-$HOME/data/gsm8k/train.parquet}
VAL_FILES=${VAL_FILES:-$HOME/data/gsm8k/test.parquet}

# Dataset: ConversationSFTDataset (thinking-aware, whole-conversation render; honors
# the per-message loss_mask and drops truncated reasoning-only rows). Mirrors the MTP
# warmup wiring. MAX_LENGTH caps the packed sequence (truncation=right); for the long
# 27B "thinking" rollouts raise it to cover more of the response if memory allows.
MAX_LENGTH=${MAX_LENGTH:-4096}
ENABLE_THINKING=${ENABLE_THINKING:-True}   # render embedded <think> reasoning (thinking dataset)
# DROP_TRUNCATED defaults to True inside ConversationSFTDataset; to keep the
# reasoning-only rows pass +data.drop_truncated=False as an extra override.

SP_SIZE=${SP_SIZE:-1}               # ulysses sequence parallel
EP_SIZE=${EP_SIZE:-1}               # expert parallel (veomni only; >1 for MoE)
# CPU-offload of params / optimizer state (veomni). Defaults True (needed for large
# MoE bases). For a dense frozen-base run that fits in GPU memory (e.g. 27B on H100)
# set both False: keeping the frozen base resident avoids a per-microbatch CPU<->GPU
# param shuffle that otherwise dominates step time (~8x slowdown observed on 27B).
PARAM_OFFLOAD=${PARAM_OFFLOAD:-True}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-True}
MICRO_BATCH_SIZE_PER_GPU=${MICRO_BATCH_SIZE_PER_GPU:-2}
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-32}
BASE_LR=${BASE_LR:-1e-6}            # base is frozen; only sizes the (unused) base group
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-null}

# DFlash drafter hyper-parameters.
DFLASH_LOSS_TYPE=${DFLASH_LOSS_TYPE:-ce}             # ce | kl | tv | e2e_tv
DFLASH_KL_DIRECTION=${DFLASH_KL_DIRECTION:-forward}
DFLASH_LOSS_BACKEND=${DFLASH_LOSS_BACKEND:-chunked}  # chunked (portable) | triton (faster) | torch
DFLASH_SP_MODE=${DFLASH_SP_MODE:-cfp}                # cfp | usp | ring | split_kv -- see examples/rl_spec/README.md
DFLASH_BLOCK_SIZE=${DFLASH_BLOCK_SIZE:-16}
DFLASH_NUM_ANCHORS=${DFLASH_NUM_ANCHORS:-512}
DFLASH_LR=${DFLASH_LR:-6e-4}
DFLASH_LOSS_DECAY_GAMMA=${DFLASH_LOSS_DECAY_GAMMA:-7.0}

PROJECT_NAME=${PROJECT_NAME:-rl_spec_dflash_sft}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-qwen3_5_4b_dflash_sft_${DFLASH_LOSS_TYPE}}
# ---- end user-adjustable ----

if [ "${ENGINE}" = "veomni" ]; then
    ENGINE_ARGS=(
        engine=veomni
        optim=veomni
        engine.param_offload=${PARAM_OFFLOAD}
        engine.optimizer_offload=${OPTIMIZER_OFFLOAD}
        engine.enable_full_shard=True
        engine.ulysses_parallel_size="${SP_SIZE}"
        engine.expert_parallel_size="${EP_SIZE}"
        engine.attn_implementation=flash_attention_2
        engine.moe_implementation=fused
    )
elif [ "${ENGINE}" = "fsdp" ]; then
    ENGINE_ARGS=(
        engine=fsdp
        optim=fsdp
        engine.strategy=fsdp2
        engine.ulysses_sequence_parallel_size="${SP_SIZE}"
    )
else
    echo "ENGINE must be 'veomni' or 'fsdp', got '${ENGINE}'"; exit 1
fi

DFLASH_CONFIG=(
    model.dflash.enable=true
    model.dflash.enable_train=true
    model.dflash.enable_rollout=false
    +model.dflash.freeze_base=true
    model.dflash.draft_model_path="${DFLASH_DRAFT_PATH}"
    model.dflash.loss_type="${DFLASH_LOSS_TYPE}"
    model.dflash.kl_direction="${DFLASH_KL_DIRECTION}"
    model.dflash.loss_backend="${DFLASH_LOSS_BACKEND}"
    model.dflash.sp_mode="${DFLASH_SP_MODE}"
    model.dflash.block_size="${DFLASH_BLOCK_SIZE}"
    model.dflash.num_anchors="${DFLASH_NUM_ANCHORS}"
    model.dflash.loss_decay_gamma="${DFLASH_LOSS_DECAY_GAMMA}"
    model.dflash.lr="${DFLASH_LR}"
)

# Multi-node aware: NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT are read from the
# environment (set by the launcher or the cluster); the defaults give a single-node
# run. nproc_per_node is the number of GPUs per node.
torchrun \
    --nnodes="${NNODES:-1}" \
    --node_rank="${NODE_RANK:-0}" \
    --master_addr="${MASTER_ADDR:-localhost}" \
    --master_port="${MASTER_PORT:-29500}" \
    --nproc_per_node="${nproc_per_node}" \
    -m verl.trainer.sft_trainer \
    data.train_files="${TRAIN_FILES}" \
    data.val_files="${VAL_FILES}" \
    data.custom_cls.path=pkg://verl.utils.dataset.conversation_sft_dataset \
    data.custom_cls.name=ConversationSFTDataset \
    data.messages_key=messages \
    data.enable_thinking_default="${ENABLE_THINKING}" \
    data.max_length="${MAX_LENGTH}" \
    data.truncation=right \
    data.pad_mode=no_padding \
    data.micro_batch_size_per_gpu="${MICRO_BATCH_SIZE_PER_GPU}" \
    data.train_batch_size="${TRAIN_BATCH_SIZE}" \
    optim.lr="${BASE_LR}" \
    "${ENGINE_ARGS[@]}" \
    model.path="${MODEL_PATH}" \
    model.use_remove_padding=true \
    model.enable_gradient_checkpointing=false \
    "${DFLASH_CONFIG[@]}" \
    trainer.default_local_dir="${save_path}" \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name="${EXPERIMENT_NAME}" \
    trainer.logger='["console","wandb"]' \
    trainer.total_epochs="${TOTAL_EPOCHS}" \
    trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
    trainer.save_freq=-1 \
    "$@"
