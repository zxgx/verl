#!/usr/bin/env bash
# Demo: GRPO training of Qwen3.5-4B using VeOmniEngine + vLLM rollout, with
# an integrated DFlash speculative-decoding draft trained on-policy alongside the
# base policy. The DFlash draft is gradient-isolated from the base model and its
# weights are exported / live-synced into the vLLM DFlash drafter.
#
# This mirrors run_qwen3_5_4b_veomni.sh; the ONLY differences are the DFlash
# add-on (the DFlash section + DFLASH_CONFIG below, and usp_size=1 which the
# DFlash branch requires in Phase 1).
#
# Environment:
#   - transformers==5.3.0
#   - vllm (with DFlash speculative decoding support)
#   - veomni==0.1.9a1
# Notes:
#   - Phase 1 requires ulysses_parallel_size=1 for the DFlash branch.
#   - dflash.draft_model_path must point to a directory containing the draft
#     config.json (with a dflash_config block). Weights are optional (warm-start);
#     when absent the draft is randomly initialized and trained from scratch.

set -xeuo pipefail
export PYDEVD_WARN_SLOW_RESOLVE_TIMEOUT=100000000000000
# ---- user-adjustable ----
data_path=${data_path:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/geo3k}
model_path=${model_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B}
# DFlash draft model directory (config.json [+ optional SFT weights]).
dflash_draft_path=${dflash_draft_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B-DFlash}
usp_size=${usp_size:-4}  # Phase 1: DFlash requires sp=1
nnodes=${nnodes:-1}

backend=fsdp2
model_engine=veomni
project_name=rl_spec
exp_name=qwen3_5_4b_dflash_debug
export NCCL_DEBUG=WARN

# ===================================== Algorithm =====================================
adv_estimator=grpo
loss_mode=gspo

# reference policy
use_kl_in_reward=False
kl_coef=0.001
use_kl_loss=False
kl_loss_coef=0.001

clip_ratio_low=3e-4
clip_ratio_high=4e-4

actor_lr=1e-6
critic_lr=2e-6
gae_gamma=1.0
gae_lam=0.95
critic_warmup=0

# ===================================== DFlash =====================================
dflash_block_size=${dflash_block_size:-16}
dflash_num_anchors=${dflash_num_anchors:-256}
dflash_lr=${dflash_lr:-6e-4}
dflash_loss_decay_gamma=${dflash_loss_decay_gamma:-7.0}
# vLLM rollout spec-decoding knobs (match the recommended config in
# https://github.com/z-lab/dflash). The base model predicts the first token, so
# vLLM only drafts block_size-1 tokens => num_speculative_tokens = block_size - 1.
dflash_num_speculative_tokens=${dflash_num_speculative_tokens:-$((dflash_block_size - 1))}
dflash_max_num_batched_tokens=${dflash_max_num_batched_tokens:-32768}
dflash_attention_backend=${dflash_attention_backend:-flash_attn}

# ===================================== Data/Model =====================================
train_files=$data_path/train.parquet
test_files=$data_path/test.parquet

actor_model_path=$model_path

max_prompt_length=$((1024 * 1))
max_response_length=$((1024 * 2))

train_batch_size=8
ppo_mini_batch_size=4
n_resp_per_prompt=8
n_resp_per_prompt_val=1

use_remove_padding=True
use_dynamic_bsz=False

# ===================================== Training =====================================
actor_max_token_len_per_gpu=$(((max_prompt_length + max_response_length) * 8))
ppo_micro_batch_size_per_gpu=2

# VeOmni config
ACTOR_VEOMNI_CONFIG="
    actor_rollout_ref.actor.veomni.param_offload=True \
    actor_rollout_ref.actor.veomni.optimizer_offload=True \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=$usp_size \
    actor_rollout_ref.actor.veomni.expert_parallel_size=1 \
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2"

# DFlash config (model-level; the rollout inherits via oc.select)
DFLASH_CONFIG="
    actor_rollout_ref.model.dflash.enable=True \
    actor_rollout_ref.model.dflash.enable_train=True \
    actor_rollout_ref.model.dflash.enable_rollout=True \
    actor_rollout_ref.model.dflash.draft_model_path=$dflash_draft_path \
    actor_rollout_ref.model.dflash.block_size=$dflash_block_size \
    actor_rollout_ref.model.dflash.num_anchors=$dflash_num_anchors \
    actor_rollout_ref.model.dflash.loss_decay_gamma=$dflash_loss_decay_gamma \
    actor_rollout_ref.model.dflash.lr=$dflash_lr \
    actor_rollout_ref.model.dflash.num_speculative_tokens=$dflash_num_speculative_tokens"
# ---- end user-adjustable ----

# ---- no user adjustment needed below ----
# Actor model config
ACTOR_CONFIG="
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.model.path=$actor_model_path \
    actor_rollout_ref.model.use_remove_padding=$use_remove_padding \
    actor_rollout_ref.actor.use_kl_loss=$use_kl_loss \
    actor_rollout_ref.actor.kl_loss_coef=$kl_loss_coef \
    actor_rollout_ref.actor.clip_ratio_low=$clip_ratio_low \
    actor_rollout_ref.actor.clip_ratio_high=$clip_ratio_high \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.policy_loss.loss_mode=${loss_mode} \
    actor_rollout_ref.actor.use_dynamic_bsz=$use_dynamic_bsz \
    actor_rollout_ref.actor.ppo_mini_batch_size=$ppo_mini_batch_size \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_max_token_len_per_gpu} \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu"

CONFIG_NAME=ppo_trainer
ACTOR_CONFIG="$ACTOR_CONFIG $ACTOR_VEOMNI_CONFIG $DFLASH_CONFIG"

# ===================================== Inference =====================================
rollout_name=vllm
infer_tp=1
infer_dp=1
infer_ep=1
gpu_memory_utilization=0.8

ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.name=$rollout_name \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.data_parallel_size=$infer_dp \
    actor_rollout_ref.rollout.expert_parallel_size=$infer_ep \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False"

    #  \
    # actor_rollout_ref.rollout.disable_log_stats=False \
    # actor_rollout_ref.rollout.prometheus.enable=True \
    # actor_rollout_ref.rollout.prometheus.port=9090
# DFlash rollout add-on: speculative decoding needs a larger token budget for the
# extra draft slots (otherwise vLLM rejects the config with a negative
# max_num_scheduled_tokens), and the recommended attention backend is flash_attn.
DFLASH_ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.max_num_batched_tokens=$dflash_max_num_batched_tokens \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=$dflash_attention_backend"
ROLLOUT_CONFIG="$ROLLOUT_CONFIG $DFLASH_ROLLOUT_CONFIG"


########################### parameter arrays ###########################

CONFIG=(
    --config-path=./config
    --config-name=$CONFIG_NAME
)

DATA=(
    algorithm.adv_estimator=$adv_estimator
    algorithm.use_kl_in_reward=$use_kl_in_reward
    algorithm.kl_ctrl.kl_coef=$kl_coef
    algorithm.gamma=$gae_gamma
    algorithm.lam=$gae_lam
    data.train_files="$train_files"
    data.val_files="$test_files"
    data.return_raw_chat=True
    data.train_batch_size=$train_batch_size
    data.max_prompt_length=$max_prompt_length
    data.max_response_length=$max_response_length
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=64
    data.truncation='error'
)

TRAINER=(
    trainer.critic_warmup=$critic_warmup
    trainer.logger=['console','wandb']
    trainer.project_name=$project_name
    trainer.experiment_name=$exp_name
    trainer.n_gpus_per_node=8
    trainer.nnodes=$nnodes
    trainer.val_before_train=False
    trainer.log_val_generations=100
    trainer.save_freq=-1
    trainer.test_freq=10
    trainer.total_epochs=10
    trainer.total_training_steps=20
)

EXTRA=(
    model_engine=$model_engine
    $ACTOR_CONFIG
    $ROLLOUT_CONFIG
)

########################### launch ###########################
start_time=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs

python -m verl.trainer.main_ppo \
    "${CONFIG[@]}" \
    "${DATA[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "$@" 2>&1 | tee logs/qwen3_5-4b-dflash-${start_time}.log
