#!/usr/bin/env bash
set -xeuo pipefail

# ===================================== Reproducibility =====================================
# Single base seed for the run's randomness: data order, rollout sampling and (where
# enabled) DFlash anchor selection. Two runs sharing this seed draw the same prompts and
# the same responses, which is what makes an A/B comparison paired. Vary it to sample
# independent replicates.
seed=${seed:-42}

# ---- user-adjustable ----
data_path=${data_path:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/geo3k}
model_path=${model_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B}
usp_size=${usp_size:-8}
ep_size=${ep_size:-8}
nnodes=${nnodes:-4}

backend=fsdp2
model_engine=veomni
project_name=trial_debug
exp_name=qwen3_5_35b_a3b_mtp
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

# ===================================== MTP =====================================
mtp_train=${mtp_train:-True}
mtp_lr=${mtp_lr:-3.5e-5}
mtp_weight_decay=${mtp_weight_decay:-0.0}
mtp_loss_coef=${mtp_loss_coef:-1.0}
mtp_loss_type=${mtp_loss_type:-e2e_tv}
mtp_kl_direction=${mtp_kl_direction:-forward}
mtp_loss_backend=${mtp_loss_backend:-triton}
mtp_num_speculative_tokens=${mtp_num_speculative_tokens:-5}
mtp_loss_decay_gamma=${mtp_loss_decay_gamma:-}
mtp_max_num_batched_tokens=${mtp_max_num_batched_tokens:-32768}
# ===================================== Data/Model =====================================
train_files=$data_path/train.parquet
test_files=$data_path/test.parquet

actor_model_path=$model_path

max_prompt_length=$((1024 * 1))
max_response_length=$((1024 * 2))

train_batch_size=128
ppo_mini_batch_size=32
n_resp_per_prompt=8
n_resp_per_prompt_val=1

use_remove_padding=True
use_dynamic_bsz=False

# ===================================== Training =====================================
actor_max_token_len_per_gpu=$(((max_prompt_length + max_response_length) * 8))
ppo_micro_batch_size_per_gpu=1

# VeOmni config
ACTOR_VEOMNI_CONFIG="
    actor_rollout_ref.actor.veomni.param_offload=True \
    actor_rollout_ref.actor.veomni.optimizer_offload=True \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=$usp_size \
    actor_rollout_ref.actor.veomni.expert_parallel_size=$ep_size \
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2 \
    actor_rollout_ref.actor.veomni.moe_implementation=fused_triton"

# MTP config
MTP_CONFIG="
    actor_rollout_ref.model.mtp.enable=True \
    actor_rollout_ref.model.mtp.enable_train=$mtp_train \
    actor_rollout_ref.model.mtp.enable_rollout=True \
    actor_rollout_ref.model.mtp.lr=$mtp_lr \
    actor_rollout_ref.model.mtp.weight_decay=$mtp_weight_decay \
    actor_rollout_ref.model.mtp.loss_coef=$mtp_loss_coef \
    actor_rollout_ref.model.mtp.loss_type=$mtp_loss_type \
    actor_rollout_ref.model.mtp.kl_direction=$mtp_kl_direction \
    actor_rollout_ref.model.mtp.loss_backend=$mtp_loss_backend \
    actor_rollout_ref.model.mtp.method=mtp \
    actor_rollout_ref.model.mtp.num_speculative_tokens=$mtp_num_speculative_tokens"
# Optional per-depth loss decay for multi-step MTP.
if [ -n "$mtp_loss_decay_gamma" ]; then
    MTP_CONFIG="$MTP_CONFIG actor_rollout_ref.model.mtp.loss_decay_gamma=$mtp_loss_decay_gamma"
fi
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
ACTOR_CONFIG="$ACTOR_CONFIG $ACTOR_VEOMNI_CONFIG $MTP_CONFIG"

# ===================================== Inference =====================================
rollout_name=vllm
infer_tp=8
infer_dp=1
infer_ep=8
gpu_memory_utilization=0.6

ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.seed=${seed} \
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

MTP_ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.max_num_batched_tokens=$mtp_max_num_batched_tokens \
    actor_rollout_ref.rollout.disable_log_stats=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.mamba_cache_mode=align"
ROLLOUT_CONFIG="$ROLLOUT_CONFIG $MTP_ROLLOUT_CONFIG"
########################### parameter arrays ###########################

CONFIG=(
    --config-path=./config
    --config-name=$CONFIG_NAME
)

DATA=(
    data.seed=${seed}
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
    trainer.total_training_steps=100
)

EXTRA=(
    model_engine=$model_engine
    $ACTOR_CONFIG
    $ROLLOUT_CONFIG
)

########################### launch ###########################
python -m verl.trainer.main_ppo \
    "${CONFIG[@]}" \
    "${DATA[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "$@"
