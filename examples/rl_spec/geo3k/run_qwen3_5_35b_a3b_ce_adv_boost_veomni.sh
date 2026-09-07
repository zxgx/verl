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
dflash_draft_path=${dflash_draft_path:-/mnt/hdfs/__MERLIN_USER_DIR__/drafter_warmup/qwen3_5_35b_a3b_dflash_ce/global_step_18744/dflash}
usp_size=${usp_size:-8}
ep_size=${ep_size:-8}
nnodes=${nnodes:-8}

seqlen_bucket_size=${seqlen_bucket_size:-1024}
total_training_steps=${total_training_steps:-500}
model_engine=veomni
project_name=geo3k_sync
exp_name=${exp_name:-35b-a3b-ce_adv_boost}
default_local_dir=${default_local_dir:-/mnt/hdfs/__MERLIN_USER_DIR__/${project_name}/${exp_name}}
export NCCL_DEBUG=WARN

# ===================================== Profiler =====================================
enable_profile=${enable_profile:-False}
profile_steps=${profile_steps:-[15,17]}
profile_ranks=${profile_ranks:-[0]}
profile_contents=${profile_contents:-[cpu,cuda,stack]}
profile_discrete=${profile_discrete:-False}
profile_save_path=${profile_save_path:-${default_local_dir}/profile}

if [[ "$enable_profile" == "True" ]]; then
    PROFILE_CONFIG="
        global_profiler.tool=torch \
        global_profiler.steps=$profile_steps \
        global_profiler.save_path=$profile_save_path \
        global_profiler.profile_continuous_steps=False \
        actor_rollout_ref.actor.profiler.enable=True \
        actor_rollout_ref.actor.profiler.all_ranks=False \
        actor_rollout_ref.actor.profiler.ranks=$profile_ranks \
        actor_rollout_ref.actor.profiler.tool_config.torch.contents=$profile_contents \
        actor_rollout_ref.actor.profiler.tool_config.torch.discrete=$profile_discrete \
        actor_rollout_ref.rollout.profiler.enable=False"
else
    PROFILE_CONFIG=""
fi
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
# The actor's schedule, restored to the cosine it ran before the flat-LR pass. A flat
# actor LR let it keep taking full-size steps after its reward saturated, and the
# drafter paid for the drift: geo3k 9B lost 13% of its rollout acceptance length over
# the last 60 steps. The drafter no longer shares this schedule -- see dflash_* below.
lr_scheduler_type=${lr_scheduler_type:-cosine}
lr_warmup_steps_ratio=${lr_warmup_steps_ratio:-0.02}
gae_gamma=1.0
gae_lam=0.95
critic_warmup=0

# ===================================== DFlash =====================================
dflash_train=${dflash_train:-True}
dflash_block_size=${dflash_block_size:-16}
dflash_num_anchors=${dflash_num_anchors:-512}
dflash_lr=${dflash_lr:-6e-5}
# The drafter's schedule is its own (verl/workers/engine/dflash_lr.py). It distills a
# target that moves every step, so it has no fixed objective to anneal onto: decaying
# to zero with the actor stops it tracking the policy. It decays onto a floor instead.
dflash_lr_scheduler_type=${dflash_lr_scheduler_type:-cosine}
dflash_lr_min=${dflash_lr_min:-5e-5}
dflash_lr_warmup_steps_ratio=${dflash_lr_warmup_steps_ratio:-0.05}
dflash_weight_decay=${dflash_weight_decay:-0.01}
dflash_loss_decay_gamma=${dflash_loss_decay_gamma:-7.0}
dflash_num_speculative_tokens=${dflash_num_speculative_tokens:-$((dflash_block_size - 1))}
dflash_draft_sample_method=${dflash_draft_sample_method:-greedy}
dflash_loss_type=${dflash_loss_type:-ce}
dflash_loss_backend=${dflash_loss_backend:-triton}
dflash_sp_mode=${dflash_sp_mode:-cfp} # cfp | usp | ring | split_kv -- see examples/rl_spec/README.md
dflash_adv_anchor_lambda=${dflash_adv_anchor_lambda:-2.0}
dflash_adv_anchor_min=${dflash_adv_anchor_min:-128}
# Allocate anchors per response token rather than per trajectory. Lower dflash_adv_anchor_min
# alongside it: a floor in anchors is what re-imposes the per-trajectory bias on short ones.
dflash_adv_anchor_length_proportional=${dflash_adv_anchor_length_proportional:-False}
# Move anchors between prompts by how contested the group is, rather than between a
# group's own members the way the lambda tilt does. Needs the global normalizer, since a
# micro-batch is one group and a group-constant factor cancels against its own mean.
dflash_adv_anchor_dispersion_kappa=${dflash_adv_anchor_dispersion_kappa:-null}
dflash_adv_anchor_global_norm=${dflash_adv_anchor_global_norm:-False}
# Tier-1: allocate anchors by EMA drafter CE in each base-entropy quantile bin.
dflash_entropy_deficit_bins=${dflash_entropy_deficit_bins:-null}
dflash_entropy_deficit_ema=${dflash_entropy_deficit_ema:-0.9}
dflash_entropy_deficit_floor=${dflash_entropy_deficit_floor:-0.05}
dflash_entropy_deficit_is_correct=${dflash_entropy_deficit_is_correct:-True}
# Idea B: allocate anchors from the rollout's own per-token acceptance record.
# Needs examples/rl_spec/patches/vllm-spec-rounds-per-request.patch on every node.
dflash_spec_reject_kappa=${dflash_spec_reject_kappa:-null}
dflash_spec_reject_tau=${dflash_spec_reject_tau:-2.0}
dflash_spec_reject_baseline=${dflash_spec_reject_baseline:-1.0}
dflash_spec_reject_is_correct=${dflash_spec_reject_is_correct:-False}

# ===================================== Data/Model =====================================
train_files=$data_path/train.parquet
test_files=$data_path/test.parquet

actor_model_path=$model_path

max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 8))

train_batch_size=128
ppo_mini_batch_size=32
n_resp_per_prompt=8
n_resp_per_prompt_val=1

use_remove_padding=True
use_dynamic_bsz=False

# ===================================== Training =====================================
actor_max_token_len_per_gpu=$((1024 * 30))
ppo_micro_batch_size_per_gpu=8

# VeOmni config
ACTOR_VEOMNI_CONFIG="
    actor_rollout_ref.actor.veomni.param_offload=True \
    actor_rollout_ref.actor.veomni.optimizer_offload=True \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=$usp_size \
    actor_rollout_ref.actor.veomni.expert_parallel_size=$ep_size \
    actor_rollout_ref.actor.veomni.seqlen_bucket_size=$seqlen_bucket_size \
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2 \
    actor_rollout_ref.actor.veomni.moe_implementation=fused_triton \
    actor_rollout_ref.actor.veomni.rms_norm_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.swiglu_mlp_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.load_balancing_loss_implementation=triton"

# DFlash config
DFLASH_CONFIG="
    actor_rollout_ref.model.dflash.anchor_seed=${seed} \
    actor_rollout_ref.model.dflash.enable=True \
    actor_rollout_ref.model.dflash.enable_train=$dflash_train \
    actor_rollout_ref.model.dflash.enable_rollout=True \
    actor_rollout_ref.model.dflash.draft_model_path=$dflash_draft_path \
    actor_rollout_ref.model.dflash.block_size=$dflash_block_size \
    actor_rollout_ref.model.dflash.num_anchors=$dflash_num_anchors \
    actor_rollout_ref.model.dflash.weight_decay=$dflash_weight_decay \
    actor_rollout_ref.model.dflash.loss_decay_gamma=$dflash_loss_decay_gamma \
    actor_rollout_ref.model.dflash.lr=$dflash_lr \
    actor_rollout_ref.model.dflash.lr_scheduler_type=$dflash_lr_scheduler_type \
    actor_rollout_ref.model.dflash.lr_min=$dflash_lr_min \
    actor_rollout_ref.model.dflash.lr_warmup_steps_ratio=$dflash_lr_warmup_steps_ratio \
    actor_rollout_ref.model.dflash.loss_type=$dflash_loss_type \
    actor_rollout_ref.model.dflash.adv_anchor_lambda=$dflash_adv_anchor_lambda \
    actor_rollout_ref.model.dflash.adv_anchor_min=$dflash_adv_anchor_min \
    actor_rollout_ref.model.dflash.adv_anchor_length_proportional=$dflash_adv_anchor_length_proportional \
    actor_rollout_ref.model.dflash.adv_anchor_dispersion_kappa=$dflash_adv_anchor_dispersion_kappa \
    actor_rollout_ref.model.dflash.adv_anchor_global_norm=$dflash_adv_anchor_global_norm \
    actor_rollout_ref.model.dflash.entropy_deficit_bins=$dflash_entropy_deficit_bins \
    actor_rollout_ref.model.dflash.entropy_deficit_ema=$dflash_entropy_deficit_ema \
    actor_rollout_ref.model.dflash.entropy_deficit_floor=$dflash_entropy_deficit_floor \
    actor_rollout_ref.model.dflash.entropy_deficit_is_correct=$dflash_entropy_deficit_is_correct \
    actor_rollout_ref.model.dflash.spec_reject_kappa=$dflash_spec_reject_kappa \
    actor_rollout_ref.model.dflash.spec_reject_tau=$dflash_spec_reject_tau \
    actor_rollout_ref.model.dflash.spec_reject_baseline=$dflash_spec_reject_baseline \
    actor_rollout_ref.model.dflash.spec_reject_is_correct=$dflash_spec_reject_is_correct \
    actor_rollout_ref.model.dflash.loss_backend=$dflash_loss_backend \
    actor_rollout_ref.model.dflash.sp_mode=$dflash_sp_mode \
    actor_rollout_ref.model.dflash.num_speculative_tokens=$dflash_num_speculative_tokens \
    actor_rollout_ref.model.dflash.draft_sample_method=$dflash_draft_sample_method"
# ---- end user-adjustable ----

# ---- no user adjustment needed below ----
# Actor model config
ACTOR_CONFIG="
    actor_rollout_ref.actor.optim.lr=$actor_lr \
    actor_rollout_ref.actor.optim.lr_scheduler_type=$lr_scheduler_type \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=$lr_warmup_steps_ratio \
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
infer_tp=4
infer_dp=1
infer_ep=4
gpu_memory_utilization=0.6
max_num_batched_tokens=${max_num_batched_tokens:-32768}

ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.seed=${seed} \
    actor_rollout_ref.rollout.name=$rollout_name \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.data_parallel_size=$infer_dp \
    actor_rollout_ref.rollout.expert_parallel_size=$infer_ep \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.max_num_batched_tokens=$max_num_batched_tokens \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=flash_attn \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.all2all_backend=deepep_low_latency"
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
    trainer.default_local_dir=$default_local_dir
    trainer.n_gpus_per_node=8
    trainer.nnodes=$nnodes
    trainer.val_before_train=False
    trainer.log_val_generations=10
    trainer.save_freq=-1
    trainer.test_freq=10
    trainer.total_epochs=30
    trainer.total_training_steps=$total_training_steps
)

EXTRA=(
    model_engine=$model_engine
    $ACTOR_CONFIG
    $ROLLOUT_CONFIG
    $PROFILE_CONFIG
)

########################### launch ###########################
python -m verl.trainer.main_ppo \
    "${CONFIG[@]}" \
    "${DATA[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA[@]}" \
    "$@"
