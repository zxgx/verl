#!/usr/bin/env bash
set -xeuo pipefail

# ===================================== Reproducibility =====================================
# Single base seed for the run's randomness: data order, rollout sampling and (where
# enabled) DFlash anchor selection. Two runs sharing this seed draw the same prompts and
# the same responses, which is what makes an A/B comparison paired. Vary it to sample
# independent replicates.
seed=${seed:-42}

# Local (Qwen3.5-4B) smoke test for advantage-shaped drafter supervision on top of the
# CE draft loss. Pick a variant with adv_variant=b2|b2len|len|lendisp|gnorm|deficit|reject|a1|b2a1|off, e.g.
#   adv_variant=b2a1 total_training_steps=3 bash examples/rl_spec/geo3k/run_qwen3_5_4b_dflash_adv_veomni.sh

# ---- user-adjustable ----
data_path=${data_path:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/geo3k}
model_path=${model_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B}
dflash_draft_path=${dflash_draft_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B-DFlash}
usp_size=${usp_size:-2}
ep_size=${ep_size:-1}
nnodes=${nnodes:-1}

seqlen_bucket_size=${seqlen_bucket_size:-1024}
total_training_steps=${total_training_steps:-3}
model_engine=veomni
project_name=trial_debug
adv_variant=${adv_variant:-b2a1}
exp_name=${exp_name:-debug_adv_${adv_variant}}
default_local_dir=${default_local_dir:-checkpoints/${project_name}/${exp_name}}
export NCCL_DEBUG=WARN
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$HOME/.cache/vgrpo/triton}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$HOME/.cache/vgrpo/inductor}

# ===================================== Algorithm =====================================
adv_estimator=grpo
loss_mode=gspo

use_kl_in_reward=False
kl_coef=0.001
use_kl_loss=False
kl_loss_coef=0.001

clip_ratio_low=3e-4
clip_ratio_high=4e-4

actor_lr=1e-6
gae_gamma=1.0
gae_lam=0.95
critic_warmup=0

# ===================================== DFlash =====================================
dflash_train=${dflash_train:-True}
dflash_block_size=${dflash_block_size:-16}
dflash_num_anchors=${dflash_num_anchors:-64}
dflash_lr=${dflash_lr:-6e-4}
# The drafter's schedule is its own (verl/workers/engine/dflash_lr.py). It distills a
# target that moves every step, so it has no fixed objective to anneal onto: decaying
# to zero with the actor stops it tracking the policy. It decays onto a floor instead.
dflash_lr_scheduler_type=${dflash_lr_scheduler_type:-cosine}
dflash_lr_min=${dflash_lr_min:-5e-5}
dflash_lr_warmup_steps_ratio=${dflash_lr_warmup_steps_ratio:-0.05}
dflash_weight_decay=${dflash_weight_decay:-0.01}
dflash_loss_decay_gamma=${dflash_loss_decay_gamma:-7.0}
dflash_num_speculative_tokens=${dflash_num_speculative_tokens:-$((dflash_block_size - 1))}
dflash_max_num_batched_tokens=${dflash_max_num_batched_tokens:-32768}
dflash_attention_backend=${dflash_attention_backend:-flash_attn}
dflash_loss_type=${dflash_loss_type:-ce}
dflash_loss_backend=${dflash_loss_backend:-triton}
dflash_sp_mode=${dflash_sp_mode:-cfp} # cfp | usp | ring | split_kv -- see examples/rl_spec/README.md

# Advantage-shaped supervision. B2 tilts the anchor allocation toward above-average
# trajectories (free in gradient variance, capped by each trajectory's length); A1 tilts
# the per-row weight (no ceiling, costs some effective sample size). Combined, they split
# the advantage range so neither trajectory is counted twice. The "len" variants allocate
# per response token instead of per trajectory, so the base anchor rate matches the
# token-weighted acceptance the drafter is served at; "len" is that alone (lambda=0).
# The "disp" variants add the group-dispersion factor on top, which moves anchors between
# prompts (contested vs settled) rather than between one group's members, and which needs
# the global normalizer to survive the per-micro-batch mean.
adv_anchor_len=False
# Captured before the default so a variant's own value does not shadow an explicit
# adv_anchor_kappa= from the caller (${x:-y} would see the "null" placeholder as set).
adv_anchor_kappa_override=${adv_anchor_kappa:-}
adv_anchor_kappa=null
adv_anchor_gnorm=False
entropy_bins=null
spec_kappa=null
case "$adv_variant" in
    off)     adv_anchor_lambda=null; adv_weight_beta=null; adv_weight_mode=full ;;
    b2)      adv_anchor_lambda=2.0;  adv_weight_beta=null; adv_weight_mode=full ;;
    len)     adv_anchor_lambda=0.0;  adv_weight_beta=null; adv_weight_mode=full; adv_anchor_len=True ;;
    b2len)   adv_anchor_lambda=2.0;  adv_weight_beta=null; adv_weight_mode=full; adv_anchor_len=True ;;
    lendisp) adv_anchor_lambda=0.0;  adv_weight_beta=null; adv_weight_mode=full; adv_anchor_len=True
             adv_anchor_kappa=${adv_anchor_kappa_override:-1.0}; adv_anchor_gnorm=True ;;
    gnorm)   adv_anchor_lambda=0.0;  adv_weight_beta=null; adv_weight_mode=full; adv_anchor_len=True
             adv_anchor_gnorm=True ;;
    deficit) adv_anchor_lambda=null; adv_weight_beta=null; adv_weight_mode=full; entropy_bins=8 ;;
    # Idea B: allocate from the rollout's own acceptance record. Needs the rollout to run
    # examples/rl_spec/patches/vllm-spec-rounds-per-request.patch.
    reject)  adv_anchor_lambda=null; adv_weight_beta=null; adv_weight_mode=full; spec_kappa=4.0 ;;
    a1)      adv_anchor_lambda=null; adv_weight_beta=4.0;  adv_weight_mode=full ;;
    b2a1)    adv_anchor_lambda=2.0;  adv_weight_beta=2.0;  adv_weight_mode=negative-only ;;
    *) echo "unknown adv_variant=$adv_variant (want off|b2|b2len|len|lendisp|gnorm|deficit|reject|a1|b2a1)" >&2; exit 1 ;;
esac
# Low enough that the length weighting is what decides the budget: a floor in anchors
# would hand short trajectories back the per-trajectory rate the "len" variants remove.
adv_anchor_min=${adv_anchor_min:-8}
adv_weight_floor=${adv_weight_floor:-0.5}
entropy_deficit_bins=${entropy_deficit_bins:-$entropy_bins}
entropy_deficit_ema=${entropy_deficit_ema:-0.9}
entropy_deficit_floor=${entropy_deficit_floor:-0.05}
entropy_deficit_is_correct=${entropy_deficit_is_correct:-True}
spec_reject_kappa=${spec_reject_kappa:-$spec_kappa}
spec_reject_tau=${spec_reject_tau:-2.0}
spec_reject_baseline=${spec_reject_baseline:-1.0}
spec_reject_is_correct=${spec_reject_is_correct:-False}

# ===================================== Data/Model =====================================
train_files=$data_path/train.parquet
test_files=$data_path/test.parquet

actor_model_path=$model_path

max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 4))

train_batch_size=8
ppo_mini_batch_size=2
n_resp_per_prompt=4
n_resp_per_prompt_val=1

use_remove_padding=True
use_dynamic_bsz=False

# ===================================== Training =====================================
actor_max_token_len_per_gpu=$((1024 * 24))
ppo_micro_batch_size_per_gpu=2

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

DFLASH_CONFIG="
    actor_rollout_ref.model.dflash.anchor_seed=${seed} \
    actor_rollout_ref.model.dflash.enable=True \
    actor_rollout_ref.model.dflash.enable_train=$dflash_train \
    actor_rollout_ref.model.dflash.enable_rollout=True \
    actor_rollout_ref.model.dflash.draft_model_path=$dflash_draft_path \
    actor_rollout_ref.model.dflash.block_size=$dflash_block_size \
    actor_rollout_ref.model.dflash.num_anchors=$dflash_num_anchors \
    actor_rollout_ref.model.dflash.loss_decay_gamma=$dflash_loss_decay_gamma \
    actor_rollout_ref.model.dflash.weight_decay=$dflash_weight_decay \
    actor_rollout_ref.model.dflash.lr=$dflash_lr \
    actor_rollout_ref.model.dflash.lr_scheduler_type=$dflash_lr_scheduler_type \
    actor_rollout_ref.model.dflash.lr_min=$dflash_lr_min \
    actor_rollout_ref.model.dflash.lr_warmup_steps_ratio=$dflash_lr_warmup_steps_ratio \
    actor_rollout_ref.model.dflash.loss_type=$dflash_loss_type \
    actor_rollout_ref.model.dflash.adv_anchor_lambda=$adv_anchor_lambda \
    actor_rollout_ref.model.dflash.adv_anchor_min=$adv_anchor_min \
    actor_rollout_ref.model.dflash.adv_anchor_length_proportional=$adv_anchor_len \
    actor_rollout_ref.model.dflash.adv_anchor_dispersion_kappa=$adv_anchor_kappa \
    actor_rollout_ref.model.dflash.adv_anchor_global_norm=$adv_anchor_gnorm \
    actor_rollout_ref.model.dflash.entropy_deficit_bins=$entropy_deficit_bins \
    actor_rollout_ref.model.dflash.entropy_deficit_ema=$entropy_deficit_ema \
    actor_rollout_ref.model.dflash.entropy_deficit_floor=$entropy_deficit_floor \
    actor_rollout_ref.model.dflash.entropy_deficit_is_correct=$entropy_deficit_is_correct \
    actor_rollout_ref.model.dflash.spec_reject_kappa=$spec_reject_kappa \
    actor_rollout_ref.model.dflash.spec_reject_tau=$spec_reject_tau \
    actor_rollout_ref.model.dflash.spec_reject_baseline=$spec_reject_baseline \
    actor_rollout_ref.model.dflash.spec_reject_is_correct=$spec_reject_is_correct \
    actor_rollout_ref.model.dflash.adv_weight_beta=$adv_weight_beta \
    actor_rollout_ref.model.dflash.adv_weight_floor=$adv_weight_floor \
    actor_rollout_ref.model.dflash.adv_weight_mode=$adv_weight_mode \
    actor_rollout_ref.model.dflash.loss_backend=$dflash_loss_backend \
    actor_rollout_ref.model.dflash.sp_mode=$dflash_sp_mode \
    actor_rollout_ref.model.dflash.num_speculative_tokens=$dflash_num_speculative_tokens"
# ---- end user-adjustable ----

# ---- no user adjustment needed below ----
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
infer_tp=2
infer_dp=1
infer_ep=1
gpu_memory_utilization=0.6

ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.seed=${seed} \
    actor_rollout_ref.rollout.name=$rollout_name \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$infer_tp \
    actor_rollout_ref.rollout.data_parallel_size=$infer_dp \
    actor_rollout_ref.rollout.expert_parallel_size=$infer_ep \
    actor_rollout_ref.rollout.gpu_memory_utilization=$gpu_memory_utilization \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.n=$n_resp_per_prompt \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.7 \
    actor_rollout_ref.rollout.val_kwargs.temperature=1.0 \
    actor_rollout_ref.rollout.val_kwargs.n=$n_resp_per_prompt_val \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$ppo_micro_batch_size_per_gpu \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=$dflash_max_num_batched_tokens \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=$dflash_attention_backend"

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
    trainer.logger=['console']
    trainer.project_name=$project_name
    trainer.experiment_name=$exp_name
    trainer.default_local_dir=$default_local_dir
    trainer.n_gpus_per_node=8
    trainer.nnodes=$nnodes
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=10
    trainer.total_training_steps=$total_training_steps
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
    "$@" 2>&1 | tee logs/qwen3_5-4b-dflash-adv-${adv_variant}-${start_time}.log
