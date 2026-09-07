#!/usr/bin/env bash
# DAPO (w/o dynamic sampling) + DFlash drafter
set -xeuo pipefail

# ===================================== Reproducibility =====================================
# Single base seed for the run's randomness: data order, rollout sampling and (where
# enabled) DFlash anchor selection. Two runs sharing this seed draw the same prompts and
# the same responses, which is what makes an A/B comparison paired. Vary it to sample
# independent replicates.
seed=${seed:-42}

export NCCL_DEBUG=WARN
project_name="dapo_sync"
experiment_name=${EXPERIMENT_NAME:-"35b-a3b-ce_adv_boost"}

# Paths
DATA_PATH=${DATA_PATH:-"/mnt/hdfs/__MERLIN_USER_DIR__/datasets/dapo-math-17k"}
MODEL_PATH=${MODEL_PATH:-"/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B"}
DFLASH_DRAFT_PATH=${DFLASH_DRAFT_PATH:-"/mnt/hdfs/__MERLIN_USER_DIR__/drafter_warmup/qwen3_5_35b_a3b_dflash_ce/global_step_18744/dflash"}
TRAIN_FILE=${TRAIN_FILE:-"${DATA_PATH}/dapo-math-17k.parquet"}
TEST_FILE=${TEST_FILE:-"${DATA_PATH}/aime-2024.parquet"}
CKPTS_DIR=${CKPTS_DIR:-/mnt/hdfs/__MERLIN_USER_DIR__/${project_name}/${experiment_name}}

# algorithm
adv_estimator=grpo

use_kl_in_reward=False
kl_coef=0.0
use_kl_loss=False
kl_loss_coef=0.0

clip_ratio_low=${CLIP_RATIO_LOW:-0.02}
clip_ratio_high=${CLIP_RATIO_HIGH:-0.028}
loss_agg_mode="token-mean"

temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM/SGLang rollout
val_top_p=0.7

# batch
train_batch_size=${TRAIN_BATCH_SIZE:-128}
rollout_n=${ROLLOUT_N:-16}
ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE:-32}

# length
max_prompt_length=$((1024 * 2))
max_response_length=${MAX_RESPONSE_LENGTH:-$((1024 * 20))}

# optimizer
learning_rate=1e-6
# The actor's schedule, restored to the cosine it ran before the flat-LR pass. A flat
# actor LR let it keep taking full-size steps after its reward saturated, and the
# drafter paid for the drift: geo3k 9B lost 13% of its rollout acceptance length over
# the last 60 steps. The drafter no longer shares this schedule -- see dflash_* below.
lr_scheduler_type=${LR_SCHEDULER_TYPE:-cosine}
lr_warmup_steps_ratio=${LR_WARMUP_STEPS_RATIO:-0.01}
weight_decay=0.1
clip_grad=1.0

# overlong reward shaping
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 4))
overlong_penalty_factor=1.0

# performance
nnodes=${NNODES:-8}
n_gpus_per_node=${NGPUS_PER_NODE:-8}
usp_size=${USP_SIZE:-8}
ep_size=${EP_SIZE:-8}
seqlen_bucket_size=${SEQLEN_BUCKET_SIZE:-1024}
use_dynamic_bsz=${USE_DYNAMIC_BSZ:-True}
actor_ppo_max_token_len=${ACTOR_PPO_MAX_TOKEN_LEN:-$(((max_prompt_length + max_response_length) * 2 / usp_size))}
infer_ppo_max_token_len=${actor_ppo_max_token_len}
offload=${OFFLOAD:-True}
total_training_steps=${TOTAL_TRAINING_STEPS:-500}

# rollout
gen_tp=${GEN_TP:-4}
gen_ep=${GEN_EP:-4}
gpu_memory_utilization=0.6
max_num_batched_tokens=${MAX_NUM_BATCHED_TOKENS:-32768}

# dflash drafter
dflash_train=${DFLASH_TRAIN:-True}
dflash_block_size=${DFLASH_BLOCK_SIZE:-16}
dflash_num_anchors=${DFLASH_NUM_ANCHORS:-512}
dflash_lr=${DFLASH_LR:-6e-5}
# The drafter's schedule is its own (verl/workers/engine/dflash_lr.py). It distills a
# target that moves every step, so it has no fixed objective to anneal onto: decaying
# to zero with the actor stops it tracking the policy. It decays onto a floor instead.
dflash_lr_scheduler_type=${DFLASH_LR_SCHEDULER_TYPE:-cosine}
dflash_lr_min=${DFLASH_LR_MIN:-5e-5}
dflash_lr_warmup_steps_ratio=${DFLASH_LR_WARMUP_STEPS_RATIO:-0.05}
dflash_weight_decay=${DFLASH_WEIGHT_DECAY:-0.01}
dflash_loss_decay_gamma=${DFLASH_LOSS_DECAY_GAMMA:-7.0}
dflash_num_speculative_tokens=${DFLASH_NUM_SPECULATIVE_TOKENS:-$((dflash_block_size - 1))}
dflash_draft_sample_method=${DFLASH_DRAFT_SAMPLE_METHOD:-greedy}
dflash_loss_type=${DFLASH_LOSS_TYPE:-ce}
dflash_loss_backend=${DFLASH_LOSS_BACKEND:-triton}
dflash_sp_mode=${DFLASH_SP_MODE:-cfp} # cfp | usp | ring | split_kv -- see examples/rl_spec/README.md
dflash_adv_anchor_lambda=${DFLASH_ADV_ANCHOR_LAMBDA:-2.0}
dflash_adv_anchor_min=${DFLASH_ADV_ANCHOR_MIN:-128}
# Allocate anchors from the rollout's own per-token acceptance record, so the drafter
# trains on the states it actually failed to draft from rather than on uniformly spaced
# ones. Inactive until kappa is set, and it replaces the advantage tilt rather than
# stacking on it, so set DFLASH_ADV_ANCHOR_LAMBDA=null alongside.
# Needs examples/rl_spec/patches/vllm-spec-rounds-per-request.patch on every node --
# without it the rollout reports no round counts and the allocator falls back to
# uniform, which shows up as a nonzero actor/dflash/spec_reject/missing.
dflash_spec_reject_kappa=${DFLASH_SPEC_REJECT_KAPPA:-null}
dflash_spec_reject_tau=${DFLASH_SPEC_REJECT_TAU:-2.0}
dflash_spec_reject_baseline=${DFLASH_SPEC_REJECT_BASELINE:-1.0}
dflash_spec_reject_is_correct=${DFLASH_SPEC_REJECT_IS_CORRECT:-False}

DATA=(
    data.seed=${seed}
    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=${train_batch_size}
    data.max_prompt_length=${max_prompt_length}
    data.max_response_length=${max_response_length}
    data.filter_overlong_prompts=True
    data.filter_overlong_prompts_workers=64
    data.truncation='error'
    data.return_raw_chat=True
)

ACTOR=(
    actor_rollout_ref.nccl_timeout=14400

    # veomni engine
    actor_rollout_ref.actor.veomni.param_offload=${offload}
    actor_rollout_ref.actor.veomni.optimizer_offload=${offload}
    actor_rollout_ref.actor.veomni.enable_full_shard=True
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=${usp_size}
    actor_rollout_ref.actor.veomni.expert_parallel_size=${ep_size}
    actor_rollout_ref.actor.veomni.seqlen_bucket_size=${seqlen_bucket_size}
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2
    actor_rollout_ref.actor.veomni.moe_implementation=fused_triton
    actor_rollout_ref.actor.veomni.rms_norm_implementation=liger_kernel
    actor_rollout_ref.actor.veomni.swiglu_mlp_implementation=liger_kernel
    actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation=liger_kernel
    actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation=liger_kernel
    actor_rollout_ref.actor.veomni.load_balancing_loss_implementation=triton

    # optimizer
    actor_rollout_ref.actor.optim.lr=${learning_rate}
    actor_rollout_ref.actor.optim.lr_scheduler_type=${lr_scheduler_type}
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=${lr_warmup_steps_ratio}
    actor_rollout_ref.actor.optim.weight_decay=${weight_decay}
    actor_rollout_ref.actor.optim.clip_grad=${clip_grad}

    # ppo config
    actor_rollout_ref.actor.ppo_mini_batch_size=${ppo_mini_batch_size}
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len}

    # dapo objective
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss}
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef}
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low}
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high}
    actor_rollout_ref.actor.clip_ratio_c=10.0
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode}
    actor_rollout_ref.actor.entropy_coeff=0
)

ROLLOUT=(
    actor_rollout_ref.rollout.seed=${seed}
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.n=${rollout_n}
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp}
    actor_rollout_ref.rollout.expert_parallel_size=${gen_ep}
    actor_rollout_ref.rollout.gpu_memory_utilization=${gpu_memory_utilization}
    actor_rollout_ref.rollout.max_num_batched_tokens=${max_num_batched_tokens}
    actor_rollout_ref.rollout.calculate_log_probs=True
    actor_rollout_ref.rollout.disable_log_stats=False

    actor_rollout_ref.rollout.temperature=${temperature}
    actor_rollout_ref.rollout.top_p=${top_p}
    actor_rollout_ref.rollout.top_k=${top_k}
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature}
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p}
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k}
    actor_rollout_ref.rollout.val_kwargs.do_sample=True
    actor_rollout_ref.rollout.val_kwargs.n=1

    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz}
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=flash_attn
    +actor_rollout_ref.rollout.engine_kwargs.vllm.all2all_backend=deepep_low_latency
)

TRAINER=(
    trainer.logger='["console","wandb"]'
    trainer.project_name="${project_name}"
    trainer.experiment_name="${experiment_name}"
    trainer.default_local_dir="${CKPTS_DIR}"
    trainer.n_gpus_per_node=${n_gpus_per_node}
    trainer.nnodes=${nnodes}
    trainer.val_before_train=False
    trainer.save_freq=-1
    trainer.test_freq=10
    trainer.total_epochs=1
    trainer.total_training_steps=$total_training_steps
    trainer.log_val_generations=10
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
)

DFLASH=(
    actor_rollout_ref.model.dflash.anchor_seed=${seed}
    actor_rollout_ref.model.dflash.enable=True
    actor_rollout_ref.model.dflash.enable_train=${dflash_train}
    actor_rollout_ref.model.dflash.enable_rollout=True
    actor_rollout_ref.model.dflash.draft_model_path="${DFLASH_DRAFT_PATH}"
    actor_rollout_ref.model.dflash.block_size=${dflash_block_size}
    actor_rollout_ref.model.dflash.num_anchors=${dflash_num_anchors}
    actor_rollout_ref.model.dflash.weight_decay=${dflash_weight_decay}
    actor_rollout_ref.model.dflash.loss_decay_gamma=${dflash_loss_decay_gamma}
    actor_rollout_ref.model.dflash.lr=${dflash_lr}
    actor_rollout_ref.model.dflash.lr_scheduler_type=${dflash_lr_scheduler_type}
    actor_rollout_ref.model.dflash.lr_min=${dflash_lr_min}
    actor_rollout_ref.model.dflash.lr_warmup_steps_ratio=${dflash_lr_warmup_steps_ratio}
    actor_rollout_ref.model.dflash.loss_type=${dflash_loss_type}
    actor_rollout_ref.model.dflash.adv_anchor_lambda=${dflash_adv_anchor_lambda}
    actor_rollout_ref.model.dflash.adv_anchor_min=${dflash_adv_anchor_min}
    actor_rollout_ref.model.dflash.spec_reject_kappa=${dflash_spec_reject_kappa}
    actor_rollout_ref.model.dflash.spec_reject_tau=${dflash_spec_reject_tau}
    actor_rollout_ref.model.dflash.spec_reject_baseline=${dflash_spec_reject_baseline}
    actor_rollout_ref.model.dflash.spec_reject_is_correct=${dflash_spec_reject_is_correct}
    actor_rollout_ref.model.dflash.loss_backend=${dflash_loss_backend}
    actor_rollout_ref.model.dflash.sp_mode=${dflash_sp_mode}
    actor_rollout_ref.model.dflash.num_speculative_tokens=${dflash_num_speculative_tokens}
    actor_rollout_ref.model.dflash.draft_sample_method=${dflash_draft_sample_method}
)

ALGORITHM=(
    algorithm.adv_estimator=${adv_estimator}
    algorithm.use_kl_in_reward=${use_kl_in_reward}
    algorithm.kl_ctrl.kl_coef=${kl_coef}
)

REWARD=(
    reward.reward_manager.name=dapo
    +reward.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer}
    +reward.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len}
    +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor}
    +reward.reward_kwargs.overlong_buffer_cfg.log=False
    +reward.reward_kwargs.max_resp_len=${max_response_length}
)

# =========================================================
python3 -m verl.trainer.main_ppo \
    model_engine=veomni \
    '+ray_kwargs.ray_init.runtime_env.env_vars.TORCH_NCCL_DEBUG_INFO_PIPE_FILE=""' \
    "${DATA[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${TRAINER[@]}" \
    "${ALGORITHM[@]}" \
    "${MODEL[@]}" \
    "${DFLASH[@]}" \
    "${REWARD[@]}" \
    "$@"
