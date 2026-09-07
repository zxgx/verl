#!/usr/bin/env bash
set -x

# ===================================== Reproducibility =====================================
# Base seed for the data order, so two runs visit the prompts in the same sequence.
# Rollout sampling is NOT seeded here: the fully-async rollouter has its own generation
# path that does not carry per-request seeds, and its staleness / partial-rollout
# scheduling makes batch composition timing-dependent by design. Use the synchronous
# run_*.sh recipes when a run needs to be reproducible.
seed=${seed:-42}

# pip3 install --break-system-packages --no-deps "cupy-cuda13x==13.6.0"
# pip3 install --break-system-packages --no-deps fastrlock
# ===================================== Environment & Paths =====================================
MODEL_PATH=${MODEL_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B}
DFLASH_DRAFT_PATH=${DFLASH_DRAFT_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B-DFlash}
DATA_PATH=${DATA_PATH:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/geo3k}

project_name=${project_name:-geo3k_async}
experiment_name=${experiment_name:-qwen3_5_35b_a3b_fully_async_dflash}
CKPTS_DIR=${CKPTS_DIR:-/mnt/hdfs/__MERLIN_USER_DIR__/${project_name}/${experiment_name}}

export NCCL_DEBUG=WARN

# ===================================== Rollout Mode =====================================
rollout_mode="async"
rollout_name="vllm"

return_raw_chat="False"
if [ "$rollout_mode" = "async" ]; then
    export VLLM_USE_V1=1
    return_raw_chat="True"
fi

# ===================================== GPU Allocation =====================================
n_gpus_rollout=${n_gpus_rollout:-8}
n_gpus_training=${n_gpus_training:-8}
n_nodes_rollout=${n_nodes_rollout:-2}
n_nodes_train=${n_nodes_train:-2}

# ===================================== Data =====================================
train_prompt_bsz=0
gen_prompt_bsz=1
n_resp_per_prompt=${n_resp_per_prompt:-8}  # DEBUG
max_prompt_length=$((1024 * 2))
max_response_length=$((1024 * 8))

DATA_CONFIG="
    data.seed=${seed} \
    data.train_files="${DATA_PATH}/train.parquet" \
    data.val_files="${DATA_PATH}/test.parquet" \
    data.prompt_key=prompt \
    data.truncation='left' \
    data.max_prompt_length=${max_prompt_length} \
    data.max_response_length=${max_response_length} \
    data.train_batch_size=${train_prompt_bsz} \
    data.gen_batch_size=${gen_prompt_bsz} \
    data.val_batch_size=512 \
    data.return_raw_chat=${return_raw_chat}"

# ===================================== DFlash =====================================
dflash_train=${dflash_train:-True}
dflash_block_size=${dflash_block_size:-16}
dflash_num_anchors=${dflash_num_anchors:-512}
dflash_lr=${dflash_lr:-6e-4}
dflash_weight_decay=${dflash_weight_decay:-0.01}
dflash_loss_decay_gamma=${dflash_loss_decay_gamma:-7.0}
dflash_num_speculative_tokens=${dflash_num_speculative_tokens:-$((dflash_block_size - 1))}
dflash_max_num_batched_tokens=${dflash_max_num_batched_tokens:-32768}
dflash_attention_backend=${dflash_attention_backend:-flash_attn}
dflash_loss_type=${dflash_loss_type:-ce}
dflash_kl_direction=${dflash_kl_direction:-forward}
dflash_e2e_tv_reduce_granularity=${dflash_e2e_tv_reduce_granularity:-token}
dflash_loss_backend=${dflash_loss_backend:-triton}
dflash_sp_mode=${dflash_sp_mode:-cfp} # cfp | usp | ring | split_kv -- see examples/rl_spec/README.md

DFLASH_CONFIG="
    actor_rollout_ref.model.dflash.enable=True \
    actor_rollout_ref.model.dflash.enable_train=${dflash_train} \
    actor_rollout_ref.model.dflash.enable_rollout=True \
    actor_rollout_ref.model.dflash.draft_model_path=${DFLASH_DRAFT_PATH} \
    actor_rollout_ref.model.dflash.block_size=${dflash_block_size} \
    actor_rollout_ref.model.dflash.num_anchors=${dflash_num_anchors} \
    actor_rollout_ref.model.dflash.weight_decay=${dflash_weight_decay} \
    actor_rollout_ref.model.dflash.loss_decay_gamma=${dflash_loss_decay_gamma} \
    actor_rollout_ref.model.dflash.lr=${dflash_lr} \
    actor_rollout_ref.model.dflash.loss_type=${dflash_loss_type} \
    actor_rollout_ref.model.dflash.kl_direction=${dflash_kl_direction} \
    actor_rollout_ref.model.dflash.e2e_tv_reduce_granularity=${dflash_e2e_tv_reduce_granularity} \
    actor_rollout_ref.model.dflash.loss_backend=${dflash_loss_backend} \
    actor_rollout_ref.model.dflash.sp_mode=${dflash_sp_mode} \
    actor_rollout_ref.model.dflash.num_speculative_tokens=${dflash_num_speculative_tokens}"

# ===================================== Actor Model & Optim =====================================
use_kl_loss=False
kl_loss_coef=0.0
clip_ratio_low=0.2
clip_ratio_high=0.28
use_dynamic_bsz=True
actor_ppo_max_token_len=$(( (max_prompt_length + max_response_length) / 4 ))
train_prompt_mini_bsz=${train_prompt_mini_bsz:-8}  # DEBUG
actor_offload=${actor_offload:-False}
loss_agg_mode="token-mean"
usp_size=${usp_size:-8}
ep_size=${ep_size:-8}
seqlen_bucket_size=${seqlen_bucket_size:-1024}

ACTOR_CONFIG="
    actor_rollout_ref.actor.use_kl_loss=${use_kl_loss} \
    actor_rollout_ref.actor.kl_loss_coef=${kl_loss_coef} \
    actor_rollout_ref.actor.clip_ratio_low=${clip_ratio_low} \
    actor_rollout_ref.actor.clip_ratio_high=${clip_ratio_high} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    actor_rollout_ref.actor.use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${actor_ppo_max_token_len} \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.02 \
    actor_rollout_ref.actor.optim.weight_decay=0.1 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${train_prompt_mini_bsz} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.optim.clip_grad=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${loss_agg_mode} \
    actor_rollout_ref.actor.veomni.param_offload=${actor_offload} \
    actor_rollout_ref.actor.veomni.optimizer_offload=${actor_offload} \
    actor_rollout_ref.actor.veomni.enable_full_shard=True \
    actor_rollout_ref.actor.veomni.ulysses_parallel_size=${usp_size} \
    actor_rollout_ref.actor.veomni.expert_parallel_size=${ep_size} \
    actor_rollout_ref.actor.veomni.seqlen_bucket_size=${seqlen_bucket_size} \
    actor_rollout_ref.actor.veomni.attn_implementation=flash_attention_2 \
    actor_rollout_ref.actor.veomni.moe_implementation=fused_triton \
    actor_rollout_ref.actor.veomni.rms_norm_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.swiglu_mlp_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.rotary_pos_emb_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.cross_entropy_loss_implementation=liger_kernel \
    actor_rollout_ref.actor.veomni.load_balancing_loss_implementation=triton \
    actor_rollout_ref.nccl_timeout=7200 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.hybrid_engine=False \
    actor_rollout_ref.model.path=${MODEL_PATH} "

ACTOR_CONFIG="${ACTOR_CONFIG} ${DFLASH_CONFIG}"

# ===================================== Ref Config =====================================
infer_ppo_max_token_len=$(( (max_prompt_length + max_response_length) / 4 ))

REF_CONFIG="
    actor_rollout_ref.ref.veomni.param_offload=True \
    actor_rollout_ref.ref.veomni.ulysses_parallel_size=${usp_size} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len}"

# ===================================== Rollout Config =====================================
gen_tp=${gen_tp:-2}
gen_ep=${gen_ep:-2}
enforce_eager=False
temperature=1.0
top_p=1.0
top_k=-1 # 0 for HF rollout, -1 for vLLM rollout
val_top_p=0.7

ROLLOUT_CONFIG="
    actor_rollout_ref.rollout.n=${n_resp_per_prompt} \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.80 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${gen_tp} \
    actor_rollout_ref.rollout.expert_parallel_size=${gen_ep} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=${dflash_max_num_batched_tokens} \
    actor_rollout_ref.rollout.enforce_eager=${enforce_eager} \
    +actor_rollout_ref.rollout.enable_sleep_mode=False \
    actor_rollout_ref.rollout.temperature=${temperature} \
    actor_rollout_ref.rollout.top_p=${top_p} \
    actor_rollout_ref.rollout.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.temperature=${temperature} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${val_top_p} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${top_k} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.name=${rollout_name} \
    actor_rollout_ref.rollout.mode=${rollout_mode} \
    actor_rollout_ref.rollout.disable_log_stats=False \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${use_dynamic_bsz} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${infer_ppo_max_token_len} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.attention_backend=${dflash_attention_backend} \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.all2all_backend=deepep_low_latency"

# ===================================== Algorithm =====================================
use_kl_in_reward=False
adv_estimator=grpo
kl_coef=0.0

ALGORITHM_CONFIG="
    algorithm.adv_estimator=${adv_estimator} \
    algorithm.use_kl_in_reward=${use_kl_in_reward} \
    algorithm.kl_ctrl.kl_coef=${kl_coef} \
    algorithm.rollout_correction.bypass_mode=False"

# ===================================== Trainer =====================================
total_epochs=${total_epochs:-200}
test_freq=${test_freq:-10}
save_freq=${save_freq:--1}  # DEBUG
total_rollout_steps=${total_rollout_steps:-$(( 8 * 2 * 2 * 500 ))}

TRAINER_CONFIG="
    trainer.logger=[console,wandb] \
    trainer.project_name=${project_name} \
    trainer.experiment_name=${experiment_name} \
    trainer.val_before_train=False \
    trainer.test_freq=${test_freq} \
    trainer.default_local_dir=${CKPTS_DIR} \
    trainer.resume_mode=disable \
    trainer.total_epochs=${total_epochs} \
    trainer.nnodes=${n_nodes_train} \
    trainer.n_gpus_per_node=${n_gpus_training} \
    trainer.save_freq=${save_freq} \
    rollout.nnodes=${n_nodes_rollout} \
    rollout.n_gpus_per_node=${n_gpus_rollout} \
    rollout.total_rollout_steps=${total_rollout_steps} "

# ===================================== Reward Model =====================================
enable_overlong_buffer=True
overlong_buffer_len=$((1024 * 4))
overlong_penalty_factor=1.0

REWARD_MODEL_CONFIG="
    reward_model.reward_manager=dapo \
    +reward_model.reward_kwargs.overlong_buffer_cfg.enable=${enable_overlong_buffer} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.len=${overlong_buffer_len} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.penalty_factor=${overlong_penalty_factor} \
    +reward_model.reward_kwargs.overlong_buffer_cfg.log=False \
    +reward_model.reward_kwargs.max_resp_len=${max_response_length}"

# ===================================== Async Training =====================================
staleness_threshold=${staleness_threshold:-0.6}
trigger_parameter_sync_step=${trigger_parameter_sync_step:-2} # DEBUG
require_batches=${require_batches:-2}
partial_rollout=${partial_rollout:-True}

ASYNC_CONFIG="
    async_training.staleness_threshold=${staleness_threshold} \
    async_training.trigger_parameter_sync_step=${trigger_parameter_sync_step} \
    async_training.require_batches=${require_batches} \
    async_training.partial_rollout=${partial_rollout}"

# ===================================== Router Replay (MoE) =====================================
# Currently, only dflash drafter support R3
ROUTING_REPLAY_MODE=${ROUTING_REPLAY_MODE:-R3}  # R3 | R2 | disabled

if [ "$ROUTING_REPLAY_MODE" = "R3" ]; then
    ENABLE_ROLLOUT_ROUTING_REPLAY=True
else
    ENABLE_ROLLOUT_ROUTING_REPLAY=False
fi

ROUTER_REPLAY_CONFIG="
    actor_rollout_ref.actor.veomni.router_replay.mode=${ROUTING_REPLAY_MODE} \
    actor_rollout_ref.rollout.enable_rollout_routing_replay=${ENABLE_ROLLOUT_ROUTING_REPLAY}"

# ===================================== Launch =====================================
python3 -m verl.experimental.fully_async_policy.fully_async_main \
    --config-path=config \
    --config-name='fully_async_ppo_trainer.yaml' \
    model_engine=veomni \
    $DATA_CONFIG \
    $ACTOR_CONFIG \
    $REF_CONFIG \
    $ROLLOUT_CONFIG \
    $ALGORITHM_CONFIG \
    $TRAINER_CONFIG \
    $REWARD_MODEL_CONFIG \
    $ASYNC_CONFIG \
    $ROUTER_REPLAY_CONFIG \
    "$@"
