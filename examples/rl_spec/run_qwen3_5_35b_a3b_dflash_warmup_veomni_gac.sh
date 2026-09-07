#!/usr/bin/env bash
set -xeuo pipefail

# ---- user-adjustable ----
data_dir=${data_dir:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/reproduced-dflash-dataset-regen-qwen3_5_27b-thinking-v2}
model_path=${model_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B}
dflash_draft_path=${dflash_draft_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B-DFlash}
dflash_draft_config_path=${dflash_draft_config_path:-$dflash_draft_path/config.json}

nnodes=${nnodes:-1}
node_rank=$ARNOLD_ID #${RANK:-0}
master_addr=${ARNOLD_WORKER_0_HOST:-localhost}
master_port=${MASTER_PORT:-29500}
usp_size=${usp_size:-4}
ep_size=${ep_size:-8}

seqlen_bucket_size=${seqlen_bucket_size:-1024}

project_name=${project_name:-trial_debug}
exp_name=${exp_name:-qwen3_5_35b_a3b_dflash_warmup}
default_local_dir=${default_local_dir:-checkpoints/${project_name}/${exp_name}}
export NCCL_DEBUG=WARN
export VERL_SFT_LOGGING_LEVEL=INFO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# ===================================== Profiler =====================================
# Enable with: profile=1 bash run_...sh
#   torch.profiler chrome traces (in-process, no launcher wrapper).
# Window is [profile_start, profile_end] training steps; only profile_ranks are captured.
# Profile past warmup so the (finite, bucketed) set of kernel shapes has already
# autotuned/compiled -- this captures steady-state step time, not one-off compile cost.
profile=${profile:-0}
profile_start=${profile_start:-20}
profile_end=${profile_end:-22}
profile_contents=${profile_contents:-[cuda,cpu,stack]}
profile_ranks=${profile_ranks:-[0]}
PROFILER=()
if [ "$profile" = "1" ]; then
    PROFILER=(
        trainer.profile_interval=[$profile_start,$profile_end]
        profiler.enable=True
        profiler.ranks=$profile_ranks
        profiler.tool=torch
        profiler.tool_config.torch.contents=$profile_contents
    )
fi

# ===================================== DFlash =====================================
dflash_block_size=${dflash_block_size:-16}
dflash_num_anchors=${dflash_num_anchors:-512}
dflash_lr=${dflash_lr:-6e-4}
dflash_weight_decay=${dflash_weight_decay:-0.01}
dflash_loss_decay_gamma=${dflash_loss_decay_gamma:-null}
dflash_num_speculative_tokens=${dflash_num_speculative_tokens:-$((dflash_block_size - 1))}
dflash_max_num_batched_tokens=${dflash_max_num_batched_tokens:-32768}
dflash_attention_backend=${dflash_attention_backend:-flash_attn}
dflash_loss_type=${dflash_loss_type:-e2e_gac}
dflash_kl_direction=${dflash_kl_direction:-forward}
dflash_loss_temperature=${dflash_loss_temperature:-0.3}
dflash_loss_temperature_min=${dflash_loss_temperature_min:-0.3}
dflash_loss_temperature_scheduler=${dflash_loss_temperature_scheduler:-constant}
dflash_e2e_tv_reduce_granularity=${dflash_e2e_tv_reduce_granularity:-token}
dflash_loss_backend=${dflash_loss_backend:-triton}
dflash_sp_mode=${dflash_sp_mode:-cfp} # cfp | usp | ring | split_kv -- see examples/rl_spec/README.md
# ===================================== Data =====================================
train_files="["
for shard in $(seq -w 0 15); do
    train_files+="${data_dir}/data-000${shard}-of-00016.parquet,"
done
train_files="${train_files%,}]"

messages_key=${messages_key:-messages}
enable_thinking_default=${enable_thinking_default:-True}
max_length=${max_length:-65536}
micro_batch_size_per_gpu=${micro_batch_size_per_gpu:-8}
train_batch_size=${train_batch_size:-32}
train_max_samples=${train_max_samples:--1}

# ===================================== Optim/Trainer =====================================
lr_warmup_steps_ratio=${lr_warmup_steps_ratio:-0.04}
total_epochs=${total_epochs:-6}
total_training_steps=${total_training_steps:-30}
save_freq=${save_freq:--1}
test_freq=${test_freq:--1}

# DFlash draft config. enable_train=True + freeze_base=True => drafter-only SFT.
DFLASH_CONFIG=(
    model.dflash.enable=True
    model.dflash.enable_train=True
    model.dflash.enable_rollout=False
    model.dflash.freeze_base=True
    model.dflash.draft_config_path=$dflash_draft_config_path
    model.dflash.block_size=$dflash_block_size
    model.dflash.num_anchors=$dflash_num_anchors
    model.dflash.lr=$dflash_lr
    model.dflash.weight_decay=$dflash_weight_decay
    model.dflash.loss_type=$dflash_loss_type
    model.dflash.kl_direction=$dflash_kl_direction
    model.dflash.loss_temperature=$dflash_loss_temperature
    model.dflash.loss_temperature_min=$dflash_loss_temperature_min
    model.dflash.loss_temperature_scheduler=$dflash_loss_temperature_scheduler
    model.dflash.loss_backend=$dflash_loss_backend
    model.dflash.sp_mode=$dflash_sp_mode
    model.dflash.method=dflash
    model.dflash.num_speculative_tokens=$dflash_num_speculative_tokens
    model.dflash.e2e_tv_reduce_granularity=$dflash_e2e_tv_reduce_granularity
)
if [ -n "$dflash_loss_decay_gamma" ]; then
    DFLASH_CONFIG+=(model.dflash.loss_decay_gamma=$dflash_loss_decay_gamma)
fi
# ---- end user-adjustable ----

DATA=(
    data.train_files="$train_files"
    data.val_files=null
    data.train_batch_size=$train_batch_size
    data.micro_batch_size_per_gpu=$micro_batch_size_per_gpu
    data.train_max_samples=$train_max_samples
    data.pad_mode=no_padding
    data.use_dynamic_bsz=False
    data.max_length=$max_length
    data.truncation=right
    data.messages_key=$messages_key
    data.enable_thinking_default=$enable_thinking_default
    data.num_workers=8
    data.custom_cls.path=pkg://verl.utils.dataset.conversation_sft_dataset
    data.custom_cls.name=ConversationSFTDataset
)

MODEL=(
    model=hf_model
    model.path=$model_path
    model.trust_remote_code=True
    model.use_remove_padding=True
    model.enable_gradient_checkpointing=False
    +model.override_config.text_config.output_router_logits=True
)

ENGINE=(
    engine=veomni
    optim=veomni
    engine.param_offload=False
    engine.optimizer_offload=False
    engine.enable_full_shard=True
    engine.ulysses_parallel_size=$usp_size
    engine.expert_parallel_size=$ep_size
    engine.seqlen_bucket_size=$seqlen_bucket_size
    engine.attn_implementation=flash_attention_2
    engine.moe_implementation=fused_triton
    engine.rms_norm_implementation=liger_kernel
    engine.swiglu_mlp_implementation=liger_kernel
    engine.rotary_pos_emb_implementation=liger_kernel
    engine.cross_entropy_loss_implementation=liger_kernel
    engine.load_balancing_loss_implementation=triton
    engine.mixed_precision=True
    optim.lr=$dflash_lr
    optim.weight_decay=$dflash_weight_decay
    optim.lr_warmup_steps_ratio=$lr_warmup_steps_ratio
    optim.lr_scheduler_type=cosine
    optim.clip_grad=1.0
)

TRAINER=(
    trainer.logger='["console","wandb"]'
    trainer.default_local_dir=$default_local_dir
    trainer.project_name=$project_name
    trainer.experiment_name=$exp_name
    trainer.n_gpus_per_node=8
    trainer.nnodes=$nnodes
    trainer.save_freq=$save_freq
    trainer.test_freq=$test_freq
    trainer.total_epochs=$total_epochs
    trainer.total_training_steps=$total_training_steps
)

########################### launch ###########################
torchrun \
    --nnodes=$nnodes \
    --node_rank=$node_rank \
    --nproc_per_node=8 \
    --master_addr=$master_addr \
    --master_port=$master_port \
    -m verl.trainer.sft_trainer \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${DFLASH_CONFIG[@]}" \
    "${ENGINE[@]}" \
    "${TRAINER[@]}" \
    "${PROFILER[@]}" \
    "$@"
