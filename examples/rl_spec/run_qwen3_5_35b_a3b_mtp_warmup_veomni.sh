#!/usr/bin/env bash
set -xeuo pipefail

# ---- user-adjustable ----
data_dir=${data_dir:-/mnt/hdfs/__MERLIN_USER_DIR__/datasets/reproduced-dflash-dataset-regen-qwen3_5_27b-thinking-v2}
model_path=${model_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B}

nnodes=${nnodes:-1}
node_rank=$ARNOLD_ID #${RANK:-0}
master_addr=${ARNOLD_WORKER_0_HOST:-localhost}
master_port=${MASTER_PORT:-29500}
usp_size=${usp_size:-4}
ep_size=${ep_size:-8}

seqlen_bucket_size=${seqlen_bucket_size:-1024}

project_name=${project_name:-trial_debug}
exp_name=${exp_name:-qwen3_5_35b_a3b_mtp_warmup}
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

# ===================================== MTP =====================================
mtp_lr=${mtp_lr:-3.5e-5}
mtp_weight_decay=${mtp_weight_decay:-0.01}
mtp_loss_coef=${mtp_loss_coef:-1.0}
mtp_loss_type=${mtp_loss_type:-e2e_tv}
mtp_kl_direction=${mtp_kl_direction:-forward}
mtp_e2e_tv_reduce_granularity=${mtp_e2e_tv_reduce_granularity:-token}
mtp_loss_backend=${mtp_loss_backend:-triton}
mtp_num_speculative_tokens=${mtp_num_speculative_tokens:-5}
mtp_loss_decay_gamma=${mtp_loss_decay_gamma:-}
mtp_from_scratch=${mtp_from_scratch:-True}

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
lr_warmup_steps_ratio=${lr_warmup_steps_ratio:-0.03}
total_epochs=${total_epochs:-6}
total_training_steps=${total_training_steps:-10}
save_freq=${save_freq:-1000}
test_freq=${test_freq:--1}

# MTP head config. enable_train=True + freeze_base=True => drafter-only SFT.
MTP_CONFIG=(
    model.mtp.enable=True
    model.mtp.enable_train=True
    model.mtp.enable_rollout=False
    model.mtp.freeze_base=True
    model.mtp.lr=$mtp_lr
    model.mtp.weight_decay=$mtp_weight_decay
    model.mtp.loss_coef=$mtp_loss_coef
    model.mtp.loss_type=$mtp_loss_type
    model.mtp.kl_direction=$mtp_kl_direction
    model.mtp.loss_backend=$mtp_loss_backend
    model.mtp.method=mtp
    model.mtp.num_speculative_tokens=$mtp_num_speculative_tokens
    model.mtp.init_from_scratch=$mtp_from_scratch
    model.mtp.e2e_tv_reduce_granularity=$mtp_e2e_tv_reduce_granularity
)
if [ -n "$mtp_loss_decay_gamma" ]; then
    MTP_CONFIG+=(model.mtp.loss_decay_gamma=$mtp_loss_decay_gamma)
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
    optim.lr=$mtp_lr
    optim.weight_decay=$mtp_weight_decay
    optim.lr_warmup_steps_ratio=$lr_warmup_steps_ratio
    optim.lr_scheduler_type=constant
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
start_time=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs

torchrun \
    --nnodes=$nnodes \
    --node_rank=$node_rank \
    --nproc_per_node=8 \
    --master_addr=$master_addr \
    --master_port=$master_port \
    -m verl.trainer.sft_trainer \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${MTP_CONFIG[@]}" \
    "${ENGINE[@]}" \
    "${TRAINER[@]}" \
    "${PROFILER[@]}" \
    "$@" 2>&1 | tee logs/qwen3_5-35b-a3b-mtp-sft-${start_time}.log
