#!/usr/bin/env bash
# Parameterized DFlash drafter throughput benchmark across the four draft
# sequence-parallel patterns: cfp, usp, ring and split_kv (see
# verl/models/transformers/dflash/sp_patterns.py).
#
# This is the launcher every sp{N}_seq{L}k_{mode}.sh wrapper in this directory
# delegates to; run those rather than this file directly (or set the knobs below
# yourself). Derived from ../run_qwen3_5_35b_a3b_dflash_warmup_veomni.sh, with two
# changes that make a run comparable across the sweep:
#
#   * the corpus is replaced by SyntheticSFTDataset, so every step processes
#     exactly `total_seq_len` tokens per DP rank instead of a long-tailed draw;
#   * trainer.perf_profile_steps arms the lightweight step/memory probe
#     (verl/utils/perf_profiler.py) on a few post-warmup steps, which logs perf/*
#     to the console and wandb next to the loss.
#
# The probe reports a partition of the step -- `perf/step_time_ms` splits into
# base_forward + drafter_forward + base_backward + drafter_backward + optimizer +
# unattributed -- plus `perf/drafter_share_pct` and `perf/mem_peak_{allocated,reserved}_gb`,
# all taken from the rank that set the step's wall clock. Use summarize_sweep.py rather
# than reading a single step: it medians the measured window and flags runs whose steps
# disagree.
#
# Why a step here is seconds rather than the tens of seconds a production SFT step takes:
# a step is deliberately ONE micro-batch per rank (see micro_batch_size_per_gpu below and
# train_batch_size under "derived shapes"), and with `freeze_base=True` there is no base
# backward at all -- the base only forwards to produce the drafter's context. A real run
# accumulates many micro-batches per step and backprops the base as well. That difference
# is exactly what makes this a drafter benchmark: every configuration measures the same
# single unit of drafter work, with nothing amortized over it.
set -xeuo pipefail

# verl is not installed into site-packages: `-m verl.trainer.sft_trainer` only resolves when
# the working directory is the repo root, so run from there regardless of where this was
# invoked from. Both paths are resolved to absolute form *before* the cd, since the wrappers
# in this directory invoke this script by a relative path.
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../../.." && pwd)
cd "$repo_root"

# ---- sweep knobs ----
# Drafter parallelism inside the Ulysses group:
#   cfp      all-gather the context, partition the draft blocks, no collective in the
#            draft fwd/bwd; every rank re-projects the whole context.
#   usp      keep the context sharded, two all-to-alls per layer switch the shard
#            dimension between sequence and attention head.
#   ring     keep the context sharded and rotate the K/V shards, merging the per-hop
#            partial attentions locally; point-to-point, sp-1 hops per layer.
#   split_kv keep the K/V put and move the queries, merging partials with a
#            log-sum-exp reduction; per-layer traffic independent of context length.
sp_mode=${sp_mode:-cfp}
usp_size=${usp_size:-4}
# Build the flex BlockMask by interval arithmetic instead of over the whole (query, key)
# grid: no grid, no compile, and flat in the shape, so unlike `flex_mask_compile` it is
# usable when the packed length varies. 2.6 ms and 18 MiB at 8192 queries against a 128k
# context, against 38.7 ms and 10.9 GiB eager, for a bitwise-identical mask. It supersedes
# both other builds when set, and matches what the trainer now does by default -- set 0 to
# price the eager grid that runs 13-17 measured. See `DFlashConfig.flex_mask_arith`.
flex_mask_arith=${flex_mask_arith:-1}
# Build the eager grid under torch.compile: viable only here, since a profiling point holds
# one shape for its whole run and pays the ~25 s compile once inside the discarded warmup,
# where a real dataset varies the shape per batch and pays it again and again. Dead unless
# `flex_mask_arith=0`, which is strictly better at every shape measured.
flex_mask_compile=${flex_mask_compile:-0}
# Tokens per micro-batch per DP rank (an Ulysses group shares one micro-batch), i.e.
# the quantity that sets activation memory. Split evenly over the micro-batch.
total_seq_len=${total_seq_len:-32768}
# Samples per micro-batch. Raising this is how a point reaches a long *packed* context
# without any single sample outrunning the base model's position range: `total_seq_len`
# is split evenly over the micro-batch and each sample's position ids restart at zero,
# so 4 x 256k packs a megatoken step whose largest position is 256k. See the
# max_position_embeddings check below, which is what a step past the range fails on.
#
# It also scales the drafter's work: `num_anchors` is per *sample*, so the draft query
# length is `micro_batch_size_per_gpu * num_anchors * block_size`. Scale
# `dflash_num_anchors` down by the same factor to hold that fixed and keep the
# measurement comparable across micro-batch sizes.
#
# With `flex_mask_compile=0` the query length also sets a memory ceiling, because the
# eager mask build materializes the whole (q_len, kv_len) grid at 9.3 bytes per pair and
# under USP every rank pays the *global* grid: 512 anchors at a micro-batch of 8 tried to
# allocate 40 GiB and OOMed at every Ulysses size while CFP survived on its 1/sp slice.
# Compiled, that grid is never written and the ceiling is gone.
#
# This does not change the base model's work either way: context tokens per GPU are
# total_seq_len/usp_size regardless of how the micro-batch is divided into samples.
micro_batch_size_per_gpu=${micro_batch_size_per_gpu:-1}

nnodes=${nnodes:-4}
n_gpus_per_node=${n_gpus_per_node:-8}
ep_size=${ep_size:-8}
seqlen_bucket_size=${seqlen_bucket_size:-1024}
# The sweep target (Qwen3.5-35B-A3B) is a MoE, so expert parallelism and the router
# auxiliary loss are on by default. Set moe=0 for a dense base such as the Qwen3.5-4B
# used for local verification: `output_router_logits` has no meaning there, and expert
# parallelism has nothing to shard.
moe=${moe:-1}

# ---- model ----
model_path=${model_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B}
dflash_draft_path=${dflash_draft_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-35B-A3B-DFlash}
dflash_draft_config_path=${dflash_draft_config_path:-$dflash_draft_path/config.json}

# ---- derived shapes ----
world_size=$((nnodes * n_gpus_per_node))
if [ $((world_size % usp_size)) -ne 0 ]; then
    echo "usp_size=$usp_size does not divide world_size=$world_size" >&2
    exit 1
fi
dp_size=$((world_size / usp_size))
# Exactly one micro-batch per DP rank per step, so `perf/step_time_ms` and the
# per-micro-batch numbers describe the same unit of work in every configuration.
train_batch_size=$((dp_size * micro_batch_size_per_gpu))
if [ $((total_seq_len % micro_batch_size_per_gpu)) -ne 0 ]; then
    echo "total_seq_len=$total_seq_len is not divisible by micro_batch_size_per_gpu=$micro_batch_size_per_gpu" >&2
    exit 1
fi
sample_seq_len=$((total_seq_len / micro_batch_size_per_gpu))
max_length=${max_length:-$sample_seq_len}

# A sample longer than the base model's position range still runs -- RoPE is computed from
# the position ids rather than read out of a table, so it extrapolates silently instead of
# raising -- and the numbers it produces describe a regime the model was never trained for.
# Pack more samples per micro-batch instead: `total_seq_len` divides over the micro-batch,
# and each sample's position ids restart at zero.
max_position_embeddings=$(python3 - "$model_path" <<'PY' 2>/dev/null || echo 0
import json, sys
cfg = json.load(open(f"{sys.argv[1].rstrip('/')}/config.json"))
cfg = cfg.get("text_config", cfg)
print(int(cfg.get("max_position_embeddings", 0)))
PY
)
if [ "${max_position_embeddings:-0}" -gt 0 ] && [ "$sample_seq_len" -gt "$max_position_embeddings" ]; then
    echo "FATAL: each sample is $sample_seq_len tokens but $model_path supports" >&2
    echo "  $max_position_embeddings positions. Raise micro_batch_size_per_gpu to" >&2
    echo "  $(( (total_seq_len + max_position_embeddings - 1) / max_position_embeddings )) or more" >&2
    echo "  (and scale dflash_num_anchors down by the same factor)." >&2
    exit 1
fi

# ---- profiling window ----
# Kernel autotuning, torch.compile and JIT shape specialization all settle over the first
# steps, so measure well past the warmup. Measure a *wide* window and let the summarizer
# take the median: three steps cannot tell a steady state from a one-off stall, and the
# summarizer reports the spread over this window as the run's own noise floor. The window
# runs to the last step, so no sweep point pays for steps it does not report.
perf_profile_steps=${perf_profile_steps:-[10,11,12,13,14,15,16,17,18,19]}
total_training_steps=${total_training_steps:-20}
# Enough rows that the sweep never wraps the epoch inside the measured window.
synthetic_num_samples=${synthetic_num_samples:-$((train_batch_size * (total_training_steps + 5)))}

seq_tag=$((total_seq_len / 1024))k
project_name=${project_name:-dflash_sp_profiling}
exp_name=${exp_name:-dflash_prof_${sp_mode}_sp${usp_size}_seq${seq_tag}}
default_local_dir=${default_local_dir:-checkpoints/${project_name}/${exp_name}}

export NCCL_DEBUG=WARN
export VERL_SFT_LOGGING_LEVEL=INFO
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

# ===================================== Torch profiler (optional) =====================
# Orthogonal to the perf probe above: this emits chrome traces and is off by default,
# because tracing perturbs the very step times the sweep is measuring. Enable with
# `profile=1` only when a number needs to be explained kernel by kernel.
profile=${profile:-0}
profile_start=${profile_start:-16}
profile_end=${profile_end:-17}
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
dflash_num_speculative_tokens=${dflash_num_speculative_tokens:-$((dflash_block_size - 1))}
dflash_loss_type=${dflash_loss_type:-e2e_tv}
dflash_kl_direction=${dflash_kl_direction:-forward}
dflash_loss_temperature=${dflash_loss_temperature:-1.0}
dflash_e2e_tv_reduce_granularity=${dflash_e2e_tv_reduce_granularity:-token}
dflash_loss_backend=${dflash_loss_backend:-triton}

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
    model.dflash.loss_backend=$dflash_loss_backend
    model.dflash.method=dflash
    model.dflash.num_speculative_tokens=$dflash_num_speculative_tokens
    model.dflash.e2e_tv_reduce_granularity=$dflash_e2e_tv_reduce_granularity
    model.dflash.sp_mode=$sp_mode
    model.dflash.flex_mask_compile=$([ "$flex_mask_compile" = 1 ] && echo true || echo false)
    model.dflash.flex_mask_arith=$([ "$flex_mask_arith" = 1 ] && echo true || echo false)
)

# ===================================== Data =====================================
# Fixed-shape random rows: no parquet, no tokenizer-dependent length distribution.
DATA=(
    data.train_files=null
    data.val_files=null
    data.train_batch_size=$train_batch_size
    data.micro_batch_size_per_gpu=$micro_batch_size_per_gpu
    data.pad_mode=no_padding
    data.use_dynamic_bsz=False
    data.max_length=$max_length
    data.truncation=right
    data.num_workers=2
    data.custom_cls.path=pkg://verl.utils.dataset.synthetic_sft_dataset
    data.custom_cls.name=SyntheticSFTDataset
    +data.synthetic_total_seq_len=$total_seq_len
    +data.synthetic_prompt_ratio=${synthetic_prompt_ratio:-0.25}
    +data.synthetic_num_samples=$synthetic_num_samples
)

MODEL=(
    model=hf_model
    model.path=$model_path
    model.trust_remote_code=True
    model.use_remove_padding=True
    model.enable_gradient_checkpointing=False
)
MOE=()
if [ "$moe" = "1" ]; then
    MODEL+=( +model.override_config.text_config.output_router_logits=True )
    MOE=(
        engine.expert_parallel_size=$ep_size
        engine.moe_implementation=fused_triton
        engine.load_balancing_loss_implementation=triton
    )
fi

ENGINE=(
    engine=veomni
    optim=veomni
    engine.param_offload=False
    engine.optimizer_offload=False
    engine.enable_full_shard=True
    engine.ulysses_parallel_size=$usp_size
    engine.seqlen_bucket_size=$seqlen_bucket_size
    engine.attn_implementation=flash_attention_2
    engine.rms_norm_implementation=liger_kernel
    engine.swiglu_mlp_implementation=liger_kernel
    engine.rotary_pos_emb_implementation=liger_kernel
    engine.cross_entropy_loss_implementation=liger_kernel
    engine.mixed_precision=True
    optim.lr=$dflash_lr
    optim.weight_decay=$dflash_weight_decay
    optim.lr_warmup_steps_ratio=0.04
    optim.lr_scheduler_type=cosine
    optim.clip_grad=1.0
)

TRAINER=(
    trainer.logger=${logger:-'["console","wandb"]'}
    trainer.default_local_dir=$default_local_dir
    trainer.project_name=$project_name
    trainer.experiment_name=$exp_name
    trainer.n_gpus_per_node=$n_gpus_per_node
    trainer.nnodes=$nnodes
    trainer.save_freq=-1
    trainer.test_freq=-1
    trainer.total_epochs=1
    trainer.total_training_steps=$total_training_steps
    trainer.perf_profile_steps=$perf_profile_steps
    # The trainer always checkpoints on the last step. A benchmark has no weights
    # worth keeping, and writing a 35B shard set per sweep point is neither cheap
    # nor free of side effects, so nothing is persisted.
    checkpoint.save_contents=[]
    # ...but the last-step save still creates `global_step_N/` holding rank 0's dataloader
    # state, on rank 0's node-local disk. Re-running the same point on the same checkout then
    # deadlocks under resume_mode=auto: each rank looks for the latest checkpoint on its own
    # filesystem, so the 8 ranks on node 0 find step N and call load_checkpoint -- which ends
    # in a barrier -- while the other 24 find nothing, skip it, and walk on. That barrier
    # never completes, and the point hangs before its first step with no output to say why.
    trainer.resume_mode=disable
)

########################### launch ###########################
start_time=$(date +%Y%m%d)_$(date +%H%M%S)
mkdir -p logs

TRAIN_ARGS=(
    -m verl.trainer.sft_trainer
    "${DATA[@]}"
    "${MODEL[@]}"
    "${DFLASH_CONFIG[@]}"
    "${ENGINE[@]}"
    "${MOE[@]}"
    "${TRAINER[@]}"
    "${PROFILER[@]}"
    "$@"
)

# ---- launcher ----
# `ray`  : the trial owns a Ray cluster and runs this script once, as the Ray job driver
#          (Ray-on-Arnold). torchrun has to be fanned out to every node from here --
#          see ray_torchrun.py for why ARNOLD_ID cannot be used as node_rank.
# `torchrun`: the ordinary SPMD case -- this same script is started on every node, which is
#          how the examples/sft/* jobs and a single-node dev box run.
# `auto` : pick `ray` when a Ray cluster answers, else `torchrun`.
launcher=${launcher:-auto}
if [ "$launcher" = "auto" ]; then
    if ray status >/dev/null 2>&1; then launcher=ray; else launcher=torchrun; fi
fi

if [ "$launcher" = "ray" ]; then
    RAY_TORCHRUN_LOG_DIR=${RAY_TORCHRUN_LOG_DIR:-logs/${exp_name}-${start_time}} \
    python3 "$script_dir/ray_torchrun.py" \
        --nnodes="$nnodes" \
        --nproc-per-node="$n_gpus_per_node" \
        --cwd="$repo_root" \
        -- "${TRAIN_ARGS[@]}" 2>&1 | tee logs/${exp_name}-${start_time}.log
else
    # Cluster-provided rendezvous, with single-node defaults. 29500 and the range around it
    # are reserved in the Arnold pod netns (torchrun fails with EADDRINUSE, or binds but is
    # unreachable from peers), so an Arnold-allocated port is preferred when present.
    node_rank=${NODE_RANK:-${ARNOLD_ID:-0}}
    master_addr=${MASTER_ADDR:-${ARNOLD_WORKER_0_HOST:-localhost}}
    master_port=${MASTER_PORT:-${ARNOLD_WORKER_0_PORT:-29500}}
    torchrun \
        --nnodes=$nnodes \
        --node_rank=$node_rank \
        --nproc_per_node=$n_gpus_per_node \
        --master_addr=$master_addr \
        --master_port=$master_port \
        "${TRAIN_ARGS[@]}" 2>&1 | tee logs/${exp_name}-${start_time}.log
fi
