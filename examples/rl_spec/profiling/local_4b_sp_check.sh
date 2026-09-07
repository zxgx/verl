#!/usr/bin/env bash
# Local single-node check of the four DFlash draft SP patterns on Qwen3.5-4B.
#
# Purpose is *not* timing -- one node cannot say anything about a cross-node collective.
# It is the pre-cluster gate required by dev_rule.md: that each pattern runs end to end
# on a real model through the real engine (veomni + FSDP full shard + bf16 mixed
# precision, drafter under flex/Triton), converges to the same drafter loss as CFP, and
# does not deadlock or OOM. Numerical equivalence itself is pinned by
# tests/models/test_dflash_sp_patterns.py; this catches what a unit test cannot -- engine
# wiring, real shapes, real dtypes.
#
# The reported losses are a sanity range, not an equivalence check: the anchor sampler
# draws a fresh broadcast seed every step, so two runs supervise different positions and
# their losses agree only to within the spread across anchor draws (a couple of percent
# here). Exact cross-pattern equivalence needs a pinned anchor set and lives in
# tests/models/test_dflash_sp_patterns.py, which asserts it on the gradient.
#
# Usage:  bash examples/rl_spec/profiling/local_4b_sp_check.sh [extra hydra args...]
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
repo_root=$(cd "$script_dir/../../.." && pwd)
cd "$repo_root"

sp_modes=${sp_modes:-"cfp usp ring split_kv"}
usp_size=${usp_size:-4}
total_seq_len=${total_seq_len:-8192}
n_gpus_per_node=${n_gpus_per_node:-8}
total_training_steps=${total_training_steps:-6}
# 64 blocks x 16 tokens = 1024 draft queries. Small enough to keep a local step quick,
# large enough that every rank owns several blocks at sp=4 (the partition, the padded
# tail block and the cross-rank merge all need more than one block per rank to mean
# anything).
dflash_num_anchors=${dflash_num_anchors:-64}

log_dir=${log_dir:-logs/local_4b_sp_check}
mkdir -p "$log_dir"
summary="$log_dir/summary.tsv"
printf 'sp_mode\tstatus\tseconds\tdflash_loss_last\tstep_time_ms\tdrafter_ms\tmem_gb\n' > "$summary"

for sp_mode in $sp_modes; do
    exp_name=local4b_${sp_mode}_sp${usp_size}
    log="$log_dir/${exp_name}.log"
    started=$(date +%s)
    status=ok
    sp_mode=$sp_mode \
    usp_size=$usp_size \
    total_seq_len=$total_seq_len \
    nnodes=1 \
    n_gpus_per_node=$n_gpus_per_node \
    moe=0 \
    ep_size=1 \
    model_path=${model_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B} \
    dflash_draft_path=${dflash_draft_path:-/mnt/hdfs/__MERLIN_USER_DIR__/hf_models/Qwen3.5-4B-DFlash} \
    dflash_num_anchors=$dflash_num_anchors \
    total_training_steps=$total_training_steps \
    perf_profile_steps="[3,4,5]" \
    project_name=dflash_local_sp_check \
    exp_name=$exp_name \
    logger='["console"]' \
    launcher=torchrun \
        bash "$script_dir/run_dflash_sp_profiling.sh" "$@" > "$log" 2>&1 || status=FAILED

    # The console logger emits ` - key:value - ` pairs, and tqdm keeps every step on one
    # physical line, so match the pairs rather than splitting on newlines. `|` delimits the
    # sed expression because the keys themselves contain `/`.
    last() { grep -oE "$1:[0-9.eE+-]+" "$log" | tail -1 | sed "s|.*$1:||" || true; }
    loss=$(last "actor/dflash/loss")
    step=$(last "perf/step_time_ms")
    draft=$(last "perf/drafter_time_ms")
    mem=$(last "perf/mem_peak_allocated_gb")
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$sp_mode" "$status" "$(($(date +%s) - started))" "${loss:--}" "${step:--}" "${draft:--}" "${mem:--}" \
        >> "$summary"
done

echo
echo "==== local 4B SP pattern check (Qwen3.5-4B, 1 node, sp=$usp_size, seq=$total_seq_len) ===="
awk -F'\t' '{printf "%-10s %-8s %8s %20s %14s %12s %9s\n", $1, $2, $3, $4, $5, $6, $7}' "$summary"
echo
echo "Per-step drafter loss (sanity range only -- anchors are redrawn every step):"
for sp_mode in $sp_modes; do
    printf '  %-10s' "$sp_mode"
    grep -oE "actor/dflash/loss:[0-9.eE+-]+" "$log_dir/local4b_${sp_mode}_sp${usp_size}.log" \
        | sed 's|.*loss:||' | awk '{printf " %.4f", $1}'
    echo
done
echo
echo "logs in $log_dir"
