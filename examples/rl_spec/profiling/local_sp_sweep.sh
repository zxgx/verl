#!/usr/bin/env bash
# The drafter-only counterpart of run_sp_sweep.sh: sweeps the SP patterns over context length
# and Ulysses size on one node, with no base model in the step.
#
# Its purpose is not to predict the cluster's step time but to isolate the patterns. The base
# forward is ~80% of a real step and identical across modes, so it only dilutes the difference;
# here a pattern's cost is the whole measurement. The drafter is built to the real config's
# shape (8 layers, 5 target layers, hidden 2048, 32 heads over 4 KV heads), because the
# per-layer costs of ring and split_kv are paid once per draft layer and a 1-layer stand-in
# understates them by 8x.
#
# One Ulysses group spans every process, so `--nproc_per_node` *is* the Ulysses size, and a
# point's tokens per GPU is ctx/sp -- the quantity that sets memory. A point that does not fit
# prints OOM for that mode and the sweep continues.
#
#   bash examples/rl_spec/profiling/local_sp_sweep.sh
#   sp_sizes="8" ctx_lens="1048576" bash examples/rl_spec/profiling/local_sp_sweep.sh
set -uo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$script_dir/../../.." && pwd)
cd "$repo_root"
export PYTHONPATH=${PYTHONPATH:-$repo_root}

sp_sizes=${sp_sizes:-"8 4 2"}
ctx_lens=${ctx_lens:-"131072 262144 524288 1048576"}
modes=${modes:-"usp,ring,split_kv"}
iters=${iters:-3}
warmup=${warmup:-2}
# The real Qwen3.5-35B-A3B drafter, so the per-layer costs land at their true weight.
shape=${shape:-"--draft-layers 8 --target-layers 5 --hidden 2048 --heads 32 --kv-heads 4 \
    --head-dim 128 --intermediate 6144 --block-size 16 --num-anchors 512"}
out_dir=${out_dir:-/tmp/local_sp_sweep_$(date +%Y%m%d_%H%M%S)}
# A point that wedges must not take the sweep with it; the largest shapes here take minutes.
point_timeout=${point_timeout:-1500}

mkdir -p "$out_dir"
results=$out_dir/results.jsonl
echo "local sweep -> $out_dir"

port=31000
for sp in $sp_sizes; do
    for ctx in $ctx_lens; do
        port=$((port + 1))
        tag=sp${sp}_ctx$((ctx / 1024))k
        echo "=========== $tag ($((ctx / sp / 1024))k tokens/GPU) ==========="
        timeout "$point_timeout" torchrun --nproc_per_node="$sp" --master_port="$port" \
            examples/rl_spec/profiling/bench_draft_sp.py \
            --ctx "$ctx" --iters "$iters" --warmup "$warmup" --modes "$modes" \
            --json "$results" $shape > "$out_dir/$tag.log" 2>&1
        rc=$?
        grep -E "^(mode|usp|ring|split_kv|cfp) " "$out_dir/$tag.log" | sed 's/^/  /'
        [ "$rc" -ne 0 ] && echo "  point exited $rc (see $out_dir/$tag.log)"
        # torchrun leaves the GPUs busy for a moment after a crash; give them time to drain
        # so the next point does not measure the previous one's memory.
        sleep 5
    done
done

echo "===== local sweep summary ====="
python3 "$script_dir/summarize_local_sweep.py" "$results"
