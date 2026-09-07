#!/usr/bin/env bash
# Sweep the DFlash drafter's sequence-parallel patterns (cfp, usp, ring, split_kv) over
# Ulysses size and sequence length, as one job.
#
# Runs `sp_modes x usp_sizes x seq_lens` points sequentially, each a short
# run_dflash_sp_profiling.sh run whose last steps are measured by
# verl/utils/perf_profiler.py, then prints a comparison table.
#
# The point of sweeping sequence length is that the patterns have different asymptotics:
# usp and ring both move O(context) per layer while split_kv moves O(draft queries), so
# their ranking is expected to change along this axis rather than being a constant. The
# crossover is predicted at `total_seq_len / usp_size ~ Q`, where `Q = mbs * num_anchors *
# block_size` is the draft query count -- so the micro-batch size is the second axis, and
# the only one that moves Q without touching a model config.
#
# Two properties make the resulting numbers comparable:
#
#   * all arms of a given point run back to back, so a slow node or a noisy neighbour
#     affects every arm rather than biasing one;
#   * a point that fails (OOM is the expected reason at long sequence x small Ulysses size)
#     is recorded and the sweep continues; a failure is a data point, not a reason to lose
#     the rest.
#
# How the mask is built is a sweep-level choice, because it changes which patterns can run
# at all. `flex_mask_compile` needs one compile per (query, key) shape, which an RL rollout
# does not have, so it was never the operative case; the eager build that replaced it in runs
# 13-25 writes a dense (query, key) grid at ~9.3 bytes per pair, and that grid is not evenly
# shared -- under usp every rank masks the whole context, while ring and split_kv mask only
# their own shard. It cost usp 20-46 GiB and OOMed five arms of run 25 outright.
#
# `flex_mask_arith` (the default here) removes the grid without compiling anything: the same
# BlockMask from interval arithmetic, 2.6 ms and 18 MiB at 8192 queries against a 128k
# context. So this sweep prices the patterns against each other with the mask no longer
# subsidising the sharded ones, and it can reach shapes usp could not previously fit.
#
# Usage:
#   bash examples/rl_spec/profiling/run_sp_sweep.sh
#   points="16:262144:2 8:131072:1" bash examples/rl_spec/profiling/run_sp_sweep.sh
#   seq_lens="16384 32768" usp_sizes="8" bash examples/rl_spec/profiling/run_sp_sweep.sh
set -uo pipefail

# Resolve the helpers absolutely, then run from the repo root: verl is not installed into
# site-packages, so `-m verl.trainer.sft_trainer` resolves to this checkout only from there.
script_dir=$(cd "$(dirname "$0")" && pwd)
repo_root=$(cd "$script_dir/../../.." && pwd)
cd "$repo_root"

# ---- sweep matrix ----
# `points` is an explicit list of `usp_size:total_seq_len:micro_batch_size_per_gpu[:anchors]`,
# run in the order given, so the arms that decide the question come first: three runs in a row
# were ended by a platform restart 3-4 hours in, and a restart begins the grid again.
#
# Left empty, it falls back to the cross product of the three lists below.
#
# `total_seq_len` is the packed length of a micro-batch, which the dataset divides into
# `micro_batch_size_per_gpu` samples whose position ids each restart at zero. So the pair
# sets two independent quantities: the context per rank is `total_seq_len / usp_size`, and
# the drafter's query count is `mbs * num_anchors * block_size`. Their ratio is what the
# patterns' ranking is predicted to turn on. Note the runner refuses a point whose samples
# are longer than the base model's position range, which caps mbs=1 at 256k.
#
# The optional fourth field sets `dflash_num_anchors` for that point alone, which is the
# other -- and cleaner -- way to move the query count: it changes nothing about the sequence,
# the sample split or the base model, only how many draft blocks are supervised. That makes a
# ratio series possible where every arm shares one shape, and it reaches ratios the length
# axis cannot, since a sample may not exceed the base model's position range. Every mode at a
# point gets the same anchor count, so the within-point comparison is unaffected; across
# points a smaller count is a smaller drafter, so read those series as scaling, not as
# throughput at the production anchor budget.
points=${points:-""}
seq_lens=${seq_lens:-"32768 65536 131072 262144"}
# 16 crosses the node boundary (8 GPUs per node), which is the regime the patterns were
# designed to separate: Ulysses moves O(context) per layer over an all-to-all and split-KV
# moves O(draft queries) over an all-gather, a distinction NVLink hides but the network
# does not.
usp_sizes=${usp_sizes:-"8 4 2 16"}
mbs_list=${mbs_list:-"2"}
# 1 = arithmetic mask build (no grid, no compile), 0 = torch's eager grid build. Runs 13-25
# used 0; a point run both ways prices the grid itself.
flex_mask_arith=${flex_mask_arith:-1}
sp_modes=${sp_modes:-"usp ring split_kv"}
point_timeout=${point_timeout:-3600}

# The default for points that do not name their own: `num_anchors` is per sample, so at a
# fixed anchor count the draft query count moves with the micro-batch size alone.
default_num_anchors=${dflash_num_anchors:-512}

if [ -z "$points" ]; then
    for total_seq_len in $seq_lens; do
        for usp_size in $usp_sizes; do
            for mbs in $mbs_list; do
                points="$points $usp_size:$total_seq_len:$mbs"
            done
        done
    done
fi

export total_training_steps=${total_training_steps:-20}
export perf_profile_steps=${perf_profile_steps:-[10,11,12,13,14,15,16,17,18,19]}
export nnodes=${nnodes:-4}
export n_gpus_per_node=${n_gpus_per_node:-8}

project_name=${project_name:-dflash_sp_profiling}
export project_name

# Results live on node-local disk; the trial log is what makes them durable.
#
# This used to default straight to /mnt/hdfs/__MERLIN_USER_DIR__ so the numbers would outlive the
# trial. That put a network filesystem on the sweep's critical path for no benefit: everything
# this script prints is captured in the trial log, which the platform keeps after the trial ends,
# so stdout is already the persistent channel. The mount, meanwhile, can wedge -- and when it did,
# `mkdir -p` on it blocked in an uninterruptible wait that no signal could clear, so the sweep
# hung here before its first point with nothing in the trial log to say why, and the stuck process
# outlived even the run that spawned it.
#
# So: write locally, print the parts worth keeping to stdout, and mirror to HDFS at the very end
# on a best-effort basis (see the end of this script). Set results_dir= to override, including
# back to an HDFS path if you want the old behavior.
results_dir=${results_dir:-/opt/tiger/${project_name}/$(date +%Y%m%d_%H%M%S)}
mkdir -p "$results_dir" || { echo "FATAL: cannot create results_dir=$results_dir" >&2; exit 1; }
echo "sweep results -> $results_dir (on $(hostname)); summary is echoed to this log at the end"

# ---- rendezvous smoke test ----
# Loading a 35B MoE takes minutes before the first collective, so a bad master address or a
# blocked rendezvous port would otherwise surface deep inside the first point. Prove the
# launcher works first; it costs about a minute.
skip_smoke_test=${skip_smoke_test:-0}
if [ "$skip_smoke_test" != "1" ]; then
    echo "===== rendezvous smoke test ($nnodes x $n_gpus_per_node) ====="
    smoke_launcher=${launcher:-auto}
    if [ "$smoke_launcher" = "auto" ]; then
        if ray status >/dev/null 2>&1; then smoke_launcher=ray; else smoke_launcher=torchrun; fi
    fi
    if [ "$smoke_launcher" = "ray" ]; then
        RAY_TORCHRUN_LOG_DIR="$results_dir/smoke_test" \
        python3 "$script_dir/ray_torchrun.py" --nnodes="$nnodes" --nproc-per-node="$n_gpus_per_node" \
            --cwd="$repo_root" \
            -- "$script_dir/rendezvous_smoke_test.py" 2>&1 | tee "$results_dir/smoke_test.log"
    else
        torchrun --nnodes="$nnodes" --node_rank="${NODE_RANK:-${ARNOLD_ID:-0}}" \
            --nproc_per_node="$n_gpus_per_node" \
            --master_addr="${MASTER_ADDR:-${ARNOLD_WORKER_0_HOST:-localhost}}" \
            --master_port="${MASTER_PORT:-${ARNOLD_WORKER_0_PORT:-29500}}" \
            "$script_dir/rendezvous_smoke_test.py" 2>&1 | tee "$results_dir/smoke_test.log"
    fi
    if ! grep -q "\[smoke\] OK" "$results_dir/smoke_test.log"; then
        echo "FATAL: rendezvous smoke test failed -- not starting the sweep. See $results_dir/smoke_test.log" >&2
        exit 1
    fi
    echo "===== smoke test OK ====="
fi

# ---- drain GPUs between points ----
# A finished torchrun's memory is only released when the driver reaps its children, which lags
# by up to a minute; starting the next point into that leftover allocation shows up as a
# spurious OOM. Waiting is cheaper than losing a point.
drain_gpus() {
    for _ in $(seq 1 40); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
        [ "${used:-0}" -lt 4000 ] && return 0
        sleep 15
    done
    echo "WARNING: GPUs still hold ${used:-?} MiB after draining" >&2
}

summary="$results_dir/sweep_status.tsv"
printf 'status\tusp_size\ttotal_seq_len\tmbs\tanchors\tsp_mode\texp_name\tseconds\n' > "$summary"
consecutive_failures=0

for point in $points; do
    IFS=: read -r usp_size total_seq_len mbs anchors <<< "$point"
    mbs=${mbs:-1}
    anchors=${anchors:-$default_num_anchors}
        for sp_mode in $sp_modes; do
            seq_tag=$((total_seq_len / 1024))k
            # The anchor count is part of the name because it is part of the point: a ratio
            # series holds (sp, length, mbs) fixed and moves only this, so leaving it out
            # would have several points overwrite one log and collapse into one row.
            exp_name=dflash_prof_${sp_mode}_sp${usp_size}_seq${seq_tag}_mbs${mbs}_a${anchors}
            log="$results_dir/${exp_name}.log"
            echo "=========== $exp_name ==========="
            drain_gpus
            started=$(date +%s)
            # A point's own output goes to the local log, which makes a hung point
            # indistinguishable from a slow one in the trial log -- a run once sat silent for
            # 36 minutes on its first point with nothing to say where. Heartbeat the log's
            # newest line so the phase it reached (model load, compile, step loop) is visible,
            # and cap the point so a wedge costs one arm rather than the whole sweep. The cap
            # has to clear the slowest arm the grid can legitimately produce: at 1M tokens over
            # 2 ranks the base forward alone is ~90 s per step for 25 steps.
            (
                while sleep 60; do
                    printf '  [%s] %s: %s\n' "$(date +%H:%M:%S)" "$exp_name" \
                        "$(tr '\r' '\n' < "$log" 2>/dev/null | grep -v '^[[:space:]]*$' | tail -1 | cut -c1-160)"
                done
            ) &
            heartbeat=$!
            if timeout "$point_timeout" env sp_mode=$sp_mode usp_size=$usp_size total_seq_len=$total_seq_len \
                micro_batch_size_per_gpu=$mbs flex_mask_compile=0 \
                dflash_num_anchors=$anchors \
                flex_mask_arith=$flex_mask_arith \
                exp_name=$exp_name RAY_TORCHRUN_LOG_DIR="$results_dir/${exp_name}_nodes" \
                bash "$script_dir/run_dflash_sp_profiling.sh" > "$log" 2>&1; then
                status=ok
                # The full log stays local (one point is tens of thousands of lines, and 48 of them
                # would swamp the trial log). Echo one line per measured step, so the numbers
                # survive in the trial log even though local disk dies with the trial.
                awk '
                    BEGIN {
                        keep = "^perf/((step_time|drafter_time|drafter_forward_time"
                        keep = keep "|drafter_backward_time|base_forward_time)_ms"
                        keep = keep "|mem_peak_allocated_gb"
                        # What the pattern had to do, not just what it cost: score tiles and
                        # their skew across ranks, key rows through norm/RoPE, wire volume.
                        keep = keep "|draft_attn_tiles_m|draft_attn_tiles_m_imbalance_pct"
                        keep = keep "|draft_kv_elem_rows_m|draft_comm_mb):"
                    }
                    /step:[0-9]+/ {
                        # The step id is pulled from the whole line, not matched as a field:
                        # tqdm writes its bar on the same line, leaving the token glued to it
                        # ("2.09s/it]step:11") on every step but the first.
                        match($0, /step:[0-9]+/)
                        line = substr($0, RSTART, RLENGTH) " "
                        for (i = 1; i <= NF; i++)
                            if ($i ~ keep) line = line $i " "
                        if (line ~ /perf\//) print "  " line
                    }' "$log"
            else
                status=FAILED
                # The tail is torchrun's elastic epilogue, which names the rank that died but
                # never why: a whole grid of failures once read as "exitcode 1" with the OOM
                # that caused them buried thousands of lines up. So lead with the first thing
                # the run actually complained about.
                echo "--- $exp_name FAILED, first error ---" >&2
                # Hydra prints the whole override list under the words "Error executing job",
                # which is three matches' worth of the config we already know and pushed the
                # actual exception out of the echo -- an OOM at the first step read as nothing
                # but "exitcode 1" in the trial log. Drop that line and keep looking.
                tr '\r' '\n' < "$log" \
                    | grep -vF "Error executing job with overrides" \
                    | grep -m 3 -E "Error|Exception|FATAL|Traceback|out of memory" >&2 || true
                echo "--- $exp_name FAILED, last 25 lines ---" >&2
                tail -25 "$log" >&2
            fi
            kill "$heartbeat" 2>/dev/null
            wait "$heartbeat" 2>/dev/null
            printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
                "$status" "$usp_size" "$total_seq_len" "$mbs" "$anchors" "$sp_mode" "$exp_name" \
                "$(($(date +%s) - started))" >> "$summary"
            echo "=========== $exp_name -> $status ==========="
            # An arm fails on its own account (an OOM at one shape, say), but three in a row
            # means the environment is broken -- a wedged mount, a node that lost its GPUs --
            # and the remaining arms would each burn the timeout proving it again. An OOM is
            # excluded: at the long end of the grid the biggest contexts are expected not to
            # fit, and a run of them says nothing about the machine.
            if [ "$status" = FAILED ] && ! grep -qE "OutOfMemoryError|out of memory" "$log"; then
                consecutive_failures=$((consecutive_failures + 1))
                # Four rather than three, because one parallel shape failing takes all three
                # of its patterns down with it: if sp16's mesh turns out to be unsupported,
                # three consecutive non-OOM failures would abandon a grid whose other nine
                # cells are fine. The next cell resets the counter, so a genuinely broken
                # environment still stops the sweep within four arms.
                if [ "$consecutive_failures" -ge 4 ]; then
                    echo "FATAL: 4 arms failed in a row; abandoning the sweep" >&2
                    break 2
                fi
            else
                consecutive_failures=0
            fi
        done
done

echo "===== sweep status ====="
cat "$summary"
echo "===== SP pattern comparison ====="
python3 "$script_dir/summarize_sweep.py" "$results_dir" | tee "$results_dir/summary.txt"
echo "sweep complete -> $results_dir"

# Best-effort copy to the persistent mount, after every number is already in the trial log above.
# Backgrounded and never waited on: a wedged fuse mount blocks in an uninterruptible wait that
# outlives signals, so this must not be able to hold up the sweep's exit or the hold phase.
# Set mirror_to_hdfs=0 to skip it.
if [ "${mirror_to_hdfs:-1}" = "1" ]; then
    hdfs_dir=/mnt/hdfs/__MERLIN_USER_DIR__/${project_name}/$(basename "$results_dir")
    (
        if mkdir -p "$hdfs_dir" && cp -r "$results_dir/." "$hdfs_dir/"; then
            echo "mirrored results -> $hdfs_dir"
        else
            echo "WARNING: could not mirror to $hdfs_dir; results are at $results_dir on $(hostname)"
        fi
    ) &
fi
