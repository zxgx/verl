#!/usr/bin/env bash
# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# A/B the drafter-only benchmark between two checkouts of verl, over the two
# dimensions the split-KV cost model turns on: the context per rank and the draft
# query count. Same shapes, same seeds, same GPUs -- only the code differs.
#
#     BASE=/tmp/verl_base examples/rl_spec/profiling/local_splitkv_ab.sh
#
# Writes one json line per (tree, point, mode) to /tmp/splitkv_ab/*.jsonl.

set -uo pipefail

HEAD_TREE=${HEAD_TREE:-/opt/tiger/verl_sp}
BASE=${BASE:-/tmp/verl_base}
OUT=${OUT:-/tmp/splitkv_ab}
GPUS=${GPUS:-8}
ITERS=${ITERS:-10}
MODES=${MODES:-usp,ring,split_kv}
mkdir -p "$OUT"

# ctx:anchors -- with block_size 16 the query count is anchors * 16, so the pairs below
# hold (tokens/GPU)/Q at 1, 2, 4 through the context and then reach 4 and 8 again by
# cutting Q instead. That separates "more context" from "fewer queries", which the cost
# model says are the same knob.
POINTS=${POINTS:-"65536:512 131072:512 262144:512 65536:128 131072:128"}

# The drafter's real geometry matters to one of the changes under test: projecting the
# queries before the gather trades q_proj compute for wire, and the exchange rate is
# `n_heads * head_dim` against `hidden_size`. The 35B-A3B drafter has 4096 against 2048, so
# the benchmark's default square geometry would price that trade at 1:1 and flatter it.
# Pass GEOM= to override; the default is that drafter, 8 layers and all.
GEOM=${GEOM:-"--hidden 2048 --kv-heads 4 --intermediate 6144 --draft-layers 8 --target-layers 5"}

for tree in base head; do
  root=$([ "$tree" = base ] && echo "$BASE" || echo "$HEAD_TREE")
  for point in $POINTS; do
    ctx=${point%%:*}
    anchors=${point##*:}
    tag="${tree}_ctx${ctx}_a${anchors}"
    echo "=== $tag"
    # A fresh port per point: a finished rendezvous holds its socket in TIME_WAIT long
    # enough that the next point cannot bind it.
    (cd "$root" && PYTHONPATH="$root" torchrun --nproc_per_node="$GPUS" --master_port=$((29000 + RANDOM % 2000)) \
        examples/rl_spec/profiling/bench_draft_sp.py \
        --ctx "$ctx" --num-anchors "$anchors" --modes "$MODES" --iters "$ITERS" \
        $GEOM --mask-arith --json "$OUT/${tag}.jsonl") 2>&1 | rg -v "^\[|Warning|warn" | tail -8
  done
done
