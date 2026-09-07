#!/usr/bin/env bash
# DFlash drafter benchmark: usp sequence parallelism, Ulysses size 2,
# 16k tokens per micro-batch per DP rank (micro batch 8 -> 2048 tokens/sample).
# 4 nodes x 8 GPUs = 32 GPUs. Compare against sp2_seq16k_cfp.sh.
set -euo pipefail
cd "$(dirname "$0")"
sp_mode=usp usp_size=2 total_seq_len=16384 bash run_dflash_sp_profiling.sh "$@"
