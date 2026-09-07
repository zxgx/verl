#!/usr/bin/env bash
# DFlash drafter benchmark: usp sequence parallelism, Ulysses size 8,
# 128k tokens per micro-batch per DP rank (micro batch 8 -> 16384 tokens/sample).
# 4 nodes x 8 GPUs = 32 GPUs. Compare against sp8_seq128k_cfp.sh.
set -euo pipefail
cd "$(dirname "$0")"
sp_mode=usp usp_size=8 total_seq_len=131072 bash run_dflash_sp_profiling.sh "$@"
