#!/usr/bin/env bash
# DFlash drafter benchmark: cfp sequence parallelism, Ulysses size 8,
# 16k tokens per micro-batch per DP rank (micro batch 8 -> 2048 tokens/sample).
# 4 nodes x 8 GPUs = 32 GPUs. Compare against sp8_seq16k_usp.sh.
set -euo pipefail
cd "$(dirname "$0")"
sp_mode=cfp usp_size=8 total_seq_len=16384 bash run_dflash_sp_profiling.sh "$@"
