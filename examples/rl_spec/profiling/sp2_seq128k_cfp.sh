#!/usr/bin/env bash
# DFlash drafter benchmark: cfp sequence parallelism, Ulysses size 2,
# 128k tokens per micro-batch per DP rank (micro batch 8 -> 16384 tokens/sample).
# 4 nodes x 8 GPUs = 32 GPUs. Compare against sp2_seq128k_usp.sh.
set -euo pipefail
cd "$(dirname "$0")"
sp_mode=cfp usp_size=2 total_seq_len=131072 bash run_dflash_sp_profiling.sh "$@"
