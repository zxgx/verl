#!/usr/bin/env bash
# DFlash drafter benchmark: cfp sequence parallelism, Ulysses size 8,
# 64k tokens per micro-batch per DP rank (micro batch 8 -> 8192 tokens/sample).
# 4 nodes x 8 GPUs = 32 GPUs. Compare against sp8_seq64k_usp.sh.
set -euo pipefail
cd "$(dirname "$0")"
sp_mode=cfp usp_size=8 total_seq_len=65536 bash run_dflash_sp_profiling.sh "$@"
