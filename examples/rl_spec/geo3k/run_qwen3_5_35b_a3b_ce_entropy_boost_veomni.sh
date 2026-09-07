#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export exp_name=${exp_name:-35b-a3b-ce_entropy_boost}
export dflash_entropy_anchor_alpha=${dflash_entropy_anchor_alpha:-0.5}

exec bash "$script_dir/run_qwen3_5_35b_a3b_ce_veomni.sh" "$@"
