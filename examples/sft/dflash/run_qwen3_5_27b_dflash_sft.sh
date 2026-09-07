#!/usr/bin/env bash
# ============================================================================
# DFlash drafter SFT from scratch on Qwen3.5-27B -- trains the CE / KL / TV
# drafters (one full run per loss type, sequentially), frozen base, veomni.
#
# This is the multi-node driver: run THIS SAME SCRIPT on every worker node. It
# reads the rendezvous env (NNODES / NODE_RANK / MASTER_ADDR / MASTER_PORT, with
# ByteDance ARNOLD_* fallbacks) and launches one distributed torchrun job per
# loss arm via run_qwen3_5_4b_dflash_sft.sh (model-agnostic; the name says 4b but
# MODEL_PATH overrides it).
#
# Defaults target 4 nodes x 8xH100 (SP=2 -> DP=16, offload off): ~0.8 day/epoch/arm
# (~26 s/step x 2693 steps). Default TOTAL_EPOCHS=6 -> ~4.8 days/arm, ~14 days for
# all three arms; set TOTAL_EPOCHS=1 for a single-pass run. On 1 node it just runs
# slower (SP=2 -> DP=4).
#
# IMPORTANT (multi-node): MODEL_PATH, DFLASH_DRAFT_PATH and DATA_DIR must be
# reachable from EVERY node -- either on shared storage (HDFS) or staged at the
# same local path on each node. Local /opt/tiger paths on one node are NOT visible
# to the others.
#
# Quick scaling check before the full epoch (recommended, ~10 min):
#   TOTAL_TRAINING_STEPS=10 LOSS_TYPES=ce bash run_qwen3_5_27b_dflash_sft.sh
# Full run (all three arms):
#   bash run_qwen3_5_27b_dflash_sft.sh
# One arm only:
#   LOSS_TYPES=tv bash run_qwen3_5_27b_dflash_sft.sh
# ============================================================================
set -xeuo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

# ---- paths (override via env; must be reachable from all nodes) ----
MODEL_PATH=${MODEL_PATH:-/opt/tiger/models/Qwen3.5-27B}                 # frozen verifier (the data's source model)
DFLASH_DRAFT_PATH=${DFLASH_DRAFT_PATH:-/opt/tiger/draft-cfg-qwen3.5-27b} # config-only dir (no weights -> from scratch)
DATA_DIR=${DATA_DIR:-/opt/tiger/dflash-data}                            # LOCAL parquet dir; stage the 16 shards here first.
                                                                        # Do NOT point at HDFS FUSE directly: 8 ranks doing seeky
                                                                        # parquet reads over FUSE collapse to ~12 MB/s (hours to load).
                                                                        # Stage: mkdir -p /opt/tiger/dflash-data && cp <hdfs>/data-000*-of-00016.parquet /opt/tiger/dflash-data/
OUT_DIR=${OUT_DIR:-/opt/tiger/out}                                      # MUST be a writable, PERSISTENT mount (writable HDFS FUSE).
                                                                        # Node-local disk (/opt/tiger, ...) is WIPED when the Arnold trial
                                                                        # stops -> drafters lost. Checkpoints + the drafter export both land
                                                                        # under here: $OUT_DIR/dflash-sft-27b-<loss>/global_step_*/{,dflash/}.
                                                                        # The guard below refuses node-local / read-only OUT_DIR.
LOSS_TYPES=${LOSS_TYPES:-"ce kl tv"}                                     # which arms to train, in order

# ---- scale / hyperparameters (num_anchors etc. left at code defaults: NOT tuned) ----
NPROC=${NPROC:-8}                       # GPUs per node
SP_SIZE=${SP_SIZE:-2}                    # ulysses sequence-parallel; DP = (NNODES*NPROC)/SP_SIZE
MAX_LENGTH=${MAX_LENGTH:-16384}          # packed sequence cap (truncation=right)
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-256}
DFLASH_LOSS_BACKEND=${DFLASH_LOSS_BACKEND:-chunked}  # chunked (validated) | triton (faster) | torch
DFLASH_SP_MODE=${DFLASH_SP_MODE:-cfp}                # cfp | usp | ring | split_kv -- see examples/rl_spec/README.md
# Frozen 27B base fits resident on H100 (peak ~56/80 GB); keep params on-GPU instead
# of CPU-offloading them -> avoids a per-microbatch CPU<->GPU shuffle that made steps
# ~8x slower (206 s/step -> target ~26 s/step). Set True only if you hit OOM.
PARAM_OFFLOAD=${PARAM_OFFLOAD:-False}
OPTIMIZER_OFFLOAD=${OPTIMIZER_OFFLOAD:-False}
SAVE_FREQ=${SAVE_FREQ:--1}               # -1 = save only the final drafter; set e.g. 1000 for intermediate/resumable saves
TOTAL_EPOCHS=${TOTAL_EPOCHS:-6}          # passes over the dataset per arm (2693 steps/epoch); each arm trains from scratch
TOTAL_TRAINING_STEPS=${TOTAL_TRAINING_STEPS:-null}   # null = TOTAL_EPOCHS full epochs; set a small int for a quick check (caps steps)

# ---- multi-node rendezvous (cluster-provided; single-node defaults) ----
export NNODES=${NNODES:-${ARNOLD_WORKER_NUM:-1}}
export NODE_RANK=${NODE_RANK:-${ARNOLD_ID:-${RANK:-0}}}
export MASTER_ADDR=${MASTER_ADDR:-${ARNOLD_WORKER_0_HOST:-localhost}}
# Prefer the ARNOLD-allocated worker-0 port: on this cluster the default 29500 (and
# the whole 294xx/295xx range) is reserved in the pod netns -> torchrun EADDRINUSE.
# ARNOLD_WORKER_0_PORT is guaranteed free and open across workers.
export MASTER_PORT=${MASTER_PORT:-${ARNOLD_WORKER_0_PORT:-29500}}

# ---- persistence guard: checkpoints + the dflash drafter export land under OUT_DIR ----
# Arnold wipes node-local disk when the trial stops, so a local OUT_DIR means the
# trained drafters vanish at teardown. Fail fast instead of training for days and
# losing them. OUT_DIR must be a writable, persistent mount (a RW HDFS FUSE mount).
case "${OUT_DIR}" in
    /opt/tiger/*|/opt/tiger|/tmp/*|/home/*|/root/*|./*|checkpoints|checkpoints/*)
        if [ "${ALLOW_LOCAL_OUT:-0}" != "1" ]; then
            echo "FATAL: OUT_DIR='${OUT_DIR}' is node-local and will be WIPED when the trial stops." >&2
            echo "       Point it at a writable persistent HDFS mount, e.g.:" >&2
            echo "         OUT_DIR=/mnt/hdfs/<writable-mount>/dflash-sft-out bash $0" >&2
            echo "       (or set ALLOW_LOCAL_OUT=1 for a deliberately throwaway local run)." >&2
            exit 1
        fi
        echo "WARNING: OUT_DIR='${OUT_DIR}' is node-local (ALLOW_LOCAL_OUT=1) -- outputs are throwaway." >&2 ;;
esac
if ! mkdir -p "${OUT_DIR}" 2>/dev/null || ! touch "${OUT_DIR}/.write_test.$$" 2>/dev/null; then
    echo "FATAL: OUT_DIR='${OUT_DIR}' is not writable (read-only mount?). Attach it read-write." >&2
    exit 1
fi
rm -f "${OUT_DIR}/.write_test.$$"

# ---- env fixes (this machine, local model) ----
export HF_HUB_OFFLINE=1                                  # model is local; no HF lookups
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # reduce allocator fragmentation

# build the 16-shard train_files list (Hydra list literal)
TRAIN_FILES="["
for shard in $(seq -w 0 15); do
    TRAIN_FILES+="${DATA_DIR}/data-000${shard}-of-00016.parquet,"
done
TRAIN_FILES="${TRAIN_FILES%,}]"

for LT in ${LOSS_TYPES}; do
    echo "===================== DFlash SFT (Qwen3.5-27B): loss_type=${LT} ====================="
    # Drain GPUs: a prior arm's finished/crashed torchrun leaks ~tens of GB for ~1
    # min until the driver reaps it; starting the next arm into that OOMs.
    for _ in $(seq 1 40); do
        used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | sort -rn | head -1)
        [ "${used:-0}" -lt 4000 ] && break
        sleep 15
    done

    ENGINE=veomni \
    MODEL_PATH="${MODEL_PATH}" \
    DFLASH_DRAFT_PATH="${DFLASH_DRAFT_PATH}" \
    TRAIN_FILES="${TRAIN_FILES}" \
    VAL_FILES=null \
    SP_SIZE="${SP_SIZE}" \
    MAX_LENGTH="${MAX_LENGTH}" \
    TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE}" \
    MICRO_BATCH_SIZE_PER_GPU=1 \
    PARAM_OFFLOAD="${PARAM_OFFLOAD}" \
    OPTIMIZER_OFFLOAD="${OPTIMIZER_OFFLOAD}" \
    DFLASH_LOSS_BACKEND="${DFLASH_LOSS_BACKEND}" \
    DFLASH_SP_MODE="${DFLASH_SP_MODE}" \
    DFLASH_LOSS_TYPE="${LT}" \
    EXPERIMENT_NAME="dflash_sft_27b_${LT}" \
        bash "${HERE}/run_qwen3_5_4b_dflash_sft.sh" "${NPROC}" "${OUT_DIR}/dflash-sft-27b-${LT}" \
            trainer.logger='["console"]' \
            trainer.total_epochs="${TOTAL_EPOCHS}" \
            trainer.total_training_steps="${TOTAL_TRAINING_STEPS}" \
            trainer.save_freq="${SAVE_FREQ}"

    echo "===================== done: ${LT} -> ${OUT_DIR}/dflash-sft-27b-${LT} ====================="
done
