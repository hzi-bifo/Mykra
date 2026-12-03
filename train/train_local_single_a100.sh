#!/usr/bin/env bash
# ==============================================================================
# Meta-Evo Local Single-A100 Smoke Test & Architecture Verification Script
#
# Runs the exact same Megatron-Core `pretrain_gpt.py` + `model_config.sh` +
# `.bin`/`.idx` dataloader on a single A100 server (40 GB or 80 GB).
#
# If DATA_PATH is omitted, automatically generates a small synthetic metagenome
# `.bin`/`.idx` dataset with `meta-evo-prep` so you can test end-to-end immediately.
#
# Examples:
#   # 1. Bare host / Conda / inside running NGC Docker container:
#   MEGATRON_DIR=/path/to/Megatron-LM bash train/train_local_single_a100.sh
#
#   # 2. Via Apptainer .sif image:
#   CONTAINER_IMAGE=/path/to/ngc_pytorch.sif MEGATRON_DIR=/path/to/Megatron-LM \
#     bash train/train_local_single_a100.sh
#
#   # 3. Test full 3B architecture on an A100 80 GB (on 40 GB, default auto-selects 350m):
#   MODEL_SIZE=3b SEQ_LENGTH=4096 MEGATRON_DIR=/path/to/Megatron-LM \
#     bash train/train_local_single_a100.sh
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MEGATRON_DIR="${MEGATRON_DIR:?Set MEGATRON_DIR to your NVIDIA Megatron-LM directory}"
WORK_DIR="${WORK_DIR:-${REPO_DIR}/local_smoke_run}"
mkdir -p "${WORK_DIR}"

# Auto-detect A100 VRAM to pick a safe default MODEL_SIZE on 1 GPU
if [[ -z "${MODEL_SIZE:-}" ]]; then
  GPU_MEM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || echo 40960)"
  if [[ "${GPU_MEM_MB}" -ge 70000 ]]; then
    MODEL_SIZE="3b"
    echo "[local-a100] Detected ${GPU_MEM_MB} MiB GPU -> testing full MODEL_SIZE=3b on 1 GPU"
  else
    MODEL_SIZE="350m"
    echo "[local-a100] Detected ${GPU_MEM_MB} MiB GPU -> defaulting to MODEL_SIZE=350m for 1x A100 40GB (3B FP32 optimizer needs >40GB on 1 GPU; override with MODEL_SIZE=1b or 3b)"
  fi
fi

export MODEL_SIZE
export STAGE="${STAGE:-pretrain}"
export SEQ_LENGTH="${SEQ_LENGTH:-4096}"
export CP_SIZE=1
export TP_SIZE=1
export PP_SIZE=1
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-4}"
export TRAIN_ITERS="${TRAIN_ITERS:-20}"
export LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-4}"
export SAVE_INTERVAL="${SAVE_INTERVAL:-10}"
export EVAL_INTERVAL="${EVAL_INTERVAL:-10}"
export EVAL_ITERS="${EVAL_ITERS:-2}"
export LOG_INTERVAL="${LOG_INTERVAL:-1}"
export DATA_WORKERS="${DATA_WORKERS:-2}"
export CHECKPOINT_DIR="${CHECKPOINT_DIR:-${WORK_DIR}/checkpoints}"
export TENSORBOARD_DIR="${TENSORBOARD_DIR:-${WORK_DIR}/tensorboard}"
mkdir -p "${CHECKPOINT_DIR}" "${TENSORBOARD_DIR}"

# Generate a tiny synthetic Megatron .bin/.idx dataset if DATA_PATH is not provided
if [[ -z "${DATA_PATH:-}" ]]; then
  SYNTH_FA="${WORK_DIR}/synth_metagenome.fa"
  SYNTH_PREFIX="${WORK_DIR}/synth_dataset"
  if [[ ! -f "${SYNTH_PREFIX}.bin" ]]; then
    echo "[local-a100] Generating ~16 Mbp synthetic FASTA + Megatron .bin/.idx in ${WORK_DIR}..."
    python3 -c "
import random
rng = random.Random(42)
block = ''.join(rng.choices('ACGT', k=16384))
with open('${SYNTH_FA}', 'w') as f:
    for i in range(1000):
        f.write(f'>contig_{i}\n{block}\n')
"
    if [[ -x "${REPO_DIR}/rust/target/release/meta-evo-prep" ]]; then
      "${REPO_DIR}/rust/target/release/meta-evo-prep" prepare \
        --input "${SYNTH_FA}" --output-prefix "${SYNTH_PREFIX}" \
        --chunk-size 8192 --exact-chunk-tokens --threads 4
    else
      python3 "${REPO_DIR}/python/meta_evo_prep.py" prepare \
        --input "${SYNTH_FA}" --output-prefix "${SYNTH_PREFIX}" \
        --chunk-size 8192 --exact-chunk-tokens --threads 4
    fi
  fi
  export DATA_PATH="${SYNTH_PREFIX}"
fi

# Use full activation checkpointing when testing 3B on a single GPU
if [[ "${MODEL_SIZE}" == "3b" ]]; then
  export FULL_RECOMPUTE=1
fi

# Source shared architecture & Megatron flags (identical code path to JUWELS Booster)
# shellcheck source=model_config.sh
source "${REPO_DIR}/train/model_config.sh"

export CUDA_DEVICE_MAX_CONNECTIONS=1
export MASTER_ADDR="127.0.0.1"
export MASTER_PORT="${MASTER_PORT:-29501}"
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

echo "=========================================================================="
echo "Meta-Evo Single-A100 Smoke Test"
echo "  MODEL_SIZE=${MODEL_SIZE} | SEQ_LENGTH=${SEQ_LENGTH} | MBS=${MICRO_BATCH_SIZE} | GBS=${GLOBAL_BATCH_SIZE} | ITERS=${TRAIN_ITERS}"
echo "  DATA_PATH=${DATA_PATH}"
echo "  CHECKPOINT_DIR=${CHECKPOINT_DIR}"
echo "=========================================================================="

if [[ -n "${CONTAINER_IMAGE:-}" ]]; then
  apptainer exec --nv \
    --bind "${REPO_DIR},${MEGATRON_DIR},${WORK_DIR}" \
    --env PYTHONPATH="${MEGATRON_DIR}:${PYTHONPATH:-}" \
    "${CONTAINER_IMAGE}" \
    python3 -u "${MEGATRON_DIR}/pretrain_gpt.py" "${MEGATRON_ALL_ARGS[@]}"
else
  PYTHONPATH="${MEGATRON_DIR}:${PYTHONPATH:-}" \
    python3 -u "${MEGATRON_DIR}/pretrain_gpt.py" "${MEGATRON_ALL_ARGS[@]}"
fi
