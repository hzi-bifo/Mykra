#!/usr/bin/env bash
# ==============================================================================
# Mykra Local Single/Multi-A100 Smoke Test & Architecture Verification Script
#
# Runs the exact same Megatron-Core `pretrain_gpt.py` + `model_config.sh` +
# `.bin`/`.idx` dataloader on a local A100 server (1, 2, or 4 GPUs; 40 GB or 80 GB).
#
# If DATA_PATH is omitted, automatically generates a small synthetic metagenome
# `.bin`/`.idx` dataset with `mykra-prep` so you can test end-to-end immediately.
#
# Examples:
#   # 1. Single A100 (bare host / Conda / inside running NGC Docker container):
#   MEGATRON_DIR=/path/to/Megatron-LM bash train/train_local_single_a100.sh
#
#   # 2. Via Apptainer .sif image:
#   CONTAINER_IMAGE=/path/to/ngc_pytorch.sif MEGATRON_DIR=/path/to/Megatron-LM \
#     bash train/train_local_single_a100.sh
#
#   # 3. Test 4-GPU intra-node CP=4 context extension locally (if server has 4x A100):
#   NPROC_PER_NODE=4 STAGE=extend64k MODEL_SIZE=350m MEGATRON_DIR=/path/to/Megatron-LM \
#     bash train/train_local_single_a100.sh
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MEGATRON_DIR="${MEGATRON_DIR:?Set MEGATRON_DIR to your NVIDIA Megatron-LM directory}"
WORK_DIR="${WORK_DIR:-${REPO_DIR}/local_smoke_run}"
NPROC_PER_NODE="${NPROC_PER_NODE:-1}"
mkdir -p "${WORK_DIR}"

# Auto-detect A100 VRAM safely (handles missing nvidia-smi or MIG "N/A" output)
if [[ -z "${MODEL_SIZE:-}" ]]; then
  RAW_MEM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
  if [[ "${RAW_MEM}" =~ ^[0-9]+$ ]]; then
    GPU_MEM_MB="${RAW_MEM}"
  else
    GPU_MEM_MB=40960
  fi
  if (( GPU_MEM_MB >= 70000 || NPROC_PER_NODE >= 4 )); then
    MODEL_SIZE="3b"
    echo "[local-gpu] Detected ${NPROC_PER_NODE}x ${GPU_MEM_MB} MiB GPU(s) -> testing full MODEL_SIZE=3b"
  elif (( GPU_MEM_MB <= 20000 )); then
    MODEL_SIZE="125m"
    export SEQ_LENGTH="${SEQ_LENGTH:-2048}"
    echo "[local-gpu] Detected <=20 GiB GPU (${GPU_MEM_MB} MiB, e.g. Tesla T4) -> defaulting to MODEL_SIZE=125m, SEQ_LENGTH=${SEQ_LENGTH} (override with MODEL_SIZE=350m)"
  else
    MODEL_SIZE="350m"
    echo "[local-gpu] Detected ${NPROC_PER_NODE}x ${GPU_MEM_MB} MiB GPU -> defaulting to MODEL_SIZE=350m for 1x A100 40GB (override with MODEL_SIZE=1b or 3b)"
  fi
fi

export MODEL_SIZE MEGATRON_DIR
export STAGE="${STAGE:-pretrain}"
if [[ "${STAGE}" == "pretrain" ]]; then
  export SEQ_LENGTH="${SEQ_LENGTH:-4096}"
  export CP_SIZE="${CP_SIZE:-1}"
else
  export CP_SIZE="${CP_SIZE:-$(( NPROC_PER_NODE >= 4 ? 4 : 1 ))}"
fi
export TP_SIZE="${TP_SIZE:-1}"
export PP_SIZE="${PP_SIZE:-1}"
export MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
DP_LOCAL=$(( NPROC_PER_NODE / (TP_SIZE * PP_SIZE * CP_SIZE) ))
if (( DP_LOCAL < 1 )); then
  echo "Error: NPROC_PER_NODE (${NPROC_PER_NODE}) < TP*PP*CP ($((TP_SIZE * PP_SIZE * CP_SIZE)))" >&2
  exit 1
fi
export GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-$((4 * MICRO_BATCH_SIZE * DP_LOCAL))}"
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

# Resolve DATA_PATH from DATA_PATH_FILE if given (matches train_juwels_booster.sbatch)
if [[ -n "${DATA_PATH_FILE:-}" ]]; then
  if [[ ! -f "${DATA_PATH_FILE}" ]]; then
    echo "Error: DATA_PATH_FILE does not exist: ${DATA_PATH_FILE}" >&2
    exit 1
  fi
  DATA_PATH="$(cat "${DATA_PATH_FILE}")"
  export DATA_PATH
fi

# Generate a tiny synthetic Megatron .bin/.idx dataset if DATA_PATH is not provided
if [[ -z "${DATA_PATH:-}" ]]; then
  SYNTH_FA="${WORK_DIR}/synth_metagenome.fa"
  SYNTH_PREFIX="${WORK_DIR}/synth_dataset"
  if [[ ! -f "${SYNTH_PREFIX}.bin" ]]; then
    echo "[local-a100] Generating ~16 Mbp synthetic FASTA + Megatron .bin/.idx in ${WORK_DIR}..."
    python3 - "${SYNTH_FA}" <<'PY'
import random, sys
rng = random.Random(42)
block = "".join(rng.choices("ACGT", k=16384))
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for i in range(1000):
        f.write(f">contig_{i}\n{block}\n")
PY
    EXTRA_PREP=()
    if [[ -n "${REF_INDEX:-}" && -f "${REF_INDEX}" ]]; then
      EXTRA_PREP+=(--ref-index "${REF_INDEX}" --max-ref-containment "${MAX_REF_CONTAINMENT:-0.05}")
    fi
    if [[ -x "${REPO_DIR}/rust/target/release/mykra-prep" ]]; then
      "${REPO_DIR}/rust/target/release/mykra-prep" prepare \
        --input "${SYNTH_FA}" --output-prefix "${SYNTH_PREFIX}" \
        --chunk-size 8192 --exact-chunk-tokens \
        ${EXTRA_PREP[@]+"${EXTRA_PREP[@]}"} --threads 4
    else
      python3 "${REPO_DIR}/python/mykra_prep.py" prepare \
        --input "${SYNTH_FA}" --output-prefix "${SYNTH_PREFIX}" \
        --chunk-size 8192 --exact-chunk-tokens \
        ${EXTRA_PREP[@]+"${EXTRA_PREP[@]}"} --threads 4
    fi
  fi
  export DATA_PATH="${SYNTH_PREFIX}"
  # Use 90/5/5 split on small synthetic smoke data so val/test splits exceed 128k bp too
  export DATA_SPLIT="${DATA_SPLIT:-900,50,50}"
fi

# Use full activation checkpointing when testing 3B on a single GPU
if [[ "${MODEL_SIZE}" == "3b" && "${NPROC_PER_NODE}" == "1" ]]; then
  export FULL_RECOMPUTE=1
fi

# Source shared architecture & Megatron flags (identical code path to JUWELS Booster)
# shellcheck source=model_config.sh
source "${REPO_DIR}/train/model_config.sh"
verify_mykra_ascii_shards

export CUDA_DEVICE_MAX_CONNECTIONS=1
export MASTER_PORT="${MASTER_PORT:-29501}"

echo "=========================================================================="
echo "Mykra Local A100 Smoke Test (${NPROC_PER_NODE} GPU(s))"
echo "  MODEL_SIZE=${MODEL_SIZE} | STAGE=${STAGE} | SEQ_LENGTH=${SEQ_LENGTH} | CP=${CP_SIZE} | LR=${LR}"
echo "  MBS=${MICRO_BATCH_SIZE} | GBS=${GLOBAL_BATCH_SIZE} | ITERS=${TRAIN_ITERS}"
echo "  DATA_PATH=${DATA_PATH}"
echo "  CHECKPOINT_DIR=${CHECKPOINT_DIR}"
echo "  TENSORBOARD_DIR=${TENSORBOARD_DIR}"
echo "=========================================================================="

if [[ -n "${CONTAINER_IMAGE:-}" ]]; then
  CANDIDATE_BINDS=("${REPO_DIR}" "${MEGATRON_DIR}" "${WORK_DIR}" "${CHECKPOINT_DIR}" "${TENSORBOARD_DIR}")
  # Also bind shard parent directories when DATA_PATH / VALID_DATA_PATH / TEST_DATA_PATH point outside WORK_DIR
  for spec in "${DATA_PATH:-}" "${VALID_DATA_PATH:-}" "${TEST_DATA_PATH:-}"; do
    [[ -z "${spec}" ]] && continue
    # shellcheck disable=SC2206
    DP_TOKS=(${spec})
    if (( ${#DP_TOKS[@]} == 1 )); then
      CANDIDATE_BINDS+=("$(dirname "${DP_TOKS[0]}")")
    else
      for ((i = 1; i < ${#DP_TOKS[@]}; i += 2)); do
        CANDIDATE_BINDS+=("$(dirname "${DP_TOKS[i]}")")
      done
    fi
  done
  EXISTING_BINDS=()
  SEEN_BINDS=":"
  for bp in "${CANDIDATE_BINDS[@]}"; do
    if [[ -d "${bp}" ]]; then
      ABS_BP="$(cd "${bp}" && pwd)"
      if [[ "${SEEN_BINDS}" != *":${ABS_BP}:"* ]]; then
        EXISTING_BINDS+=("${ABS_BP}")
        SEEN_BINDS="${SEEN_BINDS}${ABS_BP}:"
      fi
    fi
  done
  IFS=, eval 'LOCAL_BINDS="${EXISTING_BINDS[*]}"'

  apptainer exec --nv \
    --bind "${LOCAL_BINDS}" \
    --env PYTHONPATH="${MEGATRON_DIR}:${PYTHONPATH:-}" \
    "${CONTAINER_IMAGE}" \
    torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
      "${MEGATRON_DIR}/pretrain_gpt.py" "${MEGATRON_ALL_ARGS[@]}"
else
  PYTHONPATH="${MEGATRON_DIR}:${PYTHONPATH:-}" \
    torchrun --standalone --nproc_per_node="${NPROC_PER_NODE}" --master_port="${MASTER_PORT}" \
      "${MEGATRON_DIR}/pretrain_gpt.py" "${MEGATRON_ALL_ARGS[@]}"
fi

if [[ -f "${REPO_DIR}/scripts/manage_checkpoints.py" ]]; then
  echo ""
  python3 "${REPO_DIR}/scripts/manage_checkpoints.py" status "${CHECKPOINT_DIR}" || true
fi

if [[ "${TB_SIDECAR_EVAL:-1}" == "1" && -f "${REPO_DIR}/scripts/tb_eval_sidecar.py" && -d "${REPO_DIR}/ref_db/holdout" ]]; then
  echo "[local-gpu] Running fast post-run TensorBoard biological & biome sidecar snapshot..."
  if [[ -n "${CONTAINER_IMAGE:-}" && -f "${CONTAINER_IMAGE}" ]]; then
    apptainer exec --nv --bind "${LOCAL_BINDS}" "${CONTAINER_IMAGE}" \
      python3 "${REPO_DIR}/scripts/tb_eval_sidecar.py" \
        --checkpoint-dir "${CHECKPOINT_DIR}" \
        --tensorboard-dir "${TENSORBOARD_DIR}" \
        --model-size "${MODEL_SIZE}" \
        --seq-length "${SEQ_LENGTH}" \
        --holdout-dir "${REPO_DIR}/ref_db/holdout" \
        --euk-virus-fna "${REPO_DIR}/ref_db/eukaryotic_viruses/eukaryotic_viruses.fna.gz" \
        --device cuda --latest-only || true
  else
    python3 "${REPO_DIR}/scripts/tb_eval_sidecar.py" \
      --checkpoint-dir "${CHECKPOINT_DIR}" \
      --tensorboard-dir "${TENSORBOARD_DIR}" \
      --model-size "${MODEL_SIZE}" \
      --seq-length "${SEQ_LENGTH}" \
      --holdout-dir "${REPO_DIR}/ref_db/holdout" \
      --euk-virus-fna "${REPO_DIR}/ref_db/eukaryotic_viruses/eukaryotic_viruses.fna.gz" \
      --device auto --latest-only || true
  fi
fi

echo ""
echo "[local-gpu] View live/recorded TensorBoard curves (+ automated eval sidecar) with:"
echo "  bash scripts/launch_tensorboard.sh \"${CHECKPOINT_DIR}\" --with-eval --model-size ${MODEL_SIZE}"
