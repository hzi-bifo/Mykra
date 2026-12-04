#!/bin/bash
# ==============================================================================
# Mykra 3B Single-Nucleotide Foundation Model — JUWELS Booster Slurm Script
# Target: 128 nodes x 4 NVIDIA A100 (40 GB) = 512 GPUs (scales cleanly to 256 nodes / 1,024 GPUs)
#
# Usage (Stage 1: 8k bp pretraining):
#   sbatch --account=<YOUR_JSC_PROJECT> \
#     --export=ALL,CONTAINER_IMAGE=/p/project/.../ngc_pytorch_25.02-py3.sif,\
#     MEGATRON_DIR=/p/project/.../Megatron-LM,\
#     DATA_PATH_FILE=/p/scratch/.../metagenome_megatron_data_paths.txt,\
#     CHECKPOINT_DIR=/p/scratch/.../ckpts/mykra_3b_8k \
#     train/train_juwels_booster.sbatch
#
# Usage (Stage 2: 64k or 128k bp context extension, intra-node CP=4 over NVLink):
#   sbatch --account=<YOUR_JSC_PROJECT> \
#     --export=ALL,STAGE=extend64k,LOAD_DIR=/p/scratch/.../ckpts/mykra_3b_8k,\
#     CHECKPOINT_DIR=/p/scratch/.../ckpts/mykra_3b_64k,... \
#     train/train_juwels_booster.sbatch
# ==============================================================================

#SBATCH --job-name=mykra-3b
#SBATCH --account=YOUR_JSC_PROJECT
# Note: 128 nodes runs directly in standard `booster`; use `largebooster` if scaling to 256+ nodes.
#SBATCH --partition=booster
#SBATCH --nodes=128
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=1
#SBATCH --time=24:00:00
#SBATCH --requeue
# Send SIGTERM to the batch shell 5 min before walltime; our trap forwards SIGTERM to srun,
# waits for Megatron's --exit-signal-handler checkpoint save, and calls `scontrol requeue`.
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail

mkdir -p logs

# ------------------------------------------------------------------------------
# 1. Paths & Required Environment Variables
# ------------------------------------------------------------------------------
SUBMIT_BASE="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -z "${REPO_DIR:-}" ]]; then
  if [[ -f "${SUBMIT_BASE}/train/model_config.sh" ]]; then
    REPO_DIR="${SUBMIT_BASE}"
  elif [[ -f "${SUBMIT_BASE}/model_config.sh" ]]; then
    REPO_DIR="$(cd "${SUBMIT_BASE}/.." && pwd)"
  else
    echo "Error: Could not locate train/model_config.sh from ${SUBMIT_BASE}; set REPO_DIR explicitly." >&2
    exit 1
  fi
fi

CONTAINER_IMAGE="${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to your NGC PyTorch .sif path}"
MEGATRON_DIR="${MEGATRON_DIR:?Set MEGATRON_DIR to your Megatron-LM checkout path}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to a shared scratch/project checkpoint path}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${CHECKPOINT_DIR}/tensorboard}"

if [[ -n "${DATA_PATH_FILE:-}" ]]; then
  if [[ ! -f "${DATA_PATH_FILE}" ]]; then
    echo "Error: DATA_PATH_FILE not found: ${DATA_PATH_FILE}" >&2
    exit 1
  fi
  DATA_PATH="$(cat "${DATA_PATH_FILE}")"
fi
export DATA_PATH="${DATA_PATH:?Set DATA_PATH or DATA_PATH_FILE (from mykra-prep --keep-shards)}"
export MEGATRON_DIR CHECKPOINT_DIR TENSORBOARD_DIR

# JUWELS compute nodes have no outbound internet: default async Lustre checkpoints & offline WandB
export ASYNC_CKPT="${ASYNC_CKPT:-1}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export CKPT_AUTO_PRUNE="${CKPT_AUTO_PRUNE:-1}"
export CKPT_KEEP_LAST="${CKPT_KEEP_LAST:-3}"
export CKPT_KEEP_EVERY="${CKPT_KEEP_EVERY:-5000}"

mkdir -p "${CHECKPOINT_DIR}" "${TENSORBOARD_DIR}"

# Source shared 3B Megatron-Core architecture & stage configuration
# shellcheck source=model_config.sh
source "${REPO_DIR}/train/model_config.sh"
verify_mykra_ascii_shards

# ------------------------------------------------------------------------------
# 2. JUWELS Booster Modules, InfiniBand Networking & Dynamic Apptainer Binds
# ------------------------------------------------------------------------------
if command -v module >/dev/null 2>&1; then
  module load Apptainer-Tools 2>/dev/null || module load apptainer 2>/dev/null || true
fi

# JUWELS Booster InfiniBand IPoIB hostname requires the 'i' suffix
MASTER_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_ADDR="${MASTER_NODE}i"
export MASTER_PORT="${MASTER_PORT:-29500}"

export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS=4
export CUDA_DEVICE_MAX_CONNECTIONS=1
export PMIX_SECURITY_MODE=native

# Force NCCL / Gloo onto InfiniBand HDR200 (ib0) and avoid silent TCP fallback
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export NCCL_IB_TIMEOUT=50
export NCCL_IB_RETRY_CNT=10
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export TORCH_NCCL_BLOCKING_WAIT=1

# Ensure cache dirs sit on fast scratch rather than small JSC $HOME (override APPTAINERENV_* from model_config.sh)
export TRITON_CACHE_DIR="${CHECKPOINT_DIR}/.triton_cache"
export TORCH_EXTENSIONS_DIR="${CHECKPOINT_DIR}/.torch_extensions"
export APPTAINERENV_TRITON_CACHE_DIR="${CHECKPOINT_DIR}/.triton_cache_ngc"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${CHECKPOINT_DIR}/.inductor_cache_ngc"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}" "${APPTAINERENV_TRITON_CACHE_DIR}" "${APPTAINERENV_TORCHINDUCTOR_CACHE_DIR}"

# Build BIND_PATHS dynamically from existing host directories so Apptainer never fails on unmounted paths
if [[ -z "${BIND_PATHS:-}" ]]; then
  CANDIDATE_BINDS=("/p/project" "/p/scratch" "/p/largedata" "/p/data1" "/p/fastdata" "${REPO_DIR}" "${MEGATRON_DIR}" "${CHECKPOINT_DIR}")
  if [[ -n "${LOAD_DIR:-}" ]]; then
    CANDIDATE_BINDS+=("${LOAD_DIR}")
  fi
  if [[ -n "${WANDB_SAVE_DIR:-}" ]]; then
    CANDIDATE_BINDS+=("${WANDB_SAVE_DIR}")
  fi
  if [[ -n "${DATA_CACHE_DIR:-}" ]]; then
    CANDIDATE_BINDS+=("${DATA_CACHE_DIR}")
  fi
  # Also include parent dirs of all shard prefixes in DATA_PATH / VALID_DATA_PATH / TEST_DATA_PATH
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
  IFS=, eval 'BIND_PATHS="${EXISTING_BINDS[*]}"'
fi

echo "=========================================================================="
echo "Mykra JUWELS Booster Run | Job ID: ${SLURM_JOB_ID}"
echo "  Nodes      : ${SLURM_NNODES} x 4 A100 40GB (${SLURM_NTASKS} GPUs total)"
echo "  Master     : ${MASTER_ADDR}:${MASTER_PORT}"
echo "  Model/Stage: MODEL_SIZE=${MODEL_SIZE}, STAGE=${STAGE}, SEQ_LEN=${SEQ_LENGTH}, CP=${CP_SIZE}, LR=${LR}, USE_FSDP=${USE_FSDP}"
echo "  Batch      : MBS=${MICRO_BATCH_SIZE}, GBS=${GLOBAL_BATCH_SIZE}"
echo "  Checkpoints: ${CHECKPOINT_DIR} (async=${ASYNC_CKPT}, auto_prune=${CKPT_AUTO_PRUNE}, keep_last=${CKPT_KEEP_LAST}, keep_every=${CKPT_KEEP_EVERY})"
echo "  TensorBoard: ${TENSORBOARD_DIR}"
echo "  Container  : ${CONTAINER_IMAGE}"
echo "  Bind Paths : ${BIND_PATHS}"
echo "=========================================================================="

# ------------------------------------------------------------------------------
# 3. Launch via Background srun + Graceful Pre-Walltime Checkpoint & Requeue Trap
# ------------------------------------------------------------------------------
REQUEUE_REQUESTED=0
SRUN_PID=""

handle_pre_walltime() {
  echo "[slurm-signal] Caught pre-walltime signal; forwarding SIGTERM to Megatron ranks to save checkpoint..."
  REQUEUE_REQUESTED=1
  if [[ -n "${SRUN_PID}" ]]; then
    scancel --signal=TERM "${SLURM_JOB_ID}.0" 2>/dev/null || kill -TERM "${SRUN_PID}" 2>/dev/null || true
  fi
}
trap handle_pre_walltime TERM USR1

srun --kill-on-bad-exit=1 --cpu-bind=cores \
  apptainer exec --nv \
    --bind "${BIND_PATHS}" \
    --env PYTHONPATH="${MEGATRON_DIR}:${PYTHONPATH:-}" \
    "${CONTAINER_IMAGE}" \
    bash -c '
      export RANK=${SLURM_PROCID}
      export LOCAL_RANK=${SLURM_LOCALID}
      export WORLD_SIZE=${SLURM_NTASKS}
      export CUDA_VISIBLE_DEVICES=0,1,2,3
      exec python3 -u "'"${MEGATRON_DIR}"'/pretrain_gpt.py" "$@"
    ' -- "${MEGATRON_ALL_ARGS[@]}" &
SRUN_PID=$!

set +e
wait "${SRUN_PID}"
EXIT_CODE=$?
set -e

post_leg_housekeeping() {
  # Export latest training/validation metrics CSV + Markdown summary from Slurm logs
  if [[ -f "${REPO_DIR}/scripts/manage_checkpoints.py" ]]; then
    python3 "${REPO_DIR}/scripts/manage_checkpoints.py" parse-logs "${SUBMIT_BASE}/logs" \
      --csv "${CHECKPOINT_DIR}/training_metrics.csv" \
      --summary-md "${CHECKPOINT_DIR}/training_summary.md" >/dev/null 2>&1 || true

    # Rotate rolling ~40 GB optimizer checkpoints while keeping last N + milestone steps
    if [[ "${CKPT_AUTO_PRUNE}" == "1" ]]; then
      python3 "${REPO_DIR}/scripts/manage_checkpoints.py" prune "${CHECKPOINT_DIR}" \
        --keep-last "${CKPT_KEEP_LAST}" \
        --keep-every "${CKPT_KEEP_EVERY}" \
        --remove-incomplete || true
    fi

    # Zero-overhead post-leg TensorBoard biological/biome/MFU snapshot (runs once after srun exits, before archiving)
    if [[ "${TB_SIDECAR_EVAL:-1}" == "1" && -f "${REPO_DIR}/scripts/tb_eval_sidecar.py" ]]; then
      HOLDOUT_SRC="${HOLDOUT_DIR:-${REPO_DIR}/ref_db/holdout}"
      EUK_SRC="${EUK_VIRUS_FNA:-${REPO_DIR}/ref_db/eukaryotic_viruses/eukaryotic_viruses.fna.gz}"
      apptainer exec --nv --bind "${BIND_PATHS}" "${CONTAINER_IMAGE}" \
        python3 "${REPO_DIR}/scripts/tb_eval_sidecar.py" \
          --checkpoint-dir "${CHECKPOINT_DIR}" \
          --tensorboard-dir "${TENSORBOARD_DIR}" \
          --model-size "${MODEL_SIZE}" \
          --seq-length "${SEQ_LENGTH}" \
          --holdout-dir "${HOLDOUT_SRC}" \
          --euk-virus-fna "${EUK_SRC}" \
          --log-dir "${SUBMIT_BASE}/logs" \
          --world-size "$((SLURM_NNODES * GPUS_PER_NODE))" \
          --device cuda:0 \
          --latest-only || true
    fi

    # Optionally archive verified milestone checkpoints + TensorBoard logs from /p/scratch to /p/project
    if [[ -n "${CKPT_ARCHIVE_DIR:-}" ]]; then
      python3 "${REPO_DIR}/scripts/manage_checkpoints.py" archive "${CHECKPOINT_DIR}" \
        --dest "${CKPT_ARCHIVE_DIR}" \
        --milestones-only --every "${CKPT_KEEP_EVERY}" --latest || true
    fi
  fi
}

if [[ "${REQUEUE_REQUESTED}" == "1" ]]; then
  # Wait again if `wait` was interrupted by the signal trap while Megatron is still saving checkpoint
  set +e
  wait "${SRUN_PID}" 2>/dev/null
  set -e
  post_leg_housekeeping
  echo "[slurm-signal] Checkpoint save & housekeeping finished; requeuing Slurm job ${SLURM_JOB_ID} for next 24h slot..."
  scontrol requeue "${SLURM_JOB_ID}"
  exit 0
fi

post_leg_housekeeping
exit "${EXIT_CODE}"
