#!/bin/bash
# ==============================================================================
# Meta-Evo 3B Single-Nucleotide Foundation Model — JUWELS Booster Slurm Script
# Target: 256 nodes x 4 NVIDIA A100 (40 GB) = 1,024 GPUs (pure BF16, InfiniBand HDR)
#
# Usage (Stage 1: 8k bp pretraining):
#   sbatch --account=<YOUR_JSC_PROJECT> \
#     --export=ALL,CONTAINER_IMAGE=/p/project/.../ngc_pytorch_25.02-py3.sif,\
#     MEGATRON_DIR=/p/project/.../Megatron-LM,\
#     DATA_PATH_FILE=/p/scratch/.../metagenome_megatron_data_paths.txt,\
#     CHECKPOINT_DIR=/p/scratch/.../ckpts/meta_evo_3b_8k \
#     train/train_juwels_booster.sbatch
#
# Usage (Stage 2: 64k or 128k bp context extension, intra-node CP=4 over NVLink):
#   sbatch --account=<YOUR_JSC_PROJECT> \
#     --export=ALL,STAGE=extend64k,LOAD_DIR=/p/scratch/.../ckpts/meta_evo_3b_8k,\
#     CHECKPOINT_DIR=/p/scratch/.../ckpts/meta_evo_3b_64k,... \
#     train/train_juwels_booster.sbatch
# ==============================================================================

#SBATCH --job-name=meta-evo-3b
#SBATCH --account=YOUR_JSC_PROJECT
# Note: Use `largebooster` if your JSC allocation requires it for 256+ nodes (booster max is often 128/256 nodes).
#SBATCH --partition=booster
#SBATCH --nodes=256
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=1
#SBATCH --time=24:00:00
#SBATCH --requeue
# Send SIGTERM 5 min before walltime so Megatron's --exit-signal-handler saves cleanly before requeue
#SBATCH --signal=B:TERM@300
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail

mkdir -p logs

# ------------------------------------------------------------------------------
# 1. Paths & Required Environment Variables
# ------------------------------------------------------------------------------
REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
CONTAINER_IMAGE="${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to your NGC PyTorch .sif path}"
MEGATRON_DIR="${MEGATRON_DIR:?Set MEGATRON_DIR to your Megatron-LM checkout path}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:?Set CHECKPOINT_DIR to a shared scratch/project checkpoint path}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${CHECKPOINT_DIR}/tensorboard}"

# Load DATA_PATH from *_megatron_data_paths.txt if DATA_PATH_FILE is provided
if [[ -n "${DATA_PATH_FILE:-}" ]]; then
  if [[ ! -f "${DATA_PATH_FILE}" ]]; then
    echo "Error: DATA_PATH_FILE not found: ${DATA_PATH_FILE}" >&2
    exit 1
  fi
  DATA_PATH="$(cat "${DATA_PATH_FILE}")"
fi
export DATA_PATH="${DATA_PATH:?Set DATA_PATH or DATA_PATH_FILE (from meta-evo-prep --keep-shards)}"
export CHECKPOINT_DIR TENSORBOARD_DIR

mkdir -p "${CHECKPOINT_DIR}" "${TENSORBOARD_DIR}"

# Source shared 3B Megatron-Core architecture & stage configuration
# shellcheck source=model_config.sh
source "${REPO_DIR}/train/model_config.sh"

# ------------------------------------------------------------------------------
# 2. JUWELS Booster Modules, InfiniBand Networking & NCCL Tuning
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

# Ensure cache dirs sit on fast scratch rather than small JSC $HOME
export TRITON_CACHE_DIR="${CHECKPOINT_DIR}/.triton_cache"
export TORCH_EXTENSIONS_DIR="${CHECKPOINT_DIR}/.torch_extensions"
mkdir -p "${TRITON_CACHE_DIR}" "${TORCH_EXTENSIONS_DIR}"

# Bind mounts for JSC filesystems (adjust if your project uses additional mount points)
BIND_PATHS="${BIND_PATHS:-/p/project,/p/scratch,/p/fastdata,${REPO_DIR},${MEGATRON_DIR}}"

echo "=========================================================================="
echo "Meta-Evo JUWELS Booster Run | Job ID: ${SLURM_JOB_ID}"
echo "  Nodes      : ${SLURM_NNODES} x 4 A100 40GB (${SLURM_NTASKS} GPUs total)"
echo "  Master     : ${MASTER_ADDR}:${MASTER_PORT}"
echo "  Model/Stage: MODEL_SIZE=${MODEL_SIZE}, STAGE=${STAGE}, SEQ_LEN=${SEQ_LENGTH}, CP=${CP_SIZE}, USE_FSDP=${USE_FSDP}"
echo "  Batch      : MBS=${MICRO_BATCH_SIZE}, GBS=${GLOBAL_BATCH_SIZE}"
echo "  Checkpoints: ${CHECKPOINT_DIR}"
echo "  Container  : ${CONTAINER_IMAGE}"
echo "=========================================================================="

# ------------------------------------------------------------------------------
# 3. Launch Megatron-Core pretrain_gpt.py across 1,024 GPUs via srun + Apptainer
# ------------------------------------------------------------------------------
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
    ' -- "${MEGATRON_ALL_ARGS[@]}"
