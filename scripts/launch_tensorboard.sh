#!/usr/bin/env bash
# ==============================================================================
# Mykra TensorBoard & Offline WandB Helper (JUWELS Booster Login & Local A100)
#
# Starts TensorBoard bound safely to 127.0.0.1 (using host `tensorboard` or the
# NGC PyTorch Apptainer `.sif` container automatically), prints the exact SSH
# port-forwarding command for remote viewing, or syncs offline compute-node WandB
# runs from a login node with internet access.
#
# Usage:
#   # 1. Launch TensorBoard (accepts either TENSORBOARD_DIR or parent CHECKPOINT_DIR,
#   #    or multiple named runs like "stage1:/path/tb1,stage2:/path/tb2"):
#   bash scripts/launch_tensorboard.sh /p/scratch/.../ckpts/mykra_3b_8k
#
#   # 2. On JUWELS login node using the NGC Apptainer .sif image:
#   CONTAINER_IMAGE=/p/project/.../ngc_pytorch_25.02-py3.sif \
#     bash scripts/launch_tensorboard.sh /p/scratch/.../ckpts/mykra_3b_8k --port 6006
#
#   # 3. Sync offline compute-node WandB runs from a JUWELS login node:
#   bash scripts/launch_tensorboard.sh --sync-wandb /p/scratch/.../ckpts/mykra_3b_8k/wandb
# ==============================================================================

set -euo pipefail

PORT="${TB_PORT:-6006}"
HOST="${TB_HOST:-127.0.0.1}"
LOGDIR_SPEC=""
SYNC_WANDB_DIR=""
WITH_EVAL="${TB_WITH_EVAL:-0}"
EVAL_MODEL_SIZE="${MODEL_SIZE:-3b}"
EVAL_HOLDOUT_DIR="${HOLDOUT_DIR:-}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# NGC container hygiene (same as train/model_config.sh): ignore ~/.local Python 3.12 user packages that would
# shadow the image's torch, and point Triton at the driver libs mounted by `--nv` (the eval sidecar uses torch).
export APPTAINERENV_PYTHONNOUSERSITE="${APPTAINERENV_PYTHONNOUSERSITE:-1}"
export APPTAINERENV_TRITON_LIBCUDA_PATH="${APPTAINERENV_TRITON_LIBCUDA_PATH:-/.singularity.d/libs}"
# Separate JIT caches: by default Triton (~/.triton/cache) and Inductor ($TMPDIR/torchinductor_$USER) are shared
# with host-side runs. Modules compiled in the container link against its newer glibc, and a host/Conda run with
# the same Triton version then loads them and dies ("GLIBC_2.34' not found ... ~/.triton/cache/.../cuda_utils.so").
export APPTAINERENV_TRITON_CACHE_DIR="${APPTAINERENV_TRITON_CACHE_DIR:-${HOME}/.cache/mykra-ngc/triton}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${APPTAINERENV_TORCHINDUCTOR_CACHE_DIR:-${HOME}/.cache/mykra-ngc/inductor}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port|-p)
      PORT="${2:?Missing port after --port}"
      shift 2
      ;;
    --host)
      HOST="${2:?Missing host after --host}"
      shift 2
      ;;
    --with-eval)
      WITH_EVAL=1
      shift
      ;;
    --model-size)
      EVAL_MODEL_SIZE="${2:?Missing model size after --model-size}"
      shift 2
      ;;
    --holdout-dir)
      EVAL_HOLDOUT_DIR="${2:?Missing directory after --holdout-dir}"
      shift 2
      ;;
    --sync-wandb)
      SYNC_WANDB_DIR="${2:?Missing wandb directory after --sync-wandb}"
      shift 2
      ;;
    -h|--help)
      sed -n '2,21p' "$0"
      exit 0
      ;;
    *)
      if [[ -z "${LOGDIR_SPEC}" ]]; then
        LOGDIR_SPEC="$1"
        shift
      else
        echo "Error: Unexpected argument '$1'" >&2
        exit 1
      fi
      ;;
  esac
done

if command -v module >/dev/null 2>&1; then
  module load Apptainer-Tools 2>/dev/null || module load apptainer 2>/dev/null || true
fi

# Mode A: Sync offline WandB runs generated on internet-isolated JUWELS compute nodes
if [[ -n "${SYNC_WANDB_DIR}" ]]; then
  if [[ ! -d "${SYNC_WANDB_DIR}" ]]; then
    echo "Error: WandB directory does not exist: ${SYNC_WANDB_DIR}" >&2
    exit 1
  fi
  echo "[wandb-sync] Syncing offline runs in ${SYNC_WANDB_DIR}..."
  if command -v wandb >/dev/null 2>&1; then
    exec wandb sync --include-offline "${SYNC_WANDB_DIR}"/offline-run-*
  elif [[ -n "${CONTAINER_IMAGE:-}" && -f "${CONTAINER_IMAGE}" ]]; then
    ABS_WB="$(cd "${SYNC_WANDB_DIR}" && pwd)"
    exec apptainer exec --bind "${ABS_WB}" "${CONTAINER_IMAGE}" \
      wandb sync --include-offline "${ABS_WB}"/offline-run-*
  else
    echo "Error: 'wandb' CLI not found in PATH and CONTAINER_IMAGE is not set." >&2
    exit 1
  fi
fi

# Mode B: Launch TensorBoard
if [[ -z "${LOGDIR_SPEC}" ]]; then
  LOGDIR_SPEC="${TENSORBOARD_DIR:-${CHECKPOINT_DIR:-}}"
fi
if [[ -z "${LOGDIR_SPEC}" ]]; then
  echo "Usage: bash scripts/launch_tensorboard.sh <tensorboard_or_checkpoint_dir> [--port 6006]" >&2
  exit 1
fi

TB_ARG="--logdir"
BIND_DIRS=()

if [[ "${LOGDIR_SPEC}" == *","* || "${LOGDIR_SPEC}" == *":"* ]]; then
  # Multi-run comparison spec: name1:/path/1,name2:/path/2
  TB_ARG="--logdir_spec"
  RESOLVED_SPEC="${LOGDIR_SPEC}"
  IFS=',' read -r -a PAIRS <<< "${LOGDIR_SPEC}"
  for pair in "${PAIRS[@]}"; do
    p_dir="${pair#*:}"
    if [[ -d "${p_dir}" ]]; then
      BIND_DIRS+=("$(cd "${p_dir}" && pwd)")
    fi
  done
else
  if [[ ! -d "${LOGDIR_SPEC}" ]]; then
    echo "Error: Directory does not exist: ${LOGDIR_SPEC}" >&2
    exit 1
  fi
  # Convenience: if user passed CHECKPOINT_DIR containing a tensorboard/ subfolder, point directly to it
  CKPT_CANDIDATE=""
  if [[ -d "${LOGDIR_SPEC}/tensorboard" ]]; then
    CKPT_CANDIDATE="$(cd "${LOGDIR_SPEC}" && pwd)"
    RESOLVED_SPEC="$(cd "${LOGDIR_SPEC}/tensorboard" && pwd)"
  else
    RESOLVED_SPEC="$(cd "${LOGDIR_SPEC}" && pwd)"
    if [[ -f "$(dirname "${RESOLVED_SPEC}")/latest_checkpointed_iteration.txt" ]]; then
      CKPT_CANDIDATE="$(cd "$(dirname "${RESOLVED_SPEC}")" && pwd)"
    fi
  fi
  BIND_DIRS+=("${RESOLVED_SPEC}")
fi

SIDECAR_PID=""
cleanup_sidecar() {
  if [[ -n "${SIDECAR_PID}" ]]; then
    kill "${SIDECAR_PID}" 2>/dev/null || true
  fi
}
trap cleanup_sidecar EXIT INT TERM

if [[ "${WITH_EVAL}" == "1" && -n "${CKPT_CANDIDATE:-}" && -f "${REPO_DIR}/scripts/tb_eval_sidecar.py" ]]; then
  H_DIR="${EVAL_HOLDOUT_DIR:-${REPO_DIR}/ref_db/holdout}"
  echo "[tb-sidecar] Starting zero-overhead background checkpoint evaluator on ${CKPT_CANDIDATE}..."
  if [[ -n "${CONTAINER_IMAGE:-}" && -f "${CONTAINER_IMAGE}" ]]; then
    SIDECAR_BINDS="${REPO_DIR},${CKPT_CANDIDATE},${RESOLVED_SPEC}"
    if [[ -n "${MEGATRON_DIR:-}" && -d "${MEGATRON_DIR}" ]]; then
      SIDECAR_BINDS="${SIDECAR_BINDS},${MEGATRON_DIR}"
    fi
    apptainer exec --bind "${SIDECAR_BINDS}" "${CONTAINER_IMAGE}" \
      python3 "${REPO_DIR}/scripts/tb_eval_sidecar.py" \
        --checkpoint-dir "${CKPT_CANDIDATE}" \
        --tensorboard-dir "${RESOLVED_SPEC}" \
        --model-size "${EVAL_MODEL_SIZE}" \
        --holdout-dir "${H_DIR}" \
        --watch &
  else
    python3 "${REPO_DIR}/scripts/tb_eval_sidecar.py" \
      --checkpoint-dir "${CKPT_CANDIDATE}" \
      --tensorboard-dir "${RESOLVED_SPEC}" \
      --model-size "${EVAL_MODEL_SIZE}" \
      --holdout-dir "${H_DIR}" \
      --watch &
  fi
  SIDECAR_PID=$!
fi

USER_NAME="${USER:-$(whoami)}"
HOST_FQDN="$(hostname -f 2>/dev/null || hostname)"

echo "=========================================================================="
echo "Mykra TensorBoard Server"
echo "  Log dir : ${RESOLVED_SPEC}"
echo "  Bind    : http://${HOST}:${PORT}"
if [[ -n "${SIDECAR_PID}" ]]; then
  echo "  Sidecar : ACTIVE (PID ${SIDECAR_PID}; writes ${RESOLVED_SPEC}/DECISION_DASHBOARD.md)"
fi
echo ""
echo "  If running on JUWELS Booster login node or a remote A100 server,"
echo "  run this SSH tunnel on your laptop, then open http://localhost:${PORT} :"
echo "    ssh -N -L ${PORT}:127.0.0.1:${PORT} ${USER_NAME}@${HOST_FQDN}"
echo "=========================================================================="

if command -v tensorboard >/dev/null 2>&1; then
  if [[ -n "${SIDECAR_PID}" ]]; then
    tensorboard "${TB_ARG}" "${RESOLVED_SPEC}" --host "${HOST}" --port "${PORT}" --reload_interval 15
  else
    exec tensorboard "${TB_ARG}" "${RESOLVED_SPEC}" --host "${HOST}" --port "${PORT}" --reload_interval 15
  fi
elif python3 -c "import tensorboard" >/dev/null 2>&1; then
  if [[ -n "${SIDECAR_PID}" ]]; then
    python3 -m tensorboard.main "${TB_ARG}" "${RESOLVED_SPEC}" --host "${HOST}" --port "${PORT}" --reload_interval 15
  else
    exec python3 -m tensorboard.main "${TB_ARG}" "${RESOLVED_SPEC}" --host "${HOST}" --port "${PORT}" --reload_interval 15
  fi
elif [[ -n "${CONTAINER_IMAGE:-}" && -f "${CONTAINER_IMAGE}" ]]; then
  IFS=, eval 'BIND_ARG="${BIND_DIRS[*]}"'
  if [[ -n "${SIDECAR_PID}" ]]; then
    apptainer exec --bind "${BIND_ARG}" "${CONTAINER_IMAGE}" \
      tensorboard "${TB_ARG}" "${RESOLVED_SPEC}" --host "${HOST}" --port "${PORT}" --reload_interval 15
  else
    exec apptainer exec --bind "${BIND_ARG}" "${CONTAINER_IMAGE}" \
      tensorboard "${TB_ARG}" "${RESOLVED_SPEC}" --host "${HOST}" --port "${PORT}" --reload_interval 15
  fi
else
  echo "Error: 'tensorboard' not found on host. Either set CONTAINER_IMAGE=/path/to/ngc_pytorch.sif or run 'pip install tensorboard'." >&2
  exit 1
fi
