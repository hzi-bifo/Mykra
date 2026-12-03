#!/usr/bin/env bash
# ==============================================================================
# Mykra One-Command Conda / Mamba Local Cluster Setup (No Root / No Apptainer Needed)
#
# Creates a self-contained `mykra` Conda environment with:
#   - Rust toolchain (`cargo`) + NCBI `datasets` CLI (via conda-forge)
#   - PyTorch (CUDA 12.4 BF16 wheel on Linux x86_64; CPU/MPS wheel on macOS)
#   - TensorBoard, WandB, SafeTensors, pybind11, C++ compiler for Megatron datasets
#   - Pinned `NVIDIA/Megatron-LM` (`core_r0.11.0`) cloned into `./env/Megatron-LM`
#   - Compiled release `mykra-prep` Rust binary + full self-test verification
#   - Convenience activation script `source env/activate_mykra.sh`
#
# Usage (run on login/head node with internet access):
#   bash scripts/setup_conda_local.sh
#   bash scripts/setup_conda_local.sh --download-virus-db      # Also build eukaryotic_viruses.kidx
#   bash scripts/setup_conda_local.sh --bootstrap-micromamba   # If Conda/Mamba is not installed yet
#   bash scripts/setup_conda_local.sh --with-flash-attn        # Optional: also pip-build flash-attn
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

ENV_NAME="${ENV_NAME:-mykra}"
MEGATRON_REF="${MEGATRON_REF:-core_r0.11.0}"
TORCH_CUDA_INDEX="${TORCH_CUDA_INDEX:-https://download.pytorch.org/whl/cu124}"
DOWNLOAD_VIRUS_DB=0
BOOTSTRAP_MICROMAMBA=0
WITH_FLASH_ATTN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --env-name)
      ENV_NAME="${2:?Missing name after --env-name}"
      shift 2
      ;;
    --download-virus-db)
      DOWNLOAD_VIRUS_DB=1
      shift
      ;;
    --bootstrap-micromamba)
      BOOTSTRAP_MICROMAMBA=1
      shift
      ;;
    --with-flash-attn)
      WITH_FLASH_ATTN=1
      shift
      ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "Error: Unknown option '$1'" >&2
      exit 1
      ;;
  esac
done

mkdir -p "${REPO_DIR}/env"

# 1. Locate mamba / micromamba / conda (or bootstrap standalone micromamba into ./env/bin)
CONDA_MGR=""
if command -v mamba >/dev/null 2>&1; then
  CONDA_MGR="mamba"
elif command -v micromamba >/dev/null 2>&1; then
  CONDA_MGR="micromamba"
elif [[ -x "${REPO_DIR}/env/bin/micromamba" ]]; then
  CONDA_MGR="${REPO_DIR}/env/bin/micromamba"
elif command -v conda >/dev/null 2>&1; then
  CONDA_MGR="conda"
elif [[ "${BOOTSTRAP_MICROMAMBA}" == "1" ]]; then
  echo "[1/6] Bootstrapping standalone micromamba into ${REPO_DIR}/env/bin/micromamba..."
  mkdir -p "${REPO_DIR}/env/bin"
  OS="$(uname -s)"
  ARCH="$(uname -m)"
  case "${OS}-${ARCH}" in
    Linux-x86_64)   MM_PLAT="linux-64" ;;
    Linux-aarch64)  MM_PLAT="linux-aarch64" ;;
    Darwin-arm64)   MM_PLAT="osx-arm64" ;;
    Darwin-x86_64)  MM_PLAT="osx-64" ;;
    *)
      echo "Error: Unsupported platform ${OS}-${ARCH} for micromamba bootstrap" >&2
      exit 1
      ;;
  esac
  curl -Ls "https://micro.mamba.pm/api/micromamba/${MM_PLAT}/latest" | tar -xvj -C "${REPO_DIR}/env/bin" --strip-components=1 bin/micromamba
  CONDA_MGR="${REPO_DIR}/env/bin/micromamba"
else
  echo "Error: Neither mamba, micromamba, nor conda found in PATH." >&2
  echo "Re-run with '--bootstrap-micromamba' to install standalone micromamba automatically into ./env/bin/!" >&2
  exit 1
fi

echo "=========================================================================="
echo "Mykra Local Conda Environment Setup (manager: ${CONDA_MGR}, env: ${ENV_NAME})"
echo "=========================================================================="

# 2. Create or update the Conda environment from environment.yml
ENV_PREFIX="${REPO_DIR}/env/conda_${ENV_NAME}"
echo "[1/6] Creating/updating Conda environment at ${ENV_PREFIX}..."
if [[ "${CONDA_MGR}" == *micromamba ]]; then
  "${CONDA_MGR}" create -y -p "${ENV_PREFIX}" -f "${REPO_DIR}/environment.yml"
else
  if [[ -d "${ENV_PREFIX}" ]]; then
    "${CONDA_MGR}" env update -p "${ENV_PREFIX}" -f "${REPO_DIR}/environment.yml" --prune
  else
    "${CONDA_MGR}" env create -p "${ENV_PREFIX}" -f "${REPO_DIR}/environment.yml"
  fi
fi
# Run every later step with this env's tools first on PATH. `conda run -p` is not reliable for that: with another
# env already activated in the calling shell, `conda run -p <prefix> python` resolved to the *active* env's python
# (conda 24.11), so pip installed PyTorch into the user's active env and this env never got it.
RUN_IN_ENV=(env PATH="${ENV_PREFIX}/bin:${PATH}" CONDA_PREFIX="${ENV_PREFIX}" PYTHONNOUSERSITE=1)
if ! "${RUN_IN_ENV[@]}" python -c "import os, sys; sys.exit(os.path.realpath(sys.prefix) != os.path.realpath('${ENV_PREFIX}'))"; then
  echo "Error: 'python' does not resolve to ${ENV_PREFIX}/bin/python; refusing to install into another environment." >&2
  exit 1
fi

# 3. Install prebuilt PyTorch wheel (CUDA 12.4 on Linux x86_64; standard wheel elsewhere)
echo "[2/6] Installing PyTorch..."
if [[ "$(uname -s)-$(uname -m)" == "Linux-x86_64" ]]; then
  "${RUN_IN_ENV[@]}" python -m pip install --upgrade torch --index-url "${TORCH_CUDA_INDEX}"
else
  "${RUN_IN_ENV[@]}" python -m pip install --upgrade torch
fi

if [[ "${WITH_FLASH_ATTN}" == "1" ]]; then
  echo "  Installing optional flash-attn wheel (MAX_JOBS=4)..."
  MAX_JOBS=4 "${RUN_IN_ENV[@]}" python -m pip install flash-attn --no-build-isolation || \
    echo "  WARN: flash-attn build skipped; PyTorch's built-in cuDNN/Flash SDPA will be used automatically."
fi

# 4. Clone pinned NVIDIA/Megatron-LM and pre-build its C++ dataset index helper
MEGATRON_DIR="${REPO_DIR}/env/Megatron-LM"
echo "[3/6] Setting up NVIDIA/Megatron-LM (${MEGATRON_REF}) at ${MEGATRON_DIR}..."
if [[ ! -d "${MEGATRON_DIR}" ]]; then
  git clone --depth 1 --branch "${MEGATRON_REF}" https://github.com/NVIDIA/Megatron-LM.git "${MEGATRON_DIR}"
fi
if [[ -f "${MEGATRON_DIR}/megatron/core/datasets/Makefile" ]]; then
  "${RUN_IN_ENV[@]}" make -C "${MEGATRON_DIR}/megatron/core/datasets" || true
fi

# 5. Build zero-dependency Rust `mykra-prep` binary & run verification tests inside the env
echo "[4/6] Compiling Rust release binary & running verification suite..."
"${RUN_IN_ENV[@]}" bash "${REPO_DIR}/scripts/setup.sh"

# 6. Optional: download NCBI eukaryotic-virus exclusion DB
if [[ "${DOWNLOAD_VIRUS_DB}" == "1" ]]; then
  echo "[5/6] Downloading NCBI RefSeq eukaryotic-virus DB & building eukaryotic_viruses.kidx..."
  "${RUN_IN_ENV[@]}" python3 "${REPO_DIR}/scripts/download_euk_viruses.py" \
    --output-dir "${REPO_DIR}/ref_db/eukaryotic_viruses" \
    --k 31 --scaled 10 --threads 8
else
  echo "[5/6] Skipping eukaryotic-virus DB download (pass --download-virus-db to run now)."
fi

# 7. Write one-line `source env/activate_mykra.sh` helper for interactive & Slurm jobs
ACTIVATE_SCRIPT="${REPO_DIR}/env/activate_mykra.sh"
cat > "${ACTIVATE_SCRIPT}" <<EOF
# Source this file in interactive shells or Slurm jobs:
#   source ${ACTIVATE_SCRIPT}
export PATH="${ENV_PREFIX}/bin:\$PATH"
export CONDA_PREFIX="${ENV_PREFIX}"
export MEGATRON_DIR="${MEGATRON_DIR}"
export PYTHONPATH="${MEGATRON_DIR}:\${PYTHONPATH:-}"
echo "[mykra-env] Activated ${ENV_PREFIX} | MEGATRON_DIR=${MEGATRON_DIR}"
EOF

echo "[6/6] Wrote environment activation helper: ${ACTIVATE_SCRIPT}"
echo ""
echo "=========================================================================="
echo "Local Conda Setup Complete!"
echo ""
echo "To use in any terminal or Slurm job on your single-A100 server:"
echo "  source env/activate_mykra.sh"
echo "  bash scripts/benchmark_prep_local.sh          # Test tokenization + virus filter speed"
echo "  bash train/train_local_single_a100.sh         # Run single-A100 Megatron smoke test"
echo "=========================================================================="
