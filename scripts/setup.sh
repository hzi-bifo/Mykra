#!/usr/bin/env bash
# ==============================================================================
# Meta-Evo Setup & Build Script
#
# Builds the Rust preprocessor, checks Python/NumPy, runs all verification tests,
# and optionally installs NCBI `datasets` CLI and/or builds the JUWELS NGC
# Apptainer container + Megatron-LM checkout.
#
# Usage:
#   bash scripts/setup.sh                                   # Build Rust + run tests
#   bash scripts/setup.sh --install-datasets                # Also install NCBI datasets CLI to ./bin/
#   bash scripts/setup.sh --setup-megatron /p/project/.../env  # Also pull NGC .sif + clone Megatron-LM
#   bash scripts/setup.sh --skip-tests                      # Build only
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

INSTALL_DATASETS=0
MEGATRON_ENV_DIR=""
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install-datasets)
      INSTALL_DATASETS=1
      shift
      ;;
    --setup-megatron)
      MEGATRON_ENV_DIR="${2:?Missing directory after --setup-megatron}"
      shift 2
      ;;
    --skip-tests)
      SKIP_TESTS=1
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

echo "=========================================================================="
echo "Meta-Evo Setup (${REPO_DIR})"
echo "=========================================================================="

# 1. Check Python 3 + NumPy
echo "[1/4] Checking Python 3 and NumPy..."
if ! command -v python3 >/dev/null 2>&1; then
  echo "Error: python3 not found in PATH" >&2
  exit 1
fi
python3 -c "import sys, numpy; print(f'  OK: Python {sys.version.split()[0]}, NumPy {numpy.__version__}')"

# 2. Build zero-dependency Rust release binary
echo "[2/4] Building Rust preprocessor (rust/meta-evo-prep)..."
if command -v cargo >/dev/null 2>&1; then
  cargo build --release --manifest-path "${REPO_DIR}/rust/Cargo.toml"
  echo "  OK: Built ${REPO_DIR}/rust/target/release/meta-evo-prep"
else
  echo "  WARN: cargo not found — skipping Rust build (Python fallback python/meta_evo_prep.py is ready)."
  echo "        To install Rust on HPC login node: curl https://sh.rustup.rs -sSf | sh"
fi

# 3. Optional: install standalone NCBI `datasets` binary into ./bin/datasets
if [[ "${INSTALL_DATASETS}" == "1" ]]; then
  echo "[3/4] Installing NCBI datasets CLI into ${REPO_DIR}/bin/datasets..."
  mkdir -p "${REPO_DIR}/bin"
  OS="$(uname -s)"
  ARCH="$(uname -m)"
  case "${OS}-${ARCH}" in
    Linux-x86_64)   DS_URL="https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/v2/linux-amd64/datasets" ;;
    Linux-aarch64)  DS_URL="https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/v2/linux-arm64/datasets" ;;
    Darwin-arm64)   DS_URL="https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/v2/mac/datasets" ;;
    Darwin-x86_64)  DS_URL="https://ftp.ncbi.nlm.nih.gov/pub/datasets/command-line/v2/mac/datasets" ;;
    *)
      echo "Error: Unsupported OS/arch for automatic datasets download: ${OS}-${ARCH}" >&2
      exit 1
      ;;
  esac
  curl -fL "${DS_URL}" -o "${REPO_DIR}/bin/datasets"
  chmod +x "${REPO_DIR}/bin/datasets"
  echo "  OK: Installed ${REPO_DIR}/bin/datasets ($("${REPO_DIR}/bin/datasets" --version 2>/dev/null || echo 'ready'))"
else
  echo "[3/4] Skipping NCBI datasets install (pass --install-datasets to download ./bin/datasets)."
fi

# 4. Optional: build NGC PyTorch Apptainer .sif + clone Megatron-LM
if [[ -n "${MEGATRON_ENV_DIR}" ]]; then
  echo "[4/4] Setting up NGC Apptainer container + Megatron-LM in ${MEGATRON_ENV_DIR}..."
  bash "${REPO_DIR}/train/build_container_juwels.sh" "${MEGATRON_ENV_DIR}"
else
  echo "[4/4] Skipping NGC/Megatron setup (pass --setup-megatron <dir> on JUWELS login node)."
fi

# Run self-tests
if [[ "${SKIP_TESTS}" == "0" ]]; then
  echo ""
  echo "Running verification tests..."
  bash -n train/model_config.sh train/build_container_juwels.sh train/train_juwels_booster.sbatch train/train_local_single_a100.sh train/preflight_check.sh train/check_nccl_juwels.sbatch scripts/setup.sh scripts/setup_conda_local.sh scripts/launch_tensorboard.sh scripts/prep_juwels.sbatch scripts/benchmark_prep_local.sh
  python3 "${REPO_DIR}/tests/test_checkpoints_and_monitoring.py"
  python3 "${REPO_DIR}/tests/test_eval_and_export.py"
  if [[ -x "${REPO_DIR}/rust/target/release/meta-evo-prep" ]]; then
    python3 "${REPO_DIR}/tests/test_parity.py"
    python3 "${REPO_DIR}/tests/test_euk_virus_pipeline.py"
  else
    echo "  Skipping Rust parity tests (Rust binary not built)."
  fi
fi

echo ""
echo "Setup complete!"
