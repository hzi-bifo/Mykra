#!/usr/bin/env bash
# Build an Apptainer/Singularity .sif image from an official NVIDIA NGC PyTorch container
# and clone a pinned NVIDIA Megatron-LM checkout on a JUWELS Booster login node (internet access).
#
# Usage (run on login node, NOT compute node):
#   bash train/build_container_juwels.sh /p/project/<your_project>/meta-evo-env

set -euo pipefail

TARGET_DIR="${1:-$PWD/env}"
NGC_TAG="${NGC_TAG:-25.02-py3}"
MEGATRON_REF="${MEGATRON_REF:-core_r0.11.0}"

mkdir -p "${TARGET_DIR}"

# Load Apptainer module on JUWELS Booster if available
if command -v module >/dev/null 2>&1; then
  module load Apptainer-Tools 2>/dev/null || module load apptainer 2>/dev/null || true
fi

SIF_PATH="${TARGET_DIR}/ngc_pytorch_${NGC_TAG}.sif"
MEGATRON_DIR="${TARGET_DIR}/Megatron-LM"

# Put Apptainer cache on scratch/project filesystem (home quota is small on JSC)
export APPTAINER_CACHEDIR="${TARGET_DIR}/.apptainer_cache"
export APPTAINER_TMPDIR="${TARGET_DIR}/.apptainer_tmp"
mkdir -p "${APPTAINER_CACHEDIR}" "${APPTAINER_TMPDIR}"

if [[ ! -f "${SIF_PATH}" ]]; then
  echo "[1/2] Pulling docker://nvcr.io/nvidia/pytorch:${NGC_TAG} -> ${SIF_PATH}"
  apptainer pull "${SIF_PATH}" "docker://nvcr.io/nvidia/pytorch:${NGC_TAG}"
else
  echo "[1/2] Using existing container: ${SIF_PATH}"
fi

if [[ ! -d "${MEGATRON_DIR}" ]]; then
  echo "[2/2] Cloning NVIDIA/Megatron-LM (${MEGATRON_REF}) -> ${MEGATRON_DIR}"
  git clone --depth 1 --branch "${MEGATRON_REF}" https://github.com/NVIDIA/Megatron-LM.git "${MEGATRON_DIR}"
else
  echo "[2/2] Using existing Megatron-LM checkout: ${MEGATRON_DIR}"
fi

echo ""
echo "Ready for JUWELS Booster compute nodes:"
echo "  export CONTAINER_IMAGE=${SIF_PATH}"
echo "  export MEGATRON_DIR=${MEGATRON_DIR}"
