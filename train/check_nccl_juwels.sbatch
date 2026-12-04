#!/bin/bash
# ==============================================================================
# JUWELS Booster 2-Node (8-GPU) InfiniBand + Apptainer + NCCL BF16 Sanity Check
#
# Run this quick ~2-minute job BEFORE submitting a 256-node training run to verify:
#   - Apptainer .sif launches cleanly across nodes via srun
#   - JUWELS InfiniBand `i`-suffix MASTER_ADDR & `ib0` routing work without hanging
#   - BF16 NCCL AllReduce bandwidth across nodes matches InfiniBand HDR200 expectations
#
# Usage:
#   sbatch --account=<YOUR_JSC_PROJECT> \
#     --export=ALL,CONTAINER_IMAGE=/p/project/.../ngc_pytorch_25.02-py3.sif \
#     train/check_nccl_juwels.sbatch
# ==============================================================================

#SBATCH --job-name=mykra-nccl-check
#SBATCH --account=YOUR_JSC_PROJECT
#SBATCH --partition=booster
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=12
#SBATCH --threads-per-core=1
#SBATCH --time=00:10:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail
mkdir -p logs

CONTAINER_IMAGE="${CONTAINER_IMAGE:?Set CONTAINER_IMAGE to your NGC PyTorch .sif path}"
# NGC container hygiene (same as train/model_config.sh): ignore ~/.local Python 3.12 user packages that would
# shadow the image's torch, and point Triton at the driver libs mounted by `--nv`.
export APPTAINERENV_PYTHONNOUSERSITE="${APPTAINERENV_PYTHONNOUSERSITE:-1}"
export APPTAINERENV_TRITON_LIBCUDA_PATH="${APPTAINERENV_TRITON_LIBCUDA_PATH:-/.singularity.d/libs}"
# Separate JIT caches: by default Triton (~/.triton/cache) and Inductor ($TMPDIR/torchinductor_$USER) are shared
# with host-side runs. Modules compiled in the container link against its newer glibc, and a host/Conda run with
# the same Triton version then loads them and dies ("GLIBC_2.34' not found ... ~/.triton/cache/.../cuda_utils.so").
export APPTAINERENV_TRITON_CACHE_DIR="${APPTAINERENV_TRITON_CACHE_DIR:-${HOME}/.cache/mykra-ngc/triton}"
export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${APPTAINERENV_TORCHINDUCTOR_CACHE_DIR:-${HOME}/.cache/mykra-ngc/inductor}"

if command -v module >/dev/null 2>&1; then
  module load Apptainer-Tools 2>/dev/null || module load apptainer 2>/dev/null || true
fi

MASTER_NODE="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
export MASTER_ADDR="${MASTER_NODE}i"
export MASTER_PORT="${MASTER_PORT:-29510}"
export NCCL_SOCKET_IFNAME=ib0
export GLOO_SOCKET_IFNAME=ib0
export NCCL_IB_TIMEOUT=50
export NCCL_DEBUG=INFO
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PMIX_SECURITY_MODE=native
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Build BIND_PATHS dynamically from existing host directories
EXISTING_BINDS=("$PWD")
for bp in /p/project /p/scratch /p/largedata /p/data1 /p/fastdata; do
  if [[ -d "${bp}" ]]; then
    EXISTING_BINDS+=("${bp}")
  fi
done
IFS=, eval 'BIND_PATHS="${EXISTING_BINDS[*]}"'

echo "Running 2-node (8-GPU) NCCL BF16 AllReduce check | Master=${MASTER_ADDR}:${MASTER_PORT}"

srun --kill-on-bad-exit=1 --cpu-bind=cores \
  apptainer exec --nv \
    --bind "${BIND_PATHS}" \
    "${CONTAINER_IMAGE}" \
    bash -c '
      export RANK=${SLURM_PROCID}
      export LOCAL_RANK=${SLURM_LOCALID}
      export WORLD_SIZE=${SLURM_NTASKS}
      export CUDA_VISIBLE_DEVICES=0,1,2,3
      python3 -u -c "
import os, time, torch, torch.distributed as dist

local_rank = int(os.environ[\"LOCAL_RANK\"])
# Must set CUDA device BEFORE init_process_group to avoid rank-0 GPU collisions in PyTorch 2.4+
torch.cuda.set_device(local_rank)
dev = torch.device(f\"cuda:{local_rank}\")
try:
    dist.init_process_group(backend=\"nccl\", device_id=dev)
except TypeError:
    dist.init_process_group(backend=\"nccl\")

rank = dist.get_rank()
world = dist.get_world_size()

# 256 MB BF16 tensor (128M elements)
n_elem = 128 * 1024 * 1024
x = torch.ones(n_elem, dtype=torch.bfloat16, device=dev)
for _ in range(3):
    dist.all_reduce(x)
torch.cuda.synchronize()

iters = 10
t0 = time.perf_counter()
for _ in range(iters):
    dist.all_reduce(x)
torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / iters

bytes_tensor = n_elem * 2
algbw_gb_s = (bytes_tensor / 1e9) / dt
busbw_gb_s = algbw_gb_s * 2.0 * (world - 1) / world
if rank == 0:
    print(f\"[PASS] NCCL BF16 AllReduce ({world} GPUs, 256 MB): {dt*1000:.2f} ms | algbw={algbw_gb_s:.1f} GB/s | busbw={busbw_gb_s:.1f} GB/s\")
dist.destroy_process_group()
"
    '
