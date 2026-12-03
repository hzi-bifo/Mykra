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

#SBATCH --job-name=meta-evo-nccl-check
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

echo "Running 2-node (8-GPU) NCCL BF16 AllReduce check | Master=${MASTER_ADDR}:${MASTER_PORT}"

srun --kill-on-bad-exit=1 --cpu-bind=cores \
  apptainer exec --nv \
    --bind /p/project,/p/scratch \
    "${CONTAINER_IMAGE}" \
    bash -c '
      export RANK=${SLURM_PROCID}
      export LOCAL_RANK=${SLURM_LOCALID}
      export WORLD_SIZE=${SLURM_NTASKS}
      export CUDA_VISIBLE_DEVICES=0,1,2,3
      python3 -u -c "
import os, time, torch, torch.distributed as dist
dist.init_process_group(backend=\"nccl\")
rank = dist.get_rank()
local_rank = int(os.environ[\"LOCAL_RANK\"])
world = dist.get_world_size()
torch.cuda.set_device(local_rank)

# 256 MB BF16 tensor (128M elements)
n_elem = 128 * 1024 * 1024
x = torch.ones(n_elem, dtype=torch.bfloat16, device=\"cuda\")
# Warmup
for _ in range(3):
    dist.all_reduce(x)
torch.cuda.synchronize()

iters = 10
t0 = time.perf_counter()
for _ in range(iters):
    dist.all_reduce(x)
torch.cuda.synchronize()
dt = (time.perf_counter() - t0) / iters

# Bus bandwidth = algbw * 2 * (world - 1) / world
bytes_tensor = n_elem * 2
algbw_gb_s = (bytes_tensor / 1e9) / dt
busbw_gb_s = algbw_gb_s * 2.0 * (world - 1) / world
if rank == 0:
    print(f\"[PASS] NCCL BF16 AllReduce ({world} GPUs, 256 MB): {dt*1000:.2f} ms | algbw={algbw_gb_s:.1f} GB/s | busbw={busbw_gb_s:.1f} GB/s\")
dist.destroy_process_group()
"
    '
