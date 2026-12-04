#!/usr/bin/env bash
# Shared NVIDIA Megatron-LM / Megatron-Core configuration for Mykra
# Pure BF16 (A100-native, no FP8), Evo-2 byte-level uint8 vocabulary (EOD=255).
#
# Key environment overrides:
#   MODEL_SIZE=3b|1b|350m      (default: 3b -> 3.02B params; use 1b/350m for single A100 40GB smoke tests)
#   STAGE=pretrain|extend64k|extend128k (default: pretrain -> 8192 bp, CP=1; extend* -> CP=4 RoPE scaling)
#   USE_FSDP=0|1               (default: 0 -> Megatron Distributed Optimizer; 1 -> PyTorch FSDP2)
#   DATA_PATH="..."            (prefix or contents of *_megatron_data_paths.txt)
#   CHECKPOINT_DIR="..."       (directory for periodic + requeue checkpoints)
#   LOAD_DIR="..."             (optional: Stage 1 checkpoint dir when starting Stage 2 context extension)
#   ASYNC_CKPT=0|1             (default: 0 locally, 1 on JUWELS when USE_FSDP=0 -> non-blocking torch_dist saves)
#   TENSORBOARD_DIR="..."      (directory for TensorBoard event files: loss, PPL, timers, VRAM, grad/param norms)
#   WANDB_PROJECT="..."        (optional: Weights & Biases project; uses offline mode on JUWELS compute nodes)
#   EXIT_INTERVAL=N            (optional: save + exit every N iterations, e.g. for resume tests)

MODEL_SIZE="${MODEL_SIZE:-3b}"
STAGE="${STAGE:-pretrain}"
USE_FSDP="${USE_FSDP:-0}"

# Preserve explicit user LR / GBS overrides before setting model/stage defaults
USER_LR="${LR:-}"
USER_MIN_LR="${MIN_LR:-}"
USER_GBS="${GLOBAL_BATCH_SIZE:-}"

# ------------------------------------------------------------------------------
# 1. Model Architecture (Llama/Evo-style: RMSNorm, SwiGLU, GQA, RoPE, untied)
# ------------------------------------------------------------------------------
case "${MODEL_SIZE}" in
  3b)
    # Exact param count: ~3.02B (30 layers * 100.67M + 3.15M embeddings)
    NUM_LAYERS=30
    HIDDEN_SIZE=3072
    FFN_HIDDEN_SIZE=8192
    NUM_ATTENTION_HEADS=24
    NUM_QUERY_GROUPS=8       # 3:1 GQA (head_dim=128) for fast 64k-128k context
    DEFAULT_LR="3.0e-4"
    DEFAULT_MIN_LR="3.0e-5"
    ;;
  1b)
    # ~1.06B params (useful for single A100 40GB/80GB scaling & architecture checks)
    NUM_LAYERS=20
    HIDDEN_SIZE=2048
    FFN_HIDDEN_SIZE=5632
    NUM_ATTENTION_HEADS=16
    NUM_QUERY_GROUPS=8
    DEFAULT_LR="4.0e-4"
    DEFAULT_MIN_LR="4.0e-5"
    ;;
  350m)
    # ~350M params (fast single A100 40GB or 16GB T4 @ 2k smoke test)
    NUM_LAYERS=16
    HIDDEN_SIZE=1280
    FFN_HIDDEN_SIZE=3584
    NUM_ATTENTION_HEADS=10
    NUM_QUERY_GROUPS=5
    DEFAULT_LR="5.0e-4"
    DEFAULT_MIN_LR="5.0e-5"
    ;;
  125m)
    # ~85M params (ultra-fast smoke test for 16GB Tesla T4 / V100; ~2.5 GB VRAM total)
    NUM_LAYERS=12
    HIDDEN_SIZE=768
    FFN_HIDDEN_SIZE=2048
    NUM_ATTENTION_HEADS=12
    NUM_QUERY_GROUPS=4       # 3:1 GQA (head_dim=64), mirrors Mykra-3B GQA ratio
    DEFAULT_LR="6.0e-4"
    DEFAULT_MIN_LR="6.0e-5"
    ;;
  *)
    echo "Error: Unknown MODEL_SIZE='${MODEL_SIZE}' (expected 3b, 1b, 350m, or 125m)" >&2
    exit 1
    ;;
esac

# ------------------------------------------------------------------------------
# 2. Stage-Specific Sequence Length, RoPE Base, Learning Rate, and Parallelism
#    - Pretraining: 8k bp, CP=1 (pure data parallelism across nodes)
#    - Context extension: 64k or 128k bp, intra-node CP=4 over NVLink (no cross-node CP!)
# ------------------------------------------------------------------------------
case "${STAGE}" in
  pretrain)
    SEQ_LENGTH="${SEQ_LENGTH:-8192}"
    ROTARY_BASE="${ROTARY_BASE:-10000}"
    CP_SIZE="${CP_SIZE:-1}"
    MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-1024}"   # 8.39M bp/step; divides cleanly for 128 & 256 nodes (DP=512/1024)
    TRAIN_ITERS="${TRAIN_ITERS:-100000}"
    LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-2000}"
    LR="${USER_LR:-${DEFAULT_LR}}"
    MIN_LR="${USER_MIN_LR:-${DEFAULT_MIN_LR}}"
    if [[ "${FULL_RECOMPUTE:-0}" == "1" ]]; then
      RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)
    else
      RECOMPUTE_ARGS=(--recompute-activations)         # Selective activation checkpointing (fast on A100)
    fi
    ;;
  extend64k)
    SEQ_LENGTH="${SEQ_LENGTH:-65536}"
    ROTARY_BASE="${ROTARY_BASE:-1000000}"            # ABF RoPE scaling for 64k bp
    CP_SIZE="${CP_SIZE:-4}"                          # Intra-node NVLink across 4x A100
    MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"    # 16.78M bp/step at 65536 bp
    TRAIN_ITERS="${TRAIN_ITERS:-10000}"
    LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-500}"
    LR="${USER_LR:-5.0e-5}"
    MIN_LR="${USER_MIN_LR:-5.0e-6}"
    RECOMPUTE_ARGS=(
      --recompute-granularity full
      --recompute-method uniform
      --recompute-num-layers 1
    )
    ;;
  extend128k)
    SEQ_LENGTH="${SEQ_LENGTH:-131072}"
    ROTARY_BASE="${ROTARY_BASE:-10000000}"           # ABF RoPE scaling for 128k bp
    CP_SIZE="${CP_SIZE:-4}"                          # Intra-node NVLink across 4x A100
    MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-1}"
    GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-256}"    # 33.55M bp/step; divides cleanly for 128 & 256 nodes (DP=128/256)
    TRAIN_ITERS="${TRAIN_ITERS:-5000}"
    LR_WARMUP_ITERS="${LR_WARMUP_ITERS:-250}"
    LR="${USER_LR:-3.0e-5}"
    MIN_LR="${USER_MIN_LR:-3.0e-6}"
    RECOMPUTE_ARGS=(
      --recompute-granularity full
      --recompute-method uniform
      --recompute-num-layers 1
    )
    ;;
  *)
    echo "Error: Unknown STAGE='${STAGE}' (expected pretrain, extend64k, or extend128k)" >&2
    exit 1
    ;;
esac

TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-1}"

# Automatically scale default GLOBAL_BATCH_SIZE upward if WORLD_SIZE / SLURM_NTASKS exceeds 1,024 GPUs
# (e.g., 512 nodes = 2,048 GPUs -> GBS=2048 for pretrain, GBS=512 for extend64k/extend128k with CP=4)
EFFECTIVE_WORLD="${WORLD_SIZE:-${SLURM_NTASKS:-0}}"
if [[ -z "${USER_GBS}" && "${EFFECTIVE_WORLD}" =~ ^[0-9]+$ ]] && (( EFFECTIVE_WORLD > 0 )); then
  MP_EST=$(( TP_SIZE * PP_SIZE * CP_SIZE ))
  if (( MP_EST > 0 && EFFECTIVE_WORLD % MP_EST == 0 )); then
    MIN_REQ_GBS=$(( MICRO_BATCH_SIZE * (EFFECTIVE_WORLD / MP_EST) ))
    if (( GLOBAL_BATCH_SIZE < MIN_REQ_GBS )); then
      GLOBAL_BATCH_SIZE="${MIN_REQ_GBS}"
    fi
  fi
fi

SAVE_INTERVAL="${SAVE_INTERVAL:-500}"
EVAL_INTERVAL="${EVAL_INTERVAL:-500}"
EVAL_ITERS="${EVAL_ITERS:-20}"
LOG_INTERVAL="${LOG_INTERVAL:-10}"
TENSORBOARD_LOG_INTERVAL="${TENSORBOARD_LOG_INTERVAL:-1}"
TENSORBOARD_QUEUE_SIZE="${TENSORBOARD_QUEUE_SIZE:-100}"
LOG_PARAMS_NORM="${LOG_PARAMS_NORM:-1}"
ASYNC_CKPT="${ASYNC_CKPT:-0}"
DATA_WORKERS="${DATA_WORKERS:-4}"
DATA_SPLIT="${DATA_SPLIT:-990,5,5}"

# Determine exact --vocab-size for Megatron's NullTokenizer so `tokenizer.eod == 255` (0xFF):
# Legacy `megatron.training.tokenizer.tokenizer._NullTokenizer(N)` sets `vocab_size = N + 1` and `eod = N` (needs 255),
# while newer `NullTokenizer(N)` sets `vocab_size = N` and `eod = N - 1` (needs 256).
if [[ -z "${NULL_VOCAB_SIZE:-}" ]]; then
  if [[ -n "${MEGATRON_DIR:-}" && -f "${MEGATRON_DIR}/megatron/training/tokenizer/tokenizer.py" ]] && \
     grep -q "int(vocab_size) + 1" "${MEGATRON_DIR}/megatron/training/tokenizer/tokenizer.py" 2>/dev/null; then
    NULL_VOCAB_SIZE=255
  else
    NULL_VOCAB_SIZE=256
  fi
fi

# Detect precision (PRECISION=auto|bf16|fp16):
# - Ampere+ GPUs (A100/H100, compute capability >= 8.0) and offline HPC login nodes use BF16 (`--bf16`).
# - Pre-Ampere GPUs (e.g. Tesla T4 CC 7.5, V100 CC 7.0) lack hardware BF16 & FlashAttention-2,
#   so PRECISION=auto switches cleanly to `--fp16` (kernel backend chosen below).
PRECISION="${PRECISION:-auto}"
if [[ "${PRECISION}" == "bf16" || "${PRECISION}" == "fp16" ]]; then
  EFFECTIVE_PRECISION="${PRECISION}"
else
  EFFECTIVE_PRECISION="bf16"
  if command -v nvidia-smi >/dev/null 2>&1; then
    GPU_CC_MAJOR="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | cut -d. -f1 | tr -d '[:space:]' || true)"
    if [[ "${GPU_CC_MAJOR}" =~ ^[0-9]+$ ]] && (( GPU_CC_MAJOR < 8 )); then
      EFFECTIVE_PRECISION="fp16"
    fi
  fi
fi

# Auto-detect whether TransformerEngine / Apex / flash_attn are available:
# - Pre-Ampere (`EFFECTIVE_PRECISION=fp16`, e.g. Tesla T4 SM75) has no FlashAttention-2, so never request
#   `--attention-backend flash`. TransformerEngine itself works there in FP16 (RMSNorm, LayerNormLinear,
#   DotProductAttention with backend auto, FusedAdam verified on a Tesla T4 in the NGC 25.02 image), so keep
#   TE layers whenever TE is present (NGC container). Only without TE (Conda) use Megatron's `local` layers:
#   with Apex installed (as in the NGC image) those use Apex FusedLayerNorm, which rejects Mykra's RMSNorm
#   ("(RMSNorm) is not supported in FusedLayerNorm"); without Apex they use PyTorch's RMSNorm.
# - Inside NGC Apptainer containers on Ampere+ (`CONTAINER_IMAGE` set), all fused CUDA extensions exist.
# - In bare-host / Conda environments (`setup_conda_local.sh`), fall back cleanly to Megatron's
#   native PyTorch layers + PyTorch SDPA if `transformer_engine` / `flash_attn` are not installed.
KERNEL_BACKEND_ARGS=()
if [[ "${EFFECTIVE_PRECISION}" == "fp16" ]]; then
  if [[ -n "${CONTAINER_IMAGE:-}" ]] || python3 -c "import transformer_engine" >/dev/null 2>&1; then
    KERNEL_BACKEND_ARGS+=(--attention-backend auto)
  else
    KERNEL_BACKEND_ARGS+=(
      --transformer-impl local
      --no-persist-layer-norm   # PyTorch norm (WrappedTorchNorm, used without Apex) rejects Megatron's default persist_layer_norm=True
      --no-rope-fusion
      --no-masked-softmax-fusion
      --no-gradient-accumulation-fusion
      --attention-backend auto
    )
  fi
elif [[ -n "${CONTAINER_IMAGE:-}" ]]; then
  KERNEL_BACKEND_ARGS+=(--attention-backend flash)
else
  if python3 -c "import transformer_engine, apex" >/dev/null 2>&1; then
    KERNEL_BACKEND_ARGS+=(--attention-backend flash)
  else
    KERNEL_BACKEND_ARGS+=(
      --transformer-impl local
      --no-persist-layer-norm   # PyTorch norm (WrappedTorchNorm, used without Apex) rejects Megatron's default persist_layer_norm=True
      --no-rope-fusion
      --no-masked-softmax-fusion
      --no-gradient-accumulation-fusion
    )
    if python3 -c "import flash_attn" >/dev/null 2>&1; then
      KERNEL_BACKEND_ARGS+=(--attention-backend flash)
    else
      KERNEL_BACKEND_ARGS+=(--attention-backend auto)
    fi
  fi
fi

# Megatron-Core core_r0.11.0 + TransformerEngine 2.x (NGC 25.02): with gradient-accumulation fusion, TE adds
# weight gradients straight into `main_grad` and returns `param.grad = None`, but mcore 0.11's DDP backward hook
# asserts `param.grad is not None` whenever --overlap-grad-reduce is on, so the first backward pass dies with
# "param.grad being None is not safe when overlap_grad_reduce is True" (on any GPU, BF16 or FP16).
# Keep the comm/compute overlap (needed at scale) and disable the fusion instead (small memory-bandwidth cost).
# Set GRADIENT_ACCUMULATION_FUSION=1 only after upgrading Megatron to a release that accepts TE's None wgrad.
if [[ "${GRADIENT_ACCUMULATION_FUSION:-0}" != "1" && " ${KERNEL_BACKEND_ARGS[*]} " != *" --no-gradient-accumulation-fusion "* ]]; then
  KERNEL_BACKEND_ARGS+=(--no-gradient-accumulation-fusion)
fi

# NGC container hygiene for every `apptainer exec` launched after sourcing this file. These are exported as
# APPTAINERENV_* so they only apply inside the container:
# - PYTHONNOUSERSITE=1: Apptainer mounts $HOME, so Python 3.12 user packages in ~/.local/lib/python3.12
#   (e.g. an old pip-installed torch) would otherwise shadow the image's own torch / numpy.
# - TRITON_LIBCUDA_PATH: the image's ldconfig cache points Triton at /usr/local/cuda/compat/lib/libcuda.so.1,
#   which only exists after NVIDIA's entrypoint runs (not under `apptainer exec`). torch.compile in Megatron's
#   JIT warmup then fails with "libcuda.so cannot found". `--nv` mounts the host driver libs here instead.
if [[ -n "${CONTAINER_IMAGE:-}" ]]; then
  export APPTAINERENV_PYTHONNOUSERSITE="${APPTAINERENV_PYTHONNOUSERSITE:-1}"
  export APPTAINERENV_TRITON_LIBCUDA_PATH="${APPTAINERENV_TRITON_LIBCUDA_PATH:-/.singularity.d/libs}"
  # Separate JIT caches: by default Triton (~/.triton/cache) and Inductor ($TMPDIR/torchinductor_$USER) are shared
  # with host-side runs. Modules compiled in the container link against its newer glibc, and a host/Conda run with
  # the same Triton version then loads them and dies ("GLIBC_2.34' not found ... ~/.triton/cache/.../cuda_utils.so").
  export APPTAINERENV_TRITON_CACHE_DIR="${APPTAINERENV_TRITON_CACHE_DIR:-${HOME}/.cache/mykra-ngc/triton}"
  export APPTAINERENV_TORCHINDUCTOR_CACHE_DIR="${APPTAINERENV_TORCHINDUCTOR_CACHE_DIR:-${HOME}/.cache/mykra-ngc/inductor}"
fi

# ------------------------------------------------------------------------------
# 3. Assemble Megatron-Core CLI Argument Arrays
# ------------------------------------------------------------------------------
MODEL_ARGS=(
  --num-layers "${NUM_LAYERS}"
  --hidden-size "${HIDDEN_SIZE}"
  --ffn-hidden-size "${FFN_HIDDEN_SIZE}"
  --num-attention-heads "${NUM_ATTENTION_HEADS}"
  --group-query-attention
  --num-query-groups "${NUM_QUERY_GROUPS}"
  --seq-length "${SEQ_LENGTH}"
  --max-position-embeddings "${SEQ_LENGTH}"
  --position-embedding-type rope
  --rotary-base "${ROTARY_BASE}"
  --rotary-percent 1.0
  --swiglu
  --normalization RMSNorm
  --norm-epsilon 1e-5
  --disable-bias-linear
  --untie-embeddings-and-output-weights
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --init-method-std 0.02
  "${KERNEL_BACKEND_ARGS[@]}"
)

# Resolve optional explicit holdout validation / test manifest files if given
if [[ -z "${VALID_DATA_PATH:-}" && -n "${VALID_DATA_PATH_FILE:-}" && -f "${VALID_DATA_PATH_FILE}" ]]; then
  VALID_DATA_PATH="$(cat "${VALID_DATA_PATH_FILE}")"
fi
if [[ -z "${TEST_DATA_PATH:-}" && -n "${TEST_DATA_PATH_FILE:-}" && -f "${TEST_DATA_PATH_FILE}" ]]; then
  TEST_DATA_PATH="$(cat "${TEST_DATA_PATH_FILE}")"
fi

# Evo-2 byte-level uint8 tokenizer + contig boundary masking (EOD=255)
DATA_ARGS=(
  --tokenizer-type NullTokenizer
  --vocab-size "${NULL_VOCAB_SIZE}"
  --make-vocab-size-divisible-by 128
  --eod-mask-loss
  --reset-position-ids
  --reset-attention-mask
  --num-workers "${DATA_WORKERS}"
  --dataloader-type single
)
if [[ -n "${VALID_DATA_PATH:-}" || -n "${TEST_DATA_PATH:-}" ]]; then
  # Explicit zero-leakage holdout mode (from scripts/build_holdout_set.py):
  # Note: Megatron-Core forbids passing --split alongside --train-data-path / --valid-data-path.
  if [[ -n "${DATA_PATH:-}" ]]; then
    # shellcheck disable=SC2206
    DATA_PATH_ARR=(${DATA_PATH})
    DATA_ARGS+=(--train-data-path "${DATA_PATH_ARR[@]}")
  fi
  if [[ -n "${VALID_DATA_PATH:-}" ]]; then
    # shellcheck disable=SC2206
    VALID_DATA_PATH_ARR=(${VALID_DATA_PATH})
    DATA_ARGS+=(--valid-data-path "${VALID_DATA_PATH_ARR[@]}")
  fi
  if [[ -n "${TEST_DATA_PATH:-}" ]]; then
    # shellcheck disable=SC2206
    TEST_DATA_PATH_ARR=(${TEST_DATA_PATH})
    DATA_ARGS+=(--test-data-path "${TEST_DATA_PATH_ARR[@]}")
  fi
else
  DATA_ARGS+=(--split "${DATA_SPLIT}")
  if [[ -n "${DATA_PATH:-}" ]]; then
    # Allow DATA_PATH to contain multiple weighted shard prefixes (e.g. from *_megatron_data_paths.txt)
    # shellcheck disable=SC2206
    DATA_PATH_ARR=(${DATA_PATH})
    DATA_ARGS+=(--data-path "${DATA_PATH_ARR[@]}")
  fi
fi

if [[ -n "${CHECKPOINT_DIR:-}" ]]; then
  DATA_CACHE_DIR="${DATA_CACHE_DIR:-${CHECKPOINT_DIR}/data_cache}"
  mkdir -p "${DATA_CACHE_DIR}" 2>/dev/null || true
  DATA_ARGS+=(--data-cache-path "${DATA_CACHE_DIR}")
elif [[ -n "${DATA_CACHE_DIR:-}" ]]; then
  mkdir -p "${DATA_CACHE_DIR}" 2>/dev/null || true
  DATA_ARGS+=(--data-cache-path "${DATA_CACHE_DIR}")
fi

if [[ "${EFFECTIVE_PRECISION}" == "fp16" ]]; then
  PRECISION_FLAG="--fp16"
else
  PRECISION_FLAG="--bf16"
fi

# Pure BF16 on Ampere+ (A100), automatic FP16 fallback on Pre-Ampere (Tesla T4)
PARALLEL_ARGS=(
  --tensor-model-parallel-size "${TP_SIZE}"
  --pipeline-model-parallel-size "${PP_SIZE}"
  --context-parallel-size "${CP_SIZE}"
  "${PRECISION_FLAG}"
  --distributed-timeout-minutes 30
)

# FP16 dynamic loss scaling: Megatron's default initial scale (2^32) overflows for the first ~16 steps, which are
# all skipped (no weight update, LR stays 0), so a 20-step smoke test barely trains. Worse, Megatron core_r0.11.0
# re-enables the --overlap-param-gather forward pre-hooks only after the first non-skipped step but disables them
# unconditionally at the first evaluation, which then crashes with `KeyError: Float16Module(...)` in
# `disable_forward_pre_hook` (training.py). Starting at 2^16 avoids both; BF16 does not use loss scaling.
if [[ "${EFFECTIVE_PRECISION}" == "fp16" ]]; then
  PARALLEL_ARGS+=(--initial-loss-scale "${INITIAL_LOSS_SCALE:-65536}")
fi

if [[ "${USE_FSDP}" == "1" ]]; then
  # Note: --overlap-grad-reduce / --overlap-param-gather apply to Megatron DDP, not torch-fsdp2
  PARALLEL_ARGS+=(
    --use-torch-fsdp2
    --ckpt-format torch_dist
  )
elif [[ -n "${CONTAINER_IMAGE:-}" ]] || python3 -c "import transformer_engine" >/dev/null 2>&1 \
     || python3 -c "from apex.optimizers import FusedAdam" >/dev/null 2>&1; then
  PARALLEL_ARGS+=(
    --use-distributed-optimizer
    --overlap-grad-reduce
    --overlap-param-gather
    --ckpt-format torch_dist
  )
else
  # No TE / Apex FusedAdam (e.g. the Conda env from setup_conda_local.sh): Megatron falls back to torch.optim.AdamW,
  # whose per-parameter `step` state the core_r0.11.0 *distributed* optimizer cannot write in torch_dist format
  # ("CheckpointingException: Data should be 1D for a flattened ShardedTensor(key='optimizer.state.step...')").
  # The regular optimizer excludes `step` correctly; on these single-node test setups sharding saves little anyway.
  PARALLEL_ARGS+=(
    --overlap-grad-reduce
    --ckpt-format torch_dist
  )
fi

TRAIN_ARGS=(
  --micro-batch-size "${MICRO_BATCH_SIZE}"
  --global-batch-size "${GLOBAL_BATCH_SIZE}"
  --train-iters "${TRAIN_ITERS}"
  --lr "${LR}"
  --min-lr "${MIN_LR}"
  --lr-decay-style cosine
  --lr-warmup-iters "${LR_WARMUP_ITERS}"
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
  --adam-eps 1e-8
  --clip-grad 1.0
  --seed 42
  --exit-signal-handler
  "${RECOMPUTE_ARGS[@]}"
)
# Optional: save a checkpoint and exit at every EXIT_INTERVAL iterations (simulates a Slurm walltime stop).
# Used for resume tests: run once with EXIT_INTERVAL=10, then again without it and the SAME TRAIN_ITERS.
# (Changing TRAIN_ITERS between runs changes the LR decay length, and Megatron refuses to resume with
#  "OptimizerParamScheduler: class input value ... for total number of iterations do not match".)
if [[ -n "${EXIT_INTERVAL:-}" ]]; then
  TRAIN_ARGS+=(--exit-interval "${EXIT_INTERVAL}")
fi

LOG_CKPT_ARGS=(
  --log-interval "${LOG_INTERVAL}"
  --eval-interval "${EVAL_INTERVAL}"
  --eval-iters "${EVAL_ITERS}"
  --save-interval "${SAVE_INTERVAL}"
  --log-throughput
  --timing-log-level 1
)

if [[ "${LOG_PARAMS_NORM}" == "1" ]]; then
  LOG_CKPT_ARGS+=(--log-params-norm)
fi

if [[ -n "${CHECKPOINT_DIR:-}" ]]; then
  LOG_CKPT_ARGS+=(--save "${CHECKPOINT_DIR}")
  if [[ "${ASYNC_CKPT}" == "1" && "${USE_FSDP}" == "0" ]]; then
    # Overlap ~40 GB distributed torch_dist checkpoint writes with the next training step
    LOG_CKPT_ARGS+=(--async-save)
  fi
  # Resume automatically if checkpoints already exist in CHECKPOINT_DIR
  if [[ -f "${CHECKPOINT_DIR}/latest_checkpointed_iteration.txt" ]]; then
    LOG_CKPT_ARGS+=(--load "${CHECKPOINT_DIR}")
  elif [[ -n "${LOAD_DIR:-}" ]]; then
    # Starting context extension from a Stage 1 checkpoint
    LOG_CKPT_ARGS+=(--load "${LOAD_DIR}" --no-load-optim --no-load-rng)
  fi
fi

if [[ -n "${TENSORBOARD_DIR:-}" ]]; then
  LOG_CKPT_ARGS+=(
    --tensorboard-dir "${TENSORBOARD_DIR}"
    --tensorboard-log-interval "${TENSORBOARD_LOG_INTERVAL}"
    --tensorboard-queue-size "${TENSORBOARD_QUEUE_SIZE}"
    --log-timers-to-tensorboard
    --log-memory-to-tensorboard
    --log-validation-ppl-to-tensorboard
  )
fi

if [[ -n "${WANDB_PROJECT:-}" ]]; then
  WANDB_SAVE_DIR="${WANDB_SAVE_DIR:-${CHECKPOINT_DIR:-.}/wandb}"
  WANDB_EXP_NAME="${WANDB_EXP_NAME:-mykra-${MODEL_SIZE}-${STAGE}}"
  mkdir -p "${WANDB_SAVE_DIR}"
  LOG_CKPT_ARGS+=(
    --wandb-project "${WANDB_PROJECT}"
    --wandb-exp-name "${WANDB_EXP_NAME}"
    --wandb-save-dir "${WANDB_SAVE_DIR}"
  )
fi

MEGATRON_ALL_ARGS=(
  "${MODEL_ARGS[@]}"
  "${DATA_ARGS[@]}"
  "${PARALLEL_ARGS[@]}"
  "${TRAIN_ARGS[@]}"
  "${LOG_CKPT_ARGS[@]}"
)

# Guard helper: verifies that every Megatron .bin/.idx shard in DATA_PATH uses
# Mykra's official uint8 ASCII vocabulary (A=65, C=67, G=71, T=84, N=78, EOD=255)
# and rejects incompatible 0..5 shards (e.g. from legacy fasta2bin.py with EOD=5).
verify_mykra_ascii_shards() {
  if [[ -z "${DATA_PATH:-}" && -z "${VALID_DATA_PATH:-}" && -z "${TEST_DATA_PATH:-}" ]]; then
    return 0
  fi
  python3 - "${DATA_PATH:-}" "${VALID_DATA_PATH:-}" "${TEST_DATA_PATH:-}" <<'PY'
import struct, sys
from pathlib import Path

prefixes = []
for raw_spec in sys.argv[1:]:
    tokens = raw_spec.split()
    if not tokens:
        continue
    prefixes.extend([tokens[0]] if len(tokens) == 1 else tokens[1::2])
for pref in prefixes:
    idx_p = Path(f"{pref}.idx")
    bin_p = Path(f"{pref}.bin")
    if not idx_p.is_file() or not bin_p.is_file():
        continue
    hdr = idx_p.read_bytes()[:38]
    if len(hdr) < 38 or hdr[:9] != b"MMIDIDX\x00\x00":
        sys.stderr.write(f"ERROR: Invalid Megatron .idx header in {idx_p}\n")
        sys.exit(1)
    dtype_code = hdr[17]
    if dtype_code != 1:
        sys.stderr.write(
            f"ERROR: Incompatible dtype_code={dtype_code} in {idx_p} (Mykra requires uint8 dtype_code=1 from mykra-prep).\n"
        )
        sys.exit(1)
    first_len = struct.unpack("<i", hdr[34:38])[0]
    with bin_p.open("rb") as bf:
        seq = bf.read(max(1, min(first_len, 1_048_576)))
    if first_len <= len(seq) and seq[first_len - 1] != 255:
        sys.stderr.write(
            f"ERROR: Incompatible token encoding in {bin_p}: first sequence ends with byte {seq[first_len - 1]} "
            f"instead of Mykra EOD=255 (0xFF). Did this shard come from fasta2bin.py (0..4, EOD=5)? "
            f"Re-generate training shards with `mykra-prep prepare` (--vocab ascii).\n"
        )
        sys.exit(1)
    body = seq[:-1] if first_len <= len(seq) else seq
    if any(b < 32 for b in body[:4096]):
        sys.stderr.write(
            f"ERROR: Incompatible non-ASCII token bytes (<32) found in {bin_p} (likely 0..5 compact tokens from fasta2bin.py). "
            f"Mykra training requires `mykra-prep` ASCII uint8 (A=65, C=67, G=71, T=84, N=78, EOD=255).\n"
        )
        sys.exit(1)
PY
}
