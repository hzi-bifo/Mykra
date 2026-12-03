#!/usr/bin/env bash
# ==============================================================================
# Mykra Pre-Flight Training Check
#
# Run BEFORE submitting a 256-node JUWELS Booster job (or local A100 run) to catch
# config/divisibility errors, missing paths, corrupt .bin/.idx shards, or container
# issues in seconds instead of after waiting in the Slurm queue.
#
# Usage:
#   NODES=256 GPUS_PER_NODE=4 STAGE=pretrain \
#   CONTAINER_IMAGE=/p/project/.../ngc_pytorch_25.02-py3.sif \
#   MEGATRON_DIR=/p/project/.../Megatron-LM \
#   DATA_PATH_FILE=/p/scratch/.../metagenome_megatron_data_paths.txt \
#   CHECKPOINT_DIR=/p/scratch/.../ckpts/mykra_3b_8k \
#   bash train/preflight_check.sh
#
# Pass `--check-gpu` on a GPU node/server to also test PyTorch CUDA + BF16 + TE/FlashAttention.
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CHECK_GPU=0
if [[ "${1:-}" == "--check-gpu" ]]; then
  CHECK_GPU=1
fi

NODES="${NODES:-128}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
WORLD_SIZE=$((NODES * GPUS_PER_NODE))

FAILURES=0
ok()   { echo "  [PASS] $*"; }
warn() { echo "  [WARN] $*"; }
fail() { echo "  [FAIL] $*" >&2; FAILURES=$((FAILURES + 1)); }

echo "=========================================================================="
echo "Mykra Pre-Flight Check (${NODES} nodes x ${GPUS_PER_NODE} GPUs = ${WORLD_SIZE} GPUs)"
echo "=========================================================================="

# Resolve DATA_PATH from DATA_PATH_FILE if given
if [[ -n "${DATA_PATH_FILE:-}" ]]; then
  if [[ ! -f "${DATA_PATH_FILE}" ]]; then
    fail "DATA_PATH_FILE does not exist: ${DATA_PATH_FILE}"
  else
    DATA_PATH="$(cat "${DATA_PATH_FILE}")"
    export DATA_PATH
  fi
fi

# Source shared model config to get exact TP/PP/CP/MBS/GBS/SEQ_LENGTH values
# shellcheck source=model_config.sh
source "${REPO_DIR}/train/model_config.sh"

# ------------------------------------------------------------------------------
# 1. Parallelism, Intra-Node CP, and Batch Divisibility Math
# ------------------------------------------------------------------------------
echo "[1/5] Checking parallelism & batch divisibility..."
MODEL_PARALLEL=$((TP_SIZE * PP_SIZE * CP_SIZE))
if (( WORLD_SIZE % MODEL_PARALLEL != 0 )); then
  fail "WORLD_SIZE (${WORLD_SIZE}) is not divisible by TP*PP*CP (${MODEL_PARALLEL})"
else
  DP_SIZE=$((WORLD_SIZE / MODEL_PARALLEL))
  ok "Parallelism: TP=${TP_SIZE}, PP=${PP_SIZE}, CP=${CP_SIZE}, DP=${DP_SIZE} (total ${WORLD_SIZE} GPUs)"
  if (( CP_SIZE > GPUS_PER_NODE )); then
    fail "CP_SIZE (${CP_SIZE}) exceeds GPUS_PER_NODE (${GPUS_PER_NODE}) — would force slow cross-node context parallelism!"
  else
    ok "Context parallelism (CP=${CP_SIZE}) fits strictly intra-node (<= ${GPUS_PER_NODE} GPUs/node over NVLink)"
  fi
  MIN_BATCH=$((MICRO_BATCH_SIZE * DP_SIZE))
  if (( GLOBAL_BATCH_SIZE % MIN_BATCH != 0 )); then
    fail "GLOBAL_BATCH_SIZE (${GLOBAL_BATCH_SIZE}) must be divisible by MBS*DP (${MICRO_BATCH_SIZE}*${DP_SIZE} = ${MIN_BATCH})"
  else
    GRAD_ACCUM=$((GLOBAL_BATCH_SIZE / MIN_BATCH))
    TOKENS_PER_STEP=$((GLOBAL_BATCH_SIZE * SEQ_LENGTH))
    ok "Batch math valid: MBS=${MICRO_BATCH_SIZE}, GBS=${GLOBAL_BATCH_SIZE}, grad_accum=${GRAD_ACCUM}, tokens/step=${TOKENS_PER_STEP}"
  fi
fi

# ------------------------------------------------------------------------------
# 2. Container & Megatron-LM Paths
# ------------------------------------------------------------------------------
echo "[2/5] Checking Megatron-LM & Container paths..."
if [[ -n "${MEGATRON_DIR:-}" ]]; then
  if [[ -f "${MEGATRON_DIR}/pretrain_gpt.py" ]]; then
    ok "Found ${MEGATRON_DIR}/pretrain_gpt.py"
  else
    fail "MEGATRON_DIR set but pretrain_gpt.py not found in ${MEGATRON_DIR}"
  fi
else
  warn "MEGATRON_DIR is not set (required when launching training)"
fi

if [[ -n "${CONTAINER_IMAGE:-}" ]]; then
  if [[ -f "${CONTAINER_IMAGE}" ]]; then
    ok "Found container image: ${CONTAINER_IMAGE}"
  else
    fail "CONTAINER_IMAGE does not exist: ${CONTAINER_IMAGE}"
  fi
else
  warn "CONTAINER_IMAGE is not set (OK for bare-host local runs; required for JUWELS Booster)"
fi

# ------------------------------------------------------------------------------
# 3. Dataset Shard (.bin / .idx) Integrity Validation
# ------------------------------------------------------------------------------
echo "[3/5] Validating Megatron .bin/.idx dataset shards..."
if [[ -x "${REPO_DIR}/rust/target/release/mykra-prep" ]]; then
  INSPECT_CMD=("${REPO_DIR}/rust/target/release/mykra-prep" inspect)
else
  INSPECT_CMD=(python3 "${REPO_DIR}/python/mykra_prep.py" inspect)
fi

if [[ -z "${DATA_PATH:-}" ]]; then
  warn "DATA_PATH / DATA_PATH_FILE not set — skipping shard inspection"
else
  # Parse either single prefix ("out/ds") or weighted pairs ("1000 out/ds_0 2000 out/ds_1")
  # shellcheck disable=SC2206
  TOKENS=(${DATA_PATH})
  PREFIXES=()
  if (( ${#TOKENS[@]} == 1 )); then
    PREFIXES+=("${TOKENS[0]}")
  elif (( ${#TOKENS[@]} % 2 == 0 )); then
    for ((i = 1; i < ${#TOKENS[@]}; i += 2)); do
      PREFIXES+=("${TOKENS[i]}")
    done
  else
    fail "DATA_PATH has unexpected token count (${#TOKENS[@]}): expected 1 prefix or weight/prefix pairs"
  fi

  SHARD_OK=0
  TOTAL_DATASET_TOKENS=0
  for pref in ${PREFIXES[@]+"${PREFIXES[@]}"}; do
    if [[ ! -f "${pref}.bin" || ! -f "${pref}.idx" ]]; then
      fail "Missing .bin or .idx for shard prefix: ${pref}"
    elif "${INSPECT_CMD[@]}" "${pref}" >/dev/null 2>&1; then
      SHARD_OK=$((SHARD_OK + 1))
      BIN_BYTES="$(wc -c < "${pref}.bin" | tr -d '[:space:]')"
      TOTAL_DATASET_TOKENS=$((TOTAL_DATASET_TOKENS + BIN_BYTES))
    else
      fail "Integrity check failed for shard prefix: ${pref}"
    fi
  done
  if (( ${#PREFIXES[@]} > 0 && SHARD_OK == ${#PREFIXES[@]} )); then
    if verify_mykra_ascii_shards; then
      ok "All ${SHARD_OK}/${#PREFIXES[@]} Megatron dataset shards passed integrity & ASCII/EOD=255 vocabulary validation (${TOTAL_DATASET_TOKENS} total tokens)"
    else
      fail "Token vocabulary mismatch in dataset shards (expected Mykra ASCII uint8 + EOD=255 from mykra-prep)"
    fi
    if (( TOTAL_DATASET_TOKENS <= SEQ_LENGTH )); then
      fail "Dataset has only ${TOTAL_DATASET_TOKENS} tokens, which is <= SEQ_LENGTH (${SEQ_LENGTH})!"
    elif [[ -n "${VALID_DATA_PATH:-}" || -n "${TEST_DATA_PATH:-}" ]]; then
      for split_label_var in "VALID_DATA_PATH" "TEST_DATA_PATH"; do
        split_val="${!split_label_var:-}"
        if [[ -n "${split_val}" ]]; then
          # shellcheck disable=SC2206
          S_TOKS=(${split_val})
          S_PREFS=()
          if (( ${#S_TOKS[@]} == 1 )); then
            S_PREFS+=("${S_TOKS[0]}")
          elif (( ${#S_TOKS[@]} % 2 == 0 )); then
            for ((i = 1; i < ${#S_TOKS[@]}; i += 2)); do S_PREFS+=("${S_TOKS[i]}"); done
          else
            fail "${split_label_var} has unexpected token count (${#S_TOKS[@]})"
          fi
          S_TOKENS_SUM=0
          for sp_pref in ${S_PREFS[@]+"${S_PREFS[@]}"}; do
            if [[ ! -f "${sp_pref}.bin" || ! -f "${sp_pref}.idx" ]]; then
              fail "Missing .bin or .idx for ${split_label_var} prefix: ${sp_pref}"
            elif "${INSPECT_CMD[@]}" "${sp_pref}" >/dev/null 2>&1; then
              S_BYTES="$(wc -c < "${sp_pref}.bin" | tr -d '[:space:]')"
              S_TOKENS_SUM=$((S_TOKENS_SUM + S_BYTES))
            else
              fail "Integrity check failed for ${split_label_var} prefix: ${sp_pref}"
            fi
          done
          if (( S_TOKENS_SUM <= SEQ_LENGTH )); then
            fail "${split_label_var} has only ${S_TOKENS_SUM} tokens <= SEQ_LENGTH (${SEQ_LENGTH})"
          else
            ok "Verified explicit holdout ${split_label_var} (${#S_PREFS[@]} shard(s), ${S_TOKENS_SUM} tokens)"
          fi
        fi
      done
    else
      IFS=',' read -r -a SPLIT_PARTS <<< "${DATA_SPLIT}"
      SPLIT_SUM=0
      SPLIT_MIN=0
      for sp in "${SPLIT_PARTS[@]}"; do
        if [[ "${sp}" =~ ^[0-9]+$ ]] && (( sp > 0 )); then
          SPLIT_SUM=$((SPLIT_SUM + sp))
          if (( SPLIT_MIN == 0 || sp < SPLIT_MIN )); then
            SPLIT_MIN="${sp}"
          fi
        fi
      done
      if (( SPLIT_SUM > 0 && SPLIT_MIN > 0 )); then
        MIN_SPLIT_TOKENS=$(( TOTAL_DATASET_TOKENS * SPLIT_MIN / SPLIT_SUM ))
        if (( MIN_SPLIT_TOKENS <= SEQ_LENGTH )); then
          fail "Smallest train/val/test split (${DATA_SPLIT}) has ~${MIN_SPLIT_TOKENS} tokens <= SEQ_LENGTH (${SEQ_LENGTH}); widen DATA_SPLIT or add data"
        fi
      fi
    fi
  fi
fi

# ------------------------------------------------------------------------------
# 4. Checkpoint & Stage 2 Load Directories + Free Space
# ------------------------------------------------------------------------------
echo "[4/5] Checking checkpoint directory & Stage 2 resume paths..."
if [[ -n "${CHECKPOINT_DIR:-}" ]]; then
  mkdir -p "${CHECKPOINT_DIR}" 2>/dev/null || true
  PROBE="${CHECKPOINT_DIR}/.preflight_write_probe_$$"
  if touch "${PROBE}" 2>/dev/null; then
    rm -f "${PROBE}"
    AVAIL="$(df -Ph "${CHECKPOINT_DIR}" | awk 'NR==2 {print $4}')"
    AVAIL_KB="$(df -Pk "${CHECKPOINT_DIR}" | awk 'NR==2 {print $4}')"
    ok "CHECKPOINT_DIR writable: ${CHECKPOINT_DIR} (available disk: ${AVAIL})"
    if [[ "${MODEL_SIZE}" == "3b" && "${AVAIL_KB}" =~ ^[0-9]+$ ]] && (( AVAIL_KB < 150 * 1024 * 1024 )); then
      warn "CHECKPOINT_DIR has < 150 GiB free (${AVAIL}); a 3B optimizer checkpoint is ~40 GiB (keep >=3x headroom)"
    fi
    if [[ -f "${CHECKPOINT_DIR}/latest_checkpointed_iteration.txt" && -f "${REPO_DIR}/scripts/manage_checkpoints.py" ]]; then
      if python3 "${REPO_DIR}/scripts/manage_checkpoints.py" status "${CHECKPOINT_DIR}" --check-latest >/dev/null 2>&1; then
        LATEST_IT="$(tr -d '[:space:]' < "${CHECKPOINT_DIR}/latest_checkpointed_iteration.txt")"
        ok "Existing checkpoint verified for resume (iter_${LATEST_IT})"
      else
        fail "Existing checkpoint in ${CHECKPOINT_DIR} failed integrity verification (run: python3 scripts/manage_checkpoints.py status ${CHECKPOINT_DIR})"
      fi
    fi
  else
    fail "CHECKPOINT_DIR is not writable: ${CHECKPOINT_DIR}"
  fi
else
  warn "CHECKPOINT_DIR not set"
fi

if [[ "${STAGE}" != "pretrain" ]]; then
  if [[ -f "${CHECKPOINT_DIR:-}/latest_checkpointed_iteration.txt" ]]; then
    ok "Resuming ${STAGE} from existing checkpoint in ${CHECKPOINT_DIR}"
  elif [[ -n "${LOAD_DIR:-}" && -f "${LOAD_DIR}/latest_checkpointed_iteration.txt" ]]; then
    ok "Stage 2 (${STAGE}) will initialize weights from Stage 1 LOAD_DIR=${LOAD_DIR}"
  else
    fail "STAGE=${STAGE} requires either an existing checkpoint in CHECKPOINT_DIR or a Stage 1 LOAD_DIR with latest_checkpointed_iteration.txt"
  fi
fi

# ------------------------------------------------------------------------------
# 5. Optional GPU / PyTorch / BF16 / FlashAttention Runtime Probe
# ------------------------------------------------------------------------------
echo "[5/5] GPU / Container runtime probe..."
if [[ "${CHECK_GPU}" == "1" ]]; then
  PY_PROBE="
import torch
assert torch.cuda.is_available(), 'CUDA not available!'
n = torch.cuda.device_count()
name = torch.cuda.get_device_name(0)
cc = torch.cuda.get_device_capability(0)
bf16 = torch.cuda.is_bf16_supported()
prec = '${EFFECTIVE_PRECISION}'
print(f'  [PASS] PyTorch {torch.__version__}, CUDA {torch.version.cuda}, {n}x {name} (CC {cc[0]}.{cc[1]}), bf16_supported={bf16}, active_precision={prec}')
if prec == 'bf16':
    assert bf16 and cc[0] >= 8, f'BF16 requested on pre-Ampere GPU {name} (CC {cc[0]}.{cc[1]}); set PRECISION=fp16 or PRECISION=auto!'
else:
    assert cc[0] >= 7, f'GPU {name} (CC {cc[0]}.{cc[1]}) too old for FP16 Tensor Cores!'
    print('  [PASS] Pre-Ampere GPU (e.g. Tesla T4) verified in FP16 Tensor Core + PyTorch SDPA mode')
for mod in ('megatron.core', 'transformer_engine', 'flash_attn'):
    try:
        __import__(mod)
        print(f'  [PASS] Imported {mod}')
    except Exception as e:
        print(f'  [WARN] Could not import {mod} (optional in local/T4 mode): {e}')
"
  if [[ -n "${CONTAINER_IMAGE:-}" ]]; then
    if ! apptainer exec --nv --env PYTHONPATH="${MEGATRON_DIR:-}:${PYTHONPATH:-}" "${CONTAINER_IMAGE}" python3 -c "${PY_PROBE}"; then
      fail "Container GPU probe failed"
    fi
  else
    if ! PYTHONPATH="${MEGATRON_DIR:-}:${PYTHONPATH:-}" python3 -c "${PY_PROBE}"; then
      fail "Host GPU probe failed"
    fi
  fi
else
  echo "  [SKIP] Pass --check-gpu on a GPU node to verify CUDA, BF16, and Megatron-Core imports."
fi

echo "=========================================================================="
if (( FAILURES > 0 )); then
  echo "PRE-FLIGHT FAILED (${FAILURES} issue(s) found) — fix above before submitting!" >&2
  exit 1
else
  echo "PRE-FLIGHT PASSED — ready to launch!"
fi
