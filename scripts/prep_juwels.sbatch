#!/bin/bash
# ==============================================================================
# Meta-Evo TB-Scale CPU Data Preparation Slurm Script (JUWELS Cluster / Booster)
#
# Runs dataset inspection (`--check`) and/or multi-threaded FASTA -> Megatron
# `.bin`/`.idx` shard generation on CPU nodes so zero A100 GPU hours are wasted.
#
# Crucially generates SEPARATE long-contig shards for Stage 2 context extension:
#   - 8k   (Stage 1 pretraining) : --chunk-size 8192   --min-chunk-size 1024
#   - 64k  (Stage 2 extend64k)   : --chunk-size 65536  --min-chunk-size 32768
#   - 128k (Stage 2 extend128k)  : --chunk-size 131072 --min-chunk-size 65536
# Because `--reset-attention-mask` isolates `<EOD>` boundaries, Stage 2 MUST train
# on contiguous >=32k / >=64k scaffolds so self-attention spans full 64k-128k windows.
#
# Usage:
#   # 1. Pre-flight folder benchmark + grant CSV/HTML report (~2-5 min):
#   sbatch --account=<YOUR_JSC_PROJECT> \
#     --export=ALL,PREP_STAGE=check,\
#     INPUT_PATH=/p/largedata/.../metagenomes,\
#     REF_INDEX=/p/project/.../ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx,\
#     OUT_DIR=/p/scratch/.../data \
#     scripts/prep_juwels.sbatch
#
#   # 2. Full Stage-1 (8k) + Stage-2 (64k & 128k) shard generation:
#   sbatch --account=<YOUR_JSC_PROJECT> \
#     --export=ALL,PREP_STAGE=all,\
#     INPUT_PATH=/p/largedata/.../metagenomes,\
#     REF_INDEX=/p/project/.../ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx,\
#     OUT_DIR=/p/scratch/.../data \
#     scripts/prep_juwels.sbatch
# ==============================================================================

#SBATCH --job-name=meta-evo-prep
#SBATCH --account=YOUR_JSC_PROJECT
# Note: On JUWELS Cluster use `--partition=batch` (or `mem192`); if running on
# JUWELS Booster without Cluster access, override with `sbatch --partition=booster --gres=gpu:4`.
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=48
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm-%x-%j.out
#SBATCH --error=logs/slurm-%x-%j.err

set -euo pipefail
mkdir -p logs

SUBMIT_BASE="${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -z "${REPO_DIR:-}" ]]; then
  if [[ -f "${SUBMIT_BASE}/rust/Cargo.toml" ]]; then
    REPO_DIR="${SUBMIT_BASE}"
  elif [[ -f "${SUBMIT_BASE}/../rust/Cargo.toml" ]]; then
    REPO_DIR="$(cd "${SUBMIT_BASE}/.." && pwd)"
  else
    echo "Error: Could not locate Meta-Evo repository from ${SUBMIT_BASE}; set REPO_DIR." >&2
    exit 1
  fi
fi

PREP_STAGE="${PREP_STAGE:-all}"          # check | 8k | 64k | 128k | all
OUT_DIR="${OUT_DIR:?Set OUT_DIR (e.g. /p/scratch/<project>/data)}"
THREADS="${THREADS:-${SLURM_CPUS_PER_TASK:-48}}"
MAX_N_FRAC="${MAX_N_FRAC:-0.05}"
MAX_REF_CONTAINMENT="${MAX_REF_CONTAINMENT:-0.05}"
CHECK_SAMPLE_MB="${CHECK_SAMPLE_MB:-256}"
REVERSE_COMPLEMENT="${REVERSE_COMPLEMENT:-0}"

mkdir -p "${OUT_DIR}"

# Build input args (--input or --input-list)
INPUT_ARGS=()
if [[ -n "${INPUT_LIST:-}" ]]; then
  INPUT_ARGS+=(--input-list "${INPUT_LIST}")
elif [[ -n "${INPUT_PATH:-}" ]]; then
  INPUT_ARGS+=(--input "${INPUT_PATH}")
else
  echo "Error: Set either INPUT_PATH (folder/file) or INPUT_LIST (manifest txt)." >&2
  exit 1
fi

EXTRA_PREP_ARGS=()
if [[ -n "${REF_INDEX:-}" ]]; then
  if [[ ! -f "${REF_INDEX}" ]]; then
    echo "Error: REF_INDEX file does not exist: ${REF_INDEX}" >&2
    exit 1
  fi
  EXTRA_PREP_ARGS+=(--ref-index "${REF_INDEX}" --max-ref-containment "${MAX_REF_CONTAINMENT}")
else
  echo "WARN: REF_INDEX is unset — running without reference exclusion filtering!" >&2
fi

if [[ "${REVERSE_COMPLEMENT}" == "1" ]]; then
  EXTRA_PREP_ARGS+=(--reverse-complement)
fi

SAVE_BLOOM_ARGS=()
if [[ "${SKIP_SIMILAR:-0}" == "1" ]]; then
  EXTRA_PREP_ARGS+=(
    --skip-similar-sequences
    --similarity-threshold "${SIMILARITY_THRESHOLD:-0.80}"
    --dedup-scaled "${DEDUP_SCALED:-250}"
    --dedup-bloom-mb "${DEDUP_BLOOM_MB:-32768}"
  )
  if [[ -n "${LOAD_DEDUP_BLOOM:-}" ]]; then
    EXTRA_PREP_ARGS+=(--load-dedup-bloom "${LOAD_DEDUP_BLOOM}")
  fi
  if [[ -n "${SAVE_DEDUP_BLOOM:-}" ]]; then
    SAVE_BLOOM_ARGS+=(--save-dedup-bloom "${SAVE_DEDUP_BLOOM}")
  fi
fi

if [[ -x "${REPO_DIR}/rust/target/release/meta-evo-prep" ]]; then
  PREP_CMD=("${REPO_DIR}/rust/target/release/meta-evo-prep")
else
  echo "[prep] Rust binary not found; falling back to Python implementation"
  PREP_CMD=(python3 "${REPO_DIR}/python/meta_evo_prep.py")
fi

echo "=========================================================================="
echo "Meta-Evo Data Preparation | Job ID: ${SLURM_JOB_ID:-local}"
echo "  Stage    : ${PREP_STAGE}"
echo "  Threads  : ${THREADS}"
echo "  Out dir  : ${OUT_DIR}"
echo "  Ref idx  : ${REF_INDEX:-(none)}"
echo "=========================================================================="

run_check() {
  echo "[prep:check] Running dataset folder inspection & throughput benchmark..."
  "${PREP_CMD[@]}" prepare \
    "${INPUT_ARGS[@]}" \
    --output-prefix "${OUT_DIR}/metagenome" \
    --chunk-size 8192 --exact-chunk-tokens --min-chunk-size 1024 \
    --max-n-frac "${MAX_N_FRAC}" \
    ${EXTRA_PREP_ARGS[@]+"${EXTRA_PREP_ARGS[@]}"} \
    --keep-shards --threads "${THREADS}" \
    --check --check-sample-mb "${CHECK_SAMPLE_MB}"
}

run_8k() {
  echo "[prep:8k] Building Stage-1 8,192-bp pretraining shards..."
  "${PREP_CMD[@]}" prepare \
    "${INPUT_ARGS[@]}" \
    --output-prefix "${OUT_DIR}/metagenome_8k" \
    --chunk-size 8192 --exact-chunk-tokens --min-chunk-size 1024 \
    --max-n-frac "${MAX_N_FRAC}" \
    ${EXTRA_PREP_ARGS[@]+"${EXTRA_PREP_ARGS[@]}"} \
    ${SAVE_BLOOM_ARGS[@]+"${SAVE_BLOOM_ARGS[@]}"} \
    --keep-shards \
    --stats-json "${OUT_DIR}/metagenome_8k_stats.json" \
    --threads "${THREADS}"
}

run_64k() {
  echo "[prep:64k] Building Stage-2 65,536-bp long-contig shards (min contig >= 32,768 bp)..."
  "${PREP_CMD[@]}" prepare \
    "${INPUT_ARGS[@]}" \
    --output-prefix "${OUT_DIR}/metagenome_64k" \
    --chunk-size 65536 --exact-chunk-tokens --min-chunk-size 32768 \
    --max-n-frac "${MAX_N_FRAC}" \
    ${EXTRA_PREP_ARGS[@]+"${EXTRA_PREP_ARGS[@]}"} \
    ${SAVE_BLOOM_ARGS[@]+"${SAVE_BLOOM_ARGS[@]}"} \
    --keep-shards \
    --stats-json "${OUT_DIR}/metagenome_64k_stats.json" \
    --threads "${THREADS}"
}

run_128k() {
  echo "[prep:128k] Building Stage-2 131,072-bp ultra-long-contig shards (min contig >= 65,536 bp)..."
  "${PREP_CMD[@]}" prepare \
    "${INPUT_ARGS[@]}" \
    --output-prefix "${OUT_DIR}/metagenome_128k" \
    --chunk-size 131072 --exact-chunk-tokens --min-chunk-size 65536 \
    --max-n-frac "${MAX_N_FRAC}" \
    ${EXTRA_PREP_ARGS[@]+"${EXTRA_PREP_ARGS[@]}"} \
    ${SAVE_BLOOM_ARGS[@]+"${SAVE_BLOOM_ARGS[@]}"} \
    --keep-shards \
    --stats-json "${OUT_DIR}/metagenome_128k_stats.json" \
    --threads "${THREADS}"
}

case "${PREP_STAGE}" in
  check) run_check ;;
  8k)    run_8k ;;
  64k)   run_64k ;;
  128k)  run_128k ;;
  all)
    run_check
    run_8k
    run_64k
    run_128k
    ;;
  *)
    echo "Error: Unknown PREP_STAGE='${PREP_STAGE}' (expected check, 8k, 64k, 128k, or all)" >&2
    exit 1
    ;;
esac

echo "[prep] Completed PREP_STAGE=${PREP_STAGE} -> ${OUT_DIR}"
