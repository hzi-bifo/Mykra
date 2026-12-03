#!/usr/bin/env bash
# ==============================================================================
# Mykra / Meta-Evo Local Preprocessing & Eukaryotic-Virus Filtering Benchmark
#
# End-to-end test & speed benchmark for:
#   1. Eukaryotic-virus exclusion DB (`eukaryotic_viruses.kidx`) presence / build
#   2. Binary tokenization + FracMinHash filtering throughput (`--check`: No-Filter vs
#      With-Filter MB/s, thread scaling, drop rates, and Tbp runtime projections)
#   3. Real `.bin`/`.idx` shard generation (`--keep-shards`) ready for `train_local_single_a100.sh`
#
# Usage:
#   # A. Benchmark on your own FASTA / FASTA.gz folder or file:
#   bash scripts/benchmark_prep_local.sh /path/to/metagenome_folder
#
#   # B. Benchmark with auto-generated ~64 MB `.fna.gz` dataset (spiked with 5% euk-virus hits):
#   bash scripts/benchmark_prep_local.sh
# ==============================================================================

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INPUT_TARGET="${1:-}"
OUT_DIR="${OUT_DIR:-${REPO_DIR}/local_prep_benchmark}"
REF_DIR="${REF_DIR:-${REPO_DIR}/ref_db/eukaryotic_viruses}"
REF_KIDX="${REF_KIDX:-${REF_DIR}/eukaryotic_viruses.kidx}"
THREADS="${THREADS:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)}"
CHECK_SAMPLE_MB="${CHECK_SAMPLE_MB:-128}"
MAX_REF_CONTAINMENT="${MAX_REF_CONTAINMENT:-0.05}"

mkdir -p "${OUT_DIR}"

if [[ -x "${REPO_DIR}/rust/target/release/meta-evo-prep" ]]; then
  PREP_CMD=("${REPO_DIR}/rust/target/release/meta-evo-prep")
else
  echo "[bench] Rust binary not found — building release binary via cargo..."
  if command -v cargo >/dev/null 2>&1; then
    cargo build --release --manifest-path "${REPO_DIR}/rust/Cargo.toml"
    PREP_CMD=("${REPO_DIR}/rust/target/release/meta-evo-prep")
  else
    echo "[bench] WARN: cargo not installed; using Python fallback (slower than Rust)."
    PREP_CMD=(python3 "${REPO_DIR}/python/meta_evo_prep.py")
  fi
fi

# 1. Ensure eukaryotic-virus exclusion DB (.kidx) is downloaded and built
echo "=========================================================================="
echo "[1/3] Checking Eukaryotic-Virus Exclusion Index (${REF_KIDX})"
echo "=========================================================================="
if [[ ! -f "${REF_KIDX}" ]]; then
  echo "[bench] Exclusion DB not found at ${REF_KIDX}."
  echo "[bench] Downloading NCBI RefSeq eukaryotic-host viral genomes (requires internet on login/head node)..."
  if ! python3 "${REPO_DIR}/scripts/download_euk_viruses.py" \
      --output-dir "${REF_DIR}" --k 31 --scaled 10 --threads "${THREADS}"; then
    echo "" >&2
    echo "ERROR: Could not download eukaryotic viruses (does this compute node lack internet access?)." >&2
    echo "Run this once on a login node with internet access first:" >&2
    echo "  bash scripts/setup.sh --install-datasets" >&2
    echo "  python3 scripts/download_euk_viruses.py --output-dir ref_db/eukaryotic_viruses --k 31 --scaled 10" >&2
    exit 1
  fi
else
  "${PREP_CMD[@]}" inspect-ref "${REF_KIDX}"
fi

# 2. Prepare input target (or generate synthetic .fna.gz spiked with real euk-virus sequences if omitted)
if [[ -z "${INPUT_TARGET}" ]]; then
  INPUT_TARGET="${OUT_DIR}/synthetic_spiked_inputs"
  if [[ ! -d "${INPUT_TARGET}" ]]; then
    echo ""
    echo "[bench] No input folder provided — generating 8 gzipped FASTA files (~64 Mbp total, 5% euk-virus spiked) in ${INPUT_TARGET}..."
    mkdir -p "${INPUT_TARGET}"
    python3 - "${INPUT_TARGET}" "${REF_DIR}/eukaryotic_viruses.fna.gz" <<'PY'
import gzip, os, random, sys
from pathlib import Path

out_dir = Path(sys.argv[1])
virus_fna = Path(sys.argv[2])
rng = random.Random(42)

# Load a real eukaryotic virus contig snippet if available so filtering drops ~5% realistically
virus_seq = ""
if virus_fna.is_file():
    with gzip.open(virus_fna, "rt", encoding="utf-8", errors="replace") as vf:
        chunks = []
        for line in vf:
            if not line.startswith(">"):
                chunks.append(line.strip())
                if sum(len(c) for c in chunks) >= 16384:
                    break
        virus_seq = "".join(chunks)[:8192]

if len(virus_seq) < 4096:
    virus_seq = "".join(rng.choices("ACGT", k=8192))

bases = "ACGT"
for shard in range(8):
    gz_path = out_dir / f"metagenome_part_{shard:02d}.fna.gz"
    # Build ~8 Mbp per file (500 contigs x 16 kbp)
    block = "".join(rng.choices(bases, k=16384))
    with gzip.open(gz_path, "wt", encoding="utf-8", compresslevel=1) as out_f:
        for c in range(500):
            if c % 20 == 0:
                # 5% spiked eukaryotic-virus contig
                out_f.write(f">spiked_euk_virus_{shard}_{c}\n{virus_seq * 2}\n")
            else:
                # Rotate random block slightly so k-mers vary
                rot = (c * 97) % 8192
                seq = block[rot:] + block[:rot]
                out_f.write(f">prok_contig_{shard}_{c}\n{seq}\n")
PY
  fi
fi

# 3. Run `--check` benchmark (measures No-Filter vs With-Filter MB/s, thread scaling, CSVs & HTML)
echo ""
echo "=========================================================================="
echo "[2/3] Running Tokenization & Eukaryotic-Virus Filtering Speed Benchmark (--check)"
echo "=========================================================================="
"${PREP_CMD[@]}" prepare \
  --input "${INPUT_TARGET}" \
  --output-prefix "${OUT_DIR}/bench" \
  --chunk-size 8192 --exact-chunk-tokens --min-chunk-size 1024 \
  --max-n-frac 0.05 \
  --ref-index "${REF_KIDX}" \
  --max-ref-containment "${MAX_REF_CONTAINMENT}" \
  --keep-shards \
  --threads "${THREADS}" \
  --check --check-sample-mb "${CHECK_SAMPLE_MB}"

# 4. Run actual `.bin`/`.idx` shard generation so shards can be passed straight to `train_local_single_a100.sh`
echo ""
echo "=========================================================================="
echo "[3/3] Writing Filtered Megatron .bin/.idx Shards -> ${OUT_DIR}/shards"
echo "=========================================================================="
mkdir -p "${OUT_DIR}/shards"
"${PREP_CMD[@]}" prepare \
  --input "${INPUT_TARGET}" \
  --output-prefix "${OUT_DIR}/shards/metagenome_8k" \
  --chunk-size 8192 --exact-chunk-tokens --min-chunk-size 1024 \
  --max-n-frac 0.05 \
  --ref-index "${REF_KIDX}" \
  --max-ref-containment "${MAX_REF_CONTAINMENT}" \
  --keep-shards \
  --stats-json "${OUT_DIR}/shards/metagenome_8k_stats.json" \
  --threads "${THREADS}"

echo ""
echo "=========================================================================="
echo "Benchmark & Shard Prep Complete!"
echo "  * Speed & Drop-Rate HTML : ${OUT_DIR}/bench_check_report.html"
echo "  * Speed & Drop-Rate MD   : ${OUT_DIR}/bench_check_report.md"
echo "  * Raw Grant/Plot CSVs    : ${OUT_DIR}/bench_check_csv/"
echo "  * Megatron Data Manifest : ${OUT_DIR}/shards/metagenome_8k_megatron_data_paths.txt"
echo ""
echo "Next — run the Single-A100 Megatron training test on these exact filtered shards:"
echo "  MEGATRON_DIR=/path/to/Megatron-LM \\"
echo "  DATA_PATH_FILE=${OUT_DIR}/shards/metagenome_8k_megatron_data_paths.txt \\"
echo "    bash train/train_local_single_a100.sh"
echo "=========================================================================="
