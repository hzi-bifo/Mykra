# Mykra (Mykra-3B)

Data preparation, reference k-mer filtering, benchmarking, training, and inference stack for **Mykra-3B**, a **3B Single-Nucleotide Metagenomic Foundation Model** trained with **NVIDIA Megatron-LM / Megatron-Core** (pure BF16 on A100, Distributed Optimizer / FSDP2, intra-node `CP=4` RoPE context extension to 64k–128k bp).

> **Local GPU cluster handoff guides:**
> - **Only a Tesla T4 (16 GB) free right now?** Follow **[docs/HANDOFF_TESLA_T4.md](docs/HANDOFF_TESLA_T4.md)** (automatic FP16 + `125m`/`350m` full-stack verification).
> - **Testing on an NVIDIA A100?** Follow **[docs/HANDOFF_SINGLE_A100.md](docs/HANDOFF_SINGLE_A100.md)** (BF16 + `350m`/`1b`/`3b` throughput & VRAM verification).

Converts raw genome and metagenome FASTA files (`.fa`, `.fna`, `.fasta`, `.gz`, `.bgz`) directly into Megatron-Core's memory-mapped **`MMapIndexedDataset`** format (`.bin` + `.idx`) using `uint8` tokens (1 byte/bp), with optional on-the-fly **FracMinHash canonical $k$-mer set-containment filtering** against BOTH a pre-built reference exclusion index (`.kidx`) and a live **lock-free cache-blocked Bloom filter (`--skip-similar-sequences`)** for streaming near-duplicate contig dereplication.

## Repository Layout

```text
Mykra/
├── environment.yml                # Conda-forge spec (Python 3.11, Rust, NCBI datasets, TensorBoard)
├── docs/
│   ├── HANDOFF_TESLA_T4.md        # Pre-cluster full-stack verification guide for a single 16 GB Tesla T4
│   ├── HANDOFF_SINGLE_A100.md     # Team handoff guide for local single-A100 cluster & speed benchmarks
│   ├── HOLDOUT_BENCHMARK.md       # 36-genome stratified holdout benchmark, exclude_all.kidx & live val loss
│   ├── FIRST_WEEK_TRY_OUT.md      # Week-1 Mykra-350M ablations (N-gap split, SPIRE taxonomy tokens, Bloom sweep)
│   ├── DATA_FILTERING.md          # Step-by-step filtering specification, equations & Methods text
│   ├── SEQUENCE_DEREPLICATION.md  # Visual guide to --skip-similar-sequences (SVG pipeline & ANI curves)
│   ├── ROADMAP.md                 # End-to-end operational roadmap (Phases 1-7, Go/No-Go gates & budgets)
│   └── JSC_PROPOSAL_TECH.md       # Technical JUWELS Booster proposal (Mykra-3B, Configurations A & B)
├── eval/
│   └── eval_mykra.py           # Perplexity, zero-shot CDS log-likelihood, embeddings & generation
├── rust/
│   ├── Cargo.toml                 # Zero-dependency Rust CLI (compiles offline on HPC)
│   └── src/
│       ├── main.rs                # build-ref, merge-ref, inspect-ref, prepare, inspect
│       └── check.rs               # Folder-inspected --check benchmarks, SVG charts & CSVs
├── python/
│   └── mykra_prep.py           # Pure Python + NumPy fallback (bit-for-bit identical output)
├── scripts/
│   ├── setup.sh                   # Build Rust + run verification tests (optional --install-datasets / --setup-megatron)
│   ├── setup_conda_local.sh       # One-command Conda/Mamba installer (Rust + PyTorch cu124 + Megatron-LM + virus DB)
│   ├── download_euk_viruses.py    # Direct NCBI eukaryotic-host virus .kidx exclusion builder
│   ├── build_holdout_set.py       # 36-genome stratified holdout builder (exclude_all.kidx + val/test shards)
│   ├── benchmark_prep_local.sh    # End-to-end local tokenization + euk-virus filtering speed benchmark
│   ├── prep_juwels.sbatch         # JUWELS CPU Slurm script (--check + 8k / 64k / 128k long-contig shards)
│   ├── build_data_blend.py        # Multi-biome weighted Megatron --data-path manifest builder
│   ├── manage_checkpoints.py      # Checkpoint verifier, pruner, crash repair, archiver & Slurm log parser
│   ├── export_checkpoint.py       # Megatron torch_dist -> ~6 GiB HuggingFace LlamaForCausalLM BF16 exporter
│   ├── tb_eval_sidecar.py         # Zero-overhead TensorBoard sidecar (per-biome bpb, CDS AUROC, viral gap, MFU)
│   └── launch_tensorboard.sh      # TensorBoard launcher (--with-eval sidecar) + SSH tunnel + offline WandB sync
├── train/
│   ├── model_config.sh            # Shared 3.02B Megatron-Core BF16 & RoPE CP=4 config
│   ├── build_container_juwels.sh  # Pull NGC PyTorch -> Apptainer .sif + clone Megatron-LM
│   ├── preflight_check.sh         # Pre-launch config, batch math, .bin/.idx, ckpt & GPU validator
│   ├── check_nccl_juwels.sbatch   # 2-node (8-GPU) JUWELS InfiniBand + Apptainer NCCL BF16 test
│   ├── train_juwels_booster.sbatch # JUWELS Booster Slurm script (256 nodes x 4 A100 40GB)
│   └── train_local_single_a100.sh # Local single-A100 end-to-end smoke test
└── tests/
    ├── test_parity.py                     # Rust/Python bit-for-bit parity, edge cases & --check tests
    ├── test_euk_virus_pipeline.py         # End-to-end eukaryotic virus exclusion test
    ├── test_checkpoints_and_monitoring.py # Checkpoint pruning/repair/archive & telemetry tests
    └── test_eval_and_export.py            # Checkpoint export, data blend, 64k prep & inference tests
```

## Key Features

- **Evo 2 Style Tokenization (`uint8`, 1 byte/bp):**
  - **`ascii` (default):** Byte-level single-nucleotide tokens (`A=65, C=67, G=71, T=84, N=78`, `<EOD>=255`), matching Megatron-Core `NullTokenizer` (`eod == 255`) so `--eod-mask-loss --reset-position-ids --reset-attention-mask` cleanly isolate packed contigs. Pass `--no-uppercase` to preserve soft-masking.
  - **`compact`:** 8-token compact `uint8` vocabulary (`PAD=0, BOS=1, EOD=2, A=3, C=4, G=5, T=6, N=7`).
- **Dual Implementation (Bit-for-Bit Identical Output):**
  - **Rust CLI ([rust/src/main.rs](rust/src/main.rs)):** Zero external crates (compiles offline on air-gapped HPC nodes). Uses `SortedKidx` (L3-cache blocked Bloom pre-filter + scale-normalized 65,536-bucket sorted `Vec<u64>`) for reference exclusion and `AtomicBloomFilter` (`8 × AtomicU64` cache-line blocked Bloom filter with `.bf` snapshot save/load) for lock-free multi-threaded sequence dereplication.
  - **Python Fallback ([python/mykra_prep.py](python/mykra_prep.py)):** Runs directly inside the NGC PyTorch / Apptainer container with bounded-memory windowed k-mer extraction, read-only `np.memmap` `.kidx` sharing, and `SharedMemory` `BlockedBloomFilter` across workers.
- **HPC Scale & Data Safety:**
  - `--input-list` & symlink-safe directory traversal with deterministic **LPT file-size-balanced worker sharding**.
  - `--keep-shards` writes per-worker `.bin`/`.idx` shards directly (1× disk usage, zero merge copy) plus a Megatron `--data-path` manifest.
  - Strict FASTA header validation rejects accidental `.fastq` / non-FASTA inputs before they can corrupt `.bin`.
- **Pre-Flight Dataset Check (`--check`):**
  - Inspects your target folder's file-size histogram, `.gz` expansion ratio, and contig N50, runs an **end-to-end file/gzip/disk benchmark** (both without and with reference filtering), and outputs an offline **HTML dashboard (5 inline SVG charts)**, **Markdown report (Mermaid charts)**, **JSON**, and **6 raw CSV tables** ready for grant reports.

## Setup & Build

### A. One-Command Local Conda / Mamba Setup (Single-A100 Server, No Root/Apptainer Needed)

Creates `./env/conda_mykra` (`environment.yml` + PyTorch CUDA 12.4 wheel), clones pinned `Megatron-LM`, builds the Rust CLI, runs all tests, optionally builds `eukaryotic_viruses.kidx`, and writes `env/activate_mykra.sh`:

```bash
bash scripts/setup_conda_local.sh --download-virus-db
source env/activate_mykra.sh
```
*(Pass `--bootstrap-micromamba` if neither `conda` nor `mamba` is installed on the host.)*

### B. HPC / Apptainer Setup (JUWELS Booster Login Node)

Run the lightweight setup script to build the zero-dependency Rust CLI, verify Python/NumPy, and run all tests:

```bash
bash scripts/setup.sh
```

Optional flags:
- `--install-datasets` — downloads the standalone NCBI `datasets` CLI into `./bin/datasets`
- `--setup-megatron /p/project/<YOUR_JSC_PROJECT>/mykra-env` — pulls the NGC PyTorch Apptainer `.sif` and clones pinned `Megatron-LM` (run on JUWELS login node)

*(Or skip Rust compilation and replace `./rust/target/release/mykra-prep` with `python3 python/mykra_prep.py` in all commands below.)*

## Quick Start

### 1. Build a Reference Exclusion Index (`.kidx`)

Build an eukaryotic-virus-only exclusion index via [scripts/download_euk_viruses.py](scripts/download_euk_viruses.py) (uses pure Python HTTPS to cross-reference full `Eukaryota` host lineages from GenomeNet Virus-Host DB against official NCBI RefSeq viral genomes — **10,417** eukaryotic viral genomes retained, **30,100** bacteriophages/archaeal viruses excluded, zero external CLI dependencies):

```bash
python3 scripts/download_euk_viruses.py \
  --output-dir ref_db/eukaryotic_viruses \
  --k 31 --scaled 10 --threads 16
```

You can also build and merge custom reference indices (e.g., holdout genomes + host + eukaryotic viruses):

```bash
./rust/target/release/mykra-prep build-ref \
  --input-list holdout_files.txt --output holdout.kidx --k 31 --scaled 10 --threads 32

./rust/target/release/mykra-prep merge-ref \
  --input ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx holdout.kidx \
  --output exclude_all.kidx

./rust/target/release/mykra-prep inspect-ref exclude_all.kidx
```

### 2. Run Pre-Flight Check & Grant-Figure Benchmark (`--check`)

Inspect your dataset folder and benchmark real end-to-end throughput **without and with** reference exclusion + live Bloom sequence dereplication before launching a full TB-scale job:

```bash
./rust/target/release/mykra-prep prepare \
  --input /path/to/metagenome_folder/ \
  --output-prefix out/metagenome \
  --ref-index exclude_all.kidx \
  --skip-similar-sequences \
  --keep-shards \
  --threads 32 \
  --check --check-sample-mb 128
```

Generates:
- `out/metagenome_check_report.html` — self-contained HTML dashboard with 5 inline SVG charts
- `out/metagenome_check_report.md` — Markdown tables + Mermaid `xychart-beta` plots
- `out/metagenome_check_report.json` — full machine-readable metrics
- `out/metagenome_check_csv/` — 6 raw CSV tables (`throughput_summary.csv`, `runtime_projections.csv`, `thread_scaling.csv`, `sample_chunk_fate.csv`, `file_size_distribution.csv`, `dataset_inventory.csv`)

### 3. Chunk, Filter, Dereplicate, and Binarize to Megatron `.bin`/`.idx`

```bash
./rust/target/release/mykra-prep prepare \
  --input-list metagenome_files.txt \
  --output-prefix out/metagenome \
  --chunk-size 8192 \
  --exact-chunk-tokens \
  --min-chunk-size 1024 \
  --max-n-frac 0.05 \
  --ref-index exclude_all.kidx \
  --max-ref-containment 0.05 \
  --skip-similar-sequences \
  --similarity-threshold 0.80 \
  --dedup-bloom-mb 2048 \
  --save-dedup-bloom out/dedup_state.bf \
  --keep-shards \
  --stats-json out/stats.json \
  --threads 32
```

Validate any output shard with:

```bash
./rust/target/release/mykra-prep inspect out/metagenome_shard0000
```

## Data Filtering & Quality Control Methodology

*(Full standalone specifications: [docs/DATA_FILTERING.md](docs/DATA_FILTERING.md) for reference exclusion and [docs/SEQUENCE_DEREPLICATION.md](docs/SEQUENCE_DEREPLICATION.md) with visual diagrams for `--skip-similar-sequences` streaming dereplication.)*

### 1. What Dataset Is Filtered Out (and What Is Kept)

- **Excluded Reference Set (`eukaryotic_viruses.kidx`):**
  - Built by [scripts/download_euk_viruses.py](scripts/download_euk_viruses.py) directly from **NCBI RefSeq** by querying NCBI Taxonomy ID `10239` (*Viruses*) restricted server-side to **complete genomes infecting eukaryotic hosts** (`datasets download virus genome taxon 10239 --host Eukaryota --refseq --complete-only`, or via the GenomeNet Virus-Host DB × NCBI RefSeq `viral.*.1.genomic.fna.gz` fallback).
  - Covers ~10,000–12,000 complete reference genomes (~200–350 Mbp raw sequence).
  - Multiple `.kidx` indices (for example, `eukaryotic_viruses.kidx` + human/host decontamination `GRCh38` + benchmark holdout genomes) can be combined losslessly via `mykra-prep merge-ref`.
- **Retained Metagenomic Diversity:**
  - **Bacteriophages** (*Bacteria*-infecting viruses), **archaeal viruses** (*Archaea*-infecting viruses), and **prokaryotic / environmental metagenomic contigs** are *not* included in the exclusion index and remain intact in the training shards.

### 2. How the Filtering Pipeline Works (Step-by-Step)

Implemented bit-for-bit identically in [rust/src/main.rs](rust/src/main.rs) and [python/mykra_prep.py](python/mykra_prep.py), every FASTA record is streamed and screened **per chunk** before anything is written to Megatron `.bin`/`.idx`:

1. **FASTA Validation & Contig Windowing (`--chunk-size`, `--exact-chunk-tokens`, `--stride`, `--min-chunk-size`):**
   - Verifies valid FASTA `>` headers (rejecting accidental `.fastq` files).
   - Slices contigs into windows of $L$ bp (`8,191` bp + 1 `<EOD>` token = `8,192` tokens when `--exact-chunk-tokens` is set; non-overlapping by default, or sliding with `--stride`).
   - Discards any contig or trailing fragment shorter than `--min-chunk-size` (`1,024` bp).

2. **IUPAC Normalization & Ambiguous-Base Filter (`--max-n-frac`):**
   - Maps standard bases (`A, C, G, T`) to uppercase `uint8` ASCII tokens (`65, 67, 71, 84`) and normalizes degenerate IUPAC ambiguity codes (`R, Y, S, W, K, M, B, D, H, V, ...`) to `N` (`78`).
   - Discards any window where the fraction of `N` bases exceeds `--max-n-frac` (`0.05`, i.e., $>5\%$ `N`).

3. **Strand-Invariant Canonical $k$-mer FracMinHash Sketching (`--k`, `--scaled`):**
   - Slides across contiguous `A/C/G/T` runs (`N` resets the rolling window) using 2-bit base packing (`A=0, C=1, G=2, T=3`).
   - For every $k$-mer ($k = 31$), computes both the forward 62-bit integer and reverse-complement integer in $O(1)$ bit shifts, taking the strand-invariant **canonical $k$-mer** $c = \min(\text{fwd}, \text{rev})$ so forward and reverse-complement strands produce identical sketches.
   - Applies a deterministic 64-bit `splitmix64` hash $h(c)$ and retains the $k$-mer in the **FracMinHash** sketch $S$ iff:

$$h(c) \le \left\lfloor \frac{2^{64} - 1}{s} \right\rfloor$$

   - Here $s$ is `--scaled`. With $k = 31$ and $s = 10$ (default for the eukaryotic virus index), $1/10$ of all canonical $31$-mers are sampled (~816 hashes per `8,192` bp chunk), and the entire reference index fits in tens of megabytes in RAM (`SortedKidx`: sorted `u64` array + 16-bit prefix lookup table for ~2–4 cache-line binary-search probes per query).

4. **Set-Containment Exclusion Decision (`--max-ref-containment`):**
   - Deduplicates the chunk's sampled hashes $S(W)$ and queries them against the reference index $S(R)$ to compute **FracMinHash set containment**:

$$C(W, R) = \frac{|S(W) \cap S(R)|}{|S(W)|}$$

   - If $C(W, R) \ge \tau$ (`--max-ref-containment`), the chunk (and its reverse complement, if `--reverse-complement` is enabled) is discarded before writing.
   - **Sequence identity sensitivity:** Under uniform substitution, $C \approx \text{ANI}^k$. At $k = 31$:
     - $\tau = 0.05$ (`5%` shared sketch $31$-mers, recommended for strict viral exclusion) catches related sequences down to $\text{ANI} \approx 0.05^{1/31} \approx 90.8\%$ identity across the window, or chimeric contigs where $\ge 5\%$ of the `8,192` bp chunk matches an excluded genome.
     - $\tau = 0.20$ (`20%`, general CLI default) corresponds to $\approx 94.9\%$ full-window nucleotide identity.

5. **Online Streaming Near-Duplicate Dereplication (`--skip-similar-sequences`):**
   - Reuses a sparse prefix slice ($s_{\text{dedup}} = 250$, zero extra sequence pass) of the chunk's already-extracted canonical $31$-mer hashes and queries them against a shared **lock-free 64-byte cache-blocked Bloom filter** (`AtomicBloomFilter`).
   - If the fraction of seen hashes meets `--similarity-threshold` (`0.80` default $\approx 99.3\%$ ANI at $k = 31$), the redundant clonal/near-identical chunk is skipped (`dropped_similar`); otherwise its hashes are inserted atomically into the Bloom filter so novel chunks pass through while subsequent duplicates are suppressed.
   - Supports multi-wave priority dereplication across sequential Slurm jobs via `--save-dedup-bloom` and `--load-dedup-bloom` (see visual guide in [docs/SEQUENCE_DEREPLICATION.md](docs/SEQUENCE_DEREPLICATION.md)).

6. **Tokenization & Contig Boundary Isolation (`<EOD> = 255`):**
   - Surviving chunks are written as raw `uint8` bytes (1 byte/bp) terminated by `<EOD> = 255` (`0xFF`), aligned with Megatron-Core's `NullTokenizer` (`--eod-mask-loss --reset-position-ids --reset-attention-mask`) so packed contigs never attend across boundaries.

### 3. Parameter Reference Table

| Stage | Parameter | Default / Recommended | Role |
| :--- | :--- | :--- | :--- |
| **Ref Download** | `--host` | `Eukaryota` | Server-side NCBI Datasets filter (`TaxID 10239`, `--refseq --complete-only`) |
| **Sketching** | `--k` | `31` | Canonical DNA $k$-mer length ($1 \le k \le 31$, strand-invariant) |
| **Sketching** | `--scaled` ($s$) | `10` (viral DB) / `100` (general) | FracMinHash subsampling factor (retains $1/s$ of hash space) |
| **Windowing** | `--chunk-size` | `8192` (`+ --exact-chunk-tokens`) | Emits `8,191` bp + 1 `<EOD>` = `8,192` tokens per chunk |
| **Windowing** | `--stride` | `chunk_size` (non-overlapping) | Step size along contigs in bp |
| **Length QC** | `--min-chunk-size` | `1,024` bp | Drops short contigs and short trailing contig ends |
| **Quality QC** | `--max-n-frac` | `0.05` (`5%`) | Drops chunks with $>5\%$ ambiguous / non-`ACGT` bases |
| **Ref Filter** | `--max-ref-containment` ($\tau$) | `0.05` (strict) / `0.20` (default) | Drops chunks with FracMinHash containment $C(W, R) \ge \tau$ |
| **Dereplication** | `--skip-similar-sequences` | Optional (`--similarity-threshold 0.80`) | Streaming Bloom contig dereplication ($\approx 99.3\%$ ANI cutoff at $k=31$, `--dedup-scaled 250`) |
| **Bloom Memory** | `--dedup-bloom-mb` | `2048` (`32768` for 90+ Tbp HPC) | Fixed RAM budget for the shared cache-blocked Bloom filter (`.bf` save/load supported) |
| **Augmentation** | `--reverse-complement` | Optional | Appends reverse-complement chunk for each surviving chunk |
| **Tokenization** | `--vocab` | `ascii` (`uint8`, `EOD=255`) | Byte-level single-nucleotide encoding (`A,C,G,T,N` + `0xFF` `<EOD>`) |

### 4. Training with NVIDIA Megatron-LM / Megatron-Core

#### A. Local Single-A100 Smoke Test

Test the exact Megatron-Core config and `.bin`/`.idx` dataloader locally on a single A100 server (automatically generates a 16 Mbp synthetic dataset if `DATA_PATH` is omitted; auto-selects `350m` on A100 40 GB or full `3b` on A100 80 GB):

```bash
MEGATRON_DIR=/path/to/Megatron-LM bash train/train_local_single_a100.sh
```

#### B. JUWELS Booster (256 Nodes × 4 NVIDIA A100 40 GB = 1,024 GPUs)

1. **Build Apptainer container & clone Megatron-LM on the JUWELS login node:**
   ```bash
   bash scripts/setup.sh --install-datasets --setup-megatron /p/project/<YOUR_JSC_PROJECT>/mykra-env
   ```

2. **Run pre-flight checks BEFORE queuing 256 nodes** (validates batch/parallelism divisibility, all `.bin`/`.idx` shards, checkpoint space, and 2-node InfiniBand HDR200 NCCL bandwidth):
   ```bash
   NODES=256 GPUS_PER_NODE=4 STAGE=pretrain \
     CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/mykra-env/ngc_pytorch_25.02-py3.sif \
     MEGATRON_DIR=/p/project/<YOUR_JSC_PROJECT>/mykra-env/Megatron-LM \
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_PROJECT>/out/metagenome_megatron_data_paths.txt \
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k \
     bash train/preflight_check.sh

   # Quick 2-node (8-GPU, ~2 min) Apptainer + InfiniBand ib0 NCCL BF16 sanity test:
   sbatch --account=<YOUR_JSC_PROJECT> \
     --export=ALL,CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/mykra-env/ngc_pytorch_25.02-py3.sif \
     train/check_nccl_juwels.sbatch
   ```

3. **Submit Stage 1 pretraining (8k bp, pure BF16, `--requeue` + pre-walltime checkpointing):**
   ```bash
   sbatch --account=<YOUR_JSC_PROJECT> \
     --export=ALL,CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/mykra-env/ngc_pytorch_25.02-py3.sif,\
     MEGATRON_DIR=/p/project/<YOUR_JSC_PROJECT>/mykra-env/Megatron-LM,\
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_PROJECT>/out/metagenome_megatron_data_paths.txt,\
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k \
     train/train_juwels_booster.sbatch
   ```

4. **Submit Stage 2 context extension (64k or 128k bp, RoPE scaling + intra-node `CP=4` over NVLink):**
   ```bash
   sbatch --account=<YOUR_JSC_PROJECT> \
     --export=ALL,STAGE=extend64k,\
     LOAD_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k,\
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_64k,\
     CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/mykra-env/ngc_pytorch_25.02-py3.sif,\
     MEGATRON_DIR=/p/project/<YOUR_JSC_PROJECT>/mykra-env/Megatron-LM,\
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_PROJECT>/out/metagenome_64k_megatron_data_paths.txt \
     train/train_juwels_booster.sbatch
   ```
   *(Use `STAGE=extend128k` for 128k bp, `USE_FSDP=1` to switch from Distributed Optimizer to PyTorch FSDP2, and `--partition=largebooster` if required for 256 nodes on your JSC allocation.)*

### TensorBoard, Telemetry & Checkpoint Management

Both `train/train_juwels_booster.sbatch` and `train/train_local_single_a100.sh` automatically log **loss, validation perplexity, step timers, GPU memory, throughput (TFLOP/s/GPU), and parameter/gradient norms** to `${CHECKPOINT_DIR}/tensorboard` (with optional Weights & Biases support via `WANDB_PROJECT=...`, defaulting to `WANDB_MODE=offline` on internet-isolated JUWELS compute nodes), save distributed `torch_dist` checkpoints (`--async-save` enabled by default on JUWELS), and rotate ~40 GiB optimizer checkpoints at the end of each 24h Slurm leg (`CKPT_KEEP_LAST=3`, `CKPT_KEEP_EVERY=5000`).

- **Launch TensorBoard + Zero-Overhead Automated Evaluation Sidecar (`--with-eval`):**
  Adds out-of-band checkpoint evaluations (`mykra_biomes_bpb/*` across all 6 holdout strata, `mykra_biology/zero_shot_cds_auroc`, `mykra_filter/euk_virus_vs_prok_ppl_ratio`, `mykra_health/mfu_pct`, and `DECISION_DASHBOARD.md` in TensorBoard's Text tab) with **0% stall on training GPUs**:
  ```bash
  CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/mykra-env/ngc_pytorch_25.02-py3.sif \
    bash scripts/launch_tensorboard.sh /p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k --with-eval --port 6006
  ```
- **Sync offline compute-node WandB runs from a login node:**
  ```bash
  bash scripts/launch_tensorboard.sh --sync-wandb /p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k/wandb
  ```
- **Inspect, prune, repair, or archive checkpoints (`/p/scratch` -> `/p/project`), and parse Slurm logs:**
  ```bash
  # Inspect checkpoint integrity, active step, disk usage, and TensorBoard files
  python3 scripts/manage_checkpoints.py status /p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k

  # Preview or prune old rolling checkpoints while keeping last 3 + 5k-step milestones
  python3 scripts/manage_checkpoints.py prune /p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k \
    --keep-last 3 --keep-every 5000 --remove-incomplete --dry-run

  # Repair after an unclean node crash (removes partial iter_* dirs & fixes latest pointer)
  python3 scripts/manage_checkpoints.py repair /p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k

  # Archive milestone checkpoints + TensorBoard logs from /p/scratch (90-day purge) to /p/project
  python3 scripts/manage_checkpoints.py archive /p/scratch/<YOUR_JSC_PROJECT>/ckpts/mykra_3b_8k \
    --dest /p/project/<YOUR_JSC_PROJECT>/archive/mykra_3b_8k --milestones-only --every 5000 --latest

  # Stitch multi-requeue Slurm logs into CSV + Markdown summary (loss, PPL, Gbp trained, A100 MFU%)
  python3 scripts/manage_checkpoints.py parse-logs logs \
    --csv training_metrics.csv --summary-md training_summary.md
  ```
  *(Set `CKPT_ARCHIVE_DIR=/p/project/<YOUR_JSC_PROJECT>/archive/mykra_3b_8k` when submitting `train/train_juwels_booster.sbatch` to archive milestones automatically after each 24h Slurm slot.)*

### Checkpoint Export & Inference / Scoring CLI

*(Step-by-step operational execution roadmap from local A100 smoke tests to JUWELS Booster training and export: [docs/ROADMAP.md](docs/ROADMAP.md).)*

- **Export a ~40 GiB Megatron `torch_dist` checkpoint to a ~6 GiB HuggingFace `LlamaForCausalLM` BF16 SafeTensors directory:**
  ```bash
  python3 scripts/export_checkpoint.py \
    --checkpoint /p/project/<YOUR_JSC_PROJECT>/archive/mykra_3b_128k \
    --output-dir /p/project/<YOUR_JSC_PROJECT>/release/Mykra-3B-128k \
    --model-size 3b --seq-length 131072 --rotary-base 10000000
  ```
- **Run perplexity scoring, zero-shot CDS log-likelihood scoring, embedding extraction, and sequence generation:**
  ```bash
  # Per-panel cross-entropy, bits-per-base (BPB), and perplexity scoring
  python3 eval/eval_mykra.py perplexity \
    --model-dir /p/project/<YOUR_JSC_PROJECT>/release/Mykra-3B-128k \
    --panel bacteria=eval_panels/bacteria.fna.gz \
    --panel phages=eval_panels/phages.fna.gz \
    --output-dir eval_results/perplexity

  # Zero-shot synonymous vs premature stop-codon log-likelihood scoring (Genetic Code 11)
  python3 eval/eval_mykra.py zero-shot-cds \
    --model-dir /p/project/<YOUR_JSC_PROJECT>/release/Mykra-3B-128k \
    --cds-fasta eval_panels/prokaryotic_cds.fna \
    --output-dir eval_results/cds

  # Extract sequence embeddings (.npz) or generate DNA continuations
  python3 eval/eval_mykra.py embed --model-dir .../Mykra-3B-128k --fasta contigs.fna --output emb.npz
  python3 eval/eval_mykra.py generate --model-dir .../Mykra-3B-128k --prompt "ATGAAAGCG" --max-new-tokens 256
  ```

## Tests

```bash
python3 tests/test_parity.py
python3 tests/test_euk_virus_pipeline.py
python3 tests/test_checkpoints_and_monitoring.py
python3 tests/test_eval_and_export.py
```
