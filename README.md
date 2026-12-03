# Meta-Evo

Data preparation, reference-filtering, and pre-flight benchmarking toolkit for training a **3B Single-Nucleotide Metagenomic Foundation Model** with **NVIDIA Megatron-LM / Megatron-Core** (pure BF16 on A100, FSDP/DP, intra-node CP=4 RoPE context extension to 64k–128k bp).

Converts raw genome and metagenome FASTA files (`.fa`, `.fna`, `.fasta`, `.gz`, `.bgz`) directly into Megatron-Core's memory-mapped **`MMapIndexedDataset`** format (`.bin` + `.idx`) using `uint8` tokens (1 byte/bp), with optional on-the-fly **FracMinHash canonical k-mer set-containment filtering** against a pre-built reference index (`.kidx`).

## Repository Layout

```text
Meta-Evo/
├── rust/
│   ├── Cargo.toml                 # Zero-dependency Rust CLI (compiles offline on HPC)
│   └── src/
│       ├── main.rs                # build-ref, merge-ref, inspect-ref, prepare, inspect
│       └── check.rs               # Folder-inspected --check benchmarks, SVG charts & CSVs
├── python/
│   └── meta_evo_prep.py           # Pure Python + NumPy fallback (bit-for-bit identical output)
├── scripts/
│   ├── setup.sh                   # One-command build/install (Rust, optional NCBI datasets & NGC .sif) + tests
│   └── download_euk_viruses.py    # Direct NCBI eukaryotic-host virus .kidx exclusion builder
├── train/
│   ├── model_config.sh            # Shared 3.02B Megatron-Core BF16 & RoPE CP=4 config
│   ├── build_container_juwels.sh  # Pull NGC PyTorch -> Apptainer .sif + clone Megatron-LM
│   ├── preflight_check.sh         # Pre-launch config, batch math, .bin/.idx & GPU validator
│   ├── check_nccl_juwels.sbatch   # 2-node (8-GPU) JUWELS InfiniBand + Apptainer NCCL BF16 test
│   ├── train_juwels_booster.sbatch # JUWELS Booster Slurm script (256 nodes x 4 A100 40GB)
│   └── train_local_single_a100.sh # Local single-A100 end-to-end smoke test
└── tests/
    ├── test_parity.py             # Rust/Python bit-for-bit parity, edge cases & --check tests
    └── test_euk_virus_pipeline.py # End-to-end eukaryotic virus exclusion test
```

## Key Features

- **Evo 2 Style Tokenization (`uint8`, 1 byte/bp):**
  - **`ascii` (default):** Byte-level single-nucleotide tokens (`A=65, C=67, G=71, T=84, N=78`, `<EOD>=255`), matching Megatron-Core `NullTokenizer` (`eod == 255`) so `--eod-mask-loss --reset-position-ids --reset-attention-mask` cleanly isolate packed contigs. Pass `--no-uppercase` to preserve soft-masking.
  - **`compact`:** 8-token compact `uint8` vocabulary (`PAD=0, BOS=1, EOD=2, A=3, C=4, G=5, T=6, N=7`).
- **Dual Implementation (Bit-for-Bit Identical Output):**
  - **Rust CLI ([rust/src/main.rs](rust/src/main.rs)):** Zero external crates (compiles offline on air-gapped HPC nodes). Uses a compact **16-bit prefix-indexed sorted `Vec<u64>`** (`SortedKidx`, exact 8 bytes/hash + 512 KB offset table) shared via `Arc`.
  - **Python Fallback ([python/meta_evo_prep.py](python/meta_evo_prep.py)):** Runs directly inside the NGC PyTorch / Apptainer container with bounded-memory windowed k-mer extraction and read-only `np.memmap` `.kidx` sharing across workers.
- **HPC Scale & Data Safety:**
  - `--input-list` & symlink-safe directory traversal with deterministic **LPT file-size-balanced worker sharding**.
  - `--keep-shards` writes per-worker `.bin`/`.idx` shards directly (1× disk usage, zero merge copy) plus a Megatron `--data-path` manifest.
  - Strict FASTA header validation rejects accidental `.fastq` / non-FASTA inputs before they can corrupt `.bin`.
- **Pre-Flight Dataset Check (`--check`):**
  - Inspects your target folder's file-size histogram, `.gz` expansion ratio, and contig N50, runs an **end-to-end file/gzip/disk benchmark** (both without and with reference filtering), and outputs an offline **HTML dashboard (5 inline SVG charts)**, **Markdown report (Mermaid charts)**, **JSON**, and **6 raw CSV tables** ready for grant reports.

## Setup & Build

Run the unified setup script to build the zero-dependency Rust CLI, verify Python/NumPy, and run all tests:

```bash
bash scripts/setup.sh
```

Optional flags:
- `--install-datasets` — downloads the standalone NCBI `datasets` CLI into `./bin/datasets`
- `--setup-megatron /p/project/<YOUR_JSC_PROJECT>/meta-evo-env` — pulls the NGC PyTorch Apptainer `.sif` and clones pinned `Megatron-LM` (run on JUWELS login node)

*(Or skip Rust compilation and replace `./rust/target/release/meta-evo-prep` with `python3 python/meta_evo_prep.py` in all commands below.)*

## Quick Start

### 1. Build a Reference Exclusion Index (`.kidx`)

Build an eukaryotic-virus-only exclusion index directly from NCBI (filtered server-side to `Eukaryota` hosts — no bacteriophages downloaded) via [scripts/download_euk_viruses.py](scripts/download_euk_viruses.py):

```bash
# Default: direct NCBI Datasets query (taxon 10239 --host Eukaryota --refseq --complete-only)
python3 scripts/download_euk_viruses.py \
  --output-dir ref_db/eukaryotic_viruses \
  --k 31 --scaled 10 --threads 16

# Zero-dependency fallback (no NCBI datasets CLI needed):
python3 scripts/download_euk_viruses.py \
  --backend virushostdb-refseq \
  --output-dir ref_db/eukaryotic_viruses \
  --k 31 --scaled 10 --threads 16
```

You can also build and merge custom reference indices (e.g., holdout genomes + host + eukaryotic viruses):

```bash
./rust/target/release/meta-evo-prep build-ref \
  --input-list holdout_files.txt --output holdout.kidx --k 31 --scaled 10 --threads 32

./rust/target/release/meta-evo-prep merge-ref \
  --input ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx holdout.kidx \
  --output exclude_all.kidx

./rust/target/release/meta-evo-prep inspect-ref exclude_all.kidx
```

### 2. Run Pre-Flight Check & Grant-Figure Benchmark (`--check`)

Inspect your dataset folder and benchmark real end-to-end throughput **without and with** reference filtering before launching a full TB-scale job:

```bash
./rust/target/release/meta-evo-prep prepare \
  --input /path/to/metagenome_folder/ \
  --output-prefix out/metagenome \
  --ref-index exclude_all.kidx \
  --keep-shards \
  --threads 32 \
  --check --check-sample-mb 128
```

Generates:
- `out/metagenome_check_report.html` — self-contained HTML dashboard with 5 inline SVG charts
- `out/metagenome_check_report.md` — Markdown tables + Mermaid `xychart-beta` plots
- `out/metagenome_check_report.json` — full machine-readable metrics
- `out/metagenome_check_csv/` — 6 raw CSV tables (`throughput_summary.csv`, `runtime_projections.csv`, `thread_scaling.csv`, `sample_chunk_fate.csv`, `file_size_distribution.csv`, `dataset_inventory.csv`)

### 3. Chunk, Filter, and Binarize to Megatron `.bin`/`.idx`

```bash
./rust/target/release/meta-evo-prep prepare \
  --input-list metagenome_files.txt \
  --output-prefix out/metagenome \
  --chunk-size 8192 \
  --exact-chunk-tokens \
  --min-chunk-size 1024 \
  --max-n-frac 0.05 \
  --reverse-complement \
  --ref-index exclude_all.kidx \
  --max-ref-containment 0.05 \
  --keep-shards \
  --stats-json out/stats.json \
  --threads 32
```

Validate any output shard with:

```bash
./rust/target/release/meta-evo-prep inspect out/metagenome_shard0000
```

## Data Filtering & Quality Control Methodology

### 1. Reference Exclusion Set (What Is Filtered vs. Retained)

- **Excluded sequences (`eukaryotic_viruses.kidx`):** Complete viral reference genomes infecting **eukaryotic hosts** (`--host Eukaryota`), retrieved directly from **NCBI RefSeq** under Taxonomy ID `10239` (*Viruses*) with `--refseq --complete-only` via [scripts/download_euk_viruses.py](scripts/download_euk_viruses.py) (or cross-referenced via GenomeNet Virus-Host DB × NCBI RefSeq `viral.*.1.genomic.fna.gz`). Additional `.kidx` indices (such as human/host decontamination references or benchmark holdout sets) can be combined losslessly with `meta-evo-prep merge-ref`.
- **Retained microbial sequences:** Bacteriophages (*Bacteria*-infecting viruses), archaeal viruses (*Archaea*-infecting viruses), and cellular prokaryotic/metagenomic contigs are excluded from the filter index and preserved in the training shards.

### 2. Filtering Algorithm (Canonical $k$-mer FracMinHash Containment)

Each candidate window is screened on-the-fly in streaming memory before any bytes are written to `.bin`/`.idx`:

1. **Contig windowing & minimum length (`--chunk-size`, `--exact-chunk-tokens`, `--min-chunk-size`):**
   FASTA contigs are sliced into windows of $L$ bp (`8,191` bp + 1 `<EOD>` token = `8,192` tokens when `--exact-chunk-tokens` is set; configurable `--stride`, defaulting to non-overlapping windows). Contigs or trailing contig tails shorter than `--min-chunk-size` (`1,024` bp) are discarded (`dropped_short`).
2. **IUPAC normalization & ambiguous-base filter (`--max-n-frac`):**
   Standard bases (`A, C, G, T`) are mapped to uppercase ASCII `uint8` tokens (unless `--no-uppercase` is set), while degenerate IUPAC codes (`R, Y, S, W, K, M, ...`) are normalized to `N`. Any window whose fraction of `N` tokens exceeds `--max-n-frac` (`0.05`, i.e., $>5\%$) is discarded (`dropped_n`).
3. **Strand-invariant FracMinHash sketching (`--k`, `--scaled`):**
   Over contiguous `A/C/G/T` runs (`N` resets the rolling window), every $k$-mer ($k = 31$ by default, 2-bit packed into `u64`) is canonicalized across forward and reverse-complement strands as $c = \min(\text{fwd}, \text{rev})$ and hashed via deterministic `splitmix64`. A hash $h(c)$ is retained in the FracMinHash sketch $S$ iff:
   $$h(c) \le \left\lfloor \frac{2^{64} - 1}{\text{scaled}} \right\rfloor$$
   Using `scaled = 10` for the compact eukaryotic-virus DB samples $1/10$ of all canonical $31$-mers (~816 hashes per `8,192` bp chunk) while keeping the in-memory `SortedKidx` lookup structure (sorted `u64` array + 16-bit prefix offset table) to tens of megabytes.
4. **Set-containment decision (`--max-ref-containment`):**
   The unique sketch hashes $S(W)$ of window $W$ are queried against the reference index $S(R)$ to estimate k-mer containment:
   $$C(W, R) = \frac{|S(W) \cap S(R)|}{|S(W)|}$$
   If $C(W, R) \ge \tau$ (`--max-ref-containment`), the window (and its paired reverse complement when `--reverse-complement` is active) is discarded (`dropped_ref`). Because $C \approx \text{ANI}^k$ under uniform substitution, $k = 31$ with $\tau = 0.05$ rejects windows down to $\approx 90.8\%$ average nucleotide identity (or chimeric contigs sharing $\ge 5\%$ of their length with an excluded reference), while $\tau = 0.20$ corresponds to $\approx 94.9\%$ full-window identity.
5. **Document boundary isolation (`<EOD> = 255`):**
   Surviving windows are terminated with `0xFF` (`255`), matching Megatron-Core `NullTokenizer`'s `eod` ID so `--eod-mask-loss --reset-position-ids --reset-attention-mask` reset RoPE positions and block cross-contig attention during training.

### 3. Summary of Filtering & Preparation Parameters

| Stage | Flag | Default (CLI / Recommended) | Effect |
| :--- | :--- | :--- | :--- |
| **Reference DB** | `--host` (`download_euk_viruses.py`) | `Eukaryota` | Restricts NCBI RefSeq viral download (`TaxID 10239`, `--refseq --complete-only`) to eukaryotic-host viruses |
| **Reference Sketch** | `--k` | `31` | Canonical DNA $k$-mer length ($1 \le k \le 31$; strand-invariant) |
| **Reference Sketch** | `--scaled` | `10` (virus DB) / `100` (`build-ref`) | FracMinHash subsampling factor $s$ (retains $1/s$ of hash space) |
| **Windowing** | `--chunk-size` | `8192` | Target window length (in bp, or exact tokens with `--exact-chunk-tokens`) |
| **Windowing** | `--stride` | `chunk_size` (non-overlapping) | Sliding step size in bp along contigs |
| **Length QC** | `--min-chunk-size` | `1024` | Discards contigs and trailing fragments shorter than 1,024 bp |
| **Base QC** | `--max-n-frac` | `0.05` (`5%`) | Discards windows with $>5\%$ ambiguous/`N` bases |
| **Ref Filtering** | `--max-ref-containment` | `0.20` (CLI) / `0.05` (strict viral QC) | Discards windows with $C(W, R) \ge \tau$ containment in `.kidx` |
| **Augmentation** | `--reverse-complement` | `off` (optional flag) | Emits reverse-complement chunk immediately after each surviving forward chunk |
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
   bash scripts/setup.sh --install-datasets --setup-megatron /p/project/<YOUR_JSC_PROJECT>/meta-evo-env
   ```

2. **Run pre-flight checks BEFORE queuing 256 nodes** (validates batch/parallelism divisibility, all `.bin`/`.idx` shards, checkpoint space, and 2-node InfiniBand HDR200 NCCL bandwidth):
   ```bash
   NODES=256 GPUS_PER_NODE=4 STAGE=pretrain \
     CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/ngc_pytorch_25.02-py3.sif \
     MEGATRON_DIR=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/Megatron-LM \
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_PROJECT>/out/metagenome_megatron_data_paths.txt \
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k \
     bash train/preflight_check.sh

   # Quick 2-node (8-GPU, ~2 min) Apptainer + InfiniBand ib0 NCCL BF16 sanity test:
   sbatch --account=<YOUR_JSC_PROJECT> \
     --export=ALL,CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/ngc_pytorch_25.02-py3.sif \
     train/check_nccl_juwels.sbatch
   ```

3. **Submit Stage 1 pretraining (8k bp, pure BF16, `--requeue` + pre-walltime checkpointing):**
   ```bash
   sbatch --account=<YOUR_JSC_PROJECT> \
     --export=ALL,CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/ngc_pytorch_25.02-py3.sif,\
     MEGATRON_DIR=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/Megatron-LM,\
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_PROJECT>/out/metagenome_megatron_data_paths.txt,\
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k \
     train/train_juwels_booster.sbatch
   ```

4. **Submit Stage 2 context extension (64k or 128k bp, RoPE scaling + intra-node `CP=4` over NVLink):**
   ```bash
   sbatch --account=<YOUR_JSC_PROJECT> \
     --export=ALL,STAGE=extend64k,\
     LOAD_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k,\
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_64k,\
     CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/ngc_pytorch_25.02-py3.sif,\
     MEGATRON_DIR=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/Megatron-LM,\
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_PROJECT>/out/metagenome_64k_megatron_data_paths.txt \
     train/train_juwels_booster.sbatch
   ```
   *(Use `STAGE=extend128k` for 128k bp, `USE_FSDP=1` to switch from Distributed Optimizer to PyTorch FSDP2, and `--partition=largebooster` if required for 256 nodes on your JSC allocation.)*

### TensorBoard, Telemetry & Checkpoint Management

Both `train/train_juwels_booster.sbatch` and `train/train_local_single_a100.sh` automatically log **loss, validation perplexity, step timers, GPU memory, throughput (TFLOP/s/GPU), and parameter/gradient norms** to `${CHECKPOINT_DIR}/tensorboard` (with optional Weights & Biases support via `WANDB_PROJECT=...`, defaulting to `WANDB_MODE=offline` on internet-isolated JUWELS compute nodes), save distributed `torch_dist` checkpoints (`--async-save` enabled by default on JUWELS), and rotate ~40 GiB optimizer checkpoints at the end of each 24h Slurm leg (`CKPT_KEEP_LAST=3`, `CKPT_KEEP_EVERY=5000`).

- **Launch TensorBoard (locally or on a JUWELS login node via NGC Apptainer `.sif` + SSH tunnel):**
  ```bash
  CONTAINER_IMAGE=/p/project/<YOUR_JSC_PROJECT>/meta-evo-env/ngc_pytorch_25.02-py3.sif \
    bash scripts/launch_tensorboard.sh /p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k --port 6006
  ```
- **Sync offline compute-node WandB runs from a login node:**
  ```bash
  bash scripts/launch_tensorboard.sh --sync-wandb /p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k/wandb
  ```
- **Inspect, prune, repair, or archive checkpoints (`/p/scratch` -> `/p/project`), and parse Slurm logs:**
  ```bash
  # Inspect checkpoint integrity, active step, disk usage, and TensorBoard files
  python3 scripts/manage_checkpoints.py status /p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k

  # Preview or prune old rolling checkpoints while keeping last 3 + 5k-step milestones
  python3 scripts/manage_checkpoints.py prune /p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k \
    --keep-last 3 --keep-every 5000 --remove-incomplete --dry-run

  # Repair after an unclean node crash (removes partial iter_* dirs & fixes latest pointer)
  python3 scripts/manage_checkpoints.py repair /p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k

  # Archive milestone checkpoints + TensorBoard logs from /p/scratch (90-day purge) to /p/project
  python3 scripts/manage_checkpoints.py archive /p/scratch/<YOUR_JSC_PROJECT>/ckpts/meta_evo_3b_8k \
    --dest /p/project/<YOUR_JSC_PROJECT>/archive/meta_evo_3b_8k --milestones-only --every 5000 --latest

  # Stitch multi-requeue Slurm logs into CSV + Markdown summary (loss, PPL, Gbp trained, A100 MFU%)
  python3 scripts/manage_checkpoints.py parse-logs logs \
    --csv training_metrics.csv --summary-md training_summary.md
  ```
  *(Set `CKPT_ARCHIVE_DIR=/p/project/<YOUR_JSC_PROJECT>/archive/meta_evo_3b_8k` when submitting `train/train_juwels_booster.sbatch` to archive milestones automatically after each 24h Slurm slot.)*

## Tests

```bash
python3 tests/test_parity.py
python3 tests/test_euk_virus_pipeline.py
python3 tests/test_checkpoints_and_monitoring.py
```
