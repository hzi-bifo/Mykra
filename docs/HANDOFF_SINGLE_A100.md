# Team Handoff Guide — Local Single-A100 Cluster Verification & Speed Benchmark

This step-by-step handoff checklist is for verifying **Mykra-3B** end-to-end on our **local single-A100 cluster** before launching on JUWELS Booster:
1. Building the tools and **downloading the NCBI eukaryotic-virus exclusion database** (`eukaryotic_viruses.kidx`),
2. **Benchmarking binary tokenization (`uint8`) + FracMinHash reference filtering + live Bloom sequence dereplication (`--skip-similar-sequences`)** on `.fna` / `.fna.gz` files,
3. Running **NVIDIA Megatron-Core training on 1× NVIDIA A100** (both fast `350m` smoke test and full `3b` memory/throughput verification) + live **TensorBoard**, and
4. Exporting a **~6 GiB BF16 `LlamaForCausalLM` checkpoint** and verifying single-GPU inference (`safetensors` load, log-likelihood scoring, embeddings, and generation).

---

## Important Note Before Starting (Login Node vs. Compute Node)

> [!IMPORTANT]
> **Run Steps 1 and 2 on a login / head node with internet access** if your cluster's A100 compute nodes are firewalled offline:
> - **Step 1** optionally downloads the standalone NCBI `datasets` CLI (`./bin/datasets`) and/or pulls the NVIDIA NGC PyTorch Apptainer image + clones `NVIDIA/Megatron-LM`.
> - **Step 2** downloads all complete **eukaryotic-infecting viral reference genomes** (~10k–12k genomes, ~165 Mbp) from **NCBI RefSeq** to build `ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx`. Once `.kidx` (~111 MiB, ~14.6M unique hashes, built in ~1.6 s) is on disk, all preprocessing and GPU training runs **100% offline**.

---

## Step 1: One-Command Installation (Conda *or* Apptainer)

Clone the repository first:

```bash
git clone https://github.com/hzi-bifo/Mykra.git
cd Mykra
```

Choose **Option A (Conda/Mamba — easiest on local servers without Apptainer)** or **Option B (NGC Apptainer `.sif` — identical to JUWELS Booster)**:

### Option A: One-Command Conda / Mamba Setup (No Root / No Container Needed)

Installs Rust (`cargo`), NCBI `datasets`, PyTorch (CUDA 12.4 BF16), TensorBoard, WandB, clones `Megatron-LM` (`core_r0.11.0`), compiles the Rust binary, runs all self-tests, downloads `eukaryotic_viruses.kidx`, and writes `env/activate_mykra.sh`:

```bash
# Add --bootstrap-micromamba if neither conda nor mamba is installed on the machine yet!
bash scripts/setup_conda_local.sh --download-virus-db

# Activate in your current shell (and in any future session / Slurm job):
source env/activate_mykra.sh
```
*(With Option A, Step 2 is already done automatically and you can omit `CONTAINER_IMAGE=...` in Step 4!)*

### Option B: Apptainer `.sif` Container Setup (Identical to JUWELS Booster)

```bash
# Build Rust binary (install rustup first if cargo is missing) + install ./bin/datasets:
bash scripts/setup.sh --install-datasets

# Pull official NGC PyTorch Apptainer .sif + clone pinned Megatron-LM into ./env:
bash train/build_container_juwels.sh "$PWD/env"
```

---

## Step 2: Download Eukaryotic-Virus DB & Build Exclusion Index (`.kidx`) (~2–4 min)

We must exclude **only eukaryotic-infecting viruses** while keeping **bacteria, archaea, and bacteriophages**. Run this once on an internet-connected node (uses pure Python HTTPS — no `datasets` CLI needed):

```bash
# Default backend (`virushostdb-refseq`): resolves full NCBI `Eukaryota` host lineages
# via GenomeNet Virus-Host DB (15,366 eukaryotic viral accessions; 30,100 phages excluded)
# and extracts 10,417 complete viral genomes (~165 Mbp) from NCBI RefSeq:
python3 scripts/download_euk_viruses.py \
  --output-dir ref_db/eukaryotic_viruses \
  --k 31 --scaled 10 --threads 16
```

*(Note: NCBI `datasets` v18's `--host` filter does not perform taxonomic subtree rollup on domain `Eukaryota` / taxid `2759` and returns 0 genomes; `virushostdb-refseq` is therefore the default backend and requires zero external CLI binaries.)*

Verify the built index and provenance manifest:

```bash
./rust/target/release/mykra-prep inspect-ref ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx
cat ref_db/eukaryotic_viruses/download_manifest.json
```

*(Optional — Build the 36-genome stratified zero-leakage holdout benchmark + merged `exclude_all.kidx` [docs/HOLDOUT_BENCHMARK.md](HOLDOUT_BENCHMARK.md):)*

```bash
python3 scripts/build_holdout_set.py \
  --output-dir ref_db/holdout \
  --euk-virus-kidx ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx \
  --threads 16
# Then pass REF_KIDX="$PWD/ref_db/holdout/exclude_all.kidx" to Step 3 and
# VALID_DATA_PATH="$PWD/ref_db/holdout/shards/val_8k" TEST_DATA_PATH="$PWD/ref_db/holdout/shards/test_8k" to Step 4!
```

---

## Step 3: Benchmark Tokenization, Reference Filtering & Bloom Dereplication (`--check`)

Now measure real CPU + `gzip` + disk throughput **without vs. with** eukaryotic-virus filtering (`eukaryotic_viruses.kidx`) and live streaming Bloom contig dereplication (`--skip-similar-sequences`, visual specification in [docs/SEQUENCE_DEREPLICATION.md](SEQUENCE_DEREPLICATION.md)), and generate filtered `.bin`/`.idx` shards.

> [!IMPORTANT]
> **Official Tokenizer (`mykra-prep --vocab ascii`):** All Mykra training, checkpoint export, and evaluation use raw ASCII `uint8` nucleotide tokens (`A=65, C=67, G=71, T=84, N=78`) with **`<EOD> = 255` (`0xFF`)**, matching Megatron-Core's `NullTokenizer` (`eod == 255`) and Evo 2. Do **not** pass `.bin` files created by legacy `fasta2bin.py` scripts (`0..4` with `EOD=5`) into training (`preflight_check.sh` and the training scripts automatically verify `EOD=255` and reject `0..5` shards).

### Option A: Benchmark on a Real Metagenome Folder (Recommended)

Point [scripts/benchmark_prep_local.sh](../scripts/benchmark_prep_local.sh) at a folder of `.fa` / `.fna` / `.fna.gz` assemblies (e.g., a few GB of SPIRE / AllTheBacteria / MAG files). By default `SKIP_SIMILAR=1` is active (`--similarity-threshold 0.80` $\approx 99.3\%$ ANI, `--dedup-scaled 250`):

```bash
THREADS=16 CHECK_SAMPLE_MB=256 DEDUP_BLOOM_MB=2048 \
  bash scripts/benchmark_prep_local.sh /path/to/your/metagenome_sample_folder
```
*(To compare speed with Bloom dereplication turned off, prefix with `SKIP_SIMILAR=0`.)*

### Option B: Benchmark Without External Files (Synthetic Spiked `.fna.gz`)

If you haven't staged real FASTAs onto the test server yet, run with **no arguments**—it automatically generates 8 `.fna.gz` files (~64 Mbp total) containing **5% eukaryotic-virus contigs + 10% clonal isolate duplicates + 85% distinct prokaryotic contigs**, benchmarking speed and verifying both `dropped_ref` and `dropped_similar`:

```bash
THREADS=16 bash scripts/benchmark_prep_local.sh
```

### Multi-Wave Bloom State Test (Optional — Verifies Cross-Job Priority Dereplication)

[scripts/benchmark_prep_local.sh](../scripts/benchmark_prep_local.sh) saves the Bloom filter snapshot to `local_prep_benchmark/shards/dedup_state.bf`. You can verify cross-wave dereplication (`--load-dedup-bloom`) with a one-second dry check—re-running on the same input reloads `dedup_state.bf` so every previously kept prokaryotic chunk is immediately flagged as `DropSim`:

```bash
./rust/target/release/mykra-prep prepare \
  --input local_prep_benchmark/synthetic_spiked_inputs \
  --output-prefix local_prep_benchmark/wave2_check \
  --chunk-size 8192 --exact-chunk-tokens --min-chunk-size 1024 \
  --ref-index ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx \
  --skip-similar-sequences --load-dedup-bloom local_prep_benchmark/shards/dedup_state.bf \
  --check --threads 16
```

### Inspecting the Speed & Filtering Outputs

Look inside `local_prep_benchmark/`:
- **`bench_check_report.html`**: Open in any browser — self-contained offline dashboard with **5 SVG charts** (throughput without vs. with filtering, multi-thread scaling, file-size distribution, chunk fate breakdown including `Dropped (Similar)`, and dataset runtime projections).
- **`bench_check_report.md`**: Terminal/GitHub-readable tables.
- **`bench_check_csv/`**: 6 raw CSV files:
  - `throughput_summary.csv` — exact `seq_mb_per_s` and `disk_mb_per_s` **without filter vs. with filter** (plus filtering overhead %).
  - `thread_scaling.csv` — speedup across thread counts on your cluster CPU.
  - `sample_chunk_fate.csv` — exact counts of `kept`, `dropped_ref` (eukaryotic virus hits), `dropped_similar` (Bloom near-duplicate hits), `dropped_n` (`>5%` N), and `dropped_short` (`<1,024` bp).
  - `runtime_projections.csv` — projected wall-clock hours for 1 TB / 10 TB folders.
- **`shards/metagenome_8k_stats.json` & `shards/dedup_state.bf`**: Full shard-generation counts (`chunks_dropped_ref`, `chunks_dropped_similar`) + saved Bloom filter snapshot.
- **`shards/metagenome_8k_megatron_data_paths.txt`**: Ready-to-train Megatron `.bin`/`.idx` shard manifest!

---

## Step 4: Run Megatron-Core Training on the Single A100 GPU

### 4.1 Pre-Flight Validator (Checks Batch Math, `.bin`/`.idx` Shards, Disk & A100 BF16)

Run on the A100 node before training:

```bash
NODES=1 GPUS_PER_NODE=1 STAGE=pretrain MODEL_SIZE=350m \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  CONTAINER_IMAGE="$PWD/env/ngc_pytorch_25.02-py3.sif" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  CHECKPOINT_DIR="$PWD/local_smoke_run/checkpoints_350m" \
  bash train/preflight_check.sh --check-gpu
```
*(Omit `CONTAINER_IMAGE=...` if running directly in a bare-host / Conda / Docker PyTorch environment.)*

### 4.2 Fast End-to-End Training Check (`MODEL_SIZE=350m`, ~2 min on 1× A100)

Tests data loading on your filtered shards, `EOD=255` contig masking, periodic `torch_dist` checkpointing (`iter_0000010`, `iter_0000020`), resume after a simulated walltime stop, and TensorBoard logging:

```bash
# Leg 1: steps 1..10, save iter_0000010, then exit (EXIT_INTERVAL simulates the Slurm walltime stop)
MODEL_SIZE=350m TRAIN_ITERS=20 SAVE_INTERVAL=10 EXIT_INTERVAL=10 \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  CONTAINER_IMAGE="$PWD/env/ngc_pytorch_25.02-py3.sif" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  WORK_DIR="$PWD/local_smoke_run/run_350m" \
  bash train/train_local_single_a100.sh

# Leg 2: resume iter_0000010 -> iter_0000020. Keep TRAIN_ITERS identical: it sets the LR decay length,
# and Megatron refuses to resume a checkpoint whose schedule differs.
MODEL_SIZE=350m TRAIN_ITERS=20 SAVE_INTERVAL=10 \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  CONTAINER_IMAGE="$PWD/env/ngc_pytorch_25.02-py3.sif" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  WORK_DIR="$PWD/local_smoke_run/run_350m" \
  bash train/train_local_single_a100.sh
```

### 4.3 Scaling & Memory Check (`MODEL_SIZE=1b` on 1× A100 40 GB, or `MODEL_SIZE=3b` on 1× A100 80 GB)

> [!NOTE]
> On JUWELS Booster (`512 GPUs`), Mykra-3B's 36.3 GB FP32 Adam optimizer states are sharded across 512 GPUs (**0.07 GB/GPU**). On a **single GPU (`DP=1`)**, optimizer states cannot be sharded across GPUs (~48 GB total for `3b` with Adam). Therefore:
> - If your local A100 is **40 GB**: run `MODEL_SIZE=1b` (`SEQ_LENGTH=8192`) to verify large-context BF16 throughput & VRAM.
> - If your local A100 is **80 GB** (or your node has ≥2× A100 40 GB): run the full `MODEL_SIZE=3b` directly!

```bash
# Use MODEL_SIZE=1b on 1x A100 40GB, or MODEL_SIZE=3b on 1x A100 80GB:
MODEL_SIZE=1b SEQ_LENGTH=8192 TRAIN_ITERS=10 SAVE_INTERVAL=10 \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  CONTAINER_IMAGE="$PWD/env/ngc_pytorch_25.02-py3.sif" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  WORK_DIR="$PWD/local_smoke_run/run_large" \
  bash train/train_local_single_a100.sh
```

#### If Your Small Cluster Uses Slurm (`sbatch` Wrapper)
Submit Steps 4.2 + 4.3 as a single-GPU Slurm job:
```bash
sbatch --job-name=mykra-1a100 --gres=gpu:1 --cpus-per-task=12 --mem=64G --time=01:00:00 \
  --wrap="MEGATRON_DIR=$PWD/env/Megatron-LM CONTAINER_IMAGE=$PWD/env/ngc_pytorch_25.02-py3.sif DATA_PATH_FILE=$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt bash train/train_local_single_a100.sh"
```

### 4.4 Launch TensorBoard & Inspect Checkpoints

```bash
# Verify saved checkpoints and TensorBoard event files:
python3 scripts/manage_checkpoints.py status local_smoke_run/run_350m/checkpoints

# Start TensorBoard (+ zero-overhead --with-eval sidecar for per-biome bpb, CDS AUROC & DECISION_DASHBOARD.md):
CONTAINER_IMAGE="$PWD/env/ngc_pytorch_25.02-py3.sif" \
  bash scripts/launch_tensorboard.sh local_smoke_run/run_350m/checkpoints --with-eval --model-size 350m --port 6006
```

---

## Step 5: Export Checkpoint (`safetensors`) & Verify Inference

Verify the post-training pipeline (stripping optimizer states into a compact BF16 `LlamaForCausalLM` checkpoint and running forward-pass inference):

```bash
# Container hygiene for manual `apptainer exec` calls (the repo's launch scripts set these automatically):
# ignore ~/.local Python 3.12 user packages that would shadow the image's torch, and point Triton at the
# host driver libs that `--nv` mounts (the image's own compat libcuda path does not exist under `exec`).
export APPTAINERENV_PYTHONNOUSERSITE=1 APPTAINERENV_TRITON_LIBCUDA_PATH=/.singularity.d/libs

# Inside NGC container (or directly with python3 after `source env/activate_mykra.sh`):
apptainer exec --nv "$PWD/env/ngc_pytorch_25.02-py3.sif" \
  python3 scripts/export_checkpoint.py \
    --checkpoint local_smoke_run/run_350m/checkpoints \
    --output-dir local_smoke_run/exported_350m \
    --model-size 350m --seq-length 4096

# Smoke-test forward pass & token generation on the exported BF16 checkpoint:
apptainer exec --nv "$PWD/env/ngc_pytorch_25.02-py3.sif" \
  python3 eval/eval_mykra.py generate \
    --model-dir local_smoke_run/exported_350m \
    --prompt "ATGAAAGCGCT" --max-new-tokens 64
```

---

## Handoff Sign-Off: 5 Numbers to Record & Share Back

Once finished on the single-A100 cluster, please drop these 5 quick metrics into chat/Slack:
1. **`eukaryotic_viruses.kidx` build stats:** Genome count, `.kidx` file size (MB), and `unique_hashes` from `download_manifest.json`.
2. **Tokenization & filtering speed (`throughput_summary.csv`):** `seq_mb_per_s` **without filter** vs. **with filter** (and CPU model + thread count used).
3. **Chunk fate on sample (`sample_chunk_fate.csv` / `metagenome_8k_stats.json`):** `% kept`, `% dropped_ref` (eukaryotic virus hits), `% dropped_similar` (Bloom dereplication hits), `% dropped_n`, `% dropped_short`.
4. **Single-A100 Megatron training telemetry:** `TFLOP/s/GPU`, peak allocated GPU memory (GiB), and confirmation that `iter_0000010` / `iter_0000020` saved & resumed cleanly.
5. **TensorBoard & Export check:** Confirmation that TensorBoard loss/memory/timer curves loaded and `export_checkpoint.py` produced `model.safetensors`.
