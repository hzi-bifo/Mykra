# Team Handoff Guide — Pre-Cluster Code Verification on a Single NVIDIA Tesla T4 (16 GB)

While our A100 GPUs are occupied and before JUWELS Booster access starts, a **single NVIDIA Tesla T4 (16 GB VRAM, Turing `SM75`)** is sufficient to verify **almost the entire Mykra software stack end-to-end**:
1. **CPU Data Pipeline (100% identical to production):** `eukaryotic_viruses.kidx` + 36-genome stratified `holdout.kidx` (`exclude_all.kidx`), `--skip-similar-sequences` Bloom dereplication, and `mykra-prep` speed benchmarks.
2. **Megatron-Core GPU Training Loop & Data Loading:** `MMapIndexedDataset` `.bin`/`.idx` reading, `EOD=255` contig boundary masking, live zero-leakage `--valid-data-path` / `--test-data-path` loss logging, `torch_dist` checkpoint save & auto-resume, and TensorBoard telemetry.
3. **Checkpoint Export & Inference CLI:** `scripts/export_checkpoint.py` (`torch_dist` $\rightarrow$ `LlamaForCausalLM` `model.safetensors`) and `eval/eval_mykra.py` (`perplexity`, `zero-shot-cds` AUROC, `embed`, `generate`).

---

## Automatic T4 Hardware Adaptation (Already Built In)

You do **not** need to edit any training scripts for the T4—[train/model_config.sh](../train/model_config.sh), [train/preflight_check.sh](../train/preflight_check.sh), [train/train_local_single_a100.sh](../train/train_local_single_a100.sh), and [eval/eval_mykra.py](../eval/eval_mykra.py) detect Turing (`Compute Capability 7.5 < 8.0`, `16 GB` VRAM) automatically:

| Hardware Aspect | Production (A100 40/80 GB, `SM80`) | Tesla T4 Test Mode (`16 GB`, `SM75`) | Handled Automatically? |
| :--- | :--- | :--- | :--- |
| **Mixed Precision** | `--bf16` (Ampere Tensor Cores) | **`--fp16`** (Turing FP16 Tensor Cores + dynamic loss scale) | Yes (`PRECISION=auto`) |
| **Attention / Layers** | `TransformerEngine` + `FlashAttention-2` | **NGC container: `TransformerEngine` layers + `--attention-backend auto` (no FlashAttention-2). Conda (no TE): `--transformer-impl local` + PyTorch SDPA** | Yes (`CC < 8.0`) |
| **Default Model Size** | `3b` (80 GB) / `350m`–`1b` (40 GB) | **`125m` (`~2.5 GB` VRAM)** or **`350m` (`~8.5 GB` VRAM @ `2k`)** | Yes (`<= 20 GB` VRAM) |
| **Inference (`eval_mykra.py`)** | `torch.bfloat16` | **`torch.float16`** | Yes (compute capability `< 8.0`; `is_bf16_supported()` is also `True` for *emulated* BF16 on a T4) |

> [!NOTE]
> **What the T4 tests vs. what still awaits an A100:** The T4 validates 100% of data preparation, `.bin`/`.idx` formatting, token masking (`EOD=255`), holdout validation loss, checkpoint save/resume, TensorBoard, and safetensors export/eval. Only final **BF16 FlashAttention-2 throughput (`TFLOP/s/GPU`)** and **40 GB VRAM headroom on `1b`/`3b` at `8k`–`128k`** require an A100 later (via [docs/HANDOFF_SINGLE_A100.md](HANDOFF_SINGLE_A100.md)).

---

## Step 1: One-Command Conda Setup on the T4 Machine (~5–8 min)

```bash
git clone https://github.com/hzi-bifo/Mykra.git
cd Mykra

# Add --bootstrap-micromamba if neither conda nor mamba is installed yet:
bash scripts/setup_conda_local.sh --download-virus-db

# Activate environment (sets PATH + MEGATRON_DIR):
source env/activate_mykra.sh
```

---

## Step 2: Build the Stratified 36-Genome Holdout Set & Merged `exclude_all.kidx` (~1–2 min)

If Step 1 already built `ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx` (`10,417` viral genomes), build the 36-genome holdout benchmark ([docs/HOLDOUT_BENCHMARK.md](HOLDOUT_BENCHMARK.md)) so we can also test live `--valid-data-path` / `--test-data-path` loss during Megatron training:

```bash
# (Only if you skipped --download-virus-db in Step 1:)
# python3 scripts/download_euk_viruses.py --output-dir ref_db/eukaryotic_viruses --k 31 --scaled 10 --threads 8

python3 scripts/build_holdout_set.py \
  --output-dir ref_db/holdout \
  --euk-virus-kidx ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx \
  --threads 8
```

---

## Step 3: Benchmark Tokenization, `exclude_all.kidx` Filtering & Bloom Dereplication

Run on a sample folder of real `.fna` / `.fna.gz` metagenomes (or with **no arguments** to auto-generate a 64 Mbp spiked `.fna.gz` dataset):

```bash
# Uses the merged exclusion index (eukaryotic viruses + 36 holdout genomes) + live Bloom dereplication:
REF_KIDX="$PWD/ref_db/holdout/exclude_all.kidx" THREADS=8 \
  bash scripts/benchmark_prep_local.sh /path/to/optional/metagenome_sample_folder
```

Inspect:
- `local_prep_benchmark/bench_check_report.html` (5 SVG charts) & `bench_check_csv/throughput_summary.csv`
- `local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt` (filtered `.bin`/`.idx` shards, `EOD=255`)

---

## Step 4: Run Megatron-Core Training & Resume Test on the Tesla T4

### 4.1 Pre-Flight Check (`--check-gpu`)
Verifies batch math, `ASCII uint8 + EOD=255` shard encoding, holdout validation/test shards, and T4 FP16 CUDA readiness:

```bash
NODES=1 GPUS_PER_NODE=1 STAGE=pretrain MODEL_SIZE=125m SEQ_LENGTH=2048 PRECISION=fp16 \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  VALID_DATA_PATH="$PWD/ref_db/holdout/shards/val_8k" \
  TEST_DATA_PATH="$PWD/ref_db/holdout/shards/test_8k" \
  CHECKPOINT_DIR="$PWD/local_t4_run/run_125m/checkpoints" \
  bash train/preflight_check.sh --check-gpu
```

### 4.2 Ultra-Fast `125m` End-to-End Run (~1 min, ~2.5 GB VRAM on T4) + Resume Test
Runs 20 steps with live zero-leakage holdout validation at step 10 & 20 and saves `torch_dist` checkpoints. Leg 1 stops at step 10 as if the Slurm walltime ran out (`EXIT_INTERVAL=10` saves `iter_0000010` and exits); Leg 2 resumes from it and finishes steps 11..20.

> [!NOTE]
> Keep `TRAIN_ITERS` identical in both legs: it sets the cosine LR decay length, and Megatron refuses to resume a checkpoint whose schedule differs (`OptimizerParamScheduler: class input value ... for total number of iterations do not match`).

```bash
# Leg 1: Train steps 1..10, save iter_0000010, then exit (simulated walltime stop)
MODEL_SIZE=125m SEQ_LENGTH=2048 PRECISION=fp16 TRAIN_ITERS=20 SAVE_INTERVAL=10 EVAL_INTERVAL=10 EXIT_INTERVAL=10 \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  VALID_DATA_PATH="$PWD/ref_db/holdout/shards/val_8k" \
  TEST_DATA_PATH="$PWD/ref_db/holdout/shards/test_8k" \
  WORK_DIR="$PWD/local_t4_run/run_125m" \
  bash train/train_local_single_a100.sh

# Leg 2: Verify automatic checkpoint resume from iter_0000010 -> iter_0000020 (same TRAIN_ITERS!)
MODEL_SIZE=125m SEQ_LENGTH=2048 PRECISION=fp16 TRAIN_ITERS=20 SAVE_INTERVAL=10 EVAL_INTERVAL=10 \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  VALID_DATA_PATH="$PWD/ref_db/holdout/shards/val_8k" \
  TEST_DATA_PATH="$PWD/ref_db/holdout/shards/test_8k" \
  WORK_DIR="$PWD/local_t4_run/run_125m" \
  bash train/train_local_single_a100.sh
```

### 4.3 Optional Larger T4 Check (`MODEL_SIZE=350m`, ~8–10 GB VRAM on 16 GB T4)
```bash
FULL_RECOMPUTE=1 MODEL_SIZE=350m SEQ_LENGTH=2048 PRECISION=fp16 TRAIN_ITERS=10 SAVE_INTERVAL=10 \
  MEGATRON_DIR="$PWD/env/Megatron-LM" \
  DATA_PATH_FILE="$PWD/local_prep_benchmark/shards/metagenome_8k_megatron_data_paths.txt" \
  VALID_DATA_PATH="$PWD/ref_db/holdout/shards/val_8k" \
  WORK_DIR="$PWD/local_t4_run/run_350m" \
  bash train/train_local_single_a100.sh
```

### 4.4 Check Checkpoints & TensorBoard (+ Automated Biological/Biome Eval Sidecar)
```bash
python3 scripts/manage_checkpoints.py status local_t4_run/run_125m/checkpoints
# --with-eval watches checkpoints out-of-band and adds per-biome bpb, zero-shot CDS AUROC,
# viral PPL ratio, and DECISION_DASHBOARD.md directly into TensorBoard:
bash scripts/launch_tensorboard.sh local_t4_run/run_125m/checkpoints --with-eval --model-size 125m --port 6006
```

---

## Step 5: Export Checkpoint (`safetensors`) & Run Holdout Evaluation on the T4

```bash
# 1. Export Megatron torch_dist checkpoint -> HuggingFace LlamaForCausalLM safetensors:
python3 scripts/export_checkpoint.py \
  --checkpoint local_t4_run/run_125m/checkpoints \
  --output-dir local_t4_run/exported_125m \
  --model-size 125m --seq-length 2048

# 2. Run DNA generation on T4 GPU (automatically uses torch.float16 on SM75):
python3 eval/eval_mykra.py generate \
  --model-dir local_t4_run/exported_125m \
  --prompt "ATGAAAGCGCT" --max-new-tokens 64

# 3. Run perplexity + zero-shot CDS evaluation on the held-out RefSeq test set:
python3 eval/eval_mykra.py perplexity \
  --model-dir local_t4_run/exported_125m \
  --panel soil_bgc=ref_db/holdout/test/soil_bgc.fna.gz \
  --panel euk_virus_contrast=ref_db/eukaryotic_viruses/eukaryotic_viruses.fna.gz \
  --max-records 20 \
  --output-dir local_t4_run/eval_125m/perplexity

python3 eval/eval_mykra.py zero-shot-cds \
  --model-dir local_t4_run/exported_125m \
  --cds-fasta ref_db/holdout/cds/test_cds.fna.gz \
  --max-records 50 \
  --output-dir local_t4_run/eval_125m/zero_shot_cds
```

---

## T4 Handoff Sign-Off Checklist (5 Quick Confirmations)
1. **`exclude_all.kidx` ready:** `eukaryotic_viruses.kidx` (`10,417` viral genomes) + `holdout.kidx` (`36` holdout genomes) built and merged cleanly.
2. **CPU speed & drop rates (`throughput_summary.csv`):** `seq_mb_per_s` without vs. with filter + `% dropped_ref` / `% dropped_similar` on your server CPU.
3. **Megatron T4 training & resume:** `125m` (and optional `350m`) ran 20 steps, logged `--valid-data-path` validation loss, and resumed cleanly from `iter_0000010` $\rightarrow$ `iter_0000020`.
4. **TensorBoard:** Loss, validation perplexity, memory, and step-timer curves visible in TensorBoard.
5. **Export & Eval CLI:** `export_checkpoint.py` produced `model.safetensors`, and `eval_mykra.py` (`generate`, `perplexity`, `zero-shot-cds`) ran end-to-end on the T4 GPU.
