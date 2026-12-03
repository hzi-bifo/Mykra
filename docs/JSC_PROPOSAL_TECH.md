# JUWELS Booster Compute & Data Proposal — Meta-Evo (3B)

Concise technical and data-management sections for a 2–3 page two-tiered JUWELS Booster proposal (**December 7, 2026 – January 31, 2027; 56 calendar days**: 2–4 days data transfer/preparation + **45–50 active GPU compute days**).

---

## 1. Training Corpus & Two-Tier Compute Rationale

Both tiers train **Meta-Evo (3.02B parameters, single-nucleotide resolution)** on the same curated **13.58 Tbp** prokaryotic and phage foundation corpus, differing only in whether public **SPIRE v1** or unpublished **SPIRE v2** (via our planned EMBL / Harvard collaboration) is added:

| Corpus Component (Nucleotides Only) | Base Only | **Tier 1 (+ Public SPIRE v1)** | **Tier 2 (+ Private SPIRE v2)** |
| :--- | ---: | ---: | ---: |
| **SPIRE metagenomic assemblies** | — | 16.00 Tbp (54.1%) | 80.00 Tbp (85.5%) |
| **AllTheBacteria** (3.09M isolates) | 12.67 Tbp | 12.67 Tbp (42.8%) | 12.67 Tbp (13.5%) |
| **MAGs** (Segata 0.577 + MouseGut 0.101) | 0.678 Tbp | 0.68 Tbp (2.3%) | 0.68 Tbp (0.7%) |
| **AMR collection** | 0.125 Tbp | 0.12 Tbp (0.4%) | 0.12 Tbp (0.1%) |
| **Prokaryotic genomes** (HumGut 0.061 + RefSeq 0.018) | 0.080 Tbp | 0.08 Tbp (0.3%) | 0.08 Tbp (0.1%) |
| **rRNA / ncRNA references** (MGnify) | 0.020 Tbp | 0.02 Tbp (<0.1%) | 0.02 Tbp (<0.1%) |
| **Phage contigs** (MGV) | 0.009 Tbp | 0.01 Tbp (<0.1%) | 0.01 Tbp (<0.1%) |
| **Total Raw Nucleotides** | **13.58 Tbp** | **29.58 Tbp** | **93.58 Tbp** |

*Notes on corpus totals:* (1) The 80 Tbp SPIRE v2 figure reflects pre-release collaboration estimates. (2) Figures are prior to deduplication and eukaryotic-virus exclusion, and sources overlap (notably AllTheBacteria with HumGut and RefSeq). (3) Only nucleotide sequences are counted (the 3 TB MGnify protein dataset is excluded).

**Why the compute request is strictly two-tiered (45–50 active compute days):**

| Metric (45–50 Compute Days, 3B Model) | **Tier 1 (Small): 128 Nodes / 512 GPUs** | **Tier 2 (Big): 512 Nodes / 2,048 GPUs** |
| :--- | :---: | :---: |
| **Trained Tokens** | **10.4–19.2 T** | **41.6–76.8 T** |
| **Raw Epochs with SPIRE v1 (29.58 Tbp)** | **0.35–0.65** *(sweet spot)* | 1.41–2.60 *(multi-epoch over-repetition)* |
| **Raw Epochs with SPIRE v2 (93.58 Tbp)** | 0.11–0.21 *(under-sampled)* | **0.44–0.82** *(sweet spot)* |
| **Requested Compute (45–50 d)** | **138k–154k Node-h** (`553k–614k GPU-h`) | **553k–614k Node-h** (`2.21M–2.46M GPU-h`) |

- **Tier 1 — Small (`128 nodes × 4 A100 = 512 GPUs`, `booster`):** With our base set + public SPIRE v1 (`29.58 Tbp`), 512 GPUs train `10.4–19.2 T` tokens in 45–50 days (`0.35–0.65` raw epochs, or ~1 unique pass after overlap deduplication). Public SPIRE v1 is therefore completely sufficient for 512 GPUs.
- **Tier 2 — Big (`512 nodes × 4 A100 = 2,048 GPUs`, `largebooster`):** Requested **only if Private SPIRE v2 (`93.58 Tbp`, via Harvard/EMBL collaboration) is available**. On SPIRE v1, 2,048 GPUs would cycle through `1.4–2.6` raw epochs (3+ epochs after deduplication); with SPIRE v2 (5× more metagenomic assemblies, 3.2× larger total corpus), 2,048 GPUs hit the exact same single-pass regime (`0.44–0.82` raw epochs) within the fixed 8-week window.

---

## 2. Compute Resources, Parallelism & Scaling

- **Allocation Window:** **Dec 7, 2026 – Jan 31, 2027 (56 days):** 2 days initial data transfer & shard preparation (`Dec 7–8`; 4 days for Tier 2), followed by **45–50 active GPU production days** (Stage 1 pretraining at `8,192 bp` for ~80% of budget, followed by Stage 2 RoPE context extension to `65,536 bp` and `131,072 bp` for ~20%).
- **Codes & Readiness:** Our complete stack is implemented, tested, and ready to run immediately. Rather than custom training loops, we use **NVIDIA Megatron-Core** (`core_r0.11.0`) inside official **NGC PyTorch Apptainer containers** (`25.02-py3`, pure BF16, FlashAttention-2, NCCL over InfiniBand HDR200 `ib0`), paired with a zero-dependency **Rust streaming CLI (`meta-evo-prep`)** for FASTA binarization and canonical 31-mer FracMinHash exclusion of NCBI RefSeq eukaryotic viruses, plus live **TensorBoard** telemetry.
- **Single-Node Utilization (100%):** Each JUWELS Booster node runs 4 Slurm tasks (`1 task / A100 40 GB GPU`), binding all **48/48 physical AMD EPYC cores** (`12 cores/GPU` for dataloader workers) and all **4/4 HDR200 InfiniBand adapters** (100 GB/s bidirectional/node), achieving ~160–180 TFLOP/s/GPU (~52–58% BF16 MFU on 1 node).
- **Parallelism, Job Sizes & Scaling Efficiency:** Because 3.02B BF16 weights take only 6.05 GB, we set **`TP=1, PP=1`** (zero pipeline bubbles or tensor-parallel all-reduces):
  - *Stage 1 (`8k bp`):* Pure Data Parallelism (`DP=512` at 128 nodes in Tier 1; `DP=2,048` at 512 nodes in Tier 2) with **Megatron Distributed Optimizer** and overlapped bucket collectives (`--overlap-grad-reduce --overlap-param-gather`).
  - *Stage 2 (`64k–128k bp`):* Hybrid **intra-node Context Parallelism (`CP=4` strictly over 600 GB/s NVLink)** × inter-node `DP` (`DP=128` in Tier 1; `DP=512` in Tier 2).
  - *Production jobs & scaling:* Continuous **24h Slurm jobs** chained automatically via pre-walltime `SIGTERM` checkpointing (`--exit-signal-handler`) and `scontrol requeue`. Inter-node InfiniBand traffic stays constant at **~12.1 GB per step** (<10% of HDR200 node bandwidth, overlapped with backward compute), maintaining **~88–95% scaling efficiency** from 1 node up to 128–512 nodes.
- **Memory Footprint:** **~22–25 GB / 40 GB GPU VRAM** in Stage 1 and **~27–31 GB / 40 GB** in Stage 2 (`MBS=1`, sharded FP32 optimizer states <0.1 GB/GPU, activation checkpointing); **~50 GB / 512 GB Host RAM** per node.

---

## 3. Data Management, I/O Strategy & Storage

- **Lustre-Friendly I/O Strategy:** GPU nodes never open small FASTA files. `meta-evo-prep --keep-shards` converts compressed FASTAs offline into a small number of large, balanced contiguous binary shards (**20–50 GB per `.bin` file**, `uint8` = **1 byte/bp**) with compact `.idx` offsets. Training uses read-only `mmap` (~5–15 MB/s global read bandwidth across all nodes) and isolated `--data-cache-path` indices. Distributed `torch_dist` checkpoints (~40 GiB total across all ranks) are written asynchronously (`--async-save`) and rotated automatically (`keep_last=3` + milestones), capping checkpoint footprint at ~130 GB on scratch.
- **Data Transfers:** Bulk inbound transfer via JSC datamovers (`rsync`/Globus) during the initial 2–4 prep days: **~8–10 TB** compressed `.fna.gz` in Tier 1 (`29.58 Tbp`) or **~24–28 TB** in Tier 2 (`93.58 Tbp`). Outbound transfer back to HZI is **<50 GB** (exported ~6 GB pure-BF16 `safetensors` models, evaluation CSVs, and TensorBoard logs).
- **Web Scraping:** **No.** Compute nodes run strictly offline; all inputs come from bulk archive transfers.
- **Storage Quotas:**
  - **`$HOME`:** `< 5 GB` (code/scripts only; caches redirected).
  - **`/p/project`:** **500 GB** (Tier 1) / **1.0 TB** (Tier 2) for container `.sif`, `.kidx` filter index, milestone checkpoints, and BF16 exports.
  - **`/p/scratch` + `/p/largedata`:** **25 TB** (Tier 1: ~15–20 TB active filtered `.bin` shards + staged `.gz` batches) / **65 TB** (Tier 2: ~35–45 TB active filtered `.bin` shards + staged `.gz` batches; well within the 56-day window).
