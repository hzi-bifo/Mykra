# JUWELS Booster Proposal — Mykra-3B

## Summary

Genomic language models have advanced quickly, but none of the openly available ones has been trained at scale on the microbial sequence space that matters for infection and health. Existing models fall short in three ways: (i) dedicated metagenomic models are small, with METAGENE-1, GenomeOcean, and Generanno each trained on under 2 Tbp and with 10–60× less compute than we propose, while their short reads and short contexts hide the gene neighbourhoods in which resistance determinants and mobile elements sit; (ii) the largest open model, Evo 2, spends 79% of its 8.8 Tbp on eukaryotic genomes and only 14% on metagenomic and prokaryotic sequence, so most of its capacity describes plant and animal genomes rather than bacteria and their mobilome; and (iii) the few models at our intended scale, such as EDEN (28B parameters, 9.7 T tokens), were built for therapeutic design rather than for public health.

We outline a project to train **Mykra-3B**, a 3-billion-parameter single-nucleotide metagenomic foundation model, under two allocation configurations (**Configuration A: 512 GPUs** vs. **Configuration B: 2,048 GPUs**) depending on the granted GPU scope. In **Configuration A**, we train Mykra-3B on **29.6 Tbp** of microbial sequence—more than three times the data of Evo 2 and almost all of it prokaryotic: 16.0 Tbp of metagenomic assemblies from roughly 100,000 samples across human, animal, and environmental habitats (public SPIRE v1), 12.7 Tbp from 3.09 million bacterial isolate genomes (AllTheBacteria), a dedicated antimicrobial-resistance collection (0.125 Tbp), and curated MAG, rRNA/ncRNA, and phage sets (0.79 Tbp). Under **Configuration B (2,048 GPUs)**, we expand this identical base corpus with the unreleased **SPIRE v2** dataset (**80 Tbp** of metagenomic assemblies, **93.6 Tbp** total) through a collaboration with **EMBL**. This composition is what makes Mykra-3B directly useful for infection research and public health: it is built from the genomes in which resistance genes, plasmids, and mobile elements actually occur, and from the habitats in which they circulate between the environment, animals, and people. The 3B parameter scale is specifically chosen as the hardware-optimal operating point for 40 GB A100 GPUs—fitting cleanly per GPU without tensor- or pipeline-parallel overhead (`TP=1, PP=1`)—though we may adjust the final parameter count within the granted GPU budget if early scaling diagnostics indicate a capacity bottleneck or a better compute-optimal trade-off.

---

## 1. Training Corpus & Compute Allocation Request

Both configurations train **Mykra-3B** on the same curated **13.58 Tbp** prokaryotic and phage base corpus over a **56-day allocation window (December 7, 2026 – January 31, 2027**: 2–4 days initial data transfer and binarization, followed by **45–50 active GPU production days**), differing only in whether public **SPIRE v1** or pre-release **SPIRE v2** (via **EMBL** collaboration) is included:

| Metric (Mykra-3B, 45–50 Active Compute Days) | **Configuration A: 128 Nodes / 512 GPUs** | **Configuration B: 512 Nodes / 2,048 GPUs** |
| :--- | :---: | :---: |
| **Corpus Scope** | **Base + Public SPIRE v1 (`29.58 Tbp`)** | **Base + Unreleased SPIRE v2 (`93.58 Tbp`)** |
| **Trained Tokens** | **10.4–19.2 T** | **41.6–76.8 T** |
| **Raw Epochs on SPIRE v1 (`29.58 Tbp`)** | **0.35–0.65** *(target regime)* | 1.41–2.60 *(multi-epoch repetition)* |
| **Raw Epochs on SPIRE v2 (`93.58 Tbp`)** | 0.11–0.21 *(under-sampled)* | **0.44–0.82** *(target regime)* |
| **Requested Compute (45–50 d)** | **138k–154k Node-h** (`553k–614k GPU-h`) | **553k–614k Node-h** (`2.21M–2.46M GPU-h`) |

- **Configuration A (`128 nodes × 4 A100 = 512 GPUs`, `booster`, `138k–154k Node-h`):** Public SPIRE v1 (`29.58 Tbp`) is fully sufficient—512 GPUs process `10.4–19.2 T` tokens in 45–50 compute days (`0.35–0.65` raw epochs, corresponding to ~1 unique pass after removing overlaps across AllTheBacteria, HumGut, and RefSeq).
- **Configuration B (`512 nodes × 4 A100 = 2,048 GPUs`, `largebooster`, `553k–614k Node-h`):** Requested only if 2,048 GPUs can be allocated alongside unreleased SPIRE v2 access (`93.58 Tbp`, nucleotide assemblies only, excluding the 3 TB MGnify protein set). On SPIRE v1, 2,048 GPUs would repeat deduplicated genomes across multiple epochs; with SPIRE v2 (~3.2× larger total corpus, 5× more metagenomic assemblies), 2,048 GPUs reach the exact same single-pass regime (`0.44–0.82` raw epochs) within the fixed 8-week schedule.

---

## 2. Software, Parallelism, Scaling & Memory

- **Codes & Readiness:** Our preprocessing, training, and evaluation stack is fully implemented, tested, and ready to launch immediately. Training builds on **NVIDIA Megatron-Core** inside official **NGC PyTorch Apptainer containers** (pure BF16, FlashAttention-2, NCCL over InfiniBand HDR200 `ib0`)—a well-evaluated foundation proven at multi-node A100 scale—paired with our zero-dependency **Rust streaming preprocessor** for FASTA binarization and canonical 31-mer FracMinHash exclusion of NCBI RefSeq eukaryotic viruses, plus **TensorBoard** monitoring.
- **Single-Node Utilization:** 100% of node resources are used: 4 Slurm tasks/node (`4/4 A100 40 GB GPUs`), all **48/48 physical EPYC cores** (`12 cores/GPU` for dataloading), and all **4/4 HDR200 InfiniBand adapters** (100 GB/s bidirectional/node), sustaining ~52–58% BF16 MFU on 1 node.
- **Parallelism, Job Sizes & Scaling:** Because 3B BF16 weights occupy only 6.05 GB, we set **`TP=1, PP=1`** (no pipeline bubbles or tensor-parallel all-reduces). Stage 1 (`8,192 bp`, ~80% of compute) uses pure Data Parallelism (`DP=512` in Configuration A; `DP=2,048` in Configuration B) with **Megatron Distributed Optimizer** and overlapped gradient/parameter collectives. Stage 2 (`64k–128k bp`, ~20% of compute) uses **intra-node Context Parallelism (`CP=4` strictly over 600 GB/s NVLink)** × inter-node `DP` (`DP=128` in Configuration A; `DP=512` in Configuration B). Production runs execute as chained **24h Slurm jobs** with automated pre-walltime checkpointing and `--requeue`. Because InfiniBand traffic stays constant at ~12 GB per step (<10% of HDR200 bandwidth, overlapped with backward compute), scaling efficiency remains **~87–95% up to 512 nodes (2,048 GPUs)**.
- **Memory Footprint:** **~22–31 GB / 40 GB GPU VRAM** (`MBS=1`, sharded FP32 optimizer states <0.1 GB/GPU, activation checkpointing) and **~50 GB / 512 GB Host RAM** per node.

---

## 3. Data Management, I/O Strategy & Storage

- **I/O Strategy:** GPU nodes never access small FASTA files. Offline Rust preprocessing packs sequences into large, balanced binary shards (**20–50 GB per `.bin` file**, `uint8` = **1 byte/bp**) read sequentially via read-only `mmap` (~5–15 MB/s global read rate across the job). Sharded `torch_dist` checkpoints (~40 GiB total) are saved asynchronously (`--async-save`) and auto-pruned (`keep_last=3` + milestones, ~130 GB active).
- **Data Transfers & Scraping:** Bulk inbound transfer via JSC datamovers during the first 2–4 prep days: **~8–10 TB** compressed `.fna.gz` (Configuration A) or **~24–28 TB** (Configuration B). Outbound transfer back to HZI is **<50 GB** (~6 GB BF16 `safetensors` weights per stage + logs). **No web scraping is required** (compute nodes run offline; inputs come from bulk archives).
- **Storage Requirements:** Total temporary scratch storage stays well **under 100 TB in both scenarios—approximately 45 TB for Configuration A and 90 TB for Configuration B**—to hold the active `.bin` training shards (`1 byte/bp`), rolling checkpoints (~150 GB), and staged `.fna.gz` batches deleted after conversion, alongside **<1 TB** of persistent project storage for containers, code, and final exported model weights.

---

## 4. Team & Capabilities

- **Prof. Dr. Alice C. McHardy (HZI):** Leads the Department of Computational Biology of Infection Research, focusing on the **development and application of machine learning methods for infection research**, computational metagenomics, pathogen genomics, and international benchmarking (**CAMI**).
- **Dr. Philipp C. Münch (HZI):** Coordinates this project, provides scientific and technical guidance throughout model training, and leads downstream biological evaluation.
- **Dr. Martin Binder (LMU Munich):** Co-leads neural architecture design, model-based hyperparameter optimization, and scaling methodology for genomic deep learning *[@Martin: adjust/expand if needed]*.
- **Yichen Han (HZI):** Oversees day-to-day execution on JUWELS Booster, including data sharding, Slurm job orchestration, monitoring, and checkpoint management.
- **Dr. Askarbek Orakov (Harvard T.H. Chan School of Public Health, External Collaborator):** Contributes **SPIRE v2** dataset expansion and large-scale cluster bioinformatics expertise, and—subject to cluster access—will support Yichen in setting up and maintaining production runs.

**Prior Runs & Selected Team Publications.** Our team jointly developed self-supervised genomic pre-training (**Self-GenomeNet**, *Commun. Biol.* 2023, `10.1038/s42003-023-05310-2`), automated neural architecture optimization for DNA (**GenomeNet-Architect**, *Commun. Biol.* 2024, `10.1038/s42003-024-06161-1`), and community-scale viral profiling (**BAQLaVa**, PMID: `41726920`). On an 8× V100 DGX-1, we also previously trained a single-nucleotide BERT-style model on a smaller subset of this microbial corpus using our `deepG` framework and built **VirusNet** (`github.com/GenomeNet/virusnet-training`) on top of it—giving us an immediate baseline and ready-made downstream evaluation pipeline for **Mykra-3B**.
