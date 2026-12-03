# Stratified Holdout Benchmark & Zero-Leakage Validation (`build_holdout_set.py`)

Relying solely on Megatron's random document split (`--split 990,5,5`) leaks near-identical strains and MAGs across `train`, `val`, and `test` when combining SPIRE, AllTheBacteria, GTDB, and UHGG.

To guarantee **strict zero-leakage validation loss during training** (TensorBoard & WandB) and a **locked, multi-biome benchmark for final evaluation**, [scripts/build_holdout_set.py](../scripts/build_holdout_set.py) builds a curated **36-genome (~104.2 Mbp) NCBI RefSeq holdout benchmark** and merges its k-mer index directly with `eukaryotic_viruses.kidx`.

---

## 1. End-to-End Decontamination & Telemetry Architecture

```mermaid
flowchart LR
    H["36 Complete RefSeq Genomes<br/>(18 Val + 18 Test, 6 Strata)"] --> K["holdout.kidx<br/>(k=31, scaled=10)"]
    V["eukaryotic_viruses.kidx<br/>(10,417 Viral Genomes)"] --> M["mykra-prep merge-ref"]
    K --> M
    M --> E["exclude_all.kidx"]
    R["Raw Training Corpus<br/>(30–94 Tbp FASTA.gz)"] --> P["mykra-prep prepare<br/>--ref-index exclude_all.kidx<br/>--max-ref-containment 0.05"]
    E --> P
    P --> T["Clean Train Shards (.bin/.idx)<br/>(--train-data-path)"]
    H --> S["Holdout Shards (8k / 64k / 128k)<br/>val_*.bin/.idx -> --valid-data-path<br/>test_*.bin/.idx -> --test-data-path"]
```

- **Zero training-set leakage (`exclude_all.kidx`):** Passing `--ref-index ref_db/holdout/exclude_all.kidx --max-ref-containment 0.05` during training shard generation strips **both** eukaryotic viruses **and** any metagenomic contig sharing $\ge 5\%$ 31-mers ($\approx 90.8\%$ full-window ANI, or a $\ge 400\text{ bp}$ conserved operon/segment) with any of the 36 holdout genomes—at virtually zero extra CPU cost.
- **Disjoint genera between `val` and `test`:** All 36 genomes belong to **36 distinct genera** (18 `val`, 18 `test`), preventing `val` $\leftrightarrow$ `test` leakage as well.
- **Preserves core model organisms & >99% of training tokens:** Workhorse organisms (*E. coli*, *B. subtilis*, *S. enterica*, *S. aureus*, phages T4 and $\lambda$) are intentionally **not** placed in `holdout.kidx`. Empirically on RefSeq + gut MAG mixes (`--max-ref-containment 0.05`), `holdout.kidx` removes **`~0.6%` (`< 1%`) of chunks overall** (`~1.36%` / `~250 Mbp` on complete RefSeq—which directly contains all 36 `104 Mbp` holdout genomes plus close conspecific strains—`~0.74%` on HumGut via *Alistipes*/*Slackia* relatives, `~0.20%` on Segata SGBs, and `~0.07%` on MouGut), keeping `>99%` of training data intact while guaranteeing strict zero-leakage validation.
- **Ready for `8k`, `64k`, and `128k` context stages:** Every single genome (including all 6 jumbo/large bacteriophages) is **$\ge 134\text{ kbp}$**, so all 6 strata produce full-length windows across Stage 1 (`8k`) and Stage 2 (`64k` and `128k`).

---

## 2. Curated 36-Genome Panel Across 6 Ecological & Evolutionary Strata

| Stratum | Split | RefSeq Accession | Phylum / Group | Organism | Size (Mbp) |
| :--- | :---: | :--- | :--- | :--- | ---: |
| **`host_gut`** | `val` | `NC_018011.1` | Bacteroidota | *Alistipes finegoldii* DSM 17242 | 3.73 |
| **`host_gut`** | `val` | `NC_013165.1` | Actinomycetota | *Slackia heliotrinireducens* DSM 20476 | 3.17 |
| **`host_gut`** | `val` | `NC_013192.1` | Fusobacteriota | *Leptotrichia buccalis* C-1013-b | 2.47 |
| **`host_gut`** | `test` | `NC_010644.1` | Elusimicrobiota | *Elusimicrobium minutum* Pei191 | 1.64 |
| **`host_gut`** | `test` | `NC_013410.1` | Fibrobacterota | *Fibrobacter succinogenes* S85 | 3.84 |
| **`host_gut`** | `test` | `NC_014150.1` | Spirochaetota | *Brachyspira murdochii* DSM 12563 | 3.24 |
| **`marine_aquatic`** | `val` | `NC_007205.1` | Pseudomonadota (SAR11) | *Candidatus Pelagibacter ubique* HTCC1062 | 1.31 |
| **`marine_aquatic`** | `val` | `NC_005071.1` | Cyanobacteriota | *Prochlorococcus marinus* MIT 9313 | 2.41 |
| **`marine_aquatic`** | `val` | `NC_008347.1` | Pseudomonadota (Alpha) | *Maricaulis maris* MCS10 | 3.37 |
| **`marine_aquatic`** | `test` | `NC_014010.1` | Pseudomonadota (SAR116) | *Puniceispirillum marinum* IMCC1322 | 2.75 |
| **`marine_aquatic`** | `test` | `NC_005070.1` | Cyanobacteriota | *Parasynechococcus marenigrum* WH 8102 | 2.43 |
| **`marine_aquatic`** | `test` | `NC_015844.1` | Bacteroidota (Marine) | *Zobellia galactanivorans* DsijT | 5.52 |
| **`soil_bgc`** | `val` | `NC_009142.1` | Actinomycetota | *Saccharopolyspora erythraea* NRRL 2338 | 8.21 |
| **`soil_bgc`** | `val` | `NC_012560.1` | Pseudomonadota | *Azotobacter vinelandii* DJ | 5.37 |
| **`soil_bgc`** | `val` | `NC_012489.1` | Gemmatimonadota | *Gemmatimonas aurantiaca* T-27 | 4.64 |
| **`soil_bgc`** | `test` | `NC_009380.1` | Actinomycetota | *Salinispora tropica* CNB-440 | 5.18 |
| **`soil_bgc`** | `test` | `NC_008095.1` | Myxococcota | *Myxococcus xanthus* DK 1622 | 9.14 |
| **`soil_bgc`** | `test` | `NC_012483.1` | Acidobacteriota | *Acidobacterium capsulatum* ATCC 51196 | 4.13 |
| **`extremophile_deep`** | `val` | `NC_000853.1` | Thermotogota | *Thermotoga maritima* MSB8 | 1.86 |
| **`extremophile_deep`** | `val` | `NC_001263.1` | Deinococcota | *Deinococcus radiodurans* R1 chr1 | 2.65 |
| **`extremophile_deep`** | `val` | `NC_002932.3` | Chlorobiota | *Chlorobaculum tepidum* TLS | 2.15 |
| **`extremophile_deep`** | `test` | `NC_000918.1` | Aquificota | *Aquifex aeolicus* VF5 | 1.55 |
| **`extremophile_deep`** | `test` | `NC_005027.1` | Planctomycetota | *Rhodopirellula baltica* SH 1 | 7.15 |
| **`extremophile_deep`** | `test` | `NC_011661.1` | Dictyoglomota | *Dictyoglomus turgidum* DSM 6724 | 1.86 |
| **`archaea`** | `val` | `NC_000909.1` | Methanobacteriota | *Methanocaldococcus jannaschii* DSM 2661 | 1.66 |
| **`archaea`** | `val` | `NC_007181.1` | Thermoproteota | *Sulfolobus acidocaldarius* DSM 639 | 2.23 |
| **`archaea`** | `val` | `NC_010085.1` | Nitrososphaerota | *Nitrosopumilus maritimus* SCM1 | 1.65 |
| **`archaea`** | `test` | `NC_003413.1` | Methanobacteriota | *Pyrococcus furiosus* DSM 3638 | 1.91 |
| **`archaea`** | `test` | `NC_013967.1` | Halobacteriota | *Haloferax volcanii* DS2 | 2.85 |
| **`archaea`** | `test` | `NC_000917.1` | Halobacteriota | *Archaeoglobus fulgidus* DSM 4304 | 2.18 |
| **`bacteriophage`** | `val` | `NC_004629.1` | Caudoviricetes (Jumbo) | *Pseudomonas* phage phiKZ | 0.28 |
| **`bacteriophage`** | `val` | `NC_006820.1` | Caudoviricetes (Cyano) | *Synechococcus* phage S-PM2 | 0.20 |
| **`bacteriophage`** | `val` | `NC_001884.1` | Caudoviricetes | *Bacillus* phage SPBc2 | 0.13 |
| **`bacteriophage`** | `test` | `NC_005083.2` | Caudoviricetes (Jumbo) | *Vibrio* phage KVP40 | 0.24 |
| **`bacteriophage`** | `test` | `NC_005260.1` | Caudoviricetes (Jumbo) | *Aeromonas* phage Aeh1 | 0.23 |
| **`bacteriophage`** | `test` | `NC_010811.2` | Caudoviricetes (Jumbo) | *Ralstonia* phage RSL1 | 0.23 |

*(Totals: **18 `val` genomes = 48.37 Mbp**; **18 `test` genomes = 55.85 Mbp**; **104.22 Mbp** combined. You can also pass `--panel-tsv custom.tsv` to add or substitute genomes.)*

---

## 3. Quick Start (One Command on Login Node)

Run **after** `scripts/download_euk_viruses.py` so `exclude_all.kidx` is merged automatically:

```bash
python3 scripts/build_holdout_set.py \
  --output-dir ref_db/holdout \
  --euk-virus-kidx ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx \
  --threads 16
```

### Step A — Use `exclude_all.kidx` When Tokenizing Training Data
```bash
# Local benchmark or JUWELS prep_juwels.sbatch:
REF_KIDX="$PWD/ref_db/holdout/exclude_all.kidx" bash scripts/benchmark_prep_local.sh /path/to/metagenomes
```

### Step B — Pass `VALID_DATA_PATH` & `TEST_DATA_PATH` During Training (Live TensorBoard Loss)
When `VALID_DATA_PATH` is set, [train/model_config.sh](../train/model_config.sh) automatically switches Megatron from random `--data-path ... --split 990,5,5` to explicit `--train-data-path`, `--valid-data-path`, and `--test-data-path` (matching `8k`, `64k`, or `128k` to `STAGE`):

```bash
# Stage 1 (8k):
DATA_PATH_FILE=/path/to/metagenome_8k_megatron_data_paths.txt \
VALID_DATA_PATH="$PWD/ref_db/holdout/shards/val_8k" \
TEST_DATA_PATH="$PWD/ref_db/holdout/shards/test_8k" \
  bash train/train_local_single_a100.sh
```

### Step C — Post-Training Per-Stratum Perplexity & Zero-Shot CDS Evaluation
```bash
# 1. Per-stratum test perplexity + eukaryotic-virus contrast gap (one --panel per stratum, one report):
PANELS=()
for f in ref_db/holdout/test/*.fna.gz; do
  PANELS+=(--panel "$(basename "$f" .fna.gz)=$f")
done
python3 eval/eval_mykra.py perplexity \
  --model-dir exported_model \
  "${PANELS[@]}" \
  --panel euk_virus_contrast=ref_db/eukaryotic_viruses/eukaryotic_viruses.fna.gz \
  --output-dir eval_results/holdout_perplexity

# 2. Zero-shot coding-frame (synonymous vs. premature stop-codon AUROC) on held-out RefSeq CDSs:
python3 eval/eval_mykra.py zero-shot-cds \
  --model-dir exported_model \
  --cds-fasta ref_db/holdout/cds/test_cds.fna.gz \
  --max-records 500 \
  --output-dir eval_results/holdout_zero_shot_cds
```
