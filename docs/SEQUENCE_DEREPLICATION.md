# Streaming Sequence Dereplication (`--skip-similar-sequences`)

Large microbial collections contain substantial sequence overlap—both **within** isolate repositories (for example, hundreds of thousands of near-identical *E. coli*, *Salmonella*, or *S. aureus* assemblies in `AllTheBacteria`) and **across** sources (`RefSeq` / `HumGut` / `AMR` vs. `AllTheBacteria` vs. `SPIRE`).

Passing **`--skip-similar-sequences`** to `meta-evo-prep prepare` removes redundant contigs/windows **on the fly in a single streaming pass**, reusing the exact same canonical 31-mer FracMinHash sketch already computed for reference exclusion.

![Streaming Contig Dereplication Pipeline](assets/dereplication_pipeline.svg)

---

## 1. Quick Usage

### A. Single-Command Dereplication (Default Settings)

Just add `--skip-similar-sequences`—sensible defaults (`--similarity-threshold 0.80` $\approx 99.3\%$ ANI, `--dedup-scaled 250`, `--dedup-bloom-mb 2048`) activate automatically:

```bash
./rust/target/release/meta-evo-prep prepare \
  --input-list prioritized_files.txt \
  --output-prefix out/mykra_8k \
  --chunk-size 8192 --exact-chunk-tokens \
  --ref-index ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx \
  --max-ref-containment 0.05 \
  --skip-similar-sequences \
  --keep-shards \
  --stats-json out/mykra_8k_stats.json \
  --threads 48
```

*(For 30–90 Tbp HPC runs on a 512 GB node, pass `--dedup-bloom-mb 24576` [24 GiB] or `65536` [64 GiB], or set `SKIP_SIMILAR=1` when submitting [scripts/prep_juwels.sbatch](../scripts/prep_juwels.sbatch).)*

### B. Multi-Wave Priority Dereplication (`--save-dedup-bloom` / `--load-dedup-bloom`)

To ensure **high-curation sequences always take precedence** even when datasets are processed in separate Slurm jobs, stream your highest-priority wave first and carry the `.bf` Bloom snapshot forward:

```bash
# Wave 1 (Highest priority): Curated AMR + RefSeq + HumGut + MAGs -> saves wave1.bf
./rust/target/release/meta-evo-prep prepare \
  --input-list wave1_curated_and_mags.txt \
  --output-prefix out/wave1_8k \
  --chunk-size 8192 --exact-chunk-tokens \
  --ref-index ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx --max-ref-containment 0.05 \
  --skip-similar-sequences --dedup-bloom-mb 24576 \
  --save-dedup-bloom out/dedup_state.bf \
  --keep-shards --threads 48

# Wave 2: AllTheBacteria (3.09M isolates) -> skips overlaps with Wave 1 AND internal clones, updates state
./rust/target/release/meta-evo-prep prepare \
  --input-list wave2_allthebacteria.txt \
  --output-prefix out/wave2_atb_8k \
  --chunk-size 8192 --exact-chunk-tokens \
  --ref-index ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx --max-ref-containment 0.05 \
  --load-dedup-bloom out/dedup_state.bf \
  --save-dedup-bloom out/dedup_state.bf \
  --keep-shards --threads 48

# Wave 3: SPIRE v1 / v2 metagenomic assemblies -> keeps only novel environmental/host diversity
./rust/target/release/meta-evo-prep prepare \
  --input-list wave3_spire.txt \
  --output-prefix out/wave3_spire_8k \
  --chunk-size 8192 --exact-chunk-tokens \
  --ref-index ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx --max-ref-containment 0.05 \
  --load-dedup-bloom out/dedup_state.bf \
  --keep-shards --threads 48
```

---

## 2. How to Interpret `--similarity-threshold` & Choose Memory

![Similarity Threshold to ANI Curve and Bloom RAM Guide](assets/ani_vs_threshold.svg)

### Interpreting `--similarity-threshold` ($\tau$)

For each candidate window $W$, `meta-evo-prep` extracts unique canonical 31-mers sampled at `1 / dedup_scaled` (`~33` hashes per `8,192` bp chunk at default `--dedup-scaled 250`) and checks what fraction are already present in the live Bloom filter:

$$C_{\text{seen}}(W) = \frac{|\{h \in S_{\text{dedup}}(W) : \text{BloomContains}(h)\}|}{|S_{\text{dedup}}(W)|}$$

- If $C_{\text{seen}}(W) \ge \tau$, the window is skipped (`chunks_dropped_similar`).
- If $C_{\text{seen}}(W) < \tau$, the window is **written** to `.bin`/`.idx` and all $h \in S_{\text{dedup}}(W)$ are atomically inserted into the Bloom filter so subsequent redundant windows see them immediately.

Under uniform substitution ($C \approx \text{ANI}^{31}$), `--similarity-threshold` maps directly to Average Nucleotide Identity (ANI):

| `--similarity-threshold` | Approx. Full-Window ANI ($k=31$) | Practical Biological Effect |
| :---: | :---: | :--- |
| **`0.90`** | **~99.7% ANI** | Ultra-conservative: drops only near-identical assembly duplicates |
| **`0.80` *(Default)*** | **~99.3% ANI** | **Recommended:** collapses clonal isolate redundancy (e.g. *E. coli* / *Salmonella* outbreak clones & RefSeq↔ATB duplicates) while keeping distinct strains |
| **`0.50`** | **~97.8% ANI** | Subspecies-level dereplication; retains major strain lineages |
| **`0.20`** | **~95.0% ANI** | Species-boundary (~95% ANI) collapse; keeps ~1 representative per species |

---

## 3. Why Cache-Blocked Atomic Bloom Dereplication Is Fast (~5–10% Overhead)

1. **Zero extra k-mer hashing pass:** When `--ref-index` (`scaled = 10`) is active, `meta-evo-prep` already extracts and sorts all canonical 31-mer hashes with $h \le \lfloor (2^{64}-1)/10 \rfloor$. Because `--dedup-scaled 250` ($250 \ge 10$) is a strict prefix subset ($h \le \lfloor (2^{64}-1)/250 \rfloor$), Gate B slices the already-sorted buffer via binary `partition_point` without touching the DNA sequence again.
2. **Single CPU cache-line probe per hash:** The Bloom bitset is organized into **64-byte blocks (`8 × AtomicU64 = 512 bits`)**. Each hash maps to one block and probes 1 bit in each of its 8 `u64` words—meaning all 8 bit checks (and lock-free `fetch_or` updates) occur inside a **single CPU L1/L3 cache line** across 48–96 concurrent threads.
3. **Inspect before running at scale (`--check`):** Adding `--skip-similar-sequences` to `--check` reports exact `dropped_similar` counts directly in `<prefix>_check_report.html` (Chart 4), `<prefix>_check_csv/sample_chunk_fate.csv`, and `<prefix>_stats.json`.

---

## 4. Parameter Summary

| Flag | Default | Description |
| :--- | :---: | :--- |
| `--skip-similar-sequences` | `off` | Enables live streaming sequence dereplication |
| `--similarity-threshold` | `0.80` | Skip chunk when Bloom containment $C_{\text{seen}}(W) \ge \tau$ (`(0.0, 1.0]`) |
| `--dedup-scaled` | `250` | FracMinHash subsampling factor (`1/250` $\approx$ 33 hashes per 8 kbp chunk) |
| `--dedup-bloom-mb` | `2048` | Bloom filter size in MiB (`2048` = 2 GiB local; use `24576`–`65536` for 30–90 Tbp) |
| `--load-dedup-bloom` | `None` | Pre-load `.bf` Bloom snapshot from a previous priority wave (implies `--skip-similar-sequences`) |
| `--save-dedup-bloom` | `None` | Persist updated `.bf` Bloom snapshot to disk after `prepare` finishes |
