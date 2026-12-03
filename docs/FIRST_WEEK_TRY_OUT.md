# Week-1 Try-Outs & Fast Ablations (`Mykra-350M` Pilot List)

Before locking the final tokenization shards and launching the full **Mykra-3B** pretraining run on JUWELS Booster, we reserve **Week 1** (and local single-A100 prep) for a short, time-boxed set of data-representation and systems experiments.

All representation ablations below are evaluated on **Mykra-350M** (`train/model_config.sh` `MODEL_SIZE=350m`, ~5B–10B tokens per pilot run, ~1–2 hours on 16–32 JUWELS nodes) using identical held-out validation splits and `eval/eval_mykra.py` (`perplexity` across biomes + `zero-shot-cds` AUROC) so every decision is backed by controlled numbers without delaying the main 3B run.

---

## Priority Overview

| # | Experiment / Idea | Effort | Test Scale | Decision Gate |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **Split scaffolds at $\ge 5$ consecutive `N`s (`--split-on-n 5`)** | Small (~30 LOC in Rust/Python) | `mykra-prep --check` + `350M` pilot | Adopt if contig quality improves without excessive `<1 kb` fragmentation loss |
| **2** | **Taxonomic & biome conditioning tokens from SPIRE bins** | Medium (metadata join + byte prefix + tag dropout) | `350M` pilot (with vs. without lineage prefix) | Adopt if unconditional perplexity stays neutral/better **and** taxon-steered generation works |
| **3** | **Bloom dereplication threshold sweep (`--similarity-threshold`)** | Zero code (`CLI` flag) | `0.80` vs. `0.50` vs. `0.20` vs. `off` on 100 Gbp sample | Pick cutoff maximizing held-out novel-genus validation loss & CDS AUROC |
| **4** | **Biome & isolate upsampling weights (`build_data_blend.py`)** | Zero code (`CLI` config) | Raw size-proportional vs. $n_i^{0.7}$ temperature blend | Pick blend with best balanced perplexity across marine, soil, host-associated & MAGs |
| **5** | **Reverse-complement augmentation vs. unique contigs** | Zero code (`--reverse-complement`) | `350M` pilot at fixed token budget | Keep off for raw metagenomes if unique contigs win; optionally enable for rare complete archaea/phages |
| **6** | **JUWELS Booster MFU & Lustre striping sweep** | Zero code (`env` vars) | 8–32 nodes, 50 steps each | Lock `MICRO_BATCH_SIZE`, `USE_FSDP`, and Lustre stripe count giving highest TFLOP/s/GPU |

---

## Detailed Experiment Notes

### 1. Splitting Scaffolds on Consecutive Ambiguous Stretches (`--split-on-n 5`)
- **Motivation (OpenGenome / Evo curation pattern):** Metagenomic assemblers join adjacent contigs into scaffolds using artificial runs of `N`s (often `10–200` `N`s for paired-end insert gaps of unknown length). In an `8,192` bp window, a `100` bp `N` gap is only `1.2%` `N`—so it currently passes `--max-n-frac 0.05` and forces self-attention and RoPE relative positions across an arbitrary gap length.
- **What to try:**
  - Add an optional `--split-on-n 5` flag to `mykra-prep prepare`: split every FASTA record at any run of $\ge 5$ consecutive non-`ACGT` / `N` bases *before* applying `--min-chunk-size 1024` and `<EOD>=255` boundary isolation.
- **What to measure:**
  1. Run `mykra-prep prepare --check` on a representative SPIRE + AllTheBacteria sample with and without `--split-on-n 5` to check contig N50 change and `% dropped_short` (`<1,024` bp).
  2. Compare `Mykra-350M` validation loss on clean held-out complete genomes.

---

### 2. Taxonomic & Biome Conditioning Tokens from SPIRE Bins (OpenGenome / Evo 2 Style)
- **Motivation:** All SPIRE samples are binned into MAGs with taxonomic assignments (GTDB taxonomy) alongside sample-level habitat/microntology metadata, and AllTheBacteria / GTDB / UHGG also carry species-level lineages. Supplying taxonomy (and optionally biome) tokens as a sequence prefix—just as OpenGenome2 did for Evo 2—unlocks **controllable DNA generation** (prompting with a target phylum/genus/species + habitat) and gives attention explicit phylogenetic context when modeling divergent genetic codes, GC regimes, or Shine-Dalgarno motifs.
- **Clean way to encode within `vocab_size = 256` (`uint8`):**
  - Because `NullTokenizer(vocab_size=256)` already embeds all `256` byte values (`0..255`, with `255` reserved for `<EOD>`), ASCII lineage strings—or compact single-byte delimiter tokens such as `<TAX_START> = 253`, `<TAX_END> = 254` wrapping ASCII GTDB strings like:
    ```text
    [d__Bacteria;p__Bacteroidota;c__Bacteroidia;o__Bacteroidales;f__Bacteroidaceae;g__Bacteroides|biome:human_gut]ATGAAACGC...<EOD>
    ```
    require **zero tokenizer/vocabulary size changes** and keep exact 1-byte-per-character `MMapIndexedDataset` compatibility!
- **Crucial training detail — Tag & Rank Dropout:**
  - Apply **stochastic conditioning dropout** during shard creation (e.g., `50%` full available lineage, `25%` randomly truncated to higher rank such as phylum/class/family, `25%` **no tag at all** — plus `0%` tag on unbinned metagenomic contigs without confident assignment).
  - This guarantees the trained model remains a **first-class unconditional foundation model** on raw unbinned contigs while supporting **steerable taxonomic/biome prompting** at inference time.
  - Also test whether masking cross-entropy loss on `<TAX_START>...<TAX_END>` bytes (vs. training standard next-token loss over both tag and DNA) improves DNA perplexity.
- **What to measure on `Mykra-350M`:**
  1. Does unconditional DNA perplexity + `zero-shot-cds` AUROC on **untagged** held-out contigs match or beat the untagged baseline?
  2. When prompted with `[d__Bacteria;p__Actinomycetota...]` vs. `[d__Bacteria;p__Campylobacterota...]`, do generated contigs (`eval_mykra.py generate`) match the target clade's GC%, codon usage, and k-mer profile?

---

### 3. Streaming Bloom Dereplication Cutoff (`--similarity-threshold`)
- **Motivation:** Our default `--similarity-threshold 0.80` (`k=31, --dedup-scaled 250`) removes clonal / near-identical duplicates ($\ge 99.3\%$ ANI across the window) while keeping intra-species strain diversity (`95–98.5%` ANI). By contrast, **OpenGenome2 (Evo 2)** clustered proteins at **90% amino-acid identity** (species / close-congener level, $\sim 90\text{–}95\%$ nucleotide ANI) and dropped any contig with **$>10\%$** already-seen 90%-AA clusters—which prunes both conspecific strains and contigs sharing even a single conserved operon, plasmid backbone, or mobile element ($\ge 10\%$ overlap).
- **What to try:**
  - Run `--check` on a 100 Gbp multi-source sample across `--similarity-threshold` $\in \{0.80, 0.50, 0.20, 0.10\}$ ($\approx 99.3\%, 97.8\%, 95.0\%, 92.8\%$ full-window ANI, or $\ge 10\text{–}80\%$ shared segments) to record exact retention curves per data source (especially clinical isolate-heavy AllTheBacteria vs. environmental SPIRE).
  - Compare `Mykra-350M` validation perplexity on **held-out novel taxonomic families** at `0.80` (clonal dedup) vs. `0.20` / `0.10` (OpenGenome2-like species/operon dedup).
  - **Hybrid option:** Use stricter dereplication (`0.20`–`0.50`) on clinical isolate collections (AllTheBacteria, where *S. enterica* / *E. coli* / *S. aureus* have hundreds of thousands of assemblies) and looser (`0.80`) on diverse environmental metagenomes!

---

### 4. Multi-Biome & Source Blending Ratios (`scripts/build_data_blend.py`)
- **Motivation:** Raw byte-proportional concatenation overweights human gut and clinical bacterial isolates relative to marine, soil, freshwater, extreme environments, archaea, and bacteriophages.
- **What to try:**
  - Compare raw token-proportional weights against temperature-smoothed biome weights ($w_i \propto T_i^{0.7}$) built via `scripts/build_data_blend.py`, explicitly tracking validation bits-per-base separately on:
    1. Marine / aquatic metagenomes,
    2. Soil / terrestrial metagenomes,
    3. Host-associated / gut metagenomes,
    4. Archaea, and
    5. Bacteriophages / plasmids.

---

### 5. Reverse-Complement Augmentation vs. Unique Sequence Diversity
- **Motivation:** With `29.6–93.6 Tbp` available, every token spent on `--reverse-complement` displaces a distinct metagenomic contig, yet explicit reverse-complement exposure can help strand symmetry on short runs.
- **What to try:**
  - Run two `Mykra-350M` pilots for the exact same step count (`5B` tokens): one with `--reverse-complement` on a smaller shard set, one without `--reverse-complement` on 2× more unique contigs. Evaluate forward vs. reverse-strand `zero-shot-cds` log-likelihood consistency.

---

### 6. Day-1 JUWELS Booster Systems & Throughput Sweep (50-Step Micro-Runs)
- **What to try before launching the 24h production chain:**
  1. `USE_FSDP=0` (`--use-distributed-optimizer`, default) vs. `USE_FSDP=1` (`--use-custom-fsdp`) on 128 nodes (`512 GPUs`).
  2. `MICRO_BATCH_SIZE=1` (no activation recompute) vs. `MICRO_BATCH_SIZE=2` (selective recompute) at `SEQ_LENGTH=8192`.
  3. Lustre `/p/scratch` stripe count (`lfs setstripe -c 16` vs. `-c 4`) on `.bin` shard directories + checkpoint directories (`--async-save` stall time `<2 s`).
