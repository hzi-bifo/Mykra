# Meta-Evo Data Filtering & Quality Control Pipeline

This document describes **what** reference sequences are excluded during Meta-Evo training shard construction, **how** the streaming filtering pipeline operates step-by-step, and **which parameters** govern each quality-control and containment stage.

---

## 1. What Dataset Is Filtered Out (and What Is Kept)

- **Excluded Reference Set (`eukaryotic_viruses.kidx`):**
  - Built by [`scripts/download_euk_viruses.py`](../scripts/download_euk_viruses.py) directly from **NCBI RefSeq** by querying NCBI Taxonomy ID `10239` (*Viruses*) restricted server-side to **complete genomes infecting eukaryotic hosts**:
    ```bash
    datasets download virus genome taxon 10239 --host Eukaryota --refseq --complete-only --include genome
    ```
    *(A zero-dependency `--backend virushostdb-refseq` fallback is also provided, cross-referencing GenomeNet Virus-Host DB `virushostdb.tsv` against NCBI RefSeq `viral.*.1.genomic.fna.gz` shards and filtering strictly to `Eukaryota` hosts.)*
  - Covers ~10,000–12,000 complete reference viral genomes (~200–350 Mbp raw sequence), logged with SHA-256 checksums in `download_manifest.json`.
  - Multiple `.kidx` indices (for example, `eukaryotic_viruses.kidx` + human/host decontamination `GRCh38` + benchmark holdout genomes) can be combined losslessly via `meta-evo-prep merge-ref`.
- **Retained Metagenomic Diversity:**
  - **Bacteriophages** (*Bacteria*-infecting viruses), **archaeal viruses** (*Archaea*-infecting viruses), and **prokaryotic / environmental metagenomic contigs** are *not* included in the exclusion index and remain intact in the training shards.

---

## 2. How the Filtering Pipeline Works (Step-by-Step)

Implemented bit-for-bit identically in [`rust/src/main.rs`](../rust/src/main.rs) and [`python/meta_evo_prep.py`](../python/meta_evo_prep.py), every FASTA record is streamed and screened **per chunk** before anything is written to Megatron `.bin`/`.idx`:

```mermaid
flowchart TD
    A["Input FASTA / FASTA.gz"] --> B["Step 1: Header Check & Contig Windowing (--chunk-size 8192, --min-chunk-size 1024)"]
    B -->|"< 1,024 bp"| D1["Discard (dropped_short)"]
    B -->|">= 1,024 bp"| C["Step 2: IUPAC -> N Normalization & N-Fraction Filter (--max-n-frac 0.05)"]
    C -->|"> 5% N"| D2["Discard (dropped_n)"]
    C -->|"<= 5% N"| E["Step 3: Canonical 31-mer FracMinHash Sketching (--k 31, --scaled 10)"]
    E --> F["Step 4: Set-Containment Query vs .kidx (--max-ref-containment 0.05)"]
    F -->|"C(W, R) >= tau"| D3["Discard (dropped_ref)"]
    F -->|"C(W, R) < tau"| G["Step 5: uint8 Tokenization + EOD=255 (+ optional --reverse-complement)"]
    G --> H["Megatron MMapIndexedDataset (.bin + .idx)"]
```

1. **FASTA Validation & Contig Windowing (`--chunk-size`, `--exact-chunk-tokens`, `--stride`, `--min-chunk-size`):**
   - Verifies valid FASTA `>` headers on the first non-empty line of every file (rejecting accidental `.fastq` `@` inputs before any corrupt bytes can be written).
   - Slices contigs into windows of $L$ bp (`8,191` bp + 1 `<EOD>` token = `8,192` tokens when `--exact-chunk-tokens` is set; non-overlapping by default, or sliding with `--stride`).
   - Discards any contig or trailing fragment shorter than `--min-chunk-size` (`1,024` bp), recorded in `chunks_dropped_short`.

2. **IUPAC Normalization & Ambiguous-Base Filter (`--max-n-frac`):**
   - Maps standard bases (`A, C, G, T`) to uppercase `uint8` ASCII tokens (`65, 67, 71, 84`; or preserves case when `--no-uppercase` is passed) and normalizes degenerate IUPAC ambiguity codes (`R, Y, S, W, K, M, B, D, H, V, ...`) to `N` (`78`).
   - Discards any window where the fraction of `N` bases exceeds `--max-n-frac` (`0.05`, i.e., $>5\%$ `N`), recorded in `chunks_dropped_n`.

3. **Strand-Invariant Canonical $k$-mer FracMinHash Sketching (`--k`, `--scaled`):**
   - Slides across contiguous `A/C/G/T` runs (`N` resets the rolling window) using 2-bit base packing (`A=0, C=1, G=2, T=3`).
   - For every $k$-mer ($k = 31$), computes both the forward 62-bit integer and reverse-complement integer in $O(1)$ bit shifts, taking the strand-invariant **canonical $k$-mer** $c = \min(\text{fwd}, \text{rev})$ so forward and reverse-complement strands produce identical sketches.
   - Applies a deterministic 64-bit `splitmix64` hash $h(c)$ and retains the $k$-mer in the **FracMinHash** sketch $S$ iff:

$$h(c) \le \left\lfloor \frac{2^{64} - 1}{s} \right\rfloor$$

   - Here $s$ is `--scaled`. With $k = 31$ and $s = 10$ (default for the eukaryotic virus index), $1/10$ of all canonical $31$-mers are sampled (~816 hashes per `8,192` bp chunk), and the entire reference index fits in tens of megabytes in RAM (`SortedKidx`: sorted `u64` array + 65,537-entry 16-bit prefix lookup table for ~2–4 cache-line binary-search probes per query).

4. **Set-Containment Exclusion Decision (`--max-ref-containment`):**
   - Deduplicates the chunk's sampled hashes $S(W)$ and queries them against the reference index $S(R)$ to compute **FracMinHash set containment**:

$$C(W, R) = \frac{|S(W) \cap S(R)|}{|S(W)|}$$

   - If $C(W, R) \ge \tau$ (`--max-ref-containment`), the chunk (and its reverse complement, if `--reverse-complement` is enabled) is discarded before writing (`chunks_dropped_ref`).
   - **Sequence identity sensitivity:** Under uniform substitution, $C \approx \text{ANI}^k$. At $k = 31$:
     - $\tau = 0.05$ (`5%` shared sketch $31$-mers, recommended for strict viral exclusion) catches related sequences down to $\text{ANI} \approx 0.05^{1/31} \approx 90.8\%$ identity across the window, or chimeric contigs where $\ge 5\%$ of the `8,192` bp chunk matches an excluded genome on either strand.
     - $\tau = 0.20$ (`20%`, general CLI default) corresponds to $\approx 94.9\%$ full-window nucleotide identity.

5. **Tokenization & Contig Boundary Isolation (`<EOD> = 255`):**
   - Surviving chunks are written as raw `uint8` bytes (1 byte/bp) terminated by `<EOD> = 255` (`0xFF`), aligned with Megatron-Core's `NullTokenizer` (`--eod-mask-loss --reset-position-ids --reset-attention-mask`) so packed contigs never attend across boundaries.
   - When `--reverse-complement` is enabled, the exact reverse-complement sequence of each surviving chunk (also terminated by `<EOD> = 255`) is emitted immediately after the forward chunk.

---

## 3. Parameter Reference Table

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
| **Augmentation** | `--reverse-complement` | Optional | Appends reverse-complement chunk for each surviving chunk |
| **Tokenization** | `--vocab` | `ascii` (`uint8`, `EOD=255`) | Byte-level single-nucleotide encoding (`A,C,G,T,N` + `0xFF` `<EOD>`) |

---

## 4. Reference Methods Paragraph (for Papers & Grant Reports)

> Raw metagenomic assemblies are streamed and segmented into non-overlapping windows of up to 8,192 nucleotides, discarding contigs or trailing fragments shorter than 1,024 bp and windows containing more than 5% ambiguous (`N` or degenerate IUPAC) bases. To exclude eukaryotic-infecting viral sequences while preserving prokaryotic and bacteriophage diversity, we construct a strand-invariant FracMinHash reference index ($k = 31$, scaling factor $s = 10$) from all complete eukaryotic-host viral reference genomes in NCBI RefSeq (Taxonomy ID 10239, host filter `Eukaryota`). For each candidate metagenomic window $W$, canonical 31-mers are hashed with `splitmix64` at the identical $1/10$ fractional threshold and queried against the sorted reference sketch $S(R)$ to estimate k-mer containment $C(W, R) = |S(W) \cap S(R)| / |S(W)|$; windows with $C(W, R) \ge 0.05$ (corresponding to $\gtrsim 91\%$ average nucleotide identity across the window or $\ge 5\%$ exact chimeric overlap on either strand) are discarded prior to writing the `uint8` Megatron binary shards.
