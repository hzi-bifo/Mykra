#!/usr/bin/env python3
"""
Mykra Stratified Holdout Genome & Zero-Leakage Validation/Test Builder.

Builds a publication-grade, taxonomically & ecologically stratified 36-genome
(~104 Mbp) holdout benchmark across 6 strata (18 `val` + 18 `test` completely
disjoint genera, every genome >= 134 kbp so all 6 strata work at 8k, 64k, and 128k):
  1. `host_gut`          — Gut & mucosal commensals (6 phyla, excluding core model organisms)
  2. `marine_aquatic`    — Oligotrophic pelagic & phototrophic marine bacteria (SAR11, cyanobacteria, PUL Bacteroidota)
  3. `soil_bgc`          — Soil & long-operon secondary-metabolite BGC producers (Actinomycetota, Myxococcota, Acidobacteriota)
  4. `extremophile_deep` — Deep-branching hyperthermophiles, Deinococcota, Chlorobiota, Planctomycetota
  5. `archaea`           — Methanogens, halophiles, thermoacidophiles, marine Nitrososphaerota
  6. `bacteriophage`     — Large & jumbo prokaryotic phages (134–280 kbp; dsDNA tailed & cyanophages)

Outputs in `--output-dir` (default: `ref_db/holdout`):
  - `val/<stratum>.fna.gz`, `test/<stratum>.fna.gz`, `val_all.fna.gz`, `test_all.fna.gz`
  - `cds/val_cds.fna.gz`, `cds/test_cds.fna.gz` (ground-truth RefSeq CDSs for `eval_mykra.py zero-shot-cds`)
  - `holdout.kidx` (`k=31, scaled=10` over all val+test genomes)
  - `exclude_all.kidx` (automatically merged with `eukaryotic_viruses.kidx` when available!)
  - `shards/{val,test}_{8k,64k,128k}.{bin,idx}` (ready for Megatron `--valid-data-path` / `--test-data-path`)
  - `holdout_manifest.json` (provenance, SHA-256 checksums, GC%, lengths, and launch flags)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RUST_BIN = ROOT_DIR / "rust" / "target" / "release" / "mykra-prep"
DEFAULT_PY_BIN = ROOT_DIR / "python" / "mykra_prep.py"
NCBI_EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


@dataclass(frozen=True)
class HoldoutGenome:
    accession: str
    split: str          # "val" or "test"
    stratum: str        # ecological / taxonomic group
    phylum_or_group: str
    organism: str


# 36 verified complete NCBI RefSeq chromosomes/genomes (18 val + 18 test, 36 disjoint genera, all >= 134 kbp)
DEFAULT_HOLDOUT_PANEL: tuple[HoldoutGenome, ...] = (
    # 1. Host-associated / Gut (6 phyla; intentionally excludes E. coli / B. subtilis / S. enterica / S. aureus)
    HoldoutGenome("NC_018011.1", "val",  "host_gut", "Bacteroidota",     "Alistipes finegoldii DSM 17242"),
    HoldoutGenome("NC_013165.1", "val",  "host_gut", "Actinomycetota",   "Slackia heliotrinireducens DSM 20476"),
    HoldoutGenome("NC_013192.1", "val",  "host_gut", "Fusobacteriota",   "Leptotrichia buccalis C-1013-b"),
    HoldoutGenome("NC_010644.1", "test", "host_gut", "Elusimicrobiota",  "Elusimicrobium minutum Pei191"),
    HoldoutGenome("NC_013410.1", "test", "host_gut", "Fibrobacterota",   "Fibrobacter succinogenes S85"),
    HoldoutGenome("NC_014150.1", "test", "host_gut", "Spirochaetota",    "Brachyspira murdochii DSM 12563"),

    # 2. Marine & Aquatic (oligotrophic ~30% GC SAR11 through polysaccharide-degrading marine Bacteroidota)
    HoldoutGenome("NC_007205.1", "val",  "marine_aquatic", "Pseudomonadota (SAR11)",  "Candidatus Pelagibacter ubique HTCC1062"),
    HoldoutGenome("NC_005071.1", "val",  "marine_aquatic", "Cyanobacteriota",         "Prochlorococcus marinus MIT 9313"),
    HoldoutGenome("NC_008347.1", "val",  "marine_aquatic", "Pseudomonadota (Alpha)",  "Maricaulis maris MCS10"),
    HoldoutGenome("NC_014010.1", "test", "marine_aquatic", "Pseudomonadota (SAR116)", "Puniceispirillum marinum IMCC1322"),
    HoldoutGenome("NC_005070.1", "test", "marine_aquatic", "Cyanobacteriota",         "Parasynechococcus marenigrum WH 8102"),
    HoldoutGenome("NC_015844.1", "test", "marine_aquatic", "Bacteroidota (Marine)",   "Zobellia galactanivorans DsijT"),

    # 3. Soil & BGC-Rich (5–9 Mbp genomes with giant 30–100 kbp PKS/NRPS biosynthetic gene clusters)
    HoldoutGenome("NC_009142.1", "val",  "soil_bgc", "Actinomycetota",  "Saccharopolyspora erythraea NRRL 2338"),
    HoldoutGenome("NC_012560.1", "val",  "soil_bgc", "Pseudomonadota",  "Azotobacter vinelandii DJ"),
    HoldoutGenome("NC_012489.1", "val",  "soil_bgc", "Gemmatimonadota", "Gemmatimonas aurantiaca T-27"),
    HoldoutGenome("NC_009380.1", "test", "soil_bgc", "Actinomycetota",  "Salinispora tropica CNB-440"),
    HoldoutGenome("NC_008095.1", "test", "soil_bgc", "Myxococcota",     "Myxococcus xanthus DK 1622"),
    HoldoutGenome("NC_012483.1", "test", "soil_bgc", "Acidobacteriota", "Acidobacterium capsulatum ATCC 51196"),

    # 4. Extremophilic & Deep-Branching Bacteria
    HoldoutGenome("NC_000853.1", "val",  "extremophile_deep", "Thermotogota",   "Thermotoga maritima MSB8"),
    HoldoutGenome("NC_001263.1", "val",  "extremophile_deep", "Deinococcota",   "Deinococcus radiodurans R1 chr1"),
    HoldoutGenome("NC_002932.3", "val",  "extremophile_deep", "Chlorobiota",    "Chlorobaculum tepidum TLS"),
    HoldoutGenome("NC_000918.1", "test", "extremophile_deep", "Aquificota",     "Aquifex aeolicus VF5"),
    HoldoutGenome("NC_005027.1", "test", "extremophile_deep", "Planctomycetota","Rhodopirellula baltica SH 1"),
    HoldoutGenome("NC_011661.1", "test", "extremophile_deep", "Dictyoglomota",  "Dictyoglomus turgidum DSM 6724"),

    # 5. Archaea (methanogens, thermoacidophiles, halophiles, ammonia-oxidizing Thaumarchaeota)
    HoldoutGenome("NC_000909.1", "val",  "archaea", "Methanobacteriota", "Methanocaldococcus jannaschii DSM 2661"),
    HoldoutGenome("NC_007181.1", "val",  "archaea", "Thermoproteota",    "Sulfolobus acidocaldarius DSM 639"),
    HoldoutGenome("NC_010085.1", "val",  "archaea", "Nitrososphaerota",  "Nitrosopumilus maritimus SCM1"),
    HoldoutGenome("NC_003413.1", "test", "archaea", "Methanobacteriota", "Pyrococcus furiosus DSM 3638"),
    HoldoutGenome("NC_013967.1", "test", "archaea", "Halobacteriota",    "Haloferax volcanii DS2"),
    HoldoutGenome("NC_000917.1", "test", "archaea", "Halobacteriota",    "Archaeoglobus fulgidus DSM 4304"),

    # 6. Bacteriophages (all >= 134 kbp so 8k, 64k, and 128k context stages all evaluate phages cleanly)
    HoldoutGenome("NC_004629.1", "val",  "bacteriophage", "Caudoviricetes (Jumbo)", "Pseudomonas phage phiKZ"),
    HoldoutGenome("NC_006820.1", "val",  "bacteriophage", "Caudoviricetes (Cyano)", "Synechococcus phage S-PM2"),
    HoldoutGenome("NC_001884.1", "val",  "bacteriophage", "Caudoviricetes",         "Bacillus phage SPBc2"),
    HoldoutGenome("NC_005083.2", "test", "bacteriophage", "Caudoviricetes (Jumbo)", "Vibrio phage KVP40"),
    HoldoutGenome("NC_005260.1", "test", "bacteriophage", "Caudoviricetes (Jumbo)", "Aeromonas phage Aeh1"),
    HoldoutGenome("NC_010811.2", "test", "bacteriophage", "Caudoviricetes (Jumbo)", "Ralstonia phage RSL1"),
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def resolve_mykra_prep_cmd(engine: str) -> list[str]:
    if engine == "rust":
        if not DEFAULT_RUST_BIN.is_file():
            raise FileNotFoundError(
                f"Rust binary not found at {DEFAULT_RUST_BIN}. Build with: cargo build --release --manifest-path rust/Cargo.toml"
            )
        return [str(DEFAULT_RUST_BIN)]
    if engine == "python":
        return [sys.executable, str(DEFAULT_PY_BIN)]
    if DEFAULT_RUST_BIN.is_file():
        return [str(DEFAULT_RUST_BIN)]
    return [sys.executable, str(DEFAULT_PY_BIN)]


def load_panel(panel_tsv: Optional[Path]) -> list[HoldoutGenome]:
    if panel_tsv is None:
        return list(DEFAULT_HOLDOUT_PANEL)
    rows: list[HoldoutGenome] = []
    with panel_tsv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for r in reader:
            split = r["split"].strip().lower()
            if split not in ("val", "test"):
                raise ValueError(f"Invalid split '{split}' in {panel_tsv} (expected 'val' or 'test')")
            rows.append(
                HoldoutGenome(
                    accession=r["accession"].strip(),
                    split=split,
                    stratum=r["stratum"].strip(),
                    phylum_or_group=r.get("phylum_or_group", "custom").strip(),
                    organism=r.get("organism", r["accession"]).strip(),
                )
            )
    if not rows:
        raise ValueError(f"Empty holdout panel in {panel_tsv}")
    return rows


def efetch_ncbi(accessions: list[str], rettype: str, api_key: Optional[str] = None, retries: int = 4) -> str:
    params = {
        "db": "nuccore",
        "id": ",".join(accessions),
        "rettype": rettype,
        "retmode": "text",
    }
    if api_key:
        params["api_key"] = api_key
    url = f"{NCBI_EFETCH_URL}?{urllib.parse.urlencode(params)}"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mykra/0.1 (holdout-benchmark-builder)"})
            with urllib.request.urlopen(req, timeout=120) as resp:
                txt = resp.read().decode("utf-8", errors="replace")
            if rettype == "fasta" and not txt.lstrip().startswith(">"):
                raise RuntimeError(f"Unexpected non-FASTA response for {accessions}: {txt[:120]}")
            return txt
        except Exception as exc:
            if attempt == retries:
                raise RuntimeError(f"Failed NCBI efetch ({rettype}) for {accessions} after {retries} attempts: {exc}") from exc
            wait = 2 ** attempt
            print(f"[efetch] Transient error ({exc}); retrying in {wait}s...", file=sys.stderr)
            time.sleep(wait)
    raise AssertionError("unreachable")


def parse_fasta_records(text: str) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    hdr: Optional[str] = None
    seq_parts: list[str] = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if s.startswith(">"):
            if hdr is not None:
                records.append((hdr, "".join(seq_parts)))
            hdr = s
            seq_parts = []
        elif hdr is not None:
            seq_parts.append(s)
    if hdr is not None:
        records.append((hdr, "".join(seq_parts)))
    return records


def gc_fraction(seq: str) -> float:
    acgt = 0
    gc = 0
    for ch in seq.upper():
        if ch in ("G", "C"):
            gc += 1
            acgt += 1
        elif ch in ("A", "T"):
            acgt += 1
    return (gc / acgt) if acgt > 0 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build Mykra's stratified holdout genome set, merged exclusion .kidx, and Megatron val/test shards."
    )
    ap.add_argument(
        "--output-dir",
        type=str,
        default="ref_db/holdout",
        help="Output directory for holdout FASTAs, CDSs, .kidx, and .bin/.idx shards (default: ref_db/holdout)",
    )
    ap.add_argument(
        "--panel-tsv",
        type=str,
        default=None,
        help="Optional TSV overriding the built-in 36-genome panel (columns: accession, split, stratum, phylum_or_group, organism)",
    )
    ap.add_argument(
        "--offline-fasta-dir",
        type=str,
        default=None,
        help="Optional local directory containing <accession>.fna[.gz] (and optional <accession>_cds.fna[.gz]) for offline builds",
    )
    ap.add_argument(
        "--euk-virus-kidx",
        type=str,
        default="ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx",
        help="Path to eukaryotic_viruses.kidx; if present, automatically merges into <output-dir>/exclude_all.kidx",
    )
    ap.add_argument("--k", type=int, default=31, help="K-mer length for holdout.kidx (default: 31; must match eukaryotic_viruses.kidx)")
    ap.add_argument("--scaled", type=int, default=10, help="FracMinHash scale for holdout.kidx (default: 10; must match eukaryotic_viruses.kidx)")
    ap.add_argument("--threads", type=int, default=os.cpu_count() or 4, help="Worker threads for mykra-prep")
    ap.add_argument("--engine", choices=["auto", "rust", "python"], default="auto", help="mykra-prep engine")
    ap.add_argument("--skip-cds", action="store_true", help="Skip downloading annotated CDS FASTAs")
    ap.add_argument("--skip-shards", action="store_true", help="Only build FASTAs + .kidx; skip Megatron .bin/.idx val/test shard generation")
    ap.add_argument("--force-download", action="store_true", help="Re-download genomes even if cached in raw/")
    ap.add_argument("--ncbi-api-key", type=str, default=os.environ.get("NCBI_API_KEY"), help="Optional NCBI API key for faster rate limits")
    args = ap.parse_args()

    t0 = time.time()
    out_dir = Path(args.output_dir)
    raw_dir = out_dir / "raw"
    cds_dir = out_dir / "cds"
    shards_dir = out_dir / "shards"
    for sub in (out_dir / "val", out_dir / "test", raw_dir, cds_dir, shards_dir):
        sub.mkdir(parents=True, exist_ok=True)

    panel = load_panel(Path(args.panel_tsv) if args.panel_tsv else None)
    offline_dir = Path(args.offline_fasta_dir) if args.offline_fasta_dir else None
    prep_cmd = resolve_mykra_prep_cmd(args.engine)

    # 1. Fetch or load each genome (batched in groups of 4 for polite NCBI E-utilities throughput)
    missing_for_efetch = []
    for g in panel:
        cached_fa = raw_dir / f"{g.accession}.fna.gz"
        if offline_dir is not None:
            continue
        if args.force_download or not cached_fa.is_file() or cached_fa.stat().st_size < 100:
            missing_for_efetch.append(g)

    if missing_for_efetch:
        print(f"[holdout] Downloading {len(missing_for_efetch)} complete RefSeq holdout genomes from NCBI...")
        batch_size = 4
        for i in range(0, len(missing_for_efetch), batch_size):
            batch = missing_for_efetch[i : i + batch_size]
            batch_accs = [g.accession for g in batch]
            print(f"  [{i + 1}-{i + len(batch)}/{len(missing_for_efetch)}] {', '.join(batch_accs)}")
            fa_txt = efetch_ncbi(batch_accs, rettype="fasta", api_key=args.ncbi_api_key)
            recs = parse_fasta_records(fa_txt)
            # Match returned FASTA records back to requested accessions by prefix
            by_acc: dict[str, tuple[str, str]] = {}
            for hdr, seq in recs:
                tok = hdr[1:].split()[0]
                by_acc[tok] = (hdr, seq)
                by_acc[tok.split(".")[0]] = (hdr, seq)
            for g in batch:
                key = g.accession if g.accession in by_acc else g.accession.split(".")[0]
                if key not in by_acc:
                    raise RuntimeError(f"NCBI efetch response did not contain requested accession {g.accession}")
                hdr, seq = by_acc[key]
                with gzip.open(raw_dir / f"{g.accession}.fna.gz", "wt", encoding="utf-8", compresslevel=6) as gz:
                    gz.write(f"{hdr}\n{seq}\n")
            time.sleep(0.4 if not args.ncbi_api_key else 0.15)

    # Also fetch per-genome CDS if cached genomes existed without CDS batches and --skip-cds is False
    if offline_dir is None and not args.skip_cds:
        for split_name in ("val", "test"):
            split_accs = [g.accession for g in panel if g.split == split_name]
            cds_out = cds_dir / f"{split_name}_cds.fna.gz"
            if args.force_download or not cds_out.is_file() or cds_out.stat().st_size < 100:
                print(f"[holdout] Fetching annotated RefSeq CDSs for {split_name} ({len(split_accs)} genomes)...")
                with gzip.open(cds_out, "wt", encoding="utf-8", compresslevel=6) as out_cgz:
                    for i in range(0, len(split_accs), 6):
                        chunk_accs = split_accs[i : i + 6]
                        txt = efetch_ncbi(chunk_accs, rettype="fasta_cds_na", api_key=args.ncbi_api_key)
                        if txt.strip():
                            out_cgz.write(txt if txt.endswith("\n") else txt + "\n")
                        time.sleep(0.4 if not args.ncbi_api_key else 0.15)

    # 2. Assemble per-stratum and combined val/test FASTAs + genome stats
    genome_meta: list[dict] = []
    by_split_stratum: dict[tuple[str, str], list[tuple[str, str]]] = {}
    by_split_all: dict[str, list[tuple[str, str]]] = {"val": [], "test": []}

    for g in panel:
        if offline_dir is not None:
            cand_gz = offline_dir / f"{g.accession}.fna.gz"
            cand_plain = offline_dir / f"{g.accession}.fna"
            if cand_gz.is_file():
                with gzip.open(cand_gz, "rt", encoding="utf-8") as f:
                    recs = parse_fasta_records(f.read())
            elif cand_plain.is_file():
                recs = parse_fasta_records(cand_plain.read_text(encoding="utf-8"))
            else:
                raise FileNotFoundError(f"Missing offline genome for {g.accession} in {offline_dir}")
            if not args.skip_cds:
                cds_cand_gz = offline_dir / f"{g.accession}_cds.fna.gz"
                cds_cand_plain = offline_dir / f"{g.accession}_cds.fna"
                cds_dest = cds_dir / f"{g.split}_cds.fna.gz"
                if cds_cand_gz.is_file() or cds_cand_plain.is_file():
                    raw_cds = (
                        gzip.open(cds_cand_gz, "rt", encoding="utf-8").read()
                        if cds_cand_gz.is_file()
                        else cds_cand_plain.read_text(encoding="utf-8")
                    )
                    with gzip.open(cds_dest, "at", encoding="utf-8") as out_cgz:
                        out_cgz.write(raw_cds if raw_cds.endswith("\n") else raw_cds + "\n")
        else:
            with gzip.open(raw_dir / f"{g.accession}.fna.gz", "rt", encoding="utf-8") as f:
                recs = parse_fasta_records(f.read())

        total_bp = sum(len(s) for _, s in recs)
        gc = gc_fraction("".join(s for _, s in recs))
        tagged_recs = [(f">{g.accession} split={g.split} stratum={g.stratum} {hdr[1:]}", seq) for hdr, seq in recs]
        by_split_stratum.setdefault((g.split, g.stratum), []).extend(tagged_recs)
        by_split_all[g.split].extend(tagged_recs)
        genome_meta.append(
            {
                **asdict(g),
                "bp": total_bp,
                "gc_pct": round(gc * 100.0, 2),
                "contigs": len(recs),
            }
        )

    stratum_files: dict[str, str] = {}
    for (sp, st), recs in sorted(by_split_stratum.items()):
        p = out_dir / sp / f"{st}.fna.gz"
        with gzip.open(p, "wt", encoding="utf-8", compresslevel=6) as gz:
            for h, s in recs:
                gz.write(f"{h}\n{s}\n")
        stratum_files[f"{sp}/{st}"] = str(p)

    val_all_fna = out_dir / "val_all.fna.gz"
    test_all_fna = out_dir / "test_all.fna.gz"
    for sp, dest in (("val", val_all_fna), ("test", test_all_fna)):
        with gzip.open(dest, "wt", encoding="utf-8", compresslevel=6) as gz:
            for h, s in by_split_all[sp]:
                gz.write(f"{h}\n{s}\n")

    # Write human-readable TSV summary of the holdout panel
    panel_summary_tsv = out_dir / "holdout_panel_summary.tsv"
    with panel_summary_tsv.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["accession", "split", "stratum", "phylum_or_group", "organism", "bp", "gc_pct", "contigs"], delimiter="\t")
        w.writeheader()
        w.writerows(genome_meta)

    # 3. Build holdout.kidx (over BOTH val_all and test_all so neither leaks into training!)
    holdout_kidx = out_dir / "holdout.kidx"
    subprocess.run(
        [
            *prep_cmd,
            "build-ref",
            "--input",
            str(val_all_fna),
            str(test_all_fna),
            "--output",
            str(holdout_kidx),
            "--k",
            str(args.k),
            "--scaled",
            str(args.scaled),
            "--threads",
            str(args.threads),
        ],
        check=True,
    )
    subprocess.run([*prep_cmd, "inspect-ref", str(holdout_kidx)], check=True)

    # Merge with eukaryotic_viruses.kidx if available -> exclude_all.kidx!
    euk_kidx = Path(args.euk_virus_kidx) if args.euk_virus_kidx else None
    exclude_all_kidx: Optional[Path] = None
    if euk_kidx is not None and euk_kidx.is_file():
        exclude_all_kidx = out_dir / "exclude_all.kidx"
        subprocess.run(
            [
                *prep_cmd,
                "merge-ref",
                "--input",
                str(euk_kidx),
                str(holdout_kidx),
                "--output",
                str(exclude_all_kidx),
            ],
            check=True,
        )
        subprocess.run([*prep_cmd, "inspect-ref", str(exclude_all_kidx)], check=True)

    # 4. Build Megatron .bin/.idx shards for val and test across 8k, 64k, and 128k
    shard_prefixes: dict[str, str] = {}
    if not args.skip_shards:
        stage_specs = [
            ("8k", 8192, 1024),
            ("64k", 65536, 32768),
            ("128k", 131072, 65536),
        ]
        for sp_name, sp_fna in (("val", val_all_fna), ("test", test_all_fna)):
            for stage_tag, chunk_sz, min_sz in stage_specs:
                pref = shards_dir / f"{sp_name}_{stage_tag}"
                cmd = [
                    *prep_cmd,
                    "prepare",
                    "--input",
                    str(sp_fna),
                    "--output-prefix",
                    str(pref),
                    "--chunk-size",
                    str(chunk_sz),
                    "--exact-chunk-tokens",
                    "--min-chunk-size",
                    str(min_sz),
                    "--max-n-frac",
                    "0.05",
                    "--stats-json",
                    str(shards_dir / f"{sp_name}_{stage_tag}_stats.json"),
                    "--threads",
                    str(args.threads),
                ]
                # Apply eukaryotic-virus safety check to holdout shards too (never holdout.kidx!)
                if euk_kidx is not None and euk_kidx.is_file():
                    cmd.extend(["--ref-index", str(euk_kidx), "--max-ref-containment", "0.05"])
                subprocess.run(cmd, check=True)
                shard_prefixes[f"{sp_name}_{stage_tag}"] = str(pref)

    # 5. Write provenance manifest
    val_bp = sum(m["bp"] for m in genome_meta if m["split"] == "val")
    test_bp = sum(m["bp"] for m in genome_meta if m["split"] == "test")
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "total_genomes": len(genome_meta),
        "val_genomes": sum(1 for m in genome_meta if m["split"] == "val"),
        "test_genomes": sum(1 for m in genome_meta if m["split"] == "test"),
        "val_total_bp": val_bp,
        "test_total_bp": test_bp,
        "kidx_params": {"k": args.k, "scaled": args.scaled},
        "artifacts": {
            "val_all_fna_gz": str(val_all_fna),
            "val_all_sha256": sha256_file(val_all_fna),
            "test_all_fna_gz": str(test_all_fna),
            "test_all_sha256": sha256_file(test_all_fna),
            "holdout_kidx": str(holdout_kidx),
            "holdout_kidx_sha256": sha256_file(holdout_kidx),
            "exclude_all_kidx": str(exclude_all_kidx) if exclude_all_kidx else None,
            "exclude_all_kidx_sha256": sha256_file(exclude_all_kidx) if exclude_all_kidx else None,
            "val_cds_fna_gz": str(cds_dir / "val_cds.fna.gz") if (cds_dir / "val_cds.fna.gz").is_file() else None,
            "test_cds_fna_gz": str(cds_dir / "test_cds.fna.gz") if (cds_dir / "test_cds.fna.gz").is_file() else None,
            "stratum_fastas": stratum_files,
            "megatron_shards": shard_prefixes,
        },
        "genomes": genome_meta,
    }
    manifest_path = out_dir / "holdout_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    ref_to_use = exclude_all_kidx if exclude_all_kidx else holdout_kidx
    print(f"\n[done] Stratified holdout benchmark ready in {out_dir}/ ({elapsed:.1f}s)")
    print(f"  * Val panel      : {manifest['val_genomes']} genomes ({val_bp / 1e6:.2f} Mbp)")
    print(f"  * Test panel     : {manifest['test_genomes']} genomes ({test_bp / 1e6:.2f} Mbp)")
    print(f"  * Holdout .kidx  : {holdout_kidx}")
    if exclude_all_kidx:
        print(f"  * Merged .kidx   : {exclude_all_kidx} (eukaryotic viruses + holdout -> use as --ref-index!)")
    if shard_prefixes:
        print(f"  * Megatron shards: {shards_dir}/{{val,test}}_{{8k,64k,128k}}.{{bin,idx}}")
    print("\nUse during training shard prep (decontaminates training data against BOTH euk viruses + holdout):")
    print(f"  REF_INDEX={ref_to_use} ...")
    print("\nUse during Megatron training (reports zero-leakage validation & test loss in TensorBoard/WandB):")
    print(f"  VALID_DATA_PATH={shards_dir}/val_8k TEST_DATA_PATH={shards_dir}/test_8k ...")


if __name__ == "__main__":
    main()
