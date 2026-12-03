#!/usr/bin/env python3
"""
Download Eukaryotic-Infecting Virus Reference Genomes and Build a Mykra Exclusion Index (.kidx).

Designed for Evo-2-style biosafety filtering during Megatron-LM binary dataset preparation:
removes sequences matching eukaryotic-infecting viruses while preserving bacterial, archaeal,
and bacteriophage/prokaryotic-virus sequences.

Two standard, reproducible backends:
  1. `ncbi-datasets` (default, direct NCBI server-side host filter — no phages downloaded):
     - Queries NCBI Datasets directly for Viruses (TaxID 10239) with eukaryotic hosts only:
       `datasets download virus genome taxon 10239 --host Eukaryota --refseq --complete-only --include genome`
     - Also supports `--accessions-file` for custom NCBI Virus portal exports.
  2. `virushostdb-refseq` (optional zero-dependency fallback):
     - Cross-references GenomeNet Virus-Host DB (`virushostdb.tsv`) against NCBI RefSeq Viral
       (`viral.*.1.genomic.fna.gz`) and filters strictly to eukaryotic-host viral accessions.

Automatically builds `<output-dir>/eukaryotic_viruses.kidx` via the Rust CLI (falling back to
Python if not compiled) and writes a full provenance manifest + SHA-256 checksums for grant
and biosafety documentation.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

VIRUSHOSTDB_URL = "https://www.genome.jp/ftp/db/virushostdb/virushostdb.tsv"
NCBI_REFSEQ_VIRAL_DIR_URL = "https://ftp.ncbi.nlm.nih.gov/refseq/release/viral/"
REFSEQ_VIRAL_PATTERN = re.compile(r'href="(viral\.\d+\.1\.genomic\.fna\.gz)"')

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_RUST_BIN = ROOT_DIR / "rust" / "target" / "release" / "mykra-prep"
DEFAULT_PY_BIN = ROOT_DIR / "python" / "mykra_prep.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def download_url(url: str, dest: Path, force: bool = False, retries: int = 4) -> Path:
    """Download a URL with atomic temp rename and exponential retry backoff."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0 and not force:
        print(f"[download] Using cached {dest}")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            print(f"[download] Fetching {url} -> {dest} (attempt {attempt}/{retries})")
            req = urllib.request.Request(url, headers={"User-Agent": "Mykra/0.1 (biosafety-ref-builder)"})
            with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out_f:
                total = resp.headers.get("Content-Length")
                total_bytes = int(total) if total and total.isdigit() else None
                downloaded = 0
                last_log = time.time()
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    downloaded += len(chunk)
                    now = time.time()
                    if now - last_log >= 5.0:
                        if total_bytes:
                            pct = downloaded / total_bytes * 100.0
                            print(f"  ... {downloaded / 1e6:.1f} / {total_bytes / 1e6:.1f} MB ({pct:.1f}%)")
                        else:
                            print(f"  ... {downloaded / 1e6:.1f} MB")
                        last_log = now
            tmp.replace(dest)
            return dest
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise RuntimeError(f"Failed to download {url} after {retries} attempts: {exc}") from exc
            wait = 2 ** attempt
            print(f"[download] Error ({exc}); retrying in {wait}s...", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"Unreachable download failure for {url}")


def discover_ncbi_refseq_viral_files(base_url: str = NCBI_REFSEQ_VIRAL_DIR_URL) -> list[str]:
    """Parse NCBI RefSeq viral FTP index page for all `viral.<N>.1.genomic.fna.gz` shards."""
    req = urllib.request.Request(base_url, headers={"User-Agent": "Mykra/0.1"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        html = resp.read().decode("utf-8", errors="replace")
    found = sorted(set(REFSEQ_VIRAL_PATTERN.findall(html)), key=lambda name: int(name.split(".")[1]))
    if not found:
        raise RuntimeError(f"Could not find any viral.*.1.genomic.fna.gz links at {base_url}")
    return found


def parse_virushostdb(
    tsv_path: Path,
    host_domain: str = "Eukaryota",
) -> tuple[dict[str, dict[str, str]], dict[str, int]]:
    """
    Parse GenomeNet `virushostdb.tsv` and return:
      - mapping of unversioned RefSeq accession -> metadata dict for matching host domain
      - summary counts (rows_total, rows_matching_host, unique_accessions_matching, unique_accessions_other)
    """
    target_lower = host_domain.strip().lower()
    euk_acc_meta: dict[str, dict[str, str]] = {}
    all_acc: set[str] = set()
    rows_total = 0
    rows_matching = 0

    with open(tsv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        if not reader.fieldnames:
            raise ValueError(f"Empty or malformed TSV header in {tsv_path}")

        # Build case-insensitive field lookup
        norm_fields = {f.strip().lower(): f for f in reader.fieldnames}
        col_refseq = norm_fields.get("refseq id")
        col_host_lin = norm_fields.get("host lineage")
        col_host_name = norm_fields.get("host name")
        col_virus_name = norm_fields.get("virus name")
        col_virus_lin = norm_fields.get("virus lineage")
        col_virus_tax = norm_fields.get("virus tax id")

        if not col_refseq or not col_host_lin:
            raise ValueError(
                f"Expected 'refseq id' and 'host lineage' columns in {tsv_path}; found {reader.fieldnames}"
            )

        for row in reader:
            rows_total += 1
            raw_ids = (row.get(col_refseq) or "").strip()
            if not raw_ids:
                continue

            # Segmented viruses have comma-separated RefSeq IDs (e.g. "NC_007373, NC_007372")
            accs = [tok.strip().split(".")[0] for tok in raw_ids.split(",") if tok.strip()]
            if not accs:
                continue
            all_acc.update(accs)

            host_lin = (row.get(col_host_lin) or "").strip()
            # Match host domain anywhere in top/semicolon-delimited lineage (e.g. "Eukaryota; Metazoa; ...")
            ranks = [r.strip().lower() for r in host_lin.split(";") if r.strip()]
            if target_lower in ranks:
                rows_matching += 1
                meta = {
                    "virus_tax_id": (row.get(col_virus_tax) or "").strip() if col_virus_tax else "",
                    "virus_name": (row.get(col_virus_name) or "").strip() if col_virus_name else "",
                    "virus_lineage": (row.get(col_virus_lin) or "").strip() if col_virus_lin else "",
                    "host_name": (row.get(col_host_name) or "").strip() if col_host_name else "",
                    "host_lineage": host_lin,
                }
                for acc in accs:
                    # Keep first seen or append host info if multiple hosts exist
                    if acc not in euk_acc_meta:
                        euk_acc_meta[acc] = meta

    summary = {
        "virushostdb_rows_total": rows_total,
        "virushostdb_rows_matching_host": rows_matching,
        "unique_refseq_accessions_total": len(all_acc),
        "unique_refseq_accessions_matching_host": len(euk_acc_meta),
        "unique_refseq_accessions_non_matching": len(all_acc - set(euk_acc_meta.keys())),
    }
    return euk_acc_meta, summary


def iter_fasta_with_headers(path: Path) -> Iterator[tuple[str, bytes]]:
    """Yield (header_line_without_gt, sequence_bytes) from .fna / .fna.gz."""
    opener = gzip.open if str(path).lower().endswith((".gz", ".bgz")) else open
    header: Optional[str] = None
    chunks: list[bytes] = []
    with opener(path, "rb") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith(b">"):
                if header is not None:
                    yield header, b"".join(chunks)
                header = line[1:].strip().decode("utf-8", errors="replace")
                chunks = []
            elif header is not None:
                cleaned = line.strip()
                if cleaned:
                    chunks.append(cleaned)
        if header is not None:
            yield header, b"".join(chunks)


def filter_refseq_fastas(
    fasta_paths: list[Path],
    target_acc_meta: dict[str, dict[str, str]],
    out_fna_gz: Path,
    out_meta_tsv: Path,
) -> dict[str, int]:
    """Filter RefSeq viral FASTA shards down to matching eukaryotic-host accessions."""
    out_fna_gz.parent.mkdir(parents=True, exist_ok=True)
    scanned_records = 0
    matched_records = 0
    skipped_records = 0
    matched_bp = 0
    matched_acc_seen: set[str] = set()

    with gzip.open(out_fna_gz, "wb", compresslevel=6) as out_gz, open(
        out_meta_tsv, "w", encoding="utf-8", newline=""
    ) as meta_fh:
        mw = csv.writer(meta_fh, delimiter="\t")
        mw.writerow([
            "accession",
            "versioned_id",
            "length_bp",
            "virus_tax_id",
            "virus_name",
            "virus_lineage",
            "host_name",
            "host_lineage",
            "fasta_header",
        ])

        for fp in fasta_paths:
            for header, seq in iter_fasta_with_headers(fp):
                scanned_records += 1
                versioned_id = header.split()[0] if header else ""
                base_acc = versioned_id.split(".")[0]
                meta = target_acc_meta.get(base_acc)
                if meta is None:
                    skipped_records += 1
                    continue

                matched_records += 1
                matched_bp += len(seq)
                matched_acc_seen.add(base_acc)

                # Write wrapped 80-char FASTA record
                out_gz.write(f">{header}\n".encode("utf-8"))
                for i in range(0, len(seq), 80):
                    out_gz.write(seq[i : i + 80])
                    out_gz.write(b"\n")

                mw.writerow([
                    base_acc,
                    versioned_id,
                    len(seq),
                    meta.get("virus_tax_id", ""),
                    meta.get("virus_name", ""),
                    meta.get("virus_lineage", ""),
                    meta.get("host_name", ""),
                    meta.get("host_lineage", ""),
                    header,
                ])

    return {
        "refseq_records_scanned": scanned_records,
        "euk_records_extracted": matched_records,
        "non_euk_records_skipped": skipped_records,
        "unique_euk_accessions_found_in_fasta": len(matched_acc_seen),
        "euk_total_bp": matched_bp,
    }


def download_via_ncbi_datasets(
    out_dir: Path,
    out_fna_gz: Path,
    out_acc_txt: Path,
    host_domain: str = "Eukaryota",
    accessions_file: Optional[Path] = None,
    refseq_only: bool = True,
    complete_only: bool = True,
    datasets_bin: str = "datasets",
    keep_raw: bool = False,
) -> tuple[dict[str, int], list[str]]:
    """
    Download ONLY eukaryotic-host virus genomes directly from NCBI via `datasets` CLI
    (no bacteriophages downloaded) and pack into `out_fna_gz`.
    """
    # Automatically use ./bin/datasets (installed by scripts/setup.sh --install-datasets) if not in PATH
    local_ds = ROOT_DIR / "bin" / "datasets"
    if datasets_bin == "datasets" and shutil.which(datasets_bin) is None and local_ds.is_file():
        datasets_bin = str(local_ds)

    if shutil.which(datasets_bin) is None and not Path(datasets_bin).is_file():
        raise RuntimeError(
            f"NCBI `{datasets_bin}` CLI not found in PATH.\n"
            "Install via: bash scripts/setup.sh --install-datasets\n"
            "Or conda: conda install -c conda-forge ncbi-datasets-cli\n"
            "Or pass `--backend virushostdb-refseq` for a zero-dependency fallback."
        )

    zip_path = out_dir / "ncbi_euk_viruses.zip"
    if accessions_file is not None:
        cmd = [
            datasets_bin,
            "download",
            "virus",
            "genome",
            "accession",
            "--inputfile",
            str(accessions_file),
            "--include",
            "genome",
            "--filename",
            str(zip_path),
        ]
    else:
        # NCBI TaxID 10239 = Viruses; --host Eukaryota filters server-side to eukaryotic-host viruses only
        cmd = [
            datasets_bin,
            "download",
            "virus",
            "genome",
            "taxon",
            "10239",
            "--host",
            host_domain,
            "--include",
            "genome",
            "--filename",
            str(zip_path),
        ]
        if refseq_only:
            cmd.append("--refseq")
        if complete_only:
            cmd.append("--complete-only")

    print(f"[ncbi-datasets] Running: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)

    records = 0
    total_bp = 0
    accessions: list[str] = []
    with zipfile.ZipFile(zip_path, "r") as zf:
        fna_members = [m for m in zf.namelist() if m.endswith(".fna")]
        if not fna_members:
            raise RuntimeError(f"No .fna genome files found inside {zip_path}")
        with gzip.open(out_fna_gz, "wb", compresslevel=6) as out_gz:
            for member in fna_members:
                with zf.open(member, "r") as src:
                    for line in src:
                        if line.startswith(b">"):
                            records += 1
                            hdr = line[1:].strip().decode("utf-8", errors="replace")
                            if hdr:
                                accessions.append(hdr.split()[0].split(".")[0])
                        else:
                            total_bp += len(line.strip())
                        out_gz.write(line)

    if accessions:
        out_acc_txt.write_text("\n".join(sorted(set(accessions))) + "\n", encoding="utf-8")
    if not keep_raw:
        zip_path.unlink(missing_ok=True)

    return (
        {
            "euk_records_extracted": records,
            "unique_euk_accessions_found_in_fasta": len(set(accessions)),
            "euk_total_bp": total_bp,
        },
        cmd,
    )


def resolve_mykra_prep_cmd(engine: str) -> list[str]:
    if engine == "rust":
        if not DEFAULT_RUST_BIN.is_file():
            raise FileNotFoundError(
                f"Rust binary not found at {DEFAULT_RUST_BIN}. Build with: cargo build --release --manifest-path rust/Cargo.toml"
            )
        return [str(DEFAULT_RUST_BIN)]
    if engine == "python":
        return [sys.executable, str(DEFAULT_PY_BIN)]
    # auto: prefer Rust if compiled, fallback to Python
    if DEFAULT_RUST_BIN.is_file():
        return [str(DEFAULT_RUST_BIN)]
    return [sys.executable, str(DEFAULT_PY_BIN)]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download eukaryotic-infecting virus reference genomes and build a Mykra .kidx exclusion index."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="ref_db/eukaryotic_viruses",
        help="Directory for downloaded references, metadata, and .kidx index (default: ref_db/eukaryotic_viruses)",
    )
    parser.add_argument(
        "--backend",
        choices=["virushostdb-refseq", "ncbi-datasets", "auto"],
        default="virushostdb-refseq",
        help=(
            "Download backend: 'virushostdb-refseq' (default: zero-dependency pure Python HTTPS using "
            "curated Virus-Host DB full Eukaryota host lineages x NCBI RefSeq viral.*.1.genomic.fna.gz) "
            "or 'ncbi-datasets' (uses NCBI datasets CLI with accession list / species host filter)"
        ),
    )
    parser.add_argument(
        "--include-genbank",
        action="store_true",
        help="For ncbi-datasets backend: include GenBank genomes in addition to RefSeq",
    )
    parser.add_argument(
        "--include-partial",
        action="store_true",
        help="For ncbi-datasets backend: include partial genomes in addition to complete genomes",
    )
    parser.add_argument(
        "--host-domain",
        type=str,
        default="Eukaryota",
        help="Host taxonomic group in Virus-Host DB lineage to include in exclusion DB (default: Eukaryota)",
    )
    parser.add_argument(
        "--virushostdb-file",
        type=str,
        default=None,
        help="Optional local path to virushostdb.tsv (skips downloading Virus-Host DB; useful on offline compute nodes)",
    )
    parser.add_argument(
        "--refseq-viral-files",
        nargs="+",
        default=None,
        help="Optional local viral.*.1.genomic.fna.gz files (skips NCBI RefSeq FTP download; useful offline)",
    )
    parser.add_argument(
        "--accessions-file",
        type=str,
        default=None,
        help="Optional custom accession list (one per line, e.g. from NCBI Virus portal) for --backend ncbi-datasets",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=31,
        help="K-mer length for .kidx exclusion index (default: 31)",
    )
    parser.add_argument(
        "--scaled",
        type=int,
        default=10,
        help="FracMinHash scale factor for .kidx (default: 10 for high sensitivity on short viral contigs)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=os.cpu_count() or 4,
        help="Threads for building .kidx",
    )
    parser.add_argument(
        "--engine",
        choices=["auto", "rust", "python"],
        default="auto",
        help="mykra-prep engine to build .kidx (default: auto = Rust if compiled, else Python)",
    )
    parser.add_argument(
        "--skip-build-index",
        action="store_true",
        help="Only download & filter FASTA; skip running mykra-prep build-ref",
    )
    parser.add_argument(
        "--keep-raw",
        action="store_true",
        help="Keep raw unfiltered NCBI RefSeq viral.*.1.genomic.fna.gz shards after filtering",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download files even if cached in --output-dir",
    )
    parser.add_argument(
        "--datasets-bin",
        type=str,
        default="datasets",
        help="Path to NCBI datasets CLI binary (only for --backend ncbi-datasets)",
    )

    args = parser.parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"

    out_fna_gz = out_dir / "eukaryotic_viruses.fna.gz"
    out_meta_tsv = out_dir / "eukaryotic_viruses_metadata.tsv"
    out_acc_txt = out_dir / "eukaryotic_viruses_accessions.txt"
    out_kidx = out_dir / "eukaryotic_viruses.kidx"
    out_manifest = out_dir / "download_manifest.json"

    t0 = time.time()
    vhdb_summary: dict[str, int] = {}
    extract_stats: dict[str, int] = {}
    source_urls: list[str] = []
    datasets_cmd_used: Optional[list[str]] = None

    # Resolve backend: default to 'virushostdb-refseq' because NCBI Datasets v2 API (`--host`)
    # does not roll up domain-level host rank 'Eukaryota' (2759) across eukaryotic species.
    backend = args.backend
    if args.virushostdb_file or args.refseq_viral_files:
        backend = "virushostdb-refseq"
    elif backend == "auto":
        backend = "ncbi-datasets" if args.accessions_file else "virushostdb-refseq"

    if backend == "virushostdb-refseq":
        # 1. Obtain Virus-Host DB TSV
        if args.virushostdb_file:
            vhdb_path = Path(args.virushostdb_file)
            if not vhdb_path.is_file():
                raise FileNotFoundError(f"Virus-Host DB file not found: {vhdb_path}")
        else:
            vhdb_path = download_url(VIRUSHOSTDB_URL, raw_dir / "virushostdb.tsv", force=args.force_download)
            source_urls.append(VIRUSHOSTDB_URL)

        target_acc_meta, vhdb_summary = parse_virushostdb(vhdb_path, host_domain=args.host_domain)
        if not target_acc_meta:
            raise RuntimeError(f"No viral RefSeq accessions matched host domain '{args.host_domain}' in {vhdb_path}")

        out_acc_txt.write_text("\n".join(sorted(target_acc_meta.keys())) + "\n", encoding="utf-8")
        print(
            f"[virushostdb] Matched {len(target_acc_meta):,} RefSeq accessions with host '{args.host_domain}' "
            f"(excluding {vhdb_summary['unique_refseq_accessions_non_matching']:,} bacteriophage/other viral accessions)"
        )

        # 2. Obtain NCBI RefSeq Viral genomic FASTA shards
        downloaded_raw: list[Path] = []
        if args.refseq_viral_files:
            refseq_paths = [Path(p) for p in args.refseq_viral_files]
            for rp in refseq_paths:
                if not rp.is_file():
                    raise FileNotFoundError(f"RefSeq viral FASTA not found: {rp}")
        else:
            shard_names = discover_ncbi_refseq_viral_files(NCBI_REFSEQ_VIRAL_DIR_URL)
            print(f"[ncbi-refseq] Discovered {len(shard_names)} RefSeq viral shards: {', '.join(shard_names)}")
            refseq_paths = []
            for sname in shard_names:
                surl = NCBI_REFSEQ_VIRAL_DIR_URL + sname
                source_urls.append(surl)
                local_shard = download_url(surl, raw_dir / sname, force=args.force_download)
                refseq_paths.append(local_shard)
                downloaded_raw.append(local_shard)

        # 3. Filter strictly to eukaryotic-host viruses
        extract_stats = filter_refseq_fastas(refseq_paths, target_acc_meta, out_fna_gz, out_meta_tsv)
        if extract_stats["euk_records_extracted"] == 0:
            raise RuntimeError("0 FASTA records matched the eukaryotic RefSeq accession list!")

        if not args.keep_raw:
            for p in downloaded_raw:
                p.unlink(missing_ok=True)
    else:
        # NCBI Datasets CLI backend:
        # Note: NCBI Datasets v18 `--host` only matches species/organism names (e.g. 'human') and
        # returns 0 genomes for domain-level 'Eukaryota' / taxid 2759. Therefore, when host_domain
        # is 'Eukaryota' (or '2759') and no --accessions-file was given, resolve the Eukaryota
        # accession list from Virus-Host DB first and pass `--inputfile` to `datasets`!
        acc_path: Optional[Path] = None
        if args.accessions_file:
            acc_path = Path(args.accessions_file)
            if not acc_path.is_file():
                raise FileNotFoundError(f"Accessions file not found: {acc_path}")
        elif args.host_domain.lower() in ("eukaryota", "2759"):
            vhdb_path = download_url(VIRUSHOSTDB_URL, raw_dir / "virushostdb.tsv", force=args.force_download)
            source_urls.append(VIRUSHOSTDB_URL)
            target_acc_meta, vhdb_summary = parse_virushostdb(vhdb_path, host_domain="Eukaryota")
            if not target_acc_meta:
                raise RuntimeError(f"No Eukaryota viral accessions found in {vhdb_path}")
            out_acc_txt.write_text("\n".join(sorted(target_acc_meta.keys())) + "\n", encoding="utf-8")
            print(
                f"[virushostdb] Resolved {len(target_acc_meta):,} Eukaryota viral accessions for `datasets download virus genome accession --inputfile`"
            )
            acc_path = out_acc_txt

        extract_stats, datasets_cmd_used = download_via_ncbi_datasets(
            out_dir=out_dir,
            out_fna_gz=out_fna_gz,
            out_acc_txt=out_acc_txt,
            host_domain=args.host_domain,
            accessions_file=acc_path,
            refseq_only=not args.include_genbank,
            complete_only=not args.include_partial,
            datasets_bin=args.datasets_bin,
            keep_raw=args.keep_raw,
        )
        source_urls.append("https://api.ncbi.nlm.nih.gov/datasets/v2/virus/taxon/10239")

    # 4. Build Mykra .kidx exclusion index
    kidx_sha256: Optional[str] = None
    if not args.skip_build_index:
        prep_cmd = resolve_mykra_prep_cmd(args.engine)
        build_cmd = [
            *prep_cmd,
            "build-ref",
            "--input",
            str(out_fna_gz),
            "--output",
            str(out_kidx),
            "--k",
            str(args.k),
            "--scaled",
            str(args.scaled),
            "--threads",
            str(args.threads),
        ]
        print(f"[build-ref] Running: {' '.join(build_cmd)}")
        subprocess.run(build_cmd, check=True)
        subprocess.run([*prep_cmd, "inspect-ref", str(out_kidx)], check=True)
        kidx_sha256 = sha256_file(out_kidx)

    # 5. Write provenance manifest for biosafety & grant documentation
    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "backend": backend,
        "host_domain": args.host_domain,
        "source_urls": source_urls,
        "ncbi_datasets_cmd": datasets_cmd_used,
        "virushostdb_summary": vhdb_summary,
        "extraction_stats": extract_stats,
        "index_params": {"k": args.k, "scaled": args.scaled} if not args.skip_build_index else None,
        "artifacts": {
            "eukaryotic_viruses_fna_gz": str(out_fna_gz),
            "eukaryotic_viruses_fna_gz_sha256": sha256_file(out_fna_gz),
            "eukaryotic_viruses_accessions": str(out_acc_txt),
            "eukaryotic_viruses_metadata_tsv": str(out_meta_tsv) if out_meta_tsv.is_file() else None,
            "eukaryotic_viruses_kidx": str(out_kidx) if kidx_sha256 else None,
            "eukaryotic_viruses_kidx_sha256": kidx_sha256,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[done] Eukaryotic virus exclusion DB ready in {out_dir}/ ({manifest['elapsed_sec']:.1f}s)\n"
        f"  * Filtered FASTA : {out_fna_gz} ({extract_stats.get('euk_records_extracted', 0):,} genomes, {extract_stats.get('euk_total_bp', 0) / 1e6:.2f} Mbp)\n"
        f"  * Exclusion Index: {out_kidx if kidx_sha256 else '(skipped)'}\n"
        f"  * Provenance JSON: {out_manifest}\n\n"
        f"Next step — filter your metagenome during Megatron binary generation:\n"
        f"  ./rust/target/release/mykra-prep prepare \\\n"
        f"    --input-list metagenome_files.txt \\\n"
        f"    --output-prefix out/metagenome_clean \\\n"
        f"    --ref-index {out_kidx} \\\n"
        f"    --max-ref-containment 0.05 \\\n"
        f"    --keep-shards --threads 32"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
