#!/usr/bin/env python3
"""
Meta-Evo FASTA -> Megatron-Core MMapIndexedDataset (.bin / .idx) Preprocessor.

Supports:
  - Evo-2 style ASCII byte-level uint8 tokenization (default) or compact 8-token uint8 vocab
  - Multi-core FASTA / FASTA.gz / .bgz streaming with size-balanced worker sharding
  - Input via CLI arguments, directories, and/or --input-list (for 100k+ files on HPC)
  - Optional on-the-fly FracMinHash canonical k-mer set-containment filtering against a reference DB
  - Read-only memory-mapped .kidx loading so multi-core workers share a single RAM allocation
  - Reference index management: build-ref, merge-ref, inspect-ref
  - Optional reverse-complement augmentation (--reverse-complement)
  - Optional sharded output mode (--keep-shards) to avoid merge I/O and 2x disk usage at TB scale
  - Bit-for-bit compatible with the Rust CLI (rust/meta-evo-prep) and NVIDIA Megatron-Core
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

# Megatron-Core MMapIndexedDataset constants
MEGATRON_IDX_MAGIC = b"MMIDIDX\x00\x00"
MEGATRON_IDX_VERSION = 1
MEGATRON_DTYPE_UINT8 = 1
MAX_CHUNK_SIZE = (1 << 31) - 2  # Ensure chunk + optional EOD fits in signed int32

MEGATRON_DTYPE_SIZES = {
    1: 1,  # uint8
    2: 1,  # int8
    3: 2,  # int16
    4: 4,  # int32
    5: 8,  # int64
    6: 8,  # float64
    7: 4,  # float32
    8: 2,  # uint16
}

# Reference K-mer index (.kidx) constants
KIDX_MAGIC = b"MEKIDX01"
KIDX_HEADER_BYTES = 25  # 8B magic + 1B k + 8B scaled + 8B count
BLOOM_MAGIC = b"MYKRABF1"
BLOOM_HEADER_BYTES = 25
_BLOOM_SHIFTS = np.array([0, 6, 12, 18, 24, 30, 36, 42], dtype=np.uint64)
U64_MAX = (1 << 64) - 1

# Window size (bp) for bounded-memory vectorized k-mer extraction in Python
KMER_WINDOW_BP = 524_288

# Whitespace bytes stripped from FASTA sequence lines
_WS_BYTES = b" \t\r\n\x0b\x0c"

# Reverse-complement lookup table on raw ASCII DNA bytes
_REVCOMP_LUT = np.arange(256, dtype=np.uint8)
for _src, _dst in [
    (b"A", b"T"), (b"T", b"A"), (b"C", b"G"), (b"G", b"C"),
    (b"a", b"t"), (b"t", b"a"), (b"c", b"g"), (b"g", b"c"),
]:
    _REVCOMP_LUT[_src[0]] = _dst[0]

# 2-bit encoding LUT for k-mer hashing: A=0, C=1, G=2, T=3, invalid=255
_BASE2BIT = np.full(256, 255, dtype=np.uint8)
for _c, _v in [(b"A", 0), (b"a", 0), (b"C", 1), (b"c", 1), (b"G", 2), (b"g", 2), (b"T", 3), (b"t", 3)]:
    _BASE2BIT[_c[0]] = _v


def _build_lut(vocab: str, uppercase: bool) -> tuple[np.ndarray, int, int]:
    """Return (256-byte uint8 lookup table, eod_token, n_token)."""
    lut = np.full(256, ord("N") if vocab == "ascii" else 7, dtype=np.uint8)
    if vocab == "ascii":
        # EOD = 255 (0xFF) matches Megatron-Core NullTokenizer(vocab_size=256).eod == 255,
        # enabling --eod-mask-loss, --reset-position-ids, and --reset-attention-mask across contigs!
        eod_token = 255
        n_token = ord("N")
        if uppercase:
            for b in b"ACGTN":
                lut[b] = b
            for low, up in zip(b"acgtn", b"ACGTN"):
                lut[low] = up
        else:
            for b in b"ACGTNacgtn":
                lut[b] = b
        return lut, eod_token, n_token
    elif vocab == "compact":
        # PAD=0, BOS=1, EOD=2, A=3, C=4, G=5, T=6, N=7
        eod_token = 2
        n_token = 7
        mapping = {
            ord("A"): 3, ord("a"): 3,
            ord("C"): 4, ord("c"): 4,
            ord("G"): 5, ord("g"): 5,
            ord("T"): 6, ord("t"): 6,
            ord("N"): 7, ord("n"): 7,
        }
        for k, v in mapping.items():
            lut[k] = v
        return lut, eod_token, n_token
    else:
        raise ValueError(f"Unknown vocab: {vocab}")


def _splitmix64_vec(x: np.ndarray) -> np.ndarray:
    """Vectorized SplitMix64 on uint64 numpy array (matches Rust implementation)."""
    with np.errstate(over="ignore"):
        z = (x + np.uint64(0x9E3779B97F4A7C15)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)).astype(np.uint64)
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)).astype(np.uint64)
        z = (z ^ (z >> np.uint64(31))).astype(np.uint64)
    return z


def _extract_kmers_window(codes: np.ndarray, k: int, max_hash: np.uint64) -> np.ndarray:
    n = codes.size
    if n < k:
        return np.empty(0, dtype=np.uint64)

    invalid = (codes == 255).astype(np.int32)
    csum = np.empty(n + 1, dtype=np.int32)
    csum[0] = 0
    np.cumsum(invalid, out=csum[1:])
    valid_windows = (csum[k:] - csum[:-k]) == 0
    if not np.any(valid_windows):
        return np.empty(0, dtype=np.uint64)

    codes64 = codes.astype(np.uint64)
    comp64 = (np.uint64(3) - codes64) & np.uint64(3)

    num_kmers = n - k + 1
    fwd = np.zeros(num_kmers, dtype=np.uint64)
    rev = np.zeros(num_kmers, dtype=np.uint64)
    for i in range(k):
        shift_fwd = np.uint64(2 * (k - 1 - i))
        shift_rev = np.uint64(2 * i)
        fwd |= (codes64[i : i + num_kmers] & np.uint64(3)) << shift_fwd
        rev |= comp64[i : i + num_kmers] << shift_rev

    canonical = np.minimum(fwd[valid_windows], rev[valid_windows])
    hashes = _splitmix64_vec(canonical)
    return hashes[hashes <= max_hash]


def extract_fracminhash_kmers(seq_bytes: bytes, k: int, scaled: int) -> np.ndarray:
    """
    Extract unique sorted FracMinHash canonical k-mer hashes from raw ASCII DNA bytes.
    Processes long sequences in bounded-memory overlapping windows.
    """
    n = len(seq_bytes)
    if n < k or k < 1 or k > 31 or scaled < 1:
        return np.empty(0, dtype=np.uint64)

    arr = np.frombuffer(seq_bytes, dtype=np.uint8)
    codes = _BASE2BIT[arr]
    max_hash = np.uint64(U64_MAX // scaled)

    if n <= KMER_WINDOW_BP:
        h = _extract_kmers_window(codes, k, max_hash)
        return np.unique(h) if h.size > 0 else h

    parts: list[np.ndarray] = []
    step = KMER_WINDOW_BP - (k - 1)
    pos = 0
    while pos < n:
        end = min(pos + KMER_WINDOW_BP, n)
        h = _extract_kmers_window(codes[pos:end], k, max_hash)
        if h.size > 0:
            parts.append(h)
        if end == n:
            break
        pos += step

    if not parts:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(parts))


def _walk_fasta_dir(root: Path, valid_exts: tuple[str, ...], out: list[str]) -> None:
    """Recursively collect FASTA files (following file symlinks, skipping directory symlinks to prevent loops)."""
    entries = sorted(root.iterdir(), key=lambda e: str(e))
    for entry in entries:
        if entry.is_symlink():
            # Follow symlinks to regular files, never recurse into symlinked directories
            if entry.is_file() and entry.name.lower().endswith(valid_exts):
                out.append(str(entry))
        elif entry.is_dir():
            _walk_fasta_dir(entry, valid_exts, out)
        elif entry.is_file() and entry.name.lower().endswith(valid_exts):
            out.append(str(entry))


def resolve_inputs(inputs: Optional[list[str]], input_list: Optional[str], exts: Optional[tuple[str, ...]] = None) -> list[str]:
    """Collect input paths from --input and/or --input-list (expanding directories safely)."""
    raw_paths: list[Path] = []
    if inputs:
        for p in inputs:
            raw_paths.append(Path(p))
    if input_list:
        with open(input_list, "r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                raw_paths.append(Path(s))

    valid_exts = exts or (
        ".fa", ".fna", ".fasta",
        ".fa.gz", ".fna.gz", ".fasta.gz",
        ".fa.bgz", ".fna.bgz", ".fasta.bgz",
    )
    resolved: list[str] = []
    for p in raw_paths:
        if not p.exists():
            raise FileNotFoundError(f"Input path does not exist: {p}")
        if p.is_dir():
            dir_files: list[str] = []
            _walk_fasta_dir(p, valid_exts, dir_files)
            dir_files.sort()
            resolved.extend(dir_files)
        else:
            resolved.append(str(p))

    if not resolved:
        raise ValueError("No input files provided.")
    return resolved


def balance_shards(paths: list[str], num_shards: int) -> list[list[str]]:
    """
    Deterministic LPT (Longest Processing Time) bin-packing by file size.
    Identical algorithm to Rust implementation for bit-for-bit parity.
    """
    items = [(os.path.getsize(p), p) for p in paths]
    items.sort(key=lambda x: (-x[0], x[1]))

    shards: list[list[str]] = [[] for _ in range(num_shards)]
    loads = [0] * num_shards
    for size, p in items:
        best = 0
        best_load = loads[0]
        for idx in range(1, num_shards):
            if loads[idx] < best_load:
                best_load = loads[idx]
                best = idx
        shards[best].append(p)
        loads[best] += size
    return shards


def iter_fasta_records(path: Path) -> Iterator[bytes]:
    """
    Stream sequence bytes from a .fa/.fna/.fasta or .gz/.bgz FASTA file.
    Rejects non-FASTA files (e.g. FASTQ starting with '@') on the first non-empty line.
    """
    lower = str(path).lower()
    opener = gzip.open if (lower.endswith(".gz") or lower.endswith(".bgz")) else open
    in_record = False
    chunks: list[bytes] = []
    with opener(path, "rb") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith(b">"):
                if in_record:
                    yield b"".join(chunks)
                in_record = True
                chunks = []
            elif in_record:
                cleaned = line.translate(None, _WS_BYTES)
                if cleaned:
                    chunks.append(cleaned)
            else:
                stripped = line.lstrip(_WS_BYTES)
                if not stripped or stripped.startswith(b";"):
                    continue
                raise ValueError(
                    f"Invalid FASTA format in {path}: expected '>' header on first non-empty line, "
                    f"got byte {stripped[0]:#x} ({chr(stripped[0]) if 32 <= stripped[0] < 127 else '?'!r})"
                )
        if in_record:
            yield b"".join(chunks)


def save_kidx(path: Path, k: int, scaled: int, hashes: np.ndarray) -> None:
    unique_sorted = np.unique(hashes.astype(np.uint64, copy=False)).astype("<u8", copy=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(KIDX_MAGIC)
        f.write(struct.pack("<BQQ", k, scaled, len(unique_sorted)))
        f.write(unique_sorted.tobytes())


def load_kidx(path: Path, mmap_mode: bool = True) -> tuple[int, int, np.ndarray]:
    """Load .kidx header and return (k, scaled, little-endian uint64 array or read-only memmap)."""
    file_size = path.stat().st_size
    if file_size < KIDX_HEADER_BYTES:
        raise ValueError(f"Truncated .kidx file {path}: {file_size} bytes < {KIDX_HEADER_BYTES}")

    with open(path, "rb") as f:
        magic = f.read(8)
        if magic != KIDX_MAGIC:
            raise ValueError(f"Invalid kidx magic in {path}: {magic!r}")
        hdr = f.read(17)
        k, scaled, count = struct.unpack("<BQQ", hdr)
        if not (1 <= k <= 31) or scaled < 1:
            raise ValueError(f"Invalid kidx parameters in {path}: k={k}, scaled={scaled}")
        expected_size = KIDX_HEADER_BYTES + count * 8
        if file_size != expected_size:
            raise ValueError(
                f"Corrupted kidx size in {path}: expected {expected_size} bytes for count={count}, got {file_size}"
            )
        if count == 0:
            return k, scaled, np.empty(0, dtype="<u8")
        if not mmap_mode:
            raw = f.read(count * 8)
            return k, scaled, np.frombuffer(raw, dtype="<u8").copy()

    hashes = np.memmap(path, dtype="<u8", mode="r", offset=KIDX_HEADER_BYTES, shape=(count,))
    return k, scaled, hashes


def _build_ref_worker(args: tuple[list[str], int, int]) -> np.ndarray:
    paths, k, scaled = args
    all_hashes: list[np.ndarray] = []
    for path_str in paths:
        for seq in iter_fasta_records(Path(path_str)):
            h = extract_fracminhash_kmers(seq, k, scaled)
            if h.size > 0:
                all_hashes.append(h)
    if not all_hashes:
        return np.empty(0, dtype=np.uint64)
    return np.unique(np.concatenate(all_hashes))


def cmd_build_ref(args: argparse.Namespace) -> None:
    if not (1 <= args.k <= 31):
        raise ValueError(f"--k must be between 1 and 31, got {args.k}")
    if args.scaled < 1:
        raise ValueError(f"--scaled must be >= 1, got {args.scaled}")
    if args.threads < 1:
        raise ValueError(f"--threads must be >= 1, got {args.threads}")

    t0 = time.time()
    paths = resolve_inputs(args.input, args.input_list)
    workers = min(args.threads, len(paths))
    shards = balance_shards(paths, workers)
    work = [(shard, args.k, args.scaled) for shard in shards]

    collected: list[np.ndarray] = []
    if workers == 1:
        h = _build_ref_worker(work[0])
        if h.size > 0:
            collected.append(h)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for h in ex.map(_build_ref_worker, work):
                if h.size > 0:
                    collected.append(h)

    merged = np.unique(np.concatenate(collected)) if collected else np.empty(0, dtype=np.uint64)
    save_kidx(Path(args.output), args.k, args.scaled, merged)
    dt = time.time() - t0
    print(
        f"[build-ref] Built {args.output}: k={args.k}, scaled={args.scaled}, "
        f"unique_hashes={len(merged):,} from {len(paths)} files in {dt:.2f}s"
    )


def cmd_merge_ref(args: argparse.Namespace) -> None:
    t0 = time.time()
    paths = resolve_inputs(args.input, args.input_list, exts=(".kidx",))
    ref_k: Optional[int] = None
    ref_scaled: Optional[int] = None
    arrays: list[np.ndarray] = []

    for p in paths:
        k, scaled, hashes = load_kidx(Path(p), mmap_mode=False)
        if ref_k is None:
            ref_k, ref_scaled = k, scaled
        elif (k, scaled) != (ref_k, ref_scaled):
            raise ValueError(
                f"Cannot merge incompatible .kidx {p}: got (k={k}, scaled={scaled}), "
                f"expected (k={ref_k}, scaled={ref_scaled})"
            )
        if hashes.size > 0:
            arrays.append(hashes.astype(np.uint64, copy=False))

    assert ref_k is not None and ref_scaled is not None
    merged = np.unique(np.concatenate(arrays)) if arrays else np.empty(0, dtype=np.uint64)
    save_kidx(Path(args.output), ref_k, ref_scaled, merged)
    dt = time.time() - t0
    print(
        f"[merge-ref] Merged {len(paths)} indices -> {args.output}: "
        f"k={ref_k}, scaled={ref_scaled}, unique_hashes={len(merged):,} in {dt:.2f}s"
    )


def cmd_inspect_ref(args: argparse.Namespace) -> None:
    path = Path(args.path)
    k, scaled, hashes = load_kidx(path, mmap_mode=True)
    n = int(hashes.size)
    sorted_unique_ok = bool(n <= 1 or np.all(hashes[1:] > hashes[:-1]))
    file_size = path.stat().st_size
    approx_bp = n * scaled
    print(
        f"Meta-Evo Reference K-mer Index: {path}\n"
        f"  k={k}, scaled={scaled}, unique_hashes={n:,}\n"
        f"  file_bytes={file_size:,}, sorted_unique_ok={sorted_unique_ok}\n"
        f"  approx_unique_ref_bp={approx_bp:,} (~{approx_bp / 1e9:.3f} Gbp)"
    )
    if not sorted_unique_ok:
        sys.exit(1)


def write_megatron_idx(idx_path: Path, seq_lengths: list[int]) -> None:
    """Write Megatron-Core MMapIndexedDataset .idx file for uint8 sequences."""
    n_seq = len(seq_lengths)
    lengths_arr = np.asarray(seq_lengths, dtype="<i4")
    pointers_arr = np.zeros(n_seq, dtype="<i8")
    if n_seq > 1:
        np.cumsum(lengths_arr[:-1].astype(np.int64), out=pointers_arr[1:])
    doc_indices = np.arange(n_seq + 1, dtype="<i8")

    with open(idx_path, "wb") as f:
        f.write(MEGATRON_IDX_MAGIC)
        f.write(struct.pack("<Q", MEGATRON_IDX_VERSION))
        f.write(struct.pack("<B", MEGATRON_DTYPE_UINT8))
        f.write(struct.pack("<Q", n_seq))
        f.write(struct.pack("<Q", len(doc_indices)))
        f.write(lengths_arr.tobytes())
        f.write(pointers_arr.tobytes())
        f.write(doc_indices.tobytes())


def _is_ref_match(
    chunk_bytes: bytes,
    ref_hashes: np.ndarray,
    k: int,
    scaled: int,
    max_ref_containment: float,
) -> tuple[bool, np.ndarray]:
    """Return `(is_match, extracted_unique_hashes)` for chunk FracMinHash set-containment."""
    h = extract_fracminhash_kmers(chunk_bytes, k, scaled)
    if h.size == 0:
        return False, h
    idx = np.searchsorted(ref_hashes, h)
    in_bounds = idx < ref_hashes.size
    hits = int(np.sum(ref_hashes[idx[in_bounds]] == h[in_bounds]))
    if hits == 0:
        return False, h
    return (float(hits) / float(h.size)) >= max_ref_containment, h


class BlockedBloomFilter:
    """64-byte cache-line blocked Bloom filter (`8 x uint64` per block), bit-for-bit identical to Rust."""

    def __init__(self, k: int, scaled: int, num_blocks: int, words: np.ndarray) -> None:
        self.k = k
        self.scaled = scaled
        self.num_blocks = num_blocks
        # shape: (num_blocks, 8), dtype='<u8'
        self.words = words

    @classmethod
    def new_mb(cls, k: int, scaled: int, size_mb: int) -> "BlockedBloomFilter":
        nbytes = max(1, int(size_mb)) * 1024 * 1024
        num_blocks = max(1, nbytes // 64)
        words = np.zeros((num_blocks, 8), dtype="<u8")
        return cls(k, scaled, num_blocks, words)

    @classmethod
    def load_metadata_and_words(cls, path: Path) -> "BlockedBloomFilter":
        st = path.stat()
        if st.st_size < BLOOM_HEADER_BYTES:
            raise ValueError(f"Truncated Bloom filter file: {path}")
        with open(path, "rb") as f:
            magic = f.read(8)
            if magic != BLOOM_MAGIC:
                raise ValueError(f"Invalid Bloom filter magic in {path}: {magic!r}")
            hdr = f.read(17)
            k, scaled, num_blocks = struct.unpack("<BQQ", hdr)
            if k < 1 or k > 31 or scaled < 1 or num_blocks < 1:
                raise ValueError(f"Invalid Bloom header in {path}")
            expected = BLOOM_HEADER_BYTES + num_blocks * 64
            if st.st_size != expected:
                raise ValueError(f"Corrupted Bloom size in {path}: expected {expected}, got {st.st_size}")
            words = np.frombuffer(f.read(num_blocks * 64), dtype="<u8").reshape((num_blocks, 8)).copy()
        return cls(int(k), int(scaled), int(num_blocks), words)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            f.write(BLOOM_MAGIC)
            f.write(struct.pack("<BQQ", self.k, self.scaled, self.num_blocks))
            f.write(np.ascontiguousarray(self.words, dtype="<u8").tobytes())

    def check_or_insert(self, hashes: np.ndarray, threshold: float) -> bool:
        if hashes.size == 0:
            return False
        with np.errstate(over="ignore"):
            m1 = _splitmix64_vec(hashes ^ np.uint64(0xD6E8FEB86659FD93))
            m2 = _splitmix64_vec(m1)
        blocks = (m1 % np.uint64(self.num_blocks)).astype(np.intp)
        masks = np.uint64(1) << ((m2[:, None] >> _BLOOM_SHIFTS[None, :]) & np.uint64(63))
        present = np.all((self.words[blocks] & masks) == masks, axis=1)
        hits = int(np.count_nonzero(present))
        if hits > 0 and (float(hits) / float(hashes.size)) >= threshold:
            return True
        np.bitwise_or.at(self.words, blocks, masks)
        return False


def _prepare_worker(
    worker_id: int,
    file_paths: list[str],
    shard_bin_path: str,
    shard_idx_path: Optional[str],
    chunk_size: int,
    stride: int,
    min_chunk_size: int,
    max_n_frac: float,
    vocab: str,
    uppercase: bool,
    append_eod: bool,
    reverse_complement: bool,
    ref_index_path: Optional[str],
    max_ref_containment: float,
    bloom_spec: Optional[tuple[Optional[str], int, int, int, float]] = None,
    local_bloom: Optional[BlockedBloomFilter] = None,
) -> tuple[int, str, list[int], dict[str, int]]:
    lut, eod_token, n_token = _build_lut(vocab, uppercase)
    ref_hashes = None
    ref_k = 31
    ref_scaled = 100
    if ref_index_path is not None:
        ref_k, ref_scaled, ref_hashes = load_kidx(Path(ref_index_path), mmap_mode=True)

    shm_handle: Optional[SharedMemory] = None
    bf: Optional[BlockedBloomFilter] = local_bloom
    sim_threshold = 0.80
    if bf is None and bloom_spec is not None:
        shm_name, bk, bscaled, bblocks, sim_threshold = bloom_spec
        if shm_name is not None:
            shm_handle = SharedMemory(name=shm_name, create=False)
            words = np.ndarray((bblocks, 8), dtype="<u8", buffer=shm_handle.buf)
            bf = BlockedBloomFilter(bk, bscaled, bblocks, words)
    elif bloom_spec is not None:
        sim_threshold = bloom_spec[4]

    seq_lengths: list[int] = []
    stats = {
        "records": 0,
        "chunks_written": 0,
        "chunks_dropped_short": 0,
        "chunks_dropped_n": 0,
        "chunks_dropped_ref": 0,
        "chunks_dropped_similar": 0,
        "tokens_written": 0,
    }
    eod_byte = bytes([eod_token])

    try:
        with open(shard_bin_path, "wb") as bin_f:
            for p in file_paths:
                for seq in iter_fasta_records(Path(p)):
                    stats["records"] += 1
                    seq_len = len(seq)
                    if seq_len < min_chunk_size:
                        stats["chunks_dropped_short"] += 1
                        continue

                    pos = 0
                    while pos < seq_len:
                        end = min(pos + chunk_size, seq_len)
                        chunk = seq[pos:end]
                        if len(chunk) < min_chunk_size:
                            stats["chunks_dropped_short"] += 1
                            break

                        chunk_arr = np.frombuffer(chunk, dtype=np.uint8)
                        tokens = lut[chunk_arr]
                        n_frac = float(np.count_nonzero(tokens == n_token)) / float(len(tokens))
                        if n_frac > max_n_frac:
                            stats["chunks_dropped_n"] += 1
                        else:
                            dropped_ref = False
                            ref_extracted_h: Optional[np.ndarray] = None
                            if ref_hashes is not None and ref_hashes.size > 0:
                                dropped_ref, ref_extracted_h = _is_ref_match(
                                    chunk, ref_hashes, ref_k, ref_scaled, max_ref_containment
                                )
                            if dropped_ref:
                                stats["chunks_dropped_ref"] += 1
                            else:
                                dropped_sim = False
                                if bf is not None:
                                    if ref_extracted_h is not None and bf.k == ref_k and bf.scaled >= ref_scaled:
                                        max_b = np.uint64(U64_MAX // bf.scaled)
                                        cut = int(np.searchsorted(ref_extracted_h, max_b, side="right"))
                                        d_hashes = ref_extracted_h[:cut]
                                    else:
                                        d_hashes = extract_fracminhash_kmers(chunk, bf.k, bf.scaled)
                                    if bf.check_or_insert(d_hashes, sim_threshold):
                                        dropped_sim = True

                                if dropped_sim:
                                    stats["chunks_dropped_similar"] += 1
                                else:
                                    bin_f.write(tokens.tobytes())
                                    tlen = len(tokens)
                                    if append_eod:
                                        bin_f.write(eod_byte)
                                        tlen += 1
                                    seq_lengths.append(tlen)
                                    stats["chunks_written"] += 1
                                    stats["tokens_written"] += tlen

                                    if reverse_complement:
                                        rc_tokens = lut[_REVCOMP_LUT[chunk_arr[::-1]]]
                                        bin_f.write(rc_tokens.tobytes())
                                        if append_eod:
                                            bin_f.write(eod_byte)
                                        seq_lengths.append(tlen)
                                        stats["chunks_written"] += 1
                                        stats["tokens_written"] += tlen

                        if end == seq_len:
                            break
                        pos += stride
    finally:
        if shm_handle is not None:
            shm_handle.close()

    if shard_idx_path is not None:
        if seq_lengths:
            write_megatron_idx(Path(shard_idx_path), seq_lengths)
        else:
            # Do not leave un-mmappable 0-byte shard files on disk
            Path(shard_bin_path).unlink(missing_ok=True)

    return worker_id, shard_bin_path, seq_lengths, stats


def _validate_prepare_args(args: argparse.Namespace) -> None:
    if not args.check and not args.output_prefix:
        raise ValueError("--output-prefix is required (unless running with --check)")
    if not (1 <= args.chunk_size <= MAX_CHUNK_SIZE):
        raise ValueError(f"--chunk-size must be in [1, {MAX_CHUNK_SIZE}]")
    if args.min_chunk_size < 1:
        raise ValueError("--min-chunk-size must be >= 1")
    if args.min_chunk_size > args.chunk_size:
        raise ValueError("--min-chunk-size cannot exceed --chunk-size")
    if args.stride is not None and args.stride < 1:
        raise ValueError("--stride must be >= 1")
    if not (0.0 <= args.max_n_frac <= 1.0):
        raise ValueError("--max-n-frac must be in [0.0, 1.0]")
    if not (0.0 <= args.max_ref_containment <= 1.0):
        raise ValueError("--max-ref-containment must be in [0.0, 1.0]")
    if not (0.0 < args.similarity_threshold <= 1.0):
        raise ValueError("--similarity-threshold must be in (0.0, 1.0]")
    if args.dedup_scaled < 1 or args.dedup_bloom_mb < 1:
        raise ValueError("--dedup-scaled and --dedup-bloom-mb must be >= 1")
    if args.threads < 1:
        raise ValueError("--threads must be >= 1")
    if args.check_sample_mb < 1:
        raise ValueError("--check-sample-mb must be >= 1")
    if args.ref_index is not None:
        ref_path = Path(args.ref_index)
        if not ref_path.is_file():
            raise FileNotFoundError(f"Reference index not found: {args.ref_index}")
        # Validate header/size up front before spawning workers
        load_kidx(ref_path, mmap_mode=True)


def _fmt_duration(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60.0:.1f}m"
    if seconds < 86400:
        return f"{seconds / 3600.0:.2f}h"
    return f"{seconds / 86400.0:.2f}d ({seconds / 3600.0:.1f}h)"


def _fmt_bytes(num_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB", "PB"]
    val = float(num_bytes)
    for u in units:
        if val < 1024.0 or u == units[-1]:
            return f"{val:.2f} {u}"
        val /= 1024.0
    return f"{val:.2f} PB"


def _sample_fasta_bounded(path: Path, max_seq_bytes: int) -> tuple[list[bytes], int, int]:
    """
    Read up to `max_seq_bytes` of sequence from `path`.
    Returns (records, disk_bytes_consumed, seq_bytes_read).
    """
    file_size = path.stat().st_size
    lower = str(path).lower()
    is_gz = lower.endswith(".gz") or lower.endswith(".bgz")

    records: list[bytes] = []
    chunks: list[bytes] = []
    in_record = False
    seq_read = 0
    hit_limit = False

    with open(path, "rb") as raw_fh:
        fh = gzip.GzipFile(fileobj=raw_fh, mode="rb") if is_gz else raw_fh
        try:
            for line in fh:
                if not line:
                    continue
                if line.startswith(b">"):
                    if in_record:
                        records.append(b"".join(chunks))
                    in_record = True
                    chunks = []
                    if seq_read >= max_seq_bytes:
                        hit_limit = True
                        break
                elif in_record:
                    cleaned = line.translate(None, _WS_BYTES)
                    if cleaned:
                        take = min(len(cleaned), max_seq_bytes - seq_read)
                        if take > 0:
                            chunks.append(cleaned[:take])
                            seq_read += take
                        if seq_read >= max_seq_bytes:
                            records.append(b"".join(chunks))
                            in_record = False
                            hit_limit = True
                            break
                else:
                    stripped = line.lstrip(_WS_BYTES)
                    if not stripped or stripped.startswith(b";"):
                        continue
                    raise ValueError(
                        f"Invalid FASTA format in {path}: expected '>' header on first non-empty line"
                    )
            if in_record and not hit_limit:
                records.append(b"".join(chunks))
            consumed = raw_fh.tell() if hit_limit else file_size
        finally:
            if is_gz:
                fh.close()

    return records, max(1, min(consumed, file_size)) if file_size > 0 else 0, seq_read


def _check_mem_worker(
    args_tuple: tuple[
        list[bytes],
        int,
        int,
        int,
        float,
        str,
        bool,
        bool,
        bool,
        Optional[str],
        float,
        Optional[tuple[int, int, int, Optional[str], float]],
    ]
) -> dict[str, int]:
    (
        records,
        chunk_size,
        stride,
        min_chunk_size,
        max_n_frac,
        vocab,
        uppercase,
        append_eod,
        reverse_complement,
        ref_index_path,
        max_ref_containment,
        dedup_cfg,
    ) = args_tuple
    lut, _, n_token = _build_lut(vocab, uppercase)
    ref_hashes = None
    ref_k = 31
    ref_scaled = 100
    if ref_index_path is not None:
        ref_k, ref_scaled, ref_hashes = load_kidx(Path(ref_index_path), mmap_mode=True)

    bf: Optional[BlockedBloomFilter] = None
    sim_threshold = 0.80
    if dedup_cfg is not None:
        dk, dscaled, dmb, load_bf_p, sim_threshold = dedup_cfg
        if load_bf_p is not None:
            bf = BlockedBloomFilter.load_metadata_and_words(Path(load_bf_p))
        else:
            bf = BlockedBloomFilter.new_mb(dk, dscaled, dmb)

    st = {
        "records": 0,
        "chunks_written": 0,
        "chunks_dropped_short": 0,
        "chunks_dropped_n": 0,
        "chunks_dropped_ref": 0,
        "chunks_dropped_similar": 0,
        "tokens_written": 0,
    }
    for seq in records:
        st["records"] += 1
        seq_len = len(seq)
        if seq_len < min_chunk_size:
            st["chunks_dropped_short"] += 1
            continue
        pos = 0
        while pos < seq_len:
            end = min(pos + chunk_size, seq_len)
            chunk = seq[pos:end]
            if len(chunk) < min_chunk_size:
                st["chunks_dropped_short"] += 1
                break
            chunk_arr = np.frombuffer(chunk, dtype=np.uint8)
            tokens = lut[chunk_arr]
            n_frac = float(np.count_nonzero(tokens == n_token)) / float(len(tokens))
            if n_frac > max_n_frac:
                st["chunks_dropped_n"] += 1
            else:
                dropped_ref = False
                ref_extracted_h: Optional[np.ndarray] = None
                if ref_hashes is not None and ref_hashes.size > 0:
                    dropped_ref, ref_extracted_h = _is_ref_match(
                        chunk, ref_hashes, ref_k, ref_scaled, max_ref_containment
                    )
                if dropped_ref:
                    st["chunks_dropped_ref"] += 1
                else:
                    dropped_sim = False
                    if bf is not None:
                        if ref_extracted_h is not None and bf.k == ref_k and bf.scaled >= ref_scaled:
                            max_b = np.uint64(U64_MAX // bf.scaled)
                            cut = int(np.searchsorted(ref_extracted_h, max_b, side="right"))
                            d_hashes = ref_extracted_h[:cut]
                        else:
                            d_hashes = extract_fracminhash_kmers(chunk, bf.k, bf.scaled)
                        if bf.check_or_insert(d_hashes, sim_threshold):
                            dropped_sim = True
                    if dropped_sim:
                        st["chunks_dropped_similar"] += 1
                    else:
                        tlen = len(tokens) + (1 if append_eod else 0)
                        st["chunks_written"] += 1
                        st["tokens_written"] += tlen
                        if reverse_complement:
                            _ = lut[_REVCOMP_LUT[chunk_arr[::-1]]]
                            st["chunks_written"] += 1
                            st["tokens_written"] += tlen
            if end == seq_len:
                break
            pos += stride
    return st


def _thread_ladder(max_threads: int) -> list[int]:
    pts = [1]
    t = 2
    while t < max_threads:
        pts.append(t)
        t *= 2
    if max_threads not in pts:
        pts.append(max_threads)
    return pts


FILE_SIZE_BUCKETS = [
    ("<100KB", 0, 100 * 1024),
    ("100KB-1MB", 100 * 1024, 1024 * 1024),
    ("1MB-10MB", 1024 * 1024, 10 * 1024 * 1024),
    ("10MB-100MB", 10 * 1024 * 1024, 100 * 1024 * 1024),
    ("100MB-1GB", 100 * 1024 * 1024, 1024 * 1024 * 1024),
    (">=1GB", 1024 * 1024 * 1024, 1 << 62),
]


def _compute_contig_stats(records: list[bytes]) -> tuple[int, int, int, int]:
    """Return (min_bp, median_bp, n50_bp, max_bp) across sampled FASTA records."""
    lengths = sorted((len(r) for r in records if len(r) > 0), reverse=True)
    if not lengths:
        return 0, 0, 0, 0
    total = sum(lengths)
    half = total / 2.0
    acc = 0
    n50 = lengths[-1]
    for l in lengths:
        acc += l
        if acc >= half:
            n50 = l
            break
    median = lengths[len(lengths) // 2]
    return lengths[-1], median, n50, lengths[0]


def _render_check_html(report: dict) -> str:
    inv = report["inventory"]
    qual = report["sample_quality"]
    tp = report["throughput"]
    series = report["projection_series"]
    scaling = report["thread_scaling"]
    fhist = inv["file_size_histogram"]

    # Chart 1: End-to-End vs Compute vs Disk Throughput (SVG)
    tp_items = [
        ("E2E Pipeline (No Filter)", tp["mb_s_no_filter"], "#2563eb"),
        ("E2E Pipeline (With Filter)", tp["mb_s_with_filter"], "#7c3aed"),
        ("In-Memory Compute (Filter)", tp["compute_mb_s_with_filter"], "#6366f1"),
        ("Target Disk Write", tp["disk_write_mb_s"], "#059669"),
    ]
    max_tp = max(max(v for _, v, _ in tp_items), 1.0)
    tp_bars_svg = []
    for idx, (label, val, color) in enumerate(tp_items):
        y = 20 + idx * 44
        w = max(4.0, (val / max_tp) * 310.0)
        tp_bars_svg.append(
            f'<text x="175" y="{y + 18}" text-anchor="end" fill="#334155" font-size="12.5" font-weight="600">{label}</text>'
            f'<rect x="186" y="{y}" width="{w:.1f}" height="26" rx="5" fill="{color}"/>'
            f'<text x="{194 + w:.1f}" y="{y + 18}" fill="#0f172a" font-size="12.5" font-weight="700">{val:,.1f} MB/s</text>'
        )

    # Chart 2: Dataset-Calibrated Runtime Projections
    max_sec = max(max(max(r["no_filter_sec"], r["with_filter_sec"]) for r in series), 1e-3)
    proj_bars_svg = []
    for idx, r in enumerate(series):
        y = 16 + idx * 52
        s_no = r["no_filter_sec"]
        s_wf = r["with_filter_sec"]
        w_no = max(4.0, (s_no / max_sec) * 275.0)
        w_wf = max(4.0, (s_wf / max_sec) * 275.0)
        proj_bars_svg.append(
            f'<text x="155" y="{y + 20}" text-anchor="end" fill="#334155" font-size="12" font-weight="600">{r["label"]}</text>'
            f'<rect x="166" y="{y}" width="{w_no:.1f}" height="17" rx="3" fill="#2563eb"/>'
            f'<text x="{173 + w_no:.1f}" y="{y + 13}" fill="#1e293b" font-size="11.5">{_fmt_duration(s_no)} (no filter)</text>'
            f'<rect x="166" y="{y + 20}" width="{w_wf:.1f}" height="17" rx="3" fill="#7c3aed"/>'
            f'<text x="{173 + w_wf:.1f}" y="{y + 33}" fill="#1e293b" font-size="11.5">{_fmt_duration(s_wf)} (with filter)</text>'
        )

    # Chart 3: Thread scaling polyline SVG
    max_sc_tp = max(max(max(p["mb_s_no_filter"], p["mb_s_with_filter"]) for p in scaling), 1.0)
    n_pts = len(scaling)
    pts_no, pts_wf, x_labels = [], [], []
    for idx, p in enumerate(scaling):
        x = 70.0 + (idx / max(1, n_pts - 1)) * 440.0 if n_pts > 1 else 290.0
        y_no = 190.0 - (p["mb_s_no_filter"] / max_sc_tp) * 145.0
        y_wf = 190.0 - (p["mb_s_with_filter"] / max_sc_tp) * 145.0
        pts_no.append((x, y_no, p["mb_s_no_filter"]))
        pts_wf.append((x, y_wf, p["mb_s_with_filter"]))
        x_labels.append(f'<text x="{x:.1f}" y="212" text-anchor="middle" fill="#475569" font-size="12">{p["threads"]}T</text>')

    poly_no = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_no)
    poly_wf = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts_wf)
    dots_svg = []
    for x, y, v in pts_no:
        dots_svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#2563eb"/><text x="{x:.1f}" y="{y - 8:.1f}" text-anchor="middle" fill="#1d4ed8" font-size="11">{v:.0f}</text>')
    for x, y, v in pts_wf:
        dots_svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="#7c3aed"/><text x="{x:.1f}" y="{y + 15:.1f}" text-anchor="middle" fill="#6d28d9" font-size="11">{v:.0f}</text>')

    # Chart 4: Chunk fate stacked bar
    tot_chunks = max(1, qual["chunks_evaluated"])
    fate_parts = [
        ("Kept", qual["chunks_kept_primary"], "#10b981"),
        ("Dropped (Ref)", qual["chunks_dropped_ref"], "#ef4444"),
        ("Dropped (Similar)", qual["chunks_dropped_similar"], "#ec4899"),
        ("Dropped (High N)", qual["chunks_dropped_n"], "#f59e0b"),
        ("Dropped (Short)", qual["chunks_dropped_short"], "#94a3b8"),
    ]
    cur_x = 20.0
    fate_rects, fate_legend = [], []
    for idx, (lbl, cnt, col) in enumerate(fate_parts):
        pct = (cnt / tot_chunks) * 100.0
        w = (cnt / tot_chunks) * 520.0
        if w > 0.5:
            fate_rects.append(f'<rect x="{cur_x:.1f}" y="22" width="{w:.1f}" height="30" fill="{col}"/>')
            cur_x += w
        lx = 20 + (idx % 2) * 270
        ly = 78 + (idx // 2) * 24
        fate_legend.append(
            f'<rect x="{lx}" y="{ly - 11}" width="12" height="12" rx="2" fill="{col}"/>'
            f'<text x="{lx + 18}" y="{ly}" fill="#334155" font-size="12.5">{lbl}: {cnt:,} ({pct:.1f}%)</text>'
        )

    # Chart 5: Inspected Folder File-Size Distribution Histogram
    max_b_files = max(max(b["file_count"] for b in fhist), 1)
    hist_bars = []
    for idx, b in enumerate(fhist):
        x = 45 + idx * 84
        h = (b["file_count"] / max_b_files) * 110.0 if b["file_count"] > 0 else 0.0
        y = 145.0 - h
        hist_bars.append(
            f'<rect x="{x}" y="{y:.1f}" width="54" height="{max(h, 2.0) if b["file_count"] > 0 else 0.0:.1f}" rx="4" fill="#0ea5e9"/>'
            f'<text x="{x + 27}" y="{y - 6:.1f}" text-anchor="middle" fill="#0f172a" font-size="11" font-weight="600">{b["file_count"]:,}</text>'
            f'<text x="{x + 27}" y="162" text-anchor="middle" fill="#475569" font-size="11">{b["bucket"]}</text>'
            f'<text x="{x + 27}" y="176" text-anchor="middle" fill="#64748b" font-size="10">{b["share_of_bytes_pct"]:.0f}% bytes</text>'
        )

    table_rows = []
    for r in series:
        table_rows.append(
            f'<tr>'
            f'<td><strong>{r["label"]}</strong></td>'
            f'<td>{_fmt_bytes(r["input_disk_bytes"])}</td>'
            f'<td>{_fmt_bytes(r["raw_bp"])} ({r["raw_bp"] / 1e9:,.2f} Gbp)</td>'
            f'<td>{_fmt_bytes(r["est_output_bin_bytes"])}</td>'
            f'<td><strong>{_fmt_duration(r["no_filter_sec"])}</strong></td>'
            f'<td><strong>{_fmt_duration(r["with_filter_sec"])}</strong></td>'
            f'<td>{_fmt_duration(r["merge_copy_sec"])}</td>'
            f'</tr>'
        )

    p_ds = report["projections"]["dataset"]
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>Meta-Evo Dataset Inspection &amp; Runtime Projection Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .sub {{ color: #475569; font-size: 14px; margin-bottom: 22px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}
  .kpi .lbl {{ color: #64748b; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }}
  .kpi .note {{ color: #475569; font-size: 12px; margin-top: 4px; }}
  .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 22px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #1e293b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #e2e8f0; }}
  th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #ede9fe; color: #5b21b6; font-weight: 600; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Meta-Evo Inspected Dataset &amp; Runtime Projection Report</h1>
  <div class="sub">Engine: <strong>{report["engine"]}</strong> &bull; Threads: <strong>{tp["threads"]}</strong> &bull; Chunk Size: <strong>{report["config"]["chunk_size"]:,} bp</strong> &bull; Ref Index: <span class="badge">{tp["ref_filter_mode"]}</span></div>

  <div class="kpis">
    <div class="kpi">
      <div class="lbl">Inspected Folder Footprint</div>
      <div class="val">{_fmt_bytes(inv["total_disk_bytes"])}</div>
      <div class="note">{inv["total_files"]:,} files ({inv["gz_byte_share_pct"]:.1f}% compressed .gz/.bgz bytes)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Extrapolated Folder Sequence</div>
      <div class="val">{inv["est_total_bp"] / 1e9:,.2f} Gbp</div>
      <div class="note">{inv["seq_bp_per_disk_byte"]:.2f} bp / disk byte (N50: {qual["contig_n50_bp"]:,} bp)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Measured E2E Speed (No / Filter)</div>
      <div class="val">{tp["mb_s_no_filter"]:,.0f} / {tp["mb_s_with_filter"]:,.0f} MB/s</div>
      <div class="note">Real file+gzip+disk benchmark ({tp["filter_overhead_pct"]:+.1f}% filter cost)</div>
    </div>
    <div class="kpi">
      <div class="lbl">Inspected Dataset ETA</div>
      <div class="val">{_fmt_duration(p_ds["no_filter_sec"])} &rarr; {_fmt_duration(p_ds["with_filter_sec"])}</div>
      <div class="note">Est. .bin: {_fmt_bytes(p_ds["est_output_bin_bytes"])} (keep {qual["keep_rate_pct"]:.1f}%)</div>
    </div>
  </div>

  <div class="grid">
    <div class="card" style="margin-bottom:0">
      <h2>1. End-to-End Throughput on Sampled Files ({tp["threads"]} Threads)</h2>
      <svg viewBox="0 0 580 200" width="100%">{''.join(tp_bars_svg)}</svg>
    </div>
    <div class="card" style="margin-bottom:0">
      <h2>2. Dataset-Calibrated Runtime Projections (Using Folder Profile)</h2>
      <svg viewBox="0 0 580 228" width="100%">{''.join(proj_bars_svg)}</svg>
    </div>
    <div class="card" style="margin-bottom:0">
      <h2>3. Multi-Core Strong Scaling Curve (MB/s vs. Threads)</h2>
      <svg viewBox="0 0 560 228" width="100%">
        <line x1="60" y1="190" x2="525" y2="190" stroke="#cbd5e1" stroke-width="1"/>
        <line x1="60" y1="35" x2="60" y2="190" stroke="#cbd5e1" stroke-width="1"/>
        <polyline fill="none" stroke="#2563eb" stroke-width="2.5" points="{poly_no}"/>
        <polyline fill="none" stroke="#7c3aed" stroke-width="2.5" stroke-dasharray="5,3" points="{poly_wf}"/>
        {''.join(dots_svg)}
        {''.join(x_labels)}
        <rect x="310" y="10" width="12" height="4" fill="#2563eb"/><text x="327" y="15" font-size="11" fill="#334155">No Filter</text>
        <rect x="405" y="10" width="12" height="4" fill="#7c3aed"/><text x="422" y="15" font-size="11" fill="#334155">With Ref Filter</text>
      </svg>
    </div>
    <div class="card" style="margin-bottom:0">
      <h2>4. Sampled Chunk Fate &amp; Contig Structure ({qual["sample_bp"] / 1e6:,.1f} Mbp)</h2>
      <svg viewBox="0 0 560 142" width="100%">
        <rect x="20" y="22" width="520" height="30" rx="5" fill="#f1f5f9"/>
        {''.join(fate_rects)}
        {''.join(fate_legend)}
      </svg>
      <div style="font-size:12.5px;color:#475569;margin-top:4px;">
        Contig N50: <strong>{qual["contig_n50_bp"]:,} bp</strong> (median {qual["median_contig_bp"]:,} bp, max {qual["max_contig_bp"]:,} bp) &bull; GC: <strong>{qual["gc_pct"]:.2f}%</strong> &bull; N: <strong>{qual["n_pct"]:.3f}%</strong>
      </div>
    </div>
  </div>

  <div class="card">
    <h2>5. Inspected Folder File-Size Distribution ({inv["total_files"]:,} files)</h2>
    <svg viewBox="0 0 560 186" width="100%">
      <line x1="35" y1="145" x2="545" y2="145" stroke="#cbd5e1" stroke-width="1"/>
      {''.join(hist_bars)}
    </svg>
  </div>

  <div class="card">
    <h2>Dataset-Calibrated Runtime &amp; Storage Table (Using Inspected Folder Mix: {inv["seq_bp_per_disk_byte"]:.2f} bp/disk-byte, {qual["keep_rate_pct"]:.1f}% keep)</h2>
    <table>
      <thead>
        <tr>
          <th>Scenario</th>
          <th>Input Disk Size</th>
          <th>Raw Sequence (bp)</th>
          <th>Est. Megatron .bin</th>
          <th>ETA (No Filter)</th>
          <th>ETA (With Ref Filter)</th>
          <th>Merge Copy ({'OFF' if report['config']['keep_shards'] else 'ON'})</th>
        </tr>
      </thead>
      <tbody>
        {''.join(table_rows)}
      </tbody>
    </table>
  </div>
</div>
</body>
</html>
"""


def _render_check_markdown(report: dict) -> str:
    inv = report["inventory"]
    qual = report["sample_quality"]
    tp = report["throughput"]
    series = report["projection_series"]
    scaling = report["thread_scaling"]

    t_labels = ", ".join(f'"{p["threads"]}T"' for p in scaling)
    t_no = ", ".join(f'{p["mb_s_no_filter"]:.1f}' for p in scaling)
    t_wf = ", ".join(f'{p["mb_s_with_filter"]:.1f}' for p in scaling)
    max_y = max(10.0, round(max(p["mb_s_no_filter"] for p in scaling) * 1.15, 0))

    s_labels = ", ".join(f'"{r["label"]}"' for r in series)
    s_no_h = ", ".join(f'{r["no_filter_sec"] / 3600.0:.3f}' for r in series)
    s_wf_h = ", ".join(f'{r["with_filter_sec"] / 3600.0:.3f}' for r in series)
    max_h = max(0.05, round(max(max(r["no_filter_sec"], r["with_filter_sec"]) / 3600.0 for r in series) * 1.15, 3))

    rows_md = "\n".join(
        f'| **{r["label"]}** | {_fmt_bytes(r["input_disk_bytes"])} | {_fmt_bytes(r["raw_bp"])} ({r["raw_bp"] / 1e9:,.2f} Gbp) | '
        f'{_fmt_bytes(r["est_output_bin_bytes"])} | **{ _fmt_duration(r["no_filter_sec"]) }** | **{ _fmt_duration(r["with_filter_sec"]) }** |'
        for r in series
    )

    return f"""# Meta-Evo Inspected Dataset & Runtime Projection Report

- **Engine:** `{report["engine"]}` (`{tp["threads"]}` threads)
- **Reference Filter Mode:** `{tp["ref_filter_mode"]}`
- **Inspected Folder Footprint:** `{_fmt_bytes(inv["total_disk_bytes"])}` across `{inv["total_files"]:,}` files (`{inv["gz_files"]:,}` `.gz/.bgz` = `{inv["gz_byte_share_pct"]:.1f}%` of disk bytes; measured `.gz` expansion `{inv["gz_expansion_ratio"]:.2f}x`; overall `{inv["seq_bp_per_disk_byte"]:.2f}` sequence bp per input disk byte)
- **Extrapolated Sequence in Folder:** `{inv["est_total_bp"] / 1e9:,.2f} Gbp` (`{_fmt_bytes(inv["est_total_bp"])}`)
- **Sampled Contig & Sequence Profile (`{qual["sample_bp"] / 1e6:,.2f} Mbp`):** Contig N50 `{qual["contig_n50_bp"]:,} bp` (median `{qual["median_contig_bp"]:,} bp`, max `{qual["max_contig_bp"]:,} bp`), GC `{qual["gc_pct"]:.2f}%`, N `{qual["n_pct"]:.3f}%`, Keep rate `{qual["keep_rate_pct"]:.1f}%`
- **Measured End-to-End Speed (File+Gzip+Write):** `{tp["mb_s_no_filter"]:,.1f} MB/s` (no filter) vs. `{tp["mb_s_with_filter"]:,.1f} MB/s` (with filter)

## Dataset-Calibrated Projections ({tp["threads"]} Threads)

All scale rows below use **this inspected folder's exact compression mix (`{inv["seq_bp_per_disk_byte"]:.2f}` bp/disk-byte), chunk keep-rate (`{qual["keep_rate_pct"]:.1f}%`), and end-to-end file/gzip/disk throughput**:

| Scenario | Input Disk | Raw Sequence | Est. `.bin` Output | ETA (No Filter) | ETA (With Filter) |
| :--- | :--- | :--- | :--- | :--- | :--- |
{rows_md}

## Multi-Core Throughput Scaling (MB/s)

```mermaid
xychart-beta
    title "Multi-Core Throughput Scaling (MB/s)"
    x-axis [{t_labels}]
    y-axis "Throughput (MB/s)" 0 --> {max_y}
    bar [{t_no}]
    line [{t_wf}]
```

## Dataset-Calibrated Processing Time (Hours)

```mermaid
xychart-beta
    title "Estimated Processing Time Based on Inspected Dataset Profile (Hours)"
    x-axis [{s_labels}]
    y-axis "Hours" 0 --> {max_h}
    bar [{s_no_h}]
    bar [{s_wf_h}]
```
"""


def _write_check_csvs(csv_dir: Path, report: dict) -> list[Path]:
    """Write raw backing CSV tables for every chart and summary panel (ready for grant figures)."""
    csv_dir.mkdir(parents=True, exist_ok=True)
    eng = report["engine"]
    cfg = report["config"]
    inv = report["inventory"]
    qual = report["sample_quality"]
    tp = report["throughput"]
    scaling = report["thread_scaling"]
    series = report["projection_series"]

    written: list[Path] = []

    # 1. throughput_summary.csv (Chart 1)
    p1 = csv_dir / "throughput_summary.csv"
    with open(p1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["engine", "threads", "metric", "throughput_mb_s", "disk_input_mb_s", "filter_overhead_pct", "ref_filter_mode"])
        w.writerow([eng, tp["threads"], "e2e_without_ref_filter", f"{tp['mb_s_no_filter']:.2f}", f"{tp['disk_in_mb_s_no_filter']:.2f}", "0.00", tp["ref_filter_mode"]])
        w.writerow([eng, tp["threads"], "e2e_with_ref_filter", f"{tp['mb_s_with_filter']:.2f}", f"{tp['disk_in_mb_s_with_filter']:.2f}", f"{tp['filter_overhead_pct']:.2f}", tp["ref_filter_mode"]])
        w.writerow([eng, tp["threads"], "compute_without_ref_filter", f"{tp['compute_mb_s_no_filter']:.2f}", "", "0.00", tp["ref_filter_mode"]])
        w.writerow([eng, tp["threads"], "compute_with_ref_filter", f"{tp['compute_mb_s_with_filter']:.2f}", "", "", tp["ref_filter_mode"]])
        w.writerow([eng, tp["threads"], "target_disk_write", f"{tp['disk_write_mb_s']:.2f}", "", "", tp["ref_filter_mode"]])
    written.append(p1)

    # 2. runtime_projections.csv (Chart 2 & Table — calibrated to inspected folder profile)
    p2 = csv_dir / "runtime_projections.csv"
    with open(p2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "engine", "threads", "scenario_id", "scenario_label",
            "input_disk_bytes", "input_disk_gb", "raw_bp", "raw_gb",
            "est_output_bin_bytes", "est_output_bin_gb", "keep_shards",
            "merge_copy_sec", "merge_copy_hours",
            "eta_no_filter_sec", "eta_no_filter_hours",
            "eta_with_filter_sec", "eta_with_filter_hours",
        ])
        for pr in series:
            w.writerow([
                eng,
                tp["threads"],
                pr["id"],
                pr["label"],
                pr["input_disk_bytes"],
                f"{pr['input_disk_bytes'] / 1e9:.4f}",
                pr["raw_bp"],
                f"{pr['raw_bp'] / 1e9:.4f}",
                pr["est_output_bin_bytes"],
                f"{pr['est_output_bin_bytes'] / 1e9:.4f}",
                str(cfg["keep_shards"]).lower(),
                f"{pr['merge_copy_sec']:.2f}",
                f"{pr['merge_copy_sec'] / 3600.0:.6f}",
                f"{pr['no_filter_sec']:.2f}",
                f"{pr['no_filter_sec'] / 3600.0:.6f}",
                f"{pr['with_filter_sec']:.2f}",
                f"{pr['with_filter_sec'] / 3600.0:.6f}",
            ])
    written.append(p2)

    # 3. thread_scaling.csv (Chart 3)
    p3 = csv_dir / "thread_scaling.csv"
    base_no = max(scaling[0]["mb_s_no_filter"], 1e-6)
    base_wf = max(scaling[0]["mb_s_with_filter"], 1e-6)
    with open(p3, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "engine", "threads", "mb_s_no_filter", "mb_s_with_filter",
            "speedup_no_filter_vs_1t", "speedup_with_filter_vs_1t",
            "parallel_efficiency_no_filter", "parallel_efficiency_with_filter",
        ])
        for s in scaling:
            t = s["threads"]
            sp_no = s["mb_s_no_filter"] / base_no
            sp_wf = s["mb_s_with_filter"] / base_wf
            w.writerow([
                eng,
                t,
                f"{s['mb_s_no_filter']:.2f}",
                f"{s['mb_s_with_filter']:.2f}",
                f"{sp_no:.4f}",
                f"{sp_wf:.4f}",
                f"{sp_no / t:.4f}",
                f"{sp_wf / t:.4f}",
            ])
    written.append(p3)

    # 4. sample_chunk_fate.csv (Chart 4 + contig N50)
    p4 = csv_dir / "sample_chunk_fate.csv"
    tot_c = max(1, qual["chunks_evaluated"])
    with open(p4, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "category", "chunk_count", "fraction", "percent",
            "sample_bp", "sample_records", "contig_n50_bp", "median_contig_bp", "max_contig_bp",
            "gc_pct", "n_pct",
        ])
        for cat, cnt in [
            ("kept", qual["chunks_kept_primary"]),
            ("dropped_ref", qual["chunks_dropped_ref"]),
            ("dropped_similar", qual["chunks_dropped_similar"]),
            ("dropped_high_n", qual["chunks_dropped_n"]),
            ("dropped_short", qual["chunks_dropped_short"]),
        ]:
            frac = cnt / tot_c
            w.writerow([
                cat,
                cnt,
                f"{frac:.6f}",
                f"{frac * 100.0:.2f}",
                qual["sample_bp"],
                qual["sample_records"],
                qual["contig_n50_bp"],
                qual["median_contig_bp"],
                qual["max_contig_bp"],
                f"{qual['gc_pct']:.3f}",
                f"{qual['n_pct']:.4f}",
            ])
    written.append(p4)

    # 5. file_size_distribution.csv (Chart 5: Folder File-Size Histogram)
    p5 = csv_dir / "file_size_distribution.csv"
    with open(p5, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["bucket", "file_count", "total_disk_bytes", "total_disk_gb", "share_of_bytes_pct"])
        for b in inv["file_size_histogram"]:
            w.writerow([
                b["bucket"],
                b["file_count"],
                b["total_disk_bytes"],
                f"{b['total_disk_bytes'] / 1e9:.6f}",
                f"{b['share_of_bytes_pct']:.2f}",
            ])
    written.append(p5)

    # 6. dataset_inventory.csv (Dataset & config metadata table)
    p6 = csv_dir / "dataset_inventory.csv"
    with open(p6, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "total_files", "gz_files", "plain_files",
            "total_disk_bytes", "total_disk_gb", "gz_disk_bytes", "plain_disk_bytes",
            "gz_byte_share_pct", "gz_expansion_ratio", "seq_bp_per_disk_byte",
            "est_total_bp", "est_total_gbp", "contig_n50_bp",
            "chunk_size_bp", "exact_chunk_tokens", "min_chunk_size_bp",
            "max_n_frac", "max_ref_containment", "reverse_complement", "vocab",
        ])
        w.writerow([
            inv["total_files"],
            inv["gz_files"],
            inv["plain_files"],
            inv["total_disk_bytes"],
            f"{inv['total_disk_bytes'] / 1e9:.4f}",
            inv["gz_disk_bytes"],
            inv["plain_disk_bytes"],
            f"{inv['gz_byte_share_pct']:.2f}",
            f"{inv['gz_expansion_ratio']:.3f}",
            f"{inv['seq_bp_per_disk_byte']:.4f}",
            inv["est_total_bp"],
            f"{inv['est_total_bp'] / 1e9:.4f}",
            qual["contig_n50_bp"],
            cfg["chunk_size"],
            str(cfg["exact_chunk_tokens"]).lower(),
            cfg["min_chunk_size"],
            f"{cfg['max_n_frac']:.4f}",
            f"{cfg['max_ref_containment']:.4f}",
            str(cfg["reverse_complement"]).lower(),
            cfg["vocab"],
        ])
    written.append(p6)
    return written


def _run_check_mode(args: argparse.Namespace, paths: list[str]) -> None:
    out_prefix = Path(args.output_prefix or "meta_evo_check")
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    append_eod = not args.no_eod
    effective_chunk_size = args.chunk_size - 1 if (args.exact_chunk_tokens and append_eod) else args.chunk_size
    if effective_chunk_size < 1:
        raise ValueError("--chunk-size must be >= 2 when using --exact-chunk-tokens with EOD")
    effective_min_chunk = min(args.min_chunk_size, effective_chunk_size)
    stride = args.stride if args.stride is not None else effective_chunk_size

    # 1. Inspect folder/input list via stat() & build file-size histogram
    gz_files = 0
    plain_files = 0
    gz_disk_bytes = 0
    plain_disk_bytes = 0
    bucket_counts = [0] * len(FILE_SIZE_BUCKETS)
    bucket_bytes = [0] * len(FILE_SIZE_BUCKETS)
    sized_paths: list[tuple[int, str, bool]] = []

    for p in paths:
        sz = os.path.getsize(p)
        low = p.lower()
        is_gz = low.endswith(".gz") or low.endswith(".bgz")
        if is_gz:
            gz_files += 1
            gz_disk_bytes += sz
        else:
            plain_files += 1
            plain_disk_bytes += sz
        for b_idx, (_, lo, hi) in enumerate(FILE_SIZE_BUCKETS):
            if lo <= sz < hi:
                bucket_counts[b_idx] += 1
                bucket_bytes[b_idx] += sz
                break
        sized_paths.append((sz, p, is_gz))

    total_disk_bytes = gz_disk_bytes + plain_disk_bytes
    gz_byte_share_pct = (gz_disk_bytes / total_disk_bytes * 100.0) if total_disk_bytes > 0 else 0.0
    file_size_histogram = [
        {
            "bucket": label,
            "file_count": bucket_counts[idx],
            "total_disk_bytes": bucket_bytes[idx],
            "share_of_bytes_pct": round((bucket_bytes[idx] / total_disk_bytes * 100.0) if total_disk_bytes > 0 else 0.0, 2),
        }
        for idx, (label, _, _) in enumerate(FILE_SIZE_BUCKETS)
    ]
    sized_paths.sort(key=lambda x: (-x[0], x[1]))

    # 2. Deterministically sample across small/medium/large files up to --check-sample-mb
    target_sample_bytes = args.check_sample_mb * 1024 * 1024
    sampled_records: list[bytes] = []
    sampled_bp = 0
    gz_consumed = 0
    gz_uncompressed = 0
    plain_consumed = 0
    plain_uncompressed = 0

    n_total = len(sized_paths)
    order: list[int] = []
    step = max(1, n_total // 16)
    seen = set()
    for start in range(step):
        for idx in range(start, n_total, step):
            if idx not in seen:
                seen.add(idx)
                order.append(idx)

    full_sample_files: list[tuple[str, int]] = []  # (path, exact_seq_bp) for files read completely
    for idx in order:
        if sampled_bp >= target_sample_bytes:
            break
        sz, p, is_gz = sized_paths[idx]
        if sz == 0:
            continue
        rem = target_sample_bytes - sampled_bp
        recs, consumed, seq_bytes = _sample_fasta_bounded(Path(p), rem)
        sampled_records.extend(recs)
        sampled_bp += seq_bytes
        if consumed == sz and seq_bytes > 0:
            full_sample_files.append((p, seq_bytes))
        if is_gz:
            gz_consumed += consumed
            gz_uncompressed += seq_bytes
        else:
            plain_consumed += consumed
            plain_uncompressed += seq_bytes

    if sampled_bp == 0:
        raise ValueError("Sampled 0 sequence bp from input files during --check.")

    gz_ratio = (gz_uncompressed / gz_consumed) if gz_consumed > 0 else 3.40
    gz_ratio = max(1.0, min(gz_ratio, 12.0))
    plain_ratio = (plain_uncompressed / plain_consumed) if plain_consumed > 0 else 0.98
    plain_ratio = max(0.5, min(plain_ratio, 1.0))

    est_total_bp = int(round(plain_disk_bytes * plain_ratio + gz_disk_bytes * gz_ratio))
    seq_bp_per_disk_byte = (est_total_bp / total_disk_bytes) if total_disk_bytes > 0 else 1.0
    min_contig_bp, median_contig_bp, contig_n50_bp, max_contig_bp = _compute_contig_stats(sampled_records)

    # Base composition (GC% & N%) on sample
    joined_sample = b"".join(sampled_records[: min(len(sampled_records), 4096)])
    arr_s = np.frombuffer(joined_sample, dtype=np.uint8)
    if arr_s.size > 0:
        gc_cnt = int(
            np.count_nonzero((arr_s == ord("G")) | (arr_s == ord("g")) | (arr_s == ord("C")) | (arr_s == ord("c")))
        )
        n_cnt = int(np.count_nonzero((arr_s == ord("N")) | (arr_s == ord("n"))))
        gc_pct = (gc_cnt / arr_s.size) * 100.0
        n_pct = (n_cnt / arr_s.size) * 100.0
    else:
        gc_pct = 0.0
        n_pct = 0.0

    # 3. Prepare reference index for benchmark
    temp_check_files: list[Path] = []
    if args.ref_index is not None:
        bench_ref_path = args.ref_index
        rk, rsc, rhashes = load_kidx(Path(args.ref_index), mmap_mode=True)
        ref_mode_label = f"User index ({Path(args.ref_index).name}: k={rk}, scaled={rsc}, {rhashes.size:,} hashes)"
        use_real_ref_drops = True
    else:
        synth_kidx_path = Path(f"{out_prefix}._check_synth_ref.kidx")
        temp_check_files.append(synth_kidx_path)
        synth_hashes = _splitmix64_vec(np.arange(1, 500_001, dtype=np.uint64))
        save_kidx(synth_kidx_path, 31, 100, synth_hashes)
        bench_ref_path = str(synth_kidx_path)
        ref_mode_label = "Synthetic benchmark index (500k hashes, k=31, scaled=100; pass --ref-index for exact drop rate)"
        use_real_ref_drops = False

    try:
        # Evaluate exact sample quality & drop rates once
        use_dedup = bool(args.skip_similar_sequences or args.load_dedup_bloom or args.save_dedup_bloom)
        qual_dedup_cfg = (
            (rk if args.ref_index is not None else 31, args.dedup_scaled, min(args.dedup_bloom_mb, 64), args.load_dedup_bloom, args.similarity_threshold)
            if use_dedup
            else None
        )
        qual_st = _check_mem_worker((
            sampled_records, effective_chunk_size, stride, effective_min_chunk,
            args.max_n_frac, args.vocab, args.uppercase, append_eod,
            args.reverse_complement, bench_ref_path if use_real_ref_drops else None,
            args.max_ref_containment, qual_dedup_cfg,
        ))
        rc_mult = 2 if args.reverse_complement else 1
        kept_primary = qual_st["chunks_written"] // rc_mult
        chunks_evaluated = (
            kept_primary
            + qual_st["chunks_dropped_ref"]
            + qual_st["chunks_dropped_similar"]
            + qual_st["chunks_dropped_n"]
            + qual_st["chunks_dropped_short"]
        )
        keep_rate = (kept_primary / chunks_evaluated) if chunks_evaluated > 0 else 0.0
        token_per_bp_ratio = (qual_st["tokens_written"] / sampled_bp) if sampled_bp > 0 else float(rc_mult)

        # 4a. True End-to-End File-to-.bin Benchmark on actual files from the inspected folder
        # If every file in the folder exceeded --check-sample-mb, write bounded sample slices matching the folder's .gz/plain format.
        if not full_sample_files:
            use_gz_slice = gz_byte_share_pct >= 50.0
            n_slices = max(1, args.threads)
            for s_idx in range(n_slices):
                ext = ".fa.gz" if use_gz_slice else ".fa"
                sp = Path(f"{out_prefix}._check_sample_{s_idx}{ext}")
                temp_check_files.append(sp)
                sub_recs = sampled_records[s_idx::n_slices] or sampled_records[:1]
                payload = b"".join(b">s\n" + r + b"\n" for r in sub_recs)
                if use_gz_slice:
                    with gzip.open(sp, "wb", compresslevel=3) as gf:
                        gf.write(payload)
                else:
                    sp.write_bytes(payload)
                full_sample_files.append((str(sp), sum(len(r) for r in sub_recs)))

        min_e2e_bp = max(16 * 1024 * 1024, min(sampled_bp, target_sample_bytes))
        e2e_tasks: list[str] = []
        e2e_bp = 0
        while e2e_bp < min_e2e_bp or len(e2e_tasks) < args.threads:
            for fp, fbp in full_sample_files:
                e2e_tasks.append(fp)
                e2e_bp += fbp
                if e2e_bp >= min_e2e_bp and len(e2e_tasks) >= args.threads:
                    break

        def run_e2e_file_pass(ref_p: Optional[str]) -> float:
            w_cnt = min(args.threads, len(e2e_tasks))
            w_shards = [e2e_tasks[i::w_cnt] for i in range(w_cnt)]
            part_bins = [Path(f"{out_prefix}._check_e2e_{wid}.bin") for wid in range(w_cnt)]
            try:
                t_s = time.perf_counter()
                if w_cnt == 1:
                    _prepare_worker(
                        0, w_shards[0], str(part_bins[0]), None,
                        effective_chunk_size, stride, effective_min_chunk,
                        args.max_n_frac, args.vocab, args.uppercase, append_eod,
                        args.reverse_complement, ref_p, args.max_ref_containment,
                    )
                else:
                    with ProcessPoolExecutor(max_workers=w_cnt) as ex:
                        futs = [
                            ex.submit(
                                _prepare_worker,
                                wid, w_shards[wid], str(part_bins[wid]), None,
                                effective_chunk_size, stride, effective_min_chunk,
                                args.max_n_frac, args.vocab, args.uppercase, append_eod,
                                args.reverse_complement, ref_p, args.max_ref_containment,
                            )
                            for wid in range(w_cnt)
                        ]
                        for fut in as_completed(futs):
                            fut.result()
                dt_e2e = max(time.perf_counter() - t_s, 1e-6)
                return (e2e_bp / (1024.0 * 1024.0)) / dt_e2e
            finally:
                for pb in part_bins:
                    pb.unlink(missing_ok=True)

        e2e_no = run_e2e_file_pass(None)
        e2e_wf = run_e2e_file_pass(bench_ref_path)

        # 4b. Multi-core compute strong-scaling curve (1..threads)
        min_bench_bp = max(32 * 1024 * 1024, min(sampled_bp, target_sample_bytes))
        bench_records: list[bytes] = []
        bench_bp = 0
        while bench_bp < min_bench_bp:
            for r in sampled_records:
                bench_records.append(r)
                bench_bp += len(r)
                if bench_bp >= min_bench_bp:
                    break

        def run_scaling_pass(n_workers: int, ref_p: Optional[str]) -> float:
            parts = [bench_records[i::n_workers] for i in range(n_workers)]
            work = [
                (
                    part, effective_chunk_size, stride, effective_min_chunk,
                    args.max_n_frac, args.vocab, args.uppercase, append_eod,
                    args.reverse_complement, ref_p, args.max_ref_containment, None,
                )
                for part in parts if part
            ]
            t_start = time.perf_counter()
            if len(work) == 1:
                _check_mem_worker(work[0])
            else:
                with ProcessPoolExecutor(max_workers=len(work)) as ex:
                    list(ex.map(_check_mem_worker, work))
            elapsed = max(time.perf_counter() - t_start, 1e-6)
            return (bench_bp / (1024.0 * 1024.0)) / elapsed

        ladder = _thread_ladder(args.threads)
        scaling_results = []
        for t_cnt in ladder:
            s_no = run_scaling_pass(t_cnt, None)
            s_wf = run_scaling_pass(t_cnt, bench_ref_path)
            scaling_results.append({
                "threads": t_cnt,
                "mb_s_no_filter": round(s_no, 2),
                "mb_s_with_filter": round(s_wf, 2),
            })

        # 4c. Target directory sequential write benchmark (32 MiB)
        probe_file = Path(f"{out_prefix}._check_io_probe.tmp")
        probe_bytes = 32 * 1024 * 1024
        probe_buf = b"\x41" * (4 * 1024 * 1024)
        try:
            t_io = time.perf_counter()
            with open(probe_file, "wb") as pf:
                for _ in range(probe_bytes // len(probe_buf)):
                    pf.write(probe_buf)
                pf.flush()
                os.fsync(pf.fileno())
            io_elapsed = max(time.perf_counter() - t_io, 1e-6)
            disk_write_mb_s = (probe_bytes / (1024.0 * 1024.0)) / io_elapsed
        finally:
            probe_file.unlink(missing_ok=True)
    finally:
        for tf in temp_check_files:
            tf.unlink(missing_ok=True)

    top = scaling_results[-1]
    eff_no = e2e_no
    eff_wf = e2e_wf
    overhead_pct = ((eff_no - eff_wf) / eff_no * 100.0) if eff_no > 0 else 0.0
    disk_in_mb_s_no = eff_no / max(seq_bp_per_disk_byte, 1e-3)
    disk_in_mb_s_wf = eff_wf / max(seq_bp_per_disk_byte, 1e-3)

    def project_for_disk_and_bp(scen_id: str, label: str, disk_bytes: int, raw_bp: int) -> dict:
        out_bin_bytes = int(round(raw_bp * token_per_bp_ratio))
        merge_sec = (
            0.0
            if (args.keep_shards or args.threads == 1)
            else (out_bin_bytes / (1024.0 * 1024.0)) / max(disk_write_mb_s, 1.0)
        )
        raw_mb = raw_bp / (1024.0 * 1024.0)
        return {
            "id": scen_id,
            "label": label,
            "input_disk_bytes": disk_bytes,
            "raw_bp": raw_bp,
            "est_output_bin_bytes": out_bin_bytes,
            "merge_copy_sec": round(merge_sec, 2),
            "no_filter_sec": round(raw_mb / max(eff_no, 1e-3) + merge_sec, 2),
            "with_filter_sec": round(raw_mb / max(eff_wf, 1e-3) + merge_sec, 2),
        }

    # Dataset-calibrated projections:
    # 1. Inspected folder (50% and 100%)
    # 2. 1 TB & 10 TB on-disk datasets sharing THIS folder's exact .gz/plain mix, expansion ratio, and drop rate
    one_tb_disk = 1024 ** 4
    ten_tb_disk = 10 * (1024 ** 4)
    one_tb_bp = int(round(one_tb_disk * seq_bp_per_disk_byte))
    ten_tb_bp = int(round(ten_tb_disk * seq_bp_per_disk_byte))

    p_half = project_for_disk_and_bp("inspected_50pct", "50% of Inspected Folder", total_disk_bytes // 2, est_total_bp // 2)
    p_ds = project_for_disk_and_bp("inspected_100pct", f"Inspected Folder ({_fmt_bytes(total_disk_bytes)})", total_disk_bytes, est_total_bp)
    p_1t = project_for_disk_and_bp("like_this_1tb_disk", f"1 TB Like This Folder (~{one_tb_bp / 1e12:.2f} Tbp)", one_tb_disk, one_tb_bp)
    p_10t = project_for_disk_and_bp("like_this_10tb_disk", f"10 TB Like This Folder (~{ten_tb_bp / 1e12:.1f} Tbp)", ten_tb_disk, ten_tb_bp)

    projection_series = [p_half, p_ds, p_1t, p_10t]

    report = {
        "engine": "Python (NumPy + ProcessPoolExecutor)",
        "config": {
            "chunk_size": args.chunk_size,
            "exact_chunk_tokens": args.exact_chunk_tokens,
            "min_chunk_size": args.min_chunk_size,
            "max_n_frac": args.max_n_frac,
            "vocab": args.vocab,
            "reverse_complement": args.reverse_complement,
            "keep_shards": args.keep_shards,
            "max_ref_containment": args.max_ref_containment,
            "check_sample_mb": args.check_sample_mb,
        },
        "inventory": {
            "total_files": len(paths),
            "gz_files": gz_files,
            "plain_files": plain_files,
            "total_disk_bytes": total_disk_bytes,
            "gz_disk_bytes": gz_disk_bytes,
            "plain_disk_bytes": plain_disk_bytes,
            "gz_byte_share_pct": round(gz_byte_share_pct, 2),
            "gz_expansion_ratio": round(gz_ratio, 3),
            "seq_bp_per_disk_byte": round(seq_bp_per_disk_byte, 4),
            "est_total_bp": est_total_bp,
            "file_size_histogram": file_size_histogram,
        },
        "sample_quality": {
            "sample_records": len(sampled_records),
            "sample_bp": sampled_bp,
            "min_contig_bp": min_contig_bp,
            "median_contig_bp": median_contig_bp,
            "contig_n50_bp": contig_n50_bp,
            "max_contig_bp": max_contig_bp,
            "gc_pct": round(gc_pct, 3),
            "n_pct": round(n_pct, 4),
            "chunks_evaluated": chunks_evaluated,
            "chunks_kept_primary": kept_primary,
            "chunks_dropped_ref": qual_st["chunks_dropped_ref"],
            "chunks_dropped_similar": qual_st["chunks_dropped_similar"],
            "chunks_dropped_n": qual_st["chunks_dropped_n"],
            "chunks_dropped_short": qual_st["chunks_dropped_short"],
            "keep_rate_pct": round(keep_rate * 100.0, 2),
        },
        "throughput": {
            "threads": args.threads,
            "ref_filter_mode": ref_mode_label,
            "mb_s_no_filter": round(eff_no, 2),
            "mb_s_with_filter": round(eff_wf, 2),
            "disk_in_mb_s_no_filter": round(disk_in_mb_s_no, 2),
            "disk_in_mb_s_with_filter": round(disk_in_mb_s_wf, 2),
            "compute_mb_s_no_filter": top["mb_s_no_filter"],
            "compute_mb_s_with_filter": top["mb_s_with_filter"],
            "filter_overhead_pct": round(overhead_pct, 2),
            "disk_write_mb_s": round(disk_write_mb_s, 2),
        },
        "thread_scaling": scaling_results,
        "projection_series": projection_series,
        "projections": {
            "dataset": p_ds,
            "one_tb": p_1t,
            "ten_tb": p_10t,
        },
    }

    csv_dir = Path(f"{out_prefix}_check_csv")
    csv_files = _write_check_csvs(csv_dir, report)
    report["csv_dir"] = str(csv_dir)
    report["csv_files"] = [str(p) for p in csv_files]

    html_path = Path(f"{out_prefix}_check_report.html")
    md_path = Path(f"{out_prefix}_check_report.md")
    json_path = Path(args.stats_json) if args.stats_json else Path(f"{out_prefix}_check_report.json")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    html_path.write_text(_render_check_html(report), encoding="utf-8")
    md_path.write_text(_render_check_markdown(report), encoding="utf-8")
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"=== Meta-Evo Inspected Dataset Check ({report['engine']}) ===\n"
        f"  Folder Inventory : {len(paths):,} files ({gz_files:,} gz [{gz_byte_share_pct:.1f}% bytes], {plain_files:,} plain) | Disk: {_fmt_bytes(total_disk_bytes)} -> {est_total_bp / 1e9:,.2f} Gbp ({seq_bp_per_disk_byte:.2f} bp/disk-byte)\n"
        f"  Contig & Quality : N50={contig_n50_bp:,} bp (median={median_contig_bp:,} bp) | Keep={keep_rate * 100.0:.1f}%, DropRef={qual_st['chunks_dropped_ref']}, DropSim={qual_st['chunks_dropped_similar']}, DropN={qual_st['chunks_dropped_n']}, DropShort={qual_st['chunks_dropped_short']} | GC={gc_pct:.1f}%, N={n_pct:.3f}%\n"
        f"  E2E Speed ({args.threads}T)   : No Filter = {eff_no:,.1f} seq MB/s ({disk_in_mb_s_no:,.1f} disk MB/s) | With Filter = {eff_wf:,.1f} seq MB/s ({disk_in_mb_s_wf:,.1f} disk MB/s, {overhead_pct:+.1f}%)\n"
        f"  Dataset-Calibrated ETAs (No Filter -> With Filter):\n"
        f"    * Inspected Folder ({_fmt_bytes(total_disk_bytes)} / {est_total_bp / 1e9:,.2f} Gbp): {_fmt_duration(p_ds['no_filter_sec'])} -> {_fmt_duration(p_ds['with_filter_sec'])} (Est. .bin: {_fmt_bytes(p_ds['est_output_bin_bytes'])})\n"
        f"    * 1 TB Disk Like This Folder (~{one_tb_bp / 1e12:.2f} Tbp) : {_fmt_duration(p_1t['no_filter_sec'])} -> {_fmt_duration(p_1t['with_filter_sec'])}\n"
        f"    * 10 TB Disk Like This Folder (~{ten_tb_bp / 1e12:.1f} Tbp): {_fmt_duration(p_10t['no_filter_sec'])} -> {_fmt_duration(p_10t['with_filter_sec'])}\n"
        f"  Reports & raw figure CSVs written:\n"
        f"    * HTML (5 charts): {html_path}\n"
        f"    * Markdown       : {md_path}\n"
        f"    * JSON           : {json_path}\n"
        f"    * CSV tables     : {csv_dir}/ ({', '.join(p.name for p in csv_files)})"
    )


def cmd_prepare(args: argparse.Namespace) -> None:
    _validate_prepare_args(args)
    t0 = time.time()
    paths = resolve_inputs(args.input, args.input_list)
    if args.check:
        _run_check_mode(args, paths)
        return
    out_prefix = Path(args.output_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    if args.stats_json:
        Path(args.stats_json).parent.mkdir(parents=True, exist_ok=True)

    append_eod = not args.no_eod
    effective_chunk_size = args.chunk_size - 1 if (args.exact_chunk_tokens and append_eod) else args.chunk_size
    if effective_chunk_size < 1:
        raise ValueError("--chunk-size must be >= 2 when using --exact-chunk-tokens with EOD")
    effective_min_chunk = min(args.min_chunk_size, effective_chunk_size)
    stride = args.stride if args.stride is not None else effective_chunk_size

    workers = min(args.threads, len(paths))
    shards = balance_shards(paths, workers)

    keep_shards = args.keep_shards
    bin_path = Path(f"{out_prefix}.bin")
    idx_path = Path(f"{out_prefix}.idx")
    cleanup_on_err: list[Path] = []
    results: list[tuple[int, str, list[int], dict[str, int]]] = []

    use_dedup = bool(args.skip_similar_sequences or args.load_dedup_bloom or args.save_dedup_bloom)
    dedup_k = 31
    if args.ref_index is not None:
        dedup_k, _, _ = load_kidx(Path(args.ref_index), mmap_mode=True)

    shm_master: Optional[SharedMemory] = None
    local_bloom: Optional[BlockedBloomFilter] = None
    bloom_spec: Optional[tuple[Optional[str], int, int, int, float]] = None

    try:
        if use_dedup:
            if args.load_dedup_bloom:
                loaded_bf = BlockedBloomFilter.load_metadata_and_words(Path(args.load_dedup_bloom))
                if workers == 1:
                    local_bloom = loaded_bf
                    bloom_spec = (None, loaded_bf.k, loaded_bf.scaled, loaded_bf.num_blocks, args.similarity_threshold)
                else:
                    shm_master = SharedMemory(create=True, size=loaded_bf.num_blocks * 64)
                    shm_arr = np.ndarray((loaded_bf.num_blocks, 8), dtype="<u8", buffer=shm_master.buf)
                    shm_arr[:] = loaded_bf.words
                    bloom_spec = (shm_master.name, loaded_bf.k, loaded_bf.scaled, loaded_bf.num_blocks, args.similarity_threshold)
            else:
                num_blocks = max(1, (max(1, int(args.dedup_bloom_mb)) * 1024 * 1024) // 64)
                if workers == 1:
                    local_bloom = BlockedBloomFilter.new_mb(dedup_k, args.dedup_scaled, args.dedup_bloom_mb)
                    bloom_spec = (None, dedup_k, args.dedup_scaled, num_blocks, args.similarity_threshold)
                else:
                    shm_master = SharedMemory(create=True, size=num_blocks * 64)
                    shm_arr = np.ndarray((num_blocks, 8), dtype="<u8", buffer=shm_master.buf)
                    shm_arr.fill(0)
                    bloom_spec = (shm_master.name, dedup_k, args.dedup_scaled, num_blocks, args.similarity_threshold)

        if keep_shards:
            shard_specs = [
                (wid, f"{out_prefix}_shard{wid:04d}.bin", f"{out_prefix}_shard{wid:04d}.idx")
                for wid in range(workers)
            ]
        elif workers == 1:
            shard_specs = [(0, str(bin_path), None)]
            cleanup_on_err.extend([bin_path, idx_path])
        else:
            shard_specs = [(wid, f"{out_prefix}.part{wid}.bin", None) for wid in range(workers)]
            cleanup_on_err.extend([bin_path, idx_path])

        for _, bp, ip in shard_specs:
            cleanup_on_err.append(Path(bp))
            if ip is not None:
                cleanup_on_err.append(Path(ip))

        if workers == 1:
            wid, bp, ip = shard_specs[0]
            res = _prepare_worker(
                wid, shards[0], bp, ip, effective_chunk_size, stride, effective_min_chunk,
                args.max_n_frac, args.vocab, args.uppercase, append_eod,
                args.reverse_complement, args.ref_index, args.max_ref_containment,
                bloom_spec=bloom_spec, local_bloom=local_bloom,
            )
            results.append(res)
        else:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = [
                    ex.submit(
                        _prepare_worker,
                        wid, shards[wid], bp, ip, effective_chunk_size, stride, effective_min_chunk,
                        args.max_n_frac, args.vocab, args.uppercase, append_eod,
                        args.reverse_complement, args.ref_index, args.max_ref_containment,
                        bloom_spec, None,
                    )
                    for wid, bp, ip in shard_specs
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())
            results.sort(key=lambda r: r[0])

        total_stats: dict[str, int] = {}
        all_lengths: list[int] = []
        for _, _, lengths, st in results:
            all_lengths.extend(lengths)
            for k, v in st.items():
                total_stats[k] = total_stats.get(k, 0) + v

        if total_stats.get("chunks_written", 0) == 0:
            if not keep_shards and workers == 1:
                bin_path.unlink(missing_ok=True)
            raise ValueError(
                "No chunks passed filtering (0 tokens written); refusing to create empty 0-byte Megatron .bin dataset."
            )

        if keep_shards:
            manifest = Path(f"{out_prefix}_megatron_data_paths.txt")
            tokens_by_shard = [st["tokens_written"] for _, _, _, st in results]
            pairs = [
                f"{tok} {out_prefix}_shard{wid:04d}"
                for (wid, _, _, _), tok in zip(results, tokens_by_shard)
                if tok > 0
            ]
            manifest.write_text(" ".join(pairs) + "\n", encoding="utf-8")
            out_desc = f"{len(pairs)} non-empty shards ({out_prefix}_shard*.bin/.idx, manifest={manifest})"
        else:
            if workers > 1:
                try:
                    with open(bin_path, "wb") as out_f:
                        for _, part_path, _, _ in results:
                            with open(part_path, "rb") as pf:
                                while True:
                                    buf = pf.read(16 * 1024 * 1024)
                                    if not buf:
                                        break
                                    out_f.write(buf)
                            os.remove(part_path)
                except Exception:
                    bin_path.unlink(missing_ok=True)
                    raise
            write_megatron_idx(idx_path, all_lengths)
            out_desc = f"{bin_path} & {idx_path}"

        if args.save_dedup_bloom and bloom_spec is not None:
            _, bk, bsc, bblocks, _ = bloom_spec
            if local_bloom is not None:
                local_bloom.save(Path(args.save_dedup_bloom))
            elif shm_master is not None:
                shm_words = np.ndarray((bblocks, 8), dtype="<u8", buffer=shm_master.buf)
                BlockedBloomFilter(bk, bsc, bblocks, shm_words).save(Path(args.save_dedup_bloom))
    except Exception:
        for cp in cleanup_on_err:
            cp.unlink(missing_ok=True)
        raise
    finally:
        if shm_master is not None:
            shm_master.close()
            shm_master.unlink()

    dt = time.time() - t0
    mb_s = (total_stats.get("tokens_written", 0) / (1024 * 1024)) / max(dt, 1e-6)
    if args.stats_json:
        report = {
            "files": len(paths),
            "elapsed_sec": round(dt, 4),
            "throughput_mb_s": round(mb_s, 3),
            **total_stats,
        }
        Path(args.stats_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[prepare] Wrote {out_desc} in {dt:.2f}s ({mb_s:.1f} MB/s) | "
        f"chunks={total_stats.get('chunks_written', 0):,}, "
        f"tokens={total_stats.get('tokens_written', 0):,}, "
        f"dropped_ref={total_stats.get('chunks_dropped_ref', 0):,}, "
        f"dropped_similar={total_stats.get('chunks_dropped_similar', 0):,}, "
        f"dropped_n={total_stats.get('chunks_dropped_n', 0):,}, "
        f"dropped_short={total_stats.get('chunks_dropped_short', 0):,}"
    )


def cmd_inspect(args: argparse.Namespace) -> None:
    prefix = Path(args.prefix)
    idx_path = Path(f"{prefix}.idx")
    bin_path = Path(f"{prefix}.bin")
    with open(idx_path, "rb") as f:
        magic = f.read(9)
        if magic != MEGATRON_IDX_MAGIC:
            raise ValueError(f"Bad magic: {magic!r}")
        hdr = f.read(25)
        if len(hdr) != 25:
            raise ValueError("Truncated .idx header")
        version, dtype_code, n_seq, n_doc = struct.unpack("<QBQQ", hdr)
        lengths = np.frombuffer(f.read(n_seq * 4), dtype="<i4")
        pointers = np.frombuffer(f.read(n_seq * 8), dtype="<i8")
        doc_idx = np.frombuffer(f.read(n_doc * 8), dtype="<i8")
        extra = f.read()

    if len(lengths) != n_seq or len(pointers) != n_seq or len(doc_idx) != n_doc or len(extra) != 0:
        raise ValueError("Corrupted .idx file: unexpected length or trailing bytes")
    if version != MEGATRON_IDX_VERSION:
        raise ValueError(f"Unsupported .idx version: {version}")
    elem_size = MEGATRON_DTYPE_SIZES.get(dtype_code)
    if elem_size is None:
        raise ValueError(f"Unknown Megatron dtype_code: {dtype_code}")
    if n_seq > 0 and bool(np.any(lengths <= 0)):
        raise ValueError("Corrupted .idx file: non-positive sequence length found")

    expected_ptrs = np.zeros(n_seq, dtype=np.int64)
    if n_seq > 1:
        np.cumsum(lengths[:-1].astype(np.int64) * elem_size, out=expected_ptrs[1:])
    ptrs_ok = bool(np.array_equal(pointers.astype(np.int64), expected_ptrs))
    docs_ok = bool(n_doc >= 1 and doc_idx[0] == 0 and doc_idx[-1] == n_seq and np.all(np.diff(doc_idx) >= 0))

    bin_size = bin_path.stat().st_size
    total_tokens = int(lengths.astype(np.int64).sum())
    expected_bytes = total_tokens * elem_size
    size_ok = bin_size == expected_bytes and bin_size > 0

    print(
        f"Megatron MMapIndexedDataset: {prefix}\n"
        f"  version={version}, dtype_code={dtype_code} (elem_bytes={elem_size})\n"
        f"  sequences={n_seq:,}, docs={n_doc - 1:,}, total_tokens={total_tokens:,}\n"
        f"  bin_bytes={bin_size:,} (matches_sum={size_ok}, pointers_ok={ptrs_ok}, docs_ok={docs_ok})\n"
        f"  min_len={int(lengths.min()) if n_seq else 0}, max_len={int(lengths.max()) if n_seq else 0}"
    )
    if not (size_ok and ptrs_ok and docs_ok):
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Meta-Evo FASTA -> Megatron-Core preprocessor")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ref = sub.add_parser("build-ref", help="Build FracMinHash reference k-mer index (.kidx)")
    p_ref.add_argument("--input", nargs="+", default=None, help="Reference FASTA/FASTA.gz files or directories")
    p_ref.add_argument("--input-list", type=str, default=None, help="File containing one reference FASTA path per line")
    p_ref.add_argument("--output", required=True, help="Output .kidx path")
    p_ref.add_argument("--k", type=int, default=31, help="K-mer length (1..31, default: 31)")
    p_ref.add_argument("--scaled", type=int, default=100, help="FracMinHash scale factor (>=1, default: 100)")
    p_ref.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p_ref.set_defaults(func=cmd_build_ref)

    p_mref = sub.add_parser("merge-ref", help="Merge multiple .kidx reference indices into one")
    p_mref.add_argument("--input", nargs="+", default=None, help="Input .kidx files or directories")
    p_mref.add_argument("--input-list", type=str, default=None, help="File containing one .kidx path per line")
    p_mref.add_argument("--output", required=True, help="Output merged .kidx path")
    p_mref.set_defaults(func=cmd_merge_ref)

    p_iref = sub.add_parser("inspect-ref", help="Validate and inspect a .kidx reference index")
    p_iref.add_argument("path", help="Path to .kidx file")
    p_iref.set_defaults(func=cmd_inspect_ref)

    p_prep = sub.add_parser("prepare", help="Chunk, filter, and binarize FASTA to Megatron .bin/.idx")
    p_prep.add_argument("--input", nargs="+", default=None, help="Input FASTA/FASTA.gz files or directories")
    p_prep.add_argument("--input-list", type=str, default=None, help="File containing one input FASTA path per line")
    p_prep.add_argument("--output-prefix", default=None, help="Output prefix (writes .bin and .idx; optional with --check)")
    p_prep.add_argument("--check", action="store_true", help="Benchmark throughput (with & without ref filter), estimate 1-10 TB ETA, and generate HTML/MD/JSON chart reports")
    p_prep.add_argument("--check-sample-mb", type=int, default=64, help="Sample size in MB for --check mode (default: 64)")
    p_prep.add_argument("--chunk-size", type=int, default=8192, help="Target chunk length in bp (default: 8192)")
    p_prep.add_argument("--exact-chunk-tokens", action="store_true", help="Slice chunk-size-1 bp so chunk+EOD == chunk-size tokens")
    p_prep.add_argument("--stride", type=int, default=None, help="Chunk stride in bp (default: effective chunk-size)")
    p_prep.add_argument("--min-chunk-size", type=int, default=1024, help="Drop chunks shorter than this")
    p_prep.add_argument("--max-n-frac", type=float, default=0.05, help="Drop chunks with N fraction > this")
    p_prep.add_argument("--vocab", choices=["ascii", "compact"], default="ascii")
    p_prep.add_argument("--uppercase", action="store_true", default=True)
    p_prep.add_argument("--no-uppercase", dest="uppercase", action="store_false")
    p_prep.add_argument("--no-eod", action="store_true", help="Do not append EOD token to each chunk")
    p_prep.add_argument("--reverse-complement", action="store_true", help="Also emit reverse complement for each kept chunk")
    p_prep.add_argument("--ref-index", type=str, default=None, help="Optional .kidx reference index for filtering")
    p_prep.add_argument("--max-ref-containment", type=float, default=0.20, help="Drop chunk if ref containment >= this")
    p_prep.add_argument("--skip-similar-sequences", action="store_true", help="Enable streaming Bloom-filter sequence dereplication")
    p_prep.add_argument("--similarity-threshold", type=float, default=0.80, help="Skip chunk if Bloom containment >= this (default: 0.80 ~ 99.3%% ANI)")
    p_prep.add_argument("--dedup-scaled", type=int, default=250, help="FracMinHash scale factor for dereplication (default: 250)")
    p_prep.add_argument("--dedup-bloom-mb", type=int, default=2048, help="Bloom filter memory size in MiB (default: 2048)")
    p_prep.add_argument("--load-dedup-bloom", type=str, default=None, help="Load prior-wave Bloom filter (.bf) before streaming")
    p_prep.add_argument("--save-dedup-bloom", type=str, default=None, help="Save updated Bloom filter (.bf) after streaming")
    p_prep.add_argument("--keep-shards", action="store_true", help="Write per-worker .bin/.idx shards without merging (saves 2x disk/IO)")
    p_prep.add_argument("--stats-json", type=str, default=None, help="Optional path to write JSON preprocessing stats")
    p_prep.add_argument("--threads", type=int, default=os.cpu_count() or 4)
    p_prep.set_defaults(func=cmd_prepare)

    p_ins = sub.add_parser("inspect", help="Validate and inspect a Megatron .bin/.idx dataset")
    p_ins.add_argument("prefix", help="Dataset prefix (without .bin/.idx)")
    p_ins.set_defaults(func=cmd_inspect)

    args = parser.parse_args()
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
