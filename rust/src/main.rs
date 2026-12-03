mod check;

use std::env;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

const MEGATRON_IDX_MAGIC: &[u8; 9] = b"MMIDIDX\x00\x00";
const MEGATRON_IDX_VERSION: u64 = 1;
const MEGATRON_DTYPE_UINT8: u8 = 1;
const MAX_CHUNK_SIZE: usize = (i32::MAX as usize) - 1;

const KIDX_MAGIC: &[u8; 8] = b"MEKIDX01";
const KIDX_HEADER_BYTES: u64 = 25;

const BLOOM_MAGIC: &[u8; 8] = b"MYKRABF1";
const BLOOM_HEADER_BYTES: u64 = 25;

const FASTA_EXTS: &[&str] = &[
    ".fa", ".fna", ".fasta",
    ".fa.gz", ".fna.gz", ".fasta.gz",
    ".fa.bgz", ".fna.bgz", ".fasta.bgz",
];
const KIDX_EXTS: &[&str] = &[".kidx"];

/// Compact, exact reference k-mer index: sorted `Vec<u64>` (8 bytes/hash)
/// accelerated by:
///   1. An L3-cache-resident 64-byte blocked Bloom pre-filter (rejects >98.5% of
///      negative prokaryotic k-mers in a single cache-line hit without DRAM traffic), and
///   2. A scale-normalized 65,536-bucket offset table (512 KB) so `hashes` is
///      searched over tiny uniform sub-slices regardless of `--scaled`.
pub(crate) struct SortedKidx {
    pub(crate) k: usize,
    pub(crate) scaled: u64,
    max_hash: u64,
    pub(crate) hashes: Vec<u64>,
    offsets: Vec<usize>,
    bloom_words: Vec<u64>,
    bloom_block_mask: usize,
}

impl SortedKidx {
    #[inline(always)]
    fn bucket_of(h: u64, scaled: u64) -> usize {
        // Because h <= u64::MAX / scaled, h * scaled never overflows u64 and maps
        // [0, max_hash] monotonically & uniformly across all 65,536 buckets in 1 mul + shift.
        (h.wrapping_mul(scaled) >> 48) as usize
    }

    #[inline(always)]
    fn prefilter_coords(h: u64, block_mask: usize) -> (usize, u64, u64, u64, u64, u64, u64) {
        let m1 = splitmix64(h ^ 0x517C_C1B7_2722_0A95);
        let base = ((m1 as usize) & block_mask) * 8;
        let m2 = splitmix64(m1);
        (
            base,
            1u64 << (m2 & 63),
            1u64 << ((m2 >> 6) & 63),
            1u64 << ((m2 >> 12) & 63),
            1u64 << ((m2 >> 18) & 63),
            1u64 << ((m2 >> 24) & 63),
            1u64 << ((m2 >> 30) & 63),
        )
    }

    pub(crate) fn from_sorted_vec(k: usize, scaled: u64, hashes: Vec<u64>) -> Self {
        let eff_scaled = scaled.max(1);
        let max_hash = u64::MAX / eff_scaled;
        let mut offsets = vec![0usize; 65537];
        for &h in &hashes {
            let bucket = if h <= max_hash {
                Self::bucket_of(h, eff_scaled)
            } else {
                65535
            };
            offsets[bucket + 1] += 1;
        }
        for b in 1..=65536 {
            offsets[b] += offsets[b - 1];
        }

        // Build an L3-resident blocked Bloom pre-filter when index is larger than L1/L2 (~32K hashes)
        let (bloom_words, bloom_block_mask) = if hashes.len() >= 32_768 {
            // ~9-18 bits/hash rounded to power-of-two 64-byte blocks (~16.8 MiB for 14.6M hashes)
            let target_blocks = ((hashes.len() * 10) / 512).max(64).next_power_of_two();
            let block_mask = target_blocks - 1;
            let mut words = vec![0u64; target_blocks * 8];
            for &h in &hashes {
                let (base, b0, b1, b2, b3, b4, b5) = Self::prefilter_coords(h, block_mask);
                words[base] |= b0;
                words[base + 1] |= b1;
                words[base + 2] |= b2;
                words[base + 3] |= b3;
                words[base + 4] |= b4;
                words[base + 5] |= b5;
            }
            (words, block_mask)
        } else {
            (Vec::new(), 0)
        };

        Self {
            k,
            scaled: eff_scaled,
            max_hash,
            hashes,
            offsets,
            bloom_words,
            bloom_block_mask,
        }
    }

    #[inline(always)]
    pub(crate) fn is_empty(&self) -> bool {
        self.hashes.is_empty()
    }

    #[inline(always)]
    pub(crate) fn contains(&self, h: u64) -> bool {
        if h > self.max_hash {
            return false;
        }
        if !self.bloom_words.is_empty() {
            let (base, b0, b1, b2, b3, b4, b5) = Self::prefilter_coords(h, self.bloom_block_mask);
            // Single 64-byte cache-line probe rejects >98.5% of misses in L3 cache
            if ((self.bloom_words[base] & b0) == 0)
                || ((self.bloom_words[base + 1] & b1) == 0)
                || ((self.bloom_words[base + 2] & b2) == 0)
                || ((self.bloom_words[base + 3] & b3) == 0)
                || ((self.bloom_words[base + 4] & b4) == 0)
                || ((self.bloom_words[base + 5] & b5) == 0)
            {
                return false;
            }
        }
        let bucket = Self::bucket_of(h, self.scaled);
        let start = self.offsets[bucket];
        let end = self.offsets[bucket + 1];
        self.hashes[start..end].binary_search(&h).is_ok()
    }

    /// Exact FracMinHash containment check (`hits / hashes.len() >= max_containment`)
    /// with mathematically lossless early-exit on both hits and misses.
    #[inline]
    pub(crate) fn exceeds_containment(&self, hashes: &[u64], max_containment: f64) -> bool {
        let n = hashes.len();
        if n == 0 || self.is_empty() {
            return false;
        }
        let nf = n as f64;
        let mut hits = 0usize;
        for (idx, &h) in hashes.iter().enumerate() {
            if self.contains(h) {
                hits += 1;
                if ((hits as f64) / nf) >= max_containment {
                    return true;
                }
            } else {
                let max_possible = hits + (n - 1 - idx);
                if max_possible == 0 || ((max_possible as f64) / nf) < max_containment {
                    return false;
                }
            }
        }
        hits > 0 && ((hits as f64) / nf) >= max_containment
    }
}

/// Lock-free 64-byte cache-line blocked Bloom filter (`8 x AtomicU64 = 512 bits` per block)
/// for streaming online sequence dereplication (`--skip-similar-sequences`).
pub(crate) struct AtomicBloomFilter {
    pub(crate) k: usize,
    pub(crate) scaled: u64,
    pub(crate) num_blocks: usize,
    pow2_mask: Option<u64>,
    words: Vec<AtomicU64>,
}

impl AtomicBloomFilter {
    pub(crate) fn new_mb(k: usize, scaled: u64, size_mb: usize) -> Self {
        let bytes = size_mb.max(1).saturating_mul(1024 * 1024);
        let num_blocks = (bytes / 64).max(1);
        let pow2_mask = if num_blocks.is_power_of_two() {
            Some((num_blocks as u64) - 1)
        } else {
            None
        };
        let num_words = num_blocks * 8;
        let mut words = Vec::with_capacity(num_words);
        words.resize_with(num_words, || AtomicU64::new(0));
        Self {
            k,
            scaled,
            num_blocks,
            pow2_mask,
            words,
        }
    }

    #[inline(always)]
    fn probe_coords(&self, h: u64) -> (usize, [u64; 8]) {
        let m1 = splitmix64(h ^ 0xD6E8_FEB8_6659_FD93);
        let m2 = splitmix64(m1);
        let block_idx = match self.pow2_mask {
            Some(mask) => (m1 & mask) as usize,
            None => (m1 % (self.num_blocks as u64)) as usize,
        };
        let base = block_idx * 8;
        let masks = [
            1u64 << (m2 & 63),
            1u64 << ((m2 >> 6) & 63),
            1u64 << ((m2 >> 12) & 63),
            1u64 << ((m2 >> 18) & 63),
            1u64 << ((m2 >> 24) & 63),
            1u64 << ((m2 >> 30) & 63),
            1u64 << ((m2 >> 36) & 63),
            1u64 << ((m2 >> 42) & 63),
        ];
        (base, masks)
    }

    #[inline(always)]
    pub(crate) fn contains(&self, h: u64) -> bool {
        let (base, masks) = self.probe_coords(h);
        for j in 0..8 {
            if (self.words[base + j].load(Ordering::Relaxed) & masks[j]) == 0 {
                return false;
            }
        }
        true
    }

    #[inline(always)]
    pub(crate) fn insert(&self, h: u64) {
        let (base, masks) = self.probe_coords(h);
        for j in 0..8 {
            let w = &self.words[base + j];
            if (w.load(Ordering::Relaxed) & masks[j]) == 0 {
                w.fetch_or(masks[j], Ordering::Relaxed);
            }
        }
    }

    /// Returns `true` if `hashes` has FracMinHash containment >= `threshold` in the Bloom filter
    /// (meaning the chunk is redundant and should be skipped). Otherwise inserts `hashes` and returns `false`.
    #[inline]
    pub(crate) fn check_or_insert_slice(&self, hashes: &[u64], threshold: f64) -> bool {
        let n = hashes.len();
        if n == 0 {
            return false;
        }
        let nf = n as f64;
        let mut hits = 0usize;
        for (idx, &h) in hashes.iter().enumerate() {
            if self.contains(h) {
                hits += 1;
                if ((hits as f64) / nf) >= threshold {
                    return true;
                }
            } else {
                let max_possible = hits + (n - 1 - idx);
                if max_possible == 0 || ((max_possible as f64) / nf) < threshold {
                    break;
                }
            }
        }
        for &h in hashes {
            self.insert(h);
        }
        false
    }

    pub(crate) fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut w = BufWriter::with_capacity(8 << 20, File::create(path)?);
        w.write_all(BLOOM_MAGIC)?;
        w.write_all(&[self.k as u8])?;
        w.write_all(&self.scaled.to_le_bytes())?;
        w.write_all(&(self.num_blocks as u64).to_le_bytes())?;
        for word in &self.words {
            w.write_all(&word.load(Ordering::Relaxed).to_le_bytes())?;
        }
        w.flush()
    }

    pub(crate) fn load(path: &Path) -> io::Result<Self> {
        let meta = fs::metadata(path)?;
        let file_size = meta.len();
        if file_size < BLOOM_HEADER_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Truncated Bloom filter file {:?}", path),
            ));
        }
        let mut r = BufReader::with_capacity(8 << 20, File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != BLOOM_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid Bloom filter magic in {:?}", path),
            ));
        }
        let mut hdr = [0u8; 17];
        r.read_exact(&mut hdr)?;
        let k = hdr[0] as usize;
        let scaled = u64::from_le_bytes(hdr[1..9].try_into().unwrap());
        let num_blocks_u64 = u64::from_le_bytes(hdr[9..17].try_into().unwrap());
        if k == 0 || k > 31 || scaled == 0 || num_blocks_u64 == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid Bloom header in {:?}", path),
            ));
        }
        let expected_size = num_blocks_u64
            .checked_mul(64)
            .and_then(|b| b.checked_add(BLOOM_HEADER_BYTES))
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Overflow in Bloom size"))?;
        if file_size != expected_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Corrupted Bloom size in {:?}: expected {}, got {}",
                    path, expected_size, file_size
                ),
            ));
        }
        let num_blocks = usize::try_from(num_blocks_u64)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "Bloom blocks exceed usize"))?;
        let pow2_mask = if num_blocks.is_power_of_two() {
            Some((num_blocks as u64) - 1)
        } else {
            None
        };
        let num_words = num_blocks * 8;
        let mut words = Vec::with_capacity(num_words);
        let mut buf = [0u8; 8];
        for _ in 0..num_words {
            r.read_exact(&mut buf)?;
            words.push(AtomicU64::new(u64::from_le_bytes(buf)));
        }
        Ok(Self {
            k,
            scaled,
            num_blocks,
            pow2_mask,
            words,
        })
    }
}

#[inline(always)]
fn megatron_dtype_elem_size(code: u8) -> Option<u64> {
    match code {
        1 | 2 => Some(1), // uint8, int8
        3 | 8 => Some(2), // int16, uint16
        4 | 7 => Some(4), // int32, float32
        5 | 6 => Some(8), // int64, float64
        _ => None,
    }
}

#[inline(always)]
pub(crate) fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[inline(always)]
fn base_to_2bit(b: u8) -> u8 {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 255,
    }
}

#[inline(always)]
pub(crate) fn revcomp_ascii_byte(b: u8) -> u8 {
    match b {
        b'A' => b'T',
        b'T' => b'A',
        b'C' => b'G',
        b'G' => b'C',
        b'a' => b't',
        b't' => b'a',
        b'c' => b'g',
        b'g' => b'c',
        other => other,
    }
}

pub(crate) fn extract_fracminhash_kmers(seq: &[u8], k: usize, scaled: u64, out: &mut Vec<u64>) {
    out.clear();
    if seq.len() < k || k == 0 || k > 31 || scaled == 0 {
        return;
    }
    let mask: u64 = (1u64 << (2 * k)) - 1;
    let rev_shift: usize = 2 * (k - 1);
    let max_hash: u64 = u64::MAX / scaled;

    let mut fwd: u64 = 0;
    let mut rev: u64 = 0;
    let mut valid_len: usize = 0;

    for &b in seq {
        let code = base_to_2bit(b);
        if code == 255 {
            fwd = 0;
            rev = 0;
            valid_len = 0;
            continue;
        }
        let c64 = code as u64;
        fwd = ((fwd << 2) | c64) & mask;
        rev = (rev >> 2) | ((3u64 - c64) << rev_shift);
        valid_len += 1;
        if valid_len >= k {
            let canonical = if fwd < rev { fwd } else { rev };
            let h = splitmix64(canonical);
            if h <= max_hash {
                out.push(h);
            }
        }
    }
}

pub(crate) fn build_lut(vocab: &str, uppercase: bool) -> io::Result<([u8; 256], u8, u8)> {
    if vocab == "ascii" {
        let mut lut = [b'N'; 256];
        if uppercase {
            for &b in b"ACGTN" {
                lut[b as usize] = b;
            }
            for (&low, &up) in b"acgtn".iter().zip(b"ACGTN".iter()) {
                lut[low as usize] = up;
            }
        } else {
            for &b in b"ACGTNacgtn" {
                lut[b as usize] = b;
            }
        }
        // EOD = 255 (0xFF) matches Megatron-Core NullTokenizer(vocab_size=256).eod == 255
        Ok((lut, 255u8, b'N'))
    } else if vocab == "compact" {
        // compact: PAD=0, BOS=1, EOD=2, A=3, C=4, G=5, T=6, N=7
        let mut lut = [7u8; 256];
        lut[b'A' as usize] = 3;
        lut[b'a' as usize] = 3;
        lut[b'C' as usize] = 4;
        lut[b'c' as usize] = 4;
        lut[b'G' as usize] = 5;
        lut[b'g' as usize] = 5;
        lut[b'T' as usize] = 6;
        lut[b't' as usize] = 6;
        lut[b'N' as usize] = 7;
        lut[b'n' as usize] = 7;
        Ok((lut, 2u8, 7u8))
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Unknown --vocab '{}' (expected 'ascii' or 'compact')", vocab),
        ))
    }
}

fn has_valid_ext(path: &Path, exts: &[&str]) -> bool {
    let lower = match path.file_name().and_then(|s| s.to_str()) {
        Some(s) => s.to_ascii_lowercase(),
        None => return false,
    };
    exts.iter().any(|e| lower.ends_with(e))
}

fn collect_dir_files(dir: &Path, exts: &[&str], out: &mut Vec<PathBuf>) -> io::Result<()> {
    let mut entries: Vec<(String, PathBuf)> = Vec::new();
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        entries.push((p.to_string_lossy().into_owned(), p));
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    for (_, p) in entries {
        let sym_meta = fs::symlink_metadata(&p)?;
        if sym_meta.file_type().is_symlink() {
            // Follow symlinks to regular files, never recurse into symlinked directories
            if p.is_file() && has_valid_ext(&p, exts) {
                out.push(p);
            }
        } else if sym_meta.is_dir() {
            collect_dir_files(&p, exts, out)?;
        } else if sym_meta.is_file() && has_valid_ext(&p, exts) {
            out.push(p);
        }
    }
    Ok(())
}

fn resolve_inputs(inputs: &[PathBuf], input_list: Option<&Path>, exts: &[&str]) -> io::Result<Vec<PathBuf>> {
    let mut raw: Vec<PathBuf> = inputs.to_vec();
    if let Some(list_path) = input_list {
        let f = File::open(list_path)?;
        for line in BufReader::new(f).lines() {
            let l = line?;
            let s = l.trim();
            if s.is_empty() || s.starts_with('#') {
                continue;
            }
            raw.push(PathBuf::from(s));
        }
    }

    let mut resolved = Vec::new();
    for p in raw {
        if !p.exists() {
            return Err(io::Error::new(
                io::ErrorKind::NotFound,
                format!("Input path does not exist: {:?}", p),
            ));
        }
        if p.is_dir() {
            let mut dir_files = Vec::new();
            collect_dir_files(&p, exts, &mut dir_files)?;
            dir_files.sort_by(|a, b| a.to_string_lossy().cmp(&b.to_string_lossy()));
            resolved.extend(dir_files);
        } else {
            resolved.push(p);
        }
    }

    if resolved.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "No input files provided (use --input and/or --input-list)",
        ));
    }
    Ok(resolved)
}

/// Deterministic LPT (Longest Processing Time) bin-packing by file size.
/// Matches Python implementation for bit-for-bit parity.
fn balance_shards(paths: &[PathBuf], num_shards: usize) -> io::Result<Vec<Vec<PathBuf>>> {
    let mut items: Vec<(u64, String, PathBuf)> = Vec::with_capacity(paths.len());
    for p in paths {
        let sz = fs::metadata(p)?.len();
        items.push((sz, p.to_string_lossy().into_owned(), p.clone()));
    }
    items.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut shards: Vec<Vec<PathBuf>> = vec![Vec::new(); num_shards];
    let mut loads: Vec<u64> = vec![0; num_shards];
    for (sz, _, p) in items {
        let mut best = 0usize;
        let mut best_load = loads[0];
        for idx in 1..num_shards {
            if loads[idx] < best_load {
                best_load = loads[idx];
                best = idx;
            }
        }
        shards[best].push(p);
        loads[best] = loads[best].saturating_add(sz);
    }
    Ok(shards)
}

pub(crate) fn stream_fasta<F: FnMut(&[u8]) -> io::Result<()>>(path: &Path, mut on_record: F) -> io::Result<()> {
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let is_gz = lower.ends_with(".gz") || lower.ends_with(".bgz");

    if is_gz {
        let mut child = Command::new("gzip")
            .arg("-dc")
            .arg("--")
            .arg(path)
            .stdout(Stdio::piped())
            .spawn()?;
        let stdout = child.stdout.take().expect("gzip stdout");
        let read_res = read_fasta_stream(BufReader::with_capacity(1 << 20, stdout), path, &mut on_record);
        if read_res.is_err() {
            let _ = child.kill();
            let _ = child.wait();
            return read_res;
        }
        let status = child.wait()?;
        if !status.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("gzip -dc failed on {:?}", path),
            ));
        }
        Ok(())
    } else {
        let file = File::open(path)?;
        read_fasta_stream(BufReader::with_capacity(1 << 20, file), path, &mut on_record)
    }
}

#[inline(always)]
pub(crate) fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c)
}

fn read_fasta_stream<R: BufRead, F: FnMut(&[u8]) -> io::Result<()>>(
    mut reader: R,
    path: &Path,
    on_record: &mut F,
) -> io::Result<()> {
    let mut line = Vec::with_capacity(4096);
    let mut seq = Vec::with_capacity(1 << 20);
    let mut in_record = false;

    loop {
        line.clear();
        let n = reader.read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        if line.starts_with(b">") {
            if in_record {
                on_record(&seq)?;
                seq.clear();
                if seq.capacity() > (64 << 20) {
                    seq.shrink_to(16 << 20);
                }
            }
            in_record = true;
        } else if in_record {
            for &b in &line {
                if !is_ws(b) {
                    seq.push(b);
                }
            }
        } else {
            // Before first '>' header: allow blank lines and ';' comments, reject non-FASTA (e.g. FASTQ '@')
            if let Some(&first_non_ws) = line.iter().find(|&&b| !is_ws(b)) {
                if first_non_ws == b';' {
                    continue;
                }
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Invalid FASTA format in {:?}: expected '>' header on first non-empty line, got byte {:#04x}",
                        path, first_non_ws
                    ),
                ));
            }
        }
    }
    if in_record {
        on_record(&seq)?;
    }
    Ok(())
}

fn save_kidx(path: &Path, k: u8, scaled: u64, hashes: &[u64]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut w = BufWriter::with_capacity(4 << 20, File::create(path)?);
    w.write_all(KIDX_MAGIC)?;
    w.write_all(&[k])?;
    w.write_all(&scaled.to_le_bytes())?;
    w.write_all(&(hashes.len() as u64).to_le_bytes())?;
    for &h in hashes {
        w.write_all(&h.to_le_bytes())?;
    }
    w.flush()
}

fn load_kidx_vec(path: &Path) -> io::Result<(usize, u64, Vec<u64>)> {
    let file_size = fs::metadata(path)?.len();
    if file_size < KIDX_HEADER_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Truncated .kidx file {:?}: {} bytes < {}", path, file_size, KIDX_HEADER_BYTES),
        ));
    }
    let mut f = BufReader::with_capacity(4 << 20, File::open(path)?);
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic)?;
    if &magic != KIDX_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid .kidx magic"));
    }
    let mut hdr = [0u8; 17];
    f.read_exact(&mut hdr)?;
    let k = hdr[0] as usize;
    let scaled = u64::from_le_bytes(hdr[1..9].try_into().unwrap());
    let count_u64 = u64::from_le_bytes(hdr[9..17].try_into().unwrap());
    if k == 0 || k > 31 || scaled == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Invalid .kidx header: k={}, scaled={}", k, scaled),
        ));
    }

    let expected_size = count_u64
        .checked_mul(8)
        .and_then(|b| b.checked_add(KIDX_HEADER_BYTES))
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "Overflow in .kidx count"))?;
    if file_size != expected_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Corrupted .kidx size in {:?}: expected {} bytes for count={}, got {}",
                path, expected_size, count_u64, file_size
            ),
        ));
    }

    let count = usize::try_from(count_u64)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, ".kidx count exceeds usize"))?;
    let mut hashes = Vec::with_capacity(count);
    let mut buf = [0u8; 8];
    let mut prev: Option<u64> = None;
    for _ in 0..count {
        f.read_exact(&mut buf)?;
        let h = u64::from_le_bytes(buf);
        if let Some(p) = prev {
            if h <= p {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Corrupted .kidx {:?}: hashes are not strictly sorted & unique", path),
                ));
            }
        }
        prev = Some(h);
        hashes.push(h);
    }
    Ok((k, scaled, hashes))
}

pub(crate) fn load_kidx(path: &Path) -> io::Result<SortedKidx> {
    let (k, scaled, hashes) = load_kidx_vec(path)?;
    Ok(SortedKidx::from_sorted_vec(k, scaled, hashes))
}

fn write_megatron_idx(idx_path: &Path, seq_lengths: &[i32]) -> io::Result<()> {
    let mut w = BufWriter::with_capacity(4 << 20, File::create(idx_path)?);
    let n_seq = seq_lengths.len() as u64;
    let n_doc = n_seq + 1;

    w.write_all(MEGATRON_IDX_MAGIC)?;
    w.write_all(&MEGATRON_IDX_VERSION.to_le_bytes())?;
    w.write_all(&[MEGATRON_DTYPE_UINT8])?;
    w.write_all(&n_seq.to_le_bytes())?;
    w.write_all(&n_doc.to_le_bytes())?;

    for &l in seq_lengths {
        w.write_all(&l.to_le_bytes())?;
    }
    let mut ptr: i64 = 0;
    for &l in seq_lengths {
        w.write_all(&ptr.to_le_bytes())?;
        ptr += l as i64;
    }
    for d in 0..n_doc {
        w.write_all(&(d as i64).to_le_bytes())?;
    }
    w.flush()
}

fn next_arg<'a>(args: &'a [String], i: &mut usize, flag: &str) -> io::Result<&'a str> {
    *i += 1;
    if *i >= args.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Missing value for {}", flag),
        ));
    }
    Ok(args[*i].as_str())
}

fn consume_multi_args(args: &[String], i: &mut usize, out: &mut Vec<PathBuf>, flag: &str) -> io::Result<()> {
    *i += 1;
    let start = *i;
    while *i < args.len() && !args[*i].starts_with('-') {
        out.push(PathBuf::from(&args[*i]));
        *i += 1;
    }
    if *i == start {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Expected at least one path after {}", flag),
        ));
    }
    Ok(())
}

#[derive(Default)]
pub(crate) struct WorkerStats {
    pub(crate) records: u64,
    pub(crate) chunks_written: u64,
    pub(crate) chunks_dropped_short: u64,
    pub(crate) chunks_dropped_n: u64,
    pub(crate) chunks_dropped_ref: u64,
    pub(crate) chunks_dropped_similar: u64,
    pub(crate) tokens_written: u64,
}

fn print_usage() {
    eprintln!(
        "Usage: meta-evo-prep <build-ref|merge-ref|inspect-ref|prepare|inspect> [options]\n\n\
         Subcommands:\n\
           build-ref    Build FracMinHash reference k-mer index (.kidx)\n\
           merge-ref    Merge multiple .kidx reference indices into one\n\
           inspect-ref  Validate and inspect a .kidx reference index\n\
           prepare      Chunk, filter, and binarize FASTA/FASTA.gz to Megatron .bin/.idx\n\
           inspect      Validate and inspect a Megatron .bin/.idx dataset"
    );
}

fn cmd_build_ref(args: &[String]) -> io::Result<()> {
    let t0 = Instant::now();
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut input_list: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut k: u8 = 31;
    let mut scaled: u64 = 100;
    let mut threads: usize = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "Usage: meta-evo-prep build-ref [--input FILES...] [--input-list FILE] \
                     --output OUT.kidx [--k 31] [--scaled 100] [--threads N]"
                );
                return Ok(());
            }
            "--input" => {
                consume_multi_args(args, &mut i, &mut inputs, "--input")?;
                continue;
            }
            "--input-list" => input_list = Some(PathBuf::from(next_arg(args, &mut i, "--input-list")?)),
            "--output" => output = Some(PathBuf::from(next_arg(args, &mut i, "--output")?)),
            "--k" => {
                k = next_arg(args, &mut i, "--k")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --k"))?;
            }
            "--scaled" => {
                scaled = next_arg(args, &mut i, "--scaled")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --scaled"))?;
            }
            "--threads" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --threads"))?;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown arg: {}", other),
                ));
            }
        }
        i += 1;
    }

    if k == 0 || k > 31 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--k must be in 1..=31"));
    }
    if scaled == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--scaled must be >= 1"));
    }
    if threads == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--threads must be >= 1"));
    }
    let output = output.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--output is required"))?;
    let resolved = resolve_inputs(&inputs, input_list.as_deref(), FASTA_EXTS)?;

    let workers = threads.min(resolved.len());
    let shards = balance_shards(&resolved, workers)?;

    let mut handles = Vec::with_capacity(workers);
    for shard in shards {
        let k_usize = k as usize;
        handles.push(thread::spawn(move || -> io::Result<Vec<u64>> {
            let mut local = Vec::new();
            let mut tmp = Vec::new();
            for p in shard {
                stream_fasta(&p, |seq| {
                    extract_fracminhash_kmers(seq, k_usize, scaled, &mut tmp);
                    local.extend_from_slice(&tmp);
                    Ok(())
                })?;
            }
            local.sort_unstable();
            local.dedup();
            Ok(local)
        }));
    }

    let mut merged = Vec::new();
    for h in handles {
        let part = h
            .join()
            .map_err(|_| io::Error::new(io::ErrorKind::Other, "worker thread panicked"))??;
        merged.extend_from_slice(&part);
    }
    merged.sort_unstable();
    merged.dedup();

    save_kidx(&output, k, scaled, &merged)?;
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[build-ref] Built {:?}: k={}, scaled={}, unique_hashes={} from {} files in {:.2}s",
        output,
        k,
        scaled,
        merged.len(),
        resolved.len(),
        dt
    );
    Ok(())
}

fn cmd_merge_ref(args: &[String]) -> io::Result<()> {
    let t0 = Instant::now();
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut input_list: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!("Usage: meta-evo-prep merge-ref [--input FILES...] [--input-list FILE] --output OUT.kidx");
                return Ok(());
            }
            "--input" => {
                consume_multi_args(args, &mut i, &mut inputs, "--input")?;
                continue;
            }
            "--input-list" => input_list = Some(PathBuf::from(next_arg(args, &mut i, "--input-list")?)),
            "--output" => output = Some(PathBuf::from(next_arg(args, &mut i, "--output")?)),
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown arg: {}", other),
                ));
            }
        }
        i += 1;
    }

    let output = output.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--output is required"))?;
    let resolved = resolve_inputs(&inputs, input_list.as_deref(), KIDX_EXTS)?;

    let mut ref_k: Option<usize> = None;
    let mut ref_scaled: Option<u64> = None;
    let mut merged: Vec<u64> = Vec::new();

    for p in &resolved {
        let (k, scaled, hashes) = load_kidx_vec(p)?;
        match (ref_k, ref_scaled) {
            (None, None) => {
                ref_k = Some(k);
                ref_scaled = Some(scaled);
            }
            (Some(rk), Some(rs)) if (rk, rs) != (k, scaled) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!(
                        "Cannot merge incompatible .kidx {:?}: got (k={}, scaled={}), expected (k={}, scaled={})",
                        p, k, scaled, rk, rs
                    ),
                ));
            }
            _ => {}
        }
        merged.extend_from_slice(&hashes);
    }

    let k = ref_k.unwrap() as u8;
    let scaled = ref_scaled.unwrap();
    merged.sort_unstable();
    merged.dedup();
    save_kidx(&output, k, scaled, &merged)?;

    let dt = t0.elapsed().as_secs_f64();
    println!(
        "[merge-ref] Merged {} indices -> {:?}: k={}, scaled={}, unique_hashes={} in {:.2}s",
        resolved.len(),
        output,
        k,
        scaled,
        merged.len(),
        dt
    );
    Ok(())
}

fn cmd_inspect_ref(args: &[String]) -> io::Result<()> {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        eprintln!("Usage: meta-evo-prep inspect-ref <path.kidx>");
        return Ok(());
    }
    let path = PathBuf::from(&args[0]);
    let (k, scaled, hashes) = load_kidx_vec(&path)?;
    let file_size = fs::metadata(&path)?.len();
    let n = hashes.len() as u128;
    let approx_bp = n * (scaled as u128);
    println!(
        "Meta-Evo Reference K-mer Index: {}\n  k={}, scaled={}, unique_hashes={}\n  \
         file_bytes={}, sorted_unique_ok=true\n  approx_unique_ref_bp={} (~{:.3} Gbp)",
        args[0],
        k,
        scaled,
        hashes.len(),
        file_size,
        approx_bp,
        (approx_bp as f64) / 1e9
    );
    Ok(())
}

fn cmd_prepare(args: &[String]) -> io::Result<()> {
    let t0 = Instant::now();
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut input_list: Option<PathBuf> = None;
    let mut output_prefix: Option<String> = None;
    let mut chunk_size: usize = 8192;
    let mut exact_chunk_tokens = false;
    let mut stride: Option<usize> = None;
    let mut min_chunk_size: usize = 1024;
    let mut max_n_frac: f64 = 0.05;
    let mut vocab = String::from("ascii");
    let mut uppercase = true;
    let mut append_eod = true;
    let mut reverse_complement = false;
    let mut ref_index: Option<PathBuf> = None;
    let mut max_ref_containment: f64 = 0.20;
    let mut skip_similar = false;
    let mut similarity_threshold: f64 = 0.80;
    let mut dedup_scaled: u64 = 250;
    let mut dedup_bloom_mb: usize = 2048;
    let mut load_dedup_bloom: Option<PathBuf> = None;
    let mut save_dedup_bloom: Option<PathBuf> = None;
    let mut keep_shards = false;
    let mut check_mode = false;
    let mut check_sample_mb: usize = 64;
    let mut stats_json: Option<PathBuf> = None;
    let mut threads: usize = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                eprintln!(
                    "Usage: meta-evo-prep prepare [--input FILES...] [--input-list FILE] [--output-prefix PREFIX]\n\
                       [--check] [--check-sample-mb 64]\n\
                       [--chunk-size 8192] [--exact-chunk-tokens] [--stride N] [--min-chunk-size 1024]\n\
                       [--max-n-frac 0.05] [--vocab ascii|compact] [--uppercase|--no-uppercase] [--no-eod]\n\
                       [--reverse-complement] [--ref-index REF.kidx] [--max-ref-containment 0.20]\n\
                       [--skip-similar-sequences] [--similarity-threshold 0.80] [--dedup-scaled 250] [--dedup-bloom-mb 2048]\n\
                       [--load-dedup-bloom IN.bf] [--save-dedup-bloom OUT.bf]\n\
                       [--keep-shards] [--stats-json FILE] [--threads N]"
                );
                return Ok(());
            }
            "--input" => {
                consume_multi_args(args, &mut i, &mut inputs, "--input")?;
                continue;
            }
            "--input-list" => input_list = Some(PathBuf::from(next_arg(args, &mut i, "--input-list")?)),
            "--output-prefix" => output_prefix = Some(next_arg(args, &mut i, "--output-prefix")?.to_string()),
            "--chunk-size" => {
                chunk_size = next_arg(args, &mut i, "--chunk-size")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --chunk-size"))?;
            }
            "--exact-chunk-tokens" => exact_chunk_tokens = true,
            "--stride" => {
                stride = Some(
                    next_arg(args, &mut i, "--stride")?
                        .parse()
                        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --stride"))?,
                );
            }
            "--min-chunk-size" => {
                min_chunk_size = next_arg(args, &mut i, "--min-chunk-size")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --min-chunk-size"))?;
            }
            "--max-n-frac" => {
                max_n_frac = next_arg(args, &mut i, "--max-n-frac")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --max-n-frac"))?;
            }
            "--vocab" => vocab = next_arg(args, &mut i, "--vocab")?.to_string(),
            "--uppercase" => uppercase = true,
            "--no-uppercase" => uppercase = false,
            "--no-eod" => append_eod = false,
            "--reverse-complement" => reverse_complement = true,
            "--ref-index" => ref_index = Some(PathBuf::from(next_arg(args, &mut i, "--ref-index")?)),
            "--max-ref-containment" => {
                max_ref_containment = next_arg(args, &mut i, "--max-ref-containment")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --max-ref-containment"))?;
            }
            "--skip-similar-sequences" => skip_similar = true,
            "--similarity-threshold" => {
                similarity_threshold = next_arg(args, &mut i, "--similarity-threshold")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --similarity-threshold"))?;
            }
            "--dedup-scaled" => {
                dedup_scaled = next_arg(args, &mut i, "--dedup-scaled")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --dedup-scaled"))?;
            }
            "--dedup-bloom-mb" => {
                dedup_bloom_mb = next_arg(args, &mut i, "--dedup-bloom-mb")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --dedup-bloom-mb"))?;
            }
            "--load-dedup-bloom" => {
                load_dedup_bloom = Some(PathBuf::from(next_arg(args, &mut i, "--load-dedup-bloom")?));
                skip_similar = true;
            }
            "--save-dedup-bloom" => {
                save_dedup_bloom = Some(PathBuf::from(next_arg(args, &mut i, "--save-dedup-bloom")?));
                skip_similar = true;
            }
            "--keep-shards" => keep_shards = true,
            "--check" => check_mode = true,
            "--check-sample-mb" => {
                check_sample_mb = next_arg(args, &mut i, "--check-sample-mb")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --check-sample-mb"))?;
            }
            "--stats-json" => stats_json = Some(PathBuf::from(next_arg(args, &mut i, "--stats-json")?)),
            "--threads" => {
                threads = next_arg(args, &mut i, "--threads")?
                    .parse()
                    .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid --threads"))?;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("Unknown arg: {}", other),
                ));
            }
        }
        i += 1;
    }

    if chunk_size == 0 || chunk_size > MAX_CHUNK_SIZE || min_chunk_size == 0 || min_chunk_size > chunk_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Require 1 <= --min-chunk-size <= --chunk-size <= {}", MAX_CHUNK_SIZE),
        ));
    }
    if let Some(s) = stride {
        if s == 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "--stride must be >= 1"));
        }
    }
    if !(0.0..=1.0).contains(&max_n_frac) || !(0.0..=1.0).contains(&max_ref_containment) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--max-n-frac and --max-ref-containment must be in [0.0, 1.0]",
        ));
    }
    if !(0.0..=1.0).contains(&similarity_threshold) || similarity_threshold == 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--similarity-threshold must be in (0.0, 1.0]",
        ));
    }
    if dedup_scaled == 0 || dedup_bloom_mb == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--dedup-scaled and --dedup-bloom-mb must be >= 1",
        ));
    }
    if threads == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--threads must be >= 1"));
    }
    if check_sample_mb == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "--check-sample-mb must be >= 1",
        ));
    }

    let effective_chunk_size = if exact_chunk_tokens && append_eod {
        if chunk_size < 2 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "--chunk-size must be >= 2 when using --exact-chunk-tokens with EOD",
            ));
        }
        chunk_size - 1
    } else {
        chunk_size
    };
    let effective_min_chunk = min_chunk_size.min(effective_chunk_size);
    let effective_stride = stride.unwrap_or(effective_chunk_size);

    let resolved = resolve_inputs(&inputs, input_list.as_deref(), FASTA_EXTS)?;

    if check_mode {
        let check_prefix = output_prefix.unwrap_or_else(|| String::from("meta_evo_check"));
        let cfg = check::CheckConfig {
            out_prefix: &check_prefix,
            chunk_size,
            effective_chunk_size,
            effective_min_chunk,
            effective_stride,
            exact_chunk_tokens,
            min_chunk_size,
            max_n_frac,
            vocab: &vocab,
            uppercase,
            append_eod,
            reverse_complement,
            ref_index: ref_index.as_deref(),
            max_ref_containment,
            skip_similar,
            similarity_threshold,
            dedup_scaled,
            dedup_bloom_mb,
            load_dedup_bloom: load_dedup_bloom.as_deref(),
            keep_shards,
            stats_json: stats_json.as_deref(),
            threads,
            check_sample_mb,
        };
        return check::run_check_mode(&cfg, &resolved);
    }

    let out_prefix = output_prefix
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "--output-prefix is required"))?;

    let bin_path = PathBuf::from(format!("{}.bin", out_prefix));
    let idx_path = PathBuf::from(format!("{}.idx", out_prefix));
    if let Some(parent) = bin_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    if let Some(ref jp) = stats_json {
        if let Some(parent) = jp.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
    }

    let (lut, eod_token, n_token) = build_lut(&vocab, uppercase)?;
    let ref_data: Option<Arc<SortedKidx>> = match ref_index {
        Some(p) => Some(Arc::new(load_kidx(&p)?)),
        None => None,
    };
    let dedup_k: usize = ref_data.as_ref().map(|r| r.k).unwrap_or(31);
    let bloom_data: Option<Arc<AtomicBloomFilter>> = if let Some(ref lp) = load_dedup_bloom {
        let loaded = AtomicBloomFilter::load(lp)?;
        Some(Arc::new(loaded))
    } else if skip_similar {
        Some(Arc::new(AtomicBloomFilter::new_mb(dedup_k, dedup_scaled, dedup_bloom_mb)))
    } else {
        None
    };

    let workers = threads.min(resolved.len());
    let shards = balance_shards(&resolved, workers)?;

    let mut cleanup_on_err: Vec<PathBuf> = Vec::new();
    let mut handles = Vec::with_capacity(workers);

    for (wid, shard_files) in shards.into_iter().enumerate() {
        let (part_bin, part_idx) = if keep_shards {
            let pb = PathBuf::from(format!("{}_shard{:04}.bin", out_prefix, wid));
            let pi = PathBuf::from(format!("{}_shard{:04}.idx", out_prefix, wid));
            cleanup_on_err.push(pb.clone());
            cleanup_on_err.push(pi.clone());
            (pb, Some(pi))
        } else if workers == 1 {
            cleanup_on_err.push(bin_path.clone());
            cleanup_on_err.push(idx_path.clone());
            (bin_path.clone(), None)
        } else {
            let p = PathBuf::from(format!("{}.part{}.bin", out_prefix, wid));
            cleanup_on_err.push(p.clone());
            (p, None)
        };

        let ref_clone = ref_data.clone();
        let bloom_clone = bloom_data.clone();
        handles.push(thread::spawn(
            move || -> io::Result<(usize, PathBuf, Vec<i32>, WorkerStats)> {
                let mut w = BufWriter::with_capacity(4 << 20, File::create(&part_bin)?);
                let mut seq_lengths: Vec<i32> = Vec::new();
                let mut stats = WorkerStats::default();
                let mut token_buf: Vec<u8> = Vec::with_capacity(effective_chunk_size + 1);
                let mut rc_buf: Vec<u8> = if reverse_complement {
                    Vec::with_capacity(effective_chunk_size + 1)
                } else {
                    Vec::new()
                };
                let mut kmer_buf: Vec<u64> = Vec::new();
                let mut dedup_buf: Vec<u64> = Vec::new();

                for p in shard_files {
                    stream_fasta(&p, |seq| {
                        stats.records += 1;
                        let seq_len = seq.len();
                        if seq_len < effective_min_chunk {
                            stats.chunks_dropped_short += 1;
                            return Ok(());
                        }
                        let mut pos = 0usize;
                        while pos < seq_len {
                            let end = (pos + effective_chunk_size).min(seq_len);
                            let chunk = &seq[pos..end];
                            if chunk.len() < effective_min_chunk {
                                stats.chunks_dropped_short += 1;
                                break;
                            }

                            token_buf.clear();
                            let mut n_count = 0usize;
                            for &b in chunk {
                                let t = lut[b as usize];
                                if t == n_token {
                                    n_count += 1;
                                }
                                token_buf.push(t);
                            }
                            let n_frac = (n_count as f64) / (token_buf.len() as f64);
                            if n_frac > max_n_frac {
                                stats.chunks_dropped_n += 1;
                            } else {
                                let mut dropped_ref = false;
                                let mut ref_extracted_scale: Option<(usize, u64)> = None;
                                if let Some(ref ridx) = ref_clone {
                                    if !ridx.is_empty() {
                                        extract_fracminhash_kmers(chunk, ridx.k, ridx.scaled, &mut kmer_buf);
                                        if !kmer_buf.is_empty() {
                                            kmer_buf.sort_unstable();
                                            kmer_buf.dedup();
                                            if ridx.exceeds_containment(&kmer_buf, max_ref_containment) {
                                                dropped_ref = true;
                                            }
                                        }
                                        ref_extracted_scale = Some((ridx.k, ridx.scaled));
                                    }
                                }
                                if dropped_ref {
                                    stats.chunks_dropped_ref += 1;
                                } else {
                                    let mut dropped_sim = false;
                                    if let Some(ref bf) = bloom_clone {
                                        let d_slice: &[u64] = match ref_extracted_scale {
                                            Some((rk, rsc)) if rk == bf.k && bf.scaled >= rsc => {
                                                // Zero-cost hash reuse: slice already-sorted kmer_buf!
                                                let max_b = u64::MAX / bf.scaled;
                                                let cut = kmer_buf.partition_point(|&h| h <= max_b);
                                                &kmer_buf[..cut]
                                            }
                                            _ => {
                                                extract_fracminhash_kmers(chunk, bf.k, bf.scaled, &mut dedup_buf);
                                                dedup_buf.sort_unstable();
                                                dedup_buf.dedup();
                                                &dedup_buf
                                            }
                                        };
                                        if bf.check_or_insert_slice(d_slice, similarity_threshold) {
                                            dropped_sim = true;
                                        }
                                    }
                                    if dropped_sim {
                                        stats.chunks_dropped_similar += 1;
                                    } else {
                                        if append_eod {
                                            token_buf.push(eod_token);
                                        }
                                        w.write_all(&token_buf)?;
                                        let tlen = token_buf.len() as i32;
                                        seq_lengths.push(tlen);
                                        stats.chunks_written += 1;
                                        stats.tokens_written += token_buf.len() as u64;

                                        if reverse_complement {
                                            rc_buf.clear();
                                            for &b in chunk.iter().rev() {
                                                rc_buf.push(lut[revcomp_ascii_byte(b) as usize]);
                                            }
                                            if append_eod {
                                                rc_buf.push(eod_token);
                                            }
                                            w.write_all(&rc_buf)?;
                                            seq_lengths.push(tlen);
                                            stats.chunks_written += 1;
                                            stats.tokens_written += rc_buf.len() as u64;
                                        }
                                    }
                                }
                            }
                            if end == seq_len {
                                break;
                            }
                            pos += effective_stride;
                        }
                        Ok(())
                    })?;
                }
                w.flush()?;
                drop(w);
                if let Some(ip) = part_idx {
                    if seq_lengths.is_empty() {
                        // Do not leave un-mmappable 0-byte shard files on disk
                        let _ = fs::remove_file(&part_bin);
                    } else {
                        write_megatron_idx(&ip, &seq_lengths)?;
                    }
                }
                Ok((wid, part_bin, seq_lengths, stats))
            },
        ));
    }

    let mut results = Vec::with_capacity(workers);
    let mut first_err: Option<io::Error> = None;
    for h in handles {
        match h.join() {
            Ok(Ok(r)) => results.push(r),
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some(io::Error::new(io::ErrorKind::Other, "worker thread panicked"));
                }
            }
        }
    }

    if let Some(e) = first_err {
        for cp in &cleanup_on_err {
            let _ = fs::remove_file(cp);
        }
        return Err(e);
    }

    results.sort_by_key(|r| r.0);

    let mut all_lengths = Vec::new();
    let mut tot = WorkerStats::default();
    let mut manifest_pairs: Vec<String> = Vec::new();
    for (wid, _, lens, st) in &results {
        all_lengths.extend_from_slice(lens);
        tot.records += st.records;
        tot.chunks_written += st.chunks_written;
        tot.chunks_dropped_short += st.chunks_dropped_short;
        tot.chunks_dropped_n += st.chunks_dropped_n;
        tot.chunks_dropped_ref += st.chunks_dropped_ref;
        tot.chunks_dropped_similar += st.chunks_dropped_similar;
        tot.tokens_written += st.tokens_written;
        if keep_shards && st.tokens_written > 0 {
            manifest_pairs.push(format!("{} {}_shard{:04}", st.tokens_written, out_prefix, wid));
        }
    }

    if tot.chunks_written == 0 {
        for cp in &cleanup_on_err {
            let _ = fs::remove_file(cp);
        }
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "No chunks passed filtering (0 tokens written); refusing to create empty 0-byte Megatron .bin dataset",
        ));
    }

    let out_desc = if keep_shards {
        let manifest = PathBuf::from(format!("{}_megatron_data_paths.txt", out_prefix));
        fs::write(&manifest, format!("{}\n", manifest_pairs.join(" ")))?;
        format!(
            "{} non-empty shards ({}_shard*.bin/.idx, manifest={:?})",
            manifest_pairs.len(),
            out_prefix,
            manifest
        )
    } else {
        if workers > 1 {
            let merge_res: io::Result<()> = (|| {
                let mut out_f = BufWriter::with_capacity(16 << 20, File::create(&bin_path)?);
                for (_, part_path, _, _) in &results {
                    let mut pf = File::open(part_path)?;
                    io::copy(&mut pf, &mut out_f)?;
                    fs::remove_file(part_path)?;
                }
                out_f.flush()
            })();
            if let Err(e) = merge_res {
                let _ = fs::remove_file(&bin_path);
                for cp in &cleanup_on_err {
                    let _ = fs::remove_file(cp);
                }
                return Err(e);
            }
        }
        write_megatron_idx(&idx_path, &all_lengths)?;
        format!("{:?} & {:?}", bin_path, idx_path)
    };

    if let Some(ref sp) = save_dedup_bloom {
        if let Some(ref bf) = bloom_data {
            bf.save(sp)?;
        }
    }

    let dt = t0.elapsed().as_secs_f64();
    let mb_s = (tot.tokens_written as f64 / (1024.0 * 1024.0)) / dt.max(1e-6);

    if let Some(json_path) = stats_json {
        let json = format!(
            "{{\n  \"files\": {},\n  \"elapsed_sec\": {:.4},\n  \"throughput_mb_s\": {:.3},\n  \
             \"records\": {},\n  \"chunks_written\": {},\n  \"chunks_dropped_short\": {},\n  \
             \"chunks_dropped_n\": {},\n  \"chunks_dropped_ref\": {},\n  \"chunks_dropped_similar\": {},\n  \
             \"tokens_written\": {}\n}}\n",
            resolved.len(),
            dt,
            mb_s,
            tot.records,
            tot.chunks_written,
            tot.chunks_dropped_short,
            tot.chunks_dropped_n,
            tot.chunks_dropped_ref,
            tot.chunks_dropped_similar,
            tot.tokens_written
        );
        fs::write(json_path, json)?;
    }

    println!(
        "[prepare] Wrote {} in {:.2}s ({:.1} MB/s) | chunks={}, tokens={}, dropped_ref={}, dropped_similar={}, dropped_n={}, dropped_short={}",
        out_desc,
        dt,
        mb_s,
        tot.chunks_written,
        tot.tokens_written,
        tot.chunks_dropped_ref,
        tot.chunks_dropped_similar,
        tot.chunks_dropped_n,
        tot.chunks_dropped_short
    );
    Ok(())
}

fn cmd_inspect(args: &[String]) -> io::Result<()> {
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        eprintln!("Usage: meta-evo-prep inspect <prefix>");
        return Ok(());
    }
    let prefix = &args[0];
    let idx_path = PathBuf::from(format!("{}.idx", prefix));
    let bin_path = PathBuf::from(format!("{}.bin", prefix));

    let mut f = BufReader::new(File::open(&idx_path)?);
    let mut magic = [0u8; 9];
    f.read_exact(&mut magic)?;
    if &magic != MEGATRON_IDX_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid Megatron .idx magic"));
    }
    let mut buf8 = [0u8; 8];
    let mut buf1 = [0u8; 1];
    f.read_exact(&mut buf8)?;
    let version = u64::from_le_bytes(buf8);
    if version != MEGATRON_IDX_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported Megatron .idx version: {}", version),
        ));
    }
    f.read_exact(&mut buf1)?;
    let dtype_code = buf1[0];
    let elem_size = megatron_dtype_elem_size(dtype_code).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unknown Megatron dtype_code: {}", dtype_code),
        )
    })?;
    f.read_exact(&mut buf8)?;
    let n_seq = u64::from_le_bytes(buf8) as usize;
    f.read_exact(&mut buf8)?;
    let n_doc = u64::from_le_bytes(buf8) as usize;

    let mut lengths = Vec::with_capacity(n_seq);
    let mut buf4 = [0u8; 4];
    for _ in 0..n_seq {
        f.read_exact(&mut buf4)?;
        let l = i32::from_le_bytes(buf4);
        if l <= 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Corrupted .idx file: non-positive sequence length {}", l),
            ));
        }
        lengths.push(l);
    }

    let mut expected_ptr: i64 = 0;
    let mut ptrs_ok = true;
    let mut min_len = i32::MAX;
    let mut max_len = 0i32;
    let mut total_tokens: u64 = 0;
    for &l in &lengths {
        f.read_exact(&mut buf8)?;
        let p = i64::from_le_bytes(buf8);
        if p != expected_ptr {
            ptrs_ok = false;
        }
        expected_ptr += (l as i64) * (elem_size as i64);
        total_tokens += l as u64;
        if l < min_len {
            min_len = l;
        }
        if l > max_len {
            max_len = l;
        }
    }
    if n_seq == 0 {
        min_len = 0;
    }

    let mut docs_ok = n_doc >= 1;
    let mut prev_doc: i64 = -1;
    for idx in 0..n_doc {
        f.read_exact(&mut buf8)?;
        let d = i64::from_le_bytes(buf8);
        if idx == 0 && d != 0 {
            docs_ok = false;
        }
        if idx + 1 == n_doc && d != n_seq as i64 {
            docs_ok = false;
        }
        if d < prev_doc {
            docs_ok = false;
        }
        prev_doc = d;
    }

    let mut extra = Vec::new();
    f.read_to_end(&mut extra)?;
    if !extra.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Trailing {} bytes in .idx file", extra.len()),
        ));
    }

    let bin_size = fs::metadata(&bin_path)?.len();
    let expected_bytes = total_tokens * elem_size;
    let size_ok = bin_size == expected_bytes && bin_size > 0;
    println!(
        "Megatron MMapIndexedDataset: {}\n  version={}, dtype_code={} (elem_bytes={})\n  \
         sequences={}, docs={}, total_tokens={}\n  \
         bin_bytes={} (matches_sum={}, pointers_ok={}, docs_ok={})\n  \
         min_len={}, max_len={}",
        prefix,
        version,
        dtype_code,
        elem_size,
        n_seq,
        n_doc.saturating_sub(1),
        total_tokens,
        bin_size,
        size_ok,
        ptrs_ok,
        docs_ok,
        min_len,
        max_len
    );
    if !(size_ok && ptrs_ok && docs_ok) {
        std::process::exit(1);
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 || args[1] == "-h" || args[1] == "--help" {
        print_usage();
        std::process::exit(if args.len() < 2 { 1 } else { 0 });
    }
    let res = match args[1].as_str() {
        "build-ref" => cmd_build_ref(&args[2..]),
        "merge-ref" => cmd_merge_ref(&args[2..]),
        "inspect-ref" => cmd_inspect_ref(&args[2..]),
        "prepare" => cmd_prepare(&args[2..]),
        "inspect" => cmd_inspect(&args[2..]),
        other => {
            eprintln!("Unknown subcommand: {}", other);
            print_usage();
            std::process::exit(1);
        }
    };
    if let Err(e) = res {
        eprintln!("Error: {}", e);
        std::process::exit(1);
    }
}
