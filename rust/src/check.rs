use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Seek, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use crate::{
    build_lut, extract_fracminhash_kmers, is_ws, load_kidx, revcomp_ascii_byte, splitmix64,
    stream_fasta, AtomicBloomFilter, SortedKidx, WorkerStats,
};

const FILE_SIZE_BUCKETS: &[(&str, u64, u64)] = &[
    ("<100KB", 0, 100 * 1024),
    ("100KB-1MB", 100 * 1024, 1024 * 1024),
    ("1MB-10MB", 1024 * 1024, 10 * 1024 * 1024),
    ("10MB-100MB", 10 * 1024 * 1024, 100 * 1024 * 1024),
    ("100MB-1GB", 100 * 1024 * 1024, 1024 * 1024 * 1024),
    (">=1GB", 1024 * 1024 * 1024, u64::MAX),
];

pub struct CheckConfig<'a> {
    pub out_prefix: &'a str,
    pub chunk_size: usize,
    pub effective_chunk_size: usize,
    pub effective_min_chunk: usize,
    pub effective_stride: usize,
    pub exact_chunk_tokens: bool,
    pub min_chunk_size: usize,
    pub max_n_frac: f64,
    pub vocab: &'a str,
    pub uppercase: bool,
    pub append_eod: bool,
    pub reverse_complement: bool,
    pub ref_index: Option<&'a Path>,
    pub max_ref_containment: f64,
    pub skip_similar: bool,
    pub similarity_threshold: f64,
    pub dedup_scaled: u64,
    pub dedup_bloom_mb: usize,
    pub load_dedup_bloom: Option<&'a Path>,
    pub keep_shards: bool,
    pub stats_json: Option<&'a Path>,
    pub threads: usize,
    pub check_sample_mb: usize,
}

#[derive(Clone)]
struct ScalingPoint {
    threads: usize,
    mb_s_no_filter: f64,
    mb_s_with_filter: f64,
}

#[derive(Clone)]
struct HistBucket {
    bucket: &'static str,
    file_count: usize,
    total_disk_bytes: u64,
    share_of_bytes_pct: f64,
}

#[derive(Clone)]
struct Projection {
    id: &'static str,
    label: String,
    input_disk_bytes: u64,
    raw_bp: u64,
    est_output_bin_bytes: u64,
    merge_copy_sec: f64,
    no_filter_sec: f64,
    with_filter_sec: f64,
}

fn fmt_duration(seconds: f64) -> String {
    if seconds < 60.0 {
        format!("{:.1}s", seconds)
    } else if seconds < 3600.0 {
        format!("{:.1}m", seconds / 60.0)
    } else if seconds < 86400.0 {
        format!("{:.2}h", seconds / 3600.0)
    } else {
        format!("{:.2}d ({:.1}h)", seconds / 86400.0, seconds / 3600.0)
    }
}

fn fmt_bytes(num_bytes: f64) -> String {
    const UNITS: &[&str] = &["B", "KB", "MB", "GB", "TB", "PB"];
    let mut val = num_bytes;
    for (i, &u) in UNITS.iter().enumerate() {
        if val < 1024.0 || i + 1 == UNITS.len() {
            return format!("{:.2} {}", val, u);
        }
        val /= 1024.0;
    }
    format!("{:.2} PB", val)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn csv_cell(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn compute_contig_stats(records: &[Vec<u8>]) -> (usize, usize, usize, usize) {
    let mut lengths: Vec<usize> = records.iter().map(|r| r.len()).filter(|&l| l > 0).collect();
    if lengths.is_empty() {
        return (0, 0, 0, 0);
    }
    lengths.sort_unstable_by(|a, b| b.cmp(a));
    let total: u64 = lengths.iter().map(|&l| l as u64).sum();
    let half = (total as f64) / 2.0;
    let mut acc = 0u64;
    let mut n50 = *lengths.last().unwrap();
    for &l in &lengths {
        acc += l as u64;
        if (acc as f64) >= half {
            n50 = l;
            break;
        }
    }
    let median = lengths[lengths.len() / 2];
    (*lengths.last().unwrap(), median, n50, lengths[0])
}

fn write_sample_slice_file(path: &Path, records: &[&Vec<u8>], is_gz: bool) -> io::Result<()> {
    if is_gz {
        let out_file = File::create(path)?;
        let mut child = Command::new("gzip")
            .arg("-3")
            .stdin(Stdio::piped())
            .stdout(Stdio::from(out_file))
            .spawn()?;
        {
            let stdin = child.stdin.take().expect("gzip stdin");
            let mut w = BufWriter::with_capacity(256 * 1024, stdin);
            for r in records {
                w.write_all(b">s\n")?;
                w.write_all(r)?;
                w.write_all(b"\n")?;
            }
            w.flush()?;
        }
        let st = child.wait()?;
        if !st.success() {
            return Err(io::Error::new(io::ErrorKind::Other, "gzip -3 failed on sample slice"));
        }
        Ok(())
    } else {
        let mut w = BufWriter::with_capacity(256 * 1024, File::create(path)?);
        for r in records {
            w.write_all(b">s\n")?;
            w.write_all(r)?;
            w.write_all(b"\n")?;
        }
        w.flush()
    }
}

fn sample_fasta_bounded(path: &Path, max_seq_bytes: usize) -> io::Result<(Vec<Vec<u8>>, u64, usize)> {
    let file_size = fs::metadata(path)?.len();
    if file_size == 0 || max_seq_bytes == 0 {
        return Ok((Vec::new(), 0, 0));
    }
    let lower = path.to_string_lossy().to_ascii_lowercase();
    let is_gz = lower.ends_with(".gz") || lower.ends_with(".bgz");

    let mut records: Vec<Vec<u8>> = Vec::new();
    let mut cur_seq: Vec<u8> = Vec::new();
    let mut line: Vec<u8> = Vec::with_capacity(4096);
    let mut in_record = false;
    let mut seq_read = 0usize;
    let mut hit_limit = false;
    let mut raw_bytes_read = 0u64;

    if is_gz {
        let mut raw_file = File::open(path)?;
        let gz_stdin = raw_file.try_clone()?;
        let mut child = Command::new("gzip")
            .arg("-dc")
            .stdin(Stdio::from(gz_stdin))
            .stdout(Stdio::piped())
            .spawn()?;
        let stdout = child.stdout.take().expect("gzip stdout");
        let mut reader = BufReader::with_capacity(256 * 1024, stdout);

        let parse_res: io::Result<()> = (|| {
            loop {
                line.clear();
                let n = reader.read_until(b'\n', &mut line)?;
                if n == 0 {
                    break;
                }
                if line.starts_with(b">") {
                    if in_record {
                        records.push(std::mem::take(&mut cur_seq));
                    }
                    in_record = true;
                    if seq_read >= max_seq_bytes {
                        hit_limit = true;
                        break;
                    }
                } else if in_record {
                    for &b in &line {
                        if !is_ws(b) {
                            cur_seq.push(b);
                            seq_read += 1;
                            if seq_read >= max_seq_bytes {
                                hit_limit = true;
                                break;
                            }
                        }
                    }
                    if hit_limit {
                        records.push(std::mem::take(&mut cur_seq));
                        in_record = false;
                        break;
                    }
                } else if let Some(&first_non_ws) = line.iter().find(|&&b| !is_ws(b)) {
                    if first_non_ws == b';' {
                        continue;
                    }
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!(
                            "Invalid FASTA format in {:?}: expected '>' header on first non-empty line",
                            path
                        ),
                    ));
                }
            }
            if in_record && !hit_limit {
                records.push(cur_seq);
            }
            Ok(())
        })();

        if parse_res.is_err() || hit_limit {
            let _ = child.kill();
            let _ = child.wait();
            parse_res?;
        } else {
            let status = child.wait()?;
            if !status.success() {
                return Err(io::Error::new(
                    io::ErrorKind::Other,
                    format!("gzip -dc failed on {:?}", path),
                ));
            }
        }
        let pos = raw_file.stream_position().unwrap_or(file_size);
        let consumed = if hit_limit { pos.clamp(1, file_size) } else { file_size };
        Ok((records, consumed, seq_read))
    } else {
        let mut reader = BufReader::with_capacity(256 * 1024, File::open(path)?);
        loop {
            line.clear();
            let n = reader.read_until(b'\n', &mut line)?;
            if n == 0 {
                break;
            }
            raw_bytes_read += n as u64;
            if line.starts_with(b">") {
                if in_record {
                    records.push(std::mem::take(&mut cur_seq));
                }
                in_record = true;
                if seq_read >= max_seq_bytes {
                    hit_limit = true;
                    break;
                }
            } else if in_record {
                for &b in &line {
                    if !is_ws(b) {
                        cur_seq.push(b);
                        seq_read += 1;
                        if seq_read >= max_seq_bytes {
                            hit_limit = true;
                            break;
                        }
                    }
                }
                if hit_limit {
                    records.push(std::mem::take(&mut cur_seq));
                    in_record = false;
                    break;
                }
            } else if let Some(&first_non_ws) = line.iter().find(|&&b| !is_ws(b)) {
                if first_non_ws == b';' {
                    continue;
                }
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "Invalid FASTA format in {:?}: expected '>' header on first non-empty line",
                        path
                    ),
                ));
            }
        }
        if in_record && !hit_limit {
            records.push(cur_seq);
        }
        let consumed = if hit_limit {
            raw_bytes_read.clamp(1, file_size)
        } else {
            file_size
        };
        Ok((records, consumed, seq_read))
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_records_slice(
    records: &[Vec<u8>],
    chunk_size: usize,
    stride: usize,
    min_chunk_size: usize,
    max_n_frac: f64,
    lut: &[u8; 256],
    eod_token: u8,
    n_token: u8,
    append_eod: bool,
    reverse_complement: bool,
    ref_idx: Option<&SortedKidx>,
    max_ref_containment: f64,
    bloom_opt: Option<&AtomicBloomFilter>,
    similarity_threshold: f64,
) -> WorkerStats {
    let mut st = WorkerStats::default();
    let mut token_buf: Vec<u8> = Vec::with_capacity(chunk_size + 1);
    let mut rc_buf: Vec<u8> = if reverse_complement {
        Vec::with_capacity(chunk_size + 1)
    } else {
        Vec::new()
    };
    let mut kmer_buf: Vec<u64> = Vec::new();
    let mut dedup_buf: Vec<u64> = Vec::new();

    for seq in records {
        st.records += 1;
        let seq_len = seq.len();
        if seq_len < min_chunk_size {
            st.chunks_dropped_short += 1;
            continue;
        }
        let mut pos = 0usize;
        while pos < seq_len {
            let end = (pos + chunk_size).min(seq_len);
            let chunk = &seq[pos..end];
            if chunk.len() < min_chunk_size {
                st.chunks_dropped_short += 1;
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
                st.chunks_dropped_n += 1;
            } else {
                let mut dropped_ref = false;
                let mut ref_extracted: Option<(usize, u64)> = None;
                if let Some(ridx) = ref_idx {
                    if !ridx.is_empty() {
                        extract_fracminhash_kmers(chunk, ridx.k, ridx.scaled, &mut kmer_buf);
                        if !kmer_buf.is_empty() {
                            kmer_buf.sort_unstable();
                            kmer_buf.dedup();
                            let hits = kmer_buf.iter().filter(|&&h| ridx.contains(h)).count();
                            if hits > 0 && ((hits as f64) / (kmer_buf.len() as f64)) >= max_ref_containment {
                                dropped_ref = true;
                            }
                        }
                        ref_extracted = Some((ridx.k, ridx.scaled));
                    }
                }
                if dropped_ref {
                    st.chunks_dropped_ref += 1;
                } else {
                    let mut dropped_sim = false;
                    if let Some(bf) = bloom_opt {
                        let d_slice: &[u64] = match ref_extracted {
                            Some((rk, rsc)) if rk == bf.k && bf.scaled >= rsc => {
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
                        st.chunks_dropped_similar += 1;
                    } else {
                        if append_eod {
                            token_buf.push(eod_token);
                        }
                        std::hint::black_box(&token_buf);
                        st.chunks_written += 1;
                        st.tokens_written += token_buf.len() as u64;
                        if reverse_complement {
                            rc_buf.clear();
                            for &b in chunk.iter().rev() {
                                rc_buf.push(lut[revcomp_ascii_byte(b) as usize]);
                            }
                            if append_eod {
                                rc_buf.push(eod_token);
                            }
                            std::hint::black_box(&rc_buf);
                            st.chunks_written += 1;
                            st.tokens_written += rc_buf.len() as u64;
                        }
                    }
                }
            }
            if end == seq_len {
                break;
            }
            pos += stride;
        }
    }
    st
}

fn thread_ladder(max_threads: usize) -> Vec<usize> {
    let mut pts = vec![1usize];
    let mut t = 2usize;
    while t < max_threads {
        pts.push(t);
        t *= 2;
    }
    if !pts.contains(&max_threads) {
        pts.push(max_threads);
    }
    pts
}

pub fn run_check_mode(cfg: &CheckConfig, paths: &[PathBuf]) -> io::Result<()> {
    let out_prefix = PathBuf::from(cfg.out_prefix);
    if let Some(parent) = out_prefix.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    // 1. Inspect folder/input list via metadata() & build file-size histogram
    let mut gz_files = 0usize;
    let mut plain_files = 0usize;
    let mut gz_disk_bytes = 0u64;
    let mut plain_disk_bytes = 0u64;
    let mut bucket_counts = [0usize; FILE_SIZE_BUCKETS.len()];
    let mut bucket_bytes = [0u64; FILE_SIZE_BUCKETS.len()];
    let mut sized_paths: Vec<(u64, String, PathBuf, bool)> = Vec::with_capacity(paths.len());

    for p in paths {
        let sz = fs::metadata(p)?.len();
        let s = p.to_string_lossy().into_owned();
        let low = s.to_ascii_lowercase();
        let is_gz = low.ends_with(".gz") || low.ends_with(".bgz");
        if is_gz {
            gz_files += 1;
            gz_disk_bytes += sz;
        } else {
            plain_files += 1;
            plain_disk_bytes += sz;
        }
        for (b_idx, &(_, lo, hi)) in FILE_SIZE_BUCKETS.iter().enumerate() {
            if sz >= lo && sz < hi {
                bucket_counts[b_idx] += 1;
                bucket_bytes[b_idx] += sz;
                break;
            }
        }
        sized_paths.push((sz, s, p.clone(), is_gz));
    }

    let total_disk_bytes = gz_disk_bytes + plain_disk_bytes;
    let gz_byte_share_pct = if total_disk_bytes > 0 {
        (gz_disk_bytes as f64 / total_disk_bytes as f64) * 100.0
    } else {
        0.0
    };

    let fhist: Vec<HistBucket> = FILE_SIZE_BUCKETS
        .iter()
        .enumerate()
        .map(|(idx, &(label, _, _))| HistBucket {
            bucket: label,
            file_count: bucket_counts[idx],
            total_disk_bytes: bucket_bytes[idx],
            share_of_bytes_pct: if total_disk_bytes > 0 {
                (bucket_bytes[idx] as f64 / total_disk_bytes as f64) * 100.0
            } else {
                0.0
            },
        })
        .collect();

    sized_paths.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    // 2. Stratified sample read up to --check-sample-mb
    let target_sample_bytes = cfg.check_sample_mb * 1024 * 1024;
    let mut sampled_records: Vec<Vec<u8>> = Vec::new();
    let mut sampled_bp = 0usize;
    let mut gz_consumed = 0u64;
    let mut gz_uncompressed = 0u64;
    let mut plain_consumed = 0u64;
    let mut plain_uncompressed = 0u64;

    let n_total = sized_paths.len();
    let step = (n_total / 16).max(1);
    let mut order = Vec::with_capacity(n_total);
    let mut seen = HashSet::with_capacity(n_total);
    for start in 0..step {
        let mut idx = start;
        while idx < n_total {
            if seen.insert(idx) {
                order.push(idx);
            }
            idx += step;
        }
    }

    let mut full_sample_files: Vec<(PathBuf, usize)> = Vec::new();
    for idx in order {
        if sampled_bp >= target_sample_bytes {
            break;
        }
        let (sz, _, ref p, is_gz) = sized_paths[idx];
        if sz == 0 {
            continue;
        }
        let rem = target_sample_bytes - sampled_bp;
        let (recs, consumed, seq_bytes) = sample_fasta_bounded(p, rem)?;
        sampled_records.extend(recs);
        sampled_bp += seq_bytes;
        if consumed == sz && seq_bytes > 0 {
            full_sample_files.push((p.clone(), seq_bytes));
        }
        if is_gz {
            gz_consumed += consumed;
            gz_uncompressed += seq_bytes as u64;
        } else {
            plain_consumed += consumed;
            plain_uncompressed += seq_bytes as u64;
        }
    }

    if sampled_bp == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Sampled 0 sequence bp from input files during --check",
        ));
    }

    let gz_ratio = if gz_consumed > 0 {
        ((gz_uncompressed as f64) / (gz_consumed as f64)).clamp(1.0, 12.0)
    } else {
        3.40
    };
    let plain_ratio = if plain_consumed > 0 {
        ((plain_uncompressed as f64) / (plain_consumed as f64)).clamp(0.5, 1.0)
    } else {
        0.98
    };
    let est_total_bp = ((plain_disk_bytes as f64) * plain_ratio + (gz_disk_bytes as f64) * gz_ratio).round() as u64;
    let seq_bp_per_disk_byte = if total_disk_bytes > 0 {
        (est_total_bp as f64) / (total_disk_bytes as f64)
    } else {
        1.0
    };
    let (min_contig_bp, median_contig_bp, contig_n50_bp, max_contig_bp) =
        compute_contig_stats(&sampled_records);

    // Base composition on up to first 4096 records
    let mut comp_total = 0u64;
    let mut gc_cnt = 0u64;
    let mut n_cnt = 0u64;
    for r in sampled_records.iter().take(4096) {
        comp_total += r.len() as u64;
        for &b in r {
            match b {
                b'G' | b'g' | b'C' | b'c' => gc_cnt += 1,
                b'N' | b'n' => n_cnt += 1,
                _ => {}
            }
        }
    }
    let gc_pct = if comp_total > 0 {
        (gc_cnt as f64 / comp_total as f64) * 100.0
    } else {
        0.0
    };
    let n_pct = if comp_total > 0 {
        (n_cnt as f64 / comp_total as f64) * 100.0
    } else {
        0.0
    };

    // 3. Load real reference index or synthesize a 500k-hash benchmark index
    let (bench_ref, ref_mode_label, use_real_ref_drops) = if let Some(rp) = cfg.ref_index {
        let loaded = load_kidx(rp)?;
        let fname = rp.file_name().and_then(|s| s.to_str()).unwrap_or("ref.kidx");
        let label = format!(
            "User index ({}: k={}, scaled={}, {} hashes)",
            fname,
            loaded.k,
            loaded.scaled,
            loaded.hashes.len()
        );
        (Arc::new(loaded), label, true)
    } else {
        let mut synth: Vec<u64> = (1u64..=500_000).map(splitmix64).collect();
        synth.sort_unstable();
        synth.dedup();
        let label = String::from(
            "Synthetic benchmark index (500k hashes, k=31, scaled=100; pass --ref-index for exact drop rate)",
        );
        (Arc::new(SortedKidx::from_sorted_vec(31, 100, synth)), label, false)
    };

    let (lut, eod_token, n_token) = build_lut(cfg.vocab, cfg.uppercase)?;
    let qual_bloom: Option<AtomicBloomFilter> = if let Some(lp) = cfg.load_dedup_bloom {
        Some(AtomicBloomFilter::load(lp)?)
    } else if cfg.skip_similar {
        // Use a modest 64 MiB cap for the bounded sample quality check unless smaller requested
        Some(AtomicBloomFilter::new_mb(bench_ref.k, cfg.dedup_scaled, cfg.dedup_bloom_mb.min(64)))
    } else {
        None
    };
    let qual_st = eval_records_slice(
        &sampled_records,
        cfg.effective_chunk_size,
        cfg.effective_stride,
        cfg.effective_min_chunk,
        cfg.max_n_frac,
        &lut,
        eod_token,
        n_token,
        cfg.append_eod,
        cfg.reverse_complement,
        if use_real_ref_drops { Some(&bench_ref) } else { None },
        cfg.max_ref_containment,
        qual_bloom.as_ref(),
        cfg.similarity_threshold,
    );

    let rc_mult = if cfg.reverse_complement { 2u64 } else { 1u64 };
    let kept_primary = qual_st.chunks_written / rc_mult;
    let chunks_evaluated = kept_primary
        + qual_st.chunks_dropped_ref
        + qual_st.chunks_dropped_similar
        + qual_st.chunks_dropped_n
        + qual_st.chunks_dropped_short;
    let keep_rate = if chunks_evaluated > 0 {
        (kept_primary as f64) / (chunks_evaluated as f64)
    } else {
        0.0
    };
    let token_per_bp_ratio = if sampled_bp > 0 {
        (qual_st.tokens_written as f64) / (sampled_bp as f64)
    } else {
        rc_mult as f64
    };

    // 4a. True End-to-End File-to-.bin Benchmark on actual files from the inspected folder
    let mut temp_slice_files: Vec<PathBuf> = Vec::new();
    let bench_run_res: io::Result<(f64, f64, Vec<ScalingPoint>, f64)> = (|| {
        if full_sample_files.is_empty() {
            let use_gz_slice = gz_byte_share_pct >= 50.0;
            let n_slices = cfg.threads.max(1);
            for s_idx in 0..n_slices {
                let ext = if use_gz_slice { ".fa.gz" } else { ".fa" };
                let sp = PathBuf::from(format!("{}._check_sample_{}{}", cfg.out_prefix, s_idx, ext));
                temp_slice_files.push(sp.clone());
                let mut sub: Vec<&Vec<u8>> = sampled_records.iter().skip(s_idx).step_by(n_slices).collect();
                if sub.is_empty() {
                    sub.push(&sampled_records[0]);
                }
                let sub_bp: usize = sub.iter().map(|r| r.len()).sum();
                write_sample_slice_file(&sp, &sub, use_gz_slice)?;
                full_sample_files.push((sp, sub_bp));
            }
        }

        let min_e2e_bp = (32 * 1024 * 1024usize).max(sampled_bp.min(target_sample_bytes));
        let mut e2e_tasks: Vec<PathBuf> = Vec::new();
        let mut e2e_bp = 0usize;
        while e2e_bp < min_e2e_bp || e2e_tasks.len() < cfg.threads {
            for (fp, fbp) in &full_sample_files {
                e2e_tasks.push(fp.clone());
                e2e_bp += *fbp;
                if e2e_bp >= min_e2e_bp && e2e_tasks.len() >= cfg.threads {
                    break;
                }
            }
        }

        let run_e2e_file_pass = |ref_opt: Option<Arc<SortedKidx>>| -> io::Result<f64> {
            let w_cnt = cfg.threads.min(e2e_tasks.len().max(1));
            let part_bins: Vec<PathBuf> = (0..w_cnt)
                .map(|wid| PathBuf::from(format!("{}._check_e2e_{}.bin", cfg.out_prefix, wid)))
                .collect();
            let res: io::Result<f64> = (|| {
                let t_s = Instant::now();
                let mut handles = Vec::with_capacity(w_cnt);
                for wid in 0..w_cnt {
                    let shard: Vec<PathBuf> = e2e_tasks.iter().skip(wid).step_by(w_cnt).cloned().collect();
                    let pb = part_bins[wid].clone();
                    let r_clone = ref_opt.clone();
                    let csize = cfg.effective_chunk_size;
                    let cstride = cfg.effective_stride;
                    let cmin = cfg.effective_min_chunk;
                    let mnf = cfg.max_n_frac;
                    let aeod = cfg.append_eod;
                    let rc = cfg.reverse_complement;
                    let mrc = cfg.max_ref_containment;
                    handles.push(thread::spawn(move || -> io::Result<()> {
                        let mut w = BufWriter::with_capacity(4 << 20, File::create(&pb)?);
                        let mut token_buf: Vec<u8> = Vec::with_capacity(csize + 1);
                        let mut rc_buf: Vec<u8> = if rc { Vec::with_capacity(csize + 1) } else { Vec::new() };
                        let mut kmer_buf: Vec<u64> = Vec::new();
                        for p in shard {
                            stream_fasta(&p, |seq| {
                                if seq.len() < cmin {
                                    return Ok(());
                                }
                                let mut pos = 0usize;
                                while pos < seq.len() {
                                    let end = (pos + csize).min(seq.len());
                                    let chunk = &seq[pos..end];
                                    if chunk.len() < cmin {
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
                                    if (n_count as f64) / (token_buf.len() as f64) <= mnf {
                                        let mut drop_r = false;
                                        if let Some(ref ridx) = r_clone {
                                            if !ridx.is_empty() {
                                                extract_fracminhash_kmers(chunk, ridx.k, ridx.scaled, &mut kmer_buf);
                                                if !kmer_buf.is_empty() {
                                                    kmer_buf.sort_unstable();
                                                    kmer_buf.dedup();
                                                    let hits = kmer_buf.iter().filter(|&&h| ridx.contains(h)).count();
                                                    if hits > 0 && ((hits as f64) / (kmer_buf.len() as f64)) >= mrc {
                                                        drop_r = true;
                                                    }
                                                }
                                            }
                                        }
                                        if !drop_r {
                                            if aeod {
                                                token_buf.push(eod_token);
                                            }
                                            w.write_all(&token_buf)?;
                                            if rc {
                                                rc_buf.clear();
                                                for &b in chunk.iter().rev() {
                                                    rc_buf.push(lut[revcomp_ascii_byte(b) as usize]);
                                                }
                                                if aeod {
                                                    rc_buf.push(eod_token);
                                                }
                                                w.write_all(&rc_buf)?;
                                            }
                                        }
                                    }
                                    if end == seq.len() {
                                        break;
                                    }
                                    pos += cstride;
                                }
                                Ok(())
                            })?;
                        }
                        w.flush()
                    }));
                }
                for h in handles {
                    h.join().map_err(|_| io::Error::new(io::ErrorKind::Other, "e2e thread panicked"))??;
                }
                let dt_e2e = t_s.elapsed().as_secs_f64().max(1e-6);
                Ok((e2e_bp as f64 / (1024.0 * 1024.0)) / dt_e2e)
            })();
            for pb in &part_bins {
                let _ = fs::remove_file(pb);
            }
            res
        };

        let e2e_no = run_e2e_file_pass(None)?;
        let e2e_wf = run_e2e_file_pass(Some(bench_ref.clone()))?;

        // 4b. Multi-core strong-scaling curve (1..threads)
        let min_bench_bp = (64 * 1024 * 1024usize).max(sampled_bp.min(target_sample_bytes));
        let mut bench_records: Vec<Vec<u8>> = Vec::new();
        let mut bench_bp = 0usize;
        while bench_bp < min_bench_bp {
            for r in &sampled_records {
                bench_records.push(r.clone());
                bench_bp += r.len();
                if bench_bp >= min_bench_bp {
                    break;
                }
            }
        }
        let bench_arc = Arc::new(bench_records);

        let run_pass = |n_workers: usize, ref_opt: Option<Arc<SortedKidx>>| -> f64 {
            let total_recs = bench_arc.len();
            let active = n_workers.min(total_recs.max(1));
            let t_start = Instant::now();
            let mut handles = Vec::with_capacity(active);
            for wid in 0..active {
                let recs = bench_arc.clone();
                let r_clone = ref_opt.clone();
                let csize = cfg.effective_chunk_size;
                let cstride = cfg.effective_stride;
                let cmin = cfg.effective_min_chunk;
                let mnf = cfg.max_n_frac;
                let aeod = cfg.append_eod;
                let rc = cfg.reverse_complement;
                let mrc = cfg.max_ref_containment;
                handles.push(thread::spawn(move || {
                    let slice: Vec<Vec<u8>> = recs.iter().skip(wid).step_by(active).cloned().collect();
                    eval_records_slice(
                        &slice,
                        csize,
                        cstride,
                        cmin,
                        mnf,
                        &lut,
                        eod_token,
                        n_token,
                        aeod,
                        rc,
                        r_clone.as_deref(),
                        mrc,
                        None,
                        1.0,
                    )
                }));
            }
            for h in handles {
                let _ = h.join();
            }
            let dt = t_start.elapsed().as_secs_f64().max(1e-6);
            (bench_bp as f64 / (1024.0 * 1024.0)) / dt
        };

        let ladder = thread_ladder(cfg.threads);
        let mut scaling = Vec::with_capacity(ladder.len());
        for t_cnt in ladder {
            let s_no = run_pass(t_cnt, None);
            let s_wf = run_pass(t_cnt, Some(bench_ref.clone()));
            scaling.push(ScalingPoint {
                threads: t_cnt,
                mb_s_no_filter: s_no,
                mb_s_with_filter: s_wf,
            });
        }

        // 4c. Target directory sequential disk write benchmark (32 MiB)
        let probe_path = PathBuf::from(format!("{}._check_io_probe.tmp", cfg.out_prefix));
        let probe_bytes = 32usize * 1024 * 1024;
        let probe_buf = vec![b'A'; 4 * 1024 * 1024];
        let disk_write_mb_s = {
            let res: io::Result<f64> = (|| {
                let t_io = Instant::now();
                let f = File::create(&probe_path)?;
                let mut w = BufWriter::with_capacity(4 << 20, f);
                for _ in 0..(probe_bytes / probe_buf.len()) {
                    w.write_all(&probe_buf)?;
                }
                w.flush()?;
                let inner = w.into_inner().map_err(|e| e.into_error())?;
                inner.sync_all()?;
                let elapsed = t_io.elapsed().as_secs_f64().max(1e-6);
                Ok((probe_bytes as f64 / (1024.0 * 1024.0)) / elapsed)
            })();
            let _ = fs::remove_file(&probe_path);
            res?
        };

        Ok((e2e_no, e2e_wf, scaling, disk_write_mb_s))
    })();

    for sp in &temp_slice_files {
        let _ = fs::remove_file(sp);
    }
    let (eff_no, eff_wf, scaling, disk_write_mb_s) = bench_run_res?;

    let top = scaling.last().unwrap();
    let overhead_pct = if eff_no > 0.0 {
        ((eff_no - eff_wf) / eff_no) * 100.0
    } else {
        0.0
    };
    let disk_in_mb_s_no = eff_no / seq_bp_per_disk_byte.max(1e-3);
    let disk_in_mb_s_wf = eff_wf / seq_bp_per_disk_byte.max(1e-3);

    let project_for = |id: &'static str, label: String, disk_bytes: u64, raw_bp: u64| -> Projection {
        let out_bin_bytes = ((raw_bp as f64) * token_per_bp_ratio).round() as u64;
        let merge_sec = if cfg.keep_shards || cfg.threads == 1 {
            0.0
        } else {
            (out_bin_bytes as f64 / (1024.0 * 1024.0)) / disk_write_mb_s.max(1.0)
        };
        let raw_mb = raw_bp as f64 / (1024.0 * 1024.0);
        Projection {
            id,
            label,
            input_disk_bytes: disk_bytes,
            raw_bp,
            est_output_bin_bytes: out_bin_bytes,
            merge_copy_sec: merge_sec,
            no_filter_sec: raw_mb / eff_no.max(1e-3) + merge_sec,
            with_filter_sec: raw_mb / eff_wf.max(1e-3) + merge_sec,
        }
    };

    let one_tb_disk = 1u64 << 40;
    let ten_tb_disk = 10u64 * (1u64 << 40);
    let one_tb_bp = ((one_tb_disk as f64) * seq_bp_per_disk_byte).round() as u64;
    let ten_tb_bp = ((ten_tb_disk as f64) * seq_bp_per_disk_byte).round() as u64;

    let p_half = project_for(
        "inspected_50pct",
        String::from("50% of Inspected Folder"),
        total_disk_bytes / 2,
        est_total_bp / 2,
    );
    let p_ds = project_for(
        "inspected_100pct",
        format!("Inspected Folder ({})", fmt_bytes(total_disk_bytes as f64)),
        total_disk_bytes,
        est_total_bp,
    );
    let p_1t = project_for(
        "like_this_1tb_disk",
        format!("1 TB Like This Folder (~{:.2} Tbp)", (one_tb_bp as f64) / 1e12),
        one_tb_disk,
        one_tb_bp,
    );
    let p_10t = project_for(
        "like_this_10tb_disk",
        format!("10 TB Like This Folder (~{:.1} Tbp)", (ten_tb_bp as f64) / 1e12),
        ten_tb_disk,
        ten_tb_bp,
    );
    let series = vec![p_half, p_ds.clone(), p_1t.clone(), p_10t.clone()];

    let csv_dir = PathBuf::from(format!("{}_check_csv", cfg.out_prefix));
    let csv_files = write_check_csvs(
        &csv_dir,
        cfg,
        paths.len(),
        gz_files,
        plain_files,
        total_disk_bytes,
        gz_disk_bytes,
        plain_disk_bytes,
        gz_byte_share_pct,
        gz_ratio,
        seq_bp_per_disk_byte,
        est_total_bp,
        &fhist,
        sampled_records.len(),
        sampled_bp,
        contig_n50_bp,
        median_contig_bp,
        max_contig_bp,
        gc_pct,
        n_pct,
        chunks_evaluated,
        kept_primary,
        qual_st.chunks_dropped_ref,
        qual_st.chunks_dropped_similar,
        qual_st.chunks_dropped_n,
        qual_st.chunks_dropped_short,
        &ref_mode_label,
        eff_no,
        eff_wf,
        disk_in_mb_s_no,
        disk_in_mb_s_wf,
        top.mb_s_no_filter,
        top.mb_s_with_filter,
        overhead_pct,
        disk_write_mb_s,
        &scaling,
        &series,
    )?;

    let html = render_html(
        cfg,
        paths.len(),
        total_disk_bytes,
        gz_byte_share_pct,
        seq_bp_per_disk_byte,
        est_total_bp,
        &fhist,
        sampled_bp,
        contig_n50_bp,
        median_contig_bp,
        max_contig_bp,
        gc_pct,
        n_pct,
        chunks_evaluated,
        kept_primary,
        qual_st.chunks_dropped_ref,
        qual_st.chunks_dropped_similar,
        qual_st.chunks_dropped_n,
        qual_st.chunks_dropped_short,
        keep_rate * 100.0,
        &ref_mode_label,
        eff_no,
        eff_wf,
        top.mb_s_with_filter,
        overhead_pct,
        disk_write_mb_s,
        &scaling,
        &series,
        &p_ds,
    );

    let md = render_markdown(
        cfg,
        paths.len(),
        gz_files,
        gz_byte_share_pct,
        total_disk_bytes,
        gz_ratio,
        seq_bp_per_disk_byte,
        est_total_bp,
        sampled_bp,
        contig_n50_bp,
        median_contig_bp,
        max_contig_bp,
        gc_pct,
        n_pct,
        keep_rate * 100.0,
        &ref_mode_label,
        eff_no,
        eff_wf,
        &scaling,
        &series,
    );

    let json = render_json(
        cfg,
        paths.len(),
        gz_files,
        plain_files,
        total_disk_bytes,
        gz_disk_bytes,
        plain_disk_bytes,
        gz_byte_share_pct,
        gz_ratio,
        seq_bp_per_disk_byte,
        est_total_bp,
        &fhist,
        sampled_records.len(),
        sampled_bp,
        min_contig_bp,
        median_contig_bp,
        contig_n50_bp,
        max_contig_bp,
        gc_pct,
        n_pct,
        chunks_evaluated,
        kept_primary,
        qual_st.chunks_dropped_ref,
        qual_st.chunks_dropped_similar,
        qual_st.chunks_dropped_n,
        qual_st.chunks_dropped_short,
        keep_rate * 100.0,
        &ref_mode_label,
        eff_no,
        eff_wf,
        disk_in_mb_s_no,
        disk_in_mb_s_wf,
        top.mb_s_no_filter,
        top.mb_s_with_filter,
        overhead_pct,
        disk_write_mb_s,
        &scaling,
        &series,
        &p_ds,
        &p_1t,
        &p_10t,
        &csv_dir,
        &csv_files,
    );

    let html_path = PathBuf::from(format!("{}_check_report.html", cfg.out_prefix));
    let md_path = PathBuf::from(format!("{}_check_report.md", cfg.out_prefix));
    let json_path = match cfg.stats_json {
        Some(p) => p.to_path_buf(),
        None => PathBuf::from(format!("{}_check_report.json", cfg.out_prefix)),
    };
    if let Some(parent) = json_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    fs::write(&html_path, html)?;
    fs::write(&md_path, md)?;
    fs::write(&json_path, json)?;

    let csv_names: Vec<String> = csv_files
        .iter()
        .filter_map(|p| p.file_name().and_then(|s| s.to_str()).map(String::from))
        .collect();

    println!(
        "=== Meta-Evo Inspected Dataset Check (Rust Native Multi-Thread) ===\n  \
         Folder Inventory : {} files ({} gz [{:.1}% bytes], {} plain) | Disk: {} -> {:.2} Gbp ({:.2} bp/disk-byte)\n  \
         Contig & Quality : N50={} bp (median={} bp) | Keep={:.1}%, DropRef={}, DropSim={}, DropN={}, DropShort={} | GC={:.1}%, N={:.3}%\n  \
         E2E Speed ({}T)   : No Filter = {:.1} seq MB/s ({:.1} disk MB/s) | With Filter = {:.1} seq MB/s ({:.1} disk MB/s, {:+.1}%)\n  \
         Dataset-Calibrated ETAs (No Filter -> With Filter):\n    \
           * Inspected Folder ({} / {:.2} Gbp): {} -> {} (Est. .bin: {})\n    \
           * 1 TB Disk Like This Folder (~{:.2} Tbp) : {} -> {}\n    \
           * 10 TB Disk Like This Folder (~{:.1} Tbp): {} -> {}\n  \
         Reports & raw figure CSVs written:\n    \
           * HTML (5 charts): {:?}\n    \
           * Markdown       : {:?}\n    \
           * JSON           : {:?}\n    \
           * CSV tables     : {:?} ({})",
        paths.len(),
        gz_files,
        gz_byte_share_pct,
        plain_files,
        fmt_bytes(total_disk_bytes as f64),
        (est_total_bp as f64) / 1e9,
        seq_bp_per_disk_byte,
        contig_n50_bp,
        median_contig_bp,
        keep_rate * 100.0,
        qual_st.chunks_dropped_ref,
        qual_st.chunks_dropped_similar,
        qual_st.chunks_dropped_n,
        qual_st.chunks_dropped_short,
        gc_pct,
        n_pct,
        cfg.threads,
        eff_no,
        disk_in_mb_s_no,
        eff_wf,
        disk_in_mb_s_wf,
        overhead_pct,
        fmt_bytes(total_disk_bytes as f64),
        (est_total_bp as f64) / 1e9,
        fmt_duration(p_ds.no_filter_sec),
        fmt_duration(p_ds.with_filter_sec),
        fmt_bytes(p_ds.est_output_bin_bytes as f64),
        (one_tb_bp as f64) / 1e12,
        fmt_duration(p_1t.no_filter_sec),
        fmt_duration(p_1t.with_filter_sec),
        (ten_tb_bp as f64) / 1e12,
        fmt_duration(p_10t.no_filter_sec),
        fmt_duration(p_10t.with_filter_sec),
        html_path,
        md_path,
        json_path,
        csv_dir,
        csv_names.join(", ")
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn write_check_csvs(
    csv_dir: &Path,
    cfg: &CheckConfig,
    total_files: usize,
    gz_files: usize,
    plain_files: usize,
    total_disk_bytes: u64,
    gz_disk_bytes: u64,
    plain_disk_bytes: u64,
    gz_byte_share_pct: f64,
    gz_ratio: f64,
    seq_bp_per_disk_byte: f64,
    est_total_bp: u64,
    fhist: &[HistBucket],
    sample_records: usize,
    sample_bp: usize,
    contig_n50_bp: usize,
    median_contig_bp: usize,
    max_contig_bp: usize,
    gc_pct: f64,
    n_pct: f64,
    chunks_evaluated: u64,
    kept_primary: u64,
    dropped_ref: u64,
    dropped_similar: u64,
    dropped_n: u64,
    dropped_short: u64,
    ref_mode_label: &str,
    eff_no: f64,
    eff_wf: f64,
    disk_in_mb_s_no: f64,
    disk_in_mb_s_wf: f64,
    comp_no: f64,
    comp_wf: f64,
    overhead_pct: f64,
    disk_write_mb_s: f64,
    scaling: &[ScalingPoint],
    series: &[Projection],
) -> io::Result<Vec<PathBuf>> {
    fs::create_dir_all(csv_dir)?;
    let eng = "Rust (Native Multi-Thread)";
    let ref_q = csv_cell(ref_mode_label);
    let mut written = Vec::with_capacity(6);

    // 1. throughput_summary.csv (Chart 1)
    let p1 = csv_dir.join("throughput_summary.csv");
    let c1 = format!(
        "engine,threads,metric,throughput_mb_s,disk_input_mb_s,filter_overhead_pct,ref_filter_mode\n\
         {},{},e2e_without_ref_filter,{:.2},{:.2},0.00,{}\n\
         {},{},e2e_with_ref_filter,{:.2},{:.2},{:.2},{}\n\
         {},{},compute_without_ref_filter,{:.2},,0.00,{}\n\
         {},{},compute_with_ref_filter,{:.2},,,{}\n\
         {},{},target_disk_write,{:.2},,,{}\n",
        eng, cfg.threads, eff_no, disk_in_mb_s_no, ref_q,
        eng, cfg.threads, eff_wf, disk_in_mb_s_wf, overhead_pct, ref_q,
        eng, cfg.threads, comp_no, ref_q,
        eng, cfg.threads, comp_wf, ref_q,
        eng, cfg.threads, disk_write_mb_s, ref_q,
    );
    fs::write(&p1, c1)?;
    written.push(p1);

    // 2. runtime_projections.csv (Chart 2 & Table)
    let p2 = csv_dir.join("runtime_projections.csv");
    let mut c2 = String::from(
        "engine,threads,scenario_id,scenario_label,input_disk_bytes,input_disk_gb,raw_bp,raw_gb,\
         est_output_bin_bytes,est_output_bin_gb,keep_shards,merge_copy_sec,merge_copy_hours,\
         eta_no_filter_sec,eta_no_filter_hours,eta_with_filter_sec,eta_with_filter_hours\n",
    );
    for pr in series {
        c2.push_str(&format!(
            "{},{},{},{},{},{:.4},{},{:.4},{},{:.4},{},{:.2},{:.6},{:.2},{:.6},{:.2},{:.6}\n",
            eng,
            cfg.threads,
            pr.id,
            csv_cell(&pr.label),
            pr.input_disk_bytes,
            (pr.input_disk_bytes as f64) / 1e9,
            pr.raw_bp,
            (pr.raw_bp as f64) / 1e9,
            pr.est_output_bin_bytes,
            (pr.est_output_bin_bytes as f64) / 1e9,
            cfg.keep_shards,
            pr.merge_copy_sec,
            pr.merge_copy_sec / 3600.0,
            pr.no_filter_sec,
            pr.no_filter_sec / 3600.0,
            pr.with_filter_sec,
            pr.with_filter_sec / 3600.0,
        ));
    }
    fs::write(&p2, c2)?;
    written.push(p2);

    // 3. thread_scaling.csv (Chart 3)
    let p3 = csv_dir.join("thread_scaling.csv");
    let base_no = scaling.first().map(|s| s.mb_s_no_filter).unwrap_or(1.0).max(1e-6);
    let base_wf = scaling.first().map(|s| s.mb_s_with_filter).unwrap_or(1.0).max(1e-6);
    let mut c3 = String::from(
        "engine,threads,mb_s_no_filter,mb_s_with_filter,\
         speedup_no_filter_vs_1t,speedup_with_filter_vs_1t,\
         parallel_efficiency_no_filter,parallel_efficiency_with_filter\n",
    );
    for s in scaling {
        let sp_no = s.mb_s_no_filter / base_no;
        let sp_wf = s.mb_s_with_filter / base_wf;
        let t = s.threads as f64;
        c3.push_str(&format!(
            "{},{},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4}\n",
            eng,
            s.threads,
            s.mb_s_no_filter,
            s.mb_s_with_filter,
            sp_no,
            sp_wf,
            sp_no / t,
            sp_wf / t,
        ));
    }
    fs::write(&p3, c3)?;
    written.push(p3);

    // 4. sample_chunk_fate.csv (Chart 4 + contig N50)
    let p4 = csv_dir.join("sample_chunk_fate.csv");
    let tot_c = chunks_evaluated.max(1) as f64;
    let mut c4 = String::from(
        "category,chunk_count,fraction,percent,sample_bp,sample_records,\
         contig_n50_bp,median_contig_bp,max_contig_bp,gc_pct,n_pct\n",
    );
    for (cat, cnt) in [
        ("kept", kept_primary),
        ("dropped_ref", dropped_ref),
        ("dropped_similar", dropped_similar),
        ("dropped_high_n", dropped_n),
        ("dropped_short", dropped_short),
    ] {
        let frac = (cnt as f64) / tot_c;
        c4.push_str(&format!(
            "{},{},{:.6},{:.2},{},{},{},{},{},{:.3},{:.4}\n",
            cat,
            cnt,
            frac,
            frac * 100.0,
            sample_bp,
            sample_records,
            contig_n50_bp,
            median_contig_bp,
            max_contig_bp,
            gc_pct,
            n_pct,
        ));
    }
    fs::write(&p4, c4)?;
    written.push(p4);

    // 5. file_size_distribution.csv (Chart 5: Folder File-Size Histogram)
    let p5 = csv_dir.join("file_size_distribution.csv");
    let mut c5 = String::from("bucket,file_count,total_disk_bytes,total_disk_gb,share_of_bytes_pct\n");
    for b in fhist {
        c5.push_str(&format!(
            "{},{},{},{:.6},{:.2}\n",
            b.bucket,
            b.file_count,
            b.total_disk_bytes,
            (b.total_disk_bytes as f64) / 1e9,
            b.share_of_bytes_pct,
        ));
    }
    fs::write(&p5, c5)?;
    written.push(p5);

    // 6. dataset_inventory.csv
    let p6 = csv_dir.join("dataset_inventory.csv");
    let c6 = format!(
        "total_files,gz_files,plain_files,total_disk_bytes,total_disk_gb,gz_disk_bytes,plain_disk_bytes,\
         gz_byte_share_pct,gz_expansion_ratio,seq_bp_per_disk_byte,est_total_bp,est_total_gbp,contig_n50_bp,\
         chunk_size_bp,exact_chunk_tokens,min_chunk_size_bp,max_n_frac,max_ref_containment,reverse_complement,vocab\n\
         {},{},{},{},{:.4},{},{},{:.2},{:.3},{:.4},{},{:.4},{},{},{},{},{:.4},{:.4},{},{}\n",
        total_files,
        gz_files,
        plain_files,
        total_disk_bytes,
        (total_disk_bytes as f64) / 1e9,
        gz_disk_bytes,
        plain_disk_bytes,
        gz_byte_share_pct,
        gz_ratio,
        seq_bp_per_disk_byte,
        est_total_bp,
        (est_total_bp as f64) / 1e9,
        contig_n50_bp,
        cfg.chunk_size,
        cfg.exact_chunk_tokens,
        cfg.min_chunk_size,
        cfg.max_n_frac,
        cfg.max_ref_containment,
        cfg.reverse_complement,
        csv_cell(cfg.vocab),
    );
    fs::write(&p6, c6)?;
    written.push(p6);

    Ok(written)
}

#[allow(clippy::too_many_arguments)]
fn render_html(
    cfg: &CheckConfig,
    total_files: usize,
    total_disk_bytes: u64,
    gz_byte_share_pct: f64,
    seq_bp_per_disk_byte: f64,
    est_total_bp: u64,
    fhist: &[HistBucket],
    sample_bp: usize,
    contig_n50_bp: usize,
    median_contig_bp: usize,
    max_contig_bp: usize,
    gc_pct: f64,
    n_pct: f64,
    chunks_evaluated: u64,
    kept_primary: u64,
    dropped_ref: u64,
    dropped_similar: u64,
    dropped_n: u64,
    dropped_short: u64,
    keep_rate_pct: f64,
    ref_mode_label: &str,
    eff_no: f64,
    eff_wf: f64,
    comp_wf: f64,
    overhead_pct: f64,
    disk_write_mb_s: f64,
    scaling: &[ScalingPoint],
    series: &[Projection],
    p_ds: &Projection,
) -> String {
    let tp_items = [
        ("E2E Pipeline (No Filter)", eff_no, "#2563eb"),
        ("E2E Pipeline (With Filter)", eff_wf, "#7c3aed"),
        ("In-Memory Compute (Filter)", comp_wf, "#6366f1"),
        ("Target Disk Write", disk_write_mb_s, "#059669"),
    ];
    let max_tp = tp_items.iter().map(|x| x.1).fold(1.0f64, f64::max);
    let mut tp_bars = String::new();
    for (idx, (lbl, val, col)) in tp_items.iter().enumerate() {
        let y = 20 + idx * 44;
        let w = ((val / max_tp) * 310.0).max(4.0);
        tp_bars.push_str(&format!(
            "<text x=\"175\" y=\"{}\" text-anchor=\"end\" fill=\"#334155\" font-size=\"12.5\" font-weight=\"600\">{}</text>\
             <rect x=\"186\" y=\"{}\" width=\"{:.1}\" height=\"26\" rx=\"5\" fill=\"{}\"/>\
             <text x=\"{:.1}\" y=\"{}\" fill=\"#0f172a\" font-size=\"12.5\" font-weight=\"700\">{:.1} MB/s</text>",
            y + 18, lbl, y, w, col, 194.0 + w, y + 18, val
        ));
    }

    let max_sec = series
        .iter()
        .map(|r| r.no_filter_sec.max(r.with_filter_sec))
        .fold(1e-3f64, f64::max);
    let mut proj_bars = String::new();
    for (idx, r) in series.iter().enumerate() {
        let y = 16 + idx * 52;
        let w_no = ((r.no_filter_sec / max_sec) * 275.0).max(4.0);
        let w_wf = ((r.with_filter_sec / max_sec) * 275.0).max(4.0);
        proj_bars.push_str(&format!(
            "<text x=\"155\" y=\"{}\" text-anchor=\"end\" fill=\"#334155\" font-size=\"12\" font-weight=\"600\">{}</text>\
             <rect x=\"166\" y=\"{}\" width=\"{:.1}\" height=\"17\" rx=\"3\" fill=\"#2563eb\"/>\
             <text x=\"{:.1}\" y=\"{}\" fill=\"#1e293b\" font-size=\"11.5\">{} (no filter)</text>\
             <rect x=\"166\" y=\"{}\" width=\"{:.1}\" height=\"17\" rx=\"3\" fill=\"#7c3aed\"/>\
             <text x=\"{:.1}\" y=\"{}\" fill=\"#1e293b\" font-size=\"11.5\">{} (with filter)</text>",
            y + 20,
            r.label,
            y,
            w_no,
            173.0 + w_no,
            y + 13,
            fmt_duration(r.no_filter_sec),
            y + 20,
            w_wf,
            173.0 + w_wf,
            y + 33,
            fmt_duration(r.with_filter_sec)
        ));
    }

    let max_sc = scaling
        .iter()
        .map(|p| p.mb_s_no_filter.max(p.mb_s_with_filter))
        .fold(1.0f64, f64::max);
    let n_pts = scaling.len();
    let mut poly_no = String::new();
    let mut poly_wf = String::new();
    let mut dots = String::new();
    let mut x_labels = String::new();
    for (idx, p) in scaling.iter().enumerate() {
        let x = if n_pts > 1 {
            70.0 + (idx as f64 / (n_pts - 1) as f64) * 440.0
        } else {
            290.0
        };
        let y_no = 190.0 - (p.mb_s_no_filter / max_sc) * 145.0;
        let y_wf = 190.0 - (p.mb_s_with_filter / max_sc) * 145.0;
        if idx > 0 {
            poly_no.push(' ');
            poly_wf.push(' ');
        }
        poly_no.push_str(&format!("{:.1},{:.1}", x, y_no));
        poly_wf.push_str(&format!("{:.1},{:.1}", x, y_wf));
        dots.push_str(&format!(
            "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4.5\" fill=\"#2563eb\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#1d4ed8\" font-size=\"11\">{:.0}</text>\
             <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4.5\" fill=\"#7c3aed\"/><text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#6d28d9\" font-size=\"11\">{:.0}</text>",
            x, y_no, x, y_no - 8.0, p.mb_s_no_filter,
            x, y_wf, x, y_wf + 15.0, p.mb_s_with_filter
        ));
        x_labels.push_str(&format!(
            "<text x=\"{:.1}\" y=\"212\" text-anchor=\"middle\" fill=\"#475569\" font-size=\"12\">{}T</text>",
            x, p.threads
        ));
    }

    let tot_c = chunks_evaluated.max(1) as f64;
    let fate_parts = [
        ("Kept", kept_primary, "#10b981"),
        ("Dropped (Ref)", dropped_ref, "#ef4444"),
        ("Dropped (Similar)", dropped_similar, "#ec4899"),
        ("Dropped (High N)", dropped_n, "#f59e0b"),
        ("Dropped (Short)", dropped_short, "#94a3b8"),
    ];
    let mut cur_x = 20.0f64;
    let mut fate_rects = String::new();
    let mut fate_legend = String::new();
    for (idx, (lbl, cnt, col)) in fate_parts.iter().enumerate() {
        let pct = (*cnt as f64 / tot_c) * 100.0;
        let w = (*cnt as f64 / tot_c) * 520.0;
        if w > 0.5 {
            fate_rects.push_str(&format!(
                "<rect x=\"{:.1}\" y=\"22\" width=\"{:.1}\" height=\"30\" fill=\"{}\"/>",
                cur_x, w, col
            ));
            cur_x += w;
        }
        let lx = 20 + (idx % 2) * 270;
        let ly = 78 + (idx / 2) * 24;
        fate_legend.push_str(&format!(
            "<rect x=\"{}\" y=\"{}\" width=\"12\" height=\"12\" rx=\"2\" fill=\"{}\"/>\
             <text x=\"{}\" y=\"{}\" fill=\"#334155\" font-size=\"12.5\">{}: {} ({:.1}%)</text>",
            lx, ly - 11, col, lx + 18, ly, lbl, cnt, pct
        ));
    }

    let max_b_files = fhist.iter().map(|b| b.file_count).max().unwrap_or(1).max(1) as f64;
    let mut hist_bars = String::new();
    for (idx, b) in fhist.iter().enumerate() {
        let x = 45 + idx * 84;
        let h = if b.file_count > 0 {
            ((b.file_count as f64 / max_b_files) * 110.0).max(2.0)
        } else {
            0.0
        };
        let y = 145.0 - h;
        hist_bars.push_str(&format!(
            "<rect x=\"{}\" y=\"{:.1}\" width=\"54\" height=\"{:.1}\" rx=\"4\" fill=\"#0ea5e9\"/>\
             <text x=\"{}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#0f172a\" font-size=\"11\" font-weight=\"600\">{}</text>\
             <text x=\"{}\" y=\"162\" text-anchor=\"middle\" fill=\"#475569\" font-size=\"11\">{}</text>\
             <text x=\"{}\" y=\"176\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"10\">{:.0}% bytes</text>",
            x,
            y,
            h,
            x + 27,
            y - 6.0,
            b.file_count,
            x + 27,
            b.bucket.replace('<', "&lt;").replace('>', "&gt;"),
            x + 27,
            b.share_of_bytes_pct
        ));
    }

    let mut table_rows = String::new();
    for r in series {
        table_rows.push_str(&format!(
            "<tr><td><strong>{}</strong></td><td>{}</td><td>{} ({:.2} Gbp)</td><td>{}</td>\
             <td><strong>{}</strong></td><td><strong>{}</strong></td><td>{}</td></tr>",
            r.label,
            fmt_bytes(r.input_disk_bytes as f64),
            fmt_bytes(r.raw_bp as f64),
            (r.raw_bp as f64) / 1e9,
            fmt_bytes(r.est_output_bin_bytes as f64),
            fmt_duration(r.no_filter_sec),
            fmt_duration(r.with_filter_sec),
            fmt_duration(r.merge_copy_sec),
        ));
    }

    format!(
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n\
         <title>Meta-Evo Dataset Inspection &amp; Runtime Projection Report</title>\n\
         <style>\n\
         body {{ font-family: -apple-system, BlinkMacSystemFont, \"Segoe UI\", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 28px; }}\n\
         .wrap {{ max-width: 1180px; margin: 0 auto; }}\n\
         h1 {{ margin: 0 0 6px 0; font-size: 24px; }}\n\
         .sub {{ color: #475569; font-size: 14px; margin-bottom: 22px; }}\n\
         .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 22px; }}\n\
         .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); }}\n\
         .kpi .lbl {{ color: #64748b; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}\n\
         .kpi .val {{ font-size: 22px; font-weight: 700; margin-top: 4px; color: #0f172a; }}\n\
         .kpi .note {{ color: #475569; font-size: 12px; margin-top: 4px; }}\n\
         .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 18px; margin-bottom: 18px; }}\n\
         .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.03); margin-bottom: 18px; }}\n\
         .card h2 {{ margin: 0 0 12px 0; font-size: 16px; color: #1e293b; }}\n\
         table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}\n\
         th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid #e2e8f0; }}\n\
         th {{ background: #f1f5f9; color: #334155; font-weight: 600; }}\n\
         .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 12px; background: #ede9fe; color: #5b21b6; font-weight: 600; }}\n\
         </style>\n</head>\n<body>\n<div class=\"wrap\">\n\
         <h1>Meta-Evo Inspected Dataset &amp; Runtime Projection Report</h1>\n\
         <div class=\"sub\">Engine: <strong>Rust (Native Multi-Thread)</strong> &bull; Threads: <strong>{}</strong> &bull; Chunk Size: <strong>{} bp</strong> &bull; Ref Index: <span class=\"badge\">{}</span></div>\n\
         <div class=\"kpis\">\n\
           <div class=\"kpi\"><div class=\"lbl\">Inspected Folder Footprint</div><div class=\"val\">{}</div><div class=\"note\">{} files ({:.1}% compressed .gz/.bgz bytes)</div></div>\n\
           <div class=\"kpi\"><div class=\"lbl\">Extrapolated Folder Sequence</div><div class=\"val\">{:.2} Gbp</div><div class=\"note\">{:.2} bp / disk byte (N50: {} bp)</div></div>\n\
           <div class=\"kpi\"><div class=\"lbl\">Measured E2E Speed (No / Filter)</div><div class=\"val\">{:.0} / {:.0} MB/s</div><div class=\"note\">Real file+gzip+disk benchmark ({:+.1}% filter cost)</div></div>\n\
           <div class=\"kpi\"><div class=\"lbl\">Inspected Dataset ETA</div><div class=\"val\">{} &rarr; {}</div><div class=\"note\">Est. .bin: {} (keep {:.1}%)</div></div>\n\
         </div>\n\
         <div class=\"grid\">\n\
           <div class=\"card\" style=\"margin-bottom:0\"><h2>1. End-to-End Throughput on Sampled Files ({} Threads)</h2><svg viewBox=\"0 0 580 200\" width=\"100%\">{}</svg></div>\n\
           <div class=\"card\" style=\"margin-bottom:0\"><h2>2. Dataset-Calibrated Runtime Projections (Using Folder Profile)</h2><svg viewBox=\"0 0 580 228\" width=\"100%\">{}</svg></div>\n\
           <div class=\"card\" style=\"margin-bottom:0\"><h2>3. Multi-Core Strong Scaling Curve (MB/s vs. Threads)</h2>\
             <svg viewBox=\"0 0 560 228\" width=\"100%\">\
               <line x1=\"60\" y1=\"190\" x2=\"525\" y2=\"190\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\
               <line x1=\"60\" y1=\"35\" x2=\"60\" y2=\"190\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>\
               <polyline fill=\"none\" stroke=\"#2563eb\" stroke-width=\"2.5\" points=\"{}\"/>\
               <polyline fill=\"none\" stroke=\"#7c3aed\" stroke-width=\"2.5\" stroke-dasharray=\"5,3\" points=\"{}\"/>\
               {}{}\
               <rect x=\"310\" y=\"10\" width=\"12\" height=\"4\" fill=\"#2563eb\"/><text x=\"327\" y=\"15\" font-size=\"11\" fill=\"#334155\">No Filter</text>\
               <rect x=\"405\" y=\"10\" width=\"12\" height=\"4\" fill=\"#7c3aed\"/><text x=\"422\" y=\"15\" font-size=\"11\" fill=\"#334155\">With Ref Filter</text>\
             </svg>\
           </div>\n\
           <div class=\"card\" style=\"margin-bottom:0\"><h2>4. Sampled Chunk Fate &amp; Contig Structure ({:.1} Mbp)</h2>\
             <svg viewBox=\"0 0 560 142\" width=\"100%\"><rect x=\"20\" y=\"22\" width=\"520\" height=\"30\" rx=\"5\" fill=\"#f1f5f9\"/>{}{}</svg>\
             <div style=\"font-size:12.5px;color:#475569;margin-top:4px;\">Contig N50: <strong>{} bp</strong> (median {} bp, max {} bp) &bull; GC: <strong>{:.2}%</strong> &bull; N: <strong>{:.3}%</strong></div>\
           </div>\n\
         </div>\n\
         <div class=\"card\"><h2>5. Inspected Folder File-Size Distribution ({} files)</h2>\
           <svg viewBox=\"0 0 560 186\" width=\"100%\"><line x1=\"35\" y1=\"145\" x2=\"545\" y2=\"145\" stroke=\"#cbd5e1\" stroke-width=\"1\"/>{}</svg>\
         </div>\n\
         <div class=\"card\"><h2>Dataset-Calibrated Runtime &amp; Storage Table (Using Inspected Folder Mix: {:.2} bp/disk-byte, {:.1}% keep)</h2>\
           <table><thead><tr><th>Scenario</th><th>Input Disk Size</th><th>Raw Sequence (bp)</th><th>Est. Megatron .bin</th><th>ETA (No Filter)</th><th>ETA (With Ref Filter)</th><th>Merge Copy ({})</th></tr></thead>\
           <tbody>{}</tbody></table>\
         </div>\n</div>\n</body>\n</html>\n",
        cfg.threads,
        cfg.chunk_size,
        ref_mode_label,
        fmt_bytes(total_disk_bytes as f64),
        total_files,
        gz_byte_share_pct,
        (est_total_bp as f64) / 1e9,
        seq_bp_per_disk_byte,
        contig_n50_bp,
        eff_no,
        eff_wf,
        overhead_pct,
        fmt_duration(p_ds.no_filter_sec),
        fmt_duration(p_ds.with_filter_sec),
        fmt_bytes(p_ds.est_output_bin_bytes as f64),
        keep_rate_pct,
        cfg.threads,
        tp_bars,
        proj_bars,
        poly_no,
        poly_wf,
        dots,
        x_labels,
        (sample_bp as f64) / 1e6,
        fate_rects,
        fate_legend,
        contig_n50_bp,
        median_contig_bp,
        max_contig_bp,
        gc_pct,
        n_pct,
        total_files,
        hist_bars,
        seq_bp_per_disk_byte,
        keep_rate_pct,
        if cfg.keep_shards { "OFF" } else { "ON" },
        table_rows,
    )
}

#[allow(clippy::too_many_arguments)]
fn render_markdown(
    cfg: &CheckConfig,
    total_files: usize,
    gz_files: usize,
    gz_byte_share_pct: f64,
    total_disk_bytes: u64,
    gz_ratio: f64,
    seq_bp_per_disk_byte: f64,
    est_total_bp: u64,
    sample_bp: usize,
    contig_n50_bp: usize,
    median_contig_bp: usize,
    max_contig_bp: usize,
    gc_pct: f64,
    n_pct: f64,
    keep_rate_pct: f64,
    ref_mode_label: &str,
    eff_no: f64,
    eff_wf: f64,
    scaling: &[ScalingPoint],
    series: &[Projection],
) -> String {
    let t_labels: Vec<String> = scaling.iter().map(|p| format!("\"{}T\"", p.threads)).collect();
    let t_no: Vec<String> = scaling.iter().map(|p| format!("{:.1}", p.mb_s_no_filter)).collect();
    let t_wf: Vec<String> = scaling.iter().map(|p| format!("{:.1}", p.mb_s_with_filter)).collect();
    let max_y = (scaling.iter().map(|p| p.mb_s_no_filter).fold(10.0f64, f64::max) * 1.15).round();

    let s_labels: Vec<String> = series.iter().map(|r| format!("\"{}\"", r.label)).collect();
    let s_no_h: Vec<String> = series.iter().map(|r| format!("{:.3}", r.no_filter_sec / 3600.0)).collect();
    let s_wf_h: Vec<String> = series.iter().map(|r| format!("{:.3}", r.with_filter_sec / 3600.0)).collect();
    let max_h = (series
        .iter()
        .map(|r| r.no_filter_sec.max(r.with_filter_sec) / 3600.0)
        .fold(0.05f64, f64::max)
        * 1.15)
        .max(0.05);

    let mut rows_md = String::new();
    for r in series {
        rows_md.push_str(&format!(
            "| **{}** | {} | {} ({:.2} Gbp) | {} | **{}** | **{}** |\n",
            r.label,
            fmt_bytes(r.input_disk_bytes as f64),
            fmt_bytes(r.raw_bp as f64),
            (r.raw_bp as f64) / 1e9,
            fmt_bytes(r.est_output_bin_bytes as f64),
            fmt_duration(r.no_filter_sec),
            fmt_duration(r.with_filter_sec),
        ));
    }

    format!(
        "# Meta-Evo Inspected Dataset & Runtime Projection Report\n\n\
         - **Engine:** `Rust (Native Multi-Thread)` (`{}` threads)\n\
         - **Reference Filter Mode:** `{}`\n\
         - **Inspected Folder Footprint:** `{}` across `{}` files (`{}` `.gz/.bgz` = `{:.1}%` of disk bytes; measured `.gz` expansion `{:.2}x`; overall `{:.2}` sequence bp per input disk byte)\n\
         - **Extrapolated Sequence in Folder:** `{:.2} Gbp` (`{}`)\n\
         - **Sampled Contig & Sequence Profile (`{:.2} Mbp`):** Contig N50 `{} bp` (median `{} bp`, max `{} bp`), GC `{:.2}%`, N `{:.3}%`, Keep rate `{:.1}%`\n\
         - **Measured End-to-End Speed (File+Gzip+Write):** `{:.1} MB/s` (no filter) vs. `{:.1} MB/s` (with filter)\n\n\
         ## Dataset-Calibrated Projections ({} Threads)\n\n\
         All scale rows below use **this inspected folder's exact compression mix (`{:.2}` bp/disk-byte), chunk keep-rate (`{:.1}%`), and end-to-end file/gzip/disk throughput**:\n\n\
         | Scenario | Input Disk | Raw Sequence | Est. `.bin` Output | ETA (No Filter) | ETA (With Filter) |\n\
         | :--- | :--- | :--- | :--- | :--- | :--- |\n\
         {}\n\
         ## Multi-Core Throughput Scaling (MB/s)\n\n\
         ```mermaid\n\
         xychart-beta\n\
             title \"Multi-Core Throughput Scaling (MB/s)\"\n\
             x-axis [{}]\n\
             y-axis \"Throughput (MB/s)\" 0 --> {:.0}\n\
             bar [{}]\n\
             line [{}]\n\
         ```\n\n\
         ## Dataset-Calibrated Processing Time (Hours)\n\n\
         ```mermaid\n\
         xychart-beta\n\
             title \"Estimated Processing Time Based on Inspected Dataset Profile (Hours)\"\n\
             x-axis [{}]\n\
             y-axis \"Hours\" 0 --> {:.3}\n\
             bar [{}]\n\
             bar [{}]\n\
         ```\n",
        cfg.threads,
        ref_mode_label,
        fmt_bytes(total_disk_bytes as f64),
        total_files,
        gz_files,
        gz_byte_share_pct,
        gz_ratio,
        seq_bp_per_disk_byte,
        (est_total_bp as f64) / 1e9,
        fmt_bytes(est_total_bp as f64),
        (sample_bp as f64) / 1e6,
        contig_n50_bp,
        median_contig_bp,
        max_contig_bp,
        gc_pct,
        n_pct,
        keep_rate_pct,
        eff_no,
        eff_wf,
        cfg.threads,
        seq_bp_per_disk_byte,
        keep_rate_pct,
        rows_md,
        t_labels.join(", "),
        max_y,
        t_no.join(", "),
        t_wf.join(", "),
        s_labels.join(", "),
        max_h,
        s_no_h.join(", "),
        s_wf_h.join(", ")
    )
}

#[allow(clippy::too_many_arguments)]
fn render_json(
    cfg: &CheckConfig,
    total_files: usize,
    gz_files: usize,
    plain_files: usize,
    total_disk_bytes: u64,
    gz_disk_bytes: u64,
    plain_disk_bytes: u64,
    gz_byte_share_pct: f64,
    gz_ratio: f64,
    seq_bp_per_disk_byte: f64,
    est_total_bp: u64,
    fhist: &[HistBucket],
    sample_records: usize,
    sample_bp: usize,
    min_contig_bp: usize,
    median_contig_bp: usize,
    contig_n50_bp: usize,
    max_contig_bp: usize,
    gc_pct: f64,
    n_pct: f64,
    chunks_evaluated: u64,
    kept_primary: u64,
    dropped_ref: u64,
    dropped_similar: u64,
    dropped_n: u64,
    dropped_short: u64,
    keep_rate_pct: f64,
    ref_mode_label: &str,
    eff_no: f64,
    eff_wf: f64,
    disk_in_mb_s_no: f64,
    disk_in_mb_s_wf: f64,
    comp_no: f64,
    comp_wf: f64,
    overhead_pct: f64,
    disk_write_mb_s: f64,
    scaling: &[ScalingPoint],
    series: &[Projection],
    p_ds: &Projection,
    p_1t: &Projection,
    p_10t: &Projection,
    csv_dir: &Path,
    csv_files: &[PathBuf],
) -> String {
    let hist_items: Vec<String> = fhist
        .iter()
        .map(|b| {
            format!(
                "      {{\"bucket\": \"{}\", \"file_count\": {}, \"total_disk_bytes\": {}, \"share_of_bytes_pct\": {:.2}}}",
                json_escape(b.bucket),
                b.file_count,
                b.total_disk_bytes,
                b.share_of_bytes_pct
            )
        })
        .collect();

    let sc_items: Vec<String> = scaling
        .iter()
        .map(|s| {
            format!(
                "    {{\"threads\": {}, \"mb_s_no_filter\": {:.2}, \"mb_s_with_filter\": {:.2}}}",
                s.threads, s.mb_s_no_filter, s.mb_s_with_filter
            )
        })
        .collect();

    let proj_json = |p: &Projection| -> String {
        format!(
            "{{\"id\": \"{}\", \"label\": \"{}\", \"input_disk_bytes\": {}, \"raw_bp\": {}, \"est_output_bin_bytes\": {}, \"merge_copy_sec\": {:.2}, \"no_filter_sec\": {:.2}, \"with_filter_sec\": {:.2}}}",
            p.id,
            json_escape(&p.label),
            p.input_disk_bytes,
            p.raw_bp,
            p.est_output_bin_bytes,
            p.merge_copy_sec,
            p.no_filter_sec,
            p.with_filter_sec
        )
    };

    let series_items: Vec<String> = series.iter().map(|p| format!("    {}", proj_json(p))).collect();
    let csv_json_items: Vec<String> = csv_files
        .iter()
        .map(|p| format!("    \"{}\"", json_escape(&p.to_string_lossy())))
        .collect();

    format!(
        "{{\n  \"engine\": \"Rust (Native Multi-Thread)\",\n  \
         \"config\": {{\n    \"chunk_size\": {},\n    \"exact_chunk_tokens\": {},\n    \
         \"min_chunk_size\": {},\n    \"max_n_frac\": {},\n    \"vocab\": \"{}\",\n    \
         \"reverse_complement\": {},\n    \"keep_shards\": {},\n    \"max_ref_containment\": {},\n    \
         \"check_sample_mb\": {}\n  }},\n  \
         \"inventory\": {{\n    \"total_files\": {},\n    \"gz_files\": {},\n    \"plain_files\": {},\n    \
         \"total_disk_bytes\": {},\n    \"gz_disk_bytes\": {},\n    \"plain_disk_bytes\": {},\n    \
         \"gz_byte_share_pct\": {:.2},\n    \"gz_expansion_ratio\": {:.3},\n    \
         \"seq_bp_per_disk_byte\": {:.4},\n    \"est_total_bp\": {},\n    \
         \"file_size_histogram\": [\n{}\n    ]\n  }},\n  \
         \"sample_quality\": {{\n    \"sample_records\": {},\n    \"sample_bp\": {},\n    \
         \"min_contig_bp\": {},\n    \"median_contig_bp\": {},\n    \"contig_n50_bp\": {},\n    \"max_contig_bp\": {},\n    \
         \"gc_pct\": {:.3},\n    \"n_pct\": {:.4},\n    \"chunks_evaluated\": {},\n    \
         \"chunks_kept_primary\": {},\n    \"chunks_dropped_ref\": {},\n    \"chunks_dropped_similar\": {},\n    \"chunks_dropped_n\": {},\n    \
         \"chunks_dropped_short\": {},\n    \"keep_rate_pct\": {:.2}\n  }},\n  \
         \"throughput\": {{\n    \"threads\": {},\n    \"ref_filter_mode\": \"{}\",\n    \
         \"mb_s_no_filter\": {:.2},\n    \"mb_s_with_filter\": {:.2},\n    \
         \"disk_in_mb_s_no_filter\": {:.2},\n    \"disk_in_mb_s_with_filter\": {:.2},\n    \
         \"compute_mb_s_no_filter\": {:.2},\n    \"compute_mb_s_with_filter\": {:.2},\n    \
         \"filter_overhead_pct\": {:.2},\n    \"disk_write_mb_s\": {:.2}\n  }},\n  \
         \"thread_scaling\": [\n{}\n  ],\n  \
         \"projection_series\": [\n{}\n  ],\n  \
         \"projections\": {{\n    \"dataset\": {},\n    \"one_tb\": {},\n    \"ten_tb\": {}\n  }},\n  \
         \"csv_dir\": \"{}\",\n  \
         \"csv_files\": [\n{}\n  ]\n}}\n",
        cfg.chunk_size,
        cfg.exact_chunk_tokens,
        cfg.min_chunk_size,
        cfg.max_n_frac,
        json_escape(cfg.vocab),
        cfg.reverse_complement,
        cfg.keep_shards,
        cfg.max_ref_containment,
        cfg.check_sample_mb,
        total_files,
        gz_files,
        plain_files,
        total_disk_bytes,
        gz_disk_bytes,
        plain_disk_bytes,
        gz_byte_share_pct,
        gz_ratio,
        seq_bp_per_disk_byte,
        est_total_bp,
        hist_items.join(",\n"),
        sample_records,
        sample_bp,
        min_contig_bp,
        median_contig_bp,
        contig_n50_bp,
        max_contig_bp,
        gc_pct,
        n_pct,
        chunks_evaluated,
        kept_primary,
        dropped_ref,
        dropped_similar,
        dropped_n,
        dropped_short,
        keep_rate_pct,
        cfg.threads,
        json_escape(ref_mode_label),
        eff_no,
        eff_wf,
        disk_in_mb_s_no,
        disk_in_mb_s_wf,
        comp_no,
        comp_wf,
        overhead_pct,
        disk_write_mb_s,
        sc_items.join(",\n"),
        series_items.join(",\n"),
        proj_json(p_ds),
        proj_json(p_1t),
        proj_json(p_10t),
        json_escape(&csv_dir.to_string_lossy()),
        csv_json_items.join(",\n")
    )
}
