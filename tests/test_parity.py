#!/usr/bin/env python3
"""
Comprehensive parity & regression test suite for Rust and Python Mykra preprocessors.

Verifies:
  1. Bit-for-bit .kidx parity including sequences > KMER_WINDOW_BP (window boundary correctness)
  2. merge-ref and inspect-ref parity + rejection of incompatible (k, scaled) merges
  3. Bit-for-bit .bin & .idx parity across FASTA, .fa.gz, CRLF, internal spaces, empty records, IUPAC bases
  4. Reverse-complement augmentation (--reverse-complement) & soft-masking (--no-uppercase)
  5. --exact-chunk-tokens, --vocab compact, --keep-shards (dropping 0-byte shards!), nested --stats-json dir
  6. Symlinked FASTA file inclusion + symlinked directory cycle immunity
  7. Rejection of FASTQ files (even with '>' in quality scores), 0-chunk outputs, corrupt .kidx/.idx, and bad CLI flags
"""

import gzip
import json
import os
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUST_BIN = ROOT / "rust" / "target" / "release" / "mykra-prep"
PY_BIN = ROOT / "python" / "mykra_prep.py"


def rand_dna(rng: random.Random, length: int, lower_prob: float = 0.0) -> str:
    bases = "ACGT"
    if lower_prob == 0.0:
        return "".join(rng.choices(bases, k=length))
    out = []
    for _ in range(length):
        b = rng.choice(bases)
        out.append(b.lower() if rng.random() < lower_prob else b)
    return "".join(out)


def revcomp(seq: str) -> str:
    tbl = str.maketrans("ACGTacgt", "TGCAtgca")
    return seq.translate(tbl)[::-1]


def mutate_dna(rng: random.Random, seq: str, rate: float) -> str:
    bases = "ACGT"
    return "".join(
        rng.choice([b for b in bases if b != c]) if rng.random() < rate else c
        for c in seq
    )


def test_windowed_kidx_merge_and_core_parity() -> None:
    rng = random.Random(42)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)

        # Reference 1 (> 524,288 bp to test Python window boundary) + Reference 2 (merged via merge-ref)
        ref_long1 = rand_dna(rng, 550_000)
        ref_long2 = rand_dna(rng, 50_000)
        ref_fa1 = d / "ref1.fna"
        ref_fa2 = d / "ref2.fna"
        ref_fa1.write_text(f"; leading FASTA comment allowed\n\n>ref_chr1\n{ref_long1}\n>empty_trailing\n")
        ref_fa2.write_text(f">ref_chr2\n{ref_long2}\n")

        kidx1_r, kidx1_p = d / "r1.kidx", d / "p1.kidx"
        kidx2_r, kidx2_p = d / "r2.kidx", d / "p2.kidx"
        for fa, kr, kp in [(ref_fa1, kidx1_r, kidx1_p), (ref_fa2, kidx2_r, kidx2_p)]:
            subprocess.run([str(RUST_BIN), "build-ref", "--input", str(fa), "--output", str(kr), "--k", "31", "--scaled", "50"], check=True)
            subprocess.run([sys.executable, str(PY_BIN), "build-ref", "--input", str(fa), "--output", str(kp), "--k", "31", "--scaled", "50"], check=True)
            assert kr.read_bytes() == kp.read_bytes(), "Single .kidx mismatch!"

        # Merge ref1 + ref2 with merge-ref and verify identical to building from both FASTAs directly
        merged_r, merged_p, direct_r = d / "merged_r.kidx", d / "merged_p.kidx", d / "direct_r.kidx"
        subprocess.run([str(RUST_BIN), "merge-ref", "--input", str(kidx1_r), str(kidx2_r), "--output", str(merged_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), "merge-ref", "--input", str(kidx1_p), str(kidx2_p), "--output", str(merged_p)], check=True)
        subprocess.run([str(RUST_BIN), "build-ref", "--input", str(ref_fa1), str(ref_fa2), "--output", str(direct_r), "--k", "31", "--scaled", "50"], check=True)
        assert merged_r.read_bytes() == merged_p.read_bytes() == direct_r.read_bytes(), "merge-ref mismatch!"

        # inspect-ref on both
        subprocess.run([str(RUST_BIN), "inspect-ref", str(merged_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), "inspect-ref", str(merged_p)], check=True)
        print("PASS [1]: 550 kbp windowed build-ref, merge-ref, and inspect-ref bit-for-bit identical.")

        # Build tricky inputs: CRLF, internal spaces, IUPAC ambiguity codes, reverse-complement hit, empty trailing record
        contam_fwd = mutate_dna(rng, ref_long1[10000:18192], 0.02)
        contam_rc = revcomp(mutate_dna(rng, ref_long2[5000:13192], 0.02))
        clean1 = rand_dna(rng, 16384)
        clean1_wrapped = "\r\n".join(
            "  " + clean1[i : i + 60] + " " + clean1[i + 60 : i + 120]
            for i in range(0, len(clean1), 120)
        )
        iupac_clean = rand_dna(rng, 4000) + "RYSWKM" + rand_dna(rng, 4186)
        high_n = "N" * 4000 + rand_dna(rng, 4192)

        in1 = d / "sample1.fa"
        in1.write_bytes(
            (
                f">contam_fwd\r\n{contam_fwd}\r\n"
                f">contam_rc\r\n{contam_rc}\r\n"
                f">clean1_spaces\r\n{clean1_wrapped}\r\n"
                f">iupac\r\n{iupac_clean}\r\n"
                f">high_n\r\n{high_n}\r\n"
                f">empty_end\r\n"
            ).encode("ascii")
        )

        in2 = d / "sample2.fa.gz"
        clean2 = rand_dna(rng, 10000, lower_prob=0.3)
        short = rand_dna(rng, 500)
        with gzip.open(in2, "wt") as gz:
            gz.write(f">clean2\n{clean2}\n>short\n{short}\n")

        in_list = d / "files.txt"
        in_list.write_text(f"# metagenome inputs\n\n{in1}\n{in2}\n")

        out_r = d / "out_r"
        out_p = d / "out_p"
        # Nested non-existent subdirectory for --stats-json (tests Bug 8 fix)
        stats_r = d / "nested_r" / "sub" / "stats.json"
        stats_p = d / "nested_p" / "sub" / "stats.json"
        common = [
            "prepare",
            "--input-list", str(in_list),
            "--chunk-size", "8192",
            "--exact-chunk-tokens",
            "--min-chunk-size", "1024",
            "--max-n-frac", "0.05",
            "--reverse-complement",
            "--ref-index", str(merged_r),
            "--max-ref-containment", "0.20",
            "--threads", "2",
        ]
        subprocess.run([str(RUST_BIN), *common, "--output-prefix", str(out_r), "--stats-json", str(stats_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), *common, "--output-prefix", str(out_p), "--stats-json", str(stats_p)], check=True)

        assert Path(f"{out_r}.bin").read_bytes() == Path(f"{out_p}.bin").read_bytes(), "Mismatch in .bin!"
        assert Path(f"{out_r}.idx").read_bytes() == Path(f"{out_p}.idx").read_bytes(), "Mismatch in .idx!"

        sr = json.loads(stats_r.read_text())
        sp = json.loads(stats_p.read_text())
        for key in ("records", "chunks_written", "chunks_dropped_short", "chunks_dropped_n", "chunks_dropped_ref", "tokens_written"):
            assert sr[key] == sp[key], f"Stats mismatch for {key}: {sr[key]} vs {sp[key]}"
        assert sr["chunks_dropped_ref"] == 2, f"Expected 2 ref drops (fwd+rc), got {sr['chunks_dropped_ref']}"
        assert sr["chunks_dropped_n"] == 1
        print("PASS [2]: Core + CRLF/spaces/IUPAC + fwd/RC ref filtering + nested --stats-json parity.")

        subprocess.run([str(RUST_BIN), "inspect", str(out_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), "inspect", str(out_p)], check=True)
        print("PASS [3]: Rust and Python `inspect` validated .bin/.idx integrity.")

        # Test --keep-shards where 1 of 2 worker shards produces 0 chunks (Bug 2 fix: empty shard must NOT remain on disk!)
        only_short = d / "only_short.fa"
        only_short.write_text(">tiny\nACGTACGT\n")
        sh_r = d / "sh_r"
        sh_p = d / "sh_p"
        sh_common = [
            "prepare",
            "--input", str(in2), str(only_short),
            "--chunk-size", "4096",
            "--min-chunk-size", "1024",
            "--vocab", "compact",
            "--no-uppercase",
            "--ref-index", str(merged_r),
            "--max-ref-containment", "0.0",
            "--keep-shards",
            "--threads", "2",
        ]
        subprocess.run([str(RUST_BIN), *sh_common, "--output-prefix", str(sh_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), *sh_common, "--output-prefix", str(sh_p)], check=True)
        assert Path(f"{sh_r}_shard0000.bin").read_bytes() == Path(f"{sh_p}_shard0000.bin").read_bytes()
        assert Path(f"{sh_r}_shard0000.idx").read_bytes() == Path(f"{sh_p}_shard0000.idx").read_bytes()
        # Shard 1 had only `only_short.fa` -> 0 chunks -> must NOT exist on disk!
        assert not Path(f"{sh_r}_shard0001.bin").exists(), "Rust left 0-byte shard .bin on disk!"
        assert not Path(f"{sh_r}_shard0001.idx").exists(), "Rust left empty shard .idx on disk!"
        assert not Path(f"{sh_p}_shard0001.bin").exists(), "Python left 0-byte shard .bin on disk!"
        assert not Path(f"{sh_p}_shard0001.idx").exists(), "Python left empty shard .idx on disk!"
        print("PASS [4]: --keep-shards removes 0-chunk shards & preserves parity.")

        # Test directory traversal with symlinked FASTA file AND symlink loop (Bug 6 fix!)
        tree = d / "input_tree"
        sub = tree / "sub"
        sub.mkdir(parents=True)
        (sub / "real.fa").write_text(f">r1\n{rand_dna(rng, 3000)}\n")
        os.symlink(in2, sub / "linked_sample2.fa.gz")
        os.symlink(tree, sub / "cycle_link")  # Symlink loop!

        dir_r, dir_p = d / "dir_r", d / "dir_p"
        dir_args = ["prepare", "--input", str(tree), "--chunk-size", "2048", "--min-chunk-size", "1000", "--threads", "2"]
        subprocess.run([str(RUST_BIN), *dir_args, "--output-prefix", str(dir_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), *dir_args, "--output-prefix", str(dir_p)], check=True)
        assert Path(f"{dir_r}.bin").read_bytes() == Path(f"{dir_p}.bin").read_bytes()
        assert Path(f"{dir_r}.idx").read_bytes() == Path(f"{dir_p}.idx").read_bytes()
        print("PASS [5]: Directory traversal follows file symlinks and ignores symlink directory cycles identically.")


def test_security_and_error_regressions() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)

        # 1. FASTQ file with '>' on quality line must be rejected (Bug 1 fix!)
        fake_fq = d / "reads.fa"  # misnamed FASTQ
        fake_fq.write_text(
            "@READ_1\n" + ("ACGT" * 600) + "\n+\n>" + ("ACGT" * 599) + "I\n"
            "@READ_2\n" + ("ACGT" * 600) + "\n+\n" + ("ACGT" * 600) + "\n"
        )
        for cmd in ([str(RUST_BIN)], [sys.executable, str(PY_BIN)]):
            res = subprocess.run([*cmd, "prepare", "--input", str(fake_fq), "--output-prefix", str(d / "fq_out")], capture_output=True)
            assert res.returncode != 0, f"Should reject FASTQ input: {cmd}"
            assert not Path(f"{d / 'fq_out'}.bin").exists(), "Left partial .bin after FASTQ error!"
        print("PASS [6]: Accidental FASTQ input (even with '>' Phred quality lines) rejected cleanly.")

        # 2. All-filtered 0-chunk run must error and NOT leave a 0-byte .bin (Bug 2 fix!)
        tiny_fa = d / "tiny.fa"
        tiny_fa.write_text(">s1\nACGTACGT\n")
        for cmd in ([str(RUST_BIN)], [sys.executable, str(PY_BIN)]):
            res = subprocess.run(
                [*cmd, "prepare", "--input", str(tiny_fa), "--output-prefix", str(d / "empty_out"), "--min-chunk-size", "1024", "--threads", "1"],
                capture_output=True,
            )
            assert res.returncode != 0, f"Should fail when 0 chunks pass filtering: {cmd}"
            assert not Path(f"{d / 'empty_out'}.bin").exists(), "Left 0-byte .bin on disk!"
        print("PASS [7]: 0-chunk dataset refused without leaving un-mmappable 0-byte .bin.")

        # 3. Corrupt .kidx (trailing bytes & incompatible merge-ref) and corrupt .idx (negative length)
        good_fa = d / "good.fa"
        good_fa.write_text(">g\n" + ("ACGT" * 500) + "\n")
        k1 = d / "k1.kidx"
        k2_diff_scale = d / "k2.kidx"
        subprocess.run([str(RUST_BIN), "build-ref", "--input", str(good_fa), "--output", str(k1), "--k", "31", "--scaled", "10"], check=True)
        subprocess.run([str(RUST_BIN), "build-ref", "--input", str(good_fa), "--output", str(k2_diff_scale), "--k", "31", "--scaled", "20"], check=True)

        bad_kidx = d / "corrupt.kidx"
        bad_kidx.write_bytes(k1.read_bytes() + b"garbage!")

        # Corrupt .idx with negative length -5
        bad_prefix = d / "bad_ds"
        Path(f"{bad_prefix}.bin").write_bytes(b"ACGT")
        with open(f"{bad_prefix}.idx", "wb") as f:
            f.write(b"MMIDIDX\x00\x00")
            f.write(struct.pack("<QBQQ", 1, 1, 1, 2))
            f.write(struct.pack("<i", -5))
            f.write(struct.pack("<q", 0))
            f.write(struct.pack("<qq", 0, 1))

        bad_cases = [
            ["merge-ref", "--input", str(k1), str(k2_diff_scale), "--output", str(d / "m.kidx")],
            ["inspect-ref", str(bad_kidx)],
            ["inspect", str(bad_prefix)],
            ["build-ref", "--input", "--output", str(d / "x.kidx")],  # empty --input before --flag (Bug 5 fix)
            ["build-ref", "--input", "nonexistent.fa", "--output", "/tmp/x.kidx", "--k", "32"],
            ["build-ref", "--input", "nonexistent.fa", "--output", "/tmp/x.kidx", "--scaled", "0"],
            ["prepare", "--input", str(good_fa), "--output-prefix", str(d / "x"), "--chunk-size", "3000000000"],  # > i32::MAX (Bug 7 fix)
            ["prepare", "--output-prefix"],
        ]
        for case in bad_cases:
            r = subprocess.run([str(RUST_BIN), *case], capture_output=True)
            assert r.returncode != 0, f"Rust should have rejected: {case}"
            p = subprocess.run([sys.executable, str(PY_BIN), *case], capture_output=True)
            assert p.returncode != 0, f"Python should have rejected: {case}"
        print("PASS [8]: Corrupt .kidx/.idx, incompatible merge-ref, overflow chunk-size, and invalid CLI flags rejected.")


def test_check_mode_reports() -> None:
    rng = random.Random(99)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)
        ref_seq = rand_dna(rng, 100_000)
        ref_fa = d / "ref.fa"
        ref_fa.write_text(f">ref\n{ref_seq}\n")
        kidx = d / "ref.kidx"
        subprocess.run([str(RUST_BIN), "build-ref", "--input", str(ref_fa), "--output", str(kidx), "--scaled", "50"], check=True)

        ds_folder = d / "metagenome_folder"
        (ds_folder / "mags").mkdir(parents=True)
        f1 = ds_folder / "mags" / "a.fa"
        f2 = ds_folder / "b.fa.gz"
        f1.write_text(f">contam\n{mutate_dna(rng, ref_seq[:8192], 0.01)}\n>clean\n{rand_dna(rng, 40_000)}\n")
        with gzip.open(f2, "wt") as gz:
            gz.write(f">gz_clean\n{rand_dna(rng, 80_000)}\n")

        # Test folder inspection --check both WITH --ref-index and WITHOUT --ref-index across Rust and Python
        for mode_name, extra in [("with_ref", ["--ref-index", str(kidx)]), ("synth_ref", [])]:
            pref_r = d / f"chk_r_{mode_name}"
            pref_p = d / f"chk_p_{mode_name}"
            common = [
                "prepare",
                "--input", str(ds_folder),
                "--check",
                "--check-sample-mb", "2",
                "--chunk-size", "8192",
                "--keep-shards",
                "--threads", "4",
                *extra,
            ]
            subprocess.run([str(RUST_BIN), *common, "--output-prefix", str(pref_r)], check=True)
            subprocess.run([sys.executable, str(PY_BIN), *common, "--output-prefix", str(pref_p)], check=True)

            for pref in (pref_r, pref_p):
                html_f = Path(f"{pref}_check_report.html")
                md_f = Path(f"{pref}_check_report.md")
                json_f = Path(f"{pref}_check_report.json")
                assert html_f.is_file() and html_f.read_text().count("<svg") == 5, "Expected 5 SVG charts in HTML report!"
                assert md_f.is_file() and "xychart-beta" in md_f.read_text(), "Missing Mermaid charts in MD report!"
                assert not Path(f"{pref}.bin").exists(), "--check should not create .bin!"

            jr = json.loads(Path(f"{pref_r}_check_report.json").read_text())
            jp = json.loads(Path(f"{pref_p}_check_report.json").read_text())
            assert jr["sample_quality"] == jp["sample_quality"], f"Sample quality mismatch: {jr['sample_quality']} vs {jp['sample_quality']}"
            assert jr["inventory"]["file_size_histogram"] == jp["inventory"]["file_size_histogram"]
            assert jr["sample_quality"]["contig_n50_bp"] == 80_000
            assert len(jr["projection_series"]) == 4
            assert jr["projections"]["one_tb"]["raw_bp"] == jp["projections"]["one_tb"]["raw_bp"]
            assert jr["projections"]["one_tb"]["with_filter_sec"] > 0
            assert jr["projections"]["ten_tb"]["with_filter_sec"] > 0
            assert len(jr["thread_scaling"]) >= 2

            # Verify all 6 grant-report CSV files exist and share identical schemas/data
            expected_csvs = [
                "throughput_summary.csv",
                "runtime_projections.csv",
                "thread_scaling.csv",
                "sample_chunk_fate.csv",
                "file_size_distribution.csv",
                "dataset_inventory.csv",
            ]
            csv_dir_r = Path(f"{pref_r}_check_csv")
            csv_dir_p = Path(f"{pref_p}_check_csv")
            for cname in expected_csvs:
                cr = (csv_dir_r / cname).read_text().splitlines()
                cp = (csv_dir_p / cname).read_text().splitlines()
                assert cr[0] == cp[0], f"CSV header mismatch in {cname}: {cr[0]} vs {cp[0]}"
                assert len(cr) == len(cp) and len(cr) >= 2, f"CSV row count mismatch in {cname}"
            for exact_csv in ("sample_chunk_fate.csv", "file_size_distribution.csv", "dataset_inventory.csv"):
                assert (csv_dir_r / exact_csv).read_text() == (csv_dir_p / exact_csv).read_text()
        print("PASS [9]: Folder-inspected --check mode (5 SVG charts, N50, E2E benchmark, and 6 CSV tables) verified.")


def test_skip_similar_sequences_and_multiwave_bloom_parity() -> None:
    rng = random.Random(202612)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)

        # Build a small reference index to also test zero-cost hash-slice reuse (dedup_scaled >= ref_scaled)
        ref_seq = rand_dna(rng, 20_000)
        ref_fa = d / "ref.fa"
        ref_fa.write_text(f">ref\n{ref_seq}\n")
        kidx = d / "ref.kidx"
        subprocess.run([str(RUST_BIN), "build-ref", "--input", str(ref_fa), "--output", str(kidx), "--scaled", "10"], check=True)

        # Wave 1: 2 unique bacterial contigs + 1 clonal duplicate (~99.7% ANI) + 1 reverse-complement duplicate + 1 ref hit
        bact_a = rand_dna(rng, 16_384)
        bact_b = rand_dna(rng, 16_384)
        bact_a_clone = mutate_dna(rng, bact_a, 0.002)  # ~99.8% ANI -> ~94% shared 31-mers >= 0.80
        rc_map = str.maketrans("ACGTacgt", "TGCAtgca")
        bact_b_rc_clone = bact_b[::-1].translate(rc_map)

        wave1_fa = d / "wave1.fa"
        wave1_fa.write_text(
            f">bact_a_rep1\n{bact_a}\n"
            f">bact_b_rep1\n{bact_b}\n"
            f">bact_a_clone\n{bact_a_clone}\n"
            f">bact_b_rc_clone\n{bact_b_rc_clone}\n"
            f">ref_contam\n{ref_seq[:16_384]}\n"
        )

        out_r1, out_p1 = d / "w1_r", d / "w1_p"
        bf_r1, bf_p1 = d / "w1_r.bf", d / "w1_p.bf"
        st_r1, st_p1 = d / "w1_r.json", d / "w1_p.json"
        w1_common = [
            "prepare",
            "--input", str(wave1_fa),
            "--chunk-size", "8192",
            "--exact-chunk-tokens",
            "--ref-index", str(kidx),
            "--max-ref-containment", "0.05",
            "--skip-similar-sequences",
            "--similarity-threshold", "0.80",
            "--dedup-scaled", "50",
            "--dedup-bloom-mb", "1",
            "--threads", "1",
        ]
        subprocess.run([str(RUST_BIN), *w1_common, "--output-prefix", str(out_r1), "--save-dedup-bloom", str(bf_r1), "--stats-json", str(st_r1)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), *w1_common, "--output-prefix", str(out_p1), "--save-dedup-bloom", str(bf_p1), "--stats-json", str(st_p1)], check=True)

        assert Path(f"{out_r1}.bin").read_bytes() == Path(f"{out_p1}.bin").read_bytes(), "Wave 1 .bin mismatch!"
        assert Path(f"{out_r1}.idx").read_bytes() == Path(f"{out_p1}.idx").read_bytes(), "Wave 1 .idx mismatch!"
        assert bf_r1.read_bytes() == bf_p1.read_bytes(), "Saved .bf Bloom filter bytes differ between Rust and Python!"

        sr1 = json.loads(st_r1.read_text())
        sp1 = json.loads(st_p1.read_text())
        for k in ("chunks_written", "chunks_dropped_ref", "chunks_dropped_similar", "tokens_written"):
            assert sr1[k] == sp1[k], f"Mismatch on {k}: {sr1[k]} vs {sp1[k]}"
        # 2 unique 16384-bp contigs -> 4 chunks written; 2 duplicate contigs -> 4 chunks_dropped_similar; 1 ref -> 2 chunks_dropped_ref
        assert sr1["chunks_written"] == 4, sr1
        assert sr1["chunks_dropped_similar"] == 4, sr1
        assert sr1["chunks_dropped_ref"] == 2, sr1

        # Wave 2: Load Rust's .bf into Python AND Python's .bf into Rust (cross-engine compatibility!)
        bact_c_novel = rand_dna(rng, 16_384)
        wave2_fa = d / "wave2.fa"
        wave2_fa.write_text(f">already_in_wave1\n{bact_a}\n>novel_in_wave2\n{bact_c_novel}\n")

        out_r2, out_p2 = d / "w2_r", d / "w2_p"
        st_r2, st_p2 = d / "w2_r.json", d / "w2_p.json"
        w2_common = [
            "prepare",
            "--input", str(wave2_fa),
            "--chunk-size", "8192",
            "--exact-chunk-tokens",
            "--similarity-threshold", "0.80",
            "--threads", "2",
        ]
        subprocess.run([str(RUST_BIN), *w2_common, "--load-dedup-bloom", str(bf_p1), "--output-prefix", str(out_r2), "--stats-json", str(st_r2)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), *w2_common, "--load-dedup-bloom", str(bf_r1), "--output-prefix", str(out_p2), "--stats-json", str(st_p2)], check=True)

        sr2 = json.loads(st_r2.read_text())
        sp2 = json.loads(st_p2.read_text())
        assert sr2["chunks_dropped_similar"] == 2 and sp2["chunks_dropped_similar"] == 2
        assert sr2["chunks_written"] == 2 and sp2["chunks_written"] == 2

        # Also verify `--check --skip-similar-sequences` parity on wave1_fa
        chk_r, chk_p = d / "chk_sim_r", d / "chk_sim_p"
        chk_args = [
            "prepare", "--input", str(wave1_fa), "--check", "--check-sample-mb", "2",
            "--chunk-size", "8192", "--exact-chunk-tokens", "--ref-index", str(kidx),
            "--max-ref-containment", "0.05", "--skip-similar-sequences",
            "--dedup-scaled", "50", "--dedup-bloom-mb", "1", "--threads", "2",
        ]
        subprocess.run([str(RUST_BIN), *chk_args, "--output-prefix", str(chk_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), *chk_args, "--output-prefix", str(chk_p)], check=True)
        jr = json.loads(Path(f"{chk_r}_check_report.json").read_text())
        jp = json.loads(Path(f"{chk_p}_check_report.json").read_text())
        assert jr["sample_quality"] == jp["sample_quality"]
        assert jr["sample_quality"]["chunks_dropped_similar"] == 4
        print("PASS [10]: --skip-similar-sequences (fwd+RC clones, .bf multi-wave cross-engine save/load, and --check) bit-for-bit identical.")


if __name__ == "__main__":
    test_windowed_kidx_merge_and_core_parity()
    test_security_and_error_regressions()
    test_check_mode_reports()
    test_skip_similar_sequences_and_multiwave_bloom_parity()
    print("\nALL TESTS PASSED!")
