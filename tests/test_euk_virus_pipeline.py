#!/usr/bin/env python3
"""
End-to-end verification of the Eukaryotic Virus exclusion DB builder + Mykra dataset filtering.

Verifies:
  1. Virus-Host DB parsing handles comma-separated segmented viral RefSeq IDs & versioned FASTA headers
  2. Only Eukaryota-host viruses enter eukaryotic_viruses.fna.gz and eukaryotic_viruses.kidx
     (bacteriophages & archaeal viruses are NOT excluded)
  3. Running Rust & Python `mykra-prep prepare --ref-index eukaryotic_viruses.kidx` on a mixed
     metagenome drops mutated (~96% ANI, fwd + revcomp) eukaryotic virus contigs while keeping
     bacterial chromosomes and bacteriophages intact — bit-for-bit identical across Rust & Python.
"""

import gzip
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DL_SCRIPT = ROOT / "scripts" / "download_euk_viruses.py"
RUST_BIN = ROOT / "rust" / "target" / "release" / "mykra-prep"
PY_BIN = ROOT / "python" / "mykra_prep.py"


def rand_dna(rng: random.Random, length: int) -> str:
    return "".join(rng.choices("ACGT", k=length))


def revcomp(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTacgt", "TGCAtgca"))[::-1]


def mutate_dna(rng: random.Random, seq: str, rate: float) -> str:
    bases = "ACGT"
    return "".join(
        rng.choice([b for b in bases if b != c]) if rng.random() < rate else c
        for c in seq
    )


def main() -> None:
    rng = random.Random(123)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        d = Path(tmp)

        # 1. Create realistic Virus-Host DB TSV (including segmented RefSeq IDs, phage, archaeal virus)
        vhdb_tsv = d / "virushostdb.tsv"
        vhdb_tsv.write_text(
            "virus tax id\tvirus name\tvirus lineage\trefseq id\tKEGG GENOME\tKEGG DISEASE\tDISEASE\t"
            "host tax id\thost name\thost lineage\tpmid\tevidence\tsample type\tsource organism\n"
            "11320\tInfluenza A virus\tViruses; Riboviria; Orthomyxoviridae\tNC_007373, NC_007372\t\t\t\t"
            "9606\tHomo sapiens\tEukaryota; Metazoa; Chordata; Mammalia\t\tRefSeq\t\t\n"
            "11676\tHIV-1\tViruses; Riboviria; Retroviridae\tNC_001802\t\t\t\t"
            "9606\tHomo sapiens\tEukaryota; Metazoa; Chordata; Mammalia\t\tRefSeq\t\t\n"
            "12242\tTobacco mosaic virus\tViruses; Riboviria; Virgaviridae\tNC_001367\t\t\t\t"
            "4097\tNicotiana tabacum\tEukaryota; Viridiplantae; Streptophyta\t\tRefSeq\t\t\n"
            "10710\tEscherichia virus Lambda\tViruses; Duplodnaviria; Caudoviricetes\tNC_001416\t\t\t\t"
            "562\tEscherichia coli\tBacteria; Pseudomonadota; Gammaproteobacteria\t\tRefSeq\t\t\n"
            "10474\tSulfolobus spindle-shaped virus 1\tViruses; Fuselloviridae\tNC_001338\t\t\t\t"
            "2285\tSulfolobus\tArchaea; Thermoproteota\t\tRefSeq\t\t\n",
            encoding="utf-8",
        )

        # 2. Create mock RefSeq viral genomic FASTA shard (with versioned accessions `.1`)
        seq_flu_seg1 = rand_dna(rng, 4000)
        seq_flu_seg2 = rand_dna(rng, 4000)
        seq_hiv = rand_dna(rng, 9200)
        seq_tmv = rand_dna(rng, 6400)
        seq_phage = rand_dna(rng, 8192)
        seq_arch_virus = rand_dna(rng, 8192)

        refseq_gz = d / "viral.1.1.genomic.fna.gz"
        with gzip.open(refseq_gz, "wt", encoding="utf-8") as gz:
            gz.write(f">NC_007373.1 Influenza A seg 1\n{seq_flu_seg1}\n")
            gz.write(f">NC_007372.1 Influenza A seg 2\n{seq_flu_seg2}\n")
            gz.write(f">NC_001802.1 HIV-1 complete genome\n{seq_hiv}\n")
            gz.write(f">NC_001367.1 Tobacco mosaic virus\n{seq_tmv}\n")
            gz.write(f">NC_001416.1 Enterobacteria phage lambda\n{seq_phage}\n")
            gz.write(f">NC_001338.1 Sulfolobus spindle-shaped virus 1\n{seq_arch_virus}\n")

        # 3. Run download_euk_viruses.py (offline mode with local files)
        ref_out = d / "euk_ref"
        subprocess.run(
            [
                sys.executable,
                str(DL_SCRIPT),
                "--virushostdb-file", str(vhdb_tsv),
                "--refseq-viral-files", str(refseq_gz),
                "--output-dir", str(ref_out),
                "--k", "31",
                "--scaled", "10",
                "--threads", "2",
            ],
            check=True,
        )

        accs = set((ref_out / "eukaryotic_viruses_accessions.txt").read_text().splitlines())
        assert accs == {"NC_007373", "NC_007372", "NC_001802", "NC_001367"}, f"Unexpected accessions: {accs}"
        manifest = json.loads((ref_out / "download_manifest.json").read_text())
        assert manifest["extraction_stats"]["euk_records_extracted"] == 4
        assert manifest["extraction_stats"]["non_euk_records_skipped"] == 2
        kidx = ref_out / "eukaryotic_viruses.kidx"
        assert kidx.is_file()
        print("PASS [1]: Virus-Host DB filtered strictly to 4 Eukaryota viral genomes (excluding phage & archaeal virus).")

        # 4. Build synthetic metagenome: bacteria + exact phage + mutated fwd HIV + mutated revcomp Flu seg 2
        metagenome_fa = d / "metagenome.fa"
        bacteria_contig = rand_dna(rng, 8192)
        mut_hiv_fwd = mutate_dna(rng, seq_hiv[:8192], 0.04)          # ~96% ANI eukaryotic virus -> MUST DROP
        mut_flu_rc = revcomp(mutate_dna(rng, seq_flu_seg2, 0.04))    # ~96% ANI reverse-strand eukaryotic virus -> MUST DROP
        metagenome_fa.write_text(
            f">bacteria_mag1\n{bacteria_contig}\n"
            f">lambda_phage_in_metagenome\n{seq_phage}\n"
            f">euk_virus_hiv_like\n{mut_hiv_fwd}\n"
            f">euk_virus_flu_rc_like\n{mut_flu_rc}\n",
            encoding="utf-8",
        )

        # 5. Run prepare with both Rust and Python against eukaryotic_viruses.kidx
        out_r, out_p = d / "clean_r", d / "clean_p"
        st_r, st_p = d / "st_r.json", d / "st_p.json"
        common = [
            "prepare",
            "--input", str(metagenome_fa),
            "--chunk-size", "8192",
            "--min-chunk-size", "1024",
            "--ref-index", str(kidx),
            "--max-ref-containment", "0.05",
            "--threads", "1",
        ]
        subprocess.run([str(RUST_BIN), *common, "--output-prefix", str(out_r), "--stats-json", str(st_r)], check=True)
        subprocess.run([sys.executable, str(PY_BIN), *common, "--output-prefix", str(out_p), "--stats-json", str(st_p)], check=True)

        assert Path(f"{out_r}.bin").read_bytes() == Path(f"{out_p}.bin").read_bytes()
        assert Path(f"{out_r}.idx").read_bytes() == Path(f"{out_p}.idx").read_bytes()

        sr = json.loads(st_r.read_text())
        assert sr["chunks_dropped_ref"] == 2, f"Expected 2 euk viral contigs dropped, got {sr}"
        assert sr["chunks_written"] == 2, f"Expected bacteria + bacteriophage kept (2 chunks), got {sr}"

        # Confirm exact bytes of bacteria + phage (+ 0xFF EOD matching Megatron NullTokenizer) survived in .bin!
        expected_bin = bacteria_contig.encode("ascii") + b"\xff" + seq_phage.encode("ascii") + b"\xff"
        assert Path(f"{out_r}.bin").read_bytes() == expected_bin, "Kept .bin bytes did not match bacteria + phage!"
        print("PASS [2]: Metagenome filtering dropped both fwd & revcomp ~96% ANI eukaryotic viruses while keeping bacteria & bacteriophage.")


        # 6. Also verify `ncbi-datasets` accession-list backend (resolving Eukaryota via Virus-Host DB / --accessions-file,
        # avoiding NCBI Datasets v18's broken `--host Eukaryota` 0-genome bug!)
        mock_ds = d / "mock_datasets.py"
        mock_ds.write_text(
            "#!/usr/bin/env python3\n"
            "import sys, zipfile\n"
            "args = sys.argv[1:]\n"
            "assert args[:5] == ['download', 'virus', 'genome', 'accession', '--inputfile'], f'Unexpected args: {args}'\n"
            "out_zip = args[args.index('--filename') + 1]\n"
            "with zipfile.ZipFile(out_zip, 'w') as zf:\n"
            f"    zf.writestr('ncbi_dataset/data/genomic.fna', '>NC_001802.1 HIV-1\\n{seq_hiv}\\n>NC_007372.1 Flu\\n{seq_flu_seg2}\\n')\n",
            encoding="utf-8",
        )
        mock_ds.chmod(0o755)

        acc_list = d / "custom_accs.txt"
        acc_list.write_text("NC_001802\nNC_007372\n", encoding="utf-8")

        ds_out = d / "ncbi_ds_ref"
        subprocess.run(
            [
                sys.executable,
                str(DL_SCRIPT),
                "--backend", "ncbi-datasets",
                "--accessions-file", str(acc_list),
                "--datasets-bin", str(mock_ds),
                "--output-dir", str(ds_out),
                "--k", "31",
                "--scaled", "10",
                "--threads", "2",
            ],
            check=True,
        )
        ds_manifest = json.loads((ds_out / "download_manifest.json").read_text())
        assert ds_manifest["backend"] == "ncbi-datasets"
        assert ds_manifest["extraction_stats"]["euk_records_extracted"] == 2
        assert (ds_out / "eukaryotic_viruses.kidx").is_file()
        assert set((ds_out / "eukaryotic_viruses_accessions.txt").read_text().splitlines()) == {"NC_001802", "NC_007372"}
        print("PASS [3]: `ncbi-datasets` accession-list backend verified.")


if __name__ == "__main__":
    main()
    print("\nALL EUKARYOTIC VIRUS PIPELINE TESTS PASSED!")
