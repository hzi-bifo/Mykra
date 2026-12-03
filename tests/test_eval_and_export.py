#!/usr/bin/env python3
"""End-to-end tests for:
  1. `--data-cache-path`, `scripts/prep_juwels.sbatch` (8k & 64k long-contig shards), and `scripts/build_data_blend.py`
  2. `scripts/export_checkpoint.py` (Megatron GQA + SwiGLU -> LlamaForCausalLM BF16 SafeTensors, both indexed & stacked layers)
  3. `eval/eval_mykra.py` (`perplexity` with biosafety gap, `zero-shot-cds` AUROC, `embed`, and `generate`)
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_DIR / "scripts"))

from export_checkpoint import (  # noqa: E402
    MODEL_PRESETS,
    build_random_megatron_state_dict,
    convert_megatron_to_llama_state_dict,
    load_safetensors_as_f32,
)


def run_cmd(
    args: list[str],
    env_extra: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(args, env=env, cwd=cwd, text=True, capture_output=True)
    if p.returncode != 0:
        raise AssertionError(f"Command failed ({p.returncode}): {args}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def test_prep_sbatch_data_cache_and_blend() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)

        # 1. Verify --data-cache-path is automatically wired into MEGATRON_ALL_ARGS
        ckpt_dir = tmp / "ckpt"
        res = run_cmd(
            ["bash", "-euo", "pipefail", "-c", f'source "{REPO_DIR}/train/model_config.sh" && printf "%s\\n" "${{MEGATRON_ALL_ARGS[@]}}"'],
            {"CHECKPOINT_DIR": str(ckpt_dir)},
        )
        lines = res.stdout.splitlines()
        assert "--data-cache-path" in lines
        cache_idx = lines.index("--data-cache-path")
        assert lines[cache_idx + 1] == str(ckpt_dir / "data_cache")

        # 2. Test prep_juwels.sbatch on 8k and 64k long-contig modes + build_data_blend.py
        rng = random.Random(99)
        in_a = tmp / "marine"
        in_b = tmp / "soil"
        in_a.mkdir()
        in_b.mkdir()
        long_seq = "".join(rng.choices("ACGT", k=70000))
        short_seq = "".join(rng.choices("ACGT", k=10000))
        (in_a / "m1.fa").write_text(f">long1\n{long_seq}\n>short1\n{short_seq}\n", encoding="utf-8")
        (in_b / "s1.fa").write_text(f">long2\n{long_seq}\n", encoding="utf-8")

        out_a = tmp / "out_marine"
        out_b = tmp / "out_soil"
        run_cmd(
            ["bash", str(REPO_DIR / "scripts/prep_juwels.sbatch")],
            {"REPO_DIR": str(REPO_DIR), "PREP_STAGE": "8k", "INPUT_PATH": str(in_a), "OUT_DIR": str(out_a), "THREADS": "2"},
            cwd=tmp,
        )
        run_cmd(
            ["bash", str(REPO_DIR / "scripts/prep_juwels.sbatch")],
            {"REPO_DIR": str(REPO_DIR), "PREP_STAGE": "64k", "INPUT_PATH": str(in_a), "OUT_DIR": str(out_a), "THREADS": "2"},
            cwd=tmp,
        )
        run_cmd(
            ["bash", str(REPO_DIR / "scripts/prep_juwels.sbatch")],
            {"REPO_DIR": str(REPO_DIR), "PREP_STAGE": "8k", "INPUT_PATH": str(in_b), "OUT_DIR": str(out_b), "THREADS": "2"},
            cwd=tmp,
        )

        # In 64k mode (--min-chunk-size 32768), only the 70kbp contig survives (1 chunk of 65536 tokens)
        stats_64k = json.loads((out_a / "metagenome_64k_stats.json").read_text(encoding="utf-8"))
        assert stats_64k["chunks_written"] == 1
        assert stats_64k["tokens_written"] == 65536

        # 3. Blend marine (0.7) and soil (0.3) manifests via build_data_blend.py
        blend_pref = tmp / "blended_8k"
        run_cmd([
            sys.executable,
            str(REPO_DIR / "scripts/build_data_blend.py"),
            "--source", f"marine=0.7:{out_a / 'metagenome_8k_megatron_data_paths.txt'}",
            "--source", f"soil=0.3:{out_b / 'metagenome_8k_megatron_data_paths.txt'}",
            "--output-prefix", str(blend_pref),
        ])
        b_meta = json.loads(Path(f"{blend_pref}_blend_manifest.json").read_text(encoding="utf-8"))
        assert abs(b_meta["sources"][0]["target_sampling_fraction"] - 0.7) < 1e-5
        assert abs(b_meta["sources"][1]["target_sampling_fraction"] - 0.3) < 1e-5

        toks = Path(f"{blend_pref}_megatron_data_paths.txt").read_text(encoding="utf-8").split()
        total_w = sum(float(toks[i]) for i in range(0, len(toks), 2))
        assert abs(total_w - 1.0) < 1e-5
    print("PASS [1]: --data-cache-path, prep_juwels.sbatch (8k & 64k), and build_data_blend.py verified.")


def test_export_and_eval_suite() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)
        model_dir = tmp / "hf_tiny"

        # 1. Verify stacked-layer MCore state_dict conversion matches indexed-layer conversion
        cfg = dict(MODEL_PRESETS["tiny"])
        indexed_sd = build_random_megatron_state_dict(cfg, seed=7)
        stacked_sd = {
            k: v for k, v in indexed_sd.items() if not k.startswith("decoder.layers.")
        }
        layer0_keys = [k for k in indexed_sd if k.startswith("decoder.layers.0.")]
        for k0 in layer0_keys:
            suffix = k0[len("decoder.layers.0.") :]
            stacked_sd[f"decoder.layers.{suffix}"] = np.stack(
                [indexed_sd[f"decoder.layers.{l}.{suffix}"] for l in range(cfg["num_layers"])],
                axis=0,
            )

        hf_idx, _ = convert_megatron_to_llama_state_dict(indexed_sd, cfg)
        hf_stk, _ = convert_megatron_to_llama_state_dict(stacked_sd, cfg)
        assert hf_idx.keys() == hf_stk.keys()
        for k in hf_idx:
            assert np.array_equal(hf_idx[k][1], hf_stk[k][1]), f"Mismatch on {k}"

        # 2. Export a tiny checkpoint via CLI (.npz input) and verify SafeTensors round-trip
        npz_ckpt = tmp / "megatron_tiny.npz"
        np.savez(npz_ckpt, **indexed_sd)
        run_cmd([
            sys.executable,
            str(REPO_DIR / "scripts/export_checkpoint.py"),
            "--checkpoint", str(npz_ckpt),
            "--output-dir", str(model_dir),
            "--model-size", "tiny",
            "--seq-length", "512",
        ])
        loaded = load_safetensors_as_f32(model_dir / "model.safetensors")
        assert loaded["model.embed_tokens.weight"].shape == (256, 128)
        assert loaded["model.layers.0.self_attn.q_proj.weight"].shape == (128, 128)
        assert loaded["model.layers.0.self_attn.k_proj.weight"].shape == (64, 128)
        assert loaded["model.layers.0.mlp.gate_proj.weight"].shape == (256, 128)

        # 3. Test `eval_mykra.py perplexity` with prokaryotic + eukaryotic virus panels
        bact_fa = tmp / "bact.fa"
        euk_fa = tmp / "euk.fa"
        bact_fa.write_text(">b1\nATGCGTACGTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAG\n", encoding="utf-8")
        euk_fa.write_text(">v1\nCGTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTAGCTA\n", encoding="utf-8")
        ppl_dir = tmp / "eval_ppl"
        run_cmd([
            sys.executable,
            str(REPO_DIR / "eval/eval_mykra.py"),
            "perplexity",
            "--model-dir", str(model_dir),
            "--numpy",
            "--panel", f"bacteria={bact_fa}",
            "--panel", f"euk_viruses={euk_fa}",
            "--output-dir", str(ppl_dir),
        ])
        ppl_json = json.loads((ppl_dir / "perplexity_summary.json").read_text(encoding="utf-8"))
        assert len(ppl_json["clades"]) == 2
        assert "euk_vs_prok_ppl_ratio" in ppl_json["biosafety_gap"]

        # 4. Test `eval_mykra.py zero-shot-cds`
        cds_fa = tmp / "cds.fa"
        # Codons include TAT (Tyr -> TAC syn, TAA/TAG stop) & TGG/TCA (Ser -> TCT syn, TAA/TGA stop)
        cds_seq = "ATG" + ("GCTTATTCACAGGAATAC" * 4) + "TAA"
        cds_fa.write_text(f">gene1\n{cds_seq}\n>gene2\n{cds_seq}\n", encoding="utf-8")
        cds_dir = tmp / "eval_cds"
        run_cmd([
            sys.executable,
            str(REPO_DIR / "eval/eval_mykra.py"),
            "zero-shot-cds",
            "--model-dir", str(model_dir),
            "--numpy",
            "--cds-fasta", str(cds_fa),
            "--output-dir", str(cds_dir),
        ])
        cds_json = json.loads((cds_dir / "cds_zero_shot.json").read_text(encoding="utf-8"))
        assert cds_json["genes_evaluated"] == 2
        assert 0.0 <= cds_json["synonymous_vs_stop_auroc"] <= 1.0

        # 5. Test `eval_mykra.py embed` and `generate`
        emb_npz = tmp / "emb.npz"
        run_cmd([
            sys.executable,
            str(REPO_DIR / "eval/eval_mykra.py"),
            "embed",
            "--model-dir", str(model_dir),
            "--numpy",
            "--fasta", str(bact_fa),
            "--output", str(emb_npz),
        ])
        emb_data = np.load(emb_npz)
        assert emb_data["embeddings"].shape == (1, 128)

        gen_fa = tmp / "gen.fa"
        gen_res = run_cmd([
            sys.executable,
            str(REPO_DIR / "eval/eval_mykra.py"),
            "generate",
            "--model-dir", str(model_dir),
            "--numpy",
            "--prompt", "ATGAAACCCGGG",
            "--max-new-tokens", "20",
            "--temperature", "0.0",
            "--output-fasta", str(gen_fa),
        ])
        gen_seq = gen_res.stdout.strip()
        assert len(gen_seq) == 32 and gen_seq.startswith("ATGAAACCCGGG")
        assert set(gen_seq).issubset({"A", "C", "G", "T"})
    print("PASS [2]: Megatron->Llama BF16 checkpoint exporter and full biological/biosafety eval CLI verified.")


def test_holdout_builder_and_explicit_val_test_paths() -> None:
    rng = random.Random(99)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)
        offline = tmp / "offline_fa"
        offline.mkdir()
        panel_tsv = tmp / "panel.tsv"
        panel_tsv.write_text(
            "accession\tsplit\tstratum\tphylum_or_group\torganism\n"
            "NC_TESTVAL1.1\tval\tsoil_bgc\tActinomycetota\tTestValOrg\n"
            "NC_TESTTST1.1\ttest\tarchaea\tMethanobacteriota\tTestTstOrg\n",
            encoding="utf-8",
        )
        val_seq = "".join(rng.choices("ACGT", k=140000))
        tst_seq = "".join(rng.choices("ACGT", k=140000))
        virus_seq = "".join(rng.choices("ACGT", k=16384))
        (offline / "NC_TESTVAL1.1.fna").write_text(f">NC_TESTVAL1.1\n{val_seq}\n", encoding="utf-8")
        (offline / "NC_TESTTST1.1.fna").write_text(f">NC_TESTTST1.1\n{tst_seq}\n", encoding="utf-8")

        prep_bin = (
            [str(REPO_DIR / "rust/target/release/mykra-prep")]
            if (REPO_DIR / "rust/target/release/mykra-prep").is_file()
            else [sys.executable, str(REPO_DIR / "python/mykra_prep.py")]
        )
        v_fa = tmp / "v.fa"
        v_fa.write_text(f">v1\n{virus_seq}\n", encoding="utf-8")
        v_kidx = tmp / "euk.kidx"
        run_cmd([*prep_bin, "build-ref", "--input", str(v_fa), "--output", str(v_kidx), "--k", "31", "--scaled", "10"])

        hold_out = tmp / "holdout"
        run_cmd([
            sys.executable,
            str(REPO_DIR / "scripts/build_holdout_set.py"),
            "--output-dir", str(hold_out),
            "--panel-tsv", str(panel_tsv),
            "--offline-fasta-dir", str(offline),
            "--euk-virus-kidx", str(v_kidx),
            "--skip-cds",
            "--threads", "2",
        ])
        excl_kidx = hold_out / "exclude_all.kidx"
        assert excl_kidx.is_file()

        # Verify training corpus filtering with exclude_all.kidx drops BOTH virus + holdout leak while keeping novel contig!
        novel_seq = "".join(rng.choices("ACGT", k=16384))
        raw_train = tmp / "raw_train.fa"
        raw_train.write_text(
            f">novel\n{novel_seq}\n>virus_leak\n{virus_seq}\n>holdout_leak\n{tst_seq[:16384]}\n",
            encoding="utf-8",
        )
        tr_pref = tmp / "train_clean"
        tr_stats = tmp / "train_stats.json"
        run_cmd([
            *prep_bin,
            "prepare",
            "--input", str(raw_train),
            "--output-prefix", str(tr_pref),
            "--chunk-size", "8192",
            "--exact-chunk-tokens",
            "--ref-index", str(excl_kidx),
            "--max-ref-containment", "0.05",
            "--stats-json", str(tr_stats),
            "--threads", "1",
        ])
        st = json.loads(tr_stats.read_text(encoding="utf-8"))
        assert st["chunks_written"] == 2 and st["chunks_dropped_ref"] == 4, st

        # Verify model_config.sh omits --split and emits --train-data-path / --valid-data-path / --test-data-path
        # AND preflight_check.sh validates all 3 splits!
        args_res = run_cmd(
            ["bash", "-euo", "pipefail", "-c", f'source "{REPO_DIR}/train/model_config.sh" && printf "%s\\n" "${{MEGATRON_ALL_ARGS[@]}}"'],
            {
                "DATA_PATH": str(tr_pref),
                "VALID_DATA_PATH": str(hold_out / "shards/val_8k"),
                "TEST_DATA_PATH": str(hold_out / "shards/test_8k"),
            },
        )
        arg_list = args_res.stdout.splitlines()
        assert "--train-data-path" in arg_list and "--valid-data-path" in arg_list and "--test-data-path" in arg_list
        assert "--split" not in arg_list and "--data-path" not in arg_list

        pf_res = run_cmd(
            ["bash", str(REPO_DIR / "train/preflight_check.sh")],
            {
                "NODES": "1",
                "GPUS_PER_NODE": "1",
                "MODEL_SIZE": "350m",
                "STAGE": "pretrain",
                "DATA_PATH": str(tr_pref),
                "VALID_DATA_PATH": str(hold_out / "shards/val_8k"),
                "TEST_DATA_PATH": str(hold_out / "shards/test_8k"),
                "CHECKPOINT_DIR": str(tmp / "ckpt"),
            },
        )
        assert "Verified explicit holdout VALID_DATA_PATH" in pf_res.stdout
        assert "Verified explicit holdout TEST_DATA_PATH" in pf_res.stdout
    print("PASS [3]: Stratified holdout builder, exclude_all.kidx decontamination, and VALID/TEST_DATA_PATH verified.")


if __name__ == "__main__":
    test_prep_sbatch_data_cache_and_blend()
    test_export_and_eval_suite()
    test_holdout_builder_and_explicit_val_test_paths()
    print("\nALL EXPORT, BLEND & EVALUATION TESTS PASSED!")
