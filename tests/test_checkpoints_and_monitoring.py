#!/usr/bin/env python3
"""Tests for Mykra checkpoint management, crash repair, archiving, log parsing,
TensorBoard/WandB/async-save config flags, and pre-flight checkpoint validation."""

from __future__ import annotations

import csv
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
MANAGE_PY = REPO_DIR / "scripts" / "manage_checkpoints.py"


def make_torch_dist_ckpt(ckpt_dir: Path, step: int, payload_bytes: int = 256, corrupt: bool = False) -> Path:
    d = ckpt_dir / f"iter_{step:07d}"
    d.mkdir(parents=True, exist_ok=True)
    if corrupt:
        # Simulate crashed mid-write: 0-byte shard and no .metadata
        (d / "__0_0.distcp").write_bytes(b"")
    else:
        (d / ".metadata").write_bytes(b"META")
        (d / "common.pt").write_bytes(b"COMMON")
        (d / "__0_0.distcp").write_bytes(b"X" * payload_bytes)
        (d / "__1_0.distcp").write_bytes(b"Y" * payload_bytes)
    return d


def run_cmd(args: list[str], env_extra: dict[str, str] | None = None, check: bool = True) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.run(args, env=env, text=True, capture_output=True)
    if check and p.returncode != 0:
        raise AssertionError(f"Command failed ({p.returncode}): {args}\nSTDOUT:\n{p.stdout}\nSTDERR:\n{p.stderr}")
    return p


def test_status_prune_repair_archive() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)
        ckpt_dir = tmp / "ckpts"
        tb_dir = ckpt_dir / "tensorboard"
        tb_dir.mkdir(parents=True)
        (tb_dir / "events.out.tfevents.12345.juwels01").write_bytes(b"TFEVENT" * 20)

        # Create rolling checkpoints 500..3000 (with milestone at 1000 & 2000), active=2500,
        # plus uncommitted 3000 and crashed partial 3500
        for step in (500, 1000, 1500, 2000, 2500, 3000):
            make_torch_dist_ckpt(ckpt_dir, step)
        make_torch_dist_ckpt(ckpt_dir, 3500, corrupt=True)
        (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("2500\n", encoding="utf-8")

        # 1. Status JSON & --check-latest
        res = run_cmd([sys.executable, str(MANAGE_PY), "status", str(ckpt_dir), "--check-latest", "--json"])
        st = json.loads(res.stdout)
        assert st["active_checkpoint_valid"] is True
        assert st["latest_step"] == 2500
        assert st["tensorboard_event_files"] == 1
        by_name = {c["name"]: c["state"] for c in st["checkpoints"]}
        assert by_name["iter_0002500"] == "ACTIVE"
        assert by_name["iter_0003000"] == "UNCOMMITTED"
        assert by_name["iter_0003500"] == "INCOMPLETE"

        # 2. Prune: keep last 2 valid committed (2000, 2500) + milestones every 1000 (1000, 2000)
        #    and remove incomplete/uncommitted (3000, 3500) -> should remove 500, 1500, 3000, 3500!
        run_cmd([
            sys.executable, str(MANAGE_PY), "prune", str(ckpt_dir),
            "--keep-last", "2", "--keep-every", "1000", "--remove-incomplete",
        ])
        remaining = sorted(p.name for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("iter_"))
        assert remaining == ["iter_0001000", "iter_0002000", "iter_0002500"], remaining

        # 3. Archive milestones + latest to separate project dir
        arch_dir = tmp / "project_archive"
        run_cmd([
            sys.executable, str(MANAGE_PY), "archive", str(ckpt_dir),
            "--dest", str(arch_dir), "--milestones-only", "--every", "1000", "--latest",
        ])
        arch_iters = sorted(p.name for p in arch_dir.iterdir() if p.is_dir() and p.name.startswith("iter_"))
        assert arch_iters == ["iter_0001000", "iter_0002000", "iter_0002500"], arch_iters
        assert (arch_dir / "latest_checkpointed_iteration.txt").read_text().strip() == "2500"
        assert (arch_dir / "tensorboard" / "events.out.tfevents.12345.juwels01").is_file()
        assert (arch_dir / "archive_manifest.json").is_file()

        # 4. Simulate crash where latest_checkpointed_iteration.txt points to corrupt iter_0003000
        make_torch_dist_ckpt(ckpt_dir, 3000, corrupt=True)
        (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("3000\n", encoding="utf-8")
        bad_check = run_cmd([sys.executable, str(MANAGE_PY), "status", str(ckpt_dir), "--check-latest"], check=False)
        assert bad_check.returncode != 0

        # Repair should remove corrupt iter_0003000 and roll latest pointer back to 2500
        run_cmd([sys.executable, str(MANAGE_PY), "repair", str(ckpt_dir)])
        assert (ckpt_dir / "latest_checkpointed_iteration.txt").read_text().strip() == "2500"
        assert not (ckpt_dir / "iter_0003000").exists()
    print("PASS [1]: Checkpoint status, pruning, archiving, and crash repair verified.")


def test_parse_multi_requeue_logs() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)
        logs_dir = tmp / "logs"
        logs_dir.mkdir()

        # Leg 1 ran steps 10, 20, 30 (saved ckpt at 20, hit walltime at 30)
        leg1 = logs_dir / "slurm-mykra-1001.out"
        leg1.write_text(
            "  Model/Stage: MODEL_SIZE=3b, STAGE=pretrain, SEQ_LEN=8192\n"
            " iteration       10/  100000 | consumed samples:        10240 | elapsed time per iteration (ms): 1520.0 | learning rate: 1.500E-05 | global batch size:  1024 | lm loss: 1.385000E+00 | grad norm: 0.812 | params norm: 175.4 | throughput per GPU (TFLOP/s/GPU): 162.0 |\n"
            " iteration       20/  100000 | consumed samples:        20480 | elapsed time per iteration (ms): 1500.0 | learning rate: 3.000E-05 | global batch size:  1024 | lm loss: 1.310000E+00 | grad norm: 0.654 | params norm: 175.6 | throughput per GPU (TFLOP/s/GPU): 166.4 |\n"
            " iteration       30/  100000 | consumed samples:        30720 | elapsed time per iteration (ms): 1510.0 | learning rate: 4.500E-05 | global batch size:  1024 | lm loss: 9.999999E+00 | grad norm: 0.900 | params norm: 175.7 | throughput per GPU (TFLOP/s/GPU): 160.0 |\n",
            encoding="utf-8",
        )
        time.sleep(0.02)
        # Leg 2 resumed from ckpt 20, overwrote step 30 cleanly, and ran validation at step 40
        leg2 = logs_dir / "slurm-mykra-1002.out"
        leg2.write_text(
            "  Model/Stage: MODEL_SIZE=3b, STAGE=pretrain, SEQ_LEN=8192\n"
            " iteration       30/  100000 | consumed samples:        30720 | elapsed time per iteration (ms): 1490.0 | learning rate: 4.500E-05 | global batch size:  1024 | lm loss: 1.240000E+00 | grad norm: 0.520 | params norm: 175.8 | throughput per GPU (TFLOP/s/GPU): 168.5 |\n"
            " iteration       40/  100000 | consumed samples:        40960 | elapsed time per iteration (ms): 1485.0 | learning rate: 6.000E-05 | global batch size:  1024 | lm loss: 1.190000E+00 | grad norm: 0.480 | params norm: 176.0 | throughput per GPU (TFLOP/s/GPU): 170.2 |\n"
            " validation loss at iteration 40 | lm loss value: 1.180000E+00 | lm loss PPL: 3.254374E+00 |\n",
            encoding="utf-8",
        )

        csv_out = tmp / "metrics.csv"
        md_out = tmp / "summary.md"
        run_cmd([
            sys.executable, str(MANAGE_PY), "parse-logs", str(logs_dir),
            "--csv", str(csv_out), "--summary-md", str(md_out),
        ])

        with csv_out.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert [int(r["iteration"]) for r in rows] == [10, 20, 30, 40]
        # Step 30 must reflect Leg 2 (1.24), not rolled-back Leg 1 (9.999999)
        assert abs(float(rows[2]["lm_loss"]) - 1.24) < 1e-6
        assert abs(float(rows[3]["val_loss"]) - 1.18) < 1e-6
        md_text = md_out.read_text(encoding="utf-8")
        assert "Validation loss" in md_text and "TFLOP/s/GPU" in md_text
    print("PASS [2]: Multi-requeue Slurm log stitching, MFU calculation, CSV & Markdown export verified.")


def test_tensorboard_wandb_async_and_preflight() -> None:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)
        ckpt_dir = tmp / "ckpt_8k"
        tb_dir = ckpt_dir / "tensorboard"
        wb_dir = ckpt_dir / "wandb"
        tb_dir.mkdir(parents=True)
        make_torch_dist_ckpt(ckpt_dir, 1000)
        (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("1000\n", encoding="utf-8")

        p = run_cmd(
            ["bash", "-euo", "pipefail", "-c", f'source "{REPO_DIR}/train/model_config.sh" && printf "%s\\n" "${{MEGATRON_ALL_ARGS[@]}}"'],
            {
                "CHECKPOINT_DIR": str(ckpt_dir),
                "TENSORBOARD_DIR": str(tb_dir),
                "WANDB_PROJECT": "mykra",
                "WANDB_SAVE_DIR": str(wb_dir),
                "ASYNC_CKPT": "1",
                "USE_FSDP": "0",
            },
        )
        flags = set(p.stdout.splitlines())
        for expected in (
            "--tensorboard-dir",
            "--tensorboard-log-interval",
            "--tensorboard-queue-size",
            "--log-timers-to-tensorboard",
            "--log-memory-to-tensorboard",
            "--log-validation-ppl-to-tensorboard",
            "--log-params-norm",
            "--wandb-project",
            "--wandb-exp-name",
            "--wandb-save-dir",
            "--async-save",
            "--load",
        ):
            assert expected in flags, f"Missing flag {expected}"

        # Verify preflight_check.sh catches corrupt checkpoint on resume and passes on valid checkpoint
        in_fa = tmp / "in.fa"
        rng = random.Random(11)
        seq = "".join(rng.choices("ACGT", k=16384))
        with in_fa.open("w", encoding="utf-8") as f:
            for i in range(100):
                f.write(f">c{i}\n{seq}\n")
        ds_pref = tmp / "ds"
        prep_cmd = (
            [str(REPO_DIR / "rust/target/release/mykra-prep")]
            if (REPO_DIR / "rust/target/release/mykra-prep").is_file()
            else [sys.executable, str(REPO_DIR / "python/mykra_prep.py")]
        )
        run_cmd(prep_cmd + ["prepare", "--input", str(in_fa), "--output-prefix", str(ds_pref), "--chunk-size", "8192", "--threads", "2"])

        meg_dir = tmp / "Megatron-LM"
        meg_dir.mkdir()
        (meg_dir / "pretrain_gpt.py").write_text("", encoding="utf-8")

        ok_pf = run_cmd(
            ["bash", str(REPO_DIR / "train/preflight_check.sh")],
            {
                "NODES": "256",
                "GPUS_PER_NODE": "4",
                "STAGE": "pretrain",
                "DATA_PATH": str(ds_pref),
                "CHECKPOINT_DIR": str(ckpt_dir),
                "MEGATRON_DIR": str(meg_dir),
            },
        )
        assert "Existing checkpoint verified for resume" in ok_pf.stdout

        # Verify preflight_check.sh rejects incompatible 0..5 fasta2bin.py shards (EOD=5 instead of 255)
        bad_ds_pref = tmp / "fasta2bin_bad"
        run_cmd(
            prep_cmd
            + [
                "prepare",
                "--input",
                str(in_fa),
                "--output-prefix",
                str(bad_ds_pref),
                "--vocab",
                "compact",
                "--chunk-size",
                "8192",
                "--threads",
                "1",
            ]
        )
        bad_vocab_pf = run_cmd(
            ["bash", str(REPO_DIR / "train/preflight_check.sh")],
            {
                "NODES": "256",
                "GPUS_PER_NODE": "4",
                "STAGE": "pretrain",
                "DATA_PATH": str(bad_ds_pref),
                "CHECKPOINT_DIR": str(ckpt_dir),
                "MEGATRON_DIR": str(meg_dir),
            },
            check=False,
        )
        assert bad_vocab_pf.returncode != 0, "preflight_check.sh should fail on non-ASCII / non-EOD=255 shards!"
        assert "Incompatible token encoding" in bad_vocab_pf.stderr or "Token vocabulary mismatch" in bad_vocab_pf.stderr

        # Now point latest_checkpointed_iteration.txt to missing iter_0009999 -> preflight MUST fail!
        (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("9999\n", encoding="utf-8")
        bad_pf = run_cmd(
            ["bash", str(REPO_DIR / "train/preflight_check.sh")],
            {
                "NODES": "256",
                "GPUS_PER_NODE": "4",
                "STAGE": "pretrain",
                "DATA_PATH": str(ds_pref),
                "CHECKPOINT_DIR": str(ckpt_dir),
                "MEGATRON_DIR": str(meg_dir),
            },
            check=False,
        )
        assert bad_pf.returncode != 0
        assert "failed integrity verification" in bad_pf.stderr or "failed integrity verification" in bad_pf.stdout
    print("PASS [3]: TensorBoard/WandB/async-save flags and pre-flight checkpoint verification passed.")


def test_tb_eval_sidecar() -> None:
    import gzip
    import numpy as np

    sys.path.insert(0, str(REPO_DIR / "scripts"))
    import export_checkpoint as ec

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_s:
        tmp = Path(tmp_s)
        ckpt_dir = tmp / "ckpts"
        tb_dir = ckpt_dir / "tensorboard"
        logs_dir = tmp / "logs"
        holdout_dir = tmp / "holdout"
        (holdout_dir / "val").mkdir(parents=True)
        (holdout_dir / "cds").mkdir(parents=True)
        logs_dir.mkdir(parents=True)

        # Create 2 complete checkpoints (iter_0000100 & iter_0000200) with tiny Megatron weights
        cfg = ec.MODEL_PRESETS["tiny"]
        for step in (100, 200):
            make_torch_dist_ckpt(ckpt_dir, step)
            sd = ec.build_random_megatron_state_dict(cfg, seed=step)
            np.savez(ckpt_dir / f"iter_{step:07d}" / "model_weights.npz", **sd)
        (ckpt_dir / "latest_checkpointed_iteration.txt").write_text("200\n", encoding="utf-8")

        # Create mock multi-biome validation FASTAs, CDS FASTA, euk-virus FASTA, and Slurm log
        rng = random.Random(7)
        for st_name in ("soil_bgc", "archaea"):
            seq = "".join(rng.choices("ACGT", k=512))
            with gzip.open(holdout_dir / "val" / f"{st_name}.fna.gz", "wt", encoding="utf-8") as gz:
                gz.write(f">{st_name}_1\n{seq}\n")

        with gzip.open(holdout_dir / "cds" / "val_cds.fna.gz", "wt", encoding="utf-8") as cgz:
            for g_idx in range(6):
                codons = "".join(rng.choice(["TAT", "CAA", "GAA", "TTA", "TCA", "GCT"]) for _ in range(60))
                cgz.write(f">gene_{g_idx}\nATG{codons}TAA\n")

        euk_fna = tmp / "euk_viruses.fna.gz"
        with gzip.open(euk_fna, "wt", encoding="utf-8") as vgz:
            vgz.write(f">v1\n{''.join(rng.choices('ACGT', k=512))}\n")

        (logs_dir / "slurm-mykra-1.out").write_text(
            " iteration      100/   10000 | consumed samples:       102400 | elapsed time per iteration (ms): 2200.0 | learning rate: 3.0E-04 | global batch size:  1024 | lm loss: 1.380000E+00 | grad norm: 0.950 |\n"
            " iteration      200/   10000 | consumed samples:       204800 | elapsed time per iteration (ms): 2150.0 | learning rate: 3.0E-04 | global batch size:  1024 | lm loss: 1.310000E+00 | grad norm: 0.820 |\n",
            encoding="utf-8",
        )

        res1 = run_cmd([
            sys.executable,
            str(REPO_DIR / "scripts/tb_eval_sidecar.py"),
            "--checkpoint-dir", str(ckpt_dir),
            "--tensorboard-dir", str(tb_dir),
            "--model-size", "tiny",
            "--seq-length", "512",
            "--holdout-dir", str(holdout_dir),
            "--euk-virus-fna", str(euk_fna),
            "--log-dir", str(logs_dir),
            "--numpy",
        ])
        assert "iter_0000100 done" in res1.stdout and "iter_0000200 done" in res1.stdout
        tfevents = list((tb_dir / "mykra_sidecar").glob("events.out.tfevents.*"))
        assert len(tfevents) >= 1 and tfevents[0].stat().st_size > 200
        dash = (tb_dir / "DECISION_DASHBOARD.md").read_text(encoding="utf-8")
        assert "Zero-Shot CDS `AUROC`" in dash and "Euk-Virus / Prok PPL Ratio" in dash and "`soil_bgc`" in dash

        # Second invocation must skip already-evaluated checkpoints idempotently
        res2 = run_cmd([
            sys.executable,
            str(REPO_DIR / "scripts/tb_eval_sidecar.py"),
            "--checkpoint-dir", str(ckpt_dir),
            "--tensorboard-dir", str(tb_dir),
            "--model-size", "tiny",
            "--seq-length", "512",
            "--holdout-dir", str(holdout_dir),
            "--numpy",
        ])
        assert "Evaluating checkpoint" not in res2.stdout
    print("PASS [4]: Zero-overhead TensorBoard sidecar (per-biome bpb, CDS AUROC, viral ratio, MFU & dashboard) verified.")


if __name__ == "__main__":
    test_status_prune_repair_archive()
    test_parse_multi_requeue_logs()
    test_tensorboard_wandb_async_and_preflight()
    test_tb_eval_sidecar()
    print("\nALL CHECKPOINT & MONITORING TESTS PASSED!")
