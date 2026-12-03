#!/usr/bin/env python3
"""Meta-Evo Checkpoint & Training Telemetry Manager.

Zero-dependency CLI for managing Megatron-Core (`torch_dist` & legacy) checkpoints
and parsing multi-requeue Slurm / local training logs on JUWELS Booster and A100 servers.

Subcommands:
  status      Inspect checkpoint directory integrity, active step, disk usage, and TensorBoard files
  prune       Safely rotate ~40 GB optimizer checkpoints (keep last N + milestone steps)
  repair      Clean up interrupted partial checkpoints after node crashes & fix latest pointer
  archive     Copy verified milestone/latest checkpoints + TensorBoard logs from /p/scratch to /p/project
  parse-logs  Stitch Slurm/Megatron logs across requeues into CSV + Markdown training summaries
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ITER_DIR_RE = re.compile(r"^iter_(\d+)$")

# Flexible key/value extractors matching Megatron-LM / Megatron-Core training logs across versions
RE_ITER = re.compile(r"iteration\s+(\d+)\s*/\s*(\d+)")
RE_SAMPLES = re.compile(r"consumed samples:\s*(\d+)")
RE_ELAPSED_MS = re.compile(r"elapsed time per iteration \(ms\):\s*([0-9.eE+-]+)")
RE_LR = re.compile(r"learning rate:\s*([0-9.eE+-]+)")
RE_GBS = re.compile(r"global batch size:\s*(\d+)")
RE_LM_LOSS = re.compile(r"lm loss:\s*([0-9.eE+-]+)")
RE_GRAD_NORM = re.compile(r"grad norm:\s*([0-9.eE+-]+|nan|inf)", re.IGNORECASE)
RE_PARAMS_NORM = re.compile(r"params norm:\s*([0-9.eE+-]+|nan|inf)", re.IGNORECASE)
RE_TFLOPS = re.compile(r"throughput per GPU \(TFLOP/s/GPU\):\s*([0-9.eE+-]+)")
RE_VAL_LINE = re.compile(
    r"validation loss at iteration\s+(\d+)\s*\|\s*lm loss value:\s*([0-9.eE+-]+)"
    r"(?:\s*\|\s*lm loss PPL:\s*([0-9.eE+-]+))?"
)


def fmt_bytes(num_bytes: int) -> str:
    val = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(val) < 1024.0 or unit == "TiB":
            return f"{val:.2f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.2f} TiB"


def read_latest_pointer(ckpt_dir: Path) -> Tuple[Optional[str], Optional[int]]:
    """Return (raw_text, step_int_or_None) from latest_checkpointed_iteration.txt."""
    ptr = ckpt_dir / "latest_checkpointed_iteration.txt"
    if not ptr.is_file():
        return None, None
    raw = ptr.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return "", None
    if raw.isdigit():
        return raw, int(raw)
    return raw, None


def inspect_single_iter_dir(entry: Path) -> Dict[str, object]:
    """Inspect a single `iter_XXXXXXX` or `release` directory for completeness and format."""
    m = ITER_DIR_RE.match(entry.name)
    step = int(m.group(1)) if m else None

    total_bytes = 0
    file_count = 0
    zero_byte_files = 0
    has_metadata = False
    has_common_pt = False
    has_distcp = False
    has_legacy_pt = False

    for root, _dirs, files in os.walk(entry):
        for fname in files:
            fpath = Path(root) / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            file_count += 1
            total_bytes += st.st_size
            if st.st_size == 0:
                zero_byte_files += 1
            if fname == ".metadata":
                has_metadata = True
            elif fname == "common.pt":
                has_common_pt = True
            elif fname.endswith(".distcp"):
                has_distcp = True
            elif fname.startswith("model_") and fname.endswith(".pt"):
                has_legacy_pt = True

    if has_metadata or has_distcp:
        fmt = "torch_dist"
        # torch_dist requires .metadata (or common.pt + distcp shards) and no 0-byte shards
        complete = (has_metadata or (has_common_pt and has_distcp)) and file_count > 0 and zero_byte_files == 0
    elif has_common_pt:
        fmt = "torch_dist"
        complete = file_count >= 1 and total_bytes > 0 and zero_byte_files == 0
    elif has_legacy_pt:
        fmt = "legacy_megatron"
        complete = file_count >= 1 and total_bytes > 0 and zero_byte_files == 0
    else:
        fmt = "unknown"
        complete = False

    return {
        "name": entry.name,
        "path": str(entry),
        "step": step,
        "format": fmt,
        "files": file_count,
        "bytes": total_bytes,
        "zero_byte_files": zero_byte_files,
        "complete": complete,
    }


def scan_checkpoints(ckpt_dir: Path) -> Dict[str, object]:
    raw_latest, latest_step = read_latest_pointer(ckpt_dir)
    entries: List[Dict[str, object]] = []
    if ckpt_dir.is_dir():
        for child in sorted(ckpt_dir.iterdir(), key=lambda p: p.name):
            if child.is_dir() and (ITER_DIR_RE.match(child.name) or child.name == "release"):
                info = inspect_single_iter_dir(child)
                step = info["step"]
                if raw_latest == "release" and child.name == "release":
                    is_active = True
                elif latest_step is not None and step == latest_step:
                    is_active = True
                else:
                    is_active = False

                if not info["complete"]:
                    state = "INCOMPLETE"
                elif is_active:
                    state = "ACTIVE"
                elif latest_step is not None and isinstance(step, int) and step > latest_step:
                    state = "UNCOMMITTED"
                else:
                    state = "VALID"
                info["is_active"] = is_active
                info["state"] = state
                entries.append(info)

    # Sort numeric steps ascending, release last
    entries.sort(key=lambda d: (0, int(d["step"])) if d["step"] is not None else (1, 0))

    tb_dir = ckpt_dir / "tensorboard"
    tb_files = 0
    tb_bytes = 0
    if tb_dir.is_dir():
        for root, _dirs, files in os.walk(tb_dir):
            for f in files:
                if "tfevents" in f:
                    tb_files += 1
                    try:
                        tb_bytes += (Path(root) / f).stat().st_size
                    except OSError:
                        pass

    total_bytes = sum(int(e["bytes"]) for e in entries)
    active_ok = any(bool(e["is_active"]) and bool(e["complete"]) for e in entries)

    return {
        "checkpoint_dir": str(ckpt_dir),
        "latest_pointer": raw_latest,
        "latest_step": latest_step,
        "active_checkpoint_valid": active_ok,
        "total_checkpoints": len(entries),
        "total_bytes": total_bytes,
        "tensorboard_event_files": tb_files,
        "tensorboard_bytes": tb_bytes,
        "checkpoints": entries,
    }


def cmd_status(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    report = scan_checkpoints(ckpt_dir)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Meta-Evo Checkpoint Directory: {ckpt_dir}")
        print(
            f"  Latest pointer : {report['latest_pointer'] or '(none)'} "
            f"({'verified' if report['active_checkpoint_valid'] else 'MISSING/UNVERIFIED'})"
        )
        print(
            f"  Checkpoints    : {report['total_checkpoints']} "
            f"({fmt_bytes(int(report['total_bytes']))} total)"
        )
        print(
            f"  TensorBoard    : {report['tensorboard_event_files']} event file(s) "
            f"({fmt_bytes(int(report['tensorboard_bytes']))})"
        )
        ckpts = report["checkpoints"]
        if ckpts:
            print("")
            print(f"  {'Directory':<16} {'Step':>9} {'Format':<16} {'Files':>7} {'Size':>12}  {'Status'}")
            print("  " + "-" * 74)
            for c in ckpts:
                step_str = str(c["step"]) if c["step"] is not None else "release"
                print(
                    f"  {str(c['name']):<16} {step_str:>9} {str(c['format']):<16} "
                    f"{int(c['files']):>7} {fmt_bytes(int(c['bytes'])):>12}  {c['state']}"
                )

    if args.check_latest:
        return 0 if report["active_checkpoint_valid"] else 1
    return 0


def cmd_prune(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    if args.keep_last < 1:
        print("Error: --keep-last must be >= 1", file=sys.stderr)
        return 1

    report = scan_checkpoints(ckpt_dir)
    latest_step = report["latest_step"]
    entries: List[Dict[str, object]] = list(report["checkpoints"])
    if not entries:
        print(f"[ckpt-prune] No checkpoints found in {ckpt_dir}")
        return 0

    # Committed valid numeric checkpoints (<= latest_step if latest_step is set)
    valid_committed = [
        e for e in entries
        if e["complete"]
        and e["step"] is not None
        and (latest_step is None or int(e["step"]) <= latest_step)
    ]
    keep_names = set()
    # Always protect active latest checkpoint and 'release'
    for e in entries:
        if e["is_active"] or e["name"] == "release":
            keep_names.add(str(e["name"]))

    # Keep last N valid committed checkpoints
    for e in valid_committed[-args.keep_last :]:
        keep_names.add(str(e["name"]))

    # Keep milestone checkpoints (step % keep_every == 0)
    if args.keep_every and args.keep_every > 0:
        for e in valid_committed:
            if int(e["step"]) > 0 and int(e["step"]) % args.keep_every == 0:
                keep_names.add(str(e["name"]))

    to_delete: List[Dict[str, object]] = []
    for e in entries:
        name = str(e["name"])
        if name in keep_names:
            continue
        if e["state"] in ("INCOMPLETE", "UNCOMMITTED"):
            if args.remove_incomplete:
                to_delete.append(e)
        else:
            to_delete.append(e)

    reclaimed = sum(int(e["bytes"]) for e in to_delete)
    mode = "DRY-RUN" if args.dry_run else "PRUNE"
    print(
        f"[ckpt-prune:{mode}] {ckpt_dir}: keeping {len(entries) - len(to_delete)}/{len(entries)} "
        f"checkpoints, removing {len(to_delete)} ({fmt_bytes(reclaimed)})"
    )
    for e in to_delete:
        print(f"  - remove {e['name']} ({e['state']}, {fmt_bytes(int(e['bytes']))})")
        if not args.dry_run:
            shutil.rmtree(str(e["path"]))
    return 0


def cmd_repair(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    report = scan_checkpoints(ckpt_dir)
    entries: List[Dict[str, object]] = list(report["checkpoints"])

    valid_numeric = [e for e in entries if e["complete"] and e["step"] is not None]
    if not valid_numeric:
        print(f"[ckpt-repair] Error: No complete checkpoints found in {ckpt_dir}", file=sys.stderr)
        return 1

    best_step = int(valid_numeric[-1]["step"])
    latest_step = report["latest_step"]

    # If active pointer is missing or points to an incomplete/missing dir, roll back to best_step
    target_step = latest_step if report["active_checkpoint_valid"] and latest_step is not None else best_step

    removed = 0
    for e in entries:
        bad = (not e["complete"]) or (e["step"] is not None and int(e["step"]) > target_step)
        if bad:
            print(f"[ckpt-repair] Removing {e['state']} directory: {e['name']} ({fmt_bytes(int(e['bytes']))})")
            if not args.dry_run:
                shutil.rmtree(str(e["path"]))
            removed += 1

    if latest_step != target_step:
        print(f"[ckpt-repair] Updating latest_checkpointed_iteration.txt: {report['latest_pointer']} -> {target_step}")
        if not args.dry_run:
            (ckpt_dir / "latest_checkpointed_iteration.txt").write_text(f"{target_step}\n", encoding="utf-8")

    print(f"[ckpt-repair] Healthy latest checkpoint: iter_{target_step:07d} (removed {removed} bad/uncommitted dir(s))")
    return 0


def copy_tree_atomic(src: Path, dst: Path) -> None:
    tmp_dst = dst.parent / f".tmp_archive_{dst.name}_{os.getpid()}"
    if tmp_dst.exists():
        shutil.rmtree(tmp_dst)
    shutil.copytree(src, tmp_dst)
    if dst.exists():
        shutil.rmtree(dst)
    tmp_dst.rename(dst)


def cmd_archive(args: argparse.Namespace) -> int:
    ckpt_dir = Path(args.checkpoint_dir).resolve()
    dest_dir = Path(args.dest).resolve()
    report = scan_checkpoints(ckpt_dir)
    entries: List[Dict[str, object]] = [
        e for e in report["checkpoints"]
        if e["complete"] and e["state"] in ("ACTIVE", "VALID")
    ]
    if not entries:
        print(f"[ckpt-archive] No verified checkpoints to archive in {ckpt_dir}")
        return 0

    selected: List[Dict[str, object]] = []
    for e in entries:
        step = e["step"]
        keep = False
        if not args.milestones_only:
            keep = True
        else:
            if step is not None and args.every > 0 and int(step) > 0 and int(step) % args.every == 0:
                keep = True
            if args.latest and e["is_active"]:
                keep = True
        if keep:
            selected.append(e)

    if not args.dry_run:
        dest_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    for e in selected:
        src_p = Path(str(e["path"]))
        dst_p = dest_dir / str(e["name"])
        if dst_p.is_dir():
            dst_info = inspect_single_iter_dir(dst_p)
            if dst_info["complete"] and dst_info["bytes"] == e["bytes"]:
                continue
        print(f"[ckpt-archive] Archiving {e['name']} ({fmt_bytes(int(e['bytes']))}) -> {dst_p}")
        if not args.dry_run:
            copy_tree_atomic(src_p, dst_p)
        copied += 1

    # Sync TensorBoard logs and CSV/Markdown training summaries
    if not args.dry_run:
        tb_src = ckpt_dir / "tensorboard"
        if tb_src.is_dir():
            shutil.copytree(tb_src, dest_dir / "tensorboard", dirs_exist_ok=True)
        for aux in ("training_metrics.csv", "training_summary.md"):
            aux_p = ckpt_dir / aux
            if aux_p.is_file():
                shutil.copy2(aux_p, dest_dir / aux)

        # Update archive's latest_checkpointed_iteration.txt to highest complete archived step
        arch_report = scan_checkpoints(dest_dir)
        arch_valid = [c for c in arch_report["checkpoints"] if c["complete"] and c["step"] is not None]
        if arch_valid:
            highest = int(arch_valid[-1]["step"])
            (dest_dir / "latest_checkpointed_iteration.txt").write_text(f"{highest}\n", encoding="utf-8")

        manifest = {
            "archived_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source_checkpoint_dir": str(ckpt_dir),
            "archive_dir": str(dest_dir),
            "checkpoints": arch_report["checkpoints"],
        }
        (dest_dir / "archive_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[ckpt-archive] Done ({copied} new checkpoint(s) copied to {dest_dir})")
    return 0


def parse_megatron_logs(paths: List[Path], default_seq_len: int = 8192) -> Tuple[List[Dict[str, object]], Dict[int, Dict[str, float]]]:
    """Parse training and validation records across chronological Slurm/Megatron logs.

    Later logs overwrite identical iteration numbers so steps replayed after a Slurm
    requeue rollback cleanly reflect the resumed run.
    """
    train_by_iter: Dict[int, Dict[str, object]] = {}
    val_by_iter: Dict[int, Dict[str, float]] = {}
    detected_seq_len = default_seq_len

    seq_arg_re = re.compile(r"(?:seq_length|SEQ_LEN|SEQ_LENGTH)\s*[=:]\s*(\d+)")

    for log_path in paths:
        try:
            text = log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for line in text.splitlines():
            m_seq = seq_arg_re.search(line)
            if m_seq:
                detected_seq_len = int(m_seq.group(1))

            m_it = RE_ITER.search(line)
            if m_it and "lm loss:" in line:
                step = int(m_it.group(1))
                total_iters = int(m_it.group(2))
                m_loss = RE_LM_LOSS.search(line)
                if not m_loss:
                    continue
                lm_loss = float(m_loss.group(1))
                samples = int(RE_SAMPLES.search(line).group(1)) if RE_SAMPLES.search(line) else 0
                elapsed_ms = float(RE_ELAPSED_MS.search(line).group(1)) if RE_ELAPSED_MS.search(line) else 0.0
                lr = float(RE_LR.search(line).group(1)) if RE_LR.search(line) else 0.0
                gbs = int(RE_GBS.search(line).group(1)) if RE_GBS.search(line) else 0
                gnorm = float(RE_GRAD_NORM.search(line).group(1)) if RE_GRAD_NORM.search(line) else float("nan")
                pnorm = float(RE_PARAMS_NORM.search(line).group(1)) if RE_PARAMS_NORM.search(line) else float("nan")
                tflops = float(RE_TFLOPS.search(line).group(1)) if RE_TFLOPS.search(line) else 0.0
                # NVIDIA A100 SXM4 40GB BF16 Tensor Core peak = 312 TFLOP/s
                mfu_pct = (tflops / 312.0) * 100.0 if tflops > 0 else 0.0
                tokens_trained = samples * detected_seq_len

                train_by_iter[step] = {
                    "iteration": step,
                    "total_iters": total_iters,
                    "consumed_samples": samples,
                    "seq_length": detected_seq_len,
                    "tokens_bp": tokens_trained,
                    "tokens_gbp": round(tokens_trained / 1e9, 4),
                    "lm_loss": lm_loss,
                    "lm_ppl": round(math.exp(min(lm_loss, 20.0)), 4),
                    "lr": lr,
                    "global_batch_size": gbs,
                    "grad_norm": gnorm,
                    "params_norm": pnorm,
                    "step_time_ms": elapsed_ms,
                    "tflops_per_gpu": tflops,
                    "a100_bf16_mfu_pct": round(mfu_pct, 2),
                    "source_log": log_path.name,
                }
                continue

            m_val = RE_VAL_LINE.search(line)
            if m_val:
                v_step = int(m_val.group(1))
                v_loss = float(m_val.group(2))
                v_ppl = float(m_val.group(3)) if m_val.group(3) else math.exp(min(v_loss, 20.0))
                val_by_iter[v_step] = {"val_loss": v_loss, "val_ppl": v_ppl}

    rows = [train_by_iter[k] for k in sorted(train_by_iter)]
    for r in rows:
        v = val_by_iter.get(int(r["iteration"]))
        r["val_loss"] = v["val_loss"] if v else ""
        r["val_ppl"] = v["val_ppl"] if v else ""
    return rows, val_by_iter


def cmd_parse_logs(args: argparse.Namespace) -> int:
    target = Path(args.log_path).resolve()
    if target.is_file():
        log_files = [target]
    elif target.is_dir():
        log_files = sorted(
            [p for p in target.iterdir() if p.is_file() and p.suffix in (".out", ".log", ".txt")],
            key=lambda p: p.stat().st_mtime,
        )
    else:
        print(f"Error: Log path not found: {target}", file=sys.stderr)
        return 1

    rows, val_by_iter = parse_megatron_logs(log_files, default_seq_len=args.seq_len)
    if not rows:
        print(f"[parse-logs] No Megatron iteration lines found in {target}")
        return 0

    fieldnames = [
        "iteration", "total_iters", "consumed_samples", "seq_length", "tokens_bp",
        "tokens_gbp", "lm_loss", "lm_ppl", "val_loss", "val_ppl", "lr",
        "global_batch_size", "grad_norm", "params_norm", "step_time_ms",
        "tflops_per_gpu", "a100_bf16_mfu_pct", "source_log",
    ]

    if args.csv:
        csv_path = Path(args.csv)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    last = rows[-1]
    min_loss = min(float(r["lm_loss"]) for r in rows)
    tflops_vals = [float(r["tflops_per_gpu"]) for r in rows if float(r["tflops_per_gpu"]) > 0]
    mean_tflops = sum(tflops_vals) / len(tflops_vals) if tflops_vals else 0.0
    mean_mfu = (mean_tflops / 312.0) * 100.0 if mean_tflops > 0 else 0.0
    latest_val_step = max(val_by_iter) if val_by_iter else None

    summary_lines = [
        "# Meta-Evo Training Telemetry Summary",
        "",
        f"- **Logs parsed**: {len(log_files)} file(s) ({len(rows)} logged iterations)",
        f"- **Latest step**: `{last['iteration']} / {last['total_iters']}` "
        f"({float(last['tokens_gbp']):.2f} Gbp trained)",
        f"- **Training loss**: latest `{float(last['lm_loss']):.4f}` (min `{min_loss:.4f}`, PPL `{float(last['lm_ppl']):.3f}`)",
    ]
    if latest_val_step is not None:
        vv = val_by_iter[latest_val_step]
        summary_lines.append(
            f"- **Validation loss** (step `{latest_val_step}`): `{vv['val_loss']:.4f}` (PPL `{vv['val_ppl']:.3f}`)"
        )
    if mean_tflops > 0:
        summary_lines.append(
            f"- **Mean GPU throughput**: `{mean_tflops:.1f} TFLOP/s/GPU` (`{mean_mfu:.1f}%` A100 BF16 MFU)"
        )

    if args.summary_md:
        md_path = Path(args.summary_md)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    print("\n".join(summary_lines))
    if args.csv:
        print(f"- **CSV written**: {args.csv}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Meta-Evo Megatron Checkpoint & Telemetry Manager")
    sub = p.add_subparsers(dest="cmd", required=True)

    s_stat = sub.add_parser("status", help="Inspect checkpoints, active step, disk usage, and TensorBoard files")
    s_stat.add_argument("checkpoint_dir", help="Path to CHECKPOINT_DIR")
    s_stat.add_argument("--check-latest", action="store_true", help="Exit non-zero unless active latest checkpoint is complete")
    s_stat.add_argument("--json", action="store_true", help="Emit machine-readable JSON")
    s_stat.set_defaults(func=cmd_status)

    s_prune = sub.add_parser("prune", help="Rotate rolling optimizer checkpoints while preserving latest + milestones")
    s_prune.add_argument("checkpoint_dir", help="Path to CHECKPOINT_DIR")
    s_prune.add_argument("--keep-last", type=int, default=3, help="Number of most recent valid checkpoints to retain (default: 3)")
    s_prune.add_argument("--keep-every", type=int, default=5000, help="Milestone step interval to retain permanently (0 disables)")
    s_prune.add_argument("--remove-incomplete", action="store_true", help="Also delete partial/crashed or uncommitted iter_* dirs")
    s_prune.add_argument("--dry-run", action="store_true", help="Preview deletions without removing files")
    s_prune.set_defaults(func=cmd_prune)

    s_rep = sub.add_parser("repair", help="Remove crashed partial iter_* dirs and repair latest_checkpointed_iteration.txt")
    s_rep.add_argument("checkpoint_dir", help="Path to CHECKPOINT_DIR")
    s_rep.add_argument("--dry-run", action="store_true", help="Preview repair actions without modifying disk")
    s_rep.set_defaults(func=cmd_repair)

    s_arch = sub.add_parser("archive", help="Copy verified checkpoints + TensorBoard logs from scratch to project storage")
    s_arch.add_argument("checkpoint_dir", help="Source CHECKPOINT_DIR (e.g. on /p/scratch)")
    s_arch.add_argument("--dest", required=True, help="Destination archive directory (e.g. on /p/project)")
    s_arch.add_argument("--milestones-only", action="store_true", help="Only archive milestone steps (and --latest if requested)")
    s_arch.add_argument("--every", type=int, default=5000, help="Milestone interval when --milestones-only is set (default: 5000)")
    s_arch.add_argument("--latest", action="store_true", help="Also include the current active latest checkpoint")
    s_arch.add_argument("--dry-run", action="store_true", help="Preview archive copies without writing")
    s_arch.set_defaults(func=cmd_archive)

    s_log = sub.add_parser("parse-logs", help="Parse Megatron/Slurm logs across requeues into CSV and Markdown")
    s_log.add_argument("log_path", help="Slurm log file or directory of slurm-*.out logs")
    s_log.add_argument("--csv", help="Output CSV path for per-step training & validation metrics")
    s_log.add_argument("--summary-md", help="Output Markdown summary path")
    s_log.add_argument("--seq-len", type=int, default=8192, help="Fallback sequence length if not present in log header")
    s_log.set_defaults(func=cmd_parse_logs)

    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
