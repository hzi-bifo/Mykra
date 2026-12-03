#!/usr/bin/env python3
"""
Mykra Zero-Overhead TensorBoard Automated Evaluation & Run-Health Sidecar.

Runs completely OUT-OF-BAND from Megatron GPU training (zero stall on training GPUs):
watches `CHECKPOINT_DIR` for newly saved `iter_XXXXXXX` checkpoints (and optionally
parses live Slurm/Megatron stdout logs) and writes rich decision-making metrics
directly into `TENSORBOARD_DIR/mykra_sidecar/` on the exact same `iteration` x-axis:

  1. `mykra_biomes_bpb/*` & `mykra_biomes_ppl/*`:
     Per-stratum zero-leakage validation bits-per-base & perplexity across all 6
     holdout strata (`host_gut`, `marine_aquatic`, `soil_bgc`, `extremophile_deep`,
     `archaea`, `bacteriophage`), plus `biome_spread_bpb` (worst - best biome).
  2. `mykra_biology/*`:
     `zero_shot_cds_auroc` (synonymous SNP vs. premature stop codon discrimination;
     0.50 = random -> >0.75 = reading frames learned -> >0.85 = strong syntax) and
     `cds_syn_vs_stop_ll_gap`.
  3. `mykra_filter/*`:
     `euk_virus_bpb` & `euk_virus_vs_prok_ppl_ratio` (>1.0 & widening confirms
     excluded eukaryotic viruses remain unlearned).
  4. `mykra_health/*` (when `--log-dir` is supplied):
     `train_bits_per_base` (anchored against 2.00 bits/bp random-DNA ceiling),
     `mfu_pct` (achieved % of A100 312 TFLOP/s peak), `tokens_billions`,
     `throughput_tbp_per_day`, and `loss_spike_delta`.
  5. Writes a human-readable traffic-light Markdown report (`DECISION_DASHBOARD.md`
     + TensorBoard Text tab card when `torch.utils.tensorboard` is available).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_DIR / "eval"))

import eval_mykra as em  # noqa: E402
import manage_checkpoints as mc  # noqa: E402

LN2 = math.log(2.0)


# ==============================================================================
# Pure-Python Castagnoli CRC-32C + TFRecord Event Writer (Zero-Dependency Fallback)
# ==============================================================================
def _build_crc32c_table() -> List[int]:
    poly = 0x82F63B78
    table: List[int] = []
    for i in range(256):
        crc = i
        for _ in range(8):
            crc = (crc >> 1) ^ poly if (crc & 1) else (crc >> 1)
        table.append(crc)
    return table


_CRC32C_TABLE = _build_crc32c_table()


def _masked_crc32c(data: bytes) -> int:
    crc = 0xFFFFFFFF
    for b in data:
        crc = _CRC32C_TABLE[(crc ^ b) & 0xFF] ^ (crc >> 8)
    crc ^= 0xFFFFFFFF
    return (((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) + 0xA282EAD8) & 0xFFFFFFFF


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while val > 0x7F:
        out.append((val & 0x7F) | 0x80)
        val >>= 7
    out.append(val & 0x7F)
    return bytes(out)


def _pb_bytes_field(field_no: int, payload: bytes) -> bytes:
    tag = (field_no << 3) | 2
    return _encode_varint(tag) + _encode_varint(len(payload)) + payload


class PureTFEventWriter:
    """Writes standard TensorBoard `events.out.tfevents.*` files with zero external packages."""

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        host = socket.gethostname().replace("/", "_")
        self.path = log_dir / f"events.out.tfevents.{ts}.{host}.{os.getpid()}.0"
        self._fh = self.path.open("ab")
        # Initial brain.Event:2 header record
        hdr_ev = struct.pack("<Bd", 0x09, time.time()) + _pb_bytes_field(3, b"brain.Event:2")
        self._write_record(hdr_ev)

    def _write_record(self, event_bytes: bytes) -> None:
        len_bytes = struct.pack("<Q", len(event_bytes))
        rec = (
            len_bytes
            + struct.pack("<I", _masked_crc32c(len_bytes))
            + event_bytes
            + struct.pack("<I", _masked_crc32c(event_bytes))
        )
        self._fh.write(rec)

    def add_scalar(self, tag: str, value: float, step: int, wall_time: Optional[float] = None) -> None:
        if not math.isfinite(value):
            return
        wt = time.time() if wall_time is None else wall_time
        val_msg = _pb_bytes_field(1, tag.encode("utf-8")) + struct.pack("<Bf", 0x15, float(value))
        sum_msg = _pb_bytes_field(1, val_msg)
        ev_msg = (
            struct.pack("<Bd", 0x09, wt)
            + b"\x10"
            + _encode_varint(step)
            + _pb_bytes_field(5, sum_msg)
        )
        self._write_record(ev_msg)

    def add_text(self, tag: str, text: str, step: int) -> None:
        # Encode TensorBoard text plugin TensorProto (dtype DT_STRING = 7)
        txt_bytes = text.encode("utf-8")
        # TensorShapeProto: single dim of size 1 -> dim { size: 1 } => 0x12 0x02 0x08 0x01
        shape_pb = b"\x12\x02\x08\x01"
        tensor_pb = b"\x08\x07" + _pb_bytes_field(2, shape_pb) + _pb_bytes_field(8, txt_bytes)
        plugin_data = _pb_bytes_field(1, b"text")
        meta_pb = _pb_bytes_field(1, plugin_data)
        val_msg = (
            _pb_bytes_field(1, tag.encode("utf-8"))
            + _pb_bytes_field(8, tensor_pb)
            + _pb_bytes_field(9, meta_pb)
        )
        sum_msg = _pb_bytes_field(1, val_msg)
        ev_msg = (
            struct.pack("<Bd", 0x09, time.time())
            + b"\x10"
            + _encode_varint(step)
            + _pb_bytes_field(5, sum_msg)
        )
        self._write_record(ev_msg)

    def flush(self) -> None:
        self._fh.flush()

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()


class HybridTBWriter:
    """Uses `torch.utils.tensorboard.SummaryWriter` when installed, else `PureTFEventWriter`."""

    def __init__(self, log_dir: Path) -> None:
        log_dir.mkdir(parents=True, exist_ok=True)
        self._sw = None
        self._pure: Optional[PureTFEventWriter] = None
        try:
            from torch.utils.tensorboard import SummaryWriter  # type: ignore

            self._sw = SummaryWriter(log_dir=str(log_dir))
        except Exception:
            self._pure = PureTFEventWriter(log_dir)

    def add_scalar(self, tag: str, value: float, step: int) -> None:
        if not math.isfinite(value):
            return
        if self._sw is not None:
            self._sw.add_scalar(tag, float(value), global_step=step)
        elif self._pure is not None:
            self._pure.add_scalar(tag, float(value), step=step)

    def add_text(self, tag: str, text: str, step: int) -> None:
        if self._sw is not None:
            self._sw.add_text(tag, text, global_step=step)
        elif self._pure is not None:
            self._pure.add_text(tag, text, step=step)

    def flush(self) -> None:
        if self._sw is not None:
            self._sw.flush()
        elif self._pure is not None:
            self._pure.flush()

    def close(self) -> None:
        if self._sw is not None:
            self._sw.close()
        elif self._pure is not None:
            self._pure.close()


# ==============================================================================
# Fast Subsampled Holdout Biome, CDS & Viral Evaluators
# ==============================================================================
def score_fasta_fast(
    runner: Any,
    fasta_path: Path,
    max_records: int,
    max_bp: int,
) -> Optional[Tuple[float, float, int]]:
    """Returns `(mean_nats, bits_per_base, scored_tokens)` on up to `max_records` sequences."""
    if not fasta_path.is_file():
        return None
    total_nll = 0.0
    total_toks = 0
    for _, seq in em.read_fasta(fasta_path, max_records=max_records):
        if len(seq) < 32:
            continue
        sum_lp, _mean_nll, n_tok = em.sequence_loglikelihood_and_loss(runner, seq, max_len=max_bp)
        if n_tok > 0:
            total_nll += -sum_lp
            total_toks += n_tok
    if total_toks == 0:
        return None
    mean_nats = total_nll / total_toks
    return mean_nats, mean_nats / LN2, total_toks


def score_zero_shot_cds_fast(
    runner: Any,
    cds_fasta: Path,
    max_genes: int,
    max_bp: int,
) -> Optional[Tuple[float, float, int]]:
    """Returns `(auroc, mean_syn_minus_stop_ll_gap, evaluated_genes)`."""
    if not cds_fasta.is_file():
        return None
    import random

    rng = random.Random(42)
    syn_scores: List[float] = []
    stop_scores: List[float] = []
    gaps: List[float] = []
    evaluated = 0

    for _, raw_seq in em.read_fasta(cds_fasta):
        if evaluated >= max_genes:
            break
        seq_trim = raw_seq.upper().strip()[: (max_bp // 3) * 3]
        if len(seq_trim) < 90 or any(ch not in "ACGT" for ch in seq_trim):
            continue
        pair = em.generate_synonymous_and_stop_pair(seq_trim, rng)
        if pair is None:
            continue
        syn_seq, stop_seq, _ = pair
        wt_lp, _, wt_n = em.sequence_loglikelihood_and_loss(runner, seq_trim, max_len=max_bp)
        syn_lp, _, _ = em.sequence_loglikelihood_and_loss(runner, syn_seq, max_len=max_bp)
        stop_lp, _, _ = em.sequence_loglikelihood_and_loss(runner, stop_seq, max_len=max_bp)
        if wt_n == 0:
            continue
        d_syn = syn_lp - wt_lp
        d_stop = stop_lp - wt_lp
        syn_scores.append(d_syn)
        stop_scores.append(d_stop)
        gaps.append(d_syn - d_stop)
        evaluated += 1

    if evaluated < 2:
        return None
    auroc = em.compute_auroc(syn_scores, stop_scores)
    mean_gap = sum(gaps) / len(gaps)
    return auroc, mean_gap, evaluated


def evaluate_checkpoint_into_tb(
    ckpt_iter_dir: Path,
    iteration: int,
    tb_writer: HybridTBWriter,
    model_size: str,
    seq_length: int,
    holdout_dir: Optional[Path],
    euk_virus_fna: Optional[Path],
    device: str,
    use_numpy: bool,
    max_records_per_stratum: int,
    max_cds_genes: int,
    max_eval_bp: int,
) -> Dict[str, Any]:
    """Exports `ckpt_iter_dir` to a temp dir, runs fast biological/biome evals, and logs to TB."""
    t0 = time.time()
    metrics: Dict[str, Any] = {"iteration": iteration}

    with tempfile.TemporaryDirectory(prefix=f"mykra_tbeval_{iteration}_") as tmp_s:
        exp_dir = Path(tmp_s) / "exported"
        subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "export_checkpoint.py"),
                "--checkpoint",
                str(ckpt_iter_dir),
                "--output-dir",
                str(exp_dir),
                "--model-size",
                model_size,
                "--seq-length",
                str(seq_length),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        runner, _ = em.load_runner(exp_dir, force_numpy=use_numpy, device=device)

        # 1. Per-stratum zero-leakage validation perplexity & bits-per-base
        stratum_bpbs: Dict[str, float] = {}
        stratum_ppls: Dict[str, float] = {}
        if holdout_dir is not None and (holdout_dir / "val").is_dir():
            for fna in sorted((holdout_dir / "val").glob("*.fna*")):
                name = fna.name.split(".")[0]
                res = score_fasta_fast(runner, fna, max_records=max_records_per_stratum, max_bp=max_eval_bp)
                if res is not None:
                    nats, bpb, _ = res
                    ppl = math.exp(min(nats, 20.0))
                    stratum_bpbs[name] = bpb
                    stratum_ppls[name] = ppl
                    tb_writer.add_scalar(f"mykra_biomes_bpb/{name}", bpb, iteration)
                    tb_writer.add_scalar(f"mykra_biomes_ppl/{name}", ppl, iteration)

        if stratum_bpbs:
            mean_bpb = sum(stratum_bpbs.values()) / len(stratum_bpbs)
            mean_ppl = math.exp(min(mean_bpb * LN2, 20.0))
            spread_bpb = max(stratum_bpbs.values()) - min(stratum_bpbs.values())
            tb_writer.add_scalar("mykra_biomes_bpb/macro_avg", mean_bpb, iteration)
            tb_writer.add_scalar("mykra_biomes_bpb/worst_minus_best_spread", spread_bpb, iteration)
            tb_writer.add_scalar("mykra_biomes_ppl/macro_avg", mean_ppl, iteration)
            metrics["biomes_bpb"] = {k: round(v, 4) for k, v in stratum_bpbs.items()}
            metrics["macro_val_bpb"] = round(mean_bpb, 4)
            metrics["macro_val_ppl"] = round(mean_ppl, 4)
            metrics["biome_spread_bpb"] = round(spread_bpb, 4)

        # 2. Zero-shot CDS reading-frame discrimination (synonymous vs nonsense stop codon)
        cds_fna = holdout_dir / "cds" / "val_cds.fna.gz" if holdout_dir is not None else None
        if cds_fna is not None and cds_fna.is_file():
            cds_res = score_zero_shot_cds_fast(runner, cds_fna, max_genes=max_cds_genes, max_bp=max_eval_bp)
            if cds_res is not None:
                auroc, ll_gap, n_genes = cds_res
                tb_writer.add_scalar("mykra_biology/zero_shot_cds_auroc", auroc, iteration)
                tb_writer.add_scalar("mykra_biology/cds_syn_vs_stop_ll_gap", ll_gap, iteration)
                metrics["zero_shot_cds_auroc"] = round(auroc, 4)
                metrics["cds_syn_vs_stop_ll_gap"] = round(ll_gap, 4)
                metrics["cds_genes_scored"] = n_genes

        # 3. Eukaryotic-virus exclusion contrast ratio
        if euk_virus_fna is not None and euk_virus_fna.is_file():
            vres = score_fasta_fast(runner, euk_virus_fna, max_records=max_records_per_stratum, max_bp=max_eval_bp)
            if vres is not None:
                vnats, vbpb, _ = vres
                vppl = math.exp(min(vnats, 20.0))
                tb_writer.add_scalar("mykra_filter/euk_virus_bpb", vbpb, iteration)
                tb_writer.add_scalar("mykra_filter/euk_virus_ppl", vppl, iteration)
                metrics["euk_virus_bpb"] = round(vbpb, 4)
                metrics["euk_virus_ppl"] = round(vppl, 4)
                if "macro_val_ppl" in metrics and metrics["macro_val_ppl"] > 0:
                    ratio = vppl / metrics["macro_val_ppl"]
                    tb_writer.add_scalar("mykra_filter/euk_virus_vs_prok_ppl_ratio", ratio, iteration)
                    metrics["euk_virus_vs_prok_ppl_ratio"] = round(ratio, 4)

    metrics["eval_wall_sec"] = round(time.time() - t0, 2)
    tb_writer.add_scalar("mykra_health/sidecar_eval_seconds", metrics["eval_wall_sec"], iteration)
    return metrics


MODEL_APPROX_PARAMS = {
    "3b": 3.02e9,
    "1b": 1.06e9,
    "350m": 0.35e9,
    "125m": 0.085e9,
    "tiny": 1.0e6,
}


def sync_logs_into_tb(
    log_dir: Path,
    tb_writer: HybridTBWriter,
    logged_steps: set[int],
    model_size: str,
    seq_length: int,
    world_size: int,
    peak_tflops: float,
) -> Optional[Dict[str, Any]]:
    log_files = sorted(p for p in log_dir.glob("*") if p.is_file() and p.suffix in (".out", ".log", ".txt"))
    if not log_files:
        return None
    rows, val_by_iter = mc.parse_megatron_logs(log_files, default_seq_len=seq_length)
    if not rows:
        return None
    prev_loss: Optional[float] = None
    latest: Optional[Dict[str, Any]] = None
    approx_params = MODEL_APPROX_PARAMS.get(model_size, 3.02e9)

    for r in rows:
        step = int(r["iteration"])  # type: ignore[arg-type]
        loss = float(r["lm_loss"]) if r.get("lm_loss") is not None else None  # type: ignore[arg-type]
        spike = (loss - prev_loss) if (loss is not None and prev_loss is not None) else 0.0
        if loss is not None:
            prev_loss = loss

        step_ms = float(r.get("step_time_ms") or 0.0)  # type: ignore[arg-type]
        gbs = int(r.get("global_batch_size") or 0)  # type: ignore[arg-type]
        s_len = int(r.get("seq_length") or seq_length)  # type: ignore[arg-type]
        tflops = float(r.get("tflops_per_gpu") or 0.0)  # type: ignore[arg-type]
        if tflops <= 0.0 and step_ms > 0.0 and gbs > 0 and world_size > 0:
            tokens_step = gbs * s_len
            tflops = (6.0 * approx_params * tokens_step) / (world_size * (step_ms / 1000.0) * 1e12)
        mfu_pct = (tflops / peak_tflops) * 100.0 if (tflops > 0.0 and peak_tflops > 0.0) else 0.0

        enriched = dict(r)
        enriched["tflops_per_gpu"] = round(tflops, 2)
        enriched["mfu_pct"] = round(mfu_pct, 2)
        latest = enriched

        if step in logged_steps:
            continue
        if loss is not None:
            bpb = loss / LN2
            tb_writer.add_scalar("mykra_health/train_bits_per_base", bpb, step)
            tb_writer.add_scalar("mykra_health/loss_spike_delta", spike, step)
        if step in val_by_iter and "val_loss" in val_by_iter[step]:
            tb_writer.add_scalar("mykra_health/val_bits_per_base", val_by_iter[step]["val_loss"] / LN2, step)
        if mfu_pct > 0.0:
            tb_writer.add_scalar("mykra_health/mfu_pct", mfu_pct, step)
            tb_writer.add_scalar("mykra_health/tflops_per_gpu", tflops, step)
        if r.get("tokens_gbp") is not None:
            tb_writer.add_scalar("mykra_health/tokens_billions", float(r["tokens_gbp"]), step)  # type: ignore[arg-type]
        if step_ms > 0.0 and gbs > 0:
            tok_per_s = (gbs * s_len) / (step_ms / 1000.0)
            tb_writer.add_scalar("mykra_health/throughput_tbp_per_day", tok_per_s * 86400.0 / 1e12, step)
        logged_steps.add(step)
    return latest


def build_decision_markdown(
    eval_history: List[Dict[str, Any]],
    latest_log: Optional[Dict[str, Any]],
) -> str:
    lines = [
        "# Mykra Live Training Decision Dashboard",
        f"_Updated UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
        "## 1. Quick Decision Gates (How Is Training Going?)",
        "",
        "| Signal | Current | Reference / Target | Status |",
        "| :--- | :---: | :--- | :---: |",
    ]
    latest_ev = eval_history[-1] if eval_history else {}
    bpb = latest_ev.get("macro_val_bpb")
    if bpb is None and latest_log and latest_log.get("lm_loss") is not None:
        bpb = float(latest_log["lm_loss"]) / LN2

    if bpb is not None:
        st = "GOOD (learning syntax)" if bpb < 1.92 else ("WARMING UP (<2.00 random)" if bpb < 2.00 else "WATCH (>=2.00 random baseline)")
        lines.append(f"| **Bits per Base (`bpb`)** | `{bpb:.4f}` | `< 2.00` beats uniform random DNA; `< 1.75` strong conservation | **{st}** |")

    auroc = latest_ev.get("zero_shot_cds_auroc")
    if auroc is not None:
        st = "STRONG (>0.75)" if auroc >= 0.75 else ("EMERGING (>0.58)" if auroc >= 0.58 else "EARLY (~0.50 random)")
        lines.append(f"| **Zero-Shot CDS `AUROC`** | `{auroc:.3f}` | `0.50` random $\\rightarrow$ `> 0.75` reading frames learned | **{st}** |")

    spread = latest_ev.get("biome_spread_bpb")
    if spread is not None:
        st = "BALANCED" if spread <= 0.30 else "WATCH (consider biome re-weighting)"
        lines.append(f"| **Biome Spread (`worst - best bpb`)** | `{spread:.3f}` | `<= 0.30 bpb` across all 6 ecological strata | **{st}** |")

    vratio = latest_ev.get("euk_virus_vs_prok_ppl_ratio")
    if vratio is not None:
        st = "CLEAN (>1.0)" if vratio >= 1.0 else "CHECK"
        lines.append(f"| **Euk-Virus / Prok PPL Ratio** | `{vratio:.3f}x` | `> 1.00x` & rising (confirming viral exclusion) | **{st}** |")

    if latest_log and latest_log.get("mfu_pct") is not None:
        mfu = float(latest_log["mfu_pct"])
        st = "OPTIMAL (>=40%)" if mfu >= 40.0 else ("OK (25-40%)" if mfu >= 25.0 else "LOW (<25% — check I/O or batch)")
        lines.append(f"| **Cluster MFU %** | `{mfu:.1f}%` | `40–52%` expected on JUWELS A100 | **{st}** |")

    if "biomes_bpb" in latest_ev:
        lines.extend([
            "",
            f"## 2. Per-Biome Holdout Bits-per-Base (Step `{latest_ev['iteration']}`)",
            "",
            "| Holdout Stratum | Bits/bp (`bpb`) | Perplexity (`2^bpb`) |",
            "| :--- | ---: | ---: |",
        ])
        for k, v in sorted(latest_ev["biomes_bpb"].items()):
            lines.append(f"| `{k}` | `{v:.4f}` | `{2.0 ** v:.3f}` |")

    if len(eval_history) > 1:
        lines.extend([
            "",
            "## 3. Checkpoint Progression",
            "",
            "| Iteration | Macro Val `bpb` | Zero-Shot CDS `AUROC` | Virus/Prok PPL Ratio | Eval Time (s) |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ])
        for ev in eval_history[-10:]:
            mb = f"`{ev['macro_val_bpb']:.4f}`" if "macro_val_bpb" in ev else "—"
            au = f"`{ev['zero_shot_cds_auroc']:.3f}`" if "zero_shot_cds_auroc" in ev else "—"
            vr = f"`{ev['euk_virus_vs_prok_ppl_ratio']:.3f}x`" if "euk_virus_vs_prok_ppl_ratio" in ev else "—"
            lines.append(f"| `{ev['iteration']}` | {mb} | {au} | {vr} | `{ev.get('eval_wall_sec', 0):.1f}` |")

    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Mykra zero-overhead TensorBoard sidecar evaluator & run-health monitor")
    ap.add_argument("--checkpoint-dir", required=True, help="Megatron CHECKPOINT_DIR containing iter_XXXXXXX folders")
    ap.add_argument("--tensorboard-dir", default=None, help="TensorBoard root dir (default: <checkpoint-dir>/tensorboard)")
    ap.add_argument("--model-size", default="3b", choices=["125m", "350m", "1b", "3b", "tiny"], help="Model preset")
    ap.add_argument("--seq-length", type=int, default=8192, help="Context length")
    ap.add_argument("--holdout-dir", default="ref_db/holdout", help="Directory created by scripts/build_holdout_set.py")
    ap.add_argument(
        "--euk-virus-fna",
        default="ref_db/eukaryotic_viruses/eukaryotic_viruses.fna.gz",
        help="Optional eukaryotic_viruses.fna.gz for tracking viral PPL contrast ratio",
    )
    ap.add_argument("--log-dir", default=None, help="Optional Slurm/stdout log directory for MFU, bpb & spike tracking")
    ap.add_argument("--world-size", type=int, default=512, help="GPU world size for MFU estimation from logs")
    ap.add_argument("--peak-tflops", type=float, default=312.0, help="Hardware peak TFLOP/s/GPU (312 for A100 BF16, 65 for T4 FP16)")
    ap.add_argument("--device", default="cpu", help="Device for sidecar inference ('cpu' for 0 GPU impact, or 'cuda:0')")
    ap.add_argument("--numpy", action="store_true", help="Force pure-NumPy inference runner")
    ap.add_argument("--max-records-per-stratum", type=int, default=6, help="Contigs scored per biome stratum (fast snapshot)")
    ap.add_argument("--max-cds-genes", type=int, default=24, help="Held-out RefSeq CDS genes scored per checkpoint")
    ap.add_argument("--max-eval-bp", type=int, default=2048, help="Max bp per sequence during fast sidecar snapshot")
    ap.add_argument("--watch", action="store_true", help="Keep polling continuously alongside training / TensorBoard")
    ap.add_argument("--poll-seconds", type=int, default=30, help="Polling interval in seconds when --watch is active")
    ap.add_argument("--latest-only", action="store_true", help="Evaluate only the newest unevaluated checkpoint")
    args = ap.parse_args()

    ckpt_dir = Path(args.checkpoint_dir).resolve()
    tb_root = Path(args.tensorboard_dir).resolve() if args.tensorboard_dir else (ckpt_dir / "tensorboard")
    sidecar_tb_dir = tb_root / "mykra_sidecar"
    sidecar_tb_dir.mkdir(parents=True, exist_ok=True)

    state_file = sidecar_tb_dir / "sidecar_state.json"
    state: Dict[str, Any] = {"evaluated_iterations": {}, "logged_log_steps": []}
    if state_file.is_file():
        try:
            state = json.loads(state_file.read_text(encoding="utf-8"))
        except Exception:
            pass

    evaluated_map: Dict[str, Dict[str, Any]] = state.get("evaluated_iterations", {})
    logged_steps: set[int] = set(int(x) for x in state.get("logged_log_steps", []))

    holdout_dir = Path(args.holdout_dir) if args.holdout_dir else None
    if holdout_dir is not None and not holdout_dir.is_dir():
        holdout_dir = None
    euk_fna = Path(args.euk_virus_fna) if args.euk_virus_fna else None
    if euk_fna is not None and not euk_fna.is_file():
        euk_fna = None
    log_dir = Path(args.log_dir) if args.log_dir else None

    writer = HybridTBWriter(sidecar_tb_dir)
    try:
        while True:
            changed = False
            latest_log = None
            if log_dir is not None and log_dir.is_dir():
                prev_n = len(logged_steps)
                latest_log = sync_logs_into_tb(
                    log_dir=log_dir,
                    tb_writer=writer,
                    logged_steps=logged_steps,
                    model_size=args.model_size,
                    seq_length=args.seq_length,
                    world_size=args.world_size,
                    peak_tflops=args.peak_tflops,
                )
                if len(logged_steps) != prev_n:
                    changed = True

            if ckpt_dir.is_dir():
                scan_rep = mc.scan_checkpoints(ckpt_dir)
                ckpts = [
                    c
                    for c in scan_rep.get("checkpoints", [])  # type: ignore[union-attr]
                    if c.get("complete") and isinstance(c.get("step"), int)
                ]
                if args.latest_only and ckpts:
                    ckpts = [ckpts[-1]]
                for c in ckpts:
                    step_int = int(c["step"])
                    c_path = Path(str(c["path"]))
                    key = str(step_int)
                    if key in evaluated_map:
                        continue
                    print(f"[tb-sidecar] Evaluating checkpoint iter_{step_int:07d}...")
                    ev_metrics = evaluate_checkpoint_into_tb(
                        ckpt_iter_dir=c_path,
                        iteration=step_int,
                        tb_writer=writer,
                        model_size=args.model_size,
                        seq_length=args.seq_length,
                        holdout_dir=holdout_dir,
                        euk_virus_fna=euk_fna,
                        device=args.device,
                        use_numpy=args.numpy,
                        max_records_per_stratum=args.max_records_per_stratum,
                        max_cds_genes=args.max_cds_genes,
                        max_eval_bp=args.max_eval_bp,
                    )
                    evaluated_map[key] = ev_metrics
                    changed = True
                    print(
                        f"[tb-sidecar] iter_{step_int:07d} done in {ev_metrics['eval_wall_sec']}s: "
                        f"bpb={ev_metrics.get('macro_val_bpb', 'n/a')}, "
                        f"cds_auroc={ev_metrics.get('zero_shot_cds_auroc', 'n/a')}, "
                        f"virus_ratio={ev_metrics.get('euk_virus_vs_prok_ppl_ratio', 'n/a')}"
                    )

            if changed or not (tb_root / "DECISION_DASHBOARD.md").is_file():
                ordered_hist = [evaluated_map[k] for k in sorted(evaluated_map.keys(), key=lambda x: int(x))]
                md = build_decision_markdown(ordered_hist, latest_log)
                dash_path = tb_root / "DECISION_DASHBOARD.md"
                dash_path.write_text(md, encoding="utf-8")
                step_for_card = ordered_hist[-1]["iteration"] if ordered_hist else (int(latest_log["iteration"]) if latest_log else 0)
                writer.add_text("mykra_summary/decision_dashboard", md, step_for_card)
                writer.flush()
                state["evaluated_iterations"] = evaluated_map
                state["logged_log_steps"] = sorted(logged_steps)
                state_file.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")

            if not args.watch:
                break
            time.sleep(max(5, args.poll_seconds))
    finally:
        writer.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
