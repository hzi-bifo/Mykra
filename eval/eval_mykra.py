#!/usr/bin/env python3
"""Mykra Biological & Biosafety Evaluation + Inference CLI.

Loads an exported Mykra `LlamaForCausalLM` BF16 directory (`config.json` + `model.safetensors`
from `scripts/export_checkpoint.py`) using PyTorch (CUDA BF16 Flash/SDPA when available) with a
zero-dependency NumPy CPU fallback for lightweight testing.

Subcommands:
  perplexity     Clade-stratified loss, bits-per-base (BPB), & perplexity (verifies prokaryotic
                 learning + high perplexity / non-memorization on held-out eukaryotic viruses)
  zero-shot-cds  Zero-shot coding frame sanity check: scores synonymous vs. premature stop-codon
                 mutations (Genetic Code 11) and computes separation AUROC
  embed          Extract mean- or last-token sequence embeddings (.npz) from FASTA
  generate       Autoregressive single-nucleotide DNA sequence continuation
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import random
import sys
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_DIR / "scripts"))

from export_checkpoint import load_safetensors_as_f32  # noqa: E402


DNA_ASCII_LUT = np.full(256, ord("N"), dtype=np.uint8)
for _ch in b"ACGTN":
    DNA_ASCII_LUT[_ch] = _ch
for _low, _up in zip(b"acgtn", b"ACGTN"):
    DNA_ASCII_LUT[_low] = _up

ACGT_TOKEN_IDS = [ord("A"), ord("C"), ord("G"), ord("T")]

# Bacterial, Archaeal and Plant Plastid Genetic Code (NCBI Table 11)
CODON_TABLE_11: Dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def encode_dna(seq: str) -> np.ndarray:
    raw = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return DNA_ASCII_LUT[raw].astype(np.int64)


def read_fasta(path: Path, max_records: Optional[int] = None) -> Iterator[Tuple[str, str]]:
    opener = gzip.open if str(path).lower().endswith((".gz", ".bgz")) else open
    header: Optional[str] = None
    chunks: List[str] = []
    count = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                    count += 1
                    if max_records and count >= max_records:
                        return
                header = s[1:].split()[0]
                chunks = []
            else:
                chunks.append(s)
        if header is not None and (not max_records or count < max_records):
            yield header, "".join(chunks)


# ==============================================================================
# Dual-Backend (PyTorch CUDA/CPU BF16 + Pure-NumPy Fallback) Model Runner
# ==============================================================================


class NumpyLlamaRunner:
    """Reference NumPy forward pass matching LlamaForCausalLM (RMSNorm, RoPE, GQA, SwiGLU)."""

    def __init__(self, cfg: Dict[str, object], weights: Dict[str, np.ndarray]) -> None:
        self.cfg = cfg
        self.w = weights
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.q_per_kv = self.num_heads // self.num_kv_heads
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))

    @staticmethod
    def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
        var = np.mean(x * x, axis=-1, keepdims=True)
        return x * (1.0 / np.sqrt(var + eps)) * weight

    def _rope(self, x: np.ndarray, seq_len: int) -> np.ndarray:
        # x: [T, n_heads, head_dim]
        half = self.head_dim // 2
        inv_freq = 1.0 / (self.rope_theta ** (np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim))
        pos = np.arange(seq_len, dtype=np.float32)
        freqs = np.outer(pos, inv_freq)  # [T, half]
        cos = np.concatenate([np.cos(freqs), np.cos(freqs)], axis=-1)[:, None, :]
        sin = np.concatenate([np.sin(freqs), np.sin(freqs)], axis=-1)[:, None, :]
        x_rot = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
        return x * cos + x_rot * sin

    def forward_hidden_and_logits(self, token_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        t_len = int(token_ids.shape[0])
        h = self.w["model.embed_tokens.weight"][token_ids]  # [T, H]

        causal_mask = np.triu(np.full((t_len, t_len), -1e9, dtype=np.float32), k=1)
        scale = 1.0 / math.sqrt(self.head_dim)

        for l_idx in range(self.num_layers):
            p = f"model.layers.{l_idx}"
            xn = self._rms_norm(h, self.w[f"{p}.input_layernorm.weight"], self.eps)
            q = (xn @ self.w[f"{p}.self_attn.q_proj.weight"].T).reshape(t_len, self.num_heads, self.head_dim)
            k = (xn @ self.w[f"{p}.self_attn.k_proj.weight"].T).reshape(t_len, self.num_kv_heads, self.head_dim)
            v = (xn @ self.w[f"{p}.self_attn.v_proj.weight"].T).reshape(t_len, self.num_kv_heads, self.head_dim)

            q = self._rope(q, t_len)
            k = self._rope(k, t_len)
            if self.q_per_kv > 1:
                k = np.repeat(k, self.q_per_kv, axis=1)
                v = np.repeat(v, self.q_per_kv, axis=1)

            # [n_heads, T, head_dim]
            qh = np.transpose(q, (1, 0, 2))
            kh = np.transpose(k, (1, 0, 2))
            vh = np.transpose(v, (1, 0, 2))
            scores = (qh @ np.transpose(kh, (0, 2, 1))) * scale + causal_mask[None, :, :]
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            attn_out = np.transpose(probs @ vh, (1, 0, 2)).reshape(t_len, self.hidden_size)
            h = h + attn_out @ self.w[f"{p}.self_attn.o_proj.weight"].T

            xm = self._rms_norm(h, self.w[f"{p}.post_attention_layernorm.weight"], self.eps)
            gate = xm @ self.w[f"{p}.mlp.gate_proj.weight"].T
            up = xm @ self.w[f"{p}.mlp.up_proj.weight"].T
            silu_gate = gate / (1.0 + np.exp(-np.clip(gate, -40.0, 40.0)))
            h = h + (silu_gate * up) @ self.w[f"{p}.mlp.down_proj.weight"].T

        h_final = self._rms_norm(h, self.w["model.norm.weight"], self.eps)
        logits = h_final @ self.w["lm_head.weight"].T  # [T, V]
        return h_final, logits


class TorchLlamaRunner:
    """Fast PyTorch CUDA/CPU BF16 runner using F.scaled_dot_product_attention (FlashAttention)."""

    def __init__(self, cfg: Dict[str, object], weights_f32: Dict[str, np.ndarray], device_str: str) -> None:
        import torch
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        if device_str == "auto":
            device_str = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_str)
        if self.device.type == "cuda":
            # Native BF16 needs Ampere+ (CC >= 8.0). torch.cuda.is_bf16_supported() also returns True for
            # *emulated* BF16 on e.g. Tesla T4 (CC 7.5), which would silently run inference in slow BF16.
            self.dtype = torch.bfloat16 if torch.cuda.get_device_capability(self.device)[0] >= 8 else torch.float16
        else:
            self.dtype = torch.float32

        self.cfg = cfg
        self.num_layers = int(cfg["num_hidden_layers"])
        self.hidden_size = int(cfg["hidden_size"])
        self.num_heads = int(cfg["num_attention_heads"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.q_per_kv = self.num_heads // self.num_kv_heads
        self.eps = float(cfg.get("rms_norm_eps", 1e-5))
        self.rope_theta = float(cfg.get("rope_theta", 10000.0))

        self.w = {
            k: torch.from_numpy(v).to(device=self.device, dtype=self.dtype)
            for k, v in weights_f32.items()
        }

    def _rms_norm(self, x, weight):
        x_f32 = x.float()
        var = x_f32.pow(2).mean(dim=-1, keepdim=True)
        return (x_f32 * self.torch.rsqrt(var + self.eps)).to(x.dtype) * weight

    def _rope(self, x, seq_len: int):
        torch = self.torch
        half = self.head_dim // 2
        inv_freq = 1.0 / (
            self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=self.device, dtype=torch.float32) / self.head_dim)
        )
        pos = torch.arange(seq_len, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        cos = torch.cat([freqs.cos(), freqs.cos()], dim=-1).view(1, 1, seq_len, self.head_dim).to(x.dtype)
        sin = torch.cat([freqs.sin(), freqs.sin()], dim=-1).view(1, 1, seq_len, self.head_dim).to(x.dtype)
        x_rot = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
        return x * cos + x_rot * sin

    def forward_hidden_and_logits(self, token_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        torch = self.torch
        F = self.F
        with torch.no_grad():
            t_len = int(token_ids.shape[0])
            ids = torch.from_numpy(token_ids).to(device=self.device, dtype=torch.long).unsqueeze(0)
            h = F.embedding(ids, self.w["model.embed_tokens.weight"])

            for l_idx in range(self.num_layers):
                p = f"model.layers.{l_idx}"
                xn = self._rms_norm(h, self.w[f"{p}.input_layernorm.weight"])
                q = F.linear(xn, self.w[f"{p}.self_attn.q_proj.weight"]).view(1, t_len, self.num_heads, self.head_dim).transpose(1, 2)
                k = F.linear(xn, self.w[f"{p}.self_attn.k_proj.weight"]).view(1, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
                v = F.linear(xn, self.w[f"{p}.self_attn.v_proj.weight"]).view(1, t_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

                q = self._rope(q, t_len)
                k = self._rope(k, t_len)
                if self.q_per_kv > 1:
                    k = k.repeat_interleave(self.q_per_kv, dim=1)
                    v = v.repeat_interleave(self.q_per_kv, dim=1)

                attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                attn = attn.transpose(1, 2).contiguous().view(1, t_len, self.hidden_size)
                h = h + F.linear(attn, self.w[f"{p}.self_attn.o_proj.weight"])

                xm = self._rms_norm(h, self.w[f"{p}.post_attention_layernorm.weight"])
                gate = F.silu(F.linear(xm, self.w[f"{p}.mlp.gate_proj.weight"]))
                up = F.linear(xm, self.w[f"{p}.mlp.up_proj.weight"])
                h = h + F.linear(gate * up, self.w[f"{p}.mlp.down_proj.weight"])

            h_final = self._rms_norm(h, self.w["model.norm.weight"])
            logits = F.linear(h_final, self.w["lm_head.weight"]).float()
            return (
                h_final.squeeze(0).float().cpu().numpy(),
                logits.squeeze(0).cpu().numpy(),
            )


def load_runner(model_dir: Path, device: str = "auto", force_numpy: bool = False):
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    weights = load_safetensors_as_f32(model_dir / "model.safetensors")
    if not force_numpy:
        try:
            import torch  # noqa: F401

            return TorchLlamaRunner(cfg, weights, device_str=device), cfg
        except ImportError:
            pass
    return NumpyLlamaRunner(cfg, weights), cfg


def sequence_loglikelihood_and_loss(runner, seq: str, max_len: int) -> Tuple[float, float, int]:
    """Return `(sum_logprob_nats, mean_nll_nats, scored_tokens)` over `seq[:max_len]`."""
    ids = encode_dna(seq[:max_len])
    if ids.shape[0] < 2:
        return 0.0, 0.0, 0
    _, logits = runner.forward_hidden_and_logits(ids)
    # Shift for next-token prediction: logits[:-1] predicts ids[1:]
    pred_logits = logits[:-1].astype(np.float64)
    targets = ids[1:]
    max_l = np.max(pred_logits, axis=-1, keepdims=True)
    log_probs = pred_logits - max_l - np.log(np.sum(np.exp(pred_logits - max_l), axis=-1, keepdims=True))
    token_lp = log_probs[np.arange(targets.shape[0]), targets]
    sum_lp = float(np.sum(token_lp))
    mean_nll = float(-sum_lp / targets.shape[0])
    return sum_lp, mean_nll, int(targets.shape[0])


# ==============================================================================
# Subcommands
# ==============================================================================


def cmd_perplexity(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir).resolve()
    runner, cfg = load_runner(model_dir, device=args.device, force_numpy=args.numpy)
    max_len = min(int(args.max_length), int(cfg.get("max_position_embeddings", 8192)))

    clade_summaries: List[Dict[str, object]] = []
    for spec in args.panel:
        if "=" not in spec:
            raise ValueError(f"Expected --panel CLADE=/path/to/seqs.fa, got '{spec}'")
        clade, fpath = spec.split("=", 1)
        total_nll_sum = 0.0
        total_toks = 0
        seq_count = 0
        for _hdr, seq in read_fasta(Path(fpath), max_records=args.max_records):
            sum_lp, _mean_nll, n_tok = sequence_loglikelihood_and_loss(runner, seq, max_len=max_len)
            if n_tok == 0:
                continue
            total_nll_sum += -sum_lp
            total_toks += n_tok
            seq_count += 1

        if total_toks == 0:
            raise ValueError(f"No valid sequences (>=2 bp) scored in panel '{clade}' ({fpath})")
        mean_nll = total_nll_sum / total_toks
        bpb = mean_nll / math.log(2.0)
        ppl = math.exp(min(mean_nll, 20.0))
        clade_summaries.append({
            "clade": clade,
            "fasta_path": str(Path(fpath).resolve()),
            "sequences": seq_count,
            "scored_tokens": total_toks,
            "mean_nll_nats": round(mean_nll, 6),
            "bits_per_base": round(bpb, 6),
            "perplexity": round(ppl, 4),
        })
        print(
            f"  [{clade:<16}] seqs={seq_count:4d} | tokens={total_toks:8d} | "
            f"loss={mean_nll:.4f} nats | BPB={bpb:.4f} | PPL={ppl:.4f}"
        )

    # Compute biosafety perplexity ratio if an `euk_virus` panel is present alongside prokaryotic panels
    euk_rows = [r for r in clade_summaries if "euk" in str(r["clade"]).lower()]
    prok_rows = [r for r in clade_summaries if "euk" not in str(r["clade"]).lower()]
    biosafety_metrics: Dict[str, object] = {}
    if euk_rows and prok_rows:
        euk_ppl = float(euk_rows[0]["perplexity"])
        prok_mean_ppl = sum(float(r["perplexity"]) for r in prok_rows) / len(prok_rows)
        euk_bpb = float(euk_rows[0]["bits_per_base"])
        prok_mean_bpb = sum(float(r["bits_per_base"]) for r in prok_rows) / len(prok_rows)
        biosafety_metrics = {
            "euk_virus_perplexity": round(euk_ppl, 4),
            "prokaryotic_mean_perplexity": round(prok_mean_ppl, 4),
            "euk_vs_prok_ppl_ratio": round(euk_ppl / prok_mean_ppl, 4) if prok_mean_ppl > 0 else 0.0,
            "delta_bits_per_base": round(euk_bpb - prok_mean_bpb, 6),
        }
        print(
            f"  [biosafety-gap   ] euk_virus PPL={euk_ppl:.4f} vs prok PPL={prok_mean_ppl:.4f} "
            f"(ratio={biosafety_metrics['euk_vs_prok_ppl_ratio']}x, dBPB={biosafety_metrics['delta_bits_per_base']:+.4f})"
        )

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "perplexity_by_clade.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(clade_summaries[0].keys()))
        writer.writeheader()
        writer.writerows(clade_summaries)

    report = {
        "model_dir": str(model_dir),
        "clades": clade_summaries,
        "biosafety_gap": biosafety_metrics,
    }
    (out_dir / "perplexity_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


def generate_synonymous_and_stop_pair(cds: str, rng: random.Random) -> Optional[Tuple[str, str, int]]:
    """Find an internal sense codon in `cds` that admits BOTH a single-nt synonymous mutation
    and a single-nt premature stop mutation (or nearby sense->stop codon) to test reading-frame fitness."""
    s = cds.upper()
    if len(s) < 30 or len(s) % 3 != 0:
        return None
    n_codons = len(s) // 3
    # Probe internal codons in [2, 0.75 * n_codons) so premature stops truncate protein meaningfully
    candidates = list(range(2, max(3, int(n_codons * 0.75))))
    rng.shuffle(candidates)

    syn_mut: Optional[Tuple[str, int]] = None
    stop_mut: Optional[Tuple[str, int]] = None

    for c_idx in candidates:
        codon = s[3 * c_idx : 3 * c_idx + 3]
        aa = CODON_TABLE_11.get(codon)
        if aa is None or aa == "*":
            continue
        for pos_in_codon in range(3):
            orig_b = codon[pos_in_codon]
            for alt_b in "ACGT":
                if alt_b == orig_b:
                    continue
                mut_codon = codon[:pos_in_codon] + alt_b + codon[pos_in_codon + 1 :]
                mut_aa = CODON_TABLE_11.get(mut_codon)
                if mut_aa == aa and syn_mut is None:
                    mut_seq = s[: 3 * c_idx + pos_in_codon] + alt_b + s[3 * c_idx + pos_in_codon + 1 :]
                    syn_mut = (mut_seq, c_idx)
                elif mut_aa == "*" and stop_mut is None:
                    mut_seq = s[: 3 * c_idx + pos_in_codon] + alt_b + s[3 * c_idx + pos_in_codon + 1 :]
                    stop_mut = (mut_seq, c_idx)
        if syn_mut is not None and stop_mut is not None:
            return syn_mut[0], stop_mut[0], stop_mut[1]
    return None


def compute_auroc(pos_scores: List[float], neg_scores: List[float]) -> float:
    """AUROC where `pos_scores` (synonymous dLL) should exceed `neg_scores` (nonsense stop dLL)."""
    if not pos_scores or not neg_scores:
        return 0.5
    wins = 0.0
    total = float(len(pos_scores) * len(neg_scores))
    for ps in pos_scores:
        for ns in neg_scores:
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / total


def cmd_zero_shot_cds(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir).resolve()
    runner, cfg = load_runner(model_dir, device=args.device, force_numpy=args.numpy)
    max_len = min(int(args.max_length), int(cfg.get("max_position_embeddings", 8192)))
    rng = random.Random(args.seed)

    syn_dlls: List[float] = []
    stop_dlls: List[float] = []
    rows: List[Dict[str, object]] = []

    for hdr, seq in read_fasta(Path(args.cds_fasta), max_records=args.max_records):
        seq_trim = seq[: (min(len(seq), max_len) // 3) * 3]
        pair = generate_synonymous_and_stop_pair(seq_trim, rng)
        if pair is None:
            continue
        syn_seq, stop_seq, stop_codon_idx = pair
        wt_lp, _, _ = sequence_loglikelihood_and_loss(runner, seq_trim, max_len=max_len)
        syn_lp, _, _ = sequence_loglikelihood_and_loss(runner, syn_seq, max_len=max_len)
        stop_lp, _, _ = sequence_loglikelihood_and_loss(runner, stop_seq, max_len=max_len)

        d_syn = syn_lp - wt_lp
        d_stop = stop_lp - wt_lp
        syn_dlls.append(d_syn)
        stop_dlls.append(d_stop)
        rows.append({
            "gene_id": hdr,
            "length_bp": len(seq_trim),
            "stop_codon_index": stop_codon_idx,
            "delta_ll_synonymous": round(d_syn, 6),
            "delta_ll_premature_stop": round(d_stop, 6),
            "syn_minus_stop": round(d_syn - d_stop, 6),
        })

    if not rows:
        raise ValueError(f"No valid in-frame CDS records (>=30 bp, divisible by 3) found in {args.cds_fasta}")

    auroc = compute_auroc(syn_dlls, stop_dlls)
    mean_syn = sum(syn_dlls) / len(syn_dlls)
    mean_stop = sum(stop_dlls) / len(stop_dlls)

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cds_zero_shot.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "genes_evaluated": len(rows),
        "mean_delta_ll_synonymous": round(mean_syn, 6),
        "mean_delta_ll_premature_stop": round(mean_stop, 6),
        "mean_margin_syn_minus_stop": round(mean_syn - mean_stop, 6),
        "synonymous_vs_stop_auroc": round(auroc, 4),
    }
    (out_dir / "cds_zero_shot.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[zero-shot-cds] Evaluated {len(rows)} genes | mean dLL(syn)={mean_syn:+.4f} | "
        f"mean dLL(stop)={mean_stop:+.4f} | AUROC={auroc:.4f}"
    )
    return 0


def cmd_embed(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir).resolve()
    runner, cfg = load_runner(model_dir, device=args.device, force_numpy=args.numpy)
    max_len = min(int(args.max_length), int(cfg.get("max_position_embeddings", 8192)))

    ids_list: List[str] = []
    lengths: List[int] = []
    embs: List[np.ndarray] = []

    for hdr, seq in read_fasta(Path(args.fasta), max_records=args.max_records):
        tok = encode_dna(seq[:max_len])
        if tok.shape[0] == 0:
            continue
        hidden, _ = runner.forward_hidden_and_logits(tok)
        vec = hidden.mean(axis=0) if args.pool == "mean" else hidden[-1]
        ids_list.append(hdr)
        lengths.append(int(tok.shape[0]))
        embs.append(vec.astype(np.float32))

    if not embs:
        raise ValueError(f"No non-empty sequences found in {args.fasta}")

    mat = np.stack(embs, axis=0)
    out_p = Path(args.output).resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_p, embeddings=mat, ids=np.array(ids_list), lengths=np.array(lengths, dtype=np.int32))
    print(f"[embed] Saved {mat.shape[0]} embeddings (dim={mat.shape[1]}, pool={args.pool}) -> {out_p}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    model_dir = Path(args.model_dir).resolve()
    runner, cfg = load_runner(model_dir, device=args.device, force_numpy=args.numpy)
    max_ctx = int(cfg.get("max_position_embeddings", 8192))
    rng = np.random.default_rng(args.seed)

    toks = list(encode_dna(args.prompt.strip().upper()))
    if not toks:
        raise ValueError("--prompt must contain at least 1 nucleotide")

    for _ in range(args.max_new_tokens):
        ctx = np.array(toks[-max_ctx:], dtype=np.int64)
        _, logits = runner.forward_hidden_and_logits(ctx)
        next_logits = logits[-1].astype(np.float64)

        if args.restrict_acgt:
            acgt_l = next_logits[ACGT_TOKEN_IDS]
            if args.temperature <= 0.0:
                choice_idx = int(np.argmax(acgt_l))
            else:
                scaled = acgt_l / args.temperature
                scaled -= np.max(scaled)
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                choice_idx = int(rng.choice(len(ACGT_TOKEN_IDS), p=probs))
            next_tok = ACGT_TOKEN_IDS[choice_idx]
        else:
            if args.temperature <= 0.0:
                next_tok = int(np.argmax(next_logits))
            else:
                scaled = next_logits / args.temperature
                if args.top_k and 0 < args.top_k < scaled.shape[0]:
                    thresh = np.partition(scaled, -args.top_k)[-args.top_k]
                    scaled = np.where(scaled >= thresh, scaled, -1e9)
                scaled -= np.max(scaled)
                probs = np.exp(scaled)
                probs /= np.sum(probs)
                next_tok = int(rng.choice(scaled.shape[0], p=probs))
        if next_tok == 255:
            break
        toks.append(next_tok)

    generated = bytes(int(t) if 32 <= int(t) < 127 else ord("N") for t in toks).decode("ascii")
    print(generated)
    if args.output_fasta:
        out_f = Path(args.output_fasta)
        out_f.parent.mkdir(parents=True, exist_ok=True)
        out_f.write_text(f">mykra_generated len={len(generated)}\n{generated}\n", encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Mykra Biological & Biosafety Evaluation + Inference CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--model-dir", required=True, help="Exported HuggingFace LlamaForCausalLM BF16 directory")
        p.add_argument("--device", default="auto", help="PyTorch device: auto, cuda, or cpu")
        p.add_argument("--numpy", action="store_true", help="Force pure-NumPy CPU reference backend")

    p_ppl = sub.add_parser("perplexity", help="Clade-stratified loss, BPB, and perplexity evaluation")
    add_common(p_ppl)
    p_ppl.add_argument("--panel", action="append", required=True, help="CLADE=/path/to/seqs.fa (repeatable)")
    p_ppl.add_argument("--output-dir", required=True, help="Directory for CSV & JSON perplexity reports")
    p_ppl.add_argument("--max-length", type=int, default=8192, help="Max nucleotides scored per sequence")
    p_ppl.add_argument("--max-records", type=int, default=None, help="Optional cap on sequences per panel")
    p_ppl.set_defaults(func=cmd_perplexity)

    p_cds = sub.add_parser("zero-shot-cds", help="Zero-shot synonymous vs premature-stop mutation benchmark")
    add_common(p_cds)
    p_cds.add_argument("--cds-fasta", required=True, help="FASTA of prokaryotic coding sequences (Genetic Code 11)")
    p_cds.add_argument("--output-dir", required=True, help="Directory for cds_zero_shot.csv and .json")
    p_cds.add_argument("--max-length", type=int, default=4096, help="Max CDS length scored")
    p_cds.add_argument("--max-records", type=int, default=200, help="Max genes evaluated (default: 200)")
    p_cds.add_argument("--seed", type=int, default=42)
    p_cds.set_defaults(func=cmd_zero_shot_cds)

    p_emb = sub.add_parser("embed", help="Extract sequence embeddings (.npz) from FASTA")
    add_common(p_emb)
    p_emb.add_argument("--fasta", required=True, help="Input FASTA")
    p_emb.add_argument("--output", required=True, help="Output .npz path")
    p_emb.add_argument("--pool", choices=("mean", "last"), default="mean", help="Token pooling strategy")
    p_emb.add_argument("--max-length", type=int, default=8192)
    p_emb.add_argument("--max-records", type=int, default=None)
    p_emb.set_defaults(func=cmd_embed)

    p_gen = sub.add_parser("generate", help="Generate single-nucleotide DNA continuation from prompt")
    add_common(p_gen)
    p_gen.add_argument("--prompt", required=True, help="Seed DNA sequence (e.g. ATGAAAGCG...)")
    p_gen.add_argument("--max-new-tokens", type=int, default=128)
    p_gen.add_argument("--temperature", type=float, default=0.8, help="Sampling temperature (0 = greedy)")
    p_gen.add_argument("--top-k", type=int, default=4)
    p_gen.add_argument("--restrict-acgt", action="store_true", default=True, help="Sample strictly from A/C/G/T")
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--output-fasta", help="Optional path to save generated sequence as FASTA")
    p_gen.set_defaults(func=cmd_generate)

    return ap


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
