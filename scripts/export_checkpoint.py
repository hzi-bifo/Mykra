#!/usr/bin/env python3
"""Export Megatron-Core (`torch_dist` or `.pt`) Checkpoints to HuggingFace `LlamaForCausalLM` (BF16 SafeTensors).

Strips ~34 GiB of FP32 Adam optimizer states from a ~40 GiB Megatron training checkpoint and
maps Mykra's GQA + SwiGLU + RMSNorm + RoPE weights 1-to-1 onto a ~6 GiB pure-BF16
`LlamaForCausalLM` directory (`config.json`, `model.safetensors`, `tokenizer_config.json`),
ready for single-GPU inference in `eval/eval_mykra.py`, HuggingFace `transformers`, or `vLLM`.

Usage:
  # 1. Export latest (or specific iter_XXXXXXX) Megatron checkpoint on JUWELS / local A100:
  python3 scripts/export_checkpoint.py \
    --checkpoint /p/scratch/.../ckpts/mykra_3b_8k \
    --output-dir /p/project/.../exported/mykra_3b_step50k \
    --model-size 3b --seq-length 8192 --rotary-base 10000

  # 2. Export an untrained random-init BF16 checkpoint (for pipeline/eval smoke testing):
  python3 scripts/export_checkpoint.py \
    --init-random --model-size tiny --output-dir ./exported_tiny_smoke
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


def _ensure_megatron_importable() -> None:
    """Make `megatron` importable for reading `torch_dist` checkpoints.

    The checkpoint's `.metadata` file is a pickle that references `megatron.core` classes, so unpickling it fails
    with `ModuleNotFoundError: No module named 'megatron'` unless Megatron-LM is on sys.path (e.g. when running
    `apptainer exec ... python3 scripts/export_checkpoint.py` as documented). Looks at $MEGATRON_DIR, then at
    `env/Megatron-LM` (where scripts/setup_conda_local.sh and train/build_container_juwels.sh "$PWD/env" put it).
    """
    try:
        import megatron  # noqa: F401
        return
    except ImportError:
        pass
    repo_dir = Path(__file__).resolve().parent.parent
    for cand in (os.environ.get("MEGATRON_DIR"), str(repo_dir / "env" / "Megatron-LM")):
        if cand and (Path(cand) / "megatron" / "core").is_dir():
            sys.path.insert(0, cand)
            return
    raise ModuleNotFoundError(
        "Reading a Megatron torch_dist checkpoint needs Megatron-LM importable: set MEGATRON_DIR=/path/to/Megatron-LM "
        "(inside a container, make sure that path is bound) or add it to PYTHONPATH."
    )


MODEL_PRESETS: Dict[str, Dict[str, int]] = {
    "3b": {
        "num_layers": 30,
        "hidden_size": 3072,
        "ffn_hidden_size": 8192,
        "num_attention_heads": 24,
        "num_query_groups": 8,
        "vocab_size": 512,  # NullTokenizer(256) padded to --make-vocab-size-divisible-by 128 -> 256 or 512
    },
    "1b": {
        "num_layers": 20,
        "hidden_size": 2048,
        "ffn_hidden_size": 5632,
        "num_attention_heads": 16,
        "num_query_groups": 8,
        "vocab_size": 512,
    },
    "350m": {
        "num_layers": 16,
        "hidden_size": 1280,
        "ffn_hidden_size": 3584,
        "num_attention_heads": 10,
        "num_query_groups": 5,
        "vocab_size": 512,
    },
    "125m": {
        "num_layers": 12,
        "hidden_size": 768,
        "ffn_hidden_size": 2048,
        "num_attention_heads": 12,
        "num_query_groups": 4,
        "vocab_size": 512,
    },
    "tiny": {
        "num_layers": 2,
        "hidden_size": 128,
        "ffn_hidden_size": 256,
        "num_attention_heads": 4,
        "num_query_groups": 2,
        "vocab_size": 256,
    },
}


def f32_to_bf16_uint16(arr: np.ndarray) -> np.ndarray:
    """Convert float32 NumPy array to IEEE-754 bfloat16 raw uint16 bits (round-to-nearest-even)."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = f32.view(np.uint32)
    # Round-to-nearest-even bias on bit 16, preserving NaNs
    isnan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounding_bias = np.uint32(0x00007FFF) + lsb
    rounded = np.where(isnan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    return (rounded >> np.uint32(16)).astype("<u2")


def bf16_uint16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert raw bfloat16 uint16 bits back to float32 NumPy array."""
    u32 = np.ascontiguousarray(u16, dtype="<u2").astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def save_bf16_safetensors(tensors_bf16_u16: Dict[str, Tuple[Tuple[int, ...], np.ndarray]], out_path: Path) -> int:
    """Write a spec-compliant SafeTensors file (`dtype='BF16'`) without external dependencies."""
    header: Dict[str, Any] = {"__metadata__": {"format": "pt"}}
    offset = 0
    ordered_keys = sorted(tensors_bf16_u16.keys())
    raw_buffers = []

    for k in ordered_keys:
        shape, u16 = tensors_bf16_u16[k]
        buf = np.ascontiguousarray(u16, dtype="<u2").tobytes()
        nbytes = len(buf)
        header[k] = {
            "dtype": "BF16",
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        raw_buffers.append(buf)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad JSON header to 8-byte alignment per SafeTensors convention
    pad = (8 - (len(header_bytes) % 8)) % 8
    if pad:
        header_bytes += b" " * pad

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in raw_buffers:
            f.write(b)
    return out_path.stat().st_size


def load_safetensors_as_f32(path: Path) -> Dict[str, np.ndarray]:
    """Read a BF16/F32/F16 SafeTensors file into float32 NumPy arrays (zero-dependency)."""
    with path.open("rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        mm = np.memmap(path, dtype=np.uint8, mode="r", offset=data_start)

    out: Dict[str, np.ndarray] = {}
    for k, meta in header.items():
        if k == "__metadata__":
            continue
        dtype = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        raw = mm[start:end]
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
            out[k] = bf16_uint16_to_f32(u16)
        elif dtype == "F32":
            out[k] = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif dtype == "F16":
            out[k] = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        else:
            raise ValueError(f"Unsupported SafeTensors dtype '{dtype}' for tensor '{k}'")
    return out


def resolve_checkpoint_iter_dir(ckpt_path: Path) -> Path:
    """Resolve either an `iter_XXXXXXX` folder or a parent `CHECKPOINT_DIR`."""
    if (ckpt_path / "latest_checkpointed_iteration.txt").is_file():
        raw = (ckpt_path / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8").strip()
        if raw == "release":
            cand = ckpt_path / "release"
        elif raw.isdigit():
            cand = ckpt_path / f"iter_{int(raw):07d}"
        else:
            raise ValueError(f"Unexpected latest_checkpointed_iteration.txt value: '{raw}'")
        if not cand.is_dir():
            raise FileNotFoundError(f"Checkpoint iteration folder does not exist: {cand}")
        return cand
    return ckpt_path


def load_megatron_state_dict_to_numpy(ckpt_path: Path) -> Dict[str, np.ndarray]:
    """Load Megatron `torch_dist`, legacy `.pt`, or `.npz` checkpoint into CPU float32/bf16 arrays."""
    if ckpt_path.is_file() and ckpt_path.suffix == ".npz":
        data = np.load(ckpt_path)
        return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    if ckpt_path.is_dir():
        resolved_dir = resolve_checkpoint_iter_dir(ckpt_path)
        if (resolved_dir / "model_weights.npz").is_file():
            data = np.load(resolved_dir / "model_weights.npz")
            return {k: np.asarray(data[k], dtype=np.float32) for k in data.files}

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required to read `.distcp` / `.pt` Megatron checkpoints "
            "(run inside your NGC container or A100 Python environment)."
        ) from exc

    def tensor_to_f32_np(t: Any) -> np.ndarray:
        return t.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()

    if ckpt_path.is_file() and ckpt_path.suffix in (".pt", ".pth"):
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model_sd = raw.get("model", raw)
        return {k: tensor_to_f32_np(v) for k, v in model_sd.items() if hasattr(v, "shape")}

    iter_dir = resolve_checkpoint_iter_dir(ckpt_path)

    # Case 1: Legacy Megatron single-rank `mp_rank_00/model_optim_rng.pt`
    legacy_pt = iter_dir / "mp_rank_00" / "model_optim_rng.pt"
    if legacy_pt.is_file():
        raw = torch.load(legacy_pt, map_location="cpu", weights_only=False)
        model_sd = raw.get("model", raw)
        return {k: tensor_to_f32_np(v) for k, v in model_sd.items() if hasattr(v, "shape")}

    # Case 2: Modern Megatron-Core sharded `torch_dist` directory (.metadata + *.distcp)
    _ensure_megatron_importable()
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    reader = dcp.FileSystemReader(str(iter_dir))
    meta = reader.read_metadata()
    state_dict_template: Dict[str, Any] = {}
    for k, item_meta in meta.state_dict_metadata.items():
        # Skip FP32 optimizer states (`optimizer.*`) and RNG states — keep only model weights!
        if k.startswith("optimizer.") or "rng_state" in k or "_extra_state" in k:
            continue
        if isinstance(item_meta, TensorStorageMetadata):
            state_dict_template[k] = torch.empty(item_meta.size, dtype=item_meta.properties.dtype, device="cpu")

    if not state_dict_template:
        raise RuntimeError(f"No model weight tensors found in torch_dist metadata at {iter_dir}")

    # Load without initializing a distributed process group. Older PyTorch 2.x needs `no_dist=True`; newer releases
    # (e.g. 2.7 in NGC 25.02) removed that argument and load non-distributed automatically when no process group is
    # initialized, so `no_dist` raises "load() got an unexpected keyword argument 'no_dist'" there.
    load_fn = getattr(dcp, "load", None) or dcp.load_state_dict
    try:
        load_fn(state_dict_template, storage_reader=reader, no_dist=True)
    except TypeError as exc:
        if "no_dist" not in str(exc):
            raise
        load_fn(state_dict_template, storage_reader=reader)

    out: Dict[str, np.ndarray] = {}
    for k, v in state_dict_template.items():
        clean_k = k[len("model.") :] if k.startswith("model.") else k
        clean_k = clean_k[len("module.") :] if clean_k.startswith("module.") else clean_k
        out[clean_k] = tensor_to_f32_np(v)
    return out


def unstack_megatron_layers_if_needed(sd: Dict[str, np.ndarray], num_layers: int) -> Dict[str, np.ndarray]:
    """Unstack MCore sharded_state_dict tensors where layer index is stacked on dim 0."""
    out: Dict[str, np.ndarray] = {}
    for k, arr in sd.items():
        if k.startswith("decoder.layers.") and not k.split(".")[2].isdigit():
            # e.g. `decoder.layers.self_attention.linear_qkv.weight` of shape `[num_layers, ...]`
            if arr.shape[0] != num_layers:
                raise ValueError(
                    f"Stacked layer tensor '{k}' has dim0={arr.shape[0]}, expected num_layers={num_layers}"
                )
            suffix = k[len("decoder.layers.") :]
            for l_idx in range(num_layers):
                out[f"decoder.layers.{l_idx}.{suffix}"] = arr[l_idx]
        else:
            out[k] = arr
    return out


def pick_key(sd: Dict[str, np.ndarray], candidates: list[str]) -> np.ndarray:
    for c in candidates:
        if c in sd:
            return sd[c]
    raise KeyError(f"Missing required Megatron weight key; tried {candidates}")


def convert_megatron_to_llama_state_dict(
    megatron_sd: Dict[str, np.ndarray],
    cfg: Dict[str, int],
) -> Tuple[Dict[str, Tuple[Tuple[int, ...], np.ndarray]], int]:
    """Convert Megatron-Core GPT weights (GQA + SwiGLU + RMSNorm) to LlamaForCausalLM BF16 weights."""
    num_layers = cfg["num_layers"]
    hidden_size = cfg["hidden_size"]
    ffn_hidden_size = cfg["ffn_hidden_size"]
    num_heads = cfg["num_attention_heads"]
    num_kv_heads = cfg["num_query_groups"]
    head_dim = hidden_size // num_heads
    q_per_kv = num_heads // num_kv_heads

    sd = unstack_megatron_layers_if_needed(megatron_sd, num_layers)
    hf: Dict[str, Tuple[Tuple[int, ...], np.ndarray]] = {}

    embed_w = pick_key(sd, ["embedding.word_embeddings.weight", "language_model.embedding.word_embeddings.weight"])
    actual_vocab_size = int(embed_w.shape[0])
    assert embed_w.shape == (actual_vocab_size, hidden_size), f"Unexpected embed shape: {embed_w.shape}"
    hf["model.embed_tokens.weight"] = (embed_w.shape, f32_to_bf16_uint16(embed_w))

    lm_head_w = pick_key(sd, ["output_layer.weight", "language_model.output_layer.weight"])
    assert lm_head_w.shape == (actual_vocab_size, hidden_size), f"Unexpected output_layer shape: {lm_head_w.shape}"
    hf["lm_head.weight"] = (lm_head_w.shape, f32_to_bf16_uint16(lm_head_w))

    final_norm_w = pick_key(
        sd,
        ["decoder.final_layernorm.weight", "language_model.encoder.final_norm.weight"],
    )
    assert final_norm_w.shape == (hidden_size,)
    hf["model.norm.weight"] = (final_norm_w.shape, f32_to_bf16_uint16(final_norm_w))

    expected_qkv_rows = num_kv_heads * (q_per_kv + 2) * head_dim
    for l_idx in range(num_layers):
        p_mcore = f"decoder.layers.{l_idx}"
        p_hf = f"model.layers.{l_idx}"

        in_norm = pick_key(
            sd,
            [
                f"{p_mcore}.self_attention.linear_qkv.layer_norm_weight",
                f"{p_mcore}.input_layernorm.weight",
            ],
        )
        hf[f"{p_hf}.input_layernorm.weight"] = (in_norm.shape, f32_to_bf16_uint16(in_norm))

        # Unpack Megatron-Core GQA interleaved QKV: [G, (q_per_kv + 2) * D, H_in]
        qkv = pick_key(sd, [f"{p_mcore}.self_attention.linear_qkv.weight"])
        if qkv.shape != (expected_qkv_rows, hidden_size):
            raise ValueError(
                f"Layer {l_idx} linear_qkv.weight shape {qkv.shape} != expected {(expected_qkv_rows, hidden_size)}"
            )
        qkv_grouped = qkv.reshape(num_kv_heads, (q_per_kv + 2) * head_dim, hidden_size)
        q_end = q_per_kv * head_dim
        k_end = (q_per_kv + 1) * head_dim
        q_w = qkv_grouped[:, :q_end, :].reshape(num_heads * head_dim, hidden_size)
        k_w = qkv_grouped[:, q_end:k_end, :].reshape(num_kv_heads * head_dim, hidden_size)
        v_w = qkv_grouped[:, k_end:, :].reshape(num_kv_heads * head_dim, hidden_size)

        hf[f"{p_hf}.self_attn.q_proj.weight"] = (q_w.shape, f32_to_bf16_uint16(q_w))
        hf[f"{p_hf}.self_attn.k_proj.weight"] = (k_w.shape, f32_to_bf16_uint16(k_w))
        hf[f"{p_hf}.self_attn.v_proj.weight"] = (v_w.shape, f32_to_bf16_uint16(v_w))

        o_w = pick_key(sd, [f"{p_mcore}.self_attention.linear_proj.weight"])
        assert o_w.shape == (hidden_size, hidden_size)
        hf[f"{p_hf}.self_attn.o_proj.weight"] = (o_w.shape, f32_to_bf16_uint16(o_w))

        post_norm = pick_key(
            sd,
            [
                f"{p_mcore}.mlp.linear_fc1.layer_norm_weight",
                f"{p_mcore}.pre_mlp_layernorm.weight",
            ],
        )
        hf[f"{p_hf}.post_attention_layernorm.weight"] = (post_norm.shape, f32_to_bf16_uint16(post_norm))

        # Unpack SwiGLU `linear_fc1`: [2 * ffn_hidden_size, hidden_size] -> (gate_proj, up_proj)
        fc1 = pick_key(sd, [f"{p_mcore}.mlp.linear_fc1.weight"])
        if fc1.shape != (2 * ffn_hidden_size, hidden_size):
            raise ValueError(
                f"Layer {l_idx} mlp.linear_fc1.weight shape {fc1.shape} != {(2 * ffn_hidden_size, hidden_size)}"
            )
        gate_w = fc1[:ffn_hidden_size, :]
        up_w = fc1[ffn_hidden_size:, :]
        hf[f"{p_hf}.mlp.gate_proj.weight"] = (gate_w.shape, f32_to_bf16_uint16(gate_w))
        hf[f"{p_hf}.mlp.up_proj.weight"] = (up_w.shape, f32_to_bf16_uint16(up_w))

        down_w = pick_key(sd, [f"{p_mcore}.mlp.linear_fc2.weight"])
        assert down_w.shape == (hidden_size, ffn_hidden_size)
        hf[f"{p_hf}.mlp.down_proj.weight"] = (down_w.shape, f32_to_bf16_uint16(down_w))

    return hf, actual_vocab_size


def build_random_megatron_state_dict(cfg: Dict[str, int], seed: int = 42) -> Dict[str, np.ndarray]:
    """Generate a synthetic Megatron-Core state dict for smoke testing export & evaluation."""
    rng = np.random.default_rng(seed)
    h = cfg["hidden_size"]
    ffn = cfg["ffn_hidden_size"]
    heads = cfg["num_attention_heads"]
    kv = cfg["num_query_groups"]
    v = cfg["vocab_size"]
    head_dim = h // heads
    qkv_rows = kv * ((heads // kv) + 2) * head_dim
    std = 0.02

    sd: Dict[str, np.ndarray] = {
        "embedding.word_embeddings.weight": rng.normal(0.0, std, size=(v, h)).astype(np.float32),
        "output_layer.weight": rng.normal(0.0, std, size=(v, h)).astype(np.float32),
        "decoder.final_layernorm.weight": np.ones((h,), dtype=np.float32),
    }
    for l_idx in range(cfg["num_layers"]):
        p = f"decoder.layers.{l_idx}"
        sd[f"{p}.self_attention.linear_qkv.layer_norm_weight"] = np.ones((h,), dtype=np.float32)
        sd[f"{p}.self_attention.linear_qkv.weight"] = rng.normal(0.0, std, size=(qkv_rows, h)).astype(np.float32)
        sd[f"{p}.self_attention.linear_proj.weight"] = rng.normal(
            0.0, std / math.sqrt(2 * cfg["num_layers"]), size=(h, h)
        ).astype(np.float32)
        sd[f"{p}.mlp.linear_fc1.layer_norm_weight"] = np.ones((h,), dtype=np.float32)
        sd[f"{p}.mlp.linear_fc1.weight"] = rng.normal(0.0, std, size=(2 * ffn, h)).astype(np.float32)
        sd[f"{p}.mlp.linear_fc2.weight"] = rng.normal(
            0.0, std / math.sqrt(2 * cfg["num_layers"]), size=(h, ffn)
        ).astype(np.float32)
    return sd


def write_hf_directory(
    hf_tensors: Dict[str, Tuple[Tuple[int, ...], np.ndarray]],
    cfg: Dict[str, int],
    vocab_size: int,
    seq_length: int,
    rotary_base: float,
    output_dir: Path,
    source_desc: str,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    st_path = output_dir / "model.safetensors"
    st_bytes = save_bf16_safetensors(hf_tensors, st_path)
    total_params = sum(int(np.prod(shape)) for shape, _ in hf_tensors.values())

    llama_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": vocab_size,
        "hidden_size": cfg["hidden_size"],
        "intermediate_size": cfg["ffn_hidden_size"],
        "num_hidden_layers": cfg["num_layers"],
        "num_attention_heads": cfg["num_attention_heads"],
        "num_key_value_heads": cfg["num_query_groups"],
        "hidden_act": "silu",
        "max_position_embeddings": seq_length,
        "initializer_range": 0.02,
        "rms_norm_eps": 1e-5,
        "rope_theta": float(rotary_base),
        "tie_word_embeddings": False,
        "attention_bias": False,
        "mlp_bias": False,
        "bos_token_id": 255,
        "eos_token_id": 255,
        "pad_token_id": 0,
        "torch_dtype": "bfloat16",
        "mykra_vocab": "ascii_uint8_eod255",
    }
    (output_dir / "config.json").write_text(json.dumps(llama_cfg, indent=2) + "\n", encoding="utf-8")

    tok_cfg = {
        "tokenizer_type": "mykra_ascii_uint8",
        "vocab_size": vocab_size,
        "eod_token_id": 255,
        "token_map": {"A": 65, "C": 67, "G": 71, "T": 84, "N": 78, "<EOD>": 255},
    }
    (output_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    export_meta = {
        "exported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": source_desc,
        "total_parameters": total_params,
        "safetensors_bytes": st_bytes,
        "safetensors_gib": round(st_bytes / (1024 ** 3), 4),
        "config": llama_cfg,
    }
    (output_dir / "export_metadata.json").write_text(json.dumps(export_meta, indent=2) + "\n", encoding="utf-8")
    return export_meta


def main() -> int:
    ap = argparse.ArgumentParser(description="Export Megatron-Core checkpoint to HuggingFace LlamaForCausalLM BF16")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--checkpoint", help="Megatron CHECKPOINT_DIR, iter_XXXXXXX dir, or .pt/.npz file")
    grp.add_argument("--init-random", action="store_true", help="Export random-initialized weights for smoke testing")
    ap.add_argument("--output-dir", required=True, help="Output directory for config.json + model.safetensors")
    ap.add_argument("--model-size", default="3b", choices=sorted(MODEL_PRESETS.keys()), help="Architecture preset")
    ap.add_argument("--seq-length", type=int, default=8192, help="Max context length (8192, 65536, or 131072)")
    ap.add_argument("--rotary-base", type=float, default=10000.0, help="RoPE theta (10000, 1e6, or 1e7)")
    ap.add_argument("--seed", type=int, default=42, help="RNG seed when --init-random is used")
    args = ap.parse_args()

    cfg = dict(MODEL_PRESETS[args.model_size])
    if args.init_random:
        meg_sd = build_random_megatron_state_dict(cfg, seed=args.seed)
        src_desc = f"random_init:{args.model_size}:seed={args.seed}"
    else:
        ckpt_p = Path(args.checkpoint).resolve()
        meg_sd = load_megatron_state_dict_to_numpy(ckpt_p)
        src_desc = str(ckpt_p)

    hf_tensors, actual_vocab = convert_megatron_to_llama_state_dict(meg_sd, cfg)
    meta = write_hf_directory(
        hf_tensors=hf_tensors,
        cfg=cfg,
        vocab_size=actual_vocab,
        seq_length=args.seq_length,
        rotary_base=args.rotary_base,
        output_dir=Path(args.output_dir).resolve(),
        source_desc=src_desc,
    )
    print(
        f"[export] Wrote LlamaForCausalLM BF16 checkpoint -> {args.output_dir} "
        f"({meta['total_parameters']:,} params, {meta['safetensors_bytes'] / (1024**2):.2f} MiB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
