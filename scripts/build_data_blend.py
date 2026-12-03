#!/usr/bin/env python3
"""Meta-Evo Multi-Biome / Multi-Source Megatron Data Blend Builder.

Prevents clade or biome overrepresentation (e.g., redundant gut MAGs or E. coli isolates)
by combining multiple `*_megatron_data_paths.txt` shard manifests (or single `.bin`/`.idx`
prefixes) with explicit target sampling weights.

Within each source, individual shards stay weighted proportionally to their byte/token sizes,
while the sum of weights across shards in source `i` is normalized to match the user-specified
target blend fraction `w_i`.

Example:
  python3 scripts/build_data_blend.py \
    --source gtdb_reps=0.35:/p/scratch/.../gtdb_8k_megatron_data_paths.txt \
    --source marine_mags=0.25:/p/scratch/.../marine_8k_megatron_data_paths.txt \
    --source soil_mags=0.20:/p/scratch/.../soil_8k_megatron_data_paths.txt \
    --source gut_mags=0.10:/p/scratch/.../gut_8k_megatron_data_paths.txt \
    --source phages=0.10:/p/scratch/.../phages_8k_megatron_data_paths.txt \
    --output-prefix /p/scratch/.../blended_8k
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple


def parse_source_spec(spec: str) -> Tuple[str, float, Path]:
    """Parse `name=weight:/path/to/manifest_or_prefix`."""
    if "=" not in spec or ":" not in spec:
        raise ValueError(
            f"Invalid --source '{spec}': expected format NAME=WEIGHT:/path/to/data_paths_or_prefix"
        )
    lhs, rhs = spec.split(":", 1)
    name, w_str = lhs.split("=", 1)
    name = name.strip()
    weight = float(w_str.strip())
    if not name or weight <= 0.0:
        raise ValueError(f"Source '{spec}' must have non-empty name and weight > 0")
    return name, weight, Path(rhs.strip())


def load_shards_from_target(target: Path) -> List[Tuple[float, str, int]]:
    """Return list of `(raw_weight, shard_prefix, bin_bytes)` from a manifest file or single prefix."""
    prefixes: List[Tuple[float, str]] = []
    if target.is_file() and target.suffix in (".txt", ".manifest"):
        tokens = target.read_text(encoding="utf-8").split()
        if not tokens:
            raise ValueError(f"Empty data-path manifest: {target}")
        if len(tokens) == 1:
            prefixes.append((1.0, tokens[0]))
        elif len(tokens) % 2 == 0:
            for i in range(0, len(tokens), 2):
                prefixes.append((float(tokens[i]), tokens[i + 1]))
        else:
            raise ValueError(f"Manifest {target} has odd token count ({len(tokens)})")
    else:
        # Treat target as a shard prefix (strip .bin / .idx if user passed file directly)
        pref_str = str(target)
        for ext in (".bin", ".idx"):
            if pref_str.endswith(ext):
                pref_str = pref_str[: -len(ext)]
                break
        prefixes.append((1.0, pref_str))

    resolved: List[Tuple[float, str, int]] = []
    for raw_w, pref in prefixes:
        bin_p = Path(f"{pref}.bin")
        idx_p = Path(f"{pref}.idx")
        if not bin_p.is_file() or not idx_p.is_file():
            raise FileNotFoundError(f"Missing .bin or .idx for shard prefix: {pref}")
        sz = bin_p.stat().st_size
        if sz == 0:
            raise ValueError(f"Empty 0-byte .bin shard: {bin_p}")
        resolved.append((raw_w if raw_w > 0 else float(sz), str(Path(pref).resolve()), sz))
    return resolved


def main() -> int:
    ap = argparse.ArgumentParser(description="Build weighted multi-biome Megatron --data-path blend")
    ap.add_argument(
        "--source",
        action="append",
        required=True,
        help="Biome/source spec: NAME=WEIGHT:/path/to/megatron_data_paths.txt (repeatable)",
    )
    ap.add_argument(
        "--output-prefix",
        required=True,
        help="Writes <output-prefix>_megatron_data_paths.txt and <output-prefix>_blend_manifest.json",
    )
    args = ap.parse_args()

    parsed = [parse_source_spec(s) for s in args.source]
    total_target_w = sum(w for _, w, _ in parsed)

    blended_pairs: List[Tuple[float, str]] = []
    manifest_sources: List[Dict[str, object]] = []
    grand_tokens = 0

    for name, target_w, path in parsed:
        norm_source_w = target_w / total_target_w
        shards = load_shards_from_target(path)
        source_bytes = sum(sz for _, _, sz in shards)
        raw_sum = sum(rw for rw, _, _ in shards)
        grand_tokens += source_bytes

        shard_records = []
        for rw, pref, sz in shards:
            # Weight within source proportional to shard size (or manifest weight), scaled to norm_source_w
            within_frac = (sz / source_bytes) if source_bytes > 0 else (rw / raw_sum)
            final_w = norm_source_w * within_frac
            blended_pairs.append((final_w, pref))
            shard_records.append({
                "prefix": pref,
                "tokens_bytes": sz,
                "within_source_fraction": round(within_frac, 6),
                "global_blend_weight": round(final_w, 8),
            })

        # Effective epoch upsampling/downsampling relative to natural token share
        manifest_sources.append({
            "name": name,
            "input_target": str(path),
            "target_sampling_fraction": round(norm_source_w, 6),
            "num_shards": len(shards),
            "total_tokens_bp": source_bytes,
            "shards": shard_records,
        })

    for src in manifest_sources:
        nat_frac = float(int(src["total_tokens_bp"])) / grand_tokens if grand_tokens > 0 else 0.0
        src["natural_token_fraction"] = round(nat_frac, 6)
        src["effective_upsample_factor"] = round(
            float(src["target_sampling_fraction"]) / nat_frac, 3
        ) if nat_frac > 0 else 0.0

    out_pref = Path(args.output_prefix)
    out_pref.parent.mkdir(parents=True, exist_ok=True)
    paths_txt = Path(f"{out_pref}_megatron_data_paths.txt")
    manifest_json = Path(f"{out_pref}_blend_manifest.json")

    flat_tokens = " ".join(f"{w:.8f} {pref}" for w, pref in blended_pairs)
    paths_txt.write_text(flat_tokens + "\n", encoding="utf-8")

    summary = {
        "total_sources": len(manifest_sources),
        "total_shards": len(blended_pairs),
        "total_tokens_bp": grand_tokens,
        "total_tokens_gbp": round(grand_tokens / 1e9, 4),
        "megatron_data_paths_file": str(paths_txt.resolve()),
        "sources": manifest_sources,
    }
    manifest_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(
        f"[data-blend] Built {paths_txt} ({len(manifest_sources)} sources, "
        f"{len(blended_pairs)} shards, {grand_tokens / 1e9:.3f} Gbp)"
    )
    for src in manifest_sources:
        print(
            f"  * {src['name']:<16}: target={float(src['target_sampling_fraction'])*100:5.1f}% | "
            f"natural={float(src['natural_token_fraction'])*100:5.1f}% | "
            f"upsample={src['effective_upsample_factor']}x | shards={src['num_shards']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
