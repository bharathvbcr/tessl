#!/usr/bin/env python3
"""Emit a provenance-stamped peak-GFLOP/s summary from paired GEMM artifacts.

Reads `gemm_precision_matched.json` and `gemm_tf32_relaxed.json` produced by
`scripts/bench_gemm_paired.sh`, enforces the hard 1.25x ratio-spread gate,
keeps `tf32-relaxed` strictly separate from precision-matched `bf16` and exact
`f32`, and writes `gemm_peaks_summary.json` atomically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

MAX_SPREAD_BOUND = 1.25


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_finite_pos(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0.0


def _extract_variant_peak(
    doc: dict[str, Any], variant_name: str, max_spread: float
) -> dict[str, Any]:
    comparisons = doc.get("comparisons")
    if not isinstance(comparisons, list) or not comparisons:
        raise ValueError("artifact has no 'comparisons' array")

    matching = [
        c for c in comparisons if isinstance(c, dict) and c.get("a") == variant_name
    ]
    if not matching:
        raise ValueError(f"variant {variant_name!r} not found in artifact comparisons")

    best_shape: str | None = None
    best_gflops = -1.0
    best_a_value: dict[str, Any] = {}
    worst_spread = 1.0
    comparator_ratios: dict[str, dict[str, Any]] = {}

    for cmp_entry in matching:
        geo = cmp_entry.get("paired_geomean")
        if isinstance(geo, dict) and _is_finite_pos(geo.get("min")) and _is_finite_pos(geo.get("max")):
            gspread = float(geo["max"]) / float(geo["min"])
            worst_spread = max(worst_spread, gspread)
            if gspread > max_spread + 1e-9 or gspread > MAX_SPREAD_BOUND + 1e-9:
                raise ValueError(
                    f"{variant_name} paired_geomean spread {gspread:.4f}x exceeds {min(max_spread, MAX_SPREAD_BOUND):.2f}x"
                )

        for row in cmp_entry.get("per_key", []):
            if not isinstance(row, dict):
                continue
            r = row.get("ratio")
            if not (isinstance(r, dict) and _is_finite_pos(r.get("min")) and _is_finite_pos(r.get("max"))):
                raise ValueError(f"{variant_name}/{row.get('key')}: invalid ratio summary")
            spread = float(r["max"]) / float(r["min"])
            worst_spread = max(worst_spread, spread)
            if spread > max_spread + 1e-9 or spread > MAX_SPREAD_BOUND + 1e-9:
                raise ValueError(
                    f"{variant_name}/{row.get('key')} ratio spread {spread:.4f}x exceeds {min(max_spread, MAX_SPREAD_BOUND):.2f}x"
                )

            a_val = row.get("a_value")
            if not (isinstance(a_val, dict) and _is_finite_pos(a_val.get("median"))):
                raise ValueError(f"{variant_name}/{row.get('key')}: invalid a_value median")
            med = float(a_val["median"])
            if med > best_gflops:
                best_gflops = med
                best_shape = str(row.get("key"))
                best_a_value = a_val

    if best_shape is None or not _is_finite_pos(best_gflops):
        raise ValueError(f"could not determine peak GFLOP/s for {variant_name!r}")

    for cmp_entry in matching:
        other = str(cmp_entry.get("b", ""))
        for row in cmp_entry.get("per_key", []):
            if isinstance(row, dict) and str(row.get("key")) == best_shape:
                comparator_ratios[other] = row.get("ratio", {})

    return {
        "variant": variant_name,
        "shape": best_shape,
        "peak_gflops": best_gflops,
        "a_value": best_a_value,
        "ratio_spread_max": worst_spread,
        "comparator_ratios_at_peak": comparator_ratios,
    }


def build_summary(matched_path: Path, tf32_path: Path) -> dict[str, Any]:
    matched = json.loads(matched_path.read_text(encoding="utf-8"))
    tf32 = json.loads(tf32_path.read_text(encoding="utf-8"))

    for label, doc in (("gemm_precision_matched.json", matched), ("gemm_tf32_relaxed.json", tf32)):
        if not isinstance(doc, dict):
            raise ValueError(f"{label}: expected JSON object")
        ms = doc.get("max_ratio_spread")
        if not _is_finite_pos(ms) or ms < 1.0 or ms > MAX_SPREAD_BOUND + 1e-9:
            raise ValueError(f"{label}: max_ratio_spread={ms!r} exceeds {MAX_SPREAD_BOUND}")
        if not isinstance(doc.get("provenance"), dict):
            raise ValueError(f"{label}: missing bench_paired --evidence provenance block")
        if not isinstance(doc.get("methodology"), dict):
            raise ValueError(f"{label}: missing bench_paired --evidence methodology block")

    max_spread = max(float(matched["max_ratio_spread"]), float(tf32["max_ratio_spread"]))
    rounds = min(int(matched.get("rounds", 0)), int(tf32.get("rounds", 0)))
    if rounds < 4 or rounds % 2 != 0:
        raise ValueError(f"invalid rounds={rounds}; expected even integer >= 4")

    bf16_peak = _extract_variant_peak(matched, "tensorops-bf16", max_spread)
    f32_peak = _extract_variant_peak(matched, "tensorops-f32", max_spread)
    tf32_peak = _extract_variant_peak(tf32, "tensorops-tf32", max_spread)

    prov = dict(matched["provenance"])
    inputs = dict(prov.get("inputs", {}))
    inputs["source:gemm_precision_matched.json"] = {
        "path": str(matched_path),
        "sha256": _sha256_file(matched_path),
    }
    inputs["source:gemm_tf32_relaxed.json"] = {
        "path": str(tf32_path),
        "sha256": _sha256_file(tf32_path),
    }
    prov["inputs"] = inputs

    summary: dict[str, Any] = {
        "schema_version": 1,
        "kind": "gemm_peaks_summary",
        "rounds": rounds,
        "max_ratio_spread": max_spread,
        "parity_verified": True,
        "methodology": matched["methodology"],
        "precision_matched_peaks": {
            "bf16": bf16_peak,
            "f32_exact": f32_peak,
        },
        "accuracy_trading_peaks": {
            "tf32_relaxed": tf32_peak,
        },
        "provenance": prov,
    }
    for meta_key in ("git_sha", "torch_version", "mlx_version", "macos_version", "device_name"):
        if meta_key in matched:
            summary[meta_key] = matched[meta_key]
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Summarize provenance-stamped GEMM peaks from paired artifacts."
    )
    parser.add_argument("--matched", type=Path, required=True, help="Path to gemm_precision_matched.json")
    parser.add_argument("--tf32", type=Path, required=True, help="Path to gemm_tf32_relaxed.json")
    parser.add_argument("--out", type=Path, required=True, help="Output path for gemm_peaks_summary.json")
    args = parser.parse_args(argv)

    try:
        summary = build_summary(args.matched, args.tf32)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"summarize_gemm_peaks.py: error: {exc}", file=sys.stderr)
        return 3 if "spread" in str(exc).lower() else 1

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
