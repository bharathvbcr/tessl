#!/usr/bin/env python3
"""Shared contract for Whisper paired comparator lanes (`bench_paired --format workloads`).

Provides:
- Common CLI arguments (`--model`, `--audio`, `--language`, `--max-tokens`,
  `--warmup`, `--iters`, `--workload`, `--reference-text`, `--reference-file`,
  `--max-wer`, `--check-parity`, `--dump-parity`, `--max-spread`).
- Text normalization and standard Levenshtein Word Error Rate (WER).
- Pure-stdlib `.npy` float32 reader/writer (uses `numpy` when installed, falls
  back to stdlib `struct` so host tests work without numpy).
- Encoder hidden-state and decoder step-0 logit parity checks (fail-closed on
  non-finite values, shape mismatch, relative error breach, or argmax flip).
- Spread gate (`max_ms / min_ms <= max_spread`, exiting 3 on breach to match
  `bench_paired`).
- Single-line JSON array emission for `bench_paired --format workloads`.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import re
import resource
import statistics
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

MAX_ALLOWED_SPREAD = 1.25
CHUNK_SECONDS = 30.0


def git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def peak_footprint_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports bytes; Linux reports KiB.
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def normalize_words(text: str) -> list[str]:
    cleaned = re.sub(r"[^0-9a-zA-Z']+", " ", text.lower())
    return [w for w in cleaned.split() if w]


def word_error_rate(reference: str, hypothesis: str) -> float:
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    m, n = len(ref), len(hyp)
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        r_word = ref[i - 1]
        for j in range(1, n + 1):
            cost = 0 if r_word == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n] / float(m)


def write_npy_f32(path: str | os.PathLike[str], shape: Sequence[int], values: Sequence[float]) -> None:
    expected = 1
    for d in shape:
        if d <= 0:
            raise ValueError(f"invalid npy shape {tuple(shape)}")
        expected *= d
    if len(values) != expected:
        raise ValueError(f"npy value count {len(values)} != shape product {expected}")
    for i, v in enumerate(values):
        if not math.isfinite(v):
            raise ValueError(f"refusing to write non-finite float {v} at index {i}")
    shape_tuple = f"({shape[0]},)" if len(shape) == 1 else "(" + ", ".join(str(d) for d in shape) + ")"
    header_dict = f"{{'descr': '<f4', 'fortran_order': False, 'shape': {shape_tuple}, }}"
    header_bytes = header_dict.encode("latin1")
    preamble = 10  # 6-byte magic + 2-byte version + 2-byte header len
    pad = (16 - ((preamble + len(header_bytes) + 1) % 16)) % 16
    header = header_bytes + (b" " * pad) + b"\n"
    if len(header) > 0xFFFF:
        raise ValueError("npy header exceeds v1.0 limit")
    payload = struct.pack(f"<{expected}f", *(float(v) for v in values))
    with open(path, "wb") as f:
        f.write(b"\x93NUMPY\x01\x00")
        f.write(struct.pack("<H", len(header)))
        f.write(header)
        f.write(payload)


def read_npy_f32(path: str | os.PathLike[str]) -> tuple[tuple[int, ...], list[float]]:
    with open(path, "rb") as f:
        magic = f.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError(f"{path}: not a valid .npy file")
        ver = f.read(2)
        if ver == b"\x01\x00":
            (hdr_len,) = struct.unpack("<H", f.read(2))
        elif ver == b"\x02\x00":
            (hdr_len,) = struct.unpack("<I", f.read(4))
        else:
            raise ValueError(f"{path}: unsupported .npy version {ver!r}")
        hdr = ast.literal_eval(f.read(hdr_len).decode("latin1").strip())
        if hdr.get("descr") != "<f4" or hdr.get("fortran_order") is not False:
            raise ValueError(f"{path}: expected C-contiguous <f4 npy, got {hdr}")
        shape = tuple(int(d) for d in hdr["shape"])
        count = 1
        for d in shape:
            count *= d
        raw = f.read(count * 4)
        if len(raw) != count * 4:
            raise ValueError(f"{path}: truncated npy payload")
        vals = list(struct.unpack(f"<{count}f", raw))
        return shape, vals


def argmax_f32(values: Sequence[float]) -> int:
    if not values:
        raise ValueError("cannot take argmax of empty logits")
    best_i = 0
    best_v = -math.inf
    for i, v in enumerate(values):
        if not math.isfinite(v):
            raise ValueError(f"non-finite logit {v} at index {i}")
        if v > best_v:
            best_v = v
            best_i = i
    return best_i


def check_tensor_parity(
    label: str,
    reference: Sequence[float],
    actual: Sequence[float],
    max_rel_err: float,
    require_argmax: bool = False,
) -> dict[str, float]:
    if not reference or len(reference) != len(actual):
        raise ValueError(f"{label}: length mismatch (ref={len(reference)}, actual={len(actual)})")
    max_abs = 0.0
    ref_scale = 0.0
    for i, (r, a) in enumerate(zip(reference, actual)):
        if not (math.isfinite(r) and math.isfinite(a)):
            raise ValueError(f"{label}: non-finite value at index {i} (ref={r}, actual={a})")
        ref_scale = max(ref_scale, abs(r))
        max_abs = max(max_abs, abs(r - a))
    rel = max_abs / ref_scale if ref_scale > 0.0 else max_abs
    if rel > max_rel_err:
        raise ValueError(
            f"{label}: max relative error {rel:.4e} (max_abs={max_abs:.4e}, scale={ref_scale:.4e}) "
            f"exceeds bound {max_rel_err:.4e}"
        )
    if require_argmax:
        r_top = argmax_f32(reference)
        a_top = argmax_f32(actual)
        if r_top != a_top:
            raise ValueError(f"{label}: top-1 argmax mismatch (ref={r_top}, actual={a_top})")
    return {"max_abs_err": max_abs, "max_rel_err": rel}


def verify_parity_dir(
    ref_dir: str | os.PathLike[str],
    encoder_hidden: Sequence[float] | None,
    decoder_logits_step0: Sequence[float] | None,
    transcript: str,
    max_rel_err: float,
    max_wer: float,
    require_argmax: bool = True,
) -> dict[str, Any]:
    ref_path = Path(ref_dir)
    report: dict[str, Any] = {"parity_passed": True}
    if encoder_hidden is not None:
        _, ref_enc = read_npy_f32(ref_path / "ref_encoder_hidden.npy")
        report["encoder"] = check_tensor_parity(
            "encoder_hidden", ref_enc, encoder_hidden, max_rel_err=max_rel_err, require_argmax=False
        )
    if decoder_logits_step0 is not None:
        _, ref_log = read_npy_f32(ref_path / "ref_decoder_logits_step0.npy")
        report["decoder_logits_step0"] = check_tensor_parity(
            "decoder_logits_step0",
            ref_log,
            decoder_logits_step0,
            max_rel_err=max_rel_err,
            require_argmax=require_argmax,
        )
    meta_path = ref_path / "ref_parity.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ref_text = meta.get("transcript")
        if isinstance(ref_text, str):
            wer = word_error_rate(ref_text, transcript)
            if wer > max_wer:
                raise ValueError(
                    f"WER {wer:.4f} exceeds limit {max_wer:.4f} (ref={ref_text!r}, got={transcript!r})"
                )
            report["wer"] = wer
    return report


def summarize_samples(samples_ms: Sequence[float], max_spread: float | None = None, label: str = "chunk_30s") -> dict[str, float]:
    if not samples_ms:
        raise ValueError(f"{label}: no timing samples")
    for s in samples_ms:
        if not math.isfinite(s) or s <= 0.0:
            raise ValueError(f"{label}: expected positive finite sample, got {s}")
    ordered = sorted(samples_ms)
    ms_min = ordered[0]
    ms_max = ordered[-1]
    ms_med = statistics.median(ordered)
    spread = ms_max / ms_min
    if max_spread is not None:
        if not math.isfinite(max_spread) or not (1.0 <= max_spread <= MAX_ALLOWED_SPREAD):
            raise ValueError(f"--max-spread must be in [1.0, {MAX_ALLOWED_SPREAD}], got {max_spread}")
        if spread > max_spread:
            raise SpreadGateError(
                f"{label}: spread {spread:.3f}x ({ms_min:.2f}..{ms_max:.2f} ms) exceeds limit {max_spread:.3f}x"
            )
    return {
        "ms_min": round(ms_min, 4),
        "ms_median": round(ms_med, 4),
        "ms_max": round(ms_max, 4),
        "spread": round(spread, 4),
        "rtfx": round((CHUNK_SECONDS * 1000.0) / ms_med, 2),
    }


class SpreadGateError(RuntimeError):
    """Raised when a timing series exceeds the configured max/min spread gate (exit code 3)."""


def build_common_parser(description: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--model", required=True, help="Model checkpoint path or HuggingFace ID")
    ap.add_argument("--audio", required=True, help="Input 30 s speech audio file")
    ap.add_argument("--language", default="en", help="Language code (default: en)")
    ap.add_argument(
        "--max-tokens",
        type=int,
        default=int(os.environ.get("BENCH_DECODE_STEPS", "224")),
        help="Greedy decode token cap (default: 224)",
    )
    ap.add_argument(
        "--warmup",
        type=int,
        default=int(os.environ.get("BENCH_WARMUP", "2")),
        help="Warmup iterations (default: 2)",
    )
    ap.add_argument(
        "--iters",
        type=int,
        default=int(os.environ.get("BENCH_ITERS", "5")),
        help="Timed iterations (default: 5)",
    )
    ap.add_argument("--workload", default="whisper-30s", help="Workload key for bench_paired")
    ap.add_argument("--reference-text", default=None, help="Reference transcript for WER gate")
    ap.add_argument("--reference-file", default=None, help="Path to UTF-8 reference transcript file")
    ap.add_argument("--check-parity", default=None, help="Reference parity directory (ref_parity.json + .npy)")
    ap.add_argument("--max-wer", type=float, default=0.05, help="Maximum allowed WER in [0, 1] (default: 0.05)")
    ap.add_argument(
        "--max-spread",
        type=float,
        default=None,
        help="Optional per-process max/min spread limit in [1.0, 1.25] (exits 3 on breach)",
    )
    return ap


def validate_common_args(args: argparse.Namespace) -> None:
    if args.max_tokens < 1:
        raise SystemExit("--max-tokens must be >= 1")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")
    if args.iters < 1:
        raise SystemExit("--iters must be >= 1")
    if args.reference_text is not None and args.reference_file is not None:
        raise SystemExit("specify at most one of --reference-text or --reference-file")
    if not (0.0 <= args.max_wer <= 1.0):
        raise SystemExit("--max-wer must be in [0.0, 1.0]")
    if args.max_spread is not None and not (1.0 <= args.max_spread <= MAX_ALLOWED_SPREAD):
        raise SystemExit(f"--max-spread must be in [1.0, {MAX_ALLOWED_SPREAD}]")


def load_reference_text(args: argparse.Namespace) -> str | None:
    if args.reference_text is not None:
        return args.reference_text
    if args.reference_file is not None:
        return Path(args.reference_file).read_text(encoding="utf-8").strip()
    if args.check_parity is not None:
        meta_path = Path(args.check_parity) / "ref_parity.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(meta.get("transcript"), str):
                return meta["transcript"]
    return None


def gate_wer(reference_text: str | None, transcript: str, max_wer: float) -> float | None:
    if reference_text is None:
        return None
    wer = word_error_rate(reference_text, transcript)
    if wer > max_wer:
        raise ValueError(
            f"WER {wer:.4f} exceeds --max-wer {max_wer:.4f} (ref={reference_text!r}, got={transcript!r})"
        )
    return round(wer, 6)


def make_workload_row(
    *,
    workload: str,
    backend: str,
    model: str,
    runtime_version: str,
    stats: dict[str, float],
    tokens_generated: int,
    transcript: str,
    wer: float | None,
    parity_passed: bool | None,
    iters: int,
    warmup: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "workload": workload,
        "backend": backend,
        "model": model,
        "runtime_version": runtime_version,
        "git_sha": git_sha(),
        "ms_min": stats["ms_min"],
        "ms_median": stats["ms_median"],
        "ms_max": stats["ms_max"],
        "spread": stats["spread"],
        "rtfx": stats["rtfx"],
        "tokens_generated": int(tokens_generated),
        "transcript": transcript,
        "wer": wer,
        "parity_passed": parity_passed,
        "iters": int(iters),
        "warmup": int(warmup),
        "peak_footprint_mib": round(peak_footprint_mib(), 1),
    }
    if extra:
        row.update(extra)
    return row


def emit_workloads_json(rows: Sequence[dict[str, Any]]) -> None:
    # Single-line JSON array on stdout as required by `bench_paired --format workloads`.
    print(json.dumps(list(rows), allow_nan=False, separators=(",", ":")))
