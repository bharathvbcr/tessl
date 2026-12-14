#!/usr/bin/env python3
"""Paired comparator lane for `mlx-whisper` on Apple Silicon GPU.

Runs deterministic greedy decoding (`temperature=0.0`, `without_timestamps=True`,
`condition_on_previous_text=False`) on the same HuggingFace Whisper checkpoint
and 30 s speech clip as `bench_whisper`.

Prints a single-line JSON array on stdout for `bench_paired --format workloads`.
"""
from __future__ import annotations

import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import whisper_common as wc  # noqa: E402


def parse_args(argv: list[str] | None = None):
    ap = wc.build_common_parser("mlx-whisper paired comparator lane")
    ap.add_argument(
        "--dtype",
        default="f16",
        choices=["f16", "bf16", "f32"],
        help="Compute dtype for mlx-whisper (default: f16)",
    )
    args = ap.parse_args(argv)
    wc.validate_common_args(args)
    return args


def runtime_version_string() -> str:
    import mlx
    import mlx_whisper

    mlx_ver = getattr(mlx, "__version__", "unknown")
    mw_ver = getattr(mlx_whisper, "__version__", "unknown")
    return f"mlx=={mlx_ver},mlx-whisper=={mw_ver}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        import mlx.core as mx
        import mlx_whisper
    except ImportError as exc:
        print(
            f"whisper_mlx: missing dependency ({exc}); install mlx and mlx-whisper on Apple Silicon",
            file=sys.stderr,
        )
        return 1

    version = runtime_version_string()
    fp16 = args.dtype in ("f16", "bf16")

    def run_once() -> tuple[str, int]:
        out = mlx_whisper.transcribe(
            args.audio,
            path_or_hf_repo=args.model,
            language=args.language,
            task="transcribe",
            temperature=0.0,
            without_timestamps=True,
            condition_on_previous_text=False,
            fp16=fp16,
        )
        mx.synchronize()
        text = str(out.get("text", "")).strip()
        toks = sum(len(seg.get("tokens", [])) for seg in out.get("segments", []))
        return text, toks

    # Pre-timing accuracy / WER gate (fail closed before emitting timing).
    transcript, tokens_generated = run_once()
    ref_text = wc.load_reference_text(args)
    try:
        wer = wc.gate_wer(ref_text, transcript, args.max_wer)
    except ValueError as exc:
        print(f"whisper_mlx: parity/WER gate failed: {exc}", file=sys.stderr)
        return 1

    for _ in range(args.warmup):
        run_once()

    samples_ms: list[float] = []
    for _ in range(args.iters):
        mx.synchronize()
        t0 = time.perf_counter()
        run_once()
        mx.synchronize()
        samples_ms.append((time.perf_counter() - t0) * 1e3)

    try:
        stats = wc.summarize_samples(samples_ms, max_spread=args.max_spread, label="mlx-whisper")
    except wc.SpreadGateError as exc:
        print(f"whisper_mlx: drift gate failed: {exc}", file=sys.stderr)
        return 3

    row = wc.make_workload_row(
        workload=args.workload,
        backend=f"mlx-whisper-{args.dtype}",
        model=os.path.basename(args.model.rstrip("/")) or args.model,
        runtime_version=version,
        stats=stats,
        tokens_generated=tokens_generated,
        transcript=transcript,
        wer=wer,
        parity_passed=(wer is not None),
        iters=args.iters,
        warmup=args.warmup,
        extra={"dtype": args.dtype},
    )
    print(
        f"whisper_mlx: {version} median={stats['ms_median']:.2f}ms "
        f"spread={stats['spread']:.3f}x rtfx={stats['rtfx']:.1f}x wer={wer}",
        file=sys.stderr,
    )
    wc.emit_workloads_json([row])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
