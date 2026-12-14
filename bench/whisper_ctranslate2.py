#!/usr/bin/env python3
"""Paired comparator lane for CPU-only `ctranslate2` (`faster-whisper`) on macOS.

Runs greedy decoding (`beam_size=1`, `temperature=0.0`, `without_timestamps=True`,
`condition_on_previous_text=False`) with `--device cpu --compute-type int8` on the
same HuggingFace Whisper checkpoint (converted to CT2 format) and 30 s speech clip
as `bench_whisper`.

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
    ap = wc.build_common_parser("ctranslate2 / faster-whisper paired comparator lane")
    ap.add_argument("--device", default="cpu", choices=["cpu", "auto"], help="ctranslate2 device (default: cpu)")
    ap.add_argument(
        "--compute-type",
        default="int8",
        choices=["int8", "float32", "float16", "int8_float32"],
        help="ctranslate2 compute_type (default: int8)",
    )
    ap.add_argument("--cpu-threads", type=int, default=0, help="ctranslate2 CPU threads (0 = library default)")
    args = ap.parse_args(argv)
    wc.validate_common_args(args)
    if args.cpu_threads < 0:
        raise SystemExit("--cpu-threads must be >= 0")
    return args


def runtime_version_string() -> str:
    import ctranslate2
    import faster_whisper

    return f"ctranslate2=={ctranslate2.__version__},faster-whisper=={faster_whisper.__version__}"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        print(
            f"whisper_ctranslate2: missing dependency ({exc}); install ctranslate2 and faster-whisper",
            file=sys.stderr,
        )
        return 1

    version = runtime_version_string()
    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
    )

    def run_once() -> tuple[str, int]:
        segments, _info = model.transcribe(
            args.audio,
            language=args.language,
            task="transcribe",
            beam_size=1,
            best_of=1,
            temperature=0.0,
            without_timestamps=True,
            condition_on_previous_text=False,
            vad_filter=False,
            max_new_tokens=args.max_tokens,
        )
        texts: list[str] = []
        tok_count = 0
        for seg in segments:
            texts.append(seg.text.strip())
            tok_count += len(getattr(seg, "tokens", []))
        return " ".join(t for t in texts if t).strip(), tok_count

    # Pre-timing accuracy / WER gate (fail closed before emitting timing).
    transcript, tokens_generated = run_once()
    ref_text = wc.load_reference_text(args)
    try:
        wer = wc.gate_wer(ref_text, transcript, args.max_wer)
    except ValueError as exc:
        print(f"whisper_ctranslate2: parity/WER gate failed: {exc}", file=sys.stderr)
        return 1

    for _ in range(args.warmup):
        run_once()

    samples_ms: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        run_once()
        samples_ms.append((time.perf_counter() - t0) * 1e3)

    try:
        stats = wc.summarize_samples(samples_ms, max_spread=args.max_spread, label="ctranslate2")
    except wc.SpreadGateError as exc:
        print(f"whisper_ctranslate2: drift gate failed: {exc}", file=sys.stderr)
        return 3

    row = wc.make_workload_row(
        workload=args.workload,
        backend=f"ctranslate2-{args.device}-{args.compute_type}",
        model=os.path.basename(args.model.rstrip("/")) or args.model,
        runtime_version=version,
        stats=stats,
        tokens_generated=tokens_generated,
        transcript=transcript,
        wer=wer,
        parity_passed=(wer is not None),
        iters=args.iters,
        warmup=args.warmup,
        extra={"device": args.device, "compute_type": args.compute_type},
    )
    print(
        f"whisper_ctranslate2: {version} median={stats['ms_median']:.2f}ms "
        f"spread={stats['spread']:.3f}x rtfx={stats['rtfx']:.1f}x wer={wer}",
        file=sys.stderr,
    )
    wc.emit_workloads_json([row])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
