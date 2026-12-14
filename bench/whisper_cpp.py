#!/usr/bin/env python3
"""Paired comparator lane for `whisper.cpp` (`whisper-cli`) on macOS.

Runs deterministic greedy decoding (`-bo 1 -bs 1 -tp 0.0 -nt -mc 0`) against a
GGML model converted from the exact same HuggingFace Whisper checkpoint and the
same 30 s speech audio clip as `bench_whisper`.

Prints a single-line JSON array on stdout for `bench_paired --format workloads`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import whisper_common as wc  # noqa: E402


def parse_args(argv: list[str] | None = None):
    ap = wc.build_common_parser("whisper.cpp paired comparator lane")
    ap.add_argument(
        "--whisper-cpp-bin",
        default=os.environ.get("WHISPER_CPP_BIN", "whisper-cli"),
        help="Path to whisper.cpp CLI binary (default: WHISPER_CPP_BIN or whisper-cli)",
    )
    ap.add_argument("--threads", type=int, default=0, help="Thread count (-t); 0 uses binary default")
    args = ap.parse_args(argv)
    wc.validate_common_args(args)
    if args.threads < 0:
        raise SystemExit("--threads must be >= 0")
    return args


def _validate_cli_arg(flag: str, value: str, *, allow_leading_dash: bool = False) -> str:
    if not value or "\x00" in value:
        raise SystemExit(f"{flag}: must be a non-empty string without NUL bytes")
    if not allow_leading_dash and value.startswith("-"):
        raise SystemExit(f"{flag}: must not start with '-' (got {value!r})")
    return value


def build_cli_cmd(args) -> list[str]:
    model_arg = _validate_cli_arg("--model", args.model)
    audio_arg = _validate_cli_arg("--audio", args.audio)
    lang_arg = _validate_cli_arg("--language", args.language)
    cmd = [
        args.whisper_cpp_bin,
        "-m",
        model_arg,
        "-f",
        audio_arg,
        "-l",
        lang_arg,
        "-bo",
        "1",
        "-bs",
        "1",
        "-tp",
        "0.0",
        "-nt",
        "-mc",
        "0",
        "--no-prints",
    ]
    if args.threads > 0:
        cmd.extend(["-t", str(args.threads)])
    return cmd


def _resolve_executable(bin_name: str) -> str | None:
    if not bin_name or "\x00" in bin_name:
        return None
    resolved = shutil.which(bin_name)
    if resolved is None:
        return None
    real_path = os.path.realpath(resolved)
    if not os.path.isfile(real_path) or not os.access(real_path, os.X_OK):
        return None
    return real_path


def probe_version(bin_path: str) -> str:
    try:
        proc = subprocess.run(
            ["whisper-cli", "--version"],
            executable=bin_path,
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = (proc.stdout or proc.stderr).strip().splitlines()
        return out[0] if out else "whisper.cpp-unknown"
    except (OSError, subprocess.SubprocessError):
        return "whisper.cpp-unknown"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    resolved_bin = _resolve_executable(args.whisper_cpp_bin)
    if resolved_bin is None:
        print(
            f"whisper_cpp: binary {args.whisper_cpp_bin!r} not found (set --whisper-cpp-bin or WHISPER_CPP_BIN)",
            file=sys.stderr,
        )
        return 1
    args.whisper_cpp_bin = resolved_bin

    version = probe_version(resolved_bin)
    cmd = build_cli_cmd(args)
    cli_args = cmd[1:]

    def run_once() -> str:
        proc = subprocess.run(
            ["whisper-cli", *cli_args],
            executable=resolved_bin,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"whisper.cpp exited {proc.returncode}: {proc.stderr.strip()}")
        return " ".join(line.strip() for line in proc.stdout.splitlines() if line.strip()).strip()

    try:
        transcript = run_once()
    except RuntimeError as exc:
        print(f"whisper_cpp: {exc}", file=sys.stderr)
        return 1

    ref_text = wc.load_reference_text(args)
    try:
        wer = wc.gate_wer(ref_text, transcript, args.max_wer)
    except ValueError as exc:
        print(f"whisper_cpp: parity/WER gate failed: {exc}", file=sys.stderr)
        return 1

    for _ in range(args.warmup):
        run_once()

    samples_ms: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        run_once()
        samples_ms.append((time.perf_counter() - t0) * 1e3)

    try:
        stats = wc.summarize_samples(samples_ms, max_spread=args.max_spread, label="whisper.cpp")
    except wc.SpreadGateError as exc:
        print(f"whisper_cpp: drift gate failed: {exc}", file=sys.stderr)
        return 3

    row = wc.make_workload_row(
        workload=args.workload,
        backend="whisper.cpp",
        model=os.path.basename(args.model.rstrip("/")) or args.model,
        runtime_version=version,
        stats=stats,
        tokens_generated=len(wc.normalize_words(transcript)),
        transcript=transcript,
        wer=wer,
        parity_passed=(wer is not None),
        iters=args.iters,
        warmup=args.warmup,
    )
    print(
        f"whisper_cpp: {version} median={stats['ms_median']:.2f}ms "
        f"spread={stats['spread']:.3f}x rtfx={stats['rtfx']:.1f}x wer={wer}",
        file=sys.stderr,
    )
    wc.emit_workloads_json([row])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
