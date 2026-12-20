#!/usr/bin/env bash
# Gated paired panel-walk A/B benchmark comparing `tile_walk` against explicit
# unswizzled baselines on 4096^3 and 4096x50304x768 shapes with repeated
# interleaved rounds, noise-floor refusal, bit-exact (`err == 0`) parity
# verification, and provenance-stamped JSON output.
#
# Quiet-host build and run:
#   TESSL_GEMM_TUNE=1 cargo build --release --bin bench_gemm_tnnt_tune
#   scripts/bench_panel_walk_paired.sh --out-dir bench/results/panel_walk_head
#
# Usage:
#   scripts/bench_panel_walk_paired.sh [OPTIONS]
#
# Options:
#   --out-dir DIR       Directory for raw log and provenance-stamped JSON
#                       (default: bench/results/panel_walk_head)
#   --rounds N          Even interleaved round count >= 4 (default: 8)
#   --iters N           Timed iterations per arm per round >= 3 (default: 5)
#   --warmup N          Warmup iterations per arm (default: 4)
#   --max-spread X      Hard ratio spread gate in [1.0, 1.25] (default: 1.10)
#   --cases CSV         Comma-separated BENCH_ONLY labels for bench_gemm_tnnt_tune
#                       (default: walk_nn_both,walk_nn_lmhead_50304,ntp_lmhead_50304,ntap_morton_sq64,tnap_morton_sq64,tnap_lmhead_dw)
#
# Exit status:
#   0  All shapes passed bit-exact parity (err == 0) and the spread gate;
#      panel_walk_paired.json is published atomically.
#   1  Runtime failure or non-bit-exact parity (err != 0).
#   2  Usage error or missing TESSL_GEMM_TUNE=1 release binary.
#   3  Noise-floor refusal (EXCEEDS 10% self-spread or ratio spread > --max-spread).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="bench/results/panel_walk_head"
ROUNDS=8
ITERS=5
WARMUP=4
MAX_SPREAD="1.10"
CASES="walk_nn_both,walk_nn_lmhead_50304,ntp_lmhead_50304,ntap_morton_sq64,tnap_morton_sq64,tnap_lmhead_dw"

while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --rounds) ROUNDS="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --warmup) WARMUP="$2"; shift 2 ;;
    --max-spread) MAX_SPREAD="$2"; shift 2 ;;
    --cases) CASES="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,28p' "$0"
      exit 0
      ;;
    *)
      echo "bench_panel_walk_paired.sh: unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

# Validate numeric options before launching anything.
if ! [[ "$ROUNDS" =~ ^[1-9][0-9]*$ ]] || [ "$ROUNDS" -lt 4 ] || [ $((ROUNDS % 2)) -ne 0 ]; then
  echo "bench_panel_walk_paired.sh: --rounds must be an even integer >= 4 (got '$ROUNDS')" >&2
  exit 2
fi
if ! [[ "$ITERS" =~ ^[1-9][0-9]*$ ]] || [ "$ITERS" -lt 3 ]; then
  echo "bench_panel_walk_paired.sh: --iters must be an integer >= 3 (got '$ITERS')" >&2
  exit 2
fi
if ! [[ "$WARMUP" =~ ^[0-9]+$ ]]; then
  echo "bench_panel_walk_paired.sh: --warmup must be a non-negative integer (got '$WARMUP')" >&2
  exit 2
fi
if ! python3 - "$MAX_SPREAD" <<'PY'
import math, sys
try:
    v = float(sys.argv[1])
except ValueError:
    sys.exit(1)
if not (math.isfinite(v) and 1.0 <= v <= 1.25):
    sys.exit(1)
PY
then
  echo "bench_panel_walk_paired.sh: --max-spread must be in [1.0, 1.25] (got '$MAX_SPREAD')" >&2
  exit 2
fi

BENCH_TUNE="${BENCH_TNNT_TUNE_BIN:-$ROOT/target/release/bench_gemm_tnnt_tune}"
if [ ! -x "$BENCH_TUNE" ]; then
  echo "bench_panel_walk_paired.sh: missing release binary $BENCH_TUNE" >&2
  echo "Build first with: TESSL_GEMM_TUNE=1 cargo build --release --bin bench_gemm_tnnt_tune" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"
RAW_LOG="$OUT_DIR/panel_walk_paired.raw.txt"
OUT_JSON="$OUT_DIR/panel_walk_paired.json"

echo "==> Running paired panel-walk A/B (${ROUNDS} interleaved rounds, max spread ${MAX_SPREAD}x)"
echo "    cases: ${CASES}"

# Run in a clean environment so inherited BENCH_*/TESSL_*/METAL_* knobs cannot leak.
RUN_RC=0
env -i \
  PATH="$PATH" \
  HOME="${HOME:-/tmp}" \
  BENCH_ONLY="$CASES" \
  BENCH_ROUNDS="$ROUNDS" \
  BENCH_ITERS="$ITERS" \
  BENCH_WARMUP="$WARMUP" \
  "$BENCH_TUNE" >"$RAW_LOG" 2>&1 || RUN_RC=$?

if [ "$RUN_RC" -eq 2 ]; then
  cat "$RAW_LOG" >&2
  exit 2
elif [ "$RUN_RC" -ne 0 ] && [ "$RUN_RC" -ne 3 ]; then
  cat "$RAW_LOG" >&2
  echo "bench_panel_walk_paired.sh: bench_gemm_tnnt_tune exited with status $RUN_RC" >&2
  exit 1
fi

# Parse raw output, enforce bit-exact parity (err == 0) and noise-floor bounds,
# and emit provenance-stamped JSON atomically only if every gate passes.
python3 - "$ROOT" "$BENCH_TUNE" "$RAW_LOG" "$OUT_JSON" "$ROUNDS" "$ITERS" "$WARMUP" "$MAX_SPREAD" "$CASES" "$RUN_RC" <<'PY'
import datetime
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
bench_bin = Path(sys.argv[2])
raw_log = Path(sys.argv[3])
out_json = Path(sys.argv[4])
rounds = int(sys.argv[5])
iters = int(sys.argv[6])
warmup = int(sys.argv[7])
max_spread = float(sys.argv[8])
cases_csv = sys.argv[9]
run_rc = int(sys.argv[10])

PROD_RE = re.compile(
    r"^(?P<label>\S+)\s+M=(?P<m>\d+)\s+N=(?P<n>\d+)\s+K=(?P<k>\d+)\s+"
    r"production\s+(?P<ms>[0-9.]+)\s+ms\s+(?P<gflops>[0-9.]+)\s+GFLOP/s\s+"
    r"\(self-spread\s+(?P<spread>[0-9.]+)%,\s+err\s+(?P<err>[^)]+)\)\s*$"
)
VAR_RE = re.compile(
    r"^\s+(?P<kernel>\S+)\s+(?P<ms>[0-9.]+)\s+(?P<gflops>[0-9.]+)\s+"
    r"(?P<ratio>[0-9.]+)[×x]\s+\[(?P<lo>[0-9.]+)[–-](?P<hi>[0-9.]+)\]\s+(?P<err>\S+)\s*$"
)

text = raw_log.read_text(encoding="utf-8")
shapes = []
current = None

for line in text.splitlines():
    m = PROD_RE.match(line)
    if m:
        current = {
            "label": m.group("label"),
            "m": int(m.group("m")),
            "n": int(m.group("n")),
            "k": int(m.group("k")),
            "production_ms": float(m.group("ms")),
            "production_gflops": float(m.group("gflops")),
            "self_spread_pct": float(m.group("spread")),
            "self_spread_exceeds_10pct": False,
            "production_err": float(m.group("err")),
            "variants": [],
        }
        shapes.append(current)
        continue
    if current is not None and "EXCEEDS 10%" in line:
        current["self_spread_exceeds_10pct"] = True
        continue
    vm = VAR_RE.match(line)
    if current is not None and vm:
        current["variants"].append(
            {
                "kernel": vm.group("kernel"),
                "ms": float(vm.group("ms")),
                "gflops": float(vm.group("gflops")),
                "ratio_median": float(vm.group("ratio")),
                "ratio_lo": float(vm.group("lo")),
                "ratio_hi": float(vm.group("hi")),
                "err": float(vm.group("err")),
            }
        )

if not shapes:
    print("bench_panel_walk_paired.sh: parsed 0 shapes from bench_gemm_tnnt_tune output", file=sys.stderr)
    sys.exit(1)

parity_failures = []
spread_failures = []

if run_rc == 3:
    spread_failures.append("bench_gemm_tnnt_tune exited 3 (baseline self-spread exceeded 10%)")

for s in shapes:
    if s["production_err"] != 0.0:
        parity_failures.append(f"{s['label']} production err={s['production_err']} != 0 (not bit-exact)")
    if s["self_spread_exceeds_10pct"] or s["self_spread_pct"] > 10.0:
        spread_failures.append(f"{s['label']} self-spread {s['self_spread_pct']:.1f}% exceeds 10%")
    if not s["variants"]:
        parity_failures.append(f"{s['label']} reported 0 comparison variants")
    for v in s["variants"]:
        if v["err"] != 0.0:
            parity_failures.append(f"{s['label']}/{v['kernel']} err={v['err']} != 0 (not bit-exact)")
        if v["ratio_lo"] <= 0.0 or v["ratio_hi"] <= 0.0:
            parity_failures.append(f"{s['label']}/{v['kernel']} non-positive ratio bounds")
        else:
            sp = v["ratio_hi"] / v["ratio_lo"]
            if sp > max_spread + 1e-9 or sp > 1.25 + 1e-9:
                spread_failures.append(
                    f"{s['label']}/{v['kernel']} ratio spread {sp:.4f}x exceeds {min(max_spread, 1.25):.2f}x"
                )

if parity_failures:
    print("bench_panel_walk_paired.sh: REFUSED (bit-exact parity failure):", file=sys.stderr)
    for msg in parity_failures:
        print(f"  - {msg}", file=sys.stderr)
    sys.exit(1)

if spread_failures:
    print("bench_panel_walk_paired.sh: REFUSED (noise-floor gate):", file=sys.stderr)
    for msg in spread_failures:
        print(f"  - {msg}", file=sys.stderr)
    sys.exit(3)

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

def git_cmd(*args: str) -> str:
    try:
        out = subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return ""

git_rev = git_cmd("rev-parse", "HEAD") or "unknown"
git_status = git_cmd("status", "--porcelain")

doc = {
    "schema_version": 1,
    "kind": "panel_walk_paired",
    "rounds": rounds,
    "iters": iters,
    "warmup": warmup,
    "cases": [c for c in cases_csv.split(",") if c],
    "max_ratio_spread": max_spread,
    "parity_bit_exact": True,
    "methodology": {
        "ratio_pairing": "same outer round",
        "execution_order": "interleaved arms reversed on odd rounds (bench_gemm_tnnt_tune)",
        "central_estimate": "median of per-round production/variant ratios",
        "drift_gate": "production self-spread <= 10% and per-variant ratio hi/lo <= max_ratio_spread (hard cap 1.25x)",
        "parity_gate": "bit-exact (err == 0) against host reference before timing",
    },
    "shapes": shapes,
    "provenance": {
        "git": {
            "available": git_rev != "unknown",
            "revision": git_rev,
            "dirty": bool(git_status),
        },
        "host": {
            "machine": platform.machine(),
            "system": platform.system().lower(),
            "release": platform.release(),
            "cpu_count": os.cpu_count() or 0,
        },
        "inputs": {
            "bench_gemm_tnnt_tune": {
                "path": str(bench_bin),
                "sha256": sha256_file(bench_bin),
            },
            "raw_log": {
                "path": str(raw_log),
                "sha256": sha256_file(raw_log),
            },
        },
        "finished_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    },
}

tmp = out_json.with_suffix(".json.tmp")
tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
os.replace(tmp, out_json)
print(f"All panel-walk gates passed. Provenance-stamped artifact written to {out_json}.")
PY
