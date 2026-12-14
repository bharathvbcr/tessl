#!/usr/bin/env bash
# Paired Whisper benchmark driver across tessl::whisper, ctranslate2 (CPU int8),
# mlx-whisper, and whisper.cpp on an identical HuggingFace checkpoint and 30 s
# speech clip, enforcing parity/WER gates and a 1.25x max/min ratio spread gate
# via `bench_paired --format workloads --max-spread 1.25 --evidence`.
#
# Usage:
#   WHISPER_HF_MODEL=/path/to/whisper-large-v3-turbo \
#   WHISPER_CT2_MODEL=/path/to/ct2-whisper-large-v3-turbo \
#   WHISPER_GGML_MODEL=/path/to/ggml-large-v3-turbo.bin \
#   WHISPER_AUDIO=/path/to/speech_30s.wav \
#   WHISPER_OUT=/tmp/whisper_paired.json \
#   ./bench/whisper_paired.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
TESSL_PRECISION="${TESSL_PRECISION:-f16}"
LANGUAGE="${LANGUAGE:-en}"
MAX_TOKENS="${MAX_TOKENS:-224}"
ROUNDS="${ROUNDS:-6}"
BENCH_WARMUP="${BENCH_WARMUP:-2}"
BENCH_ITERS="${BENCH_ITERS:-5}"
MAX_SPREAD="${MAX_SPREAD:-1.25}"
MAX_WER="${MAX_WER:-0.05}"
WORKLOAD="${WORKLOAD:-whisper-30s}"
PARITY_DIR="${PARITY_DIR:-$(mktemp -d /tmp/tessl-whisper-parity.XXXXXX)}"

: "${WHISPER_HF_MODEL:?set WHISPER_HF_MODEL to a local HuggingFace Whisper snapshot directory}"
: "${WHISPER_AUDIO:?set WHISPER_AUDIO to a local 30 s speech audio file}"
: "${WHISPER_OUT:?set WHISPER_OUT to the output JSON evidence path}"

BENCH_WHISPER="${BENCH_WHISPER:-$ROOT/target/release/bench_whisper}"
BENCH_PAIRED="${BENCH_PAIRED:-$ROOT/target/release/bench_paired}"

if [[ ! -x "$BENCH_WHISPER" || ! -x "$BENCH_PAIRED" ]]; then
  echo "whisper_paired.sh: building release bench_whisper and bench_paired..." >&2
  cargo build --release --manifest-path "$ROOT/Cargo.toml" --bin bench_whisper --bin bench_paired
fi

# Step 1: Generate f32 reference encoder hidden states, step-0 decoder logits, and transcript.
echo "whisper_paired.sh: running reference parity oracle into $PARITY_DIR" >&2
"$PYTHON" "$ROOT/bench/whisper_ref_parity.py" \
  --model "$WHISPER_HF_MODEL" \
  --audio "$WHISPER_AUDIO" \
  --language "$LANGUAGE" \
  --max-tokens "$MAX_TOKENS" \
  --out-dir "$PARITY_DIR"

# Step 2: Assemble paired lanes (tessl + all configured external baselines).
LANES=(
  "tessl=$BENCH_WHISPER --model \"$WHISPER_HF_MODEL\" --audio \"$WHISPER_AUDIO\" --precision $TESSL_PRECISION --language $LANGUAGE --max-tokens $MAX_TOKENS --warmup $BENCH_WARMUP --iters $BENCH_ITERS --workload $WORKLOAD --check-parity \"$PARITY_DIR\" --max-wer $MAX_WER --max-spread $MAX_SPREAD"
)

if [[ -n "${WHISPER_CT2_MODEL:-}" ]]; then
  LANES+=(
    "ctranslate2=$PYTHON \"$ROOT/bench/whisper_ctranslate2.py\" --model \"$WHISPER_CT2_MODEL\" --audio \"$WHISPER_AUDIO\" --device cpu --compute-type int8 --language $LANGUAGE --max-tokens $MAX_TOKENS --warmup $BENCH_WARMUP --iters $BENCH_ITERS --workload $WORKLOAD --check-parity \"$PARITY_DIR\" --max-wer $MAX_WER --max-spread $MAX_SPREAD"
  )
fi

if [[ "${ENABLE_MLX:-1}" == "1" ]]; then
  MLX_MODEL="${WHISPER_MLX_MODEL:-$WHISPER_HF_MODEL}"
  LANES+=(
    "mlx-whisper=$PYTHON \"$ROOT/bench/whisper_mlx.py\" --model \"$MLX_MODEL\" --audio \"$WHISPER_AUDIO\" --dtype $TESSL_PRECISION --language $LANGUAGE --max-tokens $MAX_TOKENS --warmup $BENCH_WARMUP --iters $BENCH_ITERS --workload $WORKLOAD --check-parity \"$PARITY_DIR\" --max-wer $MAX_WER --max-spread $MAX_SPREAD"
  )
fi

if [[ -n "${WHISPER_GGML_MODEL:-}" ]]; then
  LANES+=(
    "whisper-cpp=$PYTHON \"$ROOT/bench/whisper_cpp.py\" --model \"$WHISPER_GGML_MODEL\" --audio \"$WHISPER_AUDIO\" --language $LANGUAGE --max-tokens $MAX_TOKENS --warmup $BENCH_WARMUP --iters $BENCH_ITERS --workload $WORKLOAD --check-parity \"$PARITY_DIR\" --max-wer $MAX_WER --max-spread $MAX_SPREAD"
  )
fi

if [[ ${#LANES[@]} -lt 2 ]]; then
  echo "whisper_paired.sh: need at least one comparator baseline (set WHISPER_CT2_MODEL, ENABLE_MLX=1, or WHISPER_GGML_MODEL)" >&2
  exit 2
fi

# Step 3: Interleaved paired run with 1.25x max/min ratio spread gate.
exec "$BENCH_PAIRED" \
  --format workloads \
  --rounds "$ROUNDS" \
  --max-spread "$MAX_SPREAD" \
  --clean-env \
  --evidence \
  --out "$WHISPER_OUT" \
  "${LANES[@]}"
