#!/usr/bin/env bash
# Check (or rewrite) ojas-metal/kernels/generated_math.metal against the
# ojas-kernelgen of the ojas revision this workspace builds against.
#
# The Metal kernels ojas-kernelgen emits live here, in tessl, because ojas no
# longer builds a Metal backend (ojas #362). The generator stays in ojas, so
# this script asks Cargo which ojas source the workspace resolved (the pinned
# git revision, or a local patch such as .cargo/config.toml's sibling
# override) and runs that checkout's ojas-kernelgen with `--msl-out` pointed at
# this file. tessl takes no Cargo dependency on ojas-kernelgen for it.
#
# Usage: scripts/check_generated_metal.sh [--check | --write]
#   --check (default)  fail if the file differs from the generator's output;
#                      ojas-kernelgen also checks its own generated WGSL and
#                      host files in that checkout.
#   --write            regenerate the file.
#
# Needs cargo and jq. CARGO_TARGET_DIR, if set, is where the generator builds;
# otherwise it builds under this workspace's target/ directory so the ojas
# source in Cargo's git cache is never written to.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
OUT="$ROOT/ojas-metal/kernels/generated_math.metal"

mode="--check"
case "${1:-}" in
  "" | --check) mode="--check" ;;
  --write) mode="--write" ;;
  -h | --help)
    sed -n '2,20p' "$0"
    exit 0
    ;;
  *)
    echo "error: unknown argument '$1' (want --check or --write)" >&2
    exit 2
    ;;
esac

command -v jq >/dev/null 2>&1 || {
  echo "error: jq is required to read cargo metadata" >&2
  exit 2
}

# ojas-core's manifest sits at <ojas checkout>/ojas-core/Cargo.toml.
core_manifest="$(
  cargo metadata --format-version 1 --manifest-path "$ROOT/Cargo.toml" \
    | jq -r '[.packages[] | select(.name == "ojas-core") | .manifest_path] | unique | .[]'
)"
count="$(printf '%s\n' "$core_manifest" | grep -c . || true)"
if [ "$count" != "1" ]; then
  echo "error: expected exactly one resolved ojas-core, found $count:" >&2
  printf '%s\n' "$core_manifest" >&2
  exit 1
fi
OJAS="$(dirname "$(dirname "$core_manifest")")"
GEN="$OJAS/ojas-kernelgen/Cargo.toml"
if [ ! -f "$GEN" ]; then
  echo "error: the resolved ojas checkout $OJAS has no ojas-kernelgen" >&2
  exit 1
fi

export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$ROOT/target/ojas-kernelgen}"
if [ "$mode" = "--write" ]; then
  # `--write` also rewrites ojas-kernelgen's own outputs inside the ojas
  # checkout (often Cargo's git cache). Check those first, so that rewrite is
  # byte-identical and only this repository's file can change.
  echo "ojas-kernelgen from $OJAS (--check of its own outputs)"
  cargo run --quiet --locked --manifest-path "$GEN" -- --check
fi
echo "ojas-kernelgen from $OJAS ($mode --msl-out $OUT)"
cargo run --quiet --locked --manifest-path "$GEN" -- "$mode" --msl-out "$OUT"
