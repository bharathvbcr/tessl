#!/usr/bin/env bash
# Packaging and crates.io publish helper for the ojas Metal adapter crates
# hosted in tessl (`ojas-metal`, `ojas-cluster-metal`, `ojas-qwen35-metal`).
#
# Modes:
#   --list-only      Verify manifests and package file lists via `cargo package --list`
#                    for all three adapter crates (safe even before `ojas` removes its
#                    legacy path dependency on `tessl`).
#   --package-only   Verify manifests and package lists via `cargo package --list`
#                    and `cargo package --workspace --no-verify` for all three adapter crates.
#   --dry-run        Run `cargo publish --dry-run --no-verify` for all three crates.
#   --publish        Publish each adapter crate in order (requires `tessl` and
#                    `ojas-*` dependencies to be live on crates.io).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE=""
ALLOW_DIRTY=""
EXTRA_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --list-only|--package-only|--dry-run|--publish)
      MODE="$1"
      shift
      ;;
    --allow-dirty)
      ALLOW_DIRTY="--allow-dirty"
      shift
      ;;
    --)
      shift
      EXTRA_ARGS=("$@")
      break
      ;;
    *)
      echo "usage: $0 [--list-only | --package-only | --dry-run | --publish] [--allow-dirty] [-- <cargo args>]" >&2
      exit 2
      ;;
  esac
done

if [ -z "$MODE" ]; then
  echo "ERROR: specify one of --list-only, --package-only, --dry-run, or --publish" >&2
  exit 2
fi

ADAPTERS=(
  ojas-metal
  ojas-cluster-metal
  ojas-qwen35-metal
)

echo "==> tessl ojas-adapter crates helper (mode=${MODE}, crates=${#ADAPTERS[@]})"

case "$MODE" in
  --list-only)
    for crate in "${ADAPTERS[@]}"; do
      echo "--> [$crate] cargo package --list"
      cargo package --list -p "$crate" $ALLOW_DIRTY "${EXTRA_ARGS[@]}" >/dev/null
    done
    echo "==> all ${#ADAPTERS[@]} adapter crate package lists verified"
    ;;

  --package-only)
    for crate in "${ADAPTERS[@]}"; do
      echo "--> [$crate] cargo package --list"
      cargo package --list -p "$crate" $ALLOW_DIRTY "${EXTRA_ARGS[@]}" >/dev/null
    done
    echo "--> [workspace] cargo package --workspace --no-verify"
    cargo package --workspace --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    echo "==> all ${#ADAPTERS[@]} adapter crates packaged cleanly"
    ;;

  --dry-run)
    cargo publish --workspace --dry-run --no-verify $ALLOW_DIRTY "${EXTRA_ARGS[@]}"
    echo "==> dry-run completed for workspace + ${#ADAPTERS[@]} adapter crates"
    ;;

  --publish)
    for crate in "${ADAPTERS[@]}"; do
      ver="$(awk '/^\[package\]/{f=1;next} /^\[/{f=0} f && /^version =/{gsub(/"/, "", $3); print $3; exit}' "${crate}/Cargo.toml")"
      echo "--> [$crate] checking crates.io for ${crate}==${ver}"
      if cargo info "${crate}@${ver}" >/dev/null 2>&1; then
        echo "    already published at ${ver}; skipping"
        continue
      fi
      echo "--> [$crate] publishing ${crate} ${ver}"
      cargo publish -p "$crate" "${EXTRA_ARGS[@]}"
      echo "    waiting 25s for crates.io index propagation..."
      sleep 25
    done
    echo "==> published all ${#ADAPTERS[@]} adapter crates"
    ;;
esac
