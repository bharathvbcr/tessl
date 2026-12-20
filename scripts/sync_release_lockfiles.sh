#!/usr/bin/env bash
# Synchronize the root crate's version in Cargo.lock and go/engine/Cargo.lock.
# Portable: uses rustc + sed only (no Python) so GitHub runners and local
# checkouts use the same implementation as scripts/check_release_ready.sh.
#
# Usage:
#   ./scripts/sync_release_lockfiles.sh [VERSION]
#
# When VERSION is omitted, the version is read from root Cargo.toml.
set -euo pipefail

if [[ "$#" -gt 1 ]]; then
  echo "usage: $0 [VERSION]" >&2
  exit 1
fi

tmp_base="${TMPDIR:-/tmp}"
case "$tmp_base" in
  -*)
    echo "error: TMPDIR '$tmp_base' starts with '-'; use an absolute path or ./-name" >&2
    exit 1
    ;;
  /*) ;;
  *) tmp_base="$PWD/$tmp_base" ;;
esac

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

crate="$(sed -n 's/^name = "\(.*\)"/\1/p' Cargo.toml | head -1)"
version="${1:-$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)}"
if [[ -z "$crate" || -z "$version" ]]; then
  echo "error: could not parse name/version from Cargo.toml" >&2
  exit 1
fi

RUN_DIR=""
cleanup() {
  local rc=$?
  trap '' INT TERM HUP QUIT PIPE
  set +e
  if [[ -n "$RUN_DIR" && -d "$RUN_DIR" && ! -L "$RUN_DIR" ]]; then
    rm -rf -- "$RUN_DIR"
  fi
  exit "$rc"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 129' HUP
trap 'exit 143' TERM
trap 'exit 131' QUIT
trap 'exit 141' PIPE

RUN_DIR="$(mktemp -d "$tmp_base/${crate}-sync-lock.XXXXXX")" || {
  echo "error: could not create a temp dir under $tmp_base" >&2
  exit 1
}

rustc --edition 2021 -O -o "$RUN_DIR/release_check" src/bin/release_check.rs

for lockfile in Cargo.lock go/engine/Cargo.lock; do
  "$RUN_DIR/release_check" sync-lock "$lockfile" "$crate" "$version"
done
