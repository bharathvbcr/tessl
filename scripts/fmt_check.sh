#!/usr/bin/env bash
# rustfmt check over tessl's own packages only.
#
# `cargo fmt --all` walks local path dependencies as well (including sibling
# `../ojas` crates when patched locally), so we explicitly name this
# repository's workspace members instead of using `--all`.
#
# `numcheck` and `ojas-test-support` are excluded from `[workspace]` in
# `Cargo.toml`, so `cargo fmt -p ...` cannot select them; each gets its own
# invocation by manifest path.
#
# Invoke: ./scripts/fmt_check.sh [--fix]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ "${1:-}" = "--fix" ]; then
  cargo fmt -p tessl
  cargo fmt --manifest-path numcheck/Cargo.toml
else
  cargo fmt -p tessl --check
  cargo fmt --manifest-path numcheck/Cargo.toml --check
fi
