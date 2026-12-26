#!/usr/bin/env bash
# Bootstrap a local tessl + sibling ojas workspace.
#
# Creates `.cargo/config.local.toml` from `.cargo/config.local.toml.example`
# (never overwriting an existing user-customized file unless `--force` is
# passed), validates that the sibling `../ojas` checkout exists, and runs
# `./scripts/check_siblings.sh`.
#
# Usage:
#   ./scripts/bootstrap_workspace.sh [--force] [--network]
#
# Options:
#   --force    Overwrite an existing `.cargo/config.local.toml` from the example template.
#   --network  Pass `--network` to `./scripts/check_siblings.sh` (for cold Cargo caches).
#   -h, --help Show this help message.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

FORCE=0
CHECK_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --force)
      FORCE=1
      shift
      ;;
    --network)
      CHECK_ARGS+=(--network)
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "usage: $0 [--force] [--network]" >&2
      exit 2
      ;;
  esac
done

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

TEMPLATE="$ROOT/.cargo/config.local.toml.example"
LOCAL_CFG="$ROOT/.cargo/config.local.toml"
OJAS_DIR="$ROOT/../ojas"

[ -f "$TEMPLATE" ] || fail "missing template $TEMPLATE"

if [ ! -f "$OJAS_DIR/ojas-core/Cargo.toml" ] || [ ! -f "$OJAS_DIR/ojas-io/Cargo.toml" ]; then
  echo "ERROR: sibling ojas checkout not found at $OJAS_DIR" >&2
  echo >&2
  echo "Expected sibling layout:" >&2
  echo "    <parent>/ojas    <- https://github.com/bharathvbcr/ojas" >&2
  echo "    <parent>/tessl   <- $ROOT" >&2
  echo >&2
  echo "Clone ojas beside tessl and re-run this script:" >&2
  echo "    git clone https://github.com/bharathvbcr/ojas.git \"$OJAS_DIR\"" >&2
  exit 1
fi

if [ -f "$LOCAL_CFG" ] && [ "$FORCE" -ne 1 ]; then
  echo "==> keeping existing .cargo/config.local.toml (pass --force to overwrite from template)"
else
  cp "$TEMPLATE" "$LOCAL_CFG"
  echo "==> wrote .cargo/config.local.toml from .cargo/config.local.toml.example"
fi

echo "==> running ./scripts/check_siblings.sh ${CHECK_ARGS[*]:-}"
exec "$ROOT/scripts/check_siblings.sh" ${CHECK_ARGS[@]+"${CHECK_ARGS[@]}"}
