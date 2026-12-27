#!/usr/bin/env bash
# Bootstrap a local tessl + sibling ojas workspace.
#
# Configures `[patch."https://github.com/bharathvbcr/ojas.git"]` overrides from
# `.cargo/config.local.toml.example` (never overwriting an existing file unless
# `--force` is passed), validates that the sibling `../ojas` checkout exists,
# and runs `./scripts/check_siblings.sh`.
#
# Usage:
#   ./scripts/bootstrap_workspace.sh [--parent | --local] [--force] [--network]
#
# Options:
#   --local    Write `.cargo/config.local.toml` for per-command `--config` use (default).
#   --parent   Write `<parent>/.cargo/config.toml` (matching CI) so plain `cargo`
#              commands resolve the sibling `ojas` checkout automatically.
#   --force    Overwrite an existing target config file from the example template.
#   --network  Pass `--network` to `./scripts/check_siblings.sh` (for cold Cargo caches).
#   -h, --help Show this help message.

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

MODE=""
FORCE=0
CHECK_ARGS=()

while [ $# -gt 0 ]; do
  case "$1" in
    --local)
      if [ "$MODE" = "parent" ]; then
        echo "ERROR: --local and --parent are mutually exclusive" >&2
        echo "usage: $0 [--parent | --local] [--force] [--network]" >&2
        exit 2
      fi
      MODE="local"
      shift
      ;;
    --parent)
      if [ "$MODE" = "local" ]; then
        echo "ERROR: --local and --parent are mutually exclusive" >&2
        echo "usage: $0 [--parent | --local] [--force] [--network]" >&2
        exit 2
      fi
      MODE="parent"
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --network)
      CHECK_ARGS+=(--network)
      shift
      ;;
    -h|--help)
      sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      echo "usage: $0 [--parent | --local] [--force] [--network]" >&2
      exit 2
      ;;
  esac
done

MODE="${MODE:-local}"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

TEMPLATE="$ROOT/.cargo/config.local.toml.example"
LOCAL_CFG="$ROOT/.cargo/config.local.toml"
PARENT_DIR="$(cd "$ROOT/.." && pwd)"
PARENT_CFG="$PARENT_DIR/.cargo/config.toml"
OJAS_DIR="$PARENT_DIR/ojas"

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

if [ "$MODE" = "parent" ]; then
  if [ -f "$PARENT_CFG" ] && [ "$FORCE" -ne 1 ]; then
    echo "==> keeping existing $PARENT_CFG (pass --force to overwrite from template)"
  else
    mkdir -p "$PARENT_DIR/.cargo"
    sed 's|"\.\./ojas/|"ojas/|g' "$TEMPLATE" > "$PARENT_CFG"
    echo "==> wrote $PARENT_CFG from .cargo/config.local.toml.example"
  fi
else
  if [ -f "$LOCAL_CFG" ] && [ "$FORCE" -ne 1 ]; then
    echo "==> keeping existing .cargo/config.local.toml (pass --force to overwrite from template)"
  else
    cp "$TEMPLATE" "$LOCAL_CFG"
    echo "==> wrote .cargo/config.local.toml from .cargo/config.local.toml.example"
  fi
fi

echo "==> running ./scripts/check_siblings.sh ${CHECK_ARGS[*]:-}"
exec "$ROOT/scripts/check_siblings.sh" ${CHECK_ARGS[@]+"${CHECK_ARGS[@]}"}
