#!/usr/bin/env bash
# Verify that the Go module (go/go.mod) and the Rust umbrella engine
# (go/engine/Cargo.toml + go/engine/Cargo.lock) pin the exact same gusset
# release version (>= 0.0.3), with no local replace directive.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GO_MOD="$ROOT/go/go.mod"
CARGO_TOML="$ROOT/go/engine/Cargo.toml"
CARGO_LOCK="$ROOT/go/engine/Cargo.lock"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

# 1. Extract Go gusset version and forbid local replace.
if grep -Eq '^[[:space:]]*replace[[:space:]]+github\.com/bharathvbcr/gusset\b' "$GO_MOD"; then
  fail "$GO_MOD must not contain a local replace for github.com/bharathvbcr/gusset"
fi

go_tag="$(awk '$1 == "require" && $2 == "github.com/bharathvbcr/gusset" { print $3; exit } $1 == "github.com/bharathvbcr/gusset" { print $2; exit }' "$GO_MOD")"
[ -n "$go_tag" ] || fail "could not find github.com/bharathvbcr/gusset requirement in $GO_MOD"
go_ver="${go_tag#v}"

# 2. Enforce minimum supported gusset version (>= 0.0.3; v0.0.2 has WaitBuffer UAF).
min_ver="0.0.3"
lowest="$(printf '%s\n%s\n' "$min_ver" "$go_ver" | sort -V | head -n1)"
if [ "$lowest" != "$min_ver" ]; then
  fail "gusset version $go_ver is below minimum supported version $min_ver (see gusset SECURITY.md)"
fi

# 3. Extract Cargo.toml tag pin.
cargo_tag="$(sed -nE 's/^[[:space:]]*gusset_core[[:space:]]*=.*tag[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$CARGO_TOML" | head -n1)"
[ -n "$cargo_tag" ] || fail "$CARGO_TOML must pin gusset_core with tag = \"v$go_ver\""

if [ "$cargo_tag" != "$go_tag" ]; then
  fail "gusset version mismatch: $GO_MOD requires $go_tag, but $CARGO_TOML pins tag $cargo_tag"
fi

# 4. Extract Cargo.lock gusset package version and source tag.
lock_ver="$(awk '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "gusset"$/ { in_pkg = 1; next }
  in_pkg && /^version = / { gsub(/"/, "", $3); print $3; exit }
' "$CARGO_LOCK")"
[ -n "$lock_ver" ] || fail "could not find gusset package version in $CARGO_LOCK"

if [ "$lock_ver" != "$go_ver" ]; then
  fail "gusset version mismatch: $GO_MOD requires $go_ver, but $CARGO_LOCK locks $lock_ver"
fi

lock_src="$(awk '
  /^\[\[package\]\]/ { in_pkg = 0 }
  /^name = "gusset"$/ { in_pkg = 1; next }
  in_pkg && /^source = / { gsub(/"/, "", $3); print $3; exit }
' "$CARGO_LOCK")"
case "$lock_src" in
  *"?tag=${go_tag}#"*) ;;
  *) fail "$CARGO_LOCK gusset source ($lock_src) does not match tag $go_tag" ;;
esac

echo "gusset parity ok: go.mod=$go_tag Cargo.toml=$cargo_tag Cargo.lock=$lock_ver ($lock_src)"
