#!/usr/bin/env bash
# Fail closed when HEAD introduces breaking Rust public API, C-ABI, or
# rust-version floor changes relative to the latest v* release tag while
# Cargo.toml still declares that tag's version.
set -euo pipefail

FLOOR_ONLY=0
for arg in "$@"; do
  case "$arg" in
    --floor-only) FLOOR_ONLY=1 ;;
    *)
      echo "usage: $0 [--floor-only]" >&2
      exit 2
      ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

version_gt() {
  # Returns 0 iff dotted numeric version $1 > $2.
  local a="$1" b="$2"
  local IFS=.
  local -a va=($a) vb=($b)
  local len=${#va[@]}
  if (( ${#vb[@]} > len )); then len=${#vb[@]}; fi
  local i ai bi
  for (( i = 0; i < len; i++ )); do
    ai=$(( 10#${va[i]:-0} ))
    bi=$(( 10#${vb[i]:-0} ))
    if (( ai > bi )); then return 0; fi
    if (( ai < bi )); then return 1; fi
  done
  return 1
}

parse_pkg_field() {
  local field="$1"
  sed -n "/^\[package\]/,/^\[/s/^${field} = \"\([^\"]*\)\"/\1/p" | head -n 1
}

parse_abi_version() {
  sed -n 's/^pub const TESSL_ABI_VERSION: u32 = \([0-9][0-9]*\);/\1/p' | head -n 1
}

latest_tag="$(git tag --list 'v[0-9]*.[0-9]*.[0-9]*' --sort=-v:refname | head -n 1)"
if [[ -z "$latest_tag" ]]; then
  echo "error: no vX.Y.Z release tags found in git history (is this a shallow clone without fetch-depth: 0?)" >&2
  exit 1
fi
tag_version="${latest_tag#v}"

head_version="$(parse_pkg_field version < Cargo.toml)"
if [[ -z "$head_version" ]]; then
  echo "error: could not parse [package] version from Cargo.toml" >&2
  exit 1
fi

echo "==> semver-drift check: Cargo.toml=$head_version vs latest tag=$latest_tag ($tag_version)"

if [[ "$head_version" != "$tag_version" ]]; then
  if version_gt "$head_version" "$tag_version"; then
    echo "ok: manifest version $head_version is ahead of latest tag $latest_tag; breaking changes are versioned"
    exit 0
  else
    echo "error: manifest version $head_version is behind latest tag $latest_tag ($tag_version)" >&2
    exit 1
  fi
fi

fail=0

# 1. Toolchain floor (rust-version) check.
tag_msrv="$(git show "${latest_tag}:Cargo.toml" | parse_pkg_field rust-version)"
head_msrv="$(parse_pkg_field rust-version < Cargo.toml)"
if [[ -z "$head_msrv" ]]; then
  echo "error: could not parse rust-version from Cargo.toml" >&2
  fail=1
elif [[ -n "$tag_msrv" ]] && version_gt "$head_msrv" "$tag_msrv"; then
  echo "error: rust-version raised from $tag_msrv (at $latest_tag) to $head_msrv without bumping Cargo.toml version ($head_version)" >&2
  fail=1
else
  echo "ok: rust-version ($head_msrv) did not rise above $latest_tag (${tag_msrv:-<none>})"
fi

# 2. C-ABI version (TESSL_ABI_VERSION) check.
tag_abi="$(git show "${latest_tag}:src/capi.rs" | parse_abi_version)"
head_abi="$(parse_abi_version < src/capi.rs)"
if [[ -z "$head_abi" ]]; then
  echo "error: could not parse TESSL_ABI_VERSION from src/capi.rs" >&2
  fail=1
elif [[ -z "$tag_abi" ]]; then
  echo "error: could not parse TESSL_ABI_VERSION from ${latest_tag}:src/capi.rs" >&2
  fail=1
elif [[ "$head_abi" != "$tag_abi" ]]; then
  echo "error: TESSL_ABI_VERSION changed from $tag_abi (at $latest_tag) to $head_abi without bumping Cargo.toml version ($head_version)" >&2
  fail=1
else
  echo "ok: TESSL_ABI_VERSION ($head_abi) matches $latest_tag"
fi

# 3. Rust public API check via cargo-semver-checks (requires macOS / Metal).
if [[ "$FLOOR_ONLY" -eq 0 ]]; then
  if ! command -v cargo-semver-checks >/dev/null 2>&1; then
    echo "error: cargo-semver-checks is not installed on PATH" >&2
    exit 1
  fi
  echo "==> cargo semver-checks --package tessl --baseline-rev $latest_tag --release-type patch"
  if ! cargo semver-checks --package tessl --baseline-rev "$latest_tag" --release-type patch; then
    echo "error: cargo-semver-checks detected breaking Rust API changes relative to $latest_tag while Cargo.toml is still $head_version" >&2
    fail=1
  fi
fi

if [[ "$fail" -ne 0 ]]; then
  echo "semver-drift check FAILED: bump Cargo.toml version ahead of $latest_tag for breaking changes" >&2
  exit 1
fi

echo "semver-drift check PASSED"
