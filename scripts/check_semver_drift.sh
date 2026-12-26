#!/usr/bin/env bash
# Fail closed when HEAD introduces breaking Rust public API, C-ABI, or
# rust-version floor changes relative to the latest stable vX.Y.Z release tag
# without a breaking-capable SemVer version bump in Cargo.toml.
#
# Handles SemVer prerelease suffixes (e.g. X.Y.Z-dev on main after a release)
# and ignores prerelease git tags (e.g. v0.3.0-rc.1) when selecting the baseline.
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

dotted_gt() {
  # Returns 0 iff dotted numeric version $1 > $2 (e.g. rust-version 1.100 > 1.82).
  local a="${1%%[+-]*}" b="${2%%[+-]*}"
  local IFS=.
  local -a va=($a) vb=($b)
  local len=${#va[@]}
  if (( ${#vb[@]} > len )); then len=${#vb[@]}; fi
  local i part_a part_b ai bi
  for (( i = 0; i < len; i++ )); do
    part_a="${va[i]:-0}"
    part_b="${vb[i]:-0}"
    if [[ ! "$part_a" =~ ^[0-9]+$ || ! "$part_b" =~ ^[0-9]+$ ]]; then
      echo "error: non-numeric version component in '$1' vs '$2'" >&2
      return 2
    fi
    ai=$(( 10#$part_a ))
    bi=$(( 10#$part_b ))
    if (( ai > bi )); then return 0; fi
    if (( ai < bi )); then return 1; fi
  done
  return 1
}

parse_semver() {
  # Parses X.Y.Z[-prerelease][+build] and prints: "<major> <minor> <patch> <prerelease>"
  local ver="$1"
  local no_build="${ver%%+*}"
  local core="$no_build"
  local pre=""
  if [[ "$no_build" == *-* ]]; then
    core="${no_build%%-*}"
    pre="${no_build#*-}"
    if [[ -z "$pre" ]]; then
      echo "error: invalid SemVer version '$ver' (empty prerelease suffix)" >&2
      return 1
    fi
  fi
  if [[ ! "$core" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
    echo "error: invalid SemVer version '$ver' (expected X.Y.Z[-prerelease][+build])" >&2
    return 1
  fi
  printf '%d %d %d %s\n' "$((10#${BASH_REMATCH[1]}))" "$((10#${BASH_REMATCH[2]}))" "$((10#${BASH_REMATCH[3]}))" "$pre"
}

parse_pkg_field() {
  local field="$1"
  sed -n "/^\[package\]/,/^\[/s/^${field} = \"\([^\"]*\)\"/\1/p" | head -n 1
}

parse_abi_version() {
  sed -n 's/^pub const TESSL_ABI_VERSION: u32 = \([0-9][0-9]*\);/\1/p' | head -n 1
}

# Select the highest stable vX.Y.Z release tag, ignoring prerelease tags (e.g. v0.3.0-rc.1).
latest_tag=""
while IFS= read -r tag; do
  if [[ "$tag" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    latest_tag="$tag"
    break
  fi
done < <(git tag --list 'v[0-9]*.[0-9]*.[0-9]*' --sort=-v:refname)

if [[ -z "$latest_tag" ]]; then
  echo "error: no stable vX.Y.Z release tags found in git history (is this a shallow clone without fetch-depth: 0?)" >&2
  exit 1
fi
tag_version="${latest_tag#v}"

head_version="$(parse_pkg_field version < Cargo.toml)"
if [[ -z "$head_version" ]]; then
  echo "error: could not parse [package] version from Cargo.toml" >&2
  exit 1
fi

parsed_tag="$(parse_semver "$tag_version")"
read -r t_maj t_min t_pat _ <<< "$parsed_tag"
parsed_head="$(parse_semver "$head_version")"
read -r h_maj h_min h_pat h_pre <<< "$parsed_head"

echo "==> semver-drift check: Cargo.toml=$head_version vs latest stable tag=$latest_tag ($tag_version)"

# Compare core (major, minor, patch) and SemVer 2.0 prerelease precedence against stable tag.
cmp_core=0
if (( h_maj != t_maj )); then
  (( h_maj > t_maj )) && cmp_core=1 || cmp_core=-1
elif (( h_min != t_min )); then
  (( h_min > t_min )) && cmp_core=1 || cmp_core=-1
elif (( h_pat != t_pat )); then
  (( h_pat > t_pat )) && cmp_core=1 || cmp_core=-1
fi

if (( cmp_core < 0 )) || (( cmp_core == 0 && ${#h_pre} > 0 )); then
  echo "error: manifest version $head_version is behind latest stable tag $latest_tag ($tag_version)" >&2
  exit 1
fi

# Determine whether Cargo.toml's version represents a breaking-capable SemVer bump
# relative to the latest stable tag (Cargo / SemVer 2.0 rules):
#   - 0.0.z -> any patch/minor/major increase is breaking-capable
#   - 0.y.z (y > 0) -> minor or major increase is breaking-capable (patch / patch-dev is NOT)
#   - x.y.z (x >= 1) -> major increase is breaking-capable (minor / patch / -dev is NOT)
allows_breaking=0
if (( t_maj == 0 && t_min == 0 )); then
  if (( h_maj > 0 || h_min > 0 || h_pat > t_pat )); then
    allows_breaking=1
  fi
  next_breaking="0.0.$((t_pat + 1))"
elif (( t_maj == 0 )); then
  if (( h_maj > 0 || h_min > t_min )); then
    allows_breaking=1
  fi
  next_breaking="0.$((t_min + 1)).0"
else
  if (( h_maj > t_maj )); then
    allows_breaking=1
  fi
  next_breaking="$((t_maj + 1)).0.0"
fi

if (( allows_breaking == 1 )); then
  echo "ok: manifest version $head_version is a breaking-capable SemVer bump ahead of $latest_tag ($tag_version); breaking changes are versioned"
  exit 0
fi

echo "==> manifest version $head_version does not permit breaking changes relative to $latest_tag ($tag_version); checking floor, C-ABI, and Rust public API"

fail=0

# 1. Toolchain floor (rust-version) check.
tag_msrv="$(git show "${latest_tag}:Cargo.toml" | parse_pkg_field rust-version)"
head_msrv="$(parse_pkg_field rust-version < Cargo.toml)"
if [[ -z "$head_msrv" ]]; then
  echo "error: could not parse rust-version from Cargo.toml" >&2
  fail=1
elif [[ -n "$tag_msrv" ]] && dotted_gt "$head_msrv" "$tag_msrv"; then
  echo "error: rust-version raised from $tag_msrv (at $latest_tag) to $head_msrv under non-breaking version $head_version" >&2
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
  echo "error: TESSL_ABI_VERSION changed from $tag_abi (at $latest_tag) to $head_abi under non-breaking version $head_version" >&2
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
  release_type="patch"
  if (( t_maj >= 1 && h_min > t_min )); then
    release_type="minor"
  fi
  echo "==> cargo semver-checks --package tessl --baseline-rev $latest_tag --release-type $release_type"
  if ! cargo semver-checks --package tessl --baseline-rev "$latest_tag" --release-type "$release_type"; then
    echo "error: cargo-semver-checks detected breaking Rust API changes relative to $latest_tag under non-breaking version $head_version" >&2
    fail=1
  fi
fi

if [[ "$fail" -ne 0 ]]; then
  echo "semver-drift check FAILED: bump Cargo.toml version to at least $next_breaking (or ${next_breaking}-dev) for breaking changes relative to $latest_tag" >&2
  exit 1
fi

echo "semver-drift check PASSED"
