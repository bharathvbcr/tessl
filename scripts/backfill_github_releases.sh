#!/usr/bin/env bash
# Idempotently backfill missing GitHub Releases for historical tessl tags
# (v0.1.0 through v0.1.4) from CHANGELOG.md without modifying git history or
# re-tagging existing commits.
#
# Usage:
#   ./scripts/backfill_github_releases.sh [--dry-run] [v0.1.0 ...]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

DRY_RUN=false
TAGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [tag ...]"
      exit 0
      ;;
    *)
      TAGS+=("$1")
      shift
      ;;
  esac
done

if [[ ${#TAGS[@]} -eq 0 ]]; then
  TAGS=(v0.1.0 v0.1.1 v0.1.2 v0.1.3 v0.1.4)
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

rustc --edition 2021 -O -o "$TMP_DIR/release_check" src/bin/release_check.rs

for tag in "${TAGS[@]}"; do
  if ! git rev-parse -q --verify "refs/tags/${tag}" >/dev/null; then
    echo "error: git tag '${tag}' does not exist locally (run git fetch --tags)" >&2
    exit 1
  fi
  version="${tag#v}"
  body_file="$TMP_DIR/${tag}.md"
  "$TMP_DIR/release_check" changelog-section CHANGELOG.md "$version" >"$body_file"
  if [[ ! -s "$body_file" ]]; then
    echo "error: extracted CHANGELOG.md section for ${version} is empty" >&2
    exit 1
  fi
  target_sha="$(git rev-list -n 1 "$tag")"
  if [[ "$DRY_RUN" == "true" ]]; then
    lines="$(wc -l <"$body_file" | tr -d ' ')"
    echo "dry-run: would create GitHub Release '${tag}' (title: 'tessl ${version}', commit: ${target_sha}, notes: ${lines} lines)"
    continue
  fi
  if gh release view "$tag" >/dev/null 2>&1; then
    echo "ok: GitHub Release ${tag} already exists; skipping"
  else
    gh release create "$tag" --title "tessl ${version}" --notes-file "$body_file"
    echo "created: GitHub Release ${tag} (tessl ${version})"
  fi
done
