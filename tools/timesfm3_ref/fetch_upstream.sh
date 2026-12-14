#!/usr/bin/env bash
# Unpacks google-research/timesfm at the commit make_reference.py pins into
# target/timesfm3_upstream/<sha>/. The code is Apache-2.0; it is read by path and
# never installed or committed.
set -euo pipefail
SHA=918df02c9d366b2145bc5876135fa2131d3ed2a6
REPO_URL="https://github.com/google-research/timesfm.git"
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="$ROOT/target/timesfm3_upstream/$SHA"
if [[ -d "$DEST/src/timesfm3/torch" ]]; then echo "$DEST"; exit 0; fi

PARENT="$(dirname "$DEST")"
mkdir -p "$PARENT"
STAGE="$(mktemp -d "$PARENT/.fetch.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/repo" "$STAGE/tree"
git -C "$STAGE/repo" init -q
git -C "$STAGE/repo" -c fetch.fsckObjects=true -c transfer.fsckObjects=true \
  fetch --depth 1 --no-tags --quiet "$REPO_URL" "$SHA"

FETCHED_SHA="$(git -C "$STAGE/repo" rev-parse --verify "FETCH_HEAD^{commit}")"
if [[ "$FETCHED_SHA" != "$SHA" ]]; then
  echo "error: fetched commit $FETCHED_SHA does not match expected $SHA" >&2
  exit 1
fi

git --git-dir="$STAGE/repo/.git" --work-tree="$STAGE/tree" checkout --force --quiet "$SHA" -- .
if [[ ! -d "$STAGE/tree/src/timesfm3/torch" ]]; then
  echo "error: verified commit $SHA is missing expected src/timesfm3/torch directory" >&2
  exit 1
fi

if [[ -e "$DEST" && ! -d "$DEST/src/timesfm3/torch" ]]; then
  rm -rf "$DEST"
fi
if [[ ! -d "$DEST/src/timesfm3/torch" ]]; then
  mv "$STAGE/tree" "$DEST"
fi
echo "$DEST"
