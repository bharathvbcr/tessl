#!/usr/bin/env bash
# Enforce Conventional Commits on pull requests and require a breaking-change
# marker (`!:` or `BREAKING CHANGE:` / `BREAKING-CHANGE:`) whenever rust-version,
# go.mod, or TESSL_ABI_VERSION changes.
#
# Usage:
#   scripts/check_commit_lint.sh [BASE_REF] [HEAD_REF]
#
# Environment:
#   PR_TITLE   Optional pull request title to validate alongside commits.
set -euo pipefail

BASE_REF="${1:-HEAD~1}"
HEAD_REF="${2:-HEAD}"
PR_TITLE="${PR_TITLE:-}"

CC_REGEX='^(feat|fix|docs|style|refactor|perf|test|build|ci|chore|revert)(\([a-zA-Z0-9_./-]+\))?(!)?: .+'
BREAKING_HEADER_REGEX='^[a-z]+(\([a-zA-Z0-9_./-]+\))?!: '
BREAKING_FOOTER_REGEX='^BREAKING[ -]CHANGE:'

has_breaking=0
fail=0

if [[ -n "$PR_TITLE" ]]; then
  if ! printf '%s\n' "$PR_TITLE" | grep -Eq "$CC_REGEX"; then
    echo "error: PR title does not follow Conventional Commits: '$PR_TITLE'" >&2
    echo "  expected: <type>[optional (scope)][optional !]: <description>" >&2
    fail=1
  fi
  if printf '%s\n' "$PR_TITLE" | grep -Eq "$BREAKING_HEADER_REGEX"; then
    has_breaking=1
  fi
fi

commits=()
while IFS= read -r sha; do
  [[ -n "$sha" ]] && commits+=("$sha")
done < <(git rev-list --no-merges "${BASE_REF}..${HEAD_REF}")

if [[ ${#commits[@]} -eq 0 && -z "$PR_TITLE" ]]; then
  echo "error: no commits found in range ${BASE_REF}..${HEAD_REF} and PR_TITLE is unset" >&2
  exit 1
fi

for sha in "${commits[@]}"; do
  subject="$(git show -s --format=%s "$sha")"
  body="$(git show -s --format=%b "$sha")"
  if ! printf '%s\n' "$subject" | grep -Eq "$CC_REGEX"; then
    echo "error: commit $sha subject does not follow Conventional Commits: '$subject'" >&2
    fail=1
  fi
  if printf '%s\n' "$subject" | grep -Eq "$BREAKING_HEADER_REGEX"; then
    has_breaking=1
  fi
  if printf '%s\n' "$body" | grep -Eq "$BREAKING_FOOTER_REGEX"; then
    has_breaking=1
  fi
done

diff_text="$(git diff -U0 "${BASE_REF}...${HEAD_REF}" -- .)"
breaking_reasons=()

if printf '%s\n' "$diff_text" | awk '
  /^diff --git / { in_cargo = ($0 ~ /Cargo\.toml$/); next }
  in_cargo && /^[+-][[:space:]]*rust-version[[:space:]]*=/ { found = 1 }
  END { exit(found ? 0 : 1) }
'; then
  breaking_reasons+=("rust-version in Cargo.toml")
fi

if printf '%s\n' "$diff_text" | awk '
  /^diff --git / { in_gomod = ($0 ~ /go\.mod$/); next }
  in_gomod && /^[+-]go[[:space:]]+[0-9]/ { found = 1 }
  END { exit(found ? 0 : 1) }
'; then
  breaking_reasons+=("go directive in go.mod")
fi

if printf '%s\n' "$diff_text" | awk '
  /^diff --git / { in_capi = ($0 ~ /src\/capi\.rs$/); next }
  in_capi && /^[+-][[:space:]]*pub[[:space:]]+const[[:space:]]+TESSL_ABI_VERSION[[:space:]]*:/ { found = 1 }
  END { exit(found ? 0 : 1) }
'; then
  breaking_reasons+=("TESSL_ABI_VERSION in src/capi.rs")
fi

if [[ ${#breaking_reasons[@]} -gt 0 && "$has_breaking" -eq 0 ]]; then
  echo "error: breaking surface changed (${breaking_reasons[*]}) without a breaking-change marker" >&2
  echo "  use '<type>!:' in the commit/PR title or add a 'BREAKING CHANGE:' footer" >&2
  fail=1
fi

if [[ "$fail" -ne 0 ]]; then
  exit 1
fi

echo "commit-lint: OK (${#commits[@]} commit(s) checked)"
