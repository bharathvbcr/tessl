#!/bin/bash
# strip_bitcode.sh IN.a OUT.a
#
# Copies a Rust staticlib to OUT.a with every Mach-O member's embedded LLVM sections
# (__LLVM,__bitcode and __LLVM,__cmdline) removed. Go 1.27.4's cmd/go refuses to link
# a cgo package whose -L directory holds an object with an LTO section ("disallowed
# LTO section"), and the archive cannot be built without one: the precompiled std,
# core and compiler_builtins members that rustc copies into every staticlib carry
# bitcode whatever the profile's lto or -C embed-bitcode says. The bitcode is
# only for a later rustc LTO pass; clang and ld64 linking this archive into a Go
# binary never read it, so removing it changes no code or symbol.
#
# The removal is llvm-objcopy's, the way gusset's own tooling does it. It used to be
# `ld -r` on each member, which relied on Apple's linker dropping the segment: the ld
# of Xcode 27.3 does, and the one on GitHub's macos-26 image kept it. In order:
# $OBJCOPY, llvm-objcopy on PATH, then the rust-objcopy of rustc's sysroot (the
# llvm-tools rustup component). A candidate must run --version: a component can be
# installed and still fail to load libLLVM.
#
# The result is checked here: the member list must match and no member may keep an
# __LLVM section. Any failure leaves no OUT.a. (Symbols are not diffed here: Apple's
# nm cannot read the input's bitcode-bearing members.)
set -euo pipefail
export LC_ALL=C

in=${1:?usage: strip_bitcode.sh IN.a OUT.a}
out=${2:?usage: strip_bitcode.sh IN.a OUT.a}
# A leading-dash path would be read as an option by dirname, basename, ar and objcopy.
case "$in" in -*) in=./$in ;; esac
case "$out" in -*) out=./$out ;; esac
[ -f "$in" ] || { echo "strip_bitcode: no such archive: $in" >&2; exit 1; }

absdir() { (cd "$(dirname "$1")" && pwd -P) || { echo "strip_bitcode: cannot enter the directory of $1" >&2; return 1; }; }
mkdir -p "$(dirname "$out")"
in="$(absdir "$in")/$(basename "$in")"
out="$(absdir "$out")/$(basename "$out")"
[ -f "$in" ] || { echo "strip_bitcode: no such archive: $in" >&2; exit 1; }
[ "$in" != "$out" ] || { echo "strip_bitcode: IN and OUT are the same file: $in" >&2; exit 2; }

# Prints the objcopy to use. An $OBJCOPY that does not run is an error, not a reason
# to pick another.
pick_objcopy() {
  if [ -n "${OBJCOPY:-}" ]; then
    "$OBJCOPY" --version >/dev/null 2>&1 || { echo "strip_bitcode: \$OBJCOPY=$OBJCOPY does not run" >&2; return 1; }
    printf '%s' "$OBJCOPY"
    return 0
  fi
  local sysroot host tool
  local tools=(llvm-objcopy)
  if sysroot=$(rustc --print sysroot 2>/dev/null) && host=$(rustc -vV 2>/dev/null | sed -n 's/^host: //p'); then
    tools+=("$sysroot/lib/rustlib/$host/bin/rust-objcopy")
  fi
  for tool in "${tools[@]}"; do
    if "$tool" --version >/dev/null 2>&1; then
      printf '%s' "$tool"
      return 0
    fi
  done
  echo "strip_bitcode: no objcopy runs (tried ${tools[*]}); install one with: rustup component add llvm-tools" >&2
  return 1
}

# Succeeds when otool -l names an __LLVM section in $1. An otool that fails stops the
# script: its output is captured first, so a failure (or a pipe closed early by
# grep -q, which would SIGPIPE otool) can never read as "no bitcode".
has_bitcode() {
  local listing
  listing=$(otool -l "$1") || { echo "strip_bitcode: otool -l failed on $1" >&2; exit 1; }
  case $listing in *__bitcode* | *"segname __LLVM"*) return 0 ;; *) return 1 ;; esac
}

work=$(mktemp -d "${out}.work.XXXXXX")
trap 'rm -rf "$work"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM HUP
rm -f "$out"

# Every member must be an object; the only other entry allowed is the symbol table.
ar -t "$in" > "$work/members"
: > "$work/objects"
while IFS= read -r name; do
  case $name in
    __.SYMDEF*) ;;
    *.o) echo "$name" >> "$work/objects" ;;
    *) echo "strip_bitcode: $in has a member that is not an object: $name" >&2; exit 1 ;;
  esac
done < "$work/members"
# Two members of one name are not something rustc writes, and `ar x` would lose one.
sort "$work/objects" | uniq -d > "$work/dups"
if [ -s "$work/dups" ]; then
  echo "strip_bitcode: $in lists a member name more than once: $(tr '\n' ' ' < "$work/dups")" >&2
  exit 1
fi
[ -s "$work/objects" ] || { echo "strip_bitcode: $in has no object members" >&2; exit 1; }

objcopy=$(pick_objcopy) || exit 1
"$objcopy" --remove-section=__LLVM,__bitcode --remove-section=__LLVM,__cmdline "$in" "$work/out.a"
[ -s "$work/out.a" ] || { echo "strip_bitcode: $objcopy wrote no archive" >&2; exit 1; }

ar -t "$work/out.a" | sed '/^__\.SYMDEF/d' > "$work/kept"
cmp -s "$work/objects" "$work/kept" || { echo "strip_bitcode: $objcopy changed the member list of $in" >&2; exit 1; }
if has_bitcode "$work/out.a"; then
  echo "strip_bitcode: $in still has a bitcode section after $objcopy" >&2
  exit 1
fi
count=$(wc -l < "$work/objects" | tr -d ' ')
mv "$work/out.a" "$out"
echo "strip_bitcode: $out ($count members)"
