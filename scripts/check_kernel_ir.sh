#!/usr/bin/env bash
# Compile every Metal kernel source to LLVM IR with the flags its own build
# script uses and check what fast math (-fmetal-math-mode=fast) actually does to
# the float classification code. Standalone; scripts/ci_local.sh runs it next to
# the MSL dialect lint.
#
#   scripts/check_kernel_ir.sh                      both directories below
#   scripts/check_kernel_ir.sh DIR                  DIR with tessl's flags
#   scripts/check_kernel_ir.sh [--tessl DIR] [--ojas-metal DIR]
#   scripts/check_kernel_ir.sh --list [...]         print "<profile>\t<source>"
#                                                   for every source it would
#                                                   check, compile nothing
#
# Two directories, one rule set (`check_one`), each with its own flags:
#   * tessl       <repo>/kernels/*.metal: `metal_args` in build.rs. Fast math
#     for the sources in TESSL_FAST_MATH (build.rs FAST_MATH_ALLOWLIST;
#     tests/kernel_fast_math.rs holds the two equal both ways), safe math plus
#     -ffp-contract=off for TESSL_FP_CONTRACT_OFF (build.rs
#     disable_fp_contract), safe math otherwise. matmul_tensorops.metal, emeans
#     and the tune rig compile under metal4.0 only; every other source falls
#     back to metal3.2, exactly as build.rs does. kernels/tune/*.metal only when
#     TESSL_GEMM_TUNE or METAL_NATIVE_GEMM_TUNE is set, as build.rs does.
#   * ojas-metal  <repo>/ojas-metal/kernels/*.metal: the flag list is read from
#     the `.args([...])` call in ojas-metal/build.rs itself (no second copy),
#     with `-I` pointing at <repo>/kernels as DEP_TESSL_KERNELS does. Any token
#     in that call the parser does not know fails the run rather than being
#     guessed. metal4.0 only, as that build script does. The header
#     attn_bwd_tiled.h has nothing to compile on its own; it is checked through
#     every .metal that includes it (all of which are checked), so no source is
#     skipped and there is no skip list.
#
# Fails (exit 1) when any source's IR holds
#   * (fast-math IR only) an inf / NaN float constant, found by parsing the
#     exponent rather than matching fixed spellings: any `0x` + 16 hex digits
#     (f32/f64) whose 11 exponent bits are all ones (0x7FF0000000000000,
#     0x7FF4... signalling NaN, 0x7FF0000000000001, 0xFFF8...), any half
#     `0xH....` with 5 exponent bits all ones (0xH7C00, 0xHFC00) and any bfloat
#     `0xR....` with 8 (0xR7F80). A compare against INFINITY / NAN / HUGE_VAL /
#     MAXFLOAT is poison under `fcmp fast`; under safe math it is an ordinary,
#     correct compare, so the rule is keyed on the IR: it runs when an
#     instruction carries a `fast`, `nnan` or `ninf` flag (not `fastcc`) or a
#     function attribute sets no-nans / no-infs / unsafe-fp-math to "true",
#     whatever the source's name or the list it is on.
#   * an unordered/ordered compare (`fcmp uno` / `fcmp ord`: what a self
#     compare `v != v` or a std::isnan lowers to when it is not folded), in any
#     IR, or
#   * a source that calls isfinite / isnan / isinf (headers included) while its
#     IR has no `icmp ... 2139095040` (0x7F800000): Metal defines those three
#     as integer tests on the bit pattern, which fast math cannot fold. This is
#     a per-kernel-file lower bound, not a per-call-site proof: LLVM may merge
#     two identical tests, so the check says "the bit test survived", and the
#     inf/NaN-constant and fcmp checks above say "nothing replaced it". In any
#     IR.
#   * a compile that failed, or exited 0 but left no IR (a missing or empty .ll
#     is a failure, never a pass).
#
# The OK line reports, per directory, the sources found, the sources checked,
# and how many were fast-math (constant-checked) and safe.
#
# Exit status: 0 clean, 1 violation or compile failure, 77 SKIPPED (no
# `xcrun metal`). 77 is deliberately not success; ci_local.sh lets it fail the
# run because the build step before it already needs the same toolchain.
#
# The tessl flag spellings below mirror `metal_args` in build.rs.
# tests/kernel_fast_math.rs (`every_build_rs_flag_is_in_the_ir_script_or_exempt`,
# `the_ir_scripts_fast_list_is_build_rs_fast_math_allowlist`) fails when the two
# drift apart.
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# build.rs FAST_MATH_ALLOWLIST.
TESSL_FAST_MATH="
matmul_tensorops.metal
matmul_tensorops_tune.metal
matmul_simdgroup.metal
conv2d_tensorops.metal
gemm_q4_mlx_tensorops.metal
gemm_q4_mlx.metal
gemm_q8_tensorops.metal
gemv_q4.metal
gemv_q4_mlx.metal
gemv_q8.metal
flash_attn_decode.metal
flash_attn_global_h512.metal
flash_attn_rows.metal
flash_attn_swa_h128.metal
flash_attn_swa_h256.metal
qwen35_attn_tiled.metal
qwen35_mlp.metal
mlp_silu.metal
mlp_gelu_tanh.metal
qwen35_attn.metal
qwen35_bwd.metal
"
# build.rs disable_fp_contract (safe math, -ffp-contract=off).
TESSL_FP_CONTRACT_OFF="
qwen35_adamw.metal
i8_w8a8.metal
w4a8_tensorops.metal
gqa_decode.metal
matmul_fixed_order.metal
exact_ops.metal
emeans.metal
kv_cache.metal
"

listed() { # listed <basename> <newline-separated list>
  [[ $'\n'"$2"$'\n' == *$'\n'"$1"$'\n'* ]]
}

LIST=0
TESSL_DIR=""
OJAS_DIR=""
explicit=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --list) LIST=1; shift ;;
    --tessl) TESSL_DIR="${2:?--tessl needs a directory}"; explicit=1; shift 2 ;;
    --ojas-metal) OJAS_DIR="${2:?--ojas-metal needs a directory}"; explicit=1; shift 2 ;;
    -*) echo "error: unknown option $1" >&2; exit 1 ;;
    *) TESSL_DIR="$1"; explicit=1; shift ;;
  esac
done
if [[ $explicit -eq 0 ]]; then
  TESSL_DIR="$ROOT/kernels"
  OJAS_DIR="$ROOT/ojas-metal/kernels"
fi

shopt -s nullglob
PROFILES=()
declare -a SRC_PROFILE=() SOURCES=()
add_profile() { # add_profile <profile> <dir> <extra glob dir or "">
  local profile="$1" dir="$2" found=("$2"/*.metal)
  if [[ -n "$3" ]]; then found+=("$3"/*.metal); fi
  if [[ ${#found[@]} -eq 0 ]]; then
    echo "error: no .metal sources in $dir ($profile)" >&2
    exit 1
  fi
  PROFILES+=("$profile")
  local s
  for s in "${found[@]}"; do
    SOURCES+=("$s")
    SRC_PROFILE+=("$profile")
  done
}
if [[ -n "$TESSL_DIR" ]]; then
  tune=""
  if [[ -n "${TESSL_GEMM_TUNE:-}${METAL_NATIVE_GEMM_TUNE:-}" ]]; then tune="$TESSL_DIR/tune"; fi
  add_profile tessl "$TESSL_DIR" "$tune"
fi
if [[ -n "$OJAS_DIR" ]]; then
  add_profile ojas-metal "$OJAS_DIR" ""
fi

if [[ $LIST -eq 1 ]]; then
  for i in "${!SOURCES[@]}"; do
    printf '%s\t%s\n' "${SRC_PROFILE[$i]}" "${SOURCES[$i]}"
  done
  exit 0
fi

if ! METAL="$(xcrun -f metal 2>/dev/null)" || [[ -z "$METAL" ]]; then
  echo "SKIPPED: check_kernel_ir.sh needs 'xcrun metal' (Xcode Metal Toolchain); no kernel IR was checked" >&2
  exit 77
fi
SDK="$(xcrun --sdk macosx --show-sdk-path)"
OUT="$(mktemp -d "${TMPDIR:-/tmp}/kernel_ir.XXXXXX")"
trap 'rm -rf "$OUT"' EXIT

# ojas-metal/build.rs: the literal flags of its one `.args([...])` call, with
# placeholders for the three expressions it passes (std_flag, &tessl_kernels,
# &sdk). An unknown expression fails here instead of being dropped.
OJAS_FLAGS=()
OJAS_STD=""
if [[ -n "$OJAS_DIR" ]]; then
  ojas_build="$ROOT/ojas-metal/build.rs"
  OJAS_STD="$(sed -n 's/^[[:space:]]*let std_flag = "-std=\([^"]*\)";.*/\1/p' "$ojas_build")"
  if [[ -z "$OJAS_STD" ]]; then
    echo "FAIL ojas-metal: no 'let std_flag = \"-std=...\";' in $ojas_build; cannot read its flags" >&2
    exit 1
  fi
  args_block="$(awk '/\.args\(\[/ { on = 1; next } on && /\]\)/ { exit } on { print }' "$ojas_build")"
  if [[ -z "$args_block" ]]; then
    echo "FAIL ojas-metal: no .args([...]) call in $ojas_build; cannot read its flags" >&2
    exit 1
  fi
  while IFS= read -r tok; do
    tok="${tok#"${tok%%[![:space:]]*}"}"
    tok="${tok%,}"
    [[ -z "$tok" ]] && continue
    case "$tok" in
      std_flag) OJAS_FLAGS+=("-std=$OJAS_STD") ;;
      '&tessl_kernels') OJAS_FLAGS+=("$ROOT/kernels") ;;
      '&sdk') OJAS_FLAGS+=("$SDK") ;;
      '"-c"') ;;
      \"*\") tok="${tok#\"}"; OJAS_FLAGS+=("${tok%\"}") ;;
      *)
        echo "FAIL ojas-metal: unknown argument '$tok' in $ojas_build .args([...]); the IR check does not guess flags" >&2
        exit 1 ;;
    esac
  done <<<"$args_block"
fi

indent() { awk '{ print "    " $0 }'; }

# inf_nan_constants <ll>: print each float constant whose exponent is all ones.
inf_nan_constants() {
  local ll="$1" tok d
  while IFS= read -r tok; do
    d="${tok:2}"
    case "$tok" in
      0x[0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f][0-9A-Fa-f])
        (( (16#${d:0:3} & 16#7FF) == 16#7FF )) && echo "$tok" ;;
      0xH*) (( ((16#${d:1} >> 10) & 16#1F) == 16#1F )) && echo "$tok" ;;
      0xR*) (( ((16#${d:1} >> 7) & 16#FF) == 16#FF )) && echo "$tok" ;;
    esac
  done < <(grep -oE '0x(H|R)?[0-9A-Fa-f]+' "$ll" | sort -u)
}

compile() { # compile <profile> <src> <std> <out.ll>
  local profile="$1" src="$2" std="$3" ll="$4"
  if [[ "$profile" == ojas-metal ]]; then
    # OJAS_FLAGS carries its own -std; `std` is that same value.
    "$METAL" "${OJAS_FLAGS[@]}" -S -emit-llvm "$src" -o "$ll" 2>"$ll.err"
    return
  fi
  local math_mode="-fmetal-math-mode=safe" extra=() base
  base="$(basename "$src")"
  if listed "$base" "$TESSL_FAST_MATH"; then
    math_mode="-fmetal-math-mode=fast"
  fi
  if listed "$base" "$TESSL_FP_CONTRACT_OFF"; then
    math_mode="-fmetal-math-mode=safe"
    extra=(-ffp-contract=off)
  fi
  "$METAL" "-std=$std" -O2 "$math_mode" -isysroot "$SDK" \
    -mmacosx-version-min=26.0 ${extra[@]+"${extra[@]}"} \
    -S -emit-llvm "$src" -o "$ll" 2>"$ll.err"
}

check_one() { # check_one <profile> <src>; prints violations, exit 1 if any
  local profile="$1" src="$2" name ll rc=0 std tag
  name="$(basename "$src" .metal)"
  tag="$profile:$name"
  mkdir -p "$OUT/$profile"
  ll="$OUT/$profile/$name.ll"
  local stds=(metal4.0 metal3.2)
  if [[ "$profile" == ojas-metal ]]; then
    stds=("$OJAS_STD")
  elif [[ "$name" == matmul_tensorops || "$name" == emeans || "$src" == */tune/* ]]; then
    # build.rs: the TensorOps sources hard-fail, no metal3.2 fallback.
    stds=(metal4.0)
  fi
  for std in "${stds[@]}"; do
    rm -f "$ll"
    compile "$profile" "$src" "$std" "$ll" && break
    std=""
  done
  if [[ -z "$std" ]]; then
    echo "FAIL $tag: does not compile under ${stds[*]}:" >&2
    indent <"$ll.err" >&2
    return 1
  fi
  if [[ ! -s "$ll" ]]; then
    echo "FAIL $tag: metal exited 0 but wrote no IR ($ll missing or empty); nothing was checked" >&2
    return 1
  fi
  # Fast math, read from the IR: an instruction flag or a function attribute.
  local fastmath=0
  if grep -qE '\b(fadd|fsub|fmul|fdiv|frem|fneg|fcmp|select|call|phi)\b.*\b(fast|nnan|ninf)\b' "$ll" ||
     grep -qE '"(no-nans-fp-math|no-infs-fp-math|unsafe-fp-math)"="true"' "$ll"; then
    fastmath=1
  fi
  local hits
  if [[ $fastmath -eq 1 ]]; then
    hits="$(inf_nan_constants "$ll" | head -5)"
    if [[ -n "$hits" ]]; then
      echo "FAIL $tag: inf/NaN constant in fast-math IR (fast math treats a compare against it as poison):" >&2
      while IFS= read -r tok; do
        grep -m1 -F -- "$tok" "$ll" | indent >&2
      done <<<"$hits"
      rc=1
    fi
  fi
  hits="$(grep -nE 'fcmp( [a-z]+)* (uno|ord) ' "$ll" | head -5)"
  if [[ -n "$hits" ]]; then
    echo "FAIL $tag: unordered/ordered fcmp in IR (self-compare or NaN test fast math may fold):" >&2
    indent <<<"$hits" >&2
    rc=1
  fi
  # isfinite / isnan / isinf in the source or a header it includes (one level
  # of local `#include "x.h"`, which is all the kernels use), looked up in the
  # source's directory and, for ojas-metal, tessl's kernels (its -I).
  local files=("$src") inc dir
  local inc_dirs=("$(dirname "$src")")
  [[ "$profile" == ojas-metal ]] && inc_dirs+=("$ROOT/kernels")
  while IFS= read -r inc; do
    for dir in "${inc_dirs[@]}"; do
      if [[ -f "$dir/$inc" ]]; then
        files+=("$dir/$inc")
        break
      fi
    done
  done < <(sed -n 's/^[[:space:]]*#include[[:space:]]*"\([^"]*\)".*/\1/p' "$src")
  local sites
  sites="$(cat "${files[@]}" | sed -e 's://.*$::' | grep -cE '\bis(finite|nan|inf)[[:space:]]*\(' || true)"
  if [[ "${sites:-0}" -gt 0 ]]; then
    if ! grep -qE 'icmp [a-z]+ i32 %[A-Za-z0-9_.]+, 2139095040' "$ll"; then
      echo "FAIL $tag: $sites isfinite/isnan/isinf call(s) in source but no 0x7F800000 bit test in IR" >&2
      rc=1
    fi
  fi
  # Record that this source's IR was examined, and under which rule set.
  if [[ $fastmath -eq 1 ]]; then
    : >"$OUT/$profile/$name.fast"
  else
    : >"$OUT/$profile/$name.safe"
  fi
  return $rc
}

JOBS="$(sysctl -n hw.ncpu 2>/dev/null || echo 4)"
pids=()
failed=0
for i in "${!SOURCES[@]}"; do
  while [[ ${#pids[@]} -ge $JOBS ]]; do
    wait "${pids[0]}" || failed=1
    pids=("${pids[@]:1}")
  done
  check_one "${SRC_PROFILE[$i]}" "${SOURCES[$i]}" &
  pids+=("$!")
done
for pid in ${pids[@]+"${pids[@]}"}; do wait "$pid" || failed=1; done

summary=()
for profile in "${PROFILES[@]}"; do
  found=0
  for i in "${!SOURCES[@]}"; do
    [[ "${SRC_PROFILE[$i]}" == "$profile" ]] && found=$((found + 1))
  done
  fast=("$OUT/$profile"/*.fast)
  safe=("$OUT/$profile"/*.safe)
  checked=$((${#fast[@]} + ${#safe[@]}))
  if [[ $checked -ne $found ]]; then
    echo "FAIL $profile: $found sources found but only $checked had their IR checked" >&2
    failed=1
  fi
  summary+=("$profile: $found found, $checked checked, ${#fast[@]} fast-math (constant-checked), ${#safe[@]} safe")
done

if [[ $failed -ne 0 ]]; then
  echo "check_kernel_ir: FAILED" >&2
  exit 1
fi
joined="$(printf '%s; ' "${summary[@]}")"
echo "check_kernel_ir: OK (${joined%; }; no inf/NaN constants in fast-math IR, no fcmp uno/ord, isfinite sites are bit tests)"
