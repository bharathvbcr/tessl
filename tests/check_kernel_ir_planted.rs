//! Plants kernels in a scratch directory and runs
//! `scripts/check_kernel_ir.sh` on them. Needs `xcrun metal` (like the build);
//! the tests say so and return when the script exits 77 (SKIPPED).
//!
//! The inf/NaN-constant rule applies to fast-math IR only (an `fcmp fast`
//! treats a compare against such a constant as poison; under safe math it is
//! an ordinary compare), keyed on the IR's flags, not on the source's name. So
//! the planted constants are compiled under a fast-listed basename
//! (`mlp_silu.metal`, on build.rs `FAST_MATH_ALLOWLIST`) and must still be
//! rejected, the same source under a safe name must pass, and a safe-named
//! source whose IR carries a `fast` flag must be rejected.
//!
//! The script's constant check parses the exponent, so it also sees what LLVM
//! prints for half and bfloat (`0xH7C00`, `0xR7F80`) and a signalling-NaN f32
//! (`0x7FF4000000000000`). The fake-`xcrun` tests need no toolchain.

use std::path::{Path, PathBuf};
use std::process::Command;

mod scratch_support;
use scratch_support::Scratch;

/// A basename build.rs compiles with `-fmetal-math-mode=fast`.
const FAST_NAME: &str = "mlp_silu";

fn script() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("scripts/check_kernel_ir.sh")
}

fn text_of(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned() + &String::from_utf8_lossy(&out.stdout)
}

/// Write `kernel_body` as `<basename>.metal` in a scratch directory and run
/// the script on it with tessl's flags.
fn run_as(case: &str, basename: &str, kernel_body: &str) -> Option<(i32, String)> {
    let dir = Scratch::dir(&format!("tessl_ir_planted_{case}"));
    let src = format!("#include <metal_stdlib>\nusing namespace metal;\n{kernel_body}\n");
    std::fs::write(dir.join(format!("{basename}.metal")), src).unwrap();
    let out = Command::new("bash")
        .arg(script())
        .arg(&*dir)
        .output()
        .expect("bash runs");
    let code = out.status.code().expect("script exited normally");
    let text = text_of(&out);
    if code == 77 {
        eprintln!("SKIPPED (no Metal toolchain): {text}");
        return None;
    }
    Some((code, text))
}

/// The planted source under the fast-listed basename.
fn run_fast(case: &str, kernel_body: &str) -> Option<(i32, String)> {
    run_as(case, FAST_NAME, kernel_body)
}

const F32: &str = "device float *o [[buffer(0)]], device const float *a [[buffer(1)]]";
const BF: &str = "device bfloat *o [[buffer(0)]], device const bfloat *a [[buffer(1)]]";
const HF: &str = "device half *o [[buffer(0)]], device const half *a [[buffer(1)]]";

fn kernel(args: &str, body: &str) -> String {
    format!("kernel void k({args}, uint i [[thread_position_in_grid]]) {{ {body} }}")
}

#[test]
fn control_f32_infinity_compare_is_rejected_and_a_clean_kernel_passes() {
    if let Some((code, text)) = run_fast("inf", &kernel(F32, "o[i] = (a[i] == INFINITY) ? 1.f : 0.f;")) {
        assert_eq!(code, 1, "{text}");
    }
    if let Some((code, text)) = run_fast("clean", &kernel(F32, "o[i] = a[i] * 2.f;")) {
        assert_eq!(code, 0, "{text}");
    }
}

/// Under safe math a compare against INFINITY is a correct compare, so the
/// same source the fast-named control rejects passes under a safe name. The
/// old script rejected it whatever the IR's math mode.
#[test]
fn a_safe_source_with_an_inf_constant_passes() {
    let k = kernel(F32, "o[i] = (a[i] == INFINITY) ? 1.f : 0.f;");
    if let Some((code, text)) = run_as("inf_safe", "planted_safe_inf", &k) {
        assert_eq!(code, 0, "{text}");
        assert!(text.contains("0 fast-math (constant-checked), 1 safe"), "{text}");
    }
}

#[test]
fn bfloat_infinity_constant_is_rejected() {
    let k = kernel(BF, "o[i] = (a[i] == (bfloat)INFINITY) ? bfloat(1.f) : bfloat(0.f);");
    if let Some((code, text)) = run_fast("bf_inf", &k) {
        assert_eq!(code, 1, "bfloat 0xR7F80 slipped through: {text}");
    }
}

#[test]
fn half_infinity_constant_is_rejected() {
    let k = kernel(HF, "o[i] = (a[i] == (half)INFINITY) ? 1.h : 0.h;");
    if let Some((code, text)) = run_fast("half_inf", &k) {
        assert_eq!(code, 1, "half 0xH7C00 slipped through: {text}");
    }
}

#[test]
fn signalling_nan_constant_is_rejected() {
    let k = kernel(F32, "o[i] = (a[i] > 0.f) ? as_type<float>(0x7fa00000u) : 0.f;");
    if let Some((code, text)) = run_fast("snan", &k) {
        assert_eq!(code, 1, "float 0x7FF4000000000000 slipped through: {text}");
    }
}

/// NaN payloads and a negative infinity are caught by the exponent, not by a
/// fixed spelling.
#[test]
fn nan_payloads_are_rejected_by_exponent() {
    for (name, bits) in [
        ("nan_lo", "0x7f800001u"),
        ("nan_neg", "0xffc12345u"),
        ("inf_neg", "0xff800000u"),
    ] {
        let k = kernel(F32, &format!("o[i] = (a[i] > 0.f) ? as_type<float>({bits}) : 0.f;"));
        if let Some((code, text)) = run_fast(name, &k) {
            assert_eq!(code, 1, "{bits} slipped through: {text}");
        }
    }
}

/// What the fake `metal` leaves at `-o`.
enum FakeIr<'a> {
    /// Nothing.
    None,
    /// An empty file.
    Empty,
    /// This text.
    Text(&'a str),
}

/// IR with a `fast` instruction flag and an infinity constant.
const FAST_INF_IR: &str = "define void @k(float %a) {\n  %1 = fadd fast float %a, 0x7FF0000000000000\n  ret void\n}\n";

/// Run the script with a fake `xcrun` (first on `PATH`) whose `metal` exits 0,
/// logs its arguments to `<scratch>/metal.args` and leaves `ir` at `-o`. The
/// planted source is `<scratch>/kernels/<basename>.metal`; `script_args`
/// precede the kernels directory (e.g. `--ojas-metal`).
fn run_with_fake_metal(case: &str, basename: &str, script_args: &[&str], ir: FakeIr) -> (i32, String, String) {
    use std::os::unix::fs::PermissionsExt;
    let dir = Scratch::dir(&format!("tessl_ir_fake_{case}"));
    std::fs::create_dir_all(dir.join("kernels")).unwrap();
    std::fs::write(dir.join(format!("kernels/{basename}.metal")), "kernel void k() {}\n").unwrap();
    let write_exe = |name: &str, body: &str| {
        let path = dir.join(name);
        std::fs::write(&path, body).unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    };
    let produce = match ir {
        FakeIr::None => String::new(),
        FakeIr::Empty => ": > \"$out\"\n".to_string(),
        FakeIr::Text(text) => {
            std::fs::write(dir.join("planted.ll"), text).unwrap();
            format!("cp {} \"$out\"\n", dir.join("planted.ll").display())
        }
    };
    let metal = dir.join("metal");
    write_exe(
        "metal",
        &format!(
            "#!/bin/sh\necho \"$@\" >> {}\nwhile [ $# -gt 0 ]; do [ \"$1\" = -o ] && out=\"$2\"; shift; done\n{produce}exit 0\n",
            dir.join("metal.args").display()
        ),
    );
    write_exe(
        "xcrun",
        &format!(
            "#!/bin/sh\ncase \"$1\" in -f) echo {};; *) echo /nonexistent-sdk;; esac\n",
            metal.display()
        ),
    );
    let out = Command::new("bash")
        .arg(script())
        .args(script_args)
        .arg(dir.join("kernels"))
        .env("PATH", format!("{}:/usr/bin:/bin", dir.display()))
        .output()
        .expect("bash runs");
    let args = std::fs::read_to_string(dir.join("metal.args")).unwrap_or_default();
    (out.status.code().expect("script exited normally"), text_of(&out), args)
}

/// A `metal` that exits 0 without writing IR must fail the check, never pass it.
#[test]
fn a_compile_that_leaves_no_ir_fails_closed() {
    for (mode, ir) in [("none", FakeIr::None), ("empty", FakeIr::Empty)] {
        let (code, text, _) = run_with_fake_metal(mode, "k", &[], ir);
        assert_eq!(code, 1, "{mode}: {text}");
        assert!(text.contains("wrote no IR"), "{mode}: {text}");
    }
}

/// The fast-math rule is keyed on the IR, not the name: a safe-named source
/// whose IR carries a `fast` flag has its constants checked and is rejected.
#[test]
fn a_safe_named_source_with_fast_math_ir_is_rejected() {
    let (code, text, _) = run_with_fake_metal("safe_fast", "planted_safe", &[], FakeIr::Text(FAST_INF_IR));
    assert_eq!(code, 1, "{text}");
    assert!(
        text.contains("FAIL tessl:planted_safe: inf/NaN constant in fast-math IR"),
        "{text}"
    );
}

/// `ojas-metal/kernels` is checked by the same rules, with the flags read from
/// `ojas-metal/build.rs`: a safe-named source there whose IR carries a `fast`
/// flag and an infinity is rejected, and its compile got that build script's
/// flags (`-ffp-contract=off`, safe math, `-I` tessl's kernels). The script
/// before this change never looked at `ojas-metal/kernels`.
#[test]
fn an_ojas_metal_source_with_fast_math_ir_is_rejected() {
    let (code, text, args) = run_with_fake_metal(
        "ojas_fast",
        "planted_backend",
        &["--ojas-metal"],
        FakeIr::Text(FAST_INF_IR),
    );
    assert_eq!(code, 1, "{text}");
    assert!(
        text.contains("FAIL ojas-metal:planted_backend: inf/NaN constant in fast-math IR"),
        "{text}"
    );
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    for flag in [
        "-std=metal4.0",
        "-O2",
        "-ffp-contract=off",
        "-fmetal-math-mode=safe",
        "-mmacosx-version-min=26.0",
    ] {
        assert!(args.split_whitespace().any(|a| a == flag), "missing {flag}: {args}");
    }
    assert!(
        args.contains(&format!("-I {}", kernels.display())),
        "no -I of tessl's kernels: {args}"
    );
    assert!(!args.split_whitespace().any(|a| a == "-c"), "-c with -S: {args}");
}

/// The script scans every `.metal` in `ojas-metal/kernels`, no more and no
/// fewer, so a new kernel file cannot be missed.
#[test]
fn the_script_scans_every_ojas_metal_kernel_on_disk() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let out = Command::new("bash")
        .arg(script())
        .arg("--list")
        .output()
        .expect("bash runs");
    assert_eq!(out.status.code(), Some(0), "{}", text_of(&out));
    let listed = String::from_utf8_lossy(&out.stdout).into_owned();
    let mut scanned: Vec<String> = listed
        .lines()
        .filter_map(|l| l.strip_prefix("ojas-metal\t"))
        .map(|p| Path::new(p).file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    scanned.sort_unstable();
    let mut on_disk: Vec<String> = std::fs::read_dir(root.join("ojas-metal/kernels"))
        .expect("ojas-metal/kernels is readable")
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".metal"))
        .collect();
    on_disk.sort_unstable();
    assert!(!on_disk.is_empty());
    assert_eq!(scanned, on_disk, "script scan vs ojas-metal/kernels/*.metal");
    // And tessl's directory is still scanned.
    assert!(listed.lines().any(|l| l.starts_with("tessl\t")), "{listed}");
}
