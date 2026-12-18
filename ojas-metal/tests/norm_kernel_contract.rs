//! Static MSL contract tests for Metal GroupNorm and RMSNorm kernels in
//! `kernels/ojas_backend.metal`, plus macOS runtime parity and overflow-variance
//! tests ready for `MetalBackend::group_norm_backward` host wiring.
//!
//! The static contract checks run on every platform (no GPU required) so drift
//! in `bf16_acc` parameter declarations, shared variance-guard helper calls, or
//! hardcoded `0u` reductions is caught immediately.

const OJAS_BACKEND_METAL: &str = include_str!("../kernels/ojas_backend.metal");
const GEMMA_OPS_METAL: &str = include_str!("../kernels/gemma_ops.metal");
const OJAS_VISION_METAL: &str = include_str!("../kernels/ojas_vision.metal");
const ENCODER_BWD_METAL: &str = include_str!("../kernels/encoder_bwd.metal");
const BUILD_RS: &str = include_str!("../build.rs");

const RESCALE_KERNEL_FILES: &[(&str, &str)] = &[
    ("gemma_ops.metal", GEMMA_OPS_METAL),
    ("ojas_backend.metal", OJAS_BACKEND_METAL),
    ("ojas_vision.metal", OJAS_VISION_METAL),
    ("encoder_bwd.metal", ENCODER_BWD_METAL),
];

const RESCALE_KERNEL_CONTRACTS: &[(&str, &str, &[&str])] = &[
    (
        "gemma_ops.metal",
        "ojas_l2_normalize_fwd",
        &["tessl_norm_sum_sq_serial("],
    ),
    (
        "gemma_ops.metal",
        "ojas_l2_normalize_bwd",
        &["tessl_norm_sum_sq_serial("],
    ),
    ("ojas_backend.metal", "ojas_ln_fwd", &["tessl_norm_ln_stats_serial("]),
    (
        "ojas_backend.metal",
        "ojas_gated_rms_fwd",
        &["tessl_norm_rms_rstd_serial("],
    ),
    (
        "ojas_backend.metal",
        "ojas_gated_rms_bwd_part",
        &["tessl_norm_rms_rstd_serial("],
    ),
    (
        "ojas_vision.metal",
        "ojas_bn_stats",
        &[
            "tessl_norm_needs_rescale(",
            "tessl_norm_tg_tree_sum(",
            "tessl_norm_tg_tree_max(",
            "tessl_norm_bn_finalize(",
        ],
    ),
    (
        "encoder_bwd.metal",
        "ojas_ln_bwd_rows",
        &[
            "tessl_norm_needs_rescale(",
            "tessl_norm_tg_tree_max_f4(",
            "tessl_norm_rstd_rescaled(",
        ],
    ),
    (
        "encoder_bwd.metal",
        "ojas_cln_bwd_pos",
        &["tessl_norm_needs_rescale(", "tessl_norm_rstd_rescaled("],
    ),
];

const GROUP_NORM_KERNELS: &[(&str, usize)] = &[
    ("ojas_gn_sum", 5),
    ("ojas_gn_sq", 7),
    ("ojas_gn_apply", 15),
    ("ojas_gn_bwd_stats", 16),
    ("ojas_gn_bwd_dx", 17),
    ("ojas_gn_bwd_param", 16),
];

const GROUP_NORM_STATS_KERNELS: &[&str] = &[
    "ojas_gn_apply",
    "ojas_gn_bwd_stats",
    "ojas_gn_bwd_dx",
    "ojas_gn_bwd_param",
];

const GROUP_NORM_BWD_KERNELS: &[&str] = &["ojas_gn_bwd_stats", "ojas_gn_bwd_dx", "ojas_gn_bwd_param"];

const RMS_NORM_KERNELS: &[&str] = &[
    "ojas_rms_fwd",
    "ojas_rms_bwd_rows",
    "ojas_rms_bwd_w_part",
    "ojas_rms_bwd_w_sum",
];

const RMS_NORM_VARIANCE_KERNELS: &[&str] = &["ojas_rms_fwd", "ojas_rms_bwd_rows"];

/// Strip `//` line comments and `/* ... */` block comments so contract checks
/// inspect only active MSL tokens.
fn strip_comments(src: &str) -> String {
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    while i < bytes.len() {
        if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(bytes.len());
        } else {
            out.push(bytes[i] as char);
            i += 1;
        }
    }
    out
}

/// Extract `(params, body)` for a function definition matching `marker` (e.g.
/// `"kernel void ojas_gn_apply"` or `"inline OjasGnStats ojas_gn_stats_of"`).
fn extract_fn<'a>(clean_msl: &'a str, marker: &str) -> Option<(&'a str, &'a str)> {
    let start = clean_msl.find(marker)?;
    let after_marker = &clean_msl[start + marker.len()..];
    let open_paren = after_marker.find('(')?;
    let mut depth = 0usize;
    let mut close_paren = None;
    for (idx, ch) in after_marker[open_paren..].char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    close_paren = Some(open_paren + idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_paren = close_paren?;
    let params = &after_marker[open_paren + 1..close_paren];
    let after_params = &after_marker[close_paren + 1..];
    let open_brace = after_params.find('{')?;
    let mut bdepth = 0usize;
    let mut close_brace = None;
    for (idx, ch) in after_params[open_brace..].char_indices() {
        match ch {
            '{' => bdepth += 1,
            '}' => {
                bdepth -= 1;
                if bdepth == 0 {
                    close_brace = Some(open_brace + idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let close_brace = close_brace?;
    let body = &after_params[open_brace + 1..close_brace];
    Some((params, body))
}

fn normalize_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Collect every `ojas_gn_total(...)` call argument list inside `body`.
fn gn_total_call_args(body: &str) -> Vec<String> {
    let needle = "ojas_gn_total(";
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(pos) = rest.find(needle) {
        let after = &rest[pos + needle.len()..];
        let mut depth = 1usize;
        let mut end = None;
        for (idx, ch) in after.char_indices() {
            match ch {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(end_idx) = end {
            calls.push(after[..end_idx].to_string());
            rest = &after[end_idx + 1..];
        } else {
            break;
        }
    }
    calls
}

/// Validate the full normalization kernel contract against an MSL source string.
fn validate_norm_kernel_contract(msl: &str) -> Result<(), String> {
    let clean = strip_comments(msl);

    // 1. Shared GroupNorm statistics helper must exist and enforce the variance guard
    //    before clamping var_raw to 0.
    let (gn_stats_params, gn_stats_body) = extract_fn(&clean, "inline OjasGnStats ojas_gn_stats_of")
        .ok_or_else(|| "missing `inline OjasGnStats ojas_gn_stats_of` helper".to_string())?;
    let gn_stats_body_ws = normalize_ws(gn_stats_body);
    for required in [
        "uint bf16_acc",
        "device atomic_uint *st",
        "device const float *part_sum",
        "device const float *part_dev",
        "device const float *part_sq",
    ] {
        if !normalize_ws(gn_stats_params).contains(required) {
            return Err(format!("ojas_gn_stats_of parameter list missing `{required}`"));
        }
    }
    for required in [
        "ojas_gn_total(part_sum, row, chunks, bf16_acc)",
        "ojas_gn_total(part_sq, row, chunks, bf16_acc)",
        "(bf16_acc != 0u) ? 0.0f : ojas_gn_total(part_dev, row, chunks, 0u)",
        "(bf16_acc != 0u) ? 0.0f : precise::divide(sum_d, n)",
    ] {
        if !gn_stats_body_ws.contains(required) {
            return Err(format!("ojas_gn_stats_of missing `{required}`"));
        }
    }
    let guard_pos = gn_stats_body_ws
        .find("if (!isfinite(mean0 + resid) || !isfinite(var_raw)) ojas_flag(st, ST_OUT);")
        .ok_or_else(|| {
            "ojas_gn_stats_of missing `!isfinite(mean0 + resid) || !isfinite(var_raw)` ST_OUT guard".to_string()
        })?;
    let clamp_pos = gn_stats_body_ws
        .find("max(var_raw, 0.0f)")
        .ok_or_else(|| "ojas_gn_stats_of missing `max(var_raw, 0.0f)` clamp".to_string())?;
    if guard_pos >= clamp_pos {
        return Err("ojas_gn_stats_of must flag ST_OUT on non-finite var_raw before clamping var_raw".to_string());
    }

    // 2. Shared RMSNorm rstd helper must exist and flag ST_OUT on non-finite/non-positive denom.
    let (_, rms_rstd_body) = extract_fn(&clean, "inline float rms_rstd_of")
        .ok_or_else(|| "missing `inline float rms_rstd_of` helper".to_string())?;
    let rms_rstd_ws = normalize_ws(rms_rstd_body);
    if !rms_rstd_ws.contains("isfinite(denom) && denom > 0.0f") || !rms_rstd_ws.contains("ST_OUT") {
        return Err("rms_rstd_of missing finiteness/positivity ST_OUT guard".to_string());
    }

    // 3. Every GroupNorm kernel must declare `constant uint &bf16_acc [[buffer(N)]]`.
    for &(kernel, expected_buf) in GROUP_NORM_KERNELS {
        let marker = format!("kernel void {kernel}");
        let (params, _) = extract_fn(&clean, &marker).ok_or_else(|| format!("missing GroupNorm kernel `{kernel}`"))?;
        let params_ws = normalize_ws(params);
        let expected_decl = format!("constant uint &bf16_acc [[buffer({expected_buf})]]");
        if !params_ws.contains(&expected_decl) {
            return Err(format!("GroupNorm kernel `{kernel}` missing `{expected_decl}`"));
        }
    }

    // 4. All four GroupNorm statistics passes must call the shared `ojas_gn_stats_of` helper.
    for &kernel in GROUP_NORM_STATS_KERNELS {
        let marker = format!("kernel void {kernel}");
        let (_, body) = extract_fn(&clean, &marker).ok_or_else(|| format!("missing GroupNorm kernel `{kernel}`"))?;
        if !body.contains("ojas_gn_stats_of(") {
            return Err(format!(
                "GroupNorm kernel `{kernel}` does not invoke shared `ojas_gn_stats_of` helper"
            ));
        }
    }

    // 5. GroupNorm backward kernels must never hardcode `0u` when calling `ojas_gn_total`,
    //    `ojas_gn_bwd_dx` must pass `bf16_acc` for `part_gw` and `part_gwx`, and
    //    `ojas_gn_bwd_stats`/`ojas_gn_bwd_param` must have `ojas_bf16` accumulation paths.
    for &kernel in GROUP_NORM_BWD_KERNELS {
        let marker = format!("kernel void {kernel}");
        let (_, body) =
            extract_fn(&clean, &marker).ok_or_else(|| format!("missing GroupNorm backward kernel `{kernel}`"))?;
        for args in gn_total_call_args(body) {
            let parts: Vec<&str> = args.split(',').map(str::trim).collect();
            if parts.len() == 4 && parts[3] == "0u" {
                return Err(format!(
                    "GroupNorm backward kernel `{kernel}` hardcodes `0u` in `ojas_gn_total({args})`"
                ));
            }
        }
    }

    let (_, bwd_dx_body) =
        extract_fn(&clean, "kernel void ojas_gn_bwd_dx").ok_or_else(|| "missing `ojas_gn_bwd_dx`".to_string())?;
    let bwd_dx_ws = normalize_ws(bwd_dx_body);
    for required in [
        "ojas_gn_total(part_gw, tg.y, chunks, bf16_acc)",
        "ojas_gn_total(part_gwx, tg.y, chunks, bf16_acc)",
    ] {
        if !bwd_dx_ws.contains(required) {
            return Err(format!("ojas_gn_bwd_dx missing `{required}`"));
        }
    }

    for &kernel in &["ojas_gn_bwd_stats", "ojas_gn_bwd_param"] {
        let marker = format!("kernel void {kernel}");
        let (_, body) = extract_fn(&clean, &marker).ok_or_else(|| format!("missing `{kernel}`"))?;
        let body_ws = normalize_ws(body);
        if !body_ws.contains("if (bf16_acc != 0u)") || !body_ws.contains("ojas_bf16(") {
            return Err(format!(
                "`{kernel}` missing deterministic `bf16_acc != 0u` `ojas_bf16` accumulation path"
            ));
        }
    }

    // 6. Every RMSNorm forward/backward kernel must declare `constant uint &bf16_acc`,
    //    and both variance-computing RMSNorm kernels must invoke `rms_rstd_of`.
    for &kernel in RMS_NORM_KERNELS {
        let marker = format!("kernel void {kernel}");
        let (params, _) = extract_fn(&clean, &marker).ok_or_else(|| format!("missing RMSNorm kernel `{kernel}`"))?;
        if !normalize_ws(params).contains("constant uint &bf16_acc") {
            return Err(format!("RMSNorm kernel `{kernel}` missing `constant uint &bf16_acc`"));
        }
    }
    for &kernel in RMS_NORM_VARIANCE_KERNELS {
        let marker = format!("kernel void {kernel}");
        let (_, body) = extract_fn(&clean, &marker).ok_or_else(|| format!("missing RMSNorm kernel `{kernel}`"))?;
        if !body.contains("rms_rstd_of(") {
            return Err(format!(
                "RMSNorm kernel `{kernel}` does not invoke shared `rms_rstd_of` helper"
            ));
        }
    }

    Ok(())
}

#[test]
fn metal_norm_kernels_satisfy_bf16_acc_and_shared_variance_guard_contract() {
    if let Err(e) = validate_norm_kernel_contract(OJAS_BACKEND_METAL) {
        panic!("Metal normalization kernel contract violated: {e}");
    }
}

#[test]
fn contract_fails_if_bf16_acc_or_shared_stats_helper_is_removed_from_any_group_norm_kernel() {
    // Removing `bf16_acc` from any GroupNorm kernel must be caught.
    for &(kernel, expected_buf) in GROUP_NORM_KERNELS {
        let marker = format!("kernel void {kernel}");
        let start = OJAS_BACKEND_METAL
            .find(&marker)
            .unwrap_or_else(|| panic!("kernel `{kernel}` not found"));
        let needle = format!("constant uint &bf16_acc [[buffer({expected_buf})]]");
        let rel = OJAS_BACKEND_METAL[start..]
            .find(&needle)
            .unwrap_or_else(|| panic!("`{needle}` not found in `{kernel}`"));
        let abs = start + rel;
        let mut mutated = String::with_capacity(OJAS_BACKEND_METAL.len());
        mutated.push_str(&OJAS_BACKEND_METAL[..abs]);
        mutated.push_str(&OJAS_BACKEND_METAL[abs + needle.len()..]);
        let err =
            validate_norm_kernel_contract(&mutated).expect_err(&format!("removing bf16_acc from `{kernel}` must fail"));
        assert!(err.contains(kernel), "error should identify `{kernel}`, got: {err}");
    }

    // Removing the shared `ojas_gn_stats_of(` call from any GroupNorm stats pass must be caught.
    for &kernel in GROUP_NORM_STATS_KERNELS {
        let marker = format!("kernel void {kernel}");
        let start = OJAS_BACKEND_METAL
            .find(&marker)
            .unwrap_or_else(|| panic!("kernel `{kernel}` not found"));
        let end = OJAS_BACKEND_METAL[start + marker.len()..]
            .find("\nkernel void ")
            .map_or(OJAS_BACKEND_METAL.len(), |off| start + marker.len() + off);
        let section = &OJAS_BACKEND_METAL[start..end];
        let replaced = section.replace("ojas_gn_stats_of(", "ojas_gn_stats_removed(");
        assert_ne!(section, replaced, "`{kernel}` had no `ojas_gn_stats_of(` call");
        let mut mutated = String::with_capacity(OJAS_BACKEND_METAL.len());
        mutated.push_str(&OJAS_BACKEND_METAL[..start]);
        mutated.push_str(&replaced);
        mutated.push_str(&OJAS_BACKEND_METAL[end..]);
        let err = validate_norm_kernel_contract(&mutated)
            .expect_err(&format!("removing `ojas_gn_stats_of` from `{kernel}` must fail"));
        assert!(err.contains(kernel), "error should identify `{kernel}`, got: {err}");
    }

    // Hardcoding `0u` in `ojas_gn_total` inside `ojas_gn_bwd_dx` must be caught.
    let hardcoded = OJAS_BACKEND_METAL.replacen(
        "ojas_gn_total(part_gw, tg.y, chunks, bf16_acc)",
        "ojas_gn_total(part_gw, tg.y, chunks, 0u)",
        1,
    );
    assert_ne!(hardcoded, OJAS_BACKEND_METAL);
    let err = validate_norm_kernel_contract(&hardcoded).expect_err("hardcoding 0u in ojas_gn_bwd_dx must fail");
    assert!(err.contains("ojas_gn_bwd_dx"), "got: {err}");
}

/// Validate that all four normalization `.metal` files include `norm_rescale.h`
/// and that every normalization kernel delegates overflow/underflow rescaling
/// to `norm_rescale.h` helpers.
fn validate_norm_rescale_contract(files: &[(&str, &str)], build_rs: &str) -> Result<(), String> {
    if !build_rs.contains("\"norm_rescale.h\"") {
        return Err("build.rs SHARED_HEADERS missing \"norm_rescale.h\"".to_string());
    }
    for &(file_name, src) in files {
        let clean = strip_comments(src);
        if !clean.contains("#include \"norm_rescale.h\"") {
            return Err(format!("{file_name} missing `#include \"norm_rescale.h\"`"));
        }
    }
    for &(file_name, kernel, required_calls) in RESCALE_KERNEL_CONTRACTS {
        let (_, src) = files
            .iter()
            .find(|&&(name, _)| name == file_name)
            .ok_or_else(|| format!("missing shader source `{file_name}`"))?;
        let clean = strip_comments(src);
        let marker = format!("kernel void {kernel}");
        let (_, body) =
            extract_fn(&clean, &marker).ok_or_else(|| format!("missing kernel `{kernel}` in `{file_name}`"))?;
        for &call in required_calls {
            if !body.contains(call) {
                return Err(format!(
                    "kernel `{kernel}` in `{file_name}` missing shared `norm_rescale.h` call `{call}`"
                ));
            }
        }
    }
    Ok(())
}

#[test]
fn norm_rescale_header_is_included_registered_and_used_by_all_norm_kernels() {
    if let Err(e) = validate_norm_rescale_contract(RESCALE_KERNEL_FILES, BUILD_RS) {
        panic!("Metal norm_rescale.h contract violated: {e}");
    }
    let header_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../kernels/norm_rescale.h");
    assert!(
        header_path.is_file(),
        "canonical header missing at {}",
        header_path.display()
    );
}

#[test]
fn contract_fails_if_any_norm_kernel_drops_norm_rescale_header_or_helper() {
    // Dropping `norm_rescale.h` from build.rs must fail.
    let mutated_build = BUILD_RS.replace("\"norm_rescale.h\"", "\"removed.h\"");
    let err = validate_norm_rescale_contract(RESCALE_KERNEL_FILES, &mutated_build)
        .expect_err("dropping norm_rescale.h from build.rs must fail");
    assert!(err.contains("norm_rescale.h"), "got: {err}");

    // Dropping `#include "norm_rescale.h"` from any shader file must fail.
    for &(target_file, target_src) in RESCALE_KERNEL_FILES {
        let mutated_src = target_src.replace("#include \"norm_rescale.h\"", "");
        let mutated_files: Vec<(&str, &str)> = RESCALE_KERNEL_FILES
            .iter()
            .map(|&(name, src)| {
                if name == target_file {
                    (name, mutated_src.as_str())
                } else {
                    (name, src)
                }
            })
            .collect();
        let err = validate_norm_rescale_contract(&mutated_files, BUILD_RS)
            .expect_err(&format!("dropping norm_rescale.h include from {target_file} must fail"));
        assert!(err.contains(target_file), "got: {err}");
    }

    // Dropping a shared helper call from any of the eight kernels must fail.
    for &(target_file, kernel, required_calls) in RESCALE_KERNEL_CONTRACTS {
        let (_, target_src) = RESCALE_KERNEL_FILES
            .iter()
            .find(|&&(name, _)| name == target_file)
            .unwrap();
        let marker = format!("kernel void {kernel}");
        let start = target_src.find(&marker).unwrap();
        let end = target_src[start + marker.len()..]
            .find("\nkernel void ")
            .map_or(target_src.len(), |off| start + marker.len() + off);
        let section = &target_src[start..end];
        let call = required_calls[0];
        let replaced = section.replace(call, "unscaled_removed(");
        assert_ne!(section, replaced, "`{kernel}` had no `{call}`");
        let mut mutated_src = String::with_capacity(target_src.len());
        mutated_src.push_str(&target_src[..start]);
        mutated_src.push_str(&replaced);
        mutated_src.push_str(&target_src[end..]);
        let mutated_files: Vec<(&str, &str)> = RESCALE_KERNEL_FILES
            .iter()
            .map(|&(name, src)| {
                if name == target_file {
                    (name, mutated_src.as_str())
                } else {
                    (name, src)
                }
            })
            .collect();
        let err = validate_norm_rescale_contract(&mutated_files, BUILD_RS)
            .expect_err(&format!("dropping `{call}` from `{kernel}` must fail"));
        assert!(err.contains(kernel), "expected `{kernel}` in error, got: {err}");
    }
}

#[test]
fn norm_kernels_do_not_drift_against_sibling_ojas_checkout() {
    let sibling_kernels = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ojas/ojas-metal/kernels");
    if !sibling_kernels.is_dir() {
        return;
    }
    for &(file_name, kernel, _) in RESCALE_KERNEL_CONTRACTS {
        let (_, local_src) = RESCALE_KERNEL_FILES
            .iter()
            .find(|&&(name, _)| name == file_name)
            .unwrap();
        let sibling_path = sibling_kernels.join(file_name);
        let sibling_src = std::fs::read_to_string(&sibling_path)
            .unwrap_or_else(|e| panic!("failed reading {}: {e}", sibling_path.display()));
        let marker = format!("kernel void {kernel}");
        let local_clean = strip_comments(local_src);
        let sibling_clean = strip_comments(&sibling_src);
        let (lp, lb) =
            extract_fn(&local_clean, &marker).unwrap_or_else(|| panic!("missing `{kernel}` in local `{file_name}`"));
        let (sp, sb) = extract_fn(&sibling_clean, &marker)
            .unwrap_or_else(|| panic!("missing `{kernel}` in sibling `{file_name}`"));
        assert_eq!(
            normalize_ws(lp),
            normalize_ws(sp),
            "parameter drift in `{kernel}` (`{file_name}`) between tessl and ojas"
        );
        assert_eq!(
            normalize_ws(lb),
            normalize_ws(sb),
            "body drift in `{kernel}` (`{file_name}`) between tessl and ojas"
        );
    }
}

#[cfg(target_os = "macos")]
mod common;

#[cfg(target_os = "macos")]
mod runtime {
    use super::common::{cpu, deferred, down, host, metal, ok, rand, same_tensor, up, values};
    use ojas_core::{bf16_to_f32, f32_to_bf16, BackendCore, BackendFloat, BackendModule, OjasError};

    const EPS: f32 = 1e-5;
    const ATOL: f32 = 2e-5;
    const RTOL: f32 = 1e-4;

    fn r_bf16(x: f32) -> f32 {
        bf16_to_f32(f32_to_bf16(x))
    }

    /// GroupNorm forward uses the shared `ojas_gn_stats_of` helper: verify both
    /// `f32` and `bf16` accumulation modes repeat bit-for-bit and flag `ST_OUT`
    /// when input variance overflows `f32`.
    #[test]
    fn group_norm_forward_shared_stats_helper_parity_and_overflow() {
        let m = metal();
        let x = host(&values(2 * 8 * 6 * 6, 401, 2.0), &[2, 8, 6, 6]);
        let w = rand(&[8], 402, 1.5);
        let b = rand(&[8], 403, 0.5);
        let (dx, dw, db) = (up(&m, &x), up(&m, &w), up(&m, &b));

        // f32 parity and repeatability
        m.set_bf16_accumulation(false);
        let want = ok("cpu gn fwd", cpu().group_norm_forward(&x, &w, &b, 4, EPS));
        let got_f32 = ok("metal gn fwd f32", m.group_norm_forward(&dx, &dw, &db, 4, EPS));
        ok("sync", m.sync());
        same_tensor("gn fwd f32", &got_f32, &want, ATOL, RTOL);
        let again_f32 = ok("metal gn fwd f32 again", m.group_norm_forward(&dx, &dw, &db, 4, EPS));
        ok("sync", m.sync());
        assert_eq!(down(&again_f32), down(&got_f32));

        // bf16 repeatability
        m.set_bf16_accumulation(true);
        let got_bf16 = ok("metal gn fwd bf16", m.group_norm_forward(&dx, &dw, &db, 4, EPS));
        let again_bf16 = ok("metal gn fwd bf16 again", m.group_norm_forward(&dx, &dw, &db, 4, EPS));
        ok("sync", m.sync());
        assert_eq!(down(&again_bf16), down(&got_bf16));

        // Overflowing variance must flag ST_OUT in both f32 and bf16 modes.
        let ov: Vec<f32> = (0..32).map(|i| if i % 2 == 0 { 3.0e19 } else { -3.0e19 }).collect();
        let ov_x = up(&m, &host(&ov, &[1, 2, 4, 4]));
        let ov_w = up(&m, &host(&[1.0, 1.0], &[2]));
        let ov_b = up(&m, &host(&[0.5, -0.5], &[2]));
        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let res = m.group_norm_forward(&ov_x, &ov_w, &ov_b, 1, EPS);
            deferred(
                &m,
                &format!("gn fwd variance overflow bf16={bf16}"),
                res,
                "group_norm_forward",
            );
        }
        m.set_bf16_accumulation(false);
    }

    /// Runtime parity test ready for `MetalBackend::group_norm_backward` host
    /// wiring. While `group_norm_backward` is unwired on the host (returning
    /// `OjasError::Unsupported`), this test exits cleanly; once wired, it
    /// verifies `f32` parity against CPU and deterministic `bf16` accumulation.
    #[test]
    fn group_norm_backward_parity_f32_and_bf16_when_wired() {
        let m = metal();
        let x = host(&values(2 * 6 * 5 * 7, 501, 2.0), &[2, 6, 5, 7]);
        let w = rand(&[6], 502, 1.5);
        let b = rand(&[6], 503, 0.5);
        let gy = host(&values(2 * 6 * 5 * 7, 504, 1.5), &[2, 6, 5, 7]);
        let (dx, dw, db, dgy) = (up(&m, &x), up(&m, &w), up(&m, &b), up(&m, &gy));

        m.set_bf16_accumulation(false);
        let got = match m.group_norm_backward(&dx, &dw, &db, &dgy, 3, EPS) {
            Ok(g) => g,
            Err(OjasError::Unsupported {
                op: "group_norm_backward",
                ..
            }) => return,
            Err(e) => panic!("unexpected group_norm_backward error: {e:?}"),
        };
        ok("sync", m.sync());

        let want = ok("cpu gn bwd", cpu().group_norm_backward(&x, &w, &b, &gy, 3, EPS));
        same_tensor("gn bwd dx", &got.input, &want.input, ATOL, RTOL);
        same_tensor("gn bwd dw", &got.weight, &want.weight, ATOL, RTOL);
        same_tensor("gn bwd db", &got.bias, &want.bias, ATOL, RTOL);

        // Bit-for-bit repeatability in f32 mode.
        let again = ok(
            "metal gn bwd f32 again",
            m.group_norm_backward(&dx, &dw, &db, &dgy, 3, EPS),
        );
        ok("sync", m.sync());
        assert_eq!(down(&again.input), down(&got.input));
        assert_eq!(down(&again.weight), down(&got.weight));
        assert_eq!(down(&again.bias), down(&got.bias));

        // bf16 accumulation mode: absorbing db sum [1.0, s, s, ...] stays 1.0 in bf16
        // while exceeding 1.05 in f32.
        let spatial = 32usize;
        let s = r_bf16(0.002);
        let mut gy_abs = vec![s; spatial];
        gy_abs[0] = 1.0;
        let x_abs = up(&m, &host(&vec![0.0f32; spatial], &[1, 1, 1, spatial]));
        let w_abs = up(&m, &host(&[1.0f32], &[1]));
        let b_abs = up(&m, &host(&[0.0f32], &[1]));
        let gy_abs_dev = up(&m, &host(&gy_abs, &[1, 1, 1, spatial]));

        m.set_bf16_accumulation(false);
        let abs_f32 = ok(
            "gn bwd abs f32",
            m.group_norm_backward(&x_abs, &w_abs, &b_abs, &gy_abs_dev, 1, EPS),
        );
        ok("sync", m.sync());
        assert!(down(&abs_f32.bias)[0] > 1.05);

        m.set_bf16_accumulation(true);
        let abs_bf16 = ok(
            "gn bwd abs bf16",
            m.group_norm_backward(&x_abs, &w_abs, &b_abs, &gy_abs_dev, 1, EPS),
        );
        let abs_bf16_again = ok(
            "gn bwd abs bf16 again",
            m.group_norm_backward(&x_abs, &w_abs, &b_abs, &gy_abs_dev, 1, EPS),
        );
        ok("sync", m.sync());
        assert_eq!(down(&abs_bf16.bias)[0].to_bits(), 1.0f32.to_bits());
        assert_eq!(down(&abs_bf16_again.input), down(&abs_bf16.input));
        assert_eq!(down(&abs_bf16_again.weight), down(&abs_bf16.weight));
        assert_eq!(down(&abs_bf16_again.bias), down(&abs_bf16.bias));
        m.set_bf16_accumulation(false);
    }

    /// Runtime overflow-variance test ready for `MetalBackend::group_norm_backward`
    /// host wiring. Once wired, an overflowing variance must produce a deferred
    /// `ST_OUT` fault in both `f32` and `bf16` modes rather than silent zero gradients.
    #[test]
    fn group_norm_backward_overflow_variance_flags_st_out_when_wired() {
        let m = metal();
        let ov: Vec<f32> = (0..32).map(|i| if i % 2 == 0 { 3.0e19 } else { -3.0e19 }).collect();
        let x = up(&m, &host(&ov, &[1, 2, 4, 4]));
        let w = up(&m, &host(&[1.0, 1.0], &[2]));
        let b = up(&m, &host(&[0.5, -0.5], &[2]));
        let gy = up(&m, &host(&[1.0; 32], &[1, 2, 4, 4]));

        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let res = m.group_norm_backward(&x, &w, &b, &gy, 1, EPS);
            if matches!(
                res,
                Err(OjasError::Unsupported {
                    op: "group_norm_backward",
                    ..
                })
            ) {
                m.set_bf16_accumulation(false);
                return;
            }
            deferred(
                &m,
                &format!("gn bwd variance overflow bf16={bf16}"),
                res,
                "group_norm_backward",
            );
        }
        m.set_bf16_accumulation(false);
    }

    #[test]
    fn norm_rescale_l2_overflow_underflow_and_nonfinite_parity() {
        let (m, c) = (metal(), cpu());
        const L2_EPS: f32 = 1e-12;

        // Overflow: x = [2.0e19, 0.0], grad = [0.0, 1.0], eps = 1e-12
        let x_ov = host(&[2.0e19, 0.0], &[1, 2]);
        let g_ov = host(&[0.0, 1.0], &[1, 2]);
        let (dx_ov, dg_ov) = (up(&m, &x_ov), up(&m, &g_ov));
        let want_fwd = ok("cpu l2 fwd ov", c.l2_normalize_forward(&x_ov, L2_EPS));
        let want_bwd = ok("cpu l2 bwd ov", c.l2_normalize_backward(&x_ov, &g_ov, L2_EPS));
        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let got_fwd = ok("metal l2 fwd ov", m.l2_normalize_forward(&dx_ov, L2_EPS));
            let got_bwd = ok("metal l2 bwd ov", m.l2_normalize_backward(&dx_ov, &dg_ov, L2_EPS));
            ok("sync", m.sync());
            let rtol = if bf16 { 2e-2 } else { 1e-4 };
            same_tensor("l2 fwd ov", &got_fwd, &want_fwd, 1e-5, rtol);
            same_tensor("l2 bwd ov", &got_bwd, &want_bwd, 1e-24, rtol);
        }

        // Underflow: x = [1.0e-24, 0.0], grad = [0.0, 1.0]
        // At eps = 1e-30 (if backend routes arbitrary eps) or eps = 1e-12, must match CPU.
        let x_uf = host(&[1.0e-24, 0.0], &[1, 2]);
        let g_uf = host(&[0.0, 1.0], &[1, 2]);
        let (dx_uf, dg_uf) = (up(&m, &x_uf), up(&m, &g_uf));
        for eps in [1e-12f32, 1e-30f32] {
            let want_bwd_uf = ok("cpu l2 bwd uf", c.l2_normalize_backward(&x_uf, &g_uf, eps));
            for bf16 in [false, true] {
                m.set_bf16_accumulation(bf16);
                match m.l2_normalize_backward(&dx_uf, &dg_uf, eps) {
                    Ok(got) => {
                        ok("sync", m.sync());
                        let rtol = if bf16 { 2e-2 } else { 1e-4 };
                        same_tensor("l2 bwd uf", &got, &want_bwd_uf, 1.0, rtol);
                    }
                    Err(OjasError::Unsupported { .. }) if eps != L2_EPS => {}
                    Err(e) => panic!("unexpected l2_normalize_backward error for eps={eps}: {e:?}"),
                }
            }
        }

        // Non-finite fail-closed
        let x_nan = up(&m, &host(&[f32::NAN, 1.0], &[1, 2]));
        m.set_bf16_accumulation(true);
        let r = m.l2_normalize_forward(&x_nan, L2_EPS);
        deferred(&m, "l2 fwd nan", r, "l2_normalize_forward");
        let r = m.l2_normalize_backward(&x_nan, &dg_ov, L2_EPS);
        deferred(&m, "l2 bwd nan", r, "l2_normalize_backward");
        m.set_bf16_accumulation(false);
    }

    #[test]
    fn norm_rescale_ln_and_gated_rms_overflow_parity() {
        let (m, c) = (metal(), cpu());
        let x = host(&[2.0e19, -2.0e19], &[1, 2]);
        let w = host(&[1.0, 1.0], &[2]);
        let b = host(&[3.0, 3.0], &[2]);
        let z = host(&[0.5, -0.5], &[1, 2]);
        let gy = host(&[1.0, -0.5], &[1, 2]);
        let (dx, dw, db, dz, dgy) = (up(&m, &x), up(&m, &w), up(&m, &b), up(&m, &z), up(&m, &gy));

        let want_ln = ok("cpu ln fwd ov", c.layer_norm_forward(&x, &w, &b, EPS));
        let want_grms = ok("cpu grms fwd ov", c.gated_rms_norm_forward(&x, &z, &w, EPS));
        let want_grms_bwd = ok("cpu grms bwd ov", c.gated_rms_norm_backward(&x, &z, &w, &gy, EPS));

        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let rtol = if bf16 { 2e-2 } else { 1e-4 };
            let got_ln = ok("metal ln fwd ov", m.layer_norm_forward(&dx, &dw, &db, EPS));
            let got_grms = ok("metal grms fwd ov", m.gated_rms_norm_forward(&dx, &dz, &dw, EPS));
            let got_grms_bwd = ok("metal grms bwd ov", m.gated_rms_norm_backward(&dx, &dz, &dw, &dgy, EPS));
            ok("sync", m.sync());
            same_tensor("ln fwd ov", &got_ln, &want_ln, 1e-4, rtol);
            same_tensor("grms fwd ov", &got_grms, &want_grms, 1e-4, rtol);
            same_tensor("grms bwd dx ov", &got_grms_bwd.input, &want_grms_bwd.input, 1e-24, rtol);
            same_tensor("grms bwd dz ov", &got_grms_bwd.gate, &want_grms_bwd.gate, 1e-4, rtol);
            same_tensor(
                "grms bwd dw ov",
                &got_grms_bwd.weight,
                &want_grms_bwd.weight,
                1e-4,
                rtol,
            );
        }

        // Non-finite fail-closed
        let x_nan = up(&m, &host(&[2.0e19, f32::NAN], &[1, 2]));
        m.set_bf16_accumulation(true);
        let r = m.layer_norm_forward(&x_nan, &dw, &db, EPS);
        deferred(&m, "ln fwd nan", r, "layer_norm_forward");
        let r = m.gated_rms_norm_forward(&x_nan, &dz, &dw, EPS);
        deferred(&m, "grms fwd nan", r, "gated_rms_norm_forward");
        m.set_bf16_accumulation(false);
    }

    #[test]
    fn norm_rescale_batch_norm_large_finite_parity() {
        let (m, c) = (metal(), cpu());
        let data: Vec<f32> = (0..16).map(|i| if i % 2 == 0 { 1.0e19 } else { -1.0e19 }).collect();
        let x = host(&data, &[2, 1, 2, 4]);
        let w = host(&[1.0], &[1]);
        let b = host(&[0.5], &[1]);
        let rm = host(&[0.0], &[1]);
        let rv = host(&[1.0], &[1]);
        let (dx, dw, db, drm, drv) = (up(&m, &x), up(&m, &w), up(&m, &b), up(&m, &rm), up(&m, &rv));

        let want = ok(
            "cpu bn large",
            c.batch_norm_forward(&x, &w, &b, &rm, &rv, true, 0.1, EPS),
        );
        let got = ok(
            "metal bn large",
            m.batch_norm_forward(&dx, &dw, &db, &drm, &drv, true, 0.1, EPS),
        );
        ok("sync", m.sync());
        same_tensor("bn output", &got.output, &want.output, 1e-4, 1e-4);
        same_tensor("bn saved_mean", &got.saved_mean, &want.saved_mean, 1e-4, 1e-4);
        same_tensor("bn saved_invstd", &got.saved_invstd, &want.saved_invstd, 1e-24, 1e-4);
        let (gr, wr) = (got.running.as_ref().unwrap(), want.running.as_ref().unwrap());
        same_tensor("bn running mean", &gr.mean, &wr.mean, 1e-4, 1e-4);
        same_tensor("bn running var", &gr.var, &wr.var, 1e33, 1e-4);

        // Non-finite fail-closed
        let mut nan_data = data;
        nan_data[3] = f32::NAN;
        let dx_nan = up(&m, &host(&nan_data, &[2, 1, 2, 4]));
        let r = m.batch_norm_forward(&dx_nan, &dw, &db, &drm, &drv, true, 0.1, EPS);
        deferred(&m, "bn nan", r, "batch_norm_forward");
    }

    #[test]
    fn norm_rescale_ln_and_cln_bwd_overflow_parity() {
        let (m, c) = (metal(), cpu());
        let x_ln = host(&[2.0e19, -2.0e19, 1.0e19, -1.0e19], &[1, 4]);
        let w = host(&[1.0, 1.5, 0.5, 2.0], &[4]);
        let b = host(&[0.0, 0.0, 0.0, 0.0], &[4]);
        let gy_ln = host(&[1.0, -0.5, 2.0, 0.25], &[1, 4]);
        let (dx_ln, dw, db, dgy_ln) = (up(&m, &x_ln), up(&m, &w), up(&m, &b), up(&m, &gy_ln));

        let want_ln = ok("cpu ln bwd ov", c.layer_norm_backward(&x_ln, &w, &b, &gy_ln, EPS));
        let x_cln = host(&[2.0e19, -2.0e19, 1.0e19, -1.0e19], &[1, 4, 1]);
        let gy_cln = host(&[1.0, -0.5, 2.0, 0.25], &[1, 4, 1]);
        let (dx_cln, dgy_cln) = (up(&m, &x_cln), up(&m, &gy_cln));
        let want_cln = ok(
            "cpu cln bwd ov",
            c.channel_layer_norm_backward(&x_cln, &w, &b, &gy_cln, EPS),
        );

        for bf16 in [false, true] {
            m.set_bf16_accumulation(bf16);
            let rtol = if bf16 { 2e-2 } else { 1e-4 };
            let got_ln = ok("metal ln bwd ov", m.layer_norm_backward(&dx_ln, &dw, &db, &dgy_ln, EPS));
            let got_cln = ok(
                "metal cln bwd ov",
                m.channel_layer_norm_backward(&dx_cln, &dw, &db, &dgy_cln, EPS),
            );
            ok("sync", m.sync());
            same_tensor("ln bwd dx ov", &got_ln.input, &want_ln.input, 1e-24, rtol);
            same_tensor("ln bwd dw ov", &got_ln.weight, &want_ln.weight, 1e-4, rtol);
            same_tensor("ln bwd db ov", &got_ln.bias, &want_ln.bias, 1e-4, rtol);
            same_tensor("cln bwd dx ov", &got_cln.input, &want_cln.input, 1e-24, rtol);
            same_tensor("cln bwd dw ov", &got_cln.weight, &want_cln.weight, 1e-4, rtol);
            same_tensor("cln bwd db ov", &got_cln.bias, &want_cln.bias, 1e-4, rtol);
        }

        // Non-finite fail-closed
        let x_nan = up(&m, &host(&[2.0e19, f32::NAN, 1.0e19, -1.0e19], &[1, 4]));
        m.set_bf16_accumulation(false);
        let r = m.layer_norm_backward(&x_nan, &dw, &db, &dgy_ln, EPS);
        deferred(&m, "ln bwd nan", r, "layer_norm_backward");
    }
}
