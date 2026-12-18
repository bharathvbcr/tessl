//! Static MSL contract and IEEE-754 extended-range backward math tests for
//! `ojas_div_bwd`, `ojas_pow_bwd`, and `ojas_sqrt_bwd` in `kernels/ojas_backend.metal`.
//!
//! Runs on every platform (no Metal GPU required) to guard against naive `f32`
//! intermediate overflow/underflow regressions (`bv * bv`, `2.0f * yv`, `2.0f * xv * gv`).

const OJAS_BACKEND_METAL: &str = include_str!("../kernels/ojas_backend.metal");

fn extract_kernel_body<'a>(src: &'a str, kernel_name: &str) -> &'a str {
    let marker = format!("kernel void {kernel_name}(");
    let start = src
        .find(&marker)
        .unwrap_or_else(|| panic!("missing kernel `{kernel_name}` in ojas_backend.metal"));
    let rest = &src[start..];
    let body_start = rest.find('{').expect("kernel opening brace");
    let mut depth = 0usize;
    for (offset, ch) in rest[body_start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &rest[body_start..=body_start + offset];
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced braces in kernel `{kernel_name}`");
}

#[test]
fn legacy_metal_backward_kernels_use_extended_range_helpers() {
    for required in [
        "struct OjasF32Split",
        "inline OjasF32Split ojas_split_f32(",
        "inline float ojas_ldexp_f32(",
        "inline float ojas_div_bwd_gb(",
        "inline float ojas_mul3_ext(",
        "inline float ojas_sqrt_bwd_scalar(",
    ] {
        assert!(
            OJAS_BACKEND_METAL.contains(required),
            "ojas_backend.metal must define `{required}`"
        );
    }

    let div_body = extract_kernel_body(OJAS_BACKEND_METAL, "ojas_div_bwd");
    assert!(
        div_body.contains("ojas_div_bwd_gb("),
        "ojas_div_bwd must call ojas_div_bwd_gb"
    );
    assert!(
        !div_body.contains("bv * bv"),
        "ojas_div_bwd must not square bv directly in f32"
    );

    let pow_body = extract_kernel_body(OJAS_BACKEND_METAL, "ojas_pow_bwd");
    assert!(
        pow_body.contains("ojas_mul3_ext(2.0f, xv, gv)"),
        "ojas_pow_bwd must use ojas_mul3_ext for exponent == 2.0f"
    );
    assert!(
        pow_body.contains("ojas_mul3_ext(gv, exponent, ojas_pow_scalar("),
        "ojas_pow_bwd must use ojas_mul3_ext for general exponents"
    );

    let sqrt_body = extract_kernel_body(OJAS_BACKEND_METAL, "ojas_sqrt_bwd");
    assert!(
        sqrt_body.contains("ojas_sqrt_bwd_scalar(yv, gv)"),
        "ojas_sqrt_bwd must call ojas_sqrt_bwd_scalar"
    );
    assert!(
        !sqrt_body.contains("2.0f * yv"),
        "ojas_sqrt_bwd must not multiply 2.0f * yv directly in f32"
    );
}

// Exact 32-bit IEEE-754 Rust mirror of ojas_split_f32 / ojas_ldexp_f32 / ojas_div_bwd_gb /
// ojas_mul3_ext / ojas_sqrt_bwd_scalar in kernels/ojas_backend.metal.
fn mirror_split_f32(x: f32) -> (f32, i32) {
    let mut v = x;
    let mut e_adj = 0i32;
    if (v.to_bits() & 0x7f80_0000u32) == 0u32 {
        v *= 16_777_216.0f32;
        e_adj = -24;
    }
    let u = v.to_bits();
    let e = ((u >> 23) & 0xff) as i32 - 127 + e_adj;
    let m = f32::from_bits((u & 0x807f_ffffu32) | 0x3f80_0000u32);
    (m, e)
}

fn mirror_ldexp_f32(m: f32, e: i32) -> f32 {
    let (sm, se) = mirror_split_f32(m);
    let u = sm.to_bits();
    let sign = u & 0x8000_0000u32;
    let e_tot = e + se;
    if e_tot > 127 {
        return f32::from_bits(sign | 0x7f80_0000u32);
    }
    if e_tot >= -126 {
        return f32::from_bits((u & 0x807f_ffffu32) | (((e_tot + 127) as u32) << 23));
    }
    if e_tot >= -150 {
        let shifted = f32::from_bits((u & 0x807f_ffffu32) | (((e_tot + 151) as u32) << 23));
        return shifted * f32::from_bits(0x3380_0000u32);
    }
    f32::from_bits(sign)
}

fn mirror_div_bwd_gb(a: f32, b: f32, g: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || !g.is_finite() || b == 0.0 {
        return f32::NAN;
    }
    if g == 0.0 || a == 0.0 {
        let sign = (g.to_bits() ^ a.to_bits() ^ 0x8000_0000u32) & 0x8000_0000u32;
        return f32::from_bits(sign);
    }
    let (ma, ea) = mirror_split_f32(a);
    let (mb, eb) = mirror_split_f32(b);
    let (mg, eg) = mirror_split_f32(g);
    mirror_ldexp_f32(((-mg) * ma) / (mb * mb), eg + ea - 2 * eb)
}

fn mirror_mul3_ext(a: f32, b: f32, c: f32) -> f32 {
    if !a.is_finite() || !b.is_finite() || !c.is_finite() {
        return (a * b) * c;
    }
    if a == 0.0 || b == 0.0 || c == 0.0 {
        let sign = (a.to_bits() ^ b.to_bits() ^ c.to_bits()) & 0x8000_0000u32;
        return f32::from_bits(sign);
    }
    let (ma, ea) = mirror_split_f32(a);
    let (mb, eb) = mirror_split_f32(b);
    let (mc, ec) = mirror_split_f32(c);
    mirror_ldexp_f32((ma * mb) * mc, ea + eb + ec)
}

fn mirror_sqrt_bwd_scalar(y: f32, g: f32) -> f32 {
    if !y.is_finite() || !g.is_finite() || y <= 0.0 {
        return f32::NAN;
    }
    if y >= 1.0 {
        (g / y) * 0.5f32
    } else {
        g / (2.0f32 * y)
    }
}

fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let to_ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            0x8000_0000_u32 as i64 - (bits as u32 as i64)
        } else {
            bits as i64
        }
    };
    (to_ordered(a) - to_ordered(b)).unsigned_abs() as u32
}

#[test]
fn extended_range_formulas_match_f64_reference_on_boundary_witnesses() {
    let min_sub = f32::from_bits(1);

    for &(a, b, g) in &[
        (1e20f32, 1e20f32, 1e20f32),
        (1e30, 1e30, 1e30),
        (f32::MAX, f32::MAX, f32::MAX),
        (1e-25, 1e-25, 1e-25),
        (f32::MIN_POSITIVE, f32::MIN_POSITIVE, f32::MIN_POSITIVE),
        (min_sub, min_sub, min_sub),
        (1e25, 1e18, 1e25),
    ] {
        let want = (-f64::from(g) * f64::from(a) / (f64::from(b) * f64::from(b))) as f32;
        let got = mirror_div_bwd_gb(a, b, g);
        assert!(got.is_finite(), "div_bwd_gb({a:e}, {b:e}, {g:e}) non-finite");
        assert!(
            ulp_distance(got, want) <= 2,
            "div_bwd_gb({a:e}, {b:e}, {g:e}): got {got:e}, want {want:e}"
        );
    }

    for &(y, g) in &[
        (2.5e38f32, 1e38f32),
        (f32::MAX, f32::MAX),
        (0.75, f32::MAX),
        (0.5, min_sub),
        (min_sub, min_sub),
    ] {
        let want = (f64::from(g) / (2.0 * f64::from(y))) as f32;
        let got = mirror_sqrt_bwd_scalar(y, g);
        assert!(got.is_finite(), "sqrt_bwd({y:e}, {g:e}) non-finite");
        assert!(
            ulp_distance(got, want) <= 2,
            "sqrt_bwd({y:e}, {g:e}): got {got:e}, want {want:e}"
        );
    }

    for &(a, b, c) in &[
        (2.0f32, 2.5e38f32, 0.25f32),
        (2.0, f32::MAX, 0.25),
        (1e38, 5.0, 0.0625),
        (1e38, 4.0, 1e-30),
        (2.0, min_sub, 0.5),
    ] {
        let want = (f64::from(a) * f64::from(b) * f64::from(c)) as f32;
        let got = mirror_mul3_ext(a, b, c);
        assert!(got.is_finite(), "mul3_ext({a:e}, {b:e}, {c:e}) non-finite");
        assert!(
            ulp_distance(got, want) <= 2,
            "mul3_ext({a:e}, {b:e}, {c:e}): got {got:e}, want {want:e}"
        );
    }

    // True overflow and domain faults must remain non-finite.
    assert!(!mirror_div_bwd_gb(1.0, 0.0, 1.0).is_finite());
    assert!(!mirror_div_bwd_gb(1e20, 1e-20, 1.0).is_finite());
    assert!(!mirror_sqrt_bwd_scalar(0.0, 1.0).is_finite());
    assert!(!mirror_sqrt_bwd_scalar(-1.0, 1.0).is_finite());
    assert!(!mirror_sqrt_bwd_scalar(0.25, f32::MAX).is_finite());
    assert!(!mirror_mul3_ext(2.0, f32::MAX, 1.0).is_finite());
}
