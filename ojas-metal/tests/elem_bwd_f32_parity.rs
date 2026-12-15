//! Regression and parity tests for the reformulated `f32` elementwise backward
//! kernels in `kernels/ojas_backend.metal` (`ojas_div_bwd`, `ojas_sqrt_bwd`,
//! and `ojas_pow_bwd`).
//!
//! Static MSL contract tests run on every platform (no GPU required). On Apple
//! Silicon macOS with `--features metal`, the runtime suite loads the compiled
//! `OJAS_GATE_METALLIB` directly via `tessl::runtime::GpuRuntime` and
//! `tessl::dispatch::dispatch_1d` and verifies all 6 IEEE-754 intermediate
//! overflow/underflow witness cases, general-exponent `pow_bwd` scaling,
//! randomized inputs, zero-gradient cases, and `ST_IN`/`ST_OUT` fault parity
//! against the CPU `f64` reference formulas in `ojas-cpu/src/math_ops.rs`.

const OJAS_BACKEND_METAL: &str = include_str!("../kernels/ojas_backend.metal");

/// Strip `//` line comments and `/* ... */` block comments so static contract
/// checks inspect only active MSL tokens.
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

/// Extract the comment-stripped body of a single `kernel void <name>(...) { ... }`
/// definition from `src`.
fn kernel_block(src: &str, name: &str) -> String {
    let stripped = strip_comments(src);
    let needle = format!("kernel void {name}(");
    let start = stripped
        .find(&needle)
        .unwrap_or_else(|| panic!("missing kernel `{name}` in ojas_backend.metal"));
    let rest = &stripped[start..];
    let open = rest
        .find('{')
        .unwrap_or_else(|| panic!("missing opening brace for `{name}`"));
    let mut depth = 0usize;
    for (offset, ch) in rest[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return rest[..=open + offset].to_string();
                }
            }
            _ => {}
        }
    }
    panic!("unterminated kernel `{name}` in ojas_backend.metal");
}

#[test]
fn div_bwd_kernel_avoids_squaring_denominator_and_keeps_contract() {
    let body = kernel_block(OJAS_BACKEND_METAL, "ojas_div_bwd");
    assert!(
        !body.contains("bv * bv"),
        "ojas_div_bwd must not square bv in f32: {body}"
    );
    assert!(
        !body.contains("-gv * av"),
        "ojas_div_bwd must not multiply -gv * av before dividing by bv: {body}"
    );
    assert!(
        body.contains("precise::divide(gv, bv)"),
        "ojas_div_bwd must compute ra = precise::divide(gv, bv)"
    );
    assert!(
        body.contains("-ra * precise::divide(av, bv)"),
        "ojas_div_bwd must reuse ra via -ra * precise::divide(av, bv)"
    );
    for required in [
        "[[buffer(0)]]",
        "[[buffer(1)]]",
        "[[buffer(2)]]",
        "[[buffer(3)]]",
        "[[buffer(4)]]",
        "[[buffer(5)]]",
        "[[buffer(6)]]",
        "ojas_flag(st, ST_IN)",
        "ojas_flag(st, ST_OUT)",
    ] {
        assert!(body.contains(required), "ojas_div_bwd missing `{required}`");
    }
}

#[test]
fn sqrt_bwd_kernel_splits_on_unit_threshold_and_keeps_contract() {
    let body = kernel_block(OJAS_BACKEND_METAL, "ojas_sqrt_bwd");
    assert!(body.contains("yv >= 1.0f"), "ojas_sqrt_bwd must branch on yv >= 1.0f");
    assert!(
        body.contains("0.5f * precise::divide(gv, yv)"),
        "ojas_sqrt_bwd must compute 0.5f * precise::divide(gv, yv) for yv >= 1.0f"
    );
    assert!(
        body.contains("precise::divide(gv, 2.0f * yv)"),
        "ojas_sqrt_bwd must compute precise::divide(gv, 2.0f * yv) for yv < 1.0f"
    );
    for required in [
        "[[buffer(0)]]",
        "[[buffer(1)]]",
        "[[buffer(2)]]",
        "[[buffer(3)]]",
        "[[buffer(4)]]",
        "ojas_flag(st, ST_IN)",
        "ojas_flag(st, ST_OUT)",
    ] {
        assert!(body.contains(required), "ojas_sqrt_bwd missing `{required}`");
    }
}

#[test]
fn pow_bwd_kernel_uses_frexp_ldexp_scaling_and_keeps_contract() {
    let body = kernel_block(OJAS_BACKEND_METAL, "ojas_pow_bwd");
    assert!(
        !body.contains("2.0f * xv * gv"),
        "ojas_pow_bwd must not evaluate unscaled 2.0f * xv * gv"
    );
    assert!(
        body.contains("xv == 0.0f || gv == 0.0f"),
        "ojas_pow_bwd must short-circuit zero operands in the exponent == 2.0f branch"
    );
    assert!(
        body.contains("frexp(") && body.contains("ldexp("),
        "ojas_pow_bwd must use frexp/ldexp scaling to prevent intermediate overflow"
    );
    assert!(
        body.contains("ojas_pow_scalar(xv, exponent - 1.0f, st)"),
        "ojas_pow_bwd must preserve ojas_pow_scalar domain checks"
    );
    for required in [
        "[[buffer(0)]]",
        "[[buffer(1)]]",
        "[[buffer(2)]]",
        "[[buffer(3)]]",
        "[[buffer(4)]]",
        "[[buffer(5)]]",
        "ojas_flag(st, ST_IN)",
        "ojas_flag(st, ST_OUT)",
    ] {
        assert!(body.contains(required), "ojas_pow_bwd missing `{required}`");
    }
}

#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal_runtime {
    use std::path::Path;
    use std::sync::Arc;

    use ojas_core::pow_exact;
    use tessl::dispatch::{dispatch_1d, set_f32, set_gpu_buf_offset, set_u32};
    use tessl::runtime::GpuRuntime;
    use tessl::tensor::GpuBuffer;

    const ST_IN: usize = 0;
    const ST_OUT: usize = 1;
    const ST_WORDS: usize = 8;

    struct Runner {
        rt: Arc<GpuRuntime>,
    }

    impl Runner {
        fn open() -> Self {
            let rt = GpuRuntime::new().expect("a Metal device");
            let metallib = env!("OJAS_GATE_METALLIB");
            assert!(
                !metallib.is_empty(),
                "OJAS_GATE_METALLIB must be populated on macOS with the `metal` feature"
            );
            rt.add_metallib(Path::new(metallib)).expect("load ojas-metal metallib");
            Self { rt }
        }

        fn buf_f32(&self, data: &[f32]) -> GpuBuffer {
            let buf = self.rt.alloc_buffer(data.len().max(1) * 4).expect("alloc f32 buffer");
            {
                let mut map = buf.try_contents_f32().expect("map f32 buffer");
                map[..data.len()].copy_from_slice(data);
            }
            buf
        }

        fn buf_out(&self, n: usize) -> GpuBuffer {
            let buf = self.rt.alloc_buffer(n.max(1) * 4).expect("alloc out buffer");
            buf.try_contents_f32().expect("map out buffer").fill(0.0);
            buf
        }

        fn buf_status(&self) -> GpuBuffer {
            let buf = self.rt.alloc_buffer(ST_WORDS * 4).expect("alloc status buffer");
            buf.try_contents_u32().expect("map status buffer").fill(0);
            buf
        }

        fn read_f32(buf: &GpuBuffer, n: usize) -> Vec<f32> {
            buf.try_contents_f32().expect("map f32 buffer")[..n].to_vec()
        }

        fn read_status(buf: &GpuBuffer) -> (u32, u32) {
            let words = buf.try_contents_u32().expect("map status buffer");
            (words[ST_IN], words[ST_OUT])
        }

        fn div_bwd(&self, a: &[f32], b: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>, u32, u32) {
            let n = a.len();
            assert_eq!(b.len(), n);
            assert_eq!(g.len(), n);
            let ab = self.buf_f32(a);
            let bb = self.buf_f32(b);
            let gb = self.buf_f32(g);
            let ga = self.buf_out(n);
            let gbo = self.buf_out(n);
            let st = self.buf_status();
            let pipe = self.rt.pipeline("ojas_div_bwd").expect("ojas_div_bwd pipeline");
            dispatch_1d(&self.rt, &pipe, n, |bnd| {
                set_gpu_buf_offset(bnd, &ab, 0, 0);
                set_gpu_buf_offset(bnd, &bb, 0, 1);
                set_gpu_buf_offset(bnd, &gb, 0, 2);
                set_gpu_buf_offset(bnd, &ga, 0, 3);
                set_gpu_buf_offset(bnd, &gbo, 0, 4);
                set_u32(bnd, n as u32, 5);
                set_gpu_buf_offset(bnd, &st, 0, 6);
            })
            .expect("dispatch ojas_div_bwd");
            self.rt.synchronize().expect("synchronize");
            let (st_in, st_out) = Self::read_status(&st);
            (Self::read_f32(&ga, n), Self::read_f32(&gbo, n), st_in, st_out)
        }

        fn sqrt_bwd(&self, y: &[f32], g: &[f32]) -> (Vec<f32>, u32, u32) {
            let n = y.len();
            assert_eq!(g.len(), n);
            let yb = self.buf_f32(y);
            let gb = self.buf_f32(g);
            let out = self.buf_out(n);
            let st = self.buf_status();
            let pipe = self.rt.pipeline("ojas_sqrt_bwd").expect("ojas_sqrt_bwd pipeline");
            dispatch_1d(&self.rt, &pipe, n, |bnd| {
                set_gpu_buf_offset(bnd, &yb, 0, 0);
                set_gpu_buf_offset(bnd, &gb, 0, 1);
                set_gpu_buf_offset(bnd, &out, 0, 2);
                set_u32(bnd, n as u32, 3);
                set_gpu_buf_offset(bnd, &st, 0, 4);
            })
            .expect("dispatch ojas_sqrt_bwd");
            self.rt.synchronize().expect("synchronize");
            let (st_in, st_out) = Self::read_status(&st);
            (Self::read_f32(&out, n), st_in, st_out)
        }

        fn pow_bwd(&self, x: &[f32], g: &[f32], exponent: f32) -> (Vec<f32>, u32, u32) {
            let n = x.len();
            assert_eq!(g.len(), n);
            let xb = self.buf_f32(x);
            let gb = self.buf_f32(g);
            let out = self.buf_out(n);
            let st = self.buf_status();
            let pipe = self.rt.pipeline("ojas_pow_bwd").expect("ojas_pow_bwd pipeline");
            dispatch_1d(&self.rt, &pipe, n, |bnd| {
                set_gpu_buf_offset(bnd, &xb, 0, 0);
                set_gpu_buf_offset(bnd, &gb, 0, 1);
                set_gpu_buf_offset(bnd, &out, 0, 2);
                set_u32(bnd, n as u32, 3);
                set_f32(bnd, exponent, 4);
                set_gpu_buf_offset(bnd, &st, 0, 5);
            })
            .expect("dispatch ojas_pow_bwd");
            self.rt.synchronize().expect("synchronize");
            let (st_in, st_out) = Self::read_status(&st);
            (Self::read_f32(&out, n), st_in, st_out)
        }
    }

    /// CPU `f64` reference for `div_backward` (`ojas-cpu/src/math_ops.rs:146-153`).
    fn cpu_div_bwd(a: f32, b: f32, g: f32) -> (f32, f32) {
        if b == 0.0 {
            (f32::NAN, f32::NAN)
        } else {
            let bd = f64::from(b);
            let da = (f64::from(g) / bd) as f32;
            let db = (-f64::from(g) * f64::from(a) / (bd * bd)) as f32;
            (da, db)
        }
    }

    /// CPU `f64` reference for `sqrt_backward` (`ojas-cpu/src/math_ops.rs:222-226`).
    fn cpu_sqrt_bwd(y: f32, g: f32) -> f32 {
        if y <= 0.0 {
            f32::NAN
        } else {
            (f64::from(g) / (2.0 * f64::from(y))) as f32
        }
    }

    /// CPU `f64` reference for `pow_backward` (`ojas-cpu/src/math_ops.rs:184-193`).
    fn cpu_pow_bwd(x: f32, g: f32, exponent: f32) -> f32 {
        if exponent == 0.0 {
            0.0
        } else if exponent == 1.0 {
            g
        } else if exponent == 2.0 {
            (2.0 * f64::from(x) * f64::from(g)) as f32
        } else {
            let base = pow_exact(x, exponent - 1.0);
            (f64::from(g) * f64::from(exponent) * f64::from(base)) as f32
        }
    }

    fn ulp_diff(a: f32, b: f32) -> u32 {
        if a == 0.0 && b == 0.0 {
            return 0;
        }
        let ordered = |x: f32| -> u32 {
            let bits = x.to_bits();
            if (bits & 0x8000_0000) != 0 {
                !bits
            } else {
                bits ^ 0x8000_0000
            }
        };
        ordered(a).abs_diff(ordered(b))
    }

    fn assert_ulp_close(got: f32, want: f32, max_ulps: u32, ctx: &str) {
        assert!(got.is_finite(), "{ctx}: got non-finite {got} (want {want})");
        assert!(want.is_finite(), "{ctx}: reference non-finite {want}");
        let d = ulp_diff(got, want);
        assert!(
            d <= max_ulps,
            "{ctx}: got {got:e} ({:#010x}) want {want:e} ({:#010x}), ulp diff {d} > {max_ulps}",
            got.to_bits(),
            want.to_bits()
        );
    }

    fn assert_rel_close(got: f32, want: f32, rtol: f32, atol: f32, ctx: &str) {
        assert!(got.is_finite(), "{ctx}: got non-finite {got} (want {want})");
        assert!(want.is_finite(), "{ctx}: reference non-finite {want}");
        let diff = (f64::from(got) - f64::from(want)).abs();
        let tol = f64::from(atol) + f64::from(rtol) * f64::from(want).abs();
        assert!(
            diff <= tol,
            "{ctx}: got {got:e} want {want:e} (diff {diff:e} > tol {tol:e})"
        );
    }

    fn xorshift64(state: &mut u64) -> u64 {
        let mut s = *state;
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *state = s;
        s
    }

    fn rand_unit(state: &mut u64) -> f32 {
        let u = (xorshift64(state) >> 40) as f32 / (1u64 << 24) as f32;
        2.0 * u - 1.0
    }

    #[test]
    fn div_bwd_witness_cases_match_cpu_f64_without_spurious_st_out() {
        let r = Runner::open();
        let cases = [
            ("denom overflow |b|>sqrt(MAX)", 1e35_f32, 1e20_f32, 1.0_f32),
            ("denom underflow |b| small", 1e-23_f32, 1e-23_f32, 1e-23_f32),
            ("numer overflow -g*a", 1e25_f32, 1e10_f32, 1e20_f32),
        ];
        for (name, a, b, g) in cases {
            let (ga, gb, st_in, st_out) = r.div_bwd(&[a], &[b], &[g]);
            assert_eq!(st_in, 0, "{name}: unexpected ST_IN");
            assert_eq!(st_out, 0, "{name}: spurious ST_OUT");
            let (want_a, want_b) = cpu_div_bwd(a, b, g);
            assert_ulp_close(ga[0], want_a, 2, &format!("{name} ga"));
            assert_ulp_close(gb[0], want_b, 2, &format!("{name} gb"));
        }
    }

    #[test]
    fn sqrt_bwd_witness_cases_match_cpu_f64_without_spurious_st_out() {
        let r = Runner::open();
        let cases = [
            ("large y > MAX/2", 2e38_f32, 1e38_f32),
            ("small y < 1 with large g", 0.75_f32, 3e38_f32),
            ("unit boundary y = 1.0", 1.0_f32, 3e38_f32),
            ("half boundary y = 0.5", 0.5_f32, f32::MAX),
        ];
        for (name, y, g) in cases {
            let (out, st_in, st_out) = r.sqrt_bwd(&[y], &[g]);
            assert_eq!(st_in, 0, "{name}: unexpected ST_IN");
            assert_eq!(st_out, 0, "{name}: spurious ST_OUT");
            let want = cpu_sqrt_bwd(y, g);
            assert_ulp_close(out[0], want, 1, name);
        }
    }

    #[test]
    fn pow_bwd_witness_and_general_exponent_overflow_cases_match_cpu_f64() {
        let r = Runner::open();
        let cases = [
            ("exp=2 large x tiny g", 2e38_f32, 1e-10_f32, 2.0_f32),
            ("exp=2 large x zero g", 2e38_f32, 0.0_f32, 2.0_f32),
            ("exp=2 zero x large g", 0.0_f32, 2e38_f32, 2.0_f32),
            (
                "exp=3 g*e overflows while product is finite",
                1e-10_f32,
                2e38_f32,
                3.0_f32,
            ),
            (
                "exp=1.5 g*e overflows while product is finite",
                1e-20_f32,
                3e38_f32,
                1.5_f32,
            ),
            (
                "exp=-2 g*e overflows while product is finite",
                1e10_f32,
                2e38_f32,
                -2.0_f32,
            ),
            ("exp=0 returns zero", 2e38_f32, 2e38_f32, 0.0_f32),
            ("exp=1 returns g", 2e38_f32, -1.5_f32, 1.0_f32),
        ];
        for (name, x, g, e) in cases {
            let (out, st_in, st_out) = r.pow_bwd(&[x], &[g], e);
            assert_eq!(st_in, 0, "{name}: unexpected ST_IN");
            assert_eq!(st_out, 0, "{name}: spurious ST_OUT");
            let want = cpu_pow_bwd(x, g, e);
            assert_rel_close(out[0], want, 1e-5, 0.0, name);
        }
    }

    #[test]
    fn randomized_normal_inputs_match_cpu_f64_reference() {
        let r = Runner::open();
        let n = 4096;
        let mut seed = 0x5EED_F320_B0D0_0001_u64;

        // div_bwd
        let mut a = Vec::with_capacity(n);
        let mut b = Vec::with_capacity(n);
        let mut g = Vec::with_capacity(n);
        for _ in 0..n {
            a.push(rand_unit(&mut seed) * 10.0);
            let mut bv = rand_unit(&mut seed) * 10.0;
            if bv.abs() < 0.05 {
                bv = if bv < 0.0 { -0.5 } else { 0.5 };
            }
            b.push(bv);
            g.push(rand_unit(&mut seed) * 10.0);
        }
        let (ga, gb, st_in, st_out) = r.div_bwd(&a, &b, &g);
        assert_eq!((st_in, st_out), (0, 0), "div_bwd random clean inputs flagged status");
        for i in 0..n {
            let (wa, wb) = cpu_div_bwd(a[i], b[i], g[i]);
            assert_ulp_close(ga[i], wa, 2, &format!("div_bwd random ga[{i}]"));
            assert_ulp_close(gb[i], wb, 2, &format!("div_bwd random gb[{i}]"));
        }

        // sqrt_bwd
        let mut y = Vec::with_capacity(n);
        let mut gs = Vec::with_capacity(n);
        for _ in 0..n {
            let yv = (xorshift64(&mut seed) >> 40) as f32 / (1u64 << 24) as f32 * 50.0 + 1e-3;
            y.push(yv);
            gs.push(rand_unit(&mut seed) * 10.0);
        }
        let (out_s, st_in, st_out) = r.sqrt_bwd(&y, &gs);
        assert_eq!((st_in, st_out), (0, 0), "sqrt_bwd random clean inputs flagged status");
        for i in 0..n {
            let want = cpu_sqrt_bwd(y[i], gs[i]);
            assert_ulp_close(out_s[i], want, 1, &format!("sqrt_bwd random[{i}]"));
        }

        // pow_bwd across integer and fractional exponents
        let mut xp = Vec::with_capacity(n);
        let mut gp = Vec::with_capacity(n);
        for _ in 0..n {
            let xv = (xorshift64(&mut seed) >> 40) as f32 / (1u64 << 24) as f32 * 4.0 + 0.25;
            xp.push(xv);
            gp.push(rand_unit(&mut seed) * 10.0);
        }
        for e in [-2.0_f32, -0.5, 0.5, 1.5, 2.0, 3.0] {
            let (out_p, st_in, st_out) = r.pow_bwd(&xp, &gp, e);
            assert_eq!(
                (st_in, st_out),
                (0, 0),
                "pow_bwd(e={e}) random clean inputs flagged status"
            );
            for i in 0..n {
                let want = cpu_pow_bwd(xp[i], gp[i], e);
                assert_rel_close(out_p[i], want, 1e-5, 1e-6, &format!("pow_bwd(e={e})[{i}]"));
            }
        }
    }

    #[test]
    fn zero_gradient_cases_stay_finite_with_st_out_unset() {
        let r = Runner::open();

        // div_bwd: even when a / b overflows, g == 0 must produce finite 0 without ST_OUT.
        let (ga, gb, st_in, st_out) = r.div_bwd(&[1e38, 1e35, 0.0], &[1e-20, 1e20, 1e-30], &[0.0, 0.0, 0.0]);
        assert_eq!((st_in, st_out), (0, 0));
        for i in 0..3 {
            assert_eq!(ga[i], 0.0, "div_bwd zero-grad ga[{i}]");
            assert_eq!(gb[i], 0.0, "div_bwd zero-grad gb[{i}]");
        }

        // sqrt_bwd: g == 0 for both large and small y.
        let (out, st_in, st_out) = r.sqrt_bwd(&[2e38, 1e-38], &[0.0, 0.0]);
        assert_eq!((st_in, st_out), (0, 0));
        assert_eq!(out, vec![0.0, 0.0]);

        // pow_bwd: g == 0 with finite base for both e == 2 and general e.
        for e in [2.0_f32, 3.0, 0.5] {
            let (out, st_in, st_out) = r.pow_bwd(&[1e10, 0.5], &[0.0, 0.0], e);
            assert_eq!((st_in, st_out), (0, 0), "pow_bwd(e={e}) zero-grad");
            assert_eq!(out, vec![0.0, 0.0]);
        }
    }

    #[test]
    fn st_in_and_st_out_fault_contract_is_preserved() {
        let r = Runner::open();

        // ST_IN on NaN / Inf inputs across all three kernels.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (_, _, st_in, _) = r.div_bwd(&[bad], &[1.0], &[1.0]);
            assert_ne!(st_in, 0, "div_bwd must set ST_IN on a={bad}");
            let (_, _, st_in, _) = r.div_bwd(&[1.0], &[bad], &[1.0]);
            assert_ne!(st_in, 0, "div_bwd must set ST_IN on b={bad}");
            let (_, _, st_in, _) = r.div_bwd(&[1.0], &[1.0], &[bad]);
            assert_ne!(st_in, 0, "div_bwd must set ST_IN on g={bad}");

            let (_, st_in, _) = r.sqrt_bwd(&[bad], &[1.0]);
            assert_ne!(st_in, 0, "sqrt_bwd must set ST_IN on y={bad}");
            let (_, st_in, _) = r.sqrt_bwd(&[1.0], &[bad]);
            assert_ne!(st_in, 0, "sqrt_bwd must set ST_IN on g={bad}");

            let (_, st_in, _) = r.pow_bwd(&[bad], &[1.0], 2.0);
            assert_ne!(st_in, 0, "pow_bwd must set ST_IN on x={bad}");
            let (_, st_in, _) = r.pow_bwd(&[1.0], &[bad], 2.0);
            assert_ne!(st_in, 0, "pow_bwd must set ST_IN on g={bad}");
        }

        // ST_OUT on domain violations.
        let (_, _, st_in, st_out) = r.div_bwd(&[1.0], &[0.0], &[1.0]);
        assert_eq!(st_in, 0);
        assert_ne!(st_out, 0, "div_bwd must set ST_OUT on b == 0");

        for bad_y in [0.0_f32, -1.0_f32] {
            let (_, st_in, st_out) = r.sqrt_bwd(&[bad_y], &[1.0]);
            assert_eq!(st_in, 0);
            assert_ne!(st_out, 0, "sqrt_bwd must set ST_OUT on y={bad_y}");
        }

        // pow_bwd domain violations must still fire even when g == 0.
        for (x, g, e, label) in [
            (-1.0_f32, 1.0_f32, 1.5_f32, "negative x with fractional e-1"),
            (-1.0_f32, 0.0_f32, 1.5_f32, "negative x with fractional e-1 and g=0"),
            (0.0_f32, 1.0_f32, 0.5_f32, "zero x with negative e-1"),
            (0.0_f32, 0.0_f32, 0.5_f32, "zero x with negative e-1 and g=0"),
        ] {
            let (_, st_in, st_out) = r.pow_bwd(&[x], &[g], e);
            assert_eq!(st_in, 0, "pow_bwd {label}: unexpected ST_IN");
            assert_ne!(st_out, 0, "pow_bwd {label}: must set ST_OUT");
        }

        // ST_OUT on genuine final-output overflow.
        let (_, _, st_in, st_out) = r.div_bwd(&[1.0], &[1e-10], &[1e38]);
        assert_eq!(st_in, 0);
        assert_ne!(st_out, 0, "div_bwd must set ST_OUT on genuine final overflow");

        let (_, st_in, st_out) = r.sqrt_bwd(&[1e-38], &[1e10]);
        assert_eq!(st_in, 0);
        assert_ne!(st_out, 0, "sqrt_bwd must set ST_OUT on genuine final overflow");

        for (x, g, e, label) in [
            (2e38_f32, 2.0_f32, 2.0_f32, "exp=2 genuine overflow"),
            (1e20_f32, 1.0_f32, 3.0_f32, "exp=3 base overflow"),
            (1e10_f32, 1e25_f32, 3.0_f32, "exp=3 product overflow"),
        ] {
            let (_, st_in, st_out) = r.pow_bwd(&[x], &[g], e);
            assert_eq!(st_in, 0, "pow_bwd {label}: unexpected ST_IN");
            assert_ne!(st_out, 0, "pow_bwd {label}: must set ST_OUT");
        }
    }
}
