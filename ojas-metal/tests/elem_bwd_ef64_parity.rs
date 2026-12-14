//! Numerical and fault-status parity for `ojas_div_bwd`, `ojas_pow_bwd`, and
//! `ojas_sqrt_bwd` using `ojas_ef64` extended-range double-float intermediates.
//!
//! Dispatches the compiled kernels from `OJAS_GATE_METALLIB` directly on
//! `tessl::runtime::GpuRuntime` (following `adamw_msl_parity.rs`) and compares
//! every output element and `ST_IN`/`ST_OUT` status word against the CPU `f64`
//! reference formulas in `ojas-cpu/src/math_ops.rs`.

#![cfg(all(target_os = "macos", feature = "metal"))]

use std::path::Path;
use std::sync::Arc;

use tessl::dispatch::{dispatch_1d, set_f32, set_gpu_buf_offset, set_u32};
use tessl::runtime::GpuRuntime;
use tessl::tensor::GpuBuffer;

const ST_IN: usize = 0;
const ST_OUT: usize = 1;
const ST_WORDS: usize = 8;

struct KernelRunner {
    rt: Arc<GpuRuntime>,
}

impl KernelRunner {
    fn open() -> Self {
        let rt = GpuRuntime::new().expect("a Metal device");
        let lib = env!("OJAS_GATE_METALLIB");
        assert!(!lib.is_empty(), "OJAS_GATE_METALLIB must be set on macOS");
        rt.add_metallib(Path::new(lib)).expect("load ojas-metal metallib");
        Self { rt }
    }

    fn buf_f32(&self, data: &[f32]) -> GpuBuffer {
        let buf = self
            .rt
            .alloc_buffer(data.len().max(1) * 4)
            .expect("allocate f32 buffer");
        {
            let mut map = buf.try_contents_f32().expect("map f32 buffer");
            map[..data.len()].copy_from_slice(data);
        }
        buf
    }

    fn buf_zeros_f32(&self, n: usize) -> GpuBuffer {
        let buf = self.rt.alloc_buffer(n.max(1) * 4).expect("allocate output buffer");
        buf.try_contents_f32().expect("map output buffer")[..n].fill(0.0);
        buf
    }

    fn status_buf(&self) -> GpuBuffer {
        let buf = self.rt.alloc_buffer(ST_WORDS * 4).expect("allocate status buffer");
        buf.try_contents_u32().expect("map status buffer")[..ST_WORDS].fill(0);
        buf
    }

    fn read_f32(buf: &GpuBuffer, n: usize) -> Vec<f32> {
        buf.try_contents_f32().expect("map f32 buffer")[..n].to_vec()
    }

    fn read_status(buf: &GpuBuffer) -> (bool, bool) {
        let words = buf.try_contents_u32().expect("map status buffer");
        (words[ST_IN] != 0, words[ST_OUT] != 0)
    }

    fn div_bwd(&self, a: &[f32], b: &[f32], g: &[f32]) -> (Vec<f32>, Vec<f32>, bool, bool) {
        let n = a.len();
        assert_eq!(b.len(), n);
        assert_eq!(g.len(), n);
        let (ab, bb, gb) = (self.buf_f32(a), self.buf_f32(b), self.buf_f32(g));
        let (ga, gb_out) = (self.buf_zeros_f32(n), self.buf_zeros_f32(n));
        let st = self.status_buf();
        let pipe = self.rt.pipeline("ojas_div_bwd").expect("ojas_div_bwd");
        dispatch_1d(&self.rt, &pipe, n, |bnd| {
            set_gpu_buf_offset(bnd, &ab, 0, 0);
            set_gpu_buf_offset(bnd, &bb, 0, 1);
            set_gpu_buf_offset(bnd, &gb, 0, 2);
            set_gpu_buf_offset(bnd, &ga, 0, 3);
            set_gpu_buf_offset(bnd, &gb_out, 0, 4);
            set_u32(bnd, n as u32, 5);
            set_gpu_buf_offset(bnd, &st, 0, 6);
        })
        .expect("dispatch ojas_div_bwd");
        self.rt.synchronize().expect("synchronize");
        let (st_in, st_out) = Self::read_status(&st);
        (Self::read_f32(&ga, n), Self::read_f32(&gb_out, n), st_in, st_out)
    }

    fn pow_bwd(&self, x: &[f32], g: &[f32], exponent: f32) -> (Vec<f32>, bool, bool) {
        let n = x.len();
        assert_eq!(g.len(), n);
        let (xb, gb) = (self.buf_f32(x), self.buf_f32(g));
        let out = self.buf_zeros_f32(n);
        let st = self.status_buf();
        let pipe = self.rt.pipeline("ojas_pow_bwd").expect("ojas_pow_bwd");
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

    fn sqrt_bwd(&self, y: &[f32], g: &[f32]) -> (Vec<f32>, bool, bool) {
        let n = y.len();
        assert_eq!(g.len(), n);
        let (yb, gb) = (self.buf_f32(y), self.buf_f32(g));
        let out = self.buf_zeros_f32(n);
        let st = self.status_buf();
        let pipe = self.rt.pipeline("ojas_sqrt_bwd").expect("ojas_sqrt_bwd");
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
}

/// CPU `f64` reference for `div_backward` (`ojas-cpu/src/math_ops.rs:145-152`).
fn cpu_div_bwd(a: f32, b: f32, g: f32) -> (f32, f32, bool, bool) {
    if !a.is_finite() || !b.is_finite() || !g.is_finite() {
        return (0.0, 0.0, true, false);
    }
    if b == 0.0 {
        return (f32::NAN, f32::NAN, false, true);
    }
    let yd = f64::from(b);
    let da = (f64::from(g) / yd) as f32;
    let db = (-f64::from(g) * f64::from(a) / (yd * yd)) as f32;
    let st_out = !da.is_finite() || !db.is_finite();
    (da, db, false, st_out)
}

/// Self-contained `f64` power reference matching `ojas-cpu`'s `pow_backward`
/// base semantics without depending on `ojas_core::pow_exact`.
fn pow_ref(x: f32, p: f32) -> f32 {
    if !x.is_finite() || !p.is_finite() {
        return f32::NAN;
    }
    if p == 0.0 {
        return 1.0;
    }
    if p == 1.0 {
        return x;
    }
    if p == 2.0 {
        let xd = f64::from(x);
        return (xd * xd) as f32;
    }
    if x == 0.0 {
        return if p > 0.0 { 0.0 } else { f32::INFINITY };
    }
    if x < 0.0 {
        let pd = f64::from(p);
        let trunc = pd.trunc();
        if pd != trunc {
            return f32::NAN;
        }
        let mag = (-f64::from(x)).powf(pd);
        let odd = pd.abs() < 16_777_216.0 && (trunc as i64).rem_euclid(2) == 1;
        return (if odd { -mag } else { mag }) as f32;
    }
    f64::from(x).powf(f64::from(p)) as f32
}

/// CPU `f64` reference for `pow_backward` (`ojas-cpu/src/math_ops.rs:182-193`).
fn cpu_pow_bwd(x: f32, g: f32, exponent: f32) -> (f32, bool, bool) {
    if !x.is_finite() || !g.is_finite() {
        return (0.0, true, false);
    }
    let r = if exponent == 0.0 {
        0.0
    } else if exponent == 1.0 {
        g
    } else if exponent == 2.0 {
        (2.0 * f64::from(x) * f64::from(g)) as f32
    } else {
        let base = pow_ref(x, exponent - 1.0);
        (f64::from(g) * f64::from(exponent) * f64::from(base)) as f32
    };
    (r, false, !r.is_finite())
}

/// CPU `f64` reference for `sqrt_backward` (`ojas-cpu/src/math_ops.rs:220-226`).
fn cpu_sqrt_bwd(y: f32, g: f32) -> (f32, bool, bool) {
    if !y.is_finite() || !g.is_finite() {
        return (0.0, true, false);
    }
    if y <= 0.0 {
        return (f32::NAN, false, true);
    }
    let r = (f64::from(g) / (2.0 * f64::from(y))) as f32;
    (r, false, !r.is_finite())
}

fn ulp_dist(a: f32, b: f32) -> u32 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let mut ia = a.to_bits() as i32;
    let mut ib = b.to_bits() as i32;
    if ia < 0 {
        ia = (0x8000_0000_u32 as i32).wrapping_sub(ia);
    }
    if ib < 0 {
        ib = (0x8000_0000_u32 as i32).wrapping_sub(ib);
    }
    (i64::from(ia) - i64::from(ib)).unsigned_abs() as u32
}

fn assert_within_ulps(label: &str, got: f32, want: f32, max_ulps: u32) {
    assert!(
        got.is_finite() && want.is_finite(),
        "{label}: expected finite values, got={got:?} want={want:?}"
    );
    let ulps = ulp_dist(got, want);
    assert!(
        ulps <= max_ulps,
        "{label}: got={got:e} (0x{:08x}) want={want:e} (0x{:08x}) ulp_dist={ulps} (max {max_ulps})",
        got.to_bits(),
        want.to_bits()
    );
    if want == 0.0 {
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{label}: signed zero mismatch got=0x{:08x} want=0x{:08x}",
            got.to_bits(),
            want.to_bits()
        );
    }
}

fn assert_within_1_ulp(label: &str, got: f32, want: f32) {
    assert_within_ulps(label, got, want, 1);
}

fn assert_value_parity(label: &str, got: f32, want: f32) {
    if want.is_nan() {
        assert!(got.is_nan(), "{label}: expected NaN, got={got:?}");
    } else if want.is_infinite() {
        assert!(
            got.is_infinite() && got.is_sign_positive() == want.is_sign_positive(),
            "{label}: expected {want:?}, got={got:?}"
        );
    } else {
        assert_within_1_ulp(label, got, want);
    }
}

fn is_pow_domain_violation(x: f32, exponent: f32) -> bool {
    if exponent == 0.0 || exponent == 1.0 || exponent == 2.0 {
        return false;
    }
    let e = exponent - 1.0;
    (x == 0.0 && e < 0.0) || (x < 0.0 && e.floor() != e)
}

fn assert_div_case(runner: &KernelRunner, label: &str, a: f32, b: f32, g: f32) {
    let (ga, gb, got_in, got_out) = runner.div_bwd(&[a], &[b], &[g]);
    let (ref_a, ref_b, want_in, want_out) = cpu_div_bwd(a, b, g);
    assert_eq!(
        got_in, want_in,
        "div_bwd {label} (a={a:e}, b={b:e}, g={g:e}): ST_IN mismatch"
    );
    if want_in {
        return;
    }
    assert_eq!(
        got_out, want_out,
        "div_bwd {label} (a={a:e}, b={b:e}, g={g:e}): ST_OUT mismatch (got ga={:e}, gb={:e}; ref ga={ref_a:e}, gb={ref_b:e})",
        ga[0], gb[0]
    );
    // Domain violation (b == 0) returns 0.0f early with ST_OUT on Metal; genuine
    // overflow cases must match the non-finite IEEE-754 value as well.
    if b != 0.0 {
        assert_value_parity(&format!("div_bwd {label} ga"), ga[0], ref_a);
        assert_value_parity(&format!("div_bwd {label} gb"), gb[0], ref_b);
    }
}

fn assert_pow_case(runner: &KernelRunner, label: &str, x: f32, g: f32, exponent: f32) {
    let (out, got_in, got_out) = runner.pow_bwd(&[x], &[g], exponent);
    let (ref_out, want_in, want_out) = cpu_pow_bwd(x, g, exponent);
    assert_eq!(
        got_in, want_in,
        "pow_bwd {label} (x={x:e}, g={g:e}, e={exponent:e}): ST_IN mismatch"
    );
    if want_in {
        return;
    }
    assert_eq!(
        got_out, want_out,
        "pow_bwd {label} (x={x:e}, g={g:e}, e={exponent:e}): ST_OUT mismatch (got={:e}, ref={ref_out:e})",
        out[0]
    );
    if !is_pow_domain_violation(x, exponent) {
        assert_value_parity(&format!("pow_bwd {label}"), out[0], ref_out);
    }
}

fn assert_sqrt_case(runner: &KernelRunner, label: &str, y: f32, g: f32) {
    let (out, got_in, got_out) = runner.sqrt_bwd(&[y], &[g]);
    let (ref_out, want_in, want_out) = cpu_sqrt_bwd(y, g);
    assert_eq!(got_in, want_in, "sqrt_bwd {label} (y={y:e}, g={g:e}): ST_IN mismatch");
    if want_in {
        return;
    }
    assert_eq!(
        got_out, want_out,
        "sqrt_bwd {label} (y={y:e}, g={g:e}): ST_OUT mismatch (got={:e}, ref={ref_out:e})",
        out[0]
    );
    if y > 0.0 {
        assert_value_parity(&format!("sqrt_bwd {label}"), out[0], ref_out);
    }
}

#[test]
fn div_bwd_witness_and_extreme_cross_scale_parity() {
    let runner = KernelRunner::open();
    // Intermediate b*b overflow that previously silently zeroed gb.
    assert_div_case(&runner, "b_sq_overflow_1e25", 1e38, 1e25, 1e20);
    assert_div_case(&runner, "b_sq_overflow_unit", 1e20, 1e20, 1e20);
    // Simultaneous numerator and denominator overflow (-g*a and b*b both > f32::MAX).
    assert_div_case(&runner, "both_overflow", 1e30, 1e30, 1e30);
    // Simultaneous numerator and denominator underflow (-g*a and b*b both -> 0 in f32).
    assert_div_case(&runner, "both_underflow", 1e-30, 1e-25, 1e-20);

    // Extreme cross-scale case: ra = gv / bv underflows to 0.0f in f32 while
    // rb = (-gv * av) / (bv * bv) = -1e-32 is finite.
    let (ga, gb, st_in, st_out) = runner.div_bwd(&[1e38], &[1e20], &[1e-30]);
    assert!(!st_in, "extreme cross-scale must not set ST_IN");
    assert!(!st_out, "extreme cross-scale must not set ST_OUT");
    assert_eq!(ga[0], 0.0);
    assert_within_1_ulp("extreme_cross_scale gb", gb[0], -1e-32_f32);
}

#[test]
fn sqrt_bwd_witness_parity() {
    let runner = KernelRunner::open();
    // y > f32::MAX / 2 overflows 2.0f * yv in f32 and previously silently wrote 0.0f.
    assert_sqrt_case(&runner, "two_y_overflow_half", 2.0e38, 2.0e38);
    assert_sqrt_case(&runner, "two_y_overflow_f32_max", f32::MAX, f32::MAX);
    assert_sqrt_case(&runner, "two_y_overflow_small_g", f32::MAX, 1.0);
}

#[test]
fn pow_bwd_witness_parity() {
    let runner = KernelRunner::open();
    // exponent == 2.0: 2.0f * xv overflows f32 while 2 * x * g is finite.
    assert_pow_case(&runner, "e2_two_x_overflow", 2.0e38, 0.25, 2.0);
    assert_pow_case(&runner, "e2_f32_max_quarter", f32::MAX, 0.25, 2.0);
    // general exponent: gv * exponent overflows f32 while gv * exponent * x^(e-1) is finite.
    assert_pow_case(&runner, "e3_ge_overflow", 0.5, 2.0e38, 3.0);
    assert_pow_case(&runner, "e3_ge_overflow_subnormal_base", 1e-20, 2.0e38, 3.0);
    // Special exponent branches.
    assert_pow_case(&runner, "e0", 1e38, 1e38, 0.0);
    assert_pow_case(&runner, "e1", 1e38, -1e38, 1.0);
}

#[test]
fn signed_zeros_and_subnormals_parity() {
    let runner = KernelRunner::open();
    let min_sub = f32::from_bits(1);
    let half_min_norm = f32::MIN_POSITIVE * 0.5;

    assert_div_case(&runner, "pos_zero_a", 0.0, 2.0, 3.0);
    assert_div_case(&runner, "neg_zero_a", -0.0, 2.0, 3.0);
    assert_div_case(&runner, "pos_zero_g", 2.0, 3.0, 0.0);
    assert_div_case(&runner, "neg_zero_g", 2.0, 3.0, -0.0);
    assert_div_case(&runner, "subnormal_all", min_sub, min_sub, min_sub);
    assert_div_case(&runner, "subnormal_large_mix", f32::MAX, half_min_norm, min_sub);

    assert_sqrt_case(&runner, "pos_zero_g", 2.0e38, 0.0);
    assert_sqrt_case(&runner, "neg_zero_g", 2.0e38, -0.0);
    assert_sqrt_case(&runner, "subnormal_y", min_sub, f32::from_bits(2));

    assert_pow_case(&runner, "e2_neg_zero_x", -0.0, 1.0, 2.0);
    assert_pow_case(&runner, "e2_neg_zero_g", 1.0, -0.0, 2.0);
    assert_pow_case(&runner, "e2_subnormal_x_large_g", min_sub, f32::MAX, 2.0);
    assert_pow_case(&runner, "e3_neg_zero_g", 2.0, -0.0, 3.0);
}

#[test]
fn fault_status_parity_st_in_and_st_out() {
    let runner = KernelRunner::open();

    // ST_IN on non-finite inputs.
    assert_div_case(&runner, "nan_a", f32::NAN, 1.0, 1.0);
    assert_div_case(&runner, "inf_b", 1.0, f32::INFINITY, 1.0);
    assert_div_case(&runner, "neg_inf_g", 1.0, 1.0, f32::NEG_INFINITY);
    assert_sqrt_case(&runner, "nan_y", f32::NAN, 1.0);
    assert_sqrt_case(&runner, "inf_g", 1.0, f32::INFINITY);
    assert_pow_case(&runner, "nan_x", f32::NAN, 1.0, 2.0);
    assert_pow_case(&runner, "inf_g", 1.0, f32::INFINITY, 3.0);

    // ST_OUT on domain violations.
    assert_div_case(&runner, "zero_b", 1.0, 0.0, 1.0);
    assert_div_case(&runner, "neg_zero_b", 1.0, -0.0, 1.0);
    assert_sqrt_case(&runner, "zero_y", 0.0, 1.0);
    assert_sqrt_case(&runner, "neg_y", -1.0, 1.0);
    assert_pow_case(&runner, "domain_neg_frac", -2.0, 1.0, 1.5);
    assert_pow_case(&runner, "domain_zero_neg_exp", 0.0, 1.0, 0.5);

    // ST_OUT on genuine final-output overflow (and overflowing pow base with negative/zero g).
    assert_div_case(&runner, "true_overflow", 1e38, 1e-20, 1e38);
    assert_sqrt_case(&runner, "true_overflow", 1e-38, 1e38);
    assert_pow_case(&runner, "e2_true_overflow", f32::MAX, 1.0, 2.0);
    assert_pow_case(&runner, "e3_true_overflow", 1.0, 2.0e38, 3.0);
    assert_pow_case(&runner, "e3_base_overflow_neg_g", 1e30, -1.0, 3.0);
    assert_pow_case(&runner, "e3_base_overflow_zero_g", 1e30, 0.0, 3.0);
}

#[test]
fn full_exponent_range_sweep_parity() {
    let runner = KernelRunner::open();
    let mut state = 0x5EED_CAFE_BABE_1234_u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut next_f32 = |positive_only: bool| -> f32 {
        let r = next_u64();
        let exp = -149 + ((r & 0xffff) % 277) as i32; // [-149, 127]
        let mant = ((r >> 16) & 0x007f_ffff) as u32;
        let mag_bits = if exp < -126 {
            let shift = (exp + 149) as u32;
            let sub = (mant & ((1u32 << shift) - 1)) | (1u32 << shift);
            sub.max(1)
        } else {
            (((exp + 127) as u32) << 23) | mant
        };
        let sign = if !positive_only && ((r >> 40) & 1) != 0 {
            0x8000_0000_u32
        } else {
            0
        };
        f32::from_bits(sign | mag_bits)
    };

    // Compact clean finite div_bwd cases into one dispatch.
    let (mut da, mut db, mut dg, mut ref_ga, mut ref_gb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for _ in 0..4096 {
        let (a, b, g) = (next_f32(false), next_f32(false), next_f32(false));
        let (ra, rb, st_in, st_out) = cpu_div_bwd(a, b, g);
        if !st_in && !st_out {
            da.push(a);
            db.push(b);
            dg.push(g);
            ref_ga.push(ra);
            ref_gb.push(rb);
        }
    }
    let (got_ga, got_gb, st_in, st_out) = runner.div_bwd(&da, &db, &dg);
    assert!(!st_in && !st_out, "clean div_bwd sweep must not fault");
    for i in 0..da.len() {
        assert_within_1_ulp(&format!("div_bwd sweep[{i}] ga"), got_ga[i], ref_ga[i]);
        assert_within_1_ulp(&format!("div_bwd sweep[{i}] gb"), got_gb[i], ref_gb[i]);
    }

    // Compact clean finite sqrt_bwd cases into one dispatch.
    let (mut sy, mut sg, mut ref_s) = (Vec::new(), Vec::new(), Vec::new());
    for _ in 0..4096 {
        let (y, g) = (next_f32(true), next_f32(false));
        let (r, st_in, st_out) = cpu_sqrt_bwd(y, g);
        if !st_in && !st_out {
            sy.push(y);
            sg.push(g);
            ref_s.push(r);
        }
    }
    let (got_s, st_in, st_out) = runner.sqrt_bwd(&sy, &sg);
    assert!(!st_in && !st_out, "clean sqrt_bwd sweep must not fault");
    for i in 0..sy.len() {
        assert_within_1_ulp(&format!("sqrt_bwd sweep[{i}]"), got_s[i], ref_s[i]);
    }

    // Compact clean finite pow_bwd cases per exponent into one dispatch each.
    for exponent in [2.0_f32, 3.0, 0.5, -1.0] {
        let (mut px, mut pg, mut ref_p) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..2048 {
            let x = next_f32(exponent == 0.5);
            let g = next_f32(false);
            let (r, st_in, st_out) = cpu_pow_bwd(x, g, exponent);
            if !st_in && !st_out {
                px.push(x);
                pg.push(g);
                ref_p.push(r);
            }
        }
        let (got_p, st_in, st_out) = runner.pow_bwd(&px, &pg, exponent);
        assert!(!st_in && !st_out, "clean pow_bwd(e={exponent}) sweep must not fault");
        let max_ulps = if exponent == 2.0 || exponent == 3.0 { 1 } else { 16 };
        for i in 0..px.len() {
            assert_within_ulps(
                &format!("pow_bwd(e={exponent}) sweep[{i}]"),
                got_p[i],
                ref_p[i],
                max_ulps,
            );
        }
    }
}
