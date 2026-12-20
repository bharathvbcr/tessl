//! Extreme-range parity of the Metal `div`, `pow` and `sqrt` backward ops and
//! the MSE, L1 and Huber losses against `CpuBackend`, on the boundary witnesses
//! PRs #45, #57, #63 and #64 wrote for the hand-written `ojas_{div,pow,sqrt}_bwd`
//! and `ojas_reg_loss_*` kernels. Those kernels are gone (the ops dispatch the
//! kernelgen `ojas_gen_*` kernels), so the witnesses run here through the
//! backend, one case per call, so a fault in one case cannot hide another.
//!
//! The contract per case: where the CPU reference returns a value, Metal
//! returns the same value within 2 ulp (signed zeros by sign; the losses, which
//! reduce in another order, within a stated relative tolerance); where the CPU
//! reference refuses, Metal records a deferred fault that the next `sync`
//! reports.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{BackendCore, BackendFloat, BackendModule, OjasError, Tensor};
use ojas_metal::MetalBackend;

const MIN_SUB: f32 = f32::from_bits(1);

fn ulp_distance(a: f32, b: f32) -> u32 {
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let ordered = |x: f32| -> i64 {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            0x8000_0000_u32 as i64 - (bits as u32 as i64)
        } else {
            bits as i64
        }
    };
    (ordered(a) - ordered(b)).unsigned_abs() as u32
}

fn same_value(what: &str, got: f32, want: f32, rel: Option<f32>) -> Result<(), String> {
    let same = if let Some(rel) = rel {
        (got - want).abs() <= rel * want.abs() && (want != 0.0 || got == 0.0)
    } else if want == 0.0 {
        got == 0.0 && got.is_sign_negative() == want.is_sign_negative()
    } else {
        ulp_distance(got, want) <= 2
    };
    if same {
        Ok(())
    } else {
        Err(format!("{what}: got {got:e}, want {want:e}"))
    }
}

fn scalar(v: f32) -> Tensor {
    host(&[v], &[1])
}

/// Runs one case on both backends: values must match where the CPU returns
/// one, and Metal must report a deferred fault where the CPU refuses. A
/// mismatch is returned, not raised, so one test reports every failing case.
fn check<F, G>(m: &MetalBackend, what: &str, rel: Option<f32>, cpu: F, metal: G) -> Result<(), String>
where
    F: FnOnce() -> Result<Vec<f32>, OjasError>,
    G: FnOnce() -> Result<Vec<f32>, OjasError>,
{
    match cpu() {
        Ok(want) => {
            let got = ok(what, metal());
            if let Err(e) = m.sync() {
                assert!(m.sync().is_ok(), "{what}: a fault is reported once");
                return Err(format!("{what}: CPU returned {want:?} but Metal faulted: {e:?}"));
            }
            assert_eq!(got.len(), want.len(), "{what}: arity");
            for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
                same_value(&format!("{what}[{i}]"), g, w, rel)?;
            }
            Ok(())
        }
        Err(cpu_err) => {
            let r = metal();
            let synced = m.sync();
            assert!(m.sync().is_ok(), "{what}: a fault is reported once");
            if r.is_err() || synced.is_err() {
                Ok(())
            } else {
                Err(format!(
                    "{what}: CPU refused ({cpu_err:?}) but Metal returned {r:?} with a clean sync"
                ))
            }
        }
    }
}

fn report(what: &str, failures: Vec<String>) {
    assert!(
        failures.is_empty(),
        "{what}: {} case(s) diverge from CpuBackend:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

fn div_cases(cases: &[(f32, f32, f32)]) -> Vec<String> {
    let m = metal();
    let c = cpu();
    let pair = |r: Result<(Tensor, Tensor), OjasError>| -> Result<Vec<f32>, OjasError> {
        let (ga, gb) = r?;
        Ok(vec![down(&ga)[0], down(&gb)[0]])
    };
    let mut failures = Vec::new();
    for &(a, b, g) in cases {
        let what = format!("div_backward(a={a:e}, b={b:e}, g={g:e})");
        failures.extend(
            check(
                &m,
                &what,
                None,
                || pair(c.div_backward(&scalar(a), &scalar(b), &scalar(g))),
                || pair(m.div_backward(&up(&m, &scalar(a)), &up(&m, &scalar(b)), &up(&m, &scalar(g)))),
            )
            .err(),
        );
    }
    failures
}

fn sqrt_cases(cases: &[(f32, f32)]) -> Vec<String> {
    let m = metal();
    let c = cpu();
    let mut failures = Vec::new();
    for &(y, g) in cases {
        let what = format!("sqrt_backward(y={y:e}, g={g:e})");
        failures.extend(
            check(
                &m,
                &what,
                None,
                || Ok(down(&c.sqrt_backward(&scalar(y), &scalar(g))?)),
                || Ok(down(&m.sqrt_backward(&up(&m, &scalar(y)), &up(&m, &scalar(g)))?)),
            )
            .err(),
        );
    }
    failures
}

fn pow_cases(cases: &[(f32, f32, f32)]) -> Vec<String> {
    let m = metal();
    let c = cpu();
    let mut failures = Vec::new();
    for &(x, g, p) in cases {
        let what = format!("pow_backward(x={x:e}, g={g:e}, p={p:e})");
        failures.extend(
            check(
                &m,
                &what,
                None,
                || Ok(down(&c.pow_backward(&scalar(x), &scalar(g), p)?)),
                || Ok(down(&m.pow_backward(&up(&m, &scalar(x)), &up(&m, &scalar(g)), p)?)),
            )
            .err(),
        );
    }
    failures
}

#[test]
fn div_backward_matches_cpu_on_extreme_and_boundary_witnesses() {
    report(
        "div_backward",
        div_cases(&[
            (1e20, 1e20, 1e20),
            (1e30, 1e30, 1e30),
            (f32::MAX, f32::MAX, f32::MAX),
            (1e-25, 1e-25, 1e-25),
            (f32::MIN_POSITIVE, f32::MIN_POSITIVE, f32::MIN_POSITIVE),
            (1e25, 1e18, 1e25),
            (-3.0e38, 1.5e19, 2.0),
            (0.0, 3.0, 1.0),
            (-0.0, 3.0, 1.0),
            (1.0, 3.0, -0.0),
            (1.0, 0.0, 1.0),
            (1e20, 1e-20, 1.0),
        ]),
    );
}

#[test]
fn sqrt_backward_matches_cpu_on_extreme_and_boundary_witnesses() {
    report(
        "sqrt_backward",
        sqrt_cases(&[
            (2.5e38, 1e38),
            (f32::MAX, f32::MAX),
            (0.75, f32::MAX),
            (0.5, MIN_SUB),
            (1.0, -0.0),
            (0.0, 1.0),
            (-1.0, 1.0),
            (0.25, f32::MAX),
        ]),
    );
}

#[test]
fn pow_backward_matches_cpu_on_extreme_and_boundary_witnesses() {
    report(
        "pow_backward",
        pow_cases(&[
            (2.0, 0.25, 2.5e38),
            (2.0, 0.25, f32::MAX),
            (1e38, 0.0625, 5.0),
            (2.0, 0.5, MIN_SUB),
            (1e19, 1.0, 2.0),
            (1e-20, 1.0, 2.0),
            (3.0, 1e-30, 4.0),
            (0.0, 1.0, 2.0),
            (0.0, 1.0, 0.5),
            (-2.0, 1.0, 0.5),
            (2.0, f32::MAX, 1.5),
        ]),
    );
}

/// A subnormal as a flush-to-zero device reads or writes it: `+0` or `-0`.
fn ftz(x: f32) -> f32 {
    if x.is_subnormal() {
        0.0f32.copysign(x)
    } else {
        x
    }
}

fn ftz_all(xs: Vec<f32>) -> Vec<f32> {
    xs.into_iter().map(ftz).collect()
}

/// Subnormal operands and results. MetalBackend declares
/// `SubnormalMode::FlushToZero` (the Apple GPU flushes them), so the
/// reference here is CpuBackend on flushed operands with its result flushed:
/// `div_backward(1e-45, 1e-45, 1e-45)` and `sqrt_backward(1e-45, 1e-45)` are
/// the zero-divisor refusals, and the MSE of 5000 values of 1e-20 against
/// zeros (the subnormal 1e-40 on the CPU) is 0. This replaces the PR #45 and
/// #57 subnormal witnesses, which held the hand-written `ojas_{div,sqrt}_bwd`
/// kernels that PR #75 removed to CpuBackend's unflushed values.
#[test]
fn subnormal_operands_and_results_follow_the_declared_flush_to_zero() {
    let m = metal();
    let c = cpu();
    assert_eq!(m.capabilities().subnormals, ojas_core::SubnormalMode::FlushToZero);
    let mut failures = Vec::new();

    let (a, b, g) = (MIN_SUB, MIN_SUB, MIN_SUB);
    failures.extend(
        check(
            &m,
            "div_backward(subnormal a, b, g)",
            None,
            || {
                let (ga, gb) = c.div_backward(&scalar(ftz(a)), &scalar(ftz(b)), &scalar(ftz(g)))?;
                Ok(ftz_all(vec![down(&ga)[0], down(&gb)[0]]))
            },
            || {
                let (ga, gb) = m.div_backward(&up(&m, &scalar(a)), &up(&m, &scalar(b)), &up(&m, &scalar(g)))?;
                Ok(vec![down(&ga)[0], down(&gb)[0]])
            },
        )
        .err(),
    );

    let (y, gy) = (MIN_SUB, MIN_SUB);
    failures.extend(
        check(
            &m,
            "sqrt_backward(subnormal y, g)",
            None,
            || Ok(ftz_all(down(&c.sqrt_backward(&scalar(ftz(y)), &scalar(ftz(gy)))?))),
            || Ok(down(&m.sqrt_backward(&up(&m, &scalar(y)), &up(&m, &scalar(gy)))?)),
        )
        .err(),
    );

    let tiny = vec![1e-20f32; 5000];
    let zeros = vec![0.0f32; 5000];
    let (hp, ht) = (host(&tiny, &[5000]), host(&zeros, &[5000]));
    failures.extend(
        check(
            &m,
            "Mse forward (n=5000, p=1e-20, t=0): subnormal result",
            Some(1e-3),
            || Ok(ftz_all(down(&c.mse_loss_forward(&hp, &ht)?))),
            || Ok(down(&m.mse_loss_forward(&up(&m, &hp), &up(&m, &ht))?)),
        )
        .err(),
    );
    report("subnormal operands and results under flush-to-zero", failures);
}

#[derive(Clone, Copy, Debug)]
enum RegLoss {
    Mse,
    L1,
    Huber(f32),
}

type RegCase<'a> = (RegLoss, bool, &'a [f32], &'a [f32], f32);

fn reg_loss<B: BackendModule>(
    b: &B,
    kind: RegLoss,
    backward: bool,
    p: &Tensor,
    t: &Tensor,
) -> Result<Tensor, OjasError> {
    match (kind, backward) {
        (RegLoss::Mse, false) => b.mse_loss_forward(p, t),
        (RegLoss::Mse, true) => b.mse_loss_backward(p, t),
        (RegLoss::L1, false) => b.l1_loss_forward(p, t),
        (RegLoss::L1, true) => b.l1_loss_backward(p, t),
        (RegLoss::Huber(d), false) => b.huber_loss_forward(p, t, d),
        (RegLoss::Huber(d), true) => b.huber_loss_backward(p, t, d),
    }
}

fn reg_loss_cases(cases: &[RegCase<'_>]) -> Vec<String> {
    let m = metal();
    let c = cpu();
    let mut failures = Vec::new();
    for &(kind, backward, p, t, rel) in cases {
        let n = p.len();
        let dir = if backward { "backward" } else { "forward" };
        let what = format!("{kind:?} {dir} (n={n}, p[0]={:e}, t[0]={:e})", p[0], t[0]);
        let (hp, ht) = (host(p, &[n]), host(t, &[n]));
        failures.extend(
            check(
                &m,
                &what,
                Some(rel),
                || Ok(down(&reg_loss(&c, kind, backward, &hp, &ht)?)),
                || Ok(down(&reg_loss(&m, kind, backward, &up(&m, &hp), &up(&m, &ht))?)),
            )
            .err(),
        );
    }
    failures
}

/// The PR #64 witnesses: one 1e20 outlier among 1000 zeros (its square
/// overflows f32, the mean does not), opposite-sign near-FLT_MAX L1 and Huber
/// inputs, an opposite-sign 2e38 MSE backward, zero differences, and a
/// true overflow and a NaN input, which must fault on both backends.
#[test]
fn regression_losses_match_cpu_on_extreme_range_witnesses() {
    let mut outlier = vec![0.0f32; 1000];
    outlier[0] = 1e20;
    let zeros_1000 = vec![0.0f32; 1000];
    let same = vec![11.25f32; 5000];
    let opp_p = [f32::MAX, 0.0];
    let opp_t = [-f32::MAX, 0.0];
    let bwd_p = [2e38f32, -2e38, 0.0];
    let bwd_t = [-2e38f32, 2e38, 0.0];
    report(
        "regression losses",
        reg_loss_cases(&[
            (RegLoss::Mse, false, &outlier, &zeros_1000, 1e-5),
            (RegLoss::L1, false, &opp_p, &opp_t, 1e-5),
            (RegLoss::Huber(1.0), false, &opp_p, &opp_t, 1e-5),
            (RegLoss::Mse, true, &bwd_p, &bwd_t, 1e-5),
            (RegLoss::Mse, false, &same, &same, 0.0),
            (RegLoss::L1, false, &same, &same, 0.0),
            (RegLoss::Huber(1.0), false, &same, &same, 0.0),
            (RegLoss::Mse, false, &[1e20; 4], &[0.0; 4], 1e-5),
            (RegLoss::L1, false, &[f32::MAX], &[-f32::MAX], 1e-5),
            (RegLoss::Mse, false, &[f32::NAN, 1.0], &[0.0, 0.0], 1e-5),
        ]),
    );
}
