//! `MetalBackend::with_numerics(Numerics::Exact)` against CPU Exact on every
//! op in `CORE_EXACT_OPS`, bit for bit, at the shapes, seeds and inputs of
//! the shared suite `ojas_oracle::exact_parity::run_core_exact_parity_suite`
//! (ojas `c1d2114e`; `deterministic_normal_data`, magnitudes in
//! `[0.05, 1.05]`, no subnormals: Metal reports `SubnormalMode::FlushToZero`).
//!
//! Each op is compared on its own and every mismatch is collected, so one
//! failing op does not hide the rest, and each op must have dispatched the
//! kernel it runs under Exact (the count since the previous op, read by
//! pipeline name through `MetalBackend::kernel_dispatches`). The ops in
//! [`REFUSED`] must refuse instead. The suite itself is not called: it
//! requires `exact_ops` to cover every `CORE_EXACT_OPS` entry, which Metal
//! does not while an entry is refused.
//!
//! The strided and broadcast Exact cases (`exact_strided_unary` /
//! `exact_strided_binary`) are `strided_pointwise.rs`'s `exact` tests.

#![cfg(target_os = "macos")]

mod common;

use std::cell::RefCell;

use common::*;
use ojas_core::{
    AdamWConfig, BackendCore, BackendFloat, BackendModule, BackendOptim, Budget, DType, Numerics, Tensor,
    CORE_EXACT_OPS,
};
use ojas_metal::MetalBackend;
use ojas_oracle::exact_parity::deterministic_normal_data;

/// `CORE_EXACT_OPS` entries Metal refuses under Exact. Its exact RMSNorm
/// kernels (`exact_rms_norm_fwd_f32`, `exact_rms_norm_bwd_{dx,dw}_f32`) were
/// measured against CPU Exact at this file's inputs: forward 28 of 76
/// elements 1 ulp off (first `[20]` Metal `0xbeb20d87`, CPU `0xbeb20d88`),
/// backward `gx` 33 of 76 and `gw` 7 of 19. So both ops refuse, outside
/// `exact_ops`. This is why the shared suite, which requires `exact_ops` to
/// cover all of `CORE_EXACT_OPS` before it runs an op, cannot run on Metal.
const REFUSED: &[&str] = &["rms_norm_forward", "rms_norm_backward"];

/// The fixed-order GEMM lane's three layouts; a GEMM op runs one or more.
const GEMM: &[&str] = &[
    "matmul_fixed_order_nt_f32",
    "matmul_fixed_order_nn_f32",
    "matmul_fixed_order_tn_f32",
];

/// The pipelines a `CORE_EXACT_OPS` op runs on Metal under Exact. The GEMM
/// ops run the fixed-order lane (`matmul_fixed_order_*`, any layout);
/// `mul_backward` and `residual_add_backward` run the pointwise kernels the
/// Fast lane shares (`ojas_mul_bwd`, `ojas_add_bwd`); `adamw_step_scaled`
/// scales the gradient and then runs `adamw_step`. Every other op runs each
/// kernel listed.
fn exact_kernels(op: &str) -> &'static [&'static str] {
    match op {
        "linear_forward"
        | "linear_backward"
        | "linear_backward_input"
        | "linear_backward_weight"
        | "linear_bias_forward"
        | "linear_accumulate" => GEMM,
        "rms_norm_forward" => &["exact_rms_norm_fwd_f32"],
        "rms_norm_backward" => &["exact_rms_norm_bwd_dx_f32", "exact_rms_norm_bwd_dw_f32"],
        "softmax_forward" => &["exact_softmax_fwd_f32"],
        "softmax_backward" => &["exact_softmax_bwd_f32"],
        "relu_forward" => &["exact_relu_fwd_f32"],
        "relu_backward" => &["exact_relu_bwd_f32"],
        "silu_forward" => &["exact_silu_fwd_f32"],
        "silu_backward" => &["exact_silu_bwd_f32"],
        "sigmoid_forward" => &["exact_sigmoid_fwd_f32"],
        "sigmoid_backward" => &["exact_sigmoid_bwd_f32"],
        "mul_forward" => &["exact_mul_fwd_f32"],
        "mul_backward" => &["ojas_mul_bwd"],
        "residual_add_forward" => &["exact_residual_add_fwd_f32"],
        "residual_add_backward" => &["ojas_add_bwd"],
        "scale_forward" => &["exact_scale_fwd_f32"],
        "cross_entropy_mean_forward" => &["exact_ce_fwd_rows_f32", "exact_ce_fwd_mean_f32"],
        "cross_entropy_mean_backward" => &["exact_ce_bwd_f32"],
        "causal_sdpa_forward" => &["exact_causal_sdpa_fwd_f32"],
        "causal_sdpa_backward" => &["exact_causal_sdpa_bwd_f32"],
        "adamw_step" | "adamw_step_scaled" => &["exact_adamw_step_f32"],
        other => panic!("{other} is not in this test's CORE_EXACT_OPS kernel map"),
    }
}

/// Bit comparisons and dispatch checks, collected rather than stopping at
/// the first.
struct Tally<'a> {
    m: &'a MetalBackend,
    budget: Budget,
    seen: RefCell<Vec<(&'static str, u64)>>,
    failures: RefCell<Vec<String>>,
    checked: RefCell<Vec<&'static str>>,
}

impl<'a> Tally<'a> {
    fn new(m: &'a MetalBackend) -> Self {
        Tally {
            m,
            budget: Budget::new(8 * GIB),
            seen: RefCell::new(Vec::new()),
            failures: RefCell::new(Vec::new()),
            checked: RefCell::new(Vec::new()),
        }
    }

    fn host(&self, n: usize, seed: u64, shape: &[usize]) -> Tensor {
        ok(
            "host",
            Tensor::from_f32(&deterministic_normal_data(n, seed), shape, &self.budget),
        )
    }

    /// `got` (a device result) against `want` (the CPU's), bit for bit.
    fn bits(&self, label: &str, got: Result<Tensor, ojas_core::OjasError>, want: &Tensor) {
        let got = match got.and_then(|t| self.m.download(&t)) {
            Ok(t) => t,
            Err(e) => {
                self.failures.borrow_mut().push(format!("{label}: refused: {e:?}"));
                return;
            }
        };
        let (g, w) = (ok("got", got.to_f32_vec()), ok("want", want.to_f32_vec()));
        if g.len() != w.len() {
            self.failures
                .borrow_mut()
                .push(format!("{label}: {} vs {} elements", g.len(), w.len()));
            return;
        }
        let bad: Vec<usize> = (0..g.len()).filter(|&i| g[i].to_bits() != w[i].to_bits()).collect();
        if let Some(&i) = bad.first() {
            self.failures.borrow_mut().push(format!(
                "{label}: {} of {} elements differ; first [{i}] metal {:#010x} cpu {:#010x}",
                bad.len(),
                g.len(),
                g[i].to_bits(),
                w[i].to_bits()
            ));
        }
    }

    /// `op` dispatched its Exact kernels since the previous check.
    fn dispatched(&self, op: &'static str) {
        let kernels = exact_kernels(op);
        let mut seen = self.seen.borrow_mut();
        let mut deltas = Vec::with_capacity(kernels.len());
        for &k in kernels {
            let now = self.m.kernel_dispatches(k);
            let before = seen.iter().find(|(n, _)| *n == k).map_or(0, |(_, c)| *c);
            deltas.push(now - before);
            seen.retain(|(n, _)| *n != k);
            seen.push((k, now));
        }
        let count = if kernels == GEMM {
            deltas.iter().sum()
        } else {
            deltas.iter().copied().min().unwrap_or(0)
        };
        if count == 0 {
            self.failures
                .borrow_mut()
                .push(format!("{op}: none of {kernels:?} dispatched ({deltas:?})"));
        }
        self.checked.borrow_mut().push(op);
    }

    /// `op` is one of [`REFUSED`]: it refuses with `Unsupported` under its own
    /// name, outside `exact_ops`, and dispatches none of its exact kernels.
    fn refused(&self, op: &'static str, r: Result<(), ojas_core::OjasError>) {
        assert!(REFUSED.contains(&op), "{op} is not in REFUSED");
        match r {
            Err(ojas_core::OjasError::Unsupported { op: named, .. }) if named == op => {}
            other => self
                .failures
                .borrow_mut()
                .push(format!("{op}: expected the Exact refusal, got {other:?}")),
        }
        if self.m.capabilities().exact_ops.contains(&op) {
            self.failures
                .borrow_mut()
                .push(format!("{op}: refused but listed in exact_ops"));
        }
        let ran: u64 = exact_kernels(op).iter().map(|k| self.m.kernel_dispatches(k)).sum();
        if ran != 0 {
            self.failures
                .borrow_mut()
                .push(format!("{op}: refused but dispatched {ran} exact kernels"));
        }
        self.checked.borrow_mut().push(op);
    }

    fn finish(self) {
        for op in CORE_EXACT_OPS {
            assert!(self.checked.borrow().contains(op), "{op} was never checked");
        }
        let caps = self.m.capabilities();
        for op in CORE_EXACT_OPS.iter().filter(|op| !REFUSED.contains(op)) {
            assert!(caps.exact_ops.contains(op), "{op} passed but is missing from exact_ops");
        }
        let failures = self.failures.into_inner();
        assert!(
            failures.is_empty(),
            "Metal Exact differs from CPU Exact:\n{}",
            failures.join("\n")
        );
    }
}

#[test]
fn metal_exact_matches_cpu_exact_on_every_core_exact_op() {
    let m = metal().with_numerics(Numerics::Exact);
    let c = cpu();
    assert_eq!(m.numerics(), Numerics::Exact);
    assert_eq!(c.numerics(), Numerics::Exact);
    let t = Tally::new(&m);
    let up = |h: &Tensor| ok("upload", m.upload(h));

    // Linear / GEMM.
    let x = t.host(5 * 11, 1, &[5, 11]);
    let w = t.host(7 * 11, 2, &[7, 11]);
    let b = t.host(7, 3, &[7]);
    let gy = t.host(5 * 7, 4, &[5, 7]);
    let (xd, wd, bd, gyd) = (up(&x), up(&w), up(&b), up(&gy));
    t.bits(
        "linear_forward",
        m.linear_forward(&xd, &wd),
        &ok("cpu", c.linear_forward(&x, &w)),
    );
    t.dispatched("linear_forward");
    let (gx, gw) = ok("cpu", c.linear_backward(&x, &w, &gy));
    match m.linear_backward(&xd, &wd, &gyd) {
        Ok((gxd, gwd)) => {
            t.bits("linear_backward.gx", Ok(gxd), &gx);
            t.bits("linear_backward.gw", Ok(gwd), &gw);
        }
        Err(e) => t.bits("linear_backward", Err(e), &gx),
    }
    t.dispatched("linear_backward");
    t.bits(
        "linear_backward_input",
        m.linear_backward_input(&xd, &wd, &gyd),
        &ok("cpu", c.linear_backward_input(&x, &w, &gy)),
    );
    t.dispatched("linear_backward_input");
    t.bits(
        "linear_backward_weight",
        m.linear_backward_weight(&xd, &wd, &gyd),
        &ok("cpu", c.linear_backward_weight(&x, &w, &gy)),
    );
    t.dispatched("linear_backward_weight");
    t.bits(
        "linear_bias_forward",
        m.linear_bias_forward(&xd, &wd, &bd),
        &ok("cpu", c.linear_bias_forward(&x, &w, &b)),
    );
    t.dispatched("linear_bias_forward");
    let mut acc = t.host(5 * 7, 5, &[5, 7]);
    let mut accd = up(&acc);
    ok("cpu", c.linear_accumulate(&mut acc, &x, &w));
    let r = m.linear_accumulate(&mut accd, &xd, &wd).map(|()| accd);
    t.bits("linear_accumulate", r, &acc);
    t.dispatched("linear_accumulate");

    // RMSNorm: refused under Exact (see `REFUSED`), with nothing dispatched.
    let rx = t.host(4 * 19, 10, &[4, 19]);
    let rw = t.host(19, 11, &[19]);
    let rgy = t.host(4 * 19, 12, &[4, 19]);
    let (rxd, rwd, rgyd) = (up(&rx), up(&rw), up(&rgy));
    t.refused("rms_norm_forward", m.rms_norm_forward(&rxd, &rwd, 1e-5).map(drop));
    t.refused(
        "rms_norm_backward",
        m.rms_norm_backward(&rxd, &rwd, &rgyd, 1e-5).map(drop),
    );

    // Softmax.
    let sx = t.host(3 * 13, 20, &[3, 13]);
    let sgy = t.host(3 * 13, 21, &[3, 13]);
    let (sxd, sgyd) = (up(&sx), up(&sgy));
    let sy = ok("cpu", c.softmax_forward(&sx));
    // The backward takes the device's forward output, as the suite does (the
    // CPU's, uploaded, where the forward was refused).
    let syd = m.softmax_forward(&sxd);
    let y_for_bwd = match &syd {
        Ok(y) => y.clone(),
        Err(_) => up(&sy),
    };
    t.bits("softmax_forward", syd, &sy);
    t.dispatched("softmax_forward");
    t.bits(
        "softmax_backward",
        m.softmax_backward(&y_for_bwd, &sgyd),
        &ok("cpu", c.softmax_backward(&sy, &sgy)),
    );
    t.dispatched("softmax_backward");

    // Elementwise.
    let a = t.host(48, 30, &[48]);
    let bb = t.host(48, 31, &[48]);
    let (ad, bd) = (up(&a), up(&bb));
    t.bits("relu_forward", m.relu_forward(&ad), &ok("cpu", c.relu_forward(&a)));
    t.dispatched("relu_forward");
    t.bits(
        "relu_backward",
        m.relu_backward(&ad, &bd),
        &ok("cpu", c.relu_backward(&a, &bb)),
    );
    t.dispatched("relu_backward");
    t.bits("silu_forward", m.silu_forward(&ad), &ok("cpu", c.silu_forward(&a)));
    t.dispatched("silu_forward");
    t.bits(
        "silu_backward",
        m.silu_backward(&ad, &bd),
        &ok("cpu", c.silu_backward(&a, &bb)),
    );
    t.dispatched("silu_backward");
    t.bits(
        "sigmoid_forward",
        m.sigmoid_forward(&ad),
        &ok("cpu", c.sigmoid_forward(&a)),
    );
    t.dispatched("sigmoid_forward");
    t.bits(
        "sigmoid_backward",
        m.sigmoid_backward(&ad, &bd),
        &ok("cpu", c.sigmoid_backward(&a, &bb)),
    );
    t.dispatched("sigmoid_backward");
    t.bits(
        "mul_forward",
        m.mul_forward(&ad, &bd),
        &ok("cpu", c.mul_forward(&a, &bb)),
    );
    t.dispatched("mul_forward");
    let (mga, mgb) = ok("cpu", c.mul_backward(&a, &bb, &bb));
    match m.mul_backward(&ad, &bd, &bd) {
        Ok((x, y)) => {
            t.bits("mul_backward.ga", Ok(x), &mga);
            t.bits("mul_backward.gb", Ok(y), &mgb);
        }
        Err(e) => t.bits("mul_backward", Err(e), &mga),
    }
    t.dispatched("mul_backward");
    t.bits(
        "residual_add_forward",
        m.residual_add_forward(&ad, &bd),
        &ok("cpu", c.residual_add_forward(&a, &bb)),
    );
    t.dispatched("residual_add_forward");
    let (rga, rgb) = ok("cpu", c.residual_add_backward(&a, &bb, &a));
    match m.residual_add_backward(&ad, &bd, &ad) {
        Ok((x, y)) => {
            t.bits("residual_add_backward.ga", Ok(x), &rga);
            t.bits("residual_add_backward.gb", Ok(y), &rgb);
        }
        Err(e) => t.bits("residual_add_backward", Err(e), &rga),
    }
    t.dispatched("residual_add_backward");
    t.bits(
        "scale_forward",
        m.scale_forward(&ad, 0.375),
        &ok("cpu", c.scale_forward(&a, 0.375)),
    );
    t.dispatched("scale_forward");

    // Cross-entropy.
    let cl = t.host(4 * 11, 40, &[4, 11]);
    let ct = ok("targets", Tensor::from_u32(&[0, 3, 99, 10], &[4], &t.budget));
    let (cld, ctd) = (up(&cl), up(&ct));
    t.bits(
        "cross_entropy_mean_forward",
        m.cross_entropy_mean_forward(&cld, &ctd, Some(99)),
        &ok("cpu", c.cross_entropy_mean_forward(&cl, &ct, Some(99))),
    );
    t.dispatched("cross_entropy_mean_forward");
    t.bits(
        "cross_entropy_mean_backward",
        m.cross_entropy_mean_backward(&cld, &ctd, Some(99)),
        &ok("cpu", c.cross_entropy_mean_backward(&cl, &ct, Some(99))),
    );
    t.dispatched("cross_entropy_mean_backward");

    // Causal SDPA, full and windowed, grouped heads.
    let q = t.host(2 * 4 * 7 * 12, 50, &[2, 4, 7, 12]);
    let k = t.host(2 * 2 * 7 * 12, 51, &[2, 2, 7, 12]);
    let v = t.host(2 * 2 * 7 * 12, 52, &[2, 2, 7, 12]);
    let sg = t.host(2 * 4 * 7 * 12, 53, &[2, 4, 7, 12]);
    let (qd, kd, vd, sgd) = (up(&q), up(&k), up(&v), up(&sg));
    for window in [None, Some(3)] {
        let (out, lse) = ok("cpu", c.causal_sdpa_forward(&q, &k, &v, window));
        let (gq, gk, gv) = ok("cpu", c.causal_sdpa_backward(&q, &k, &v, &out, &lse, &sg, window));
        match m.causal_sdpa_forward(&qd, &kd, &vd, window) {
            Ok((outd, lsed)) => {
                let bwd = m.causal_sdpa_backward(&qd, &kd, &vd, &outd, &lsed, &sgd, window);
                t.bits(&format!("causal_sdpa_forward({window:?}).out"), Ok(outd), &out);
                t.bits(&format!("causal_sdpa_forward({window:?}).lse"), Ok(lsed), &lse);
                match bwd {
                    Ok((a, b, cc)) => {
                        t.bits(&format!("causal_sdpa_backward({window:?}).gq"), Ok(a), &gq);
                        t.bits(&format!("causal_sdpa_backward({window:?}).gk"), Ok(b), &gk);
                        t.bits(&format!("causal_sdpa_backward({window:?}).gv"), Ok(cc), &gv);
                    }
                    Err(e) => t.bits("causal_sdpa_backward", Err(e), &gq),
                }
            }
            Err(e) => t.bits("causal_sdpa_forward", Err(e), &out),
        }
    }
    t.dispatched("causal_sdpa_forward");
    t.dispatched("causal_sdpa_backward");

    // AdamW, then the scaled step on the updated state.
    let cfg = AdamWConfig {
        lr: 1e-3,
        beta1: 0.9,
        beta2: 0.999,
        eps: 1e-8,
        weight_decay: 0.01,
        grad_scale: 1.0,
    };
    let mut p = t.host(32, 60, &[32]);
    let g = t.host(32, 61, &[32]);
    let zeros = || ok("zeros", Tensor::zeros(&[32], DType::F32, &t.budget));
    let (mut m1, mut m2) = (zeros(), zeros());
    let (mut pd, gd, mut m1d, mut m2d) = (up(&p), up(&g), up(&zeros()), up(&zeros()));
    ok("cpu", c.adamw_step(&mut p, &g, &mut m1, &mut m2, 1, cfg));
    match m.adamw_step(&mut pd, &gd, &mut m1d, &mut m2d, 1, cfg) {
        Ok(()) => {
            t.bits("adamw_step.p", Ok(pd.clone()), &p);
            t.bits("adamw_step.m1", Ok(m1d.clone()), &m1);
            t.bits("adamw_step.m2", Ok(m2d.clone()), &m2);
        }
        Err(e) => t.bits("adamw_step", Err(e), &p),
    }
    t.dispatched("adamw_step");
    ok("cpu", c.adamw_step_scaled(&mut p, &g, &mut m1, &mut m2, 2, cfg, 0.25));
    let r = m
        .adamw_step_scaled(&mut pd, &gd, &mut m1d, &mut m2d, 2, cfg, 0.25)
        .map(|()| pd);
    t.bits("adamw_step_scaled.p", r, &p);
    t.dispatched("adamw_step_scaled");

    t.finish();
}
