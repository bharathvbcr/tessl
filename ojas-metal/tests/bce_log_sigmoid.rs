//! Native Metal 4 parity tests for unweighted and weighted/masked BCE and
//! numerically stable `log_sigmoid` against `CpuBackend`.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{BackendCore, BackendModule, BceOpts, LossReduction, OjasError};

fn assert_close(label: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{label}: len mismatch");
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= tol * w.abs().max(1.0),
            "{label}[{i}]: got {g}, want {w} (tol={tol})"
        );
    }
}

#[test]
fn bce_loss_and_logits_unweighted_match_cpu() {
    let (m, c) = (metal(), cpu());
    let pred = host(&[0.1, 0.25, 0.5, 0.75, 0.9, 0.4, 0.6, 0.8], &[2, 4]);
    let logits = host(&[-10.0, -1.5, 0.0, 1.5, 10.0, -50.0, 50.0, 0.25], &[2, 4]);
    let target = host(&[0.0, 1.0, 0.5, 1.0, 0.0, 1.0, 0.0, 1.0], &[2, 4]);

    let (dp, dl, dt) = (up(&m, &pred), up(&m, &logits), up(&m, &target));

    let want_p_fwd = ok("cpu bce_loss_forward", c.bce_loss_forward(&pred, &target));
    let got_p_fwd = ok("metal bce_loss_forward", m.bce_loss_forward(&dp, &dt));
    let want_p_bwd = ok("cpu bce_loss_backward", c.bce_loss_backward(&pred, &target));
    let got_p_bwd = ok("metal bce_loss_backward", m.bce_loss_backward(&dp, &dt));

    let want_l_fwd = ok(
        "cpu bce_with_logits_forward",
        c.bce_with_logits_forward(&logits, &target),
    );
    let got_l_fwd = ok("metal bce_with_logits_forward", m.bce_with_logits_forward(&dl, &dt));
    let want_l_bwd = ok(
        "cpu bce_with_logits_backward",
        c.bce_with_logits_backward(&logits, &target),
    );
    let got_l_bwd = ok("metal bce_with_logits_backward", m.bce_with_logits_backward(&dl, &dt));

    ok("sync", m.sync());
    assert_close(
        "bce_loss_forward",
        &down(&got_p_fwd),
        &want_p_fwd.to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "bce_loss_backward",
        &down(&got_p_bwd),
        &want_p_bwd.to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "bce_with_logits_forward",
        &down(&got_l_fwd),
        &want_l_fwd.to_f32_vec().unwrap(),
        1e-5,
    );
    assert_close(
        "bce_with_logits_backward",
        &down(&got_l_bwd),
        &want_l_bwd.to_f32_vec().unwrap(),
        1e-5,
    );
}

#[test]
fn bce_with_opts_weighted_masked_all_reductions_match_cpu() {
    let (m, c) = (metal(), cpu());
    let pred = host(&[0.2, 0.4, 0.6, 0.8, 0.3, 0.7, 0.5, 0.9], &[2, 4]);
    let logits = host(&[-2.0, -0.5, 0.5, 2.0, -1.0, 1.0, 0.0, 3.0], &[2, 4]);
    let target = host(&[0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.5, 1.0], &[2, 4]);
    let pw = host(&[1.0, 2.5, 0.5, 3.0], &[4]);
    let weight = host(&[1.0, 0.5, 2.0, 1.5, 0.25, 1.0, 3.0, 0.75], &[2, 4]);
    let mask = host(&[1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0], &[2, 4]);
    let g_scalar = host(&[2.25], &[1]);
    let g_elem = host(&[0.5, 1.0, 1.5, 2.0, 0.25, 0.75, 1.25, 1.75], &[2, 4]);

    let (dp, dl, dt) = (up(&m, &pred), up(&m, &logits), up(&m, &target));
    let (dpw, dw, dm) = (up(&m, &pw), up(&m, &weight), up(&m, &mask));
    let (dgs, dge) = (up(&m, &g_scalar), up(&m, &g_elem));

    for reduction in [LossReduction::Mean, LossReduction::Sum, LossReduction::None] {
        let cpu_opts = BceOpts {
            pos_weight: Some(&pw),
            weight: Some(&weight),
            mask: Some(&mask),
            reduction,
        };
        let metal_opts = BceOpts {
            pos_weight: Some(&dpw),
            weight: Some(&dw),
            mask: Some(&dm),
            reduction,
        };
        let (cg, mg) = match reduction {
            LossReduction::None => (Some(&g_elem), Some(&dge)),
            _ => (Some(&g_scalar), Some(&dgs)),
        };

        let wf = ok("cpu p opts fwd", c.bce_loss_with_opts_forward(&pred, &target, cpu_opts));
        let gf = ok("metal p opts fwd", m.bce_loss_with_opts_forward(&dp, &dt, metal_opts));
        let wb = ok(
            "cpu p opts bwd",
            c.bce_loss_with_opts_backward(&pred, &target, cg, cpu_opts),
        );
        let gb = ok(
            "metal p opts bwd",
            m.bce_loss_with_opts_backward(&dp, &dt, mg, metal_opts),
        );

        let wlf = ok(
            "cpu l opts fwd",
            c.bce_with_logits_with_opts_forward(&logits, &target, cpu_opts),
        );
        let glf = ok(
            "metal l opts fwd",
            m.bce_with_logits_with_opts_forward(&dl, &dt, metal_opts),
        );
        let wlb = ok(
            "cpu l opts bwd",
            c.bce_with_logits_with_opts_backward(&logits, &target, cg, cpu_opts),
        );
        let glb = ok(
            "metal l opts bwd",
            m.bce_with_logits_with_opts_backward(&dl, &dt, mg, metal_opts),
        );

        ok("sync", m.sync());
        assert_close(
            &format!("p_fwd_{reduction:?}"),
            &down(&gf),
            &wf.to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            &format!("p_bwd_{reduction:?}"),
            &down(&gb),
            &wb.to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            &format!("l_fwd_{reduction:?}"),
            &down(&glf),
            &wlf.to_f32_vec().unwrap(),
            1e-5,
        );
        assert_close(
            &format!("l_bwd_{reduction:?}"),
            &down(&glb),
            &wlb.to_f32_vec().unwrap(),
            1e-5,
        );
    }
}

#[test]
fn log_sigmoid_extremes_and_deferred_faults_match_cpu() {
    let (m, c) = (metal(), cpu());
    let x = host(&[-1000.0, -50.0, -1.0, 0.0, 1.0, 50.0, 1000.0, 0.125], &[2, 4]);
    let g = host(&[1.0, -0.5, 2.0, 0.25, -1.5, 0.75, 1.25, -2.0], &[2, 4]);
    let (dx, dg) = (up(&m, &x), up(&m, &g));

    let wf = ok("cpu log_sigmoid_forward", c.log_sigmoid_forward(&x));
    let gf = ok("metal log_sigmoid_forward", m.log_sigmoid_forward(&dx));
    let wb = ok("cpu log_sigmoid_backward", c.log_sigmoid_backward(&x, &g));
    let gb = ok("metal log_sigmoid_backward", m.log_sigmoid_backward(&dx, &dg));

    ok("sync", m.sync());
    assert_close("log_sigmoid_forward", &down(&gf), &wf.to_f32_vec().unwrap(), 1e-5);
    assert_close("log_sigmoid_backward", &down(&gb), &wb.to_f32_vec().unwrap(), 1e-5);

    // Non-finite input must report deferred NonFinite fault under op name.
    let bad = up(&m, &host(&[1.0, f32::NAN, 0.0, -1.0], &[2, 2]));
    deferred(
        &m,
        "log_sigmoid_forward",
        m.log_sigmoid_forward(&bad),
        "log_sigmoid_forward",
    );

    // An out-of-range probability is recorded, then reported once at sync as
    // OutOfRange under bce_loss_forward: the error kind the CPU reference
    // returns for a prediction outside [0, 1].
    let bad_p = up(&m, &host(&[-0.1, 0.5], &[2]));
    let ok_t = up(&m, &host(&[0.0, 1.0], &[2]));
    ok(
        "bce_loss_forward records the out-of-range input",
        m.bce_loss_forward(&bad_p, &ok_t),
    );
    match m.sync() {
        Err(OjasError::OutOfRange { op, .. }) => assert_eq!(op, "bce_loss_forward"),
        other => panic!("bce_loss_forward: sync must report OutOfRange: {other:?}"),
    }
    assert!(m.sync().is_ok(), "bce_loss_forward: a fault is reported once");
    assert!(matches!(
        c.bce_loss_forward(&host(&[-0.1, 0.5], &[2]), &host(&[0.0, 1.0], &[2])),
        Err(OjasError::OutOfRange {
            op: "bce_loss_forward",
            ..
        })
    ));
}
