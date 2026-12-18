//! Parity and extreme-range tests for the two-pass max-rescaled Metal regression
//! loss kernels (`ojas_reg_loss_max_partial`, `ojas_reg_loss_max_finish`,
//! `ojas_reg_loss_partial`, `ojas_reg_loss_finish`, `ojas_reg_loss_bwd`) in
//! `kernels/ojas_backend.metal`.

#![cfg(all(target_os = "macos", feature = "metal"))]

use std::path::PathBuf;
use std::process::Command;

use ojas_core::{BackendFloat, Budget, Tensor};
use ojas_cpu::CpuBackend;
use tessl::dispatch::{dispatch_1d, set_f32, set_gpu_buf_offset, set_u32};
use tessl::runtime::GpuRuntime;

const REG_LOSS_CHUNK: usize = 4096;
const REG_LOSS_THREADS: usize = 256;
const ST_IN: usize = 0;
const ST_OUT: usize = 1;

fn compile_ojas_backend_metallib() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src = manifest_dir.join("kernels/ojas_backend.metal");
    let out_dir = std::env::temp_dir().join("tessl_reg_loss_msl_parity");
    std::fs::create_dir_all(&out_dir).expect("create temp dir");
    let air = out_dir.join("ojas_backend.air");
    let lib = out_dir.join("ojas_backend.metallib");

    let status = Command::new("xcrun")
        .args([
            "-sdk",
            "macosx",
            "metal",
            "-std=metal4.0",
            "-ffp-contract=off",
            "-fmetal-math-mode=safe",
            "-c",
        ])
        .arg(&src)
        .arg("-o")
        .arg(&air)
        .status()
        .expect("spawn xcrun metal");
    assert!(status.success(), "xcrun metal compile failed");

    let status = Command::new("xcrun")
        .args(["-sdk", "macosx", "metallib"])
        .arg(&air)
        .arg("-o")
        .arg(&lib)
        .status()
        .expect("spawn xcrun metallib");
    assert!(status.success(), "xcrun metallib link failed");
    lib
}

fn run_reg_loss_fwd(
    rt: &GpuRuntime,
    lib: &PathBuf,
    pred: &[f32],
    target: &[f32],
    kind: u32,
    delta: f32,
) -> (f32, [u32; 2]) {
    let n = pred.len();
    let chunks = n.div_ceil(REG_LOSS_CHUNK);
    let p_buf = rt.upload_f32(pred).expect("upload pred");
    let t_buf = rt.upload_f32(target).expect("upload target");
    let part_buf = rt.alloc_f32(chunks).expect("alloc part");
    let scale_buf = rt.alloc_f32(1).expect("alloc scale");
    let out_buf = rt.alloc_f32(1).expect("alloc out");
    let st_buf = rt.upload_u32(&[0u32; 2]).expect("upload status");

    rt.dispatch_library_tg(lib, "ojas_reg_loss_max_partial", chunks, 1, REG_LOSS_THREADS, |bd| {
        set_gpu_buf_offset(bd, &p_buf, 0, 0);
        set_gpu_buf_offset(bd, &t_buf, 0, 1);
        set_gpu_buf_offset(bd, &part_buf, 0, 2);
        set_u32(bd, n as u32, 3);
        set_gpu_buf_offset(bd, &st_buf, 0, 4);
    })
    .expect("dispatch max_partial");

    rt.dispatch_library_tg(lib, "ojas_reg_loss_max_finish", 1, 1, REG_LOSS_THREADS, |bd| {
        set_gpu_buf_offset(bd, &part_buf, 0, 0);
        set_gpu_buf_offset(bd, &scale_buf, 0, 1);
        set_u32(bd, chunks as u32, 2);
    })
    .expect("dispatch max_finish");

    rt.dispatch_library_tg(lib, "ojas_reg_loss_partial", chunks, 1, REG_LOSS_THREADS, |bd| {
        set_gpu_buf_offset(bd, &p_buf, 0, 0);
        set_gpu_buf_offset(bd, &t_buf, 0, 1);
        set_gpu_buf_offset(bd, &scale_buf, 0, 2);
        set_gpu_buf_offset(bd, &part_buf, 0, 3);
        set_u32(bd, n as u32, 4);
        set_u32(bd, kind, 5);
        set_f32(bd, delta, 6);
        set_gpu_buf_offset(bd, &st_buf, 0, 7);
    })
    .expect("dispatch partial");

    rt.dispatch_library_tg(lib, "ojas_reg_loss_finish", 1, 1, REG_LOSS_THREADS, |bd| {
        set_gpu_buf_offset(bd, &part_buf, 0, 0);
        set_gpu_buf_offset(bd, &scale_buf, 0, 1);
        set_gpu_buf_offset(bd, &out_buf, 0, 2);
        set_u32(bd, chunks as u32, 3);
        set_u32(bd, n as u32, 4);
        set_u32(bd, kind, 5);
        set_f32(bd, delta, 6);
        set_gpu_buf_offset(bd, &st_buf, 0, 7);
    })
    .expect("dispatch finish");

    rt.sync().expect("sync");
    let out = rt.download_f32(&out_buf).expect("download out")[0];
    let st = rt.download_u32(&st_buf).expect("download status");
    (out, [st[ST_IN], st[ST_OUT]])
}

fn run_reg_loss_bwd(
    rt: &GpuRuntime,
    lib: &PathBuf,
    pred: &[f32],
    target: &[f32],
    kind: u32,
    delta: f32,
) -> (Vec<f32>, [u32; 2]) {
    let n = pred.len();
    let inv_n = (1.0f64 / n as f64) as f32;
    let p_buf = rt.upload_f32(pred).expect("upload pred");
    let t_buf = rt.upload_f32(target).expect("upload target");
    let out_buf = rt.alloc_f32(n).expect("alloc out");
    let st_buf = rt.upload_u32(&[0u32; 2]).expect("upload status");

    dispatch_1d(rt, lib, "ojas_reg_loss_bwd", n, |bd| {
        set_gpu_buf_offset(bd, &p_buf, 0, 0);
        set_gpu_buf_offset(bd, &t_buf, 0, 1);
        set_gpu_buf_offset(bd, &out_buf, 0, 2);
        set_u32(bd, n as u32, 3);
        set_u32(bd, kind, 4);
        set_f32(bd, delta, 5);
        set_f32(bd, inv_n, 6);
        set_gpu_buf_offset(bd, &st_buf, 0, 7);
    })
    .expect("dispatch bwd");

    rt.sync().expect("sync");
    let out = rt.download_f32(&out_buf).expect("download out");
    let st = rt.download_u32(&st_buf).expect("download status");
    (out, [st[ST_IN], st[ST_OUT]])
}

fn assert_rel_close(name: &str, got: f32, want: f32, rel_tol: f32) {
    assert!(
        got.is_finite() && want.is_finite(),
        "{name}: expected finite values, got={got:e}, want={want:e}"
    );
    let denom = want.abs().max(f32::MIN_POSITIVE);
    let rel = (got - want).abs() / denom;
    assert!(
        rel <= rel_tol,
        "{name}: got={got:e}, want={want:e} (rel_err {rel:e} > {rel_tol:e})"
    );
}

#[test]
fn reg_loss_two_pass_max_rescaled_msl_parity_with_cpu() {
    let lib = compile_ojas_backend_metallib();
    let rt = GpuRuntime::new().expect("Metal 4 GPU runtime");
    let budget = Budget::new(32 * 1024 * 1024);
    let cpu = CpuBackend::new(budget.clone());

    // 1. Forward MSE outlier overflow avoidance (1e20^2 / 1000 = 1e37).
    let mut p_big = vec![0.0f32; 1000];
    p_big[0] = 1e20;
    let t_zeros = vec![0.0f32; 1000];
    let (got, st) = run_reg_loss_fwd(&rt, &lib, &p_big, &t_zeros, 0, 0.0);
    let want = cpu
        .mse_loss_forward(
            &Tensor::from_f32(&p_big, &[1000], &budget).unwrap(),
            &Tensor::from_f32(&t_zeros, &[1000], &budget).unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    assert_eq!(st, [0, 0]);
    assert_rel_close("mse_fwd_big_outlier", got, want, 1e-5);

    // 2. Forward L1 & Huber near-FLT_MAX opposite-sign inputs.
    let p_opp = [f32::MAX, 0.0];
    let t_opp = [-f32::MAX, 0.0];
    let (got_l1, st_l1) = run_reg_loss_fwd(&rt, &lib, &p_opp, &t_opp, 1, 0.0);
    let want_l1 = cpu
        .l1_loss_forward(
            &Tensor::from_f32(&p_opp, &[2], &budget).unwrap(),
            &Tensor::from_f32(&t_opp, &[2], &budget).unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    assert_eq!(st_l1, [0, 0]);
    assert_rel_close("l1_fwd_opposite_flt_max", got_l1, want_l1, 1e-5);

    let (got_hub, st_hub) = run_reg_loss_fwd(&rt, &lib, &p_opp, &t_opp, 2, 1.0);
    let want_hub = cpu
        .huber_loss_forward(
            &Tensor::from_f32(&p_opp, &[2], &budget).unwrap(),
            &Tensor::from_f32(&t_opp, &[2], &budget).unwrap(),
            1.0,
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    assert_eq!(st_hub, [0, 0]);
    assert_rel_close("huber_fwd_opposite_flt_max", got_hub, want_hub, 1e-5);

    // 3. Tiny-magnitude (1e-20f) MSE with large n=5000 (must not underflow to 0).
    let p_tiny = vec![1e-20f32; 5000];
    let t_tiny = vec![0.0f32; 5000];
    let (got_tiny, st_tiny) = run_reg_loss_fwd(&rt, &lib, &p_tiny, &t_tiny, 0, 0.0);
    let want_tiny = cpu
        .mse_loss_forward(
            &Tensor::from_f32(&p_tiny, &[5000], &budget).unwrap(),
            &Tensor::from_f32(&t_tiny, &[5000], &budget).unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap()[0];
    assert_eq!(st_tiny, [0, 0]);
    assert!(got_tiny > 0.0, "tiny MSE must stay non-zero");
    assert_rel_close("mse_fwd_tiny_1e-20", got_tiny, want_tiny, 1e-3);

    // 4. Backward MSE on opposite-sign large inputs with n >= 2.
    let p_bwd = [2e38f32, -2e38, 0.0];
    let t_bwd = [-2e38f32, 2e38, 0.0];
    let (got_bwd, st_bwd) = run_reg_loss_bwd(&rt, &lib, &p_bwd, &t_bwd, 0, 0.0);
    let want_bwd = cpu
        .mse_loss_backward(
            &Tensor::from_f32(&p_bwd, &[3], &budget).unwrap(),
            &Tensor::from_f32(&t_bwd, &[3], &budget).unwrap(),
        )
        .unwrap()
        .to_f32_vec()
        .unwrap();
    assert_eq!(st_bwd, [0, 0]);
    for (i, (&g, &w)) in got_bwd.iter().zip(&want_bwd).enumerate() {
        assert_rel_close(&format!("mse_bwd_opp[{i}]"), g, w, 1e-5);
    }

    // 5. Zero-difference inputs return 0.0 with no faults.
    let same = vec![11.25f32; 5000];
    for kind in 0u32..3 {
        let (v, st) = run_reg_loss_fwd(&rt, &lib, &same, &same, kind, 1.0);
        assert_eq!(v, 0.0);
        assert_eq!(st, [0, 0]);
    }

    // 6. True overflows still set ST_OUT, and NaN inputs set ST_IN.
    let (_, st_ovf_mse) = run_reg_loss_fwd(&rt, &lib, &[1e20; 4], &[0.0; 4], 0, 0.0);
    assert_eq!(st_ovf_mse, [0, 1]);
    let (_, st_ovf_l1) = run_reg_loss_fwd(&rt, &lib, &[f32::MAX], &[-f32::MAX], 1, 0.0);
    assert_eq!(st_ovf_l1, [0, 1]);
    let (_, st_nan) = run_reg_loss_fwd(&rt, &lib, &[f32::NAN, 1.0], &[0.0, 0.0], 0, 0.0);
    assert_eq!(st_nan[ST_IN], 1);
}
