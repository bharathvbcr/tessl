//! Regression loss Metal kernel parity and overflow tests.
//!
//! Compiles `ojas-metal/kernels/ojas_backend.metal` with the flags `build.rs`
//! uses (`-std=metal4.0 -O2 -ffp-contract=off -fmetal-math-mode=safe`) and
//! dispatches `ojas_reg_loss_partial`, `ojas_reg_loss_finish`, and
//! `ojas_reg_loss_bwd` directly on a `tessl::runtime::GpuRuntime`.
//!
//! Verifies:
//! - Forward MSE, L1, and Huber overflow-avoidance witnesses where pre-scaling
//!   returns finite losses matching `ojas-cpu` without spurious `ST_OUT` faults.
//! - Backward MSE overflow-avoidance witnesses (and L1/Huber backward on
//!   overflowing `pred - target`).
//! - True-overflow `ST_OUT` cases and non-finite input `ST_IN` cases.
//! - Normal-range parity against `ojas-cpu` (`Numerics::Exact`) across
//!   single-chunk and multi-chunk (`n > 4096`) inputs.

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;

use common::{cpu, down, host, ok, values};
use ojas_core::{BackendModule, OjasError};
use ojas_test_support::close::assert_close;
use tessl::dispatch::{dispatch_1d, dispatch_2d_tg, set_f32, set_gpu_buf_offset, set_u32};
use tessl::runtime::GpuRuntime;

const REG_LOSS_CHUNK: usize = 4096;
const REG_LOSS_THREADS: usize = 256;

const KIND_MSE: u32 = 0;
const KIND_L1: u32 = 1;
const KIND_HUBER: u32 = 2;

const ST_IN: usize = 0;
const ST_OUT: usize = 1;

fn xcrun(args: &[&str]) -> String {
    let mut cmd = Command::new("xcrun");
    if std::env::var_os("DEVELOPER_DIR").is_none() {
        let xcode = "/Applications/Xcode.app/Contents/Developer";
        if Path::new(xcode).is_dir() {
            cmd.env("DEVELOPER_DIR", xcode);
        }
    }
    let out = cmd
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("xcrun {args:?}: {e}"));
    assert!(
        out.status.success(),
        "xcrun {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

/// Compile `ojas-metal/kernels/ojas_backend.metal` with `build.rs` flags and
/// return the linked metallib path.
fn build_ojas_backend_metallib() -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join("reg_loss_msl_parity");
    std::fs::create_dir_all(&dir).expect("create scratch directory");
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let src = manifest.join("kernels").join("ojas_backend.metal");
    let tessl_kernels = manifest.join("..").join("kernels");
    let air = dir.join("ojas_backend.air");
    let lib = dir.join("ojas_backend.metallib");

    let sdk = xcrun(&["--sdk", "macosx", "--show-sdk-path"]);
    let metal = xcrun(&["-f", "metal"]);
    let metallib = xcrun(&["-f", "metallib"]);

    let mut compile = Command::new(&metal);
    if std::env::var_os("DEVELOPER_DIR").is_none() {
        let xcode = "/Applications/Xcode.app/Contents/Developer";
        if Path::new(xcode).is_dir() {
            compile.env("DEVELOPER_DIR", xcode);
        }
    }
    let status = compile
        .args([
            "-std=metal4.0",
            "-O2",
            "-ffp-contract=off",
            "-fmetal-math-mode=safe",
            "-I",
        ])
        .arg(&tessl_kernels)
        .args(["-isysroot", &sdk, "-mmacosx-version-min=26.0", "-c"])
        .arg(&src)
        .arg("-o")
        .arg(&air)
        .status()
        .expect("spawn metal");
    assert!(status.success(), "ojas_backend.metal failed to compile");

    let mut link = Command::new(&metallib);
    if std::env::var_os("DEVELOPER_DIR").is_none() {
        let xcode = "/Applications/Xcode.app/Contents/Developer";
        if Path::new(xcode).is_dir() {
            link.env("DEVELOPER_DIR", xcode);
        }
    }
    let status = link.arg(&air).arg("-o").arg(&lib).status().expect("spawn metallib");
    assert!(status.success(), "ojas_backend.metallib failed to link");
    lib
}

struct RegLossRunner {
    rt: std::sync::Arc<GpuRuntime>,
}

impl RegLossRunner {
    fn open() -> Self {
        let rt = GpuRuntime::new().expect("a Metal device");
        rt.add_metallib(&build_ojas_backend_metallib())
            .expect("load ojas_backend metallib");
        Self { rt }
    }

    fn buffer_f32(&self, data: &[f32]) -> tessl::tensor::GpuBuffer {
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

    fn status_buf(&self) -> tessl::tensor::GpuBuffer {
        let st = self.rt.alloc_buffer(8 * 4).expect("allocate status words");
        st.try_contents_u32().expect("map status words").fill(0);
        st
    }

    fn read_status(st: &tessl::tensor::GpuBuffer) -> [u32; 2] {
        let words = st.try_contents_u32().expect("map status words");
        [words[ST_IN], words[ST_OUT]]
    }

    /// Run `ojas_reg_loss_partial` followed by `ojas_reg_loss_finish`.
    /// Returns `(loss, [st_in, st_out])`.
    fn forward(&self, pred: &[f32], target: &[f32], kind: u32, delta: f32) -> (f32, [u32; 2]) {
        assert_eq!(pred.len(), target.len());
        let n = pred.len();
        let chunks = n.div_ceil(REG_LOSS_CHUNK).max(1);

        let pred_buf = self.buffer_f32(pred);
        let target_buf = self.buffer_f32(target);
        let part_buf = self.rt.alloc_buffer(chunks * 4).expect("allocate part buffer");
        let out_buf = self.rt.alloc_buffer(4).expect("allocate out buffer");
        let st_buf = self.status_buf();

        let partial = self
            .rt
            .pipeline("ojas_reg_loss_partial")
            .expect("ojas_reg_loss_partial pipeline");
        dispatch_2d_tg(&self.rt, &partial, chunks, 1, REG_LOSS_THREADS, |b| {
            set_gpu_buf_offset(b, &pred_buf, 0, 0);
            set_gpu_buf_offset(b, &target_buf, 0, 1);
            set_gpu_buf_offset(b, &part_buf, 0, 2);
            set_u32(b, n as u32, 3);
            set_u32(b, kind, 4);
            set_f32(b, delta, 5);
            set_gpu_buf_offset(b, &st_buf, 0, 6);
        })
        .expect("dispatch ojas_reg_loss_partial");
        self.rt.synchronize().expect("sync partial");

        let finish = self
            .rt
            .pipeline("ojas_reg_loss_finish")
            .expect("ojas_reg_loss_finish pipeline");
        dispatch_2d_tg(&self.rt, &finish, 1, 1, REG_LOSS_THREADS, |b| {
            set_gpu_buf_offset(b, &part_buf, 0, 0);
            set_gpu_buf_offset(b, &out_buf, 0, 1);
            set_u32(b, chunks as u32, 2);
            set_u32(b, n as u32, 3);
            set_gpu_buf_offset(b, &st_buf, 0, 4);
        })
        .expect("dispatch ojas_reg_loss_finish");
        self.rt.synchronize().expect("sync finish");

        let loss = out_buf.try_contents_f32().expect("map out buffer")[0];
        (loss, Self::read_status(&st_buf))
    }

    /// Run `ojas_reg_loss_bwd`. Returns `(grad, [st_in, st_out])`.
    fn backward(&self, pred: &[f32], target: &[f32], kind: u32, delta: f32) -> (Vec<f32>, [u32; 2]) {
        assert_eq!(pred.len(), target.len());
        let n = pred.len();
        let inv_n = (1.0f64 / n as f64) as f32;

        let pred_buf = self.buffer_f32(pred);
        let target_buf = self.buffer_f32(target);
        let out_buf = self.rt.alloc_buffer(n.max(1) * 4).expect("allocate grad buffer");
        let st_buf = self.status_buf();

        let bwd = self
            .rt
            .pipeline("ojas_reg_loss_bwd")
            .expect("ojas_reg_loss_bwd pipeline");
        dispatch_1d(&self.rt, &bwd, n, |b| {
            set_gpu_buf_offset(b, &pred_buf, 0, 0);
            set_gpu_buf_offset(b, &target_buf, 0, 1);
            set_gpu_buf_offset(b, &out_buf, 0, 2);
            set_u32(b, n as u32, 3);
            set_u32(b, kind, 4);
            set_f32(b, delta, 5);
            set_f32(b, inv_n, 6);
            set_gpu_buf_offset(b, &st_buf, 0, 7);
        })
        .expect("dispatch ojas_reg_loss_bwd");
        self.rt.synchronize().expect("sync bwd");

        let grad = out_buf.try_contents_f32().expect("map grad buffer")[..n].to_vec();
        (grad, Self::read_status(&st_buf))
    }
}

#[test]
fn forward_overflow_witnesses_match_cpu() {
    let runner = RegLossRunner::open();
    let c = cpu();

    // MSE witness: unscaled d * d = 4e38 overflows FLT_MAX, but (d / sqrt(4))^2 = 1e38 is finite.
    {
        let pred = [2.0e19f32, 0.0, 0.0, 0.0];
        let target = [0.0f32; 4];
        let (got, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
        let want = down(&ok(
            "cpu mse witness",
            c.mse_loss_forward(&host(&pred, &[4]), &host(&target, &[4])),
        ));
        assert_eq!(st, [0, 0], "MSE witness must not flag ST_IN or ST_OUT");
        assert!(got.is_finite(), "MSE witness must be finite, got {got}");
        assert_close("mse forward witness", &[got], &want, 0.0, 1e-5);
    }

    // L1 witness 1: unscaled sum 2e38 + 2e38 overflows, but mean is 2e38.
    {
        let pred = [2.0e38f32, 2.0e38];
        let target = [0.0f32, 0.0];
        let (got, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
        let want = down(&ok(
            "cpu l1 sum witness",
            c.l1_loss_forward(&host(&pred, &[2]), &host(&target, &[2])),
        ));
        assert_eq!(st, [0, 0], "L1 sum witness must not flag ST_IN or ST_OUT");
        assert!(got.is_finite(), "L1 sum witness must be finite, got {got}");
        assert_close("l1 forward sum witness", &[got], &want, 0.0, 1e-5);
    }

    // L1 witness 2: d = pv - tv overflows to +inf, but |pv/n - tv/n| = 2e38 is finite.
    {
        let pred = [2.0e38f32, 0.0];
        let target = [-2.0e38f32, 0.0];
        let (got, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
        let want = down(&ok(
            "cpu l1 sub witness",
            c.l1_loss_forward(&host(&pred, &[2]), &host(&target, &[2])),
        ));
        assert_eq!(st, [0, 0], "L1 sub witness must not flag ST_IN or ST_OUT");
        assert!(got.is_finite(), "L1 sub witness must be finite, got {got}");
        assert_close("l1 forward sub witness", &[got], &want, 0.0, 1e-5);
    }

    // Huber witness 1 (quadratic branch): unscaled sum 2e38 + 2e38 overflows, mean is 1e38.
    {
        let pred = [2.0e19f32, 2.0e19, 0.0, 0.0];
        let target = [0.0f32; 4];
        let delta = 3.0e19f32;
        let (got, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
        let want = down(&ok(
            "cpu huber quad witness",
            c.huber_loss_forward(&host(&pred, &[4]), &host(&target, &[4]), delta),
        ));
        assert_eq!(st, [0, 0], "Huber quad witness must not flag ST_IN or ST_OUT");
        assert!(got.is_finite(), "Huber quad witness must be finite, got {got}");
        assert_close("huber forward quad witness", &[got], &want, 0.0, 1e-5);
    }

    // Huber witness 2 (linear branch, finite d): unscaled delta * (a - 0.5 * delta) overflows.
    {
        let pred = [1.0e20f32, 0.0, 0.0, 0.0];
        let target = [0.0f32; 4];
        let delta = 1.0e19f32;
        let (got, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
        let want = down(&ok(
            "cpu huber linear witness",
            c.huber_loss_forward(&host(&pred, &[4]), &host(&target, &[4]), delta),
        ));
        assert_eq!(st, [0, 0], "Huber linear witness must not flag ST_IN or ST_OUT");
        assert!(got.is_finite(), "Huber linear witness must be finite, got {got}");
        assert_close("huber forward linear witness", &[got], &want, 0.0, 1e-5);
    }

    // Huber witness 3 (linear branch, overflowing d = pv - tv): mean is 2e38.
    {
        let pred = [2.0e38f32, 0.0];
        let target = [-2.0e38f32, 0.0];
        let delta = 1.0f32;
        let (got, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
        let want = down(&ok(
            "cpu huber sub witness",
            c.huber_loss_forward(&host(&pred, &[2]), &host(&target, &[2]), delta),
        ));
        assert_eq!(st, [0, 0], "Huber sub witness must not flag ST_IN or ST_OUT");
        assert!(got.is_finite(), "Huber sub witness must be finite, got {got}");
        assert_close("huber forward sub witness", &[got], &want, 0.0, 1e-5);
    }
}

#[test]
fn backward_overflow_witnesses_match_cpu() {
    let runner = RegLossRunner::open();
    let c = cpu();

    // MSE backward witness: pv - tv overflows to +/-inf, but (2 / n) * (pv - tv) is finite.
    {
        let pred = [2.0e38f32, -2.0e38, 1.0, 0.0];
        let target = [-2.0e38f32, 2.0e38, 1.0, 0.0];
        let (got, st) = runner.backward(&pred, &target, KIND_MSE, 1.0);
        let want = down(&ok(
            "cpu mse bwd witness n=4",
            c.mse_loss_backward(&host(&pred, &[4]), &host(&target, &[4])),
        ));
        assert_eq!(st, [0, 0], "MSE bwd n=4 must not flag ST_IN or ST_OUT");
        assert_close("mse backward witness n=4", &got, &want, 0.0, 1e-5);
    }

    {
        let pred = [2.0e38f32, 0.0, 0.0];
        let target = [-2.0e38f32, 0.0, 0.0];
        let (got, st) = runner.backward(&pred, &target, KIND_MSE, 1.0);
        let want = down(&ok(
            "cpu mse bwd witness n=3",
            c.mse_loss_backward(&host(&pred, &[3]), &host(&target, &[3])),
        ));
        assert_eq!(st, [0, 0], "MSE bwd n=3 must not flag ST_IN or ST_OUT");
        assert_close("mse backward witness n=3", &got, &want, 0.0, 1e-5);
    }

    // L1 and Huber backward with overflowing pv - tv remain finite and match CPU.
    {
        let pred = [2.0e38f32, -2.0e38];
        let target = [-2.0e38f32, 2.0e38];
        let (got_l1, st_l1) = runner.backward(&pred, &target, KIND_L1, 1.0);
        let want_l1 = down(&ok(
            "cpu l1 bwd overflow d",
            c.l1_loss_backward(&host(&pred, &[2]), &host(&target, &[2])),
        ));
        assert_eq!(st_l1, [0, 0], "L1 bwd must not flag ST_IN or ST_OUT");
        assert_close("l1 backward overflow d", &got_l1, &want_l1, 0.0, 1e-5);

        let delta = 1.5f32;
        let (got_h, st_h) = runner.backward(&pred, &target, KIND_HUBER, delta);
        let want_h = down(&ok(
            "cpu huber bwd overflow d",
            c.huber_loss_backward(&host(&pred, &[2]), &host(&target, &[2]), delta),
        ));
        assert_eq!(st_h, [0, 0], "Huber bwd must not flag ST_IN or ST_OUT");
        assert_close("huber backward overflow d", &got_h, &want_h, 0.0, 1e-5);
    }
}

#[test]
fn true_overflow_flags_st_out_and_nonfinite_input_flags_st_in() {
    let runner = RegLossRunner::open();
    let c = cpu();

    // Forward MSE true overflow: n == 1 with d = 2e19 => d^2 = 4e38 > FLT_MAX.
    {
        let pred = [2.0e19f32];
        let target = [0.0f32];
        let (_, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
        assert_eq!(st[ST_IN], 0);
        assert_ne!(st[ST_OUT], 0, "MSE n=1 true overflow must flag ST_OUT");
        assert!(matches!(
            c.mse_loss_forward(&host(&pred, &[1]), &host(&target, &[1])),
            Err(OjasError::NonFinite { .. })
        ));
    }

    // Forward MSE true overflow when pv - tv overflows even with n == 4.
    {
        let pred = [2.0e38f32, 0.0, 0.0, 0.0];
        let target = [-2.0e38f32, 0.0, 0.0, 0.0];
        let (_, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
        assert_eq!(st[ST_IN], 0);
        assert_ne!(st[ST_OUT], 0, "MSE overflowing d must flag ST_OUT");
        assert!(matches!(
            c.mse_loss_forward(&host(&pred, &[4]), &host(&target, &[4])),
            Err(OjasError::NonFinite { .. })
        ));
    }

    // Forward L1 true overflow: n == 1 with opposite-sign 2e38.
    {
        let pred = [2.0e38f32];
        let target = [-2.0e38f32];
        let (_, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
        assert_eq!(st[ST_IN], 0);
        assert_ne!(st[ST_OUT], 0, "L1 n=1 true overflow must flag ST_OUT");
        assert!(matches!(
            c.l1_loss_forward(&host(&pred, &[1]), &host(&target, &[1])),
            Err(OjasError::NonFinite { .. })
        ));
    }

    // Forward Huber true overflow: n == 1 with opposite-sign 2e38.
    {
        let pred = [2.0e38f32];
        let target = [-2.0e38f32];
        let (_, st) = runner.forward(&pred, &target, KIND_HUBER, 1.0);
        assert_eq!(st[ST_IN], 0);
        assert_ne!(st[ST_OUT], 0, "Huber n=1 true overflow must flag ST_OUT");
        assert!(matches!(
            c.huber_loss_forward(&host(&pred, &[1]), &host(&target, &[1]), 1.0),
            Err(OjasError::NonFinite { .. })
        ));
    }

    // Backward MSE true overflow: n == 1 and n == 2 with opposite-sign 2e38.
    for n in [1usize, 2usize] {
        let mut pred = vec![0.0f32; n];
        let mut target = vec![0.0f32; n];
        pred[0] = 2.0e38;
        target[0] = -2.0e38;
        let (_, st) = runner.backward(&pred, &target, KIND_MSE, 1.0);
        assert_eq!(st[ST_IN], 0);
        assert_ne!(st[ST_OUT], 0, "MSE bwd n={n} true overflow must flag ST_OUT");
        assert!(matches!(
            c.mse_loss_backward(&host(&pred, &[n]), &host(&target, &[n])),
            Err(OjasError::NonFinite { .. })
        ));
    }

    // Non-finite input must flag ST_IN in both forward and backward.
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let pred = [bad, 1.0];
        let target = [0.0f32, 0.5];
        for kind in [KIND_MSE, KIND_L1, KIND_HUBER] {
            let (_, st_fwd) = runner.forward(&pred, &target, kind, 1.0);
            assert_ne!(st_fwd[ST_IN], 0, "forward kind={kind} must flag ST_IN for {bad}");
            let (_, st_bwd) = runner.backward(&pred, &target, kind, 1.0);
            assert_ne!(st_bwd[ST_IN], 0, "backward kind={kind} must flag ST_IN for {bad}");
        }
    }
}

#[test]
fn normal_range_parity_with_cpu() {
    let runner = RegLossRunner::open();
    let c = cpu();

    for (seed, n) in [(1u64, 37usize), (2, 5000)] {
        let pred = values(n, seed * 11, 4.0);
        let target = values(n, seed * 17 + 3, 4.0);
        let hp = host(&pred, &[n]);
        let ht = host(&target, &[n]);

        // MSE forward & backward
        let (got_mse, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
        assert_eq!(st, [0, 0]);
        let want_mse = down(&ok("cpu mse fwd", c.mse_loss_forward(&hp, &ht)));
        assert_close("mse fwd parity", &[got_mse], &want_mse, 1e-5, 1e-4);

        let (got_mse_bwd, st) = runner.backward(&pred, &target, KIND_MSE, 1.0);
        assert_eq!(st, [0, 0]);
        let want_mse_bwd = down(&ok("cpu mse bwd", c.mse_loss_backward(&hp, &ht)));
        assert_close("mse bwd parity", &got_mse_bwd, &want_mse_bwd, 1e-5, 1e-4);

        // L1 forward & backward
        let (got_l1, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
        assert_eq!(st, [0, 0]);
        let want_l1 = down(&ok("cpu l1 fwd", c.l1_loss_forward(&hp, &ht)));
        assert_close("l1 fwd parity", &[got_l1], &want_l1, 1e-5, 1e-4);

        let (got_l1_bwd, st) = runner.backward(&pred, &target, KIND_L1, 1.0);
        assert_eq!(st, [0, 0]);
        let want_l1_bwd = down(&ok("cpu l1 bwd", c.l1_loss_backward(&hp, &ht)));
        assert_close("l1 bwd parity", &got_l1_bwd, &want_l1_bwd, 1e-5, 1e-4);

        // Huber forward & backward across multiple delta values
        for delta in [0.5f32, 1.0, 2.5] {
            let (got_h, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
            assert_eq!(st, [0, 0]);
            let want_h = down(&ok("cpu huber fwd", c.huber_loss_forward(&hp, &ht, delta)));
            assert_close("huber fwd parity", &[got_h], &want_h, 1e-5, 1e-4);

            let (got_h_bwd, st) = runner.backward(&pred, &target, KIND_HUBER, delta);
            assert_eq!(st, [0, 0]);
            let want_h_bwd = down(&ok("cpu huber bwd", c.huber_loss_backward(&hp, &ht, delta)));
            assert_close("huber bwd parity", &got_h_bwd, &want_h_bwd, 1e-5, 1e-4);
        }
    }
}
