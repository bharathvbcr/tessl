//! Regression loss Metal kernel parity and overflow tests.
//!
//! Compiles `ojas-metal/kernels/ojas_backend.metal` with the flags `build.rs`
//! uses (`-std=metal4.0 -O2 -ffp-contract=off -fmetal-math-mode=safe`) and
//! dispatches `ojas_reg_loss_partial`, `ojas_reg_loss_finish`, and
//! `ojas_reg_loss_bwd` directly on a `tessl::runtime::GpuRuntime`.
//!
//! Run with `--test-threads=1` (as required for GPU tests in `AGENTS.md`);
//! tests also serialize metallib compilation and GPU access internally so
//! concurrent invocations cannot clobber build artifacts or contend for GPU
//! queues.
//!
//! Verifies:
//! - Forward MSE, L1, and Huber overflow-avoidance witnesses (including Huber
//!   `n == 1` with small `delta` and overflowing `pred - target`) where
//!   split-accumulator scaling returns finite losses matching the `f64`
//!   reference without spurious `ST_OUT` faults.
//! - Small-residual preservation (`n = 16_777_216` with `2^-63` MSE, `2^-126`
//!   L1, `2^-62` Huber, and non-multiple-of-chunk `n = 4097`) checked with
//!   zero absolute tolerance so scaling never underflows normal results to 0.
//! - Backward MSE overflow-avoidance witnesses (and L1/Huber backward on
//!   overflowing `pred - target`).
//! - True-overflow `ST_OUT` cases, empty-input (`n == 0`) `ST_OUT` cases, and
//!   non-finite input `ST_IN` cases.
//! - Normal-range parity against the `f64` reference across single-chunk and
//!   multi-chunk (`n > 4096`) inputs.

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use common::values;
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

static METALLIB_PATH: OnceLock<PathBuf> = OnceLock::new();
static GPU_LOCK: Mutex<()> = Mutex::new(());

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

/// Compile `ojas-metal/kernels/ojas_backend.metal` once with `build.rs` flags
/// and return the linked metallib path.
fn ojas_backend_metallib() -> &'static Path {
    METALLIB_PATH.get_or_init(|| {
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
    })
}

/// Self-contained `f64` reference matching `ojas-cpu`'s regression loss forward
/// arithmetic. Returns `None` when the reduced `f32` mean is non-finite.
fn ref_forward(pred: &[f32], target: &[f32], kind: u32, delta: f32) -> Option<f32> {
    assert_eq!(pred.len(), target.len());
    if pred.is_empty() {
        return None;
    }
    let dd = f64::from(delta);
    let mut sum = 0.0f64;
    for (&p, &t) in pred.iter().zip(target) {
        let d = f64::from(p) - f64::from(t);
        sum += match kind {
            KIND_MSE => d * d,
            KIND_L1 => d.abs(),
            KIND_HUBER => {
                let a = d.abs();
                if a <= dd {
                    0.5 * a * a
                } else {
                    dd * (a - 0.5 * dd)
                }
            }
            _ => unreachable!("unknown regression loss kind {kind}"),
        };
    }
    let mean = (sum / pred.len() as f64) as f32;
    mean.is_finite().then_some(mean)
}

/// Self-contained `f64` reference matching `ojas-cpu`'s regression loss
/// backward arithmetic. Returns `None` if any output element is non-finite.
fn ref_backward(pred: &[f32], target: &[f32], kind: u32, delta: f32) -> Option<Vec<f32>> {
    assert_eq!(pred.len(), target.len());
    let n = pred.len() as f64;
    let inv_n = 1.0f64 / n;
    let mse_scale = 2.0f64 / n;
    let dd = f64::from(delta);
    let mut out = Vec::with_capacity(pred.len());
    for (&p, &t) in pred.iter().zip(target) {
        let d = f64::from(p) - f64::from(t);
        let g = match kind {
            KIND_MSE => (mse_scale * d) as f32,
            KIND_L1 => {
                if d > 0.0 {
                    inv_n as f32
                } else if d < 0.0 {
                    (-inv_n) as f32
                } else {
                    0.0
                }
            }
            KIND_HUBER => {
                let raw = if d.abs() <= dd {
                    d
                } else if d > 0.0 {
                    dd
                } else {
                    -dd
                };
                (raw * inv_n) as f32
            }
            _ => unreachable!("unknown regression loss kind {kind}"),
        };
        if !g.is_finite() {
            return None;
        }
        out.push(g);
    }
    Some(out)
}

struct RegLossRunner {
    rt: std::sync::Arc<GpuRuntime>,
}

impl RegLossRunner {
    fn open() -> Self {
        let rt = GpuRuntime::new().expect("a Metal device");
        rt.add_metallib(ojas_backend_metallib())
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

fn with_runner<R>(f: impl FnOnce(&RegLossRunner) -> R) -> R {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let runner = RegLossRunner::open();
    f(&runner)
}

#[test]
fn forward_overflow_witnesses_match_reference() {
    with_runner(|runner| {
        // MSE witness: unscaled d * d = 4e38 overflows FLT_MAX, but (d / sqrt(4))^2 = 1e38 is finite.
        {
            let pred = [2.0e19f32, 0.0, 0.0, 0.0];
            let target = [0.0f32; 4];
            let (got, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
            let want = ref_forward(&pred, &target, KIND_MSE, 1.0).expect("finite mse witness");
            assert_eq!(st, [0, 0], "MSE witness must not flag ST_IN or ST_OUT");
            assert!(got.is_finite(), "MSE witness must be finite, got {got}");
            assert_close("mse forward witness", &[got], &[want], 0.0, 1e-5);
        }

        // L1 witness 1: unscaled sum 2e38 + 2e38 overflows, but mean is 2e38.
        {
            let pred = [2.0e38f32, 2.0e38];
            let target = [0.0f32, 0.0];
            let (got, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
            let want = ref_forward(&pred, &target, KIND_L1, 1.0).expect("finite l1 sum witness");
            assert_eq!(st, [0, 0], "L1 sum witness must not flag ST_IN or ST_OUT");
            assert!(got.is_finite(), "L1 sum witness must be finite, got {got}");
            assert_close("l1 forward sum witness", &[got], &[want], 0.0, 1e-5);
        }

        // L1 witness 2: d = pv - tv overflows to +inf, but |pv/n - tv/n| = 2e38 is finite.
        {
            let pred = [2.0e38f32, 0.0];
            let target = [-2.0e38f32, 0.0];
            let (got, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
            let want = ref_forward(&pred, &target, KIND_L1, 1.0).expect("finite l1 sub witness");
            assert_eq!(st, [0, 0], "L1 sub witness must not flag ST_IN or ST_OUT");
            assert!(got.is_finite(), "L1 sub witness must be finite, got {got}");
            assert_close("l1 forward sub witness", &[got], &[want], 0.0, 1e-5);
        }

        // Huber witness 1 (quadratic branch): unscaled sum 2e38 + 2e38 overflows, mean is 1e38.
        {
            let pred = [2.0e19f32, 2.0e19, 0.0, 0.0];
            let target = [0.0f32; 4];
            let delta = 3.0e19f32;
            let (got, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
            let want = ref_forward(&pred, &target, KIND_HUBER, delta).expect("finite huber quad witness");
            assert_eq!(st, [0, 0], "Huber quad witness must not flag ST_IN or ST_OUT");
            assert!(got.is_finite(), "Huber quad witness must be finite, got {got}");
            assert_close("huber forward quad witness", &[got], &[want], 0.0, 1e-5);
        }

        // Huber witness 2 (linear branch, finite d): unscaled delta * (a - 0.5 * delta) overflows.
        {
            let pred = [1.0e20f32, 0.0, 0.0, 0.0];
            let target = [0.0f32; 4];
            let delta = 1.0e19f32;
            let (got, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
            let want = ref_forward(&pred, &target, KIND_HUBER, delta).expect("finite huber linear witness");
            assert_eq!(st, [0, 0], "Huber linear witness must not flag ST_IN or ST_OUT");
            assert!(got.is_finite(), "Huber linear witness must be finite, got {got}");
            assert_close("huber forward linear witness", &[got], &[want], 0.0, 1e-5);
        }

        // Huber witness 3 (linear branch, overflowing d = pv - tv, n = 2): mean is 2e38.
        {
            let pred = [2.0e38f32, 0.0];
            let target = [-2.0e38f32, 0.0];
            let delta = 1.0f32;
            let (got, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
            let want = ref_forward(&pred, &target, KIND_HUBER, delta).expect("finite huber sub witness");
            assert_eq!(st, [0, 0], "Huber sub witness must not flag ST_IN or ST_OUT");
            assert!(got.is_finite(), "Huber sub witness must be finite, got {got}");
            assert_close("huber forward sub witness", &[got], &[want], 0.0, 1e-5);
        }

        // Huber witness 4 (linear branch, n = 1, overflowing d, small delta): 0.5 * 4e38 = 2e38 is finite.
        {
            let pred = [2.0e38f32];
            let target = [-2.0e38f32];
            let delta = 0.5f32;
            let (got, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
            let want = ref_forward(&pred, &target, KIND_HUBER, delta).expect("finite huber n=1 small-delta witness");
            assert_eq!(st, [0, 0], "Huber n=1 small-delta must not flag ST_IN or ST_OUT");
            assert!(got.is_finite(), "Huber n=1 small-delta must be finite, got {got}");
            assert_close("huber forward n=1 small-delta", &[got], &[want], 0.0, 1e-5);
        }
    });
}

#[test]
fn small_residuals_preserve_normal_losses_without_underflow() {
    with_runner(|runner| {
        let n = 16_777_216usize; // 2^24
        let zeros = vec![0.0f32; n];

        // MSE: pred = 2^-63, d^2 = 2^-126 (normal f32). Pre-scaling by inv_sqrt_n = 2^-12
        // would produce s = 2^-75 and s^2 = 2^-150 -> 0.0; split accumulator preserves 2^-126.
        {
            let pred = vec![2.0f32.powi(-63); n];
            let (got, st) = runner.forward(&pred, &zeros, KIND_MSE, 1.0);
            let want = ref_forward(&pred, &zeros, KIND_MSE, 1.0).expect("finite small mse");
            assert_eq!(st, [0, 0], "small MSE must not flag ST_IN or ST_OUT");
            assert_close("small mse n=2^24", &[got], &[want], 0.0, 1e-5);
        }

        // L1: pred = 2^-126 (FLT_MIN). Pre-scaling by inv_n = 2^-24 would underflow to 0.0.
        {
            let pred = vec![2.0f32.powi(-126); n];
            let (got, st) = runner.forward(&pred, &zeros, KIND_L1, 1.0);
            let want = ref_forward(&pred, &zeros, KIND_L1, 1.0).expect("finite small l1");
            assert_eq!(st, [0, 0], "small L1 must not flag ST_IN or ST_OUT");
            assert_close("small l1 n=2^24", &[got], &[want], 0.0, 1e-5);
        }

        // Huber quadratic: pred = 2^-62, 0.5 * d^2 = 2^-125 (normal f32).
        {
            let pred = vec![2.0f32.powi(-62); n];
            let (got, st) = runner.forward(&pred, &zeros, KIND_HUBER, 1.0);
            let want = ref_forward(&pred, &zeros, KIND_HUBER, 1.0).expect("finite small huber");
            assert_eq!(st, [0, 0], "small Huber must not flag ST_IN or ST_OUT");
            assert_close("small huber n=2^24", &[got], &[want], 0.0, 1e-5);
        }

        // Non-multiple-of-chunk size (4097 = 1 full chunk + 1-element tail chunk) at FLT_MIN.
        {
            let n_tail = REG_LOSS_CHUNK + 1;
            let pred = vec![2.0f32.powi(-126); n_tail];
            let target = vec![0.0f32; n_tail];
            let (got, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
            let want = ref_forward(&pred, &target, KIND_L1, 1.0).expect("finite tail l1");
            assert_eq!(st, [0, 0], "small tail L1 must not flag ST_IN or ST_OUT");
            assert_close("small l1 n=4097", &[got], &[want], 0.0, 1e-5);
        }
    });
}

#[test]
fn backward_overflow_witnesses_match_reference() {
    with_runner(|runner| {
        // MSE backward witness: pv - tv overflows to +/-inf, but (2 / n) * (pv - tv) is finite.
        {
            let pred = [2.0e38f32, -2.0e38, 1.0, 0.0];
            let target = [-2.0e38f32, 2.0e38, 1.0, 0.0];
            let (got, st) = runner.backward(&pred, &target, KIND_MSE, 1.0);
            let want = ref_backward(&pred, &target, KIND_MSE, 1.0).expect("finite mse bwd n=4");
            assert_eq!(st, [0, 0], "MSE bwd n=4 must not flag ST_IN or ST_OUT");
            assert_close("mse backward witness n=4", &got, &want, 0.0, 1e-5);
        }

        {
            let pred = [2.0e38f32, 0.0, 0.0];
            let target = [-2.0e38f32, 0.0, 0.0];
            let (got, st) = runner.backward(&pred, &target, KIND_MSE, 1.0);
            let want = ref_backward(&pred, &target, KIND_MSE, 1.0).expect("finite mse bwd n=3");
            assert_eq!(st, [0, 0], "MSE bwd n=3 must not flag ST_IN or ST_OUT");
            assert_close("mse backward witness n=3", &got, &want, 0.0, 1e-5);
        }

        // L1 and Huber backward with overflowing pv - tv remain finite and match reference.
        {
            let pred = [2.0e38f32, -2.0e38];
            let target = [-2.0e38f32, 2.0e38];
            let (got_l1, st_l1) = runner.backward(&pred, &target, KIND_L1, 1.0);
            let want_l1 = ref_backward(&pred, &target, KIND_L1, 1.0).expect("finite l1 bwd");
            assert_eq!(st_l1, [0, 0], "L1 bwd must not flag ST_IN or ST_OUT");
            assert_close("l1 backward overflow d", &got_l1, &want_l1, 0.0, 1e-5);

            let delta = 1.5f32;
            let (got_h, st_h) = runner.backward(&pred, &target, KIND_HUBER, delta);
            let want_h = ref_backward(&pred, &target, KIND_HUBER, delta).expect("finite huber bwd");
            assert_eq!(st_h, [0, 0], "Huber bwd must not flag ST_IN or ST_OUT");
            assert_close("huber backward overflow d", &got_h, &want_h, 0.0, 1e-5);
        }
    });
}

#[test]
fn true_overflow_empty_and_nonfinite_inputs_flag_status() {
    with_runner(|runner| {
        // Empty input (n == 0) must flag ST_OUT and produce NaN (matching 0 / 0).
        for kind in [KIND_MSE, KIND_L1, KIND_HUBER] {
            let (got, st) = runner.forward(&[], &[], kind, 1.0);
            assert_eq!(st[ST_IN], 0, "empty input kind={kind} must not flag ST_IN");
            assert_ne!(st[ST_OUT], 0, "empty input kind={kind} must flag ST_OUT");
            assert!(got.is_nan(), "empty input kind={kind} must return NaN, got {got}");
            assert!(ref_forward(&[], &[], kind, 1.0).is_none());
        }

        // Forward MSE true overflow: n == 1 with d = 2e19 => d^2 = 4e38 > FLT_MAX.
        {
            let pred = [2.0e19f32];
            let target = [0.0f32];
            let (_, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
            assert_eq!(st[ST_IN], 0);
            assert_ne!(st[ST_OUT], 0, "MSE n=1 true overflow must flag ST_OUT");
            assert!(ref_forward(&pred, &target, KIND_MSE, 1.0).is_none());
        }

        // Forward MSE true overflow when pv - tv overflows even with n == 4.
        {
            let pred = [2.0e38f32, 0.0, 0.0, 0.0];
            let target = [-2.0e38f32, 0.0, 0.0, 0.0];
            let (_, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
            assert_eq!(st[ST_IN], 0);
            assert_ne!(st[ST_OUT], 0, "MSE overflowing d must flag ST_OUT");
            assert!(ref_forward(&pred, &target, KIND_MSE, 1.0).is_none());
        }

        // Forward L1 true overflow: n == 1 with opposite-sign 2e38.
        {
            let pred = [2.0e38f32];
            let target = [-2.0e38f32];
            let (_, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
            assert_eq!(st[ST_IN], 0);
            assert_ne!(st[ST_OUT], 0, "L1 n=1 true overflow must flag ST_OUT");
            assert!(ref_forward(&pred, &target, KIND_L1, 1.0).is_none());
        }

        // Forward Huber true overflow: n == 1 with opposite-sign 2e38 and delta = 1.0.
        {
            let pred = [2.0e38f32];
            let target = [-2.0e38f32];
            let (_, st) = runner.forward(&pred, &target, KIND_HUBER, 1.0);
            assert_eq!(st[ST_IN], 0);
            assert_ne!(st[ST_OUT], 0, "Huber n=1 true overflow must flag ST_OUT");
            assert!(ref_forward(&pred, &target, KIND_HUBER, 1.0).is_none());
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
            assert!(ref_backward(&pred, &target, KIND_MSE, 1.0).is_none());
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
    });
}

#[test]
fn normal_range_parity_with_reference() {
    with_runner(|runner| {
        for (seed, n) in [(1u64, 37usize), (2, 5000)] {
            let pred = values(n, seed * 11, 4.0);
            let target = values(n, seed * 17 + 3, 4.0);

            // MSE forward & backward
            let (got_mse, st) = runner.forward(&pred, &target, KIND_MSE, 1.0);
            assert_eq!(st, [0, 0]);
            let want_mse = ref_forward(&pred, &target, KIND_MSE, 1.0).expect("ref mse fwd");
            assert_close("mse fwd parity", &[got_mse], &[want_mse], 1e-5, 1e-4);

            let (got_mse_bwd, st) = runner.backward(&pred, &target, KIND_MSE, 1.0);
            assert_eq!(st, [0, 0]);
            let want_mse_bwd = ref_backward(&pred, &target, KIND_MSE, 1.0).expect("ref mse bwd");
            assert_close("mse bwd parity", &got_mse_bwd, &want_mse_bwd, 1e-5, 1e-4);

            // L1 forward & backward
            let (got_l1, st) = runner.forward(&pred, &target, KIND_L1, 1.0);
            assert_eq!(st, [0, 0]);
            let want_l1 = ref_forward(&pred, &target, KIND_L1, 1.0).expect("ref l1 fwd");
            assert_close("l1 fwd parity", &[got_l1], &[want_l1], 1e-5, 1e-4);

            let (got_l1_bwd, st) = runner.backward(&pred, &target, KIND_L1, 1.0);
            assert_eq!(st, [0, 0]);
            let want_l1_bwd = ref_backward(&pred, &target, KIND_L1, 1.0).expect("ref l1 bwd");
            assert_close("l1 bwd parity", &got_l1_bwd, &want_l1_bwd, 1e-5, 1e-4);

            // Huber forward & backward across multiple delta values
            for delta in [0.5f32, 1.0, 2.5] {
                let (got_h, st) = runner.forward(&pred, &target, KIND_HUBER, delta);
                assert_eq!(st, [0, 0]);
                let want_h = ref_forward(&pred, &target, KIND_HUBER, delta).expect("ref huber fwd");
                assert_close("huber fwd parity", &[got_h], &[want_h], 1e-5, 1e-4);

                let (got_h_bwd, st) = runner.backward(&pred, &target, KIND_HUBER, delta);
                assert_eq!(st, [0, 0]);
                let want_h_bwd = ref_backward(&pred, &target, KIND_HUBER, delta).expect("ref huber bwd");
                assert_close("huber bwd parity", &got_h_bwd, &want_h_bwd, 1e-5, 1e-4);
            }
        }
    });
}
