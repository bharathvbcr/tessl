#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use ojas_core::{BackendCore, BackendModule, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_metal::MetalBackend;
use ojas_test_support::close::{assert_ce_gradient_close, assert_close};

pub const GIB: u64 = 1 << 30;

/// How long a call that may hang gets before the test fails. A healthy call
/// takes milliseconds; the old deadlock never returned.
pub const BOUND: Duration = Duration::from_secs(30);

/// Run `f` on a helper thread and fail the test if it has not returned in
/// [`BOUND`], so a deadlock is a failure and not a stuck run. A hung helper
/// is left behind; the process exit reaps it.
pub fn bounded<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    bounded_within(what, BOUND, f)
}

/// [`bounded`] with the bound the caller picks.
pub fn bounded_within<T: Send + 'static>(what: &str, bound: Duration, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(bound) {
        Ok(v) => v,
        Err(mpsc::RecvTimeoutError::Timeout) => panic!("{what}: no result in {bound:?}; it hung"),
        Err(mpsc::RecvTimeoutError::Disconnected) => panic!("{what}: the helper thread panicked"),
    }
}

/// `tool` (`xcrun`, or a path `xcrun -f` returned) as a command, with
/// `DEVELOPER_DIR` pointed at the Xcode app when the caller left it unset and
/// the app is installed, so the Metal toolchain is found under a
/// Command Line Tools selection too.
fn xcode_command(tool: &str) -> Command {
    let mut cmd = Command::new(tool);
    if std::env::var_os("DEVELOPER_DIR").is_none() {
        let xcode = "/Applications/Xcode.app/Contents/Developer";
        if Path::new(xcode).is_dir() {
            cmd.env("DEVELOPER_DIR", xcode);
        }
    }
    cmd
}

/// `xcrun args`' trimmed stdout; panics when it fails.
pub fn xcrun(args: &[&str]) -> String {
    let out = xcode_command("xcrun")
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

/// Compile `source` to a metallib with the flags `build.rs` gives ojas-metal's
/// kernels (`-std=metal4.0 -O2 -ffp-contract=off -fmetal-math-mode=safe`,
/// macOS 26), searching `include_dirs` for its `#include`s, and return the
/// metallib's path under `CARGO_TARGET_TMPDIR/<stem>/`.
pub fn compile_test_metallib(stem: &str, source: &str, include_dirs: &[&Path]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(stem);
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("create {}: {e}", dir.display()));
    let src = dir.join(format!("{stem}.metal"));
    let air = dir.join(format!("{stem}.air"));
    let lib = dir.join(format!("{stem}.metallib"));
    std::fs::write(&src, source).unwrap_or_else(|e| panic!("write {}: {e}", src.display()));
    let sdk = xcrun(&["--sdk", "macosx", "--show-sdk-path"]);
    let metal = xcrun(&["-f", "metal"]);
    let metallib = xcrun(&["-f", "metallib"]);
    let mut compile = xcode_command(&metal);
    compile.args([
        "-std=metal4.0",
        "-O2",
        "-ffp-contract=off",
        "-fmetal-math-mode=safe",
        "-isysroot",
        &sdk,
        "-mmacosx-version-min=26.0",
    ]);
    for inc in include_dirs {
        compile.arg("-I").arg(inc);
    }
    let status = compile
        .arg("-c")
        .arg(&src)
        .arg("-o")
        .arg(&air)
        .status()
        .expect("spawn metal");
    assert!(status.success(), "{stem}: the test kernel failed to compile");
    let status = xcode_command(&metallib)
        .arg(&air)
        .arg("-o")
        .arg(&lib)
        .status()
        .expect("spawn metallib");
    assert!(status.success(), "{stem}: the test metallib failed to link");
    lib
}

pub const CAP: u64 = 16 << 20;

pub fn metal() -> MetalBackend {
    match MetalBackend::new(Budget::new(8 * GIB)) {
        Ok(m) => m,
        Err(e) => panic!("Metal device unavailable: {e:?}"),
    }
}

pub fn metal_or_skip(budget: Budget) -> Option<MetalBackend> {
    ojas_test_support::skip::open_or_skip(
        ojas_test_support::skip::Gpu::Metal,
        "MetalBackend::new",
        MetalBackend::new(budget),
    )
}

/// The CPU reference under its reference contract. `CpuBackend::new`
/// defaults to `Numerics::Fast`; parity is judged against `Exact`.
pub fn cpu() -> CpuBackend {
    CpuBackend::new(Budget::new(8 * GIB)).with_numerics(Numerics::Exact)
}

/// Deterministic values in `[-scale, scale)`.
pub fn values(n: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 40) as f32 / (1u64 << 24) as f32;
            (2.0 * u - 1.0) * scale
        })
        .collect()
}

pub fn ids(n: usize, seed: u64, limit: u32) -> Vec<u32> {
    let mut s = seed.wrapping_mul(0x2545_F491_4F6C_DD1D).wrapping_add(7);
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % u64::from(limit)) as u32
        })
        .collect()
}

pub fn host(data: &[f32], shape: &[usize]) -> Tensor {
    match Tensor::from_f32(data, shape, &Budget::new(8 * GIB)) {
        Ok(t) => t,
        Err(e) => panic!("host tensor: {e:?}"),
    }
}

pub fn host_u32(data: &[u32], shape: &[usize]) -> Tensor {
    match Tensor::from_u32(data, shape, &Budget::new(8 * GIB)) {
        Ok(t) => t,
        Err(e) => panic!("host tensor: {e:?}"),
    }
}

pub fn rand(shape: &[usize], seed: u64, scale: f32) -> Tensor {
    host(&values(shape.iter().product(), seed, scale), shape)
}

pub fn up(m: &MetalBackend, t: &Tensor) -> Tensor {
    match m.upload(t) {
        Ok(d) => d,
        Err(e) => panic!("upload: {e:?}"),
    }
}

pub fn down(t: &Tensor) -> Vec<f32> {
    let h = match t.to_host(&Budget::new(8 * GIB)) {
        Ok(h) => h,
        Err(e) => panic!("download: {e:?}"),
    };
    match h.to_f32_vec() {
        Ok(v) => v,
        Err(e) => panic!("decode: {e:?}"),
    }
}

pub fn ok<T>(what: &str, r: Result<T, OjasError>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("{what}: {e:?}"),
    }
}

/// Elementwise `|a - b| <= atol + rtol * |b|`, with the worst index in the
/// failure message. A non-finite value on either side, an empty input or a
/// length mismatch is refused.
pub fn close(what: &str, got: &[f32], want: &[f32], atol: f32, rtol: f32) {
    ojas_test_support::close::assert_close(what, got, want, f64::from(atol), f64::from(rtol));
}

/// Run the same op on CPU (host tensors) and Metal (uploaded copies) and
/// compare every f32 output.
pub fn same_tensor(what: &str, got: &Tensor, want: &Tensor, atol: f32, rtol: f32) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    assert_eq!(got.device(), Some(ojas_core::BackendId::Metal), "{what}: residency");
    let (got, want) = (down(got), ok(what, want.to_f32_vec()));
    // The worst gap, for a report run with `--nocapture`.
    let worst = got.iter().zip(&want).map(|(g, w)| (g - w).abs()).fold(0.0f32, f32::max);
    eprintln!("MAXERR {what}: {worst:e}");
    close(what, &got, &want, atol, rtol);
}

/// The bit patterns of `v`, for exact comparisons.
pub fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// [`same_tensor`] with no tolerance: every output bit equals the
/// reference's (a `-0.0` is not a `0.0`, a NaN payload must match). For the
/// ops whose kernels form each value with the CPU's operations in the CPU's
/// order.
pub fn same_bits(what: &str, got: &Tensor, want: &Tensor) {
    assert_eq!(got.shape(), want.shape(), "{what}: shape");
    assert_eq!(got.device(), Some(ojas_core::BackendId::Metal), "{what}: residency");
    let (got, want) = (down(got), ok(what, want.to_f32_vec()));
    assert_eq!(bits(&got), bits(&want), "{what}: not bit-identical");
    eprintln!("MAXERR {what}: 0e0 (bitwise)");
}

/// A device-detected fault under the deferred-fault contract
/// (`docs/metal-deferred-faults.md` §6): the op returns `Ok`, the next
/// `sync` reports `NonFinite` naming `op`, and the sync after that is `Ok`.
/// Returns the op's value so callers can check in-place state afterwards.
pub fn deferred<T: std::fmt::Debug>(m: &MetalBackend, what: &str, r: Result<T, OjasError>, op: &str) -> T {
    let v = match r {
        Ok(v) => v,
        Err(e) => panic!("{what}: the op must record, not refuse: {e:?}"),
    };
    match m.sync() {
        Err(OjasError::NonFinite { op: got }) => {
            assert_eq!(got, op, "{what}: sync named another op")
        }
        other => panic!("{what}: sync must report NonFinite {{ {op} }}: {other:?}"),
    }
    let again = m.sync();
    assert!(again.is_ok(), "{what}: a fault is reported once: {again:?}");
    v
}

/// `t`'s values inside a larger device buffer, starting `lead` elements in:
/// a contiguous view whose byte offset is neither zero nor 16-aligned.
pub fn offset_view(m: &MetalBackend, t: &Tensor, lead: usize, seed: u64) -> Tensor {
    let mut padded = values(lead, seed, 1.0);
    padded.extend_from_slice(&ok("host", t.to_f32_vec()));
    padded.extend(values(5, seed + 1, 1.0));
    let big = up(m, &host(&padded, &[padded.len()]));
    let v = ok("narrow", big.narrow(lead * 4, t.shape(), t.strides()));
    assert!(!v.byte_offset().is_multiple_of(16), "offset not exercised");
    v
}

/// Loss and gradient on the CPU Exact reference.
pub fn cpu_ce(logits: &[f32], vocab: usize, targets: &[u32], ignore: Option<u32>) -> (f32, Vec<f32>) {
    let c = cpu();
    let rows = targets.len();
    let lt = host(logits, &[rows, vocab]);
    let tt = host_u32(targets, &[rows]);
    let loss = ok("cpu forward", c.cross_entropy_mean_forward(&lt, &tt, ignore))
        .to_f32_vec()
        .unwrap()[0];
    let grad = ok("cpu backward", c.cross_entropy_mean_backward(&lt, &tt, ignore))
        .to_f32_vec()
        .unwrap();
    (loss, grad)
}

/// The device's cross-entropy loss and gradient against CPU Exact on the same logits, in the
/// same run. This is the device-independent fact the recorded digests do not give on another
/// adapter. The loss bound is that of `cross_entropy.rs::matches_cpu_at_the_bench_vocabulary`
/// (atol 1e-5 rtol 1e-5), fixed before it was measured on the ordinary batches; the gradient
/// bound is derived (`ojas_test_support::close::ce_gradient_atol`). Both refuse NaN and infinity.
pub fn assert_ce_matches_cpu(
    what: &str,
    (loss, grad): (f32, &[f32]),
    (logits, vocab, targets, ignore): (&[f32], usize, &[u32], Option<u32>),
) {
    let (cpu_loss, cpu_grad) = cpu_ce(logits, vocab, targets, ignore);
    assert_close(&format!("{what}: loss vs CPU Exact"), &[loss], &[cpu_loss], 1e-5, 1e-5);
    let kept_rows = targets.iter().filter(|&&t| ignore != Some(t)).count();
    assert_ce_gradient_close(
        &format!("{what}: gradient vs CPU Exact"),
        grad,
        &cpu_grad,
        vocab,
        kept_rows,
    );
}

// ---- the attention forward route model ----------------------------------
//
// Written from the dispatcher's constants as ojas `05a0bf6f` (tessl `acef3d2`)
// left them, not from `attention_saving_kernel`, so a test that holds the
// planner and the dispatch counts to it is not a tautology. Every TensorOps
// call within the head-dim limit, non-empty, outside bf16 accumulation runs
// the unified forward `ojas_attn_fwd_d{width}`, single pass ("flash") or
// split-K (the same pipeline, then `ojas_attn_splitk_combine`), whether
// causal, windowed, biased or with key lengths. Under bf16 accumulation the
// bidirectional class the pre-`05a0bf6f` flash route covered runs the bf16
// entry `ojas_attn_fwd_bf16` (tessl `fe2fca9`); everything else falls back to
// the scalar `ojas_attn_gen_fwd`.

/// Query rows of one unified-forward threadgroup (`ATT_BQ`).
pub const ATTN_ROWS_PER_GROUP: usize = 32;
/// Fewest threadgroups before the single pass skips split-K (`FLASH_MIN_GROUPS`).
pub const ATTN_FLASH_MIN_GROUPS: usize = 56;
/// Keys per key tile (`XATTN_TILE`).
pub const ATTN_KEY_TILE: usize = 64;
/// Threadgroups split-K aims to launch (`XATTN_TARGET_GROUPS`).
pub const ATTN_TARGET_GROUPS: usize = 384;
/// Most key ranges per row (`XATTN_MAX_SPLITS`).
pub const ATTN_MAX_SPLITS: usize = 64;
/// Head-dim limit of the general forward and of the saving forward.
pub const ATTN_FORWARD_LIMIT: usize = 512;
pub const ATTN_SAVING_LIMIT: usize = 256;

/// The kernel family one attention forward call runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnRoute {
    /// `ojas_attn_gen_fwd`.
    Scalar,
    /// `ojas_attn_fwd_d{width}` split over key ranges, then the combine.
    SplitK,
    /// `ojas_attn_fwd_d{width}`, one pass.
    Flash,
    /// `ojas_attn_fwd_bf16` with `cross` (bf16 accumulation only).
    Bf16Cross,
}

impl AttnRoute {
    /// The name `attention_saving_kernel` reports for the route.
    pub fn planned(self) -> &'static str {
        match self {
            AttnRoute::Scalar => "scalar",
            AttnRoute::SplitK => "splitk",
            AttnRoute::Flash | AttnRoute::Bf16Cross => "flash",
        }
    }
}

/// The shape of one attention forward call, as the route model reads it.
#[derive(Clone, Copy, Debug)]
pub struct AttnCall {
    /// Batch times query heads.
    pub bh: usize,
    pub tq: usize,
    pub tk: usize,
    pub d: usize,
    pub causal: bool,
    pub window: bool,
    pub lens: bool,
    pub bias: bool,
    /// `attention_forward_saving` (limit 256) rather than `attention_forward`.
    pub saving: bool,
}

/// `(splits, per_split)` of split-K for an unforced call, as `splitk_plan`
/// computes it, or `None` when the single pass runs.
pub fn attn_splitk_plan(c: &AttnCall) -> Option<(usize, usize)> {
    if c.tq == 0 || c.tk == 0 || c.tq * (c.d + 2) > i32::MAX as usize {
        return None;
    }
    let groups = (c.tq.div_ceil(ATTN_ROWS_PER_GROUP) * c.bh).max(1);
    if groups >= ATTN_FLASH_MIN_GROUPS || c.tk <= ATTN_KEY_TILE {
        return None;
    }
    let wanted = ATTN_TARGET_GROUPS.div_ceil(groups).max(1);
    let splits = wanted.clamp(1, ATTN_MAX_SPLITS).min(c.tk.div_ceil(ATTN_KEY_TILE));
    let per_split = c.tk.div_ceil(splits).div_ceil(ATTN_KEY_TILE) * ATTN_KEY_TILE;
    let actual = c.tk.div_ceil(per_split);
    (actual > 1).then_some((actual, per_split))
}

/// The route the dispatcher takes for `c` on `m` (its TensorOps support and
/// bf16-accumulation mode).
pub fn attn_route(m: &MetalBackend, c: &AttnCall) -> AttnRoute {
    let limit = if c.saving {
        ATTN_SAVING_LIMIT
    } else {
        ATTN_FORWARD_LIMIT
    };
    let plane = |t: usize| t * c.d <= i32::MAX as usize;
    let covered = c.d <= limit && c.tq > 0 && c.tk > 0 && plane(c.tq) && plane(c.tk);
    if !m.has_tensorops() || !covered {
        return AttnRoute::Scalar;
    }
    if m.bf16_accumulation() {
        let groups = c.tq.div_ceil(ATTN_ROWS_PER_GROUP) * c.bh;
        let floor = if c.bias {
            ATTN_FLASH_MIN_GROUPS
        } else {
            ATTN_TARGET_GROUPS
        };
        let cross = matches!(c.d, 32 | 64 | 128 | 256) && !c.causal && !c.window && !c.lens && groups >= floor;
        return if cross { AttnRoute::Bf16Cross } else { AttnRoute::Scalar };
    }
    if attn_splitk_plan(c).is_some() {
        AttnRoute::SplitK
    } else {
        AttnRoute::Flash
    }
}

/// The unified forward's pipeline for head dim `d`.
pub fn attn_fwd_kernel(d: usize) -> String {
    let width = match d {
        0..=16 => 16,
        17..=32 => 32,
        33..=64 => 64,
        65..=128 => 128,
        129..=256 => 256,
        _ => 512,
    };
    format!("ojas_attn_fwd_d{width}")
}

/// Dispatches of the four attention forward kernels at head dim `d`:
/// `(unified forward, split-K combine, scalar, bf16 entry)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttnKernels {
    pub fwd: u64,
    pub combine: u64,
    pub scalar: u64,
    pub bf16: u64,
}

impl AttnKernels {
    /// The counts so far (read after `sync`).
    pub fn read(m: &MetalBackend, d: usize) -> Self {
        AttnKernels {
            fwd: m.kernel_dispatches(&attn_fwd_kernel(d)),
            combine: m.kernel_dispatches("ojas_attn_splitk_combine"),
            scalar: m.kernel_dispatches("ojas_attn_gen_fwd"),
            bf16: m.kernel_dispatches("ojas_attn_fwd_bf16"),
        }
    }
    pub fn since(self, before: Self) -> Self {
        AttnKernels {
            fwd: self.fwd - before.fwd,
            combine: self.combine - before.combine,
            scalar: self.scalar - before.scalar,
            bf16: self.bf16 - before.bf16,
        }
    }
    /// What one call on `route` dispatches.
    pub fn of(route: AttnRoute) -> Self {
        let (fwd, combine, scalar, bf16) = match route {
            AttnRoute::Scalar => (0, 0, 1, 0),
            AttnRoute::SplitK => (1, 1, 0, 0),
            AttnRoute::Flash => (1, 0, 0, 0),
            AttnRoute::Bf16Cross => (0, 0, 0, 1),
        };
        AttnKernels {
            fwd,
            combine,
            scalar,
            bf16,
        }
    }
    /// Total dispatches of one call on `route` (the combine is its own).
    pub fn dispatches(route: AttnRoute) -> u64 {
        let k = Self::of(route);
        k.fwd + k.combine + k.scalar + k.bf16
    }
}
