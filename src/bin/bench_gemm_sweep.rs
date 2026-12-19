//! GEMM shape sweep: TensorOps vs simdgroup, JSON out for cross-runtime compare.
//!
//! Companion to `bench/gemm_sweep_mlx.py` (MLX + PyTorch MPS lanes). Protocol is
//! pinned to match: same shapes, same warmup/iters, **synchronize every iteration**
//! so no lane hides dispatch cost behind pipelining, median over iters.
//!
//! `--dump-parity DIR` is a separate job from the timing sweep: it runs every
//! lane once per seed on `BENCH_PARITY_SHAPE` and writes A/B/C as .npy, plus the
//! manifest `gemm_parity` scores against. `BENCH_PARITY_SEEDS` sets the draw
//! count and `BENCH_PARITY_DIST` the operand distribution. Every argument and
//! environment rejection happens before the GPU is touched, so the contract is
//! checkable on a machine with no device (`tests/bench_gemm_sweep_cli.rs`).
//!
//! `--paired-peaks [--out PATH]`: runs repeated interleaved rounds (`BENCH_ROUNDS`,
//! default 6, minimum 4) with inline `f64` parity on every round, enforces the
//! 10% baseline self-spread guard (`common::SELF_SPREAD_LIMIT`, exiting 3 on
//! noise-floor violations), stamps `git_sha`, `torch_version`, `mlx_version`,
//! `macos_version`, and `device_name`, and keeps `tf32-relaxed` peaks strictly
//! separate from precision-matched `bf16` and exact `f32` peaks.
//!
//! `--dump-metallib PATH` writes the metallib bytes this binary embeds and exits
//! without touching the GPU. The `kernel_coverage` bin reads the kernel census
//! from that file, so it audits the library the benchmarks actually run.

mod common;

use common::parity::{reference_gemm_f32, verify_inline_parity};
use common::{
    env_mxnxk_shapes, env_usize, fill, fill_dist, jstr, median, self_spread, Dist, SELF_SPREAD_LIMIT,
};
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;
use tessl::gemm::{cast_f32_to_bf16, gemm, GemmBackend};
use tessl::npy::write_npy_f32;
use tessl::runtime::GpuRuntime;
use tessl::tensor::Tensor;

/// (M, N, K, label). A square ladder plus the projection shapes a transformer
/// layer actually issues: QKV, MLP up and down, and a tall reduction.
const SHAPES: &[(usize, usize, usize, &str)] = &[
    (512, 512, 512, "square_512"),
    (1024, 1024, 1024, "square_1024"),
    (2048, 2048, 2048, "square_2048"),
    (4096, 4096, 4096, "square_4096"),
    (2048, 768, 768, "qkv_proj"),
    (8192, 3072, 768, "mlp_up"),
    (8192, 768, 3072, "mlp_down"),
    (4096, 4096, 1024, "tall_k1024"),
];

/// The shape `--dump-parity` scores when `BENCH_PARITY_SHAPE` is unset.
///
/// One shape per invocation rather than the whole ladder is deliberate: the
/// ladder at eight draws is ~12 GB of .npy, so `gemm_parity ladder` walks it one
/// label at a time and deletes as it goes. Forward error grows with K, so any
/// single shape is a floor across the ladder rather than a bound.
const DEFAULT_PARITY_SHAPE: &str = "square_1024";

/// Default operand draws for the parity dump. One draw cannot separate a real
/// error bound from a lucky sample; the scorer reports the worst across all of
/// them rather than the last.
const DEFAULT_PARITY_SEEDS: usize = 8;

/// A shape resolved at runtime: (M, N, K, label).
type Shape = (usize, usize, usize, String);

/// One measured or scored lane: (name, backend, A operand, B operand).
type Lane = (String, GemmBackend, Tensor, Tensor);

fn time_backend(
    rt: &GpuRuntime,
    a: &Tensor,
    b: &Tensor,
    c: &Tensor,
    backend: GemmBackend,
    warmup: usize,
    iters: usize,
) -> Result<Vec<f64>, String> {
    for _ in 0..warmup {
        gemm(a, b, c, backend)?;
        rt.synchronize()?;
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        gemm(a, b, c, backend)?;
        rt.synchronize()?;
        samples.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    Ok(samples)
}

/// Resolve `BENCH_PARITY_SHAPE` against the ladder.
///
/// An unknown label lists the valid ones rather than falling back to the
/// default: silently scoring a shape other than the one asked for is the same
/// defect as silently scoring fewer lanes than asked for.
fn parity_shape_from_env() -> Result<(usize, usize, usize, &'static str), String> {
    let want = match std::env::var("BENCH_PARITY_SHAPE") {
        Ok(v) => v.trim().to_string(),
        Err(std::env::VarError::NotPresent) => DEFAULT_PARITY_SHAPE.to_string(),
        Err(e) => return Err(format!("BENCH_PARITY_SHAPE: {e}")),
    };
    SHAPES.iter().find(|(.., l)| *l == want).copied().ok_or_else(|| {
        let all: Vec<&str> = SHAPES.iter().map(|(.., l)| *l).collect();
        format!("BENCH_PARITY_SHAPE={want:?} is not a ladder label; expected one of {all:?}")
    })
}

/// tf32 is a runtime mode rather than a dtype, so the lane name selects it.
/// Both callers route through here and both clear it afterwards: leaving it
/// latched leaked relaxed precision into whatever ran next.
fn relaxed_for(lane: &str) -> bool {
    lane == "tensorops-tf32"
}

/// The lane list has one construction site so the parity dump and the timing
/// sweep can never disagree about what "every lane" means.
///
/// Must be rebuilt whenever A or B change: `cast_f32_to_bf16` snapshots its
/// source into a fresh tensor, so a list built once and reused across operand
/// draws would keep serving the first draw's bf16 operands while the f32 lanes
/// moved on.
fn build_lanes(
    rt: &GpuRuntime,
    a: &Tensor,
    b: &Tensor,
    (m, n, k): (usize, usize, usize),
    backends: &[(&str, GemmBackend)],
) -> Result<Vec<Lane>, String> {
    let mut lanes: Vec<Lane> = Vec::new();
    for &(bname, backend) in backends {
        lanes.push((format!("{bname}-f32"), backend, a.view(&[m, k], 0), b.view(&[k, n], 0)));
    }
    if rt.has_tensorops() {
        // bf16 operands, f32 accumulate: the path `gemm_train` takes under
        // PrecisionMode::Bf16.
        lanes.push((
            "tensorops-bf16".to_string(),
            GemmBackend::TensorOps,
            cast_f32_to_bf16(a)?,
            cast_f32_to_bf16(b)?,
        ));
        // tf32-class relaxed precision on f32 operands (opt-in --tf32 path).
        // Without this lane the relaxed-f32 kernels never appear in any
        // cross-runtime comparison, because a sweep that only toggles dtype
        // cannot see a runtime mode.
        lanes.push((
            "tensorops-tf32".to_string(),
            GemmBackend::TensorOps,
            a.view(&[m, k], 0),
            b.view(&[k, n], 0),
        ));
    }
    Ok(lanes)
}

/// Everything `--dump-parity` needs, resolved from the command line and the
/// environment before the GPU exists.
struct DumpPlan {
    dir: String,
    shape: (usize, usize, usize, &'static str),
    dist: Dist,
    seeds: usize,
}

impl DumpPlan {
    fn from_env(dir: String) -> Result<Self, String> {
        // BENCH_SHAPES relabels every shape, so it never matched the parity
        // label and the dump quietly produced nothing at all. Rejecting the
        // pair is the only outcome that cannot be mistaken for a check that ran.
        if std::env::var_os("BENCH_SHAPES").is_some() {
            return Err("BENCH_SHAPES does not apply to --dump-parity; select the parity \
                 shape with BENCH_PARITY_SHAPE (a ladder label) rather than \
                 have BENCH_SHAPES silently ignored"
                .to_string());
        }
        let shape = parity_shape_from_env()?;
        let dist = match std::env::var("BENCH_PARITY_DIST") {
            Ok(v) => Dist::parse(v.trim())?,
            Err(std::env::VarError::NotPresent) => Dist::Uniform,
            Err(e) => return Err(format!("BENCH_PARITY_DIST: {e}")),
        };
        let seeds = env_usize("BENCH_PARITY_SEEDS", DEFAULT_PARITY_SEEDS, 1)?;
        Ok(DumpPlan {
            dir,
            shape,
            dist,
            seeds,
        })
    }
}

/// Numeric-parity dump: every lane, every seed, one shape.
///
/// This is deliberately not folded into the timing loop. When it was, the
/// dumped C was whatever the last timed iteration happened to leave in the
/// buffer: under `BENCH_ITERS=0 BENCH_WARMUP=0` that was a buffer no gemm had
/// ever written, dumped and scored as though it were a result. The dump also
/// used to be filtered to `-f32` lane names, which left tensorops-bf16 and
/// tensorops-tf32, the two lanes carrying the headline speed ratios, out of
/// the only numeric check that scores tessl and the runtimes it is compared
/// against on one reference.
fn dump_parity(
    // `alloc_tensor_f32` takes `self: &Arc<Self>`, so this cannot narrow to
    // `&GpuRuntime` the way the other helpers do.
    rt: &Arc<GpuRuntime>,
    plan: &DumpPlan,
    backends: &[(&str, GemmBackend)],
) -> Result<(), String> {
    let (m, n, k, label) = plan.shape;
    let (dist, seeds) = (plan.dist, plan.seeds);

    let d = Path::new(&plan.dir);
    std::fs::create_dir_all(d).map_err(|e| format!("mkdir {}: {e}", d.display()))?;

    let a = rt.alloc_tensor_f32(&[m, k])?;
    let b = rt.alloc_tensor_f32(&[k, n])?;
    let c = rt.alloc_tensor_f32(&[m, n])?;
    // A kernel that writes nothing must not inherit the previous lane's result
    // and score as if it had run. Pre-zeroing turns that into ~1.0 relative
    // error, which is loud, instead of a clean pass.
    let zero = vec![0f32; m * n];

    let mut lane_names: Vec<String> = Vec::new();
    let mut result = Ok(());
    'seeds: for s in 0..seeds {
        let sd = d.join(format!("seed_{s:02}"));
        if let Err(e) = std::fs::create_dir_all(&sd) {
            result = Err(format!("mkdir {}: {e}", sd.display()));
            break 'seeds;
        }
        // Seed 0 is the historical (1, 2) draw, so the single-seed number this
        // replaces stays reproducible as seed_00.
        let a_host = fill_dist(m * k, 2 * s as u64 + 1, dist);
        let b_host = fill_dist(k * n, 2 * s as u64 + 2, dist);
        // The scorer rejects non-finite operands; catching it here names the
        // distribution instead of blaming the dump.
        if let Some(bad) = a_host.iter().chain(&b_host).find(|v| !v.is_finite()) {
            result = Err(format!("{} seed {s}: operand {bad} is not finite", dist.name()));
            break 'seeds;
        }
        a.buffer.write_f32(&a_host);
        b.buffer.write_f32(&b_host);

        let lanes = match build_lanes(rt, &a, &b, (m, n, k), backends) {
            Ok(v) => v,
            Err(e) => {
                result = Err(e);
                break 'seeds;
            }
        };
        let now: Vec<String> = lanes.iter().map(|(l, ..)| l.clone()).collect();
        if s == 0 {
            lane_names = now;
        } else if now != lane_names {
            // Cheap, and it is the assumption the manifest encodes: one lane
            // list describes every seed directory.
            result = Err(format!("lane set changed between seeds: {lane_names:?} then {now:?}"));
            break 'seeds;
        }

        if let Err(e) = write_npy_f32(&sd.join("parity_a.npy"), &[m, k], &a_host)
            .and_then(|()| write_npy_f32(&sd.join("parity_b.npy"), &[k, n], &b_host))
        {
            result = Err(e);
            break 'seeds;
        }

        for (lane, backend, la, lb) in &lanes {
            rt.set_relaxed_precision(relaxed_for(lane));
            c.buffer.write_f32(&zero);
            if let Err(e) = gemm(la, lb, &c, *backend).and_then(|()| rt.synchronize()) {
                result = Err(format!("lane {lane} seed {s}: {e}"));
                break 'seeds;
            }
            let out = c.buffer.read_f32()[..m * n].to_vec();
            if let Some(i) = out.iter().position(|v| !v.is_finite()) {
                result = Err(format!(
                    "lane {lane} seed {s}: non-finite output {} at element {i}; \
                     refusing to dump a result the scorer would report as a number",
                    out[i]
                ));
                break 'seeds;
            }
            if let Err(e) = write_npy_f32(&sd.join(format!("parity_c_{lane}.npy")), &[m, n], &out) {
                result = Err(e);
                break 'seeds;
            }
        }
        eprintln!(
            "parity {label}/{} seed {s} / {seeds}: {} lanes dumped",
            dist.name(),
            lanes.len()
        );
    }
    // Cleared on every exit path, success or not. This is process-global GPU
    // state and a latched `true` is invisible at the next call site.
    rt.set_relaxed_precision(false);
    result?;

    // Written last, and only on success, so an interrupted dump leaves no
    // manifest and the scorer refuses it outright rather than reporting a
    // partial run as a complete one.
    let lanes_json: Vec<String> = lane_names.iter().map(|l| format!("{l:?}")).collect();
    let seeds_json: Vec<String> = (0..seeds).map(|s| format!("\"seed_{s:02}\"")).collect();
    std::fs::write(
        d.join("parity_manifest.json"),
        format!(
            r#"{{"shape":"{label}","dist":"{}","m":{m},"n":{n},"k":{k},"lanes":[{}],"seeds":[{}]}}"#,
            dist.name(),
            lanes_json.join(","),
            seeds_json.join(",")
        ),
    )
    .map_err(|e| format!("write manifest: {e}"))?;
    eprintln!(
        "parity dump complete: {} lanes x {seeds} seeds at {label}/{} -> {}",
        lane_names.len(),
        dist.name(),
        d.display()
    );
    Ok(())
}

/// The metallib `build.rs` produced, as the runtime embeds it
/// (`include_bytes!` of the same artifact in `src/runtime.rs`).
#[cfg(tessl_embedded_metallib)]
fn embedded_metallib() -> Result<&'static [u8], String> {
    Ok(include_bytes!(env!("TESSL_METALLIB")))
}

#[cfg(not(tessl_embedded_metallib))]
fn embedded_metallib() -> Result<&'static [u8], String> {
    Err("this build embeds no metallib (docs.rs-style build)".to_string())
}

fn dump_metallib(path: &str) -> Result<(), String> {
    let bytes = embedded_metallib()?;
    common::atomic_write(Path::new(path), bytes).map_err(|e| format!("--dump-metallib {e}"))
}

fn main() -> Result<(), String> {
    // Wrapped so every exit path, an error included, prints the trace.
    let outcome = run();
    common::emit_kernel_trace();
    outcome
}

/// Runtime and host provenance stamped on every emitted JSON row.
struct SweepMetadata {
    git_sha: String,
    torch_version: String,
    mlx_version: String,
    macos_version: String,
    device_name: String,
}

fn probe_command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(program).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (!text.is_empty()).then_some(text)
}

fn probe_python_package(pkg: &str) -> String {
    let code = format!("import importlib.metadata as m; print(m.version({pkg:?}))");
    probe_command_stdout("python3", &["-I", "-c", &code]).unwrap_or_else(|| "unavailable".to_string())
}

fn collect_metadata(device_name: String) -> SweepMetadata {
    let git_sha = probe_command_stdout("git", &["rev-parse", "HEAD"]).unwrap_or_else(|| "unknown".to_string());
    let torch_version = probe_python_package("torch");
    let mlx_version = probe_python_package("mlx");
    let macos_version =
        probe_command_stdout("sw_vers", &["-productVersion"]).unwrap_or_else(|| std::env::consts::OS.to_string());
    let trimmed_device = device_name.trim();
    let device_name = if trimmed_device.is_empty() {
        "unknown".to_string()
    } else {
        trimmed_device.to_string()
    };
    SweepMetadata {
        git_sha,
        torch_version,
        mlx_version,
        macos_version,
        device_name,
    }
}

fn backend_suffix_from_env() -> Result<String, String> {
    match std::env::var("BENCH_BACKEND_SUFFIX") {
        Ok(v) => {
            if !v.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
                return Err(format!(
                    "BENCH_BACKEND_SUFFIX={v:?} may contain only ASCII letters, digits, '_' and '-'"
                ));
            }
            Ok(v)
        }
        Err(std::env::VarError::NotPresent) => Ok(String::new()),
        Err(e) => Err(format!("BENCH_BACKEND_SUFFIX: {e}")),
    }
}

/// One aggregated `(shape, lane)` observation from `--paired-peaks`.
#[derive(Clone, Debug)]
struct PairedPeakRow {
    shape: String,
    backend: String,
    m: usize,
    n: usize,
    k: usize,
    median_ms: f64,
    gflops: f64,
    self_spread: f64,
    parity_higham: f64,
}

/// Summarize one `(shape, lane)` across `rounds` per-round median timings (ms),
/// enforcing the 10% baseline self-spread guard (`SELF_SPREAD_LIMIT`).
fn evaluate_paired_peak_row(
    shape: &str,
    backend: &str,
    (m, n, k): (usize, usize, usize),
    round_medians_ms: &[f64],
    worst_parity_higham: f64,
) -> Result<(PairedPeakRow, bool), String> {
    if round_medians_ms.is_empty() {
        return Err(format!("{shape}/{backend}: no rounds recorded"));
    }
    let med = median(round_medians_ms.to_vec())?;
    if !med.is_finite() || med <= 0.0 {
        return Err(format!("{shape}/{backend}: non-positive median {med} ms across rounds"));
    }
    let spread = self_spread(round_medians_ms);
    let stable = spread.is_finite() && spread <= SELF_SPREAD_LIMIT;
    let flop = 2.0 * m as f64 * n as f64 * k as f64;
    let gflops = flop / (med * 1e6);
    Ok((
        PairedPeakRow {
            shape: shape.to_string(),
            backend: backend.to_string(),
            m,
            n,
            k,
            median_ms: med,
            gflops,
            self_spread: spread,
            parity_higham: worst_parity_higham,
        },
        stable,
    ))
}

fn best_peak_for_backend<'a>(rows: &'a [PairedPeakRow], backend: &str) -> Option<&'a PairedPeakRow> {
    rows.iter()
        .filter(|r| r.backend == backend)
        .max_by(|a, b| a.gflops.total_cmp(&b.gflops))
}

fn format_peak_entry(row: &PairedPeakRow) -> String {
    format!(
        r#"{{"backend":{},"shape":{},"m":{},"n":{},"k":{},"median_ms":{:.6},"gflops":{:.3},"self_spread":{:.6},"parity_checked":true,"parity_higham":{:.6}}}"#,
        json_quote(&row.backend),
        json_quote(&row.shape),
        row.m,
        row.n,
        row.k,
        row.median_ms,
        row.gflops,
        row.self_spread,
        row.parity_higham,
    )
}

/// Format the provenance-stamped `--paired-peaks` JSON artifact, keeping
/// `tf32-relaxed` strictly separate from precision-matched `bf16` and exact `f32`.
fn format_paired_peaks_json(
    meta: &SweepMetadata,
    rounds: usize,
    iters: usize,
    warmup: usize,
    rows: &[PairedPeakRow],
) -> String {
    let mut matched = Vec::new();
    for lane in ["tensorops-bf16", "tensorops-f32"] {
        if let Some(best) = best_peak_for_backend(rows, lane) {
            matched.push(format_peak_entry(best));
        }
    }
    let mut trading = Vec::new();
    if let Some(best) = best_peak_for_backend(rows, "tensorops-tf32") {
        trading.push(format_peak_entry(best));
    }
    let row_json: Vec<String> = rows.iter().map(format_peak_entry).collect();
    format!(
        "{{\n  \"git_sha\": {},\n  \"torch_version\": {},\n  \"mlx_version\": {},\n  \"macos_version\": {},\n  \"device_name\": {},\n  \"rounds\": {rounds},\n  \"iters\": {iters},\n  \"warmup\": {warmup},\n  \"max_self_spread\": {:.2},\n  \"parity_checked\": true,\n  \"precision_matched_peaks\": [{}],\n  \"accuracy_trading_peaks\": [{}],\n  \"rows\": [{}]\n}}\n",
        json_quote(&meta.git_sha),
        json_quote(&meta.torch_version),
        json_quote(&meta.mlx_version),
        json_quote(&meta.macos_version),
        json_quote(&meta.device_name),
        SELF_SPREAD_LIMIT,
        matched.join(", "),
        trading.join(", "),
        row_json.join(", "),
    )
}

/// What the timing sweep needs, resolved before the GPU exists: a malformed
/// count must not cost a device init, and must not silently run the default.
struct SweepPlan {
    warmup: usize,
    iters: usize,
    rounds: usize,
    paired_peaks: bool,
    out_path: Option<String>,
    shapes: Vec<Shape>,
    backend_suffix: String,
}

impl SweepPlan {
    fn from_args_and_env(args: &[String]) -> Result<Self, String> {
        let mut paired_peaks = false;
        let mut out_path = None;
        let mut i = 1;
        while i < args.len() {
            match args[i].as_str() {
                "--paired-peaks" => {
                    paired_peaks = true;
                    i += 1;
                }
                "--out" => {
                    let p = args.get(i + 1).ok_or("--out requires a PATH")?;
                    out_path = Some(p.clone());
                    i += 2;
                }
                other => {
                    return Err(format!("bench_gemm_sweep: unknown argument {other:?}"));
                }
            }
        }
        let warmup = env_usize("BENCH_WARMUP", 10, 0)?;
        let iters = env_usize("BENCH_ITERS", 50, 1)?;
        let rounds = if paired_peaks {
            env_usize("BENCH_ROUNDS", 6, 4)?
        } else {
            1
        };
        let shapes = match env_mxnxk_shapes()? {
            Some(v) => v,
            None => SHAPES.iter().map(|&(m, n, k, l)| (m, n, k, l.to_string())).collect(),
        };
        let backend_suffix = backend_suffix_from_env()?;
        Ok(SweepPlan {
            warmup,
            iters,
            rounds,
            paired_peaks,
            out_path,
            shapes,
            backend_suffix,
        })
    }
}

fn run_paired_peaks(
    rt: &Arc<GpuRuntime>,
    backends: &[(&str, GemmBackend)],
    plan: &SweepPlan,
    meta: &SweepMetadata,
) -> Result<(), String> {
    eprintln!(
        "paired-peaks: device={} macos={} git={} rounds={} iters={} warmup={} max_self_spread={:.0}%",
        meta.device_name,
        meta.macos_version,
        meta.git_sha,
        plan.rounds,
        plan.iters,
        plan.warmup,
        SELF_SPREAD_LIMIT * 100.0,
    );

    let mut all_rows: Vec<PairedPeakRow> = Vec::new();
    let mut unstable: Vec<String> = Vec::new();

    for (m, n, k, label) in plan.shapes.iter().map(|(m, n, k, l)| (*m, *n, *k, l.as_str())) {
        let a = rt.alloc_tensor_f32(&[m, k])?;
        let b = rt.alloc_tensor_f32(&[k, n])?;
        let c = rt.alloc_tensor_f32(&[m, n])?;
        let a_host = fill(m * k, 1);
        let b_host = fill(k * n, 2);
        a.buffer.write_f32(&a_host);
        b.buffer.write_f32(&b_host);
        let (ref_c, ref_mag) = reference_gemm_f64(&a_host, &b_host, m, k, n);
        let poison = vec![f32::NAN; m * n];
        let lanes = build_lanes(rt, &a, &b, (m, n, k), backends)?;

        let mut per_lane_rounds: Vec<Vec<f64>> = vec![Vec::with_capacity(plan.rounds); lanes.len()];
        let mut per_lane_worst_parity: Vec<f64> = vec![0.0; lanes.len()];

        for round in 0..plan.rounds {
            let order: Vec<usize> = if round % 2 == 0 {
                (0..lanes.len()).collect()
            } else {
                (0..lanes.len()).rev().collect()
            };
            for idx in order {
                let (bname, backend, la, lb) = &lanes[idx];
                rt.set_relaxed_precision(relaxed_for(bname));
                c.buffer.write_f32(&poison);
                let samples = time_backend(rt, la, lb, &c, *backend, plan.warmup, plan.iters)?;
                let out = c.buffer.read_f32()[..m * n].to_vec();
                let parity_higham = match verify_inline_parity(label, bname, &out, m, n, k, &ref_c, &ref_mag) {
                    Ok(v) => v,
                    Err(e) => {
                        rt.set_relaxed_precision(false);
                        return Err(e);
                    }
                };
                let med = median(samples)?;
                per_lane_rounds[idx].push(med);
                if parity_higham > per_lane_worst_parity[idx] {
                    per_lane_worst_parity[idx] = parity_higham;
                }
            }
        }
        rt.set_relaxed_precision(false);

        for (idx, (bname, _, _, _)) in lanes.iter().enumerate() {
            let reported_backend = format!("{bname}{}", plan.backend_suffix);
            let (row, stable) = evaluate_paired_peak_row(
                label,
                &reported_backend,
                (m, n, k),
                &per_lane_rounds[idx],
                per_lane_worst_parity[idx],
            )?;
            let status = if stable { "ok" } else { "EXCEEDS 10%" };
            eprintln!(
                "{label:<12} {reported_backend:<16} M={m} N={n} K={k}  {:8.3} ms  {:8.1} GFLOP/s  spread={:5.1}%  parity={:.3}x  [{status}]",
                row.median_ms,
                row.gflops,
                row.self_spread * 100.0,
                row.parity_higham,
            );
            if !stable {
                unstable.push(format!("{label}/{reported_backend}"));
            }
            all_rows.push(row);
        }
    }

    common::exit_if_unstable("bench_gemm_sweep --paired-peaks", &unstable);

    let json = format_paired_peaks_json(meta, plan.rounds, plan.iters, plan.warmup, &all_rows);
    if let Some(ref path) = plan.out_path {
        common::atomic_write(Path::new(path), json.as_bytes())?;
    }
    print!("{json}");
    Ok(())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "--dump-metallib") {
        let path = args.get(i + 1).ok_or("--dump-metallib needs a PATH")?;
        return dump_metallib(path);
    }

    let dump = match args.iter().position(|a| a == "--dump-parity") {
        Some(i) => {
            let dir = args
                .get(i + 1)
                .filter(|v| !v.starts_with("--"))
                .ok_or("--dump-parity requires a directory argument")?;
            Some(DumpPlan::from_env(dir.clone())?)
        }
        None => None,
    };
    let sweep = if dump.is_none() {
        Some(SweepPlan::from_args_and_env(&args)?)
    } else {
        None
    };

    let rt = GpuRuntime::new()?;
    let mut backends = vec![("simdgroup", GemmBackend::Simdgroup)];
    if rt.has_tensorops() {
        backends.insert(0, ("tensorops", GemmBackend::TensorOps));
    } else {
        eprintln!("warning: TensorOps absent from metallib; simdgroup lane only");
    }

    if let Some(plan) = dump {
        return dump_parity(&rt, &plan, &backends);
    }
    let plan = sweep.ok_or("internal: no sweep plan")?;
    let meta = collect_metadata(rt.device_name());
    if plan.paired_peaks {
        return run_paired_peaks(&rt, &backends, &plan, &meta);
    }
    let SweepPlan {
        warmup,
        iters,
        shapes,
        backend_suffix,
        ..
    } = plan;

    let mut rows: Vec<String> = Vec::new();
    for (m, n, k, label) in shapes.iter().map(|(m, n, k, l)| (*m, *n, *k, l.as_str())) {
        let a = rt.alloc_tensor_f32(&[m, k])?;
        let b = rt.alloc_tensor_f32(&[k, n])?;
        let c = rt.alloc_tensor_f32(&[m, n])?;
        let a_host = fill(m * k, 1);
        let b_host = fill(k * n, 2);
        a.buffer.write_f32(&a_host);
        b.buffer.write_f32(&b_host);
        let (ref_c, ref_mag) = reference_gemm_f32(&a_host, &b_host, m, k, n);
        let poison = vec![f32::NAN; m * n];

        // 2*M*N*K FLOP per GEMM.
        let flop = 2.0 * m as f64 * n as f64 * k as f64;
        let lanes = build_lanes(&rt, &a, &b, (m, n, k), &backends)?;

        for (bname, backend, la, lb) in &lanes {
            let (bname, backend) = (bname.as_str(), *backend);
            // The tf32-class path is opt-in at runtime, so it is invisible to a
            // sweep that only toggles dtype.
            rt.set_relaxed_precision(relaxed_for(bname));
            // Poison C before the timed loop so a kernel that skips elements
            // cannot inherit the prior lane's output.
            c.buffer.write_f32(&poison);
            let samples = time_backend(&rt, la, lb, &c, backend, warmup, iters)?;
            // Inline f64 parity runs strictly outside the timed loop so
            // verification overhead never distorts GFLOP/s.
            let out = c.buffer.read_f32()[..m * n].to_vec();
            let parity_higham = match verify_inline_parity(label, bname, &out, m, n, k, &ref_c, &ref_mag) {
                Ok(v) => v,
                Err(e) => {
                    rt.set_relaxed_precision(false);
                    return Err(e);
                }
            };
            let med = median(samples.clone())?;
            if med <= 0.0 {
                rt.set_relaxed_precision(false);
                return Err(format!(
                    "{label}/{bname}: median {med} ms is not positive; the timer \
                     resolved nothing and GFLOP/s would be infinite"
                ));
            }
            let best = samples.iter().cloned().fold(f64::INFINITY, f64::min);
            let gflops = flop / (med * 1e6);
            let reported_backend = format!("{bname}{backend_suffix}");
            eprintln!(
                "{label:<12} {reported_backend:<16} M={m} N={n} K={k}  {med:8.3} ms  {gflops:8.1} GFLOP/s  parity={parity_higham:.3}x"
            );
            rows.push(format!(
                r#"{{"shape":{},"backend":{},"runtime":"metal-native","m":{m},"n":{n},"k":{k},"median_ms":{med:.6},"best_ms":{best:.6},"gflops":{gflops:.3},"parity_checked":true,"parity_higham":{parity_higham:.6},"git_sha":{},"torch_version":{},"mlx_version":{},"macos_version":{},"device_name":{}}}"#,
                jstr(label),
                jstr(&reported_backend),
                jstr(&meta.git_sha),
                jstr(&meta.torch_version),
                jstr(&meta.mlx_version),
                jstr(&meta.macos_version),
                jstr(&meta.device_name),
            ));
        }
    }
    rt.set_relaxed_precision(false);
    println!("[{}]", rows.join(","));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_f64_parity_passes_exact_and_bf16_within_budget() {
        let (m, n, k) = (8, 6, 12);
        let a = fill(m * k, 1);
        let b = fill(k * n, 2);
        let (ref_c, ref_mag) = reference_gemm_f32(&a, &b, m, k, n);
        let c_exact: Vec<f32> = ref_c.iter().map(|&v| v as f32).collect();
        let ratio = verify_inline_parity("tiny", "tensorops-f32", &c_exact, m, n, k, &ref_c, &ref_mag).unwrap();
        assert!(ratio <= 1.0, "exact f32 ratio {ratio}");
        let ratio_bf16 = verify_inline_parity("tiny", "tensorops-bf16", &c_exact, m, n, k, &ref_c, &ref_mag).unwrap();
        assert!(ratio_bf16 <= 1.0, "bf16 ratio {ratio_bf16}");
        let ratio_tf32 = verify_inline_parity("tiny", "tensorops-tf32", &c_exact, m, n, k, &ref_c, &ref_mag).unwrap();
        assert!(ratio_tf32 <= 1.0, "tf32 ratio {ratio_tf32}");
    }

    #[test]
    fn inline_f64_parity_refuses_corrupted_nan_and_unknown_lane() {
        let (m, n, k) = (4, 4, 8);
        let a = fill(m * k, 1);
        let b = fill(k * n, 2);
        let (ref_c, ref_mag) = reference_gemm_f32(&a, &b, m, k, n);
        let mut corrupted: Vec<f32> = ref_c.iter().map(|&v| v as f32).collect();
        corrupted[3] += 1.0;
        let err = verify_inline_parity("tiny", "tensorops-f32", &corrupted, m, n, k, &ref_c, &ref_mag).unwrap_err();
        assert!(err.contains("inline f64 parity failed"), "{err}");

        let mut poisoned: Vec<f32> = ref_c.iter().map(|&v| v as f32).collect();
        poisoned[0] = f32::NAN;
        let err = verify_inline_parity("tiny", "tensorops-bf16", &poisoned, m, n, k, &ref_c, &ref_mag).unwrap_err();
        assert!(err.contains("non-finite"), "{err}");

        let exact: Vec<f32> = ref_c.iter().map(|&v| v as f32).collect();
        let err = verify_inline_parity("tiny", "unknown-lane", &exact, m, n, k, &ref_c, &ref_mag).unwrap_err();
        assert!(err.contains("no inline f64 parity precision budget"), "{err}");
    }

    #[test]
    fn sweep_metadata_fields_are_always_non_empty_and_json_escaped() {
        let meta = collect_metadata("Apple \"M5\" Pro".to_string());
        assert!(!meta.git_sha.is_empty());
        assert!(!meta.torch_version.is_empty());
        assert!(!meta.mlx_version.is_empty());
        assert!(!meta.macos_version.is_empty());
        assert_eq!(meta.device_name, "Apple \"M5\" Pro");
        assert_eq!(jstr(&meta.device_name), "\"Apple \\\"M5\\\" Pro\"");
        let fallback = collect_metadata("   ".to_string());
        assert_eq!(fallback.device_name, "unknown");
    }

    #[test]
    fn paired_peaks_enforces_spread_guard_and_separates_tf32() {
        let (bf16_ok, stable) = evaluate_paired_peak_row(
            "square_4096",
            "tensorops-bf16",
            (4096, 4096, 4096),
            &[5.0, 5.1, 5.2, 5.05],
            0.25,
        )
        .unwrap();
        assert!(stable);
        let (f32_ok, stable_f32) = evaluate_paired_peak_row(
            "square_2048",
            "tensorops-f32",
            (2048, 2048, 2048),
            &[2.6, 2.65, 2.7, 2.62],
            0.10,
        )
        .unwrap();
        assert!(stable_f32);
        let (tf32_ok, stable_tf32) = evaluate_paired_peak_row(
            "mlp_up",
            "tensorops-tf32",
            (8192, 3072, 768),
            &[0.60, 0.61, 0.62, 0.60],
            0.30,
        )
        .unwrap();
        assert!(stable_tf32);

        // Spread > 10% is flagged unstable.
        let (_, noisy_stable) = evaluate_paired_peak_row(
            "square_512",
            "tensorops-bf16",
            (512, 512, 512),
            &[1.0, 1.20, 1.02, 1.01],
            0.20,
        )
        .unwrap();
        assert!(!noisy_stable);

        let meta = collect_metadata("Apple M5 Pro".to_string());
        let json = format_paired_peaks_json(&meta, 6, 30, 10, &[bf16_ok, f32_ok, tf32_ok]);
        assert!(json.contains("\"git_sha\""));
        assert!(json.contains("\"macos_version\""));
        assert!(json.contains("\"device_name\": \"Apple M5 Pro\""));
        let matched_idx = json.find("\"precision_matched_peaks\"").unwrap();
        let trading_idx = json.find("\"accuracy_trading_peaks\"").unwrap();
        let rows_idx = json.find("\"rows\"").unwrap();
        let matched_slice = &json[matched_idx..trading_idx];
        let trading_slice = &json[trading_idx..rows_idx];
        assert!(matched_slice.contains("tensorops-bf16"));
        assert!(matched_slice.contains("tensorops-f32"));
        assert!(!matched_slice.contains("tensorops-tf32"));
        assert!(trading_slice.contains("tensorops-tf32"));
    }
}
