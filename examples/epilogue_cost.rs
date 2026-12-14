//! Paired epilogue cost example: `gemm` vs `gemm_epilogue` vs unfused
//! `gemm + bert::bias_add + nn::mlp_gelu_tanh`.
//!
//! For full multi-precision benchmarking (`bf16`, relaxed `f32`, exact `f32`)
//! and cross-runtime `bench_paired --format rows --evidence` runs against
//! PyTorch MPS (MPSGraph) and MLX (`bench/epilogue_cost_mlx.py`), use:
//!
//! ```bash
//! cargo run --release --bin bench_epilogue_cost
//! ```
//!
//! This example follows the same paired measurement rules on exact `f32`:
//! pre-timing numerical parity readback against the unfused reference,
//! alternating forward/reverse rounds, median of per-round ratios, and an
//! exit-3 abort if baseline self-spread exceeds 10% or paired ratio spread
//! exceeds 1.25x.
//!
//! Run: `cargo run --release --example epilogue_cost`

use std::sync::Arc;
use std::time::Instant;

use tessl::bert;
use tessl::gemm::{gemm, gemm_epilogue, Activation, Epilogue, GemmBackend};
use tessl::nn;
use tessl::{GpuRuntime, Tensor};

const SHAPES: &[(usize, usize, usize)] = &[(512, 512, 512), (1024, 1024, 1024), (2048, 2048, 512)];
const WARMUP: usize = 2;
const ITERS: usize = 8;
const ROUNDS: usize = 6;
const REPS: usize = 10;
const SELF_SPREAD_LIMIT: f64 = 0.10;
const MAX_RATIO_SPREAD: f64 = 1.25;

fn median(mut v: Vec<f64>) -> Result<f64, String> {
    if v.is_empty() || v.iter().any(|x| !x.is_finite()) {
        return Err("empty or non-finite timing sample".to_string());
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Ok(if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    })
}

fn filled(rt: &Arc<GpuRuntime>, shape: &[usize], v: f32) -> Result<Tensor, String> {
    let t = rt.alloc_tensor_f32(shape)?;
    t.buffer.write_f32(&vec![v; shape.iter().product::<usize>()]);
    Ok(t)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let rt = GpuRuntime::new()?;
    // Exact f32 precision (explicitly disclosed; use `bench_epilogue_cost` for
    // bf16, relaxed f32, exact f32, and MLX/PyTorch MPS baselines).
    rt.set_relaxed_precision(false);

    let mut unstable = Vec::new();
    let mut rows = Vec::new();

    for &(m, n, k) in SHAPES {
        let a = filled(&rt, &[m, k], 0.01)?;
        let b = filled(&rt, &[k, n], 0.02)?;
        let c = filled(&rt, &[m, n], 0.0)?;
        let bias = filled(&rt, &[n], 0.5)?;
        let ones = filled(&rt, &[m, n], 1.0)?;
        let epi = Epilogue {
            alpha: 1.0,
            beta: 0.0,
            bias: Some(&bias),
            activation: Activation::GeluTanh,
        };
        let elems = m * n;

        // Pre-timing parity check between fused and unfused outputs.
        c.buffer.write_f32(&vec![f32::NAN; elems]);
        gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, epi)?;
        rt.synchronize()?;
        let fused_out = c.buffer.read_f32();

        c.buffer.write_f32(&vec![f32::NAN; elems]);
        gemm(&a, &b, &c, GemmBackend::TensorOps)?;
        bert::bias_add(&rt, &c.buffer, &bias.buffer, m as u32, n as u32)?;
        nn::mlp_gelu_tanh(&rt, &c.buffer, &ones.buffer, &c.buffer, elems as u32)?;
        rt.synchronize()?;
        let unfused_out = c.buffer.read_f32();

        let mut max_err = 0.0f32;
        for (i, (&f_val, &u_val)) in fused_out[..elems].iter().zip(&unfused_out[..elems]).enumerate() {
            let err = (f_val - u_val).abs();
            if !f_val.is_finite() || !u_val.is_finite() || err > 1e-4 + 1e-4 * u_val.abs() {
                return Err(format!(
                    "{m}x{n}x{k}: parity failure at idx {i}: fused={f_val} unfused={u_val} err={err:.3e}"
                )
                .into());
            }
            max_err = max_err.max(err);
        }

        let run_plain = || -> Result<(), String> {
            for _ in 0..REPS {
                gemm(&a, &b, &c, GemmBackend::TensorOps)?;
            }
            rt.synchronize()
        };
        let run_fused = || -> Result<(), String> {
            for _ in 0..REPS {
                gemm_epilogue(&a, &b, &c, GemmBackend::TensorOps, epi)?;
            }
            rt.synchronize()
        };
        let run_unfused = || -> Result<(), String> {
            for _ in 0..REPS {
                gemm(&a, &b, &c, GemmBackend::TensorOps)?;
                bert::bias_add(&rt, &c.buffer, &bias.buffer, m as u32, n as u32)?;
                nn::mlp_gelu_tanh(&rt, &c.buffer, &ones.buffer, &c.buffer, elems as u32)?;
            }
            rt.synchronize()
        };

        for _ in 0..WARMUP {
            run_plain()?;
            run_fused()?;
            run_unfused()?;
        }

        let mut plain_r = Vec::with_capacity(ROUNDS);
        let mut fused_r = Vec::with_capacity(ROUNDS);
        let mut unfused_r = Vec::with_capacity(ROUNDS);
        for round in 0..ROUNDS {
            let order: &[usize] = if round % 2 == 0 { &[0, 1, 2] } else { &[2, 1, 0] };
            for &arm in order {
                let mut samples = Vec::with_capacity(ITERS);
                for _ in 0..ITERS {
                    let t0 = Instant::now();
                    match arm {
                        0 => run_plain()?,
                        1 => run_fused()?,
                        _ => run_unfused()?,
                    }
                    samples.push(t0.elapsed().as_secs_f64() * 1e3 / REPS as f64);
                }
                let med = median(samples)?;
                match arm {
                    0 => plain_r.push(med),
                    1 => fused_r.push(med),
                    _ => unfused_r.push(med),
                }
            }
        }

        let base_lo = plain_r.iter().copied().fold(f64::INFINITY, f64::min);
        let base_hi = plain_r.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let base_spread = base_hi / base_lo - 1.0;

        let ratios: Vec<f64> = unfused_r.iter().zip(&fused_r).map(|(u, f)| u / f).collect();
        let ratio_lo = ratios.iter().copied().fold(f64::INFINITY, f64::min);
        let ratio_hi = ratios.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let ratio_med = median(ratios)?;
        let ratio_spread = ratio_hi / ratio_lo;

        let tag = format!("{m}x{n}x{k}");
        if !base_spread.is_finite()
            || base_spread > SELF_SPREAD_LIMIT
            || !ratio_spread.is_finite()
            || ratio_spread > MAX_RATIO_SPREAD
        {
            eprintln!(
                "epilogue_cost: {tag} EXCEEDS spread gate (baseline drift {:.1}%, ratio spread {:.2}x)",
                base_spread * 100.0,
                ratio_spread
            );
            unstable.push(tag);
            continue;
        }

        rows.push(format!(
            "  {:>14} {:>10.3} {:>10.3} {:>11.3} {:>8.2}x [{:.2}..{:.2}] {:>7.1}% {:>9.2e}",
            tag,
            median(plain_r)?,
            median(fused_r)?,
            median(unfused_r)?,
            ratio_med,
            ratio_lo,
            ratio_hi,
            base_spread * 100.0,
            max_err,
        ));
    }

    if !unstable.is_empty() {
        eprintln!(
            "epilogue_cost: unstable shapes ({}); refusing to publish summary. \
             Use `cargo run --release --bin bench_epilogue_cost` for full paired runs.",
            unstable.join(", ")
        );
        std::process::exit(3);
    }

    println!("device: {} (precision: f32_exact)", rt.device_name());
    println!(
        "  {:>14} {:>10} {:>10} {:>11} {:>19} {:>8} {:>9}",
        "shape", "plain ms", "fused ms", "unfused ms", "unfused/fused", "drift", "parity"
    );
    for row in &rows {
        println!("{row}");
    }
    println!(
        "\nFor bf16/f32_relaxed/f32_exact and MLX/PyTorch MPS baselines via bench_paired, run:\n  \
         cargo run --release --bin bench_epilogue_cost"
    );
    Ok(())
}
