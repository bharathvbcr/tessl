//! The attention forward at head dim 512 (`ojas_attn_fwd_d512`, eight
//! simdgroups) and at 257 to 511, which pad onto it, against the CPU
//! reference; and the paths that stay at 256, which refuse and name it.
//!
//! The 512 kernel is observed through `MetalBackend::kernel_dispatches` (read
//! after `sync`, bf16 accumulation off): a forward at 512 or 320 dispatches it
//! exactly once, and no other width's. `causal_sdpa_forward` reaches it, and
//! since ojas `05a0bf6f` so does the general forward, `attention_forward`, up
//! to `METAL_MAX_HEAD_DIM` (`general_forward_257_to_512_matches_cpu`). The
//! backward, cached attention, `attention_forward_saving`,
//! `attention_backward` and bf16 accumulation stop at
//! `METAL_MAX_GENERAL_HEAD_DIM`.
//!
//! ## The tolerance
//!
//! Metal and the CPU reference (`Numerics::Exact`: ascending-index f32
//! reductions) each compute `s_j = scale * sum_d q_d k_d` over the real head dim
//! `D`, `p = exp(s - m) / l` and `o = sum_j p_j v_j` over at most `T` keys, in f32
//! with unit roundoff `u = 2^-24`. With `gamma_n = n u / (1 - n u)`, one implementation
//! has:
//!
//! - a score error `|ds_j| <= gamma_D * scale * sum_d |q_d k_d|
//!   <= gamma_D * scale * |q_i|_2 |k_j|_2 = gamma_D * S` (Cauchy-Schwarz; `S` is
//!   measured below from the operands, not assumed);
//! - a relative error in each `p_j` of at most `2 max|ds| + 4u + gamma_T` (the
//!   shift by the row max and the normalisation each carry the score error,
//!   the exponential is within 2 ulp = 4u, the sum `l` is `gamma_T`);
//! - an output error of at most `max|v| * (that + gamma_T)`, since `sum_j p_j = 1`
//!   (the second `gamma_T` is the value sum).
//!
//! The two implementations are compared, so the allowed difference is twice one
//! implementation's bound. The log-sum-exp differs by at most
//! `2 (gamma_D S + gamma_T + 4u) + 8u |lse|`. Nothing here was fitted to a
//! passing run: change the shapes and the bound moves with them.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{AttentionOpts, BackendCore, BackendModule, OjasError};
use ojas_metal::MetalBackend;

const WIDE: &str = "ojas_attn_fwd_d512";
/// f32 unit roundoff, `2^-24`.
const U: f64 = 5.960_464_477_539_063e-8;

fn gamma(n: usize) -> f64 {
    let nu = n as f64 * U;
    nu / (1.0 - nu)
}

/// Largest 2-norm over `rows` rows of length `d`.
fn max_row_norm(x: &[f32], d: usize) -> f64 {
    x.chunks(d)
        .map(|r| r.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt())
        .fold(0.0, f64::max)
}

/// The derived bound on |Metal - CPU| of the output and of the log-sum-exp
/// (module docs), from the operands themselves.
fn bounds(q: &[f32], k: &[f32], v: &[f32], t: usize, d: usize) -> (f64, f64) {
    let scale = 1.0 / (d as f64).sqrt();
    let s = scale * max_row_norm(q, d) * max_row_norm(k, d);
    let v_max = v.iter().map(|&x| f64::from(x).abs()).fold(0.0, f64::max);
    let score = gamma(d) * s;
    let p_rel = 2.0 * score + 4.0 * U + gamma(t);
    let out = 2.0 * v_max * (p_rel + gamma(t));
    let lse = 2.0 * (score + gamma(t) + 4.0 * U);
    (out, lse)
}

struct Case {
    b: usize,
    h: usize,
    hkv: usize,
    t: usize,
    d: usize,
    window: Option<usize>,
}

fn run(m: &MetalBackend, c: &Case, seed: u64) {
    let tag = format!("b{} h{}/{} t{} d{} window {:?}", c.b, c.h, c.hkv, c.t, c.d, c.window);
    let (qs, ks) = ([c.b, c.h, c.t, c.d], [c.b, c.hkv, c.t, c.d]);
    let (q, k, v) = (rand(&qs, seed, 1.0), rand(&ks, seed + 1, 1.0), rand(&ks, seed + 2, 1.0));
    let (wy, wl) = ok(&tag, cpu().causal_sdpa_forward(&q, &k, &v, c.window));
    let (dq, dk, dv) = (up(m, &q), up(m, &k), up(m, &v));
    let before = m.kernel_dispatches(WIDE);
    let (y, l) = ok(&tag, m.causal_sdpa_forward(&dq, &dk, &dv, c.window));
    ok(&tag, m.sync());
    assert_eq!(
        m.kernel_dispatches(WIDE) - before,
        1,
        "{tag}: the 512 kernel did not run exactly once"
    );
    let (atol_o, atol_l) = bounds(&down(&q), &down(&k), &down(&v), c.t, c.d);
    let got_l = down(&l);
    let want_l = down(&wl);
    let lse_extra = want_l.iter().map(|x| f64::from(x.abs())).fold(0.0, f64::max) * 8.0 * U;
    let gap = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from((x - y).abs()))
            .fold(0.0, f64::max)
    };
    // Run with `-- --nocapture` to read the real margin of every case.
    println!(
        "MAXERR {tag} y {:.3e} of bound {atol_o:.3e}; lse {:.3e} of bound {:.3e}",
        gap(&down(&y), &down(&wy)),
        gap(&got_l, &want_l),
        atol_l + lse_extra,
    );
    same_tensor(&format!("{tag} y"), &y, &wy, atol_o as f32, 0.0);
    close(&format!("{tag} lse"), &got_l, &want_l, (atol_l + lse_extra) as f32, 0.0);
}

#[test]
fn forward_at_512_and_padded_widths_matches_cpu() {
    let m = metal();
    assert!(!m.bf16_accumulation(), "the 512 f32 kernel is under test");
    let mut seed = 100;
    // 512 itself, 320 (pads to 512), 257 (the first width past 256), causal
    // alone and with a sliding window, grouped-query heads (4 over 2) and
    // plain, one token, a partial 32-row tile and four tiles.
    for d in [512usize, 320, 257] {
        for (b, h, hkv) in [(1usize, 4usize, 2usize), (2, 2, 2)] {
            for t in [1usize, 17, 128] {
                for window in [None, Some(5)] {
                    seed += 7;
                    run(
                        &m,
                        &Case {
                            b,
                            h,
                            hkv,
                            t,
                            d,
                            window,
                        },
                        seed,
                    );
                }
            }
        }
    }
}

/// A call at 512 touches no narrower kernel: the 256, 128, bf16 and scalar
/// general entries do not move across a 512 forward (before and after).
#[test]
fn the_512_forward_runs_no_other_width() {
    let m = metal();
    let others = [
        "ojas_attn_fwd_d256",
        "ojas_attn_fwd_d128",
        "ojas_attn_fwd_bf16",
        "ojas_attn_gen_fwd",
    ];
    let before: Vec<u64> = others.iter().map(|k| m.kernel_dispatches(k)).collect();
    let wide_before = m.kernel_dispatches(WIDE);
    let t = 17;
    let q = up(&m, &rand(&[1, 2, t, 512], 5, 1.0));
    ok("fwd", m.causal_sdpa_forward(&q, &q, &q, None));
    ok("sync", m.sync());
    assert_eq!(m.kernel_dispatches(WIDE) - wide_before, 1);
    for (k, b) in others.iter().zip(before) {
        assert_eq!(m.kernel_dispatches(k), b, "{k}");
    }
}

/// The recompute backward refuses a head dim past the backward's limit before
/// it runs the forward: no kernel is dispatched, not the 512 forward either.
#[test]
fn recompute_backward_refuses_before_any_dispatch() {
    let m = metal();
    let x = up(&m, &rand(&[1, 2, 17, 512], 6, 1.0));
    ok("sync", m.sync());
    let (kernels, total) = (m.kernel_dispatches(WIDE), m.dispatches());
    unsupported(
        "recompute backward 512",
        m.causal_sdpa_backward_recompute(&x, &x, &x, &x, None),
        512,
        256,
    );
    ok("sync", m.sync());
    assert_eq!(m.kernel_dispatches(WIDE), kernels, "the 512 forward ran");
    assert_eq!(m.dispatches(), total, "something was dispatched");
}

/// bf16 accumulation is built at every width but checked above none of 256:
/// a 257 to 512 forward under it is refused naming 256, and dispatches nothing.
#[test]
fn bf16_accumulation_above_256_is_refused() {
    let m = metal().with_bf16_accumulation(true);
    let before = (m.kernel_dispatches(WIDE), m.kernel_dispatches("ojas_attn_fwd_bf16"));
    for d in [257usize, 512] {
        let q = up(&m, &rand(&[1, 1, 4, d], d as u64, 1.0));
        unsupported(
            &format!("bf16 forward {d}"),
            m.causal_sdpa_forward(&q, &q, &q, None),
            d as u32,
            256,
        );
    }
    ok("sync", m.sync());
    assert_eq!(
        (m.kernel_dispatches(WIDE), m.kernel_dispatches("ojas_attn_fwd_bf16")),
        before
    );
}

/// The general (bidirectional) forward, `attention_forward`, past 256: ojas
/// `05a0bf6f` lets it take head dims up to 512 on the unified TensorOps
/// forward. At 256, 257, 320 and 512, with `Tq != Tk`, plain, with key lengths
/// and with an additive bias, it matches the CPU within this file's derived
/// bound. A bias adds one rounding to each score (`s + b`), so the score term
/// gains `u * (S + max|b|)` per implementation; key lengths only shorten the
/// sums, so `T` stays the key count. Past 256 the call runs the 512 entry.
/// What stays at 256 still refuses naming it: 513 names 512,
/// `attention_forward_saving` at 257 names 256, and so does bf16 accumulation.
#[test]
fn general_forward_257_to_512_matches_cpu() {
    let m = metal();
    assert!(
        m.has_tensorops(),
        "the general forward past 256 runs on the TensorOps forward"
    );
    assert!(!m.bf16_accumulation());
    let (b, h, tq, tk) = (2usize, 2usize, 17usize, 40usize);
    let mut seed = 500;
    for d in [256usize, 257, 320, 512] {
        for variant in ["plain", "lens", "bias"] {
            seed += 11;
            let tag = format!("general d{d} {variant} Tq {tq} Tk {tk}");
            let q = rand(&[b, h, tq, d], seed, 1.0);
            let k = rand(&[b, h, tk, d], seed + 1, 1.0);
            let v = rand(&[b, h, tk, d], seed + 2, 1.0);
            let lens = (variant == "lens").then(|| host_u32(&[40, 9], &[2]));
            let bias = (variant == "bias").then(|| rand(&[b, h, tq, tk], seed + 3, 0.5));
            fn opts<'a>(bias: Option<&'a ojas_core::Tensor>, lens: Option<&'a ojas_core::Tensor>) -> AttentionOpts<'a> {
                AttentionOpts {
                    causal: false,
                    bias,
                    key_lens: lens,
                    ..Default::default()
                }
            }
            let want = ok(
                &tag,
                cpu().attention_forward(&q, &k, &v, opts(bias.as_ref(), lens.as_ref())),
            );
            let (dq, dk, dv) = (up(&m, &q), up(&m, &k), up(&m, &v));
            let dlens = lens.as_ref().map(|t| up(&m, t));
            let dbias = bias.as_ref().map(|t| up(&m, t));
            ok("sync", m.sync());
            let width = if d > 256 { WIDE } else { "ojas_attn_fwd_d256" };
            let before = m.kernel_dispatches(width);
            let got = ok(
                &tag,
                m.attention_forward(&dq, &dk, &dv, opts(dbias.as_ref(), dlens.as_ref())),
            );
            ok(&tag, m.sync());
            assert!(m.kernel_dispatches(width) > before, "{tag}: {width} did not run");
            let (mut atol, _) = bounds(&down(&q), &down(&k), &down(&v), tk, d);
            if let Some(bt) = &bias {
                let s = max_row_norm(&down(&q), d) * max_row_norm(&down(&k), d) / (d as f64).sqrt();
                let b_max = down(bt).iter().map(|&x| f64::from(x).abs()).fold(0.0, f64::max);
                let v_max = down(&v).iter().map(|&x| f64::from(x).abs()).fold(0.0, f64::max);
                // One more rounding per score in each implementation, carried
                // through p twice (shift and normalisation) as the score term is.
                atol += 2.0 * v_max * 2.0 * U * (s + b_max);
            }
            println!("MAXERR {tag} of bound {atol:.3e}");
            same_tensor(&tag, &got, &want, atol as f32, 0.0);
        }
    }
    let wide = |d: usize| up(&m, &rand(&[1, 1, 4, d], d as u64, 1.0));
    let general = || AttentionOpts {
        causal: false,
        ..Default::default()
    };
    let x513 = wide(513);
    unsupported(
        "general forward 513",
        m.attention_forward(&x513, &x513, &x513, general()),
        513,
        512,
    );
    let x257 = wide(257);
    unsupported(
        "general saving forward 257",
        m.attention_forward_saving(&x257, &x257, &x257, general()),
        257,
        256,
    );
    let bf16 = m.with_bf16_accumulation(true);
    let y257 = up(&bf16, &rand(&[1, 1, 4, 257], 257, 1.0));
    unsupported(
        "bf16 general forward 257",
        bf16.attention_forward(&y257, &y257, &y257, general()),
        257,
        256,
    );
}

fn unsupported(what: &str, r: Result<impl std::fmt::Debug, OjasError>, head_dim: u32, limit: u32) {
    match r {
        Err(OjasError::UnsupportedHeadDim { head_dim: h, limit: l }) if h == head_dim && l == limit => {}
        other => {
            panic!("{what}: expected UnsupportedHeadDim {{ {head_dim}, {limit} }}, got {other:?}")
        }
    }
}

/// 513 is refused by the forward naming 512; the backward, cached attention
/// and general attention name 256 at 512 and at 257, the first width past
/// their kernels.
#[test]
fn what_stays_at_256_refuses_and_names_it() {
    let m = metal();
    let t = 4;
    let wide = |d: usize| up(&m, &rand(&[1, 1, t, d], d as u64, 1.0));
    let x513 = wide(513);
    unsupported(
        "forward 513",
        m.causal_sdpa_forward(&x513, &x513, &x513, None),
        513,
        512,
    );
    for d in [512usize, 257] {
        let x = wide(d);
        let (y, l) = ok("forward", m.causal_sdpa_forward(&x, &x, &x, None));
        unsupported(
            &format!("backward {d}"),
            m.causal_sdpa_backward(&x, &x, &x, &y, &l, &x, None),
            d as u32,
            256,
        );
        unsupported(
            &format!("recompute backward {d}"),
            m.causal_sdpa_backward_recompute(&x, &x, &x, &x, None),
            d as u32,
            256,
        );
        let opts = || AttentionOpts {
            causal: true,
            ..Default::default()
        };
        let grad = m.attention_backward(&x, &x, &x, &y, &l, &x, opts(), false);
        unsupported(&format!("attention_backward {d}"), grad, d as u32, 256);
        unsupported(
            &format!("attention_forward_saving {d}"),
            m.attention_forward_saving(&x, &x, &x, opts()),
            d as u32,
            256,
        );
        let cache = up(&m, &rand(&[1, 4, 1, d], 9, 1.0));
        let q1 = up(&m, &rand(&[1, 1, 1, d], 8, 1.0));
        unsupported(
            &format!("cached_attention_forward {d}"),
            m.cached_attention_forward(&q1, &cache, &cache, 2, None),
            d as u32,
            256,
        );
    }
}
