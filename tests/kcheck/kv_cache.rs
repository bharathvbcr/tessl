//! The typed KV-cache kernels (`kernels/kv_cache.metal`) and the log_sigmoid
//! kernels (`kernels/log_sigmoid.metal`), each launched through the raw
//! dispatch API with the buffer slots, constants and grids
//! `ojas-metal/src/device.rs` uses (tessl has no host wrapper for either file;
//! ojas-metal is the only caller), against references written from the
//! kernels' documented semantics.
//!
//! Copies and format conversions are compared byte for byte against an
//! independent encoder (FP8 E4M3FN by nearest-code search over the decoded
//! table, ties to the even code; bf16 by round-to-nearest-even). Attention is
//! compared in f64 against a worst-case f32 error bound stated next to it.
//! The bf16-accumulation branch of the attention kernels (`splits_raw` bit 31)
//! is not exercised here: only the f32 path is.

use std::sync::Arc;

use crate::common::{buf, buf_u32, random_f32};
use tessl::dispatch::{dispatch_1d, dispatch_2d_tg, Binder};
use tessl::tensor::{bf16_bits_to_f32, f32_to_bf16_bits};
use tessl::{GpuBuffer, GpuRuntime};

use super::Ledger;

/// `TESSL_KV_DTYPE_*`.
const DT_F32: u32 = 0;
const DT_BF16: u32 = 1;
const DT_FP8: u32 = 2;
/// `TESSL_KV_ST_IN` / `TESSL_KV_ST_OUT` (and the log_sigmoid equivalents).
const ST_IN: usize = 0;
const ST_OUT: usize = 1;
/// `CA_THREADS` in ojas-metal: one threadgroup per (row, split).
const CA_THREADS: usize = 1024;
/// Elements each `*_check*` thread scans (`CHECK_PER_THREAD` in ojas-metal).
const CHECK_PER_THREAD: usize = 4;
/// f32 unit roundoff, 2^-24.
const U: f64 = 5.960_464_477_539_063e-8;
/// The quiet NaN the kernels store by its bits for a rejected element.
const QNAN_BITS: u32 = 0x7fc0_0000;

pub fn run(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    log_sigmoid(rt, ledger);
    check_finite_fp8(rt, ledger);
    kv_write_typed(rt, ledger);
    cached_attn_typed(rt, ledger);
    paged_kv_write(rt, ledger);
    paged_attn(rt, ledger);
}

fn launch_1d(rt: &GpuRuntime, name: &str, n: usize, encode: impl FnOnce(&mut Binder<'_>)) {
    let p = rt.pipeline(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    dispatch_1d(rt, &p, n, encode).unwrap_or_else(|e| panic!("{name}: {e}"));
}

fn launch_tg(rt: &GpuRuntime, name: &str, gx: usize, gy: usize, threads: usize, encode: impl FnOnce(&mut Binder<'_>)) {
    let p = rt.pipeline(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    dispatch_2d_tg(rt, &p, gx, gy, threads, encode).unwrap_or_else(|e| panic!("{name}: {e}"));
}

fn sync(rt: &GpuRuntime, what: &str) {
    rt.synchronize().unwrap_or_else(|e| panic!("{what}: sync: {e}"));
}

fn status(st: &GpuBuffer) -> [u32; 2] {
    let s = st.contents_u32();
    [s[ST_IN], s[ST_OUT]]
}

/// A buffer holding `data`, padded to a whole number of 4-byte words.
fn bytes_buf(rt: &Arc<GpuRuntime>, data: &[u8]) -> GpuBuffer {
    let b = rt.alloc_buffer(data.len().max(1).next_multiple_of(4)).expect("alloc");
    b.write_bytes(data);
    b
}

fn read_bytes(b: &GpuBuffer, n: usize) -> Vec<u8> {
    b.contents_u8()[..n].to_vec()
}

fn elem_bytes(dtype: u32) -> usize {
    match dtype {
        DT_F32 => 4,
        DT_BF16 => 2,
        DT_FP8 => 1,
        _ => panic!("dtype tag {dtype}"),
    }
}

// ---------------------------------------------------------------------------
// formats
// ---------------------------------------------------------------------------

/// OCP FP8 E4M3FN code (sign bit clear, not `0x7f`) to its value.
fn fp8_value(code: u8) -> f64 {
    let mag = code & 0x7f;
    assert_ne!(mag, 0x7f, "fp8 NaN code has no value");
    let e = i32::from(mag >> 3);
    let m = f64::from(mag & 7);
    let v = if e == 0 {
        m * 2f64.powi(-9)
    } else {
        (1.0 + m / 8.0) * 2f64.powi(e - 7)
    };
    if code & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// Finite f32 to E4M3FN: the nearest finite code (`0x7e` = 448 caps it), ties
/// to the code with an even mantissa, the sign carried (so `-0.0` is `0x80`).
fn fp8_encode(x: f32) -> u8 {
    assert!(x.is_finite(), "fp8_encode({x})");
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = f64::from(x.abs());
    let mut best = (0u8, f64::INFINITY);
    for code in 0u8..=0x7e {
        let err = (fp8_value(code) - a).abs();
        if err < best.1 || (err == best.1 && code % 2 == 0) {
            best = (code, err);
        }
    }
    sign | best.0
}

/// Value of element `i` of a `dtype` byte image.
fn decode(bytes: &[u8], dtype: u32, i: usize) -> f64 {
    match dtype {
        DT_F32 => f64::from(f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())),
        DT_BF16 => f64::from(bf16_bits_to_f32(u16::from_le_bytes(
            bytes[2 * i..2 * i + 2].try_into().unwrap(),
        ))),
        _ => fp8_value(bytes[i]),
    }
}

/// `values` (finite f32) stored as `dtype`, after `first` zero elements.
fn encode(values: &[f32], dtype: u32, first: usize) -> Vec<u8> {
    let mut out = vec![0u8; first * elem_bytes(dtype)];
    for &v in values {
        match dtype {
            DT_F32 => out.extend_from_slice(&v.to_le_bytes()),
            DT_BF16 => out.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes()),
            _ => out.push(fp8_encode(v)),
        }
    }
    out
}

/// The bytes of element `src_i` of a `src_dtype` image as a `dst_dtype`
/// element: a raw copy when the dtypes match, else a conversion from f32.
fn convert(src: &[u8], src_dtype: u32, src_i: usize, dst_dtype: u32) -> Vec<u8> {
    let es = elem_bytes(src_dtype);
    if src_dtype == dst_dtype {
        return src[src_i * es..(src_i + 1) * es].to_vec();
    }
    assert_eq!(src_dtype, DT_F32, "a converting write reads f32");
    let v = f32::from_le_bytes(src[4 * src_i..4 * src_i + 4].try_into().unwrap());
    encode(&[v], dst_dtype, 0)
}

/// A spread of finite values for the conversions: ordinary magnitudes, values
/// past FP8's 448 (saturated), FP8 subnormal magnitudes, signed zeros and
/// exact halfway points of both formats. Every value is an f32 normal or zero,
/// so the device's subnormal flush cannot touch an input.
fn conversion_values(n: usize, seed: u64) -> Vec<f32> {
    let r = random_f32(n, seed);
    let mut v: Vec<f32> = r
        .iter()
        .enumerate()
        .map(|(i, &x)| match i % 4 {
            0 => x * 4.0,
            1 => x * 700.0,
            2 => x * 0.02,
            _ => x,
        })
        .collect();
    // 0.0, -0.0; 1 + 2^-4 is halfway between FP8 codes 0x38 and 0x39 (ties to
    // 0x38); 1 + 3 * 2^-4 halfway between 0x39 and 0x3a (ties to 0x3a);
    // 1 + 2^-8 halfway between two bf16 values; 450 rounds into saturation.
    let specials = [0.0f32, -0.0, 1.0625, 1.1875, -1.0625, 1.0 + 1.0 / 256.0, 450.0, -1.0e4];
    for (slot, s) in v.iter_mut().zip(specials) {
        *slot = s;
    }
    v
}

// ---------------------------------------------------------------------------
// log_sigmoid
// ---------------------------------------------------------------------------

fn sigmoid_neg(x: f64) -> f64 {
    // sigmoid(-x), without overflow on either side.
    if x >= 0.0 {
        let e = (-x).exp();
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + x.exp())
    }
}

/// Element-wise relative bound: `precise::exp`, the 8-term `atanh` series for
/// `ln(1 + e)` (truncation below 1e-9 at `z <= 1/3`) and about a dozen
/// roundings, with no cancellation (both terms of the forward and every
/// factor of the backward have one sign). 64 U leaves room for a 16-ulp exp
/// and is two orders below a wrong branch or a dropped series term.
const LOG_SIGMOID_REL: f64 = 64.0 * U;

fn assert_rel(what: &str, got: &[f32], want: &[f64], rel: f64) {
    let mut worst = 0.0f64;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        let err = (f64::from(g) - w).abs();
        assert!(
            g.is_finite() && err <= rel * w.abs(),
            "{what}[{i}]: got {g} want {w} (err {err:.3e} > {:.3e})",
            rel * w.abs()
        );
        worst = worst.max(err / w.abs().max(f64::MIN_POSITIVE));
    }
    println!("kcheck kv_cache {what}: worst relative err {worst:.3e} (bound {rel:.3e})");
}

fn log_sigmoid(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    // |x| <= 20 keeps exp(-|x|) >= 2e-9, a normal: the subnormal flush is the
    // documented device policy, not a log_sigmoid property.
    let n = 1000usize;
    let mut x: Vec<f32> = random_f32(n, 71).iter().map(|v| v * 20.0).collect();
    x[..6].copy_from_slice(&[0.0, -0.0, 20.0, -20.0, 1.0e-3, -1.0e-3]);
    let g: Vec<f32> = random_f32(n, 72).iter().map(|v| v * 3.0 + 0.25).collect();
    let want_fwd: Vec<f64> = x
        .iter()
        .map(|&v| {
            let v = f64::from(v);
            v.min(0.0) - (-v.abs()).exp().ln_1p()
        })
        .collect();
    let want_bwd: Vec<f64> = x
        .iter()
        .zip(&g)
        .map(|(&v, &gv)| f64::from(gv) * sigmoid_neg(f64::from(v)))
        .collect();

    let fwd = |rt: &Arc<GpuRuntime>, input: &[f32]| -> (Vec<f32>, Vec<u32>, [u32; 2]) {
        let (bx, out, st) = (buf(rt, input), buf(rt, &vec![0.0; input.len()]), buf_u32(rt, &[0, 0]));
        launch_1d(rt, "tessl_log_sigmoid_fwd", input.len(), |b| {
            b.bind_gpu_buf(&bx, 0);
            b.bind_gpu_buf(&out, 1);
            b.bind_gpu_buf(&st, 2);
            b.bind_u32(input.len() as u32, 3);
        });
        sync(rt, "tessl_log_sigmoid_fwd");
        let o = out.contents_f32()[..input.len()].to_vec();
        let bits = o.iter().map(|v| v.to_bits()).collect();
        (o, bits, status(&st))
    };
    let bwd = |rt: &Arc<GpuRuntime>, input: &[f32], grad: &[f32]| -> (Vec<f32>, Vec<u32>, [u32; 2]) {
        let (bx, bg) = (buf(rt, input), buf(rt, grad));
        let (out, st) = (buf(rt, &vec![0.0; input.len()]), buf_u32(rt, &[0, 0]));
        launch_1d(rt, "tessl_log_sigmoid_bwd", input.len(), |b| {
            b.bind_gpu_buf(&bx, 0);
            b.bind_gpu_buf(&bg, 1);
            b.bind_gpu_buf(&out, 2);
            b.bind_gpu_buf(&st, 3);
            b.bind_u32(input.len() as u32, 4);
        });
        sync(rt, "tessl_log_sigmoid_bwd");
        let o = out.contents_f32()[..input.len()].to_vec();
        let bits = o.iter().map(|v| v.to_bits()).collect();
        (o, bits, status(&st))
    };

    ledger.credit(rt, "tessl_log_sigmoid_fwd", &["tessl_log_sigmoid_fwd"], || {
        let (got, _, st) = fwd(rt, &x);
        assert_eq!(st, [0, 0], "tessl_log_sigmoid_fwd: finite inputs set a status word");
        assert_rel("tessl_log_sigmoid_fwd", &got, &want_fwd, LOG_SIGMOID_REL);
        // A non-finite input flags ST_IN and stores the quiet NaN for itself
        // only; its neighbours are still computed.
        let bad = [1.0f32, f32::NAN, -2.0, f32::INFINITY];
        let (got, bits, st) = fwd(rt, &bad);
        assert_eq!(st, [1, 0], "tessl_log_sigmoid_fwd: non-finite input status");
        assert_eq!(
            (bits[1], bits[3]),
            (QNAN_BITS, QNAN_BITS),
            "tessl_log_sigmoid_fwd: rejected elements"
        );
        let w = |v: f64| v.min(0.0) - (-v.abs()).exp().ln_1p();
        assert_rel(
            "tessl_log_sigmoid_fwd finite neighbours",
            &[got[0], got[2]],
            &[w(1.0), w(-2.0)],
            LOG_SIGMOID_REL,
        );
    });

    ledger.credit(rt, "tessl_log_sigmoid_bwd", &["tessl_log_sigmoid_bwd"], || {
        let (got, _, st) = bwd(rt, &x, &g);
        assert_eq!(st, [0, 0], "tessl_log_sigmoid_bwd: finite inputs set a status word");
        assert_rel("tessl_log_sigmoid_bwd", &got, &want_bwd, LOG_SIGMOID_REL);
        let (_, bits, st) = bwd(rt, &[0.5, f32::NAN, 0.5], &[1.0, 1.0, f32::NEG_INFINITY]);
        assert_eq!(st, [1, 0], "tessl_log_sigmoid_bwd: non-finite operand status");
        assert_eq!(
            (bits[1], bits[2]),
            (QNAN_BITS, QNAN_BITS),
            "tessl_log_sigmoid_bwd: rejected elements"
        );
    });
}

// ---------------------------------------------------------------------------
// FP8 finite check
// ---------------------------------------------------------------------------

fn check_finite_fp8(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    // 41 finite codes, with NaN codes (0x7f, 0xff) planted at 3 and 37.
    let mut bytes: Vec<u8> = (0..41u32)
        .map(|i| ((i * 37 + 5) % 0x7e) as u8 | ((i & 1) << 7) as u8)
        .collect();
    bytes[3] = 0xff;
    bytes[37] = 0x7f;
    let x = bytes_buf(rt, &bytes);
    let run = |first: u32, n: u32, word: u32| -> [u32; 2] {
        let st = buf_u32(rt, &[0, 0]);
        launch_1d(
            rt,
            "tessl_check_finite_fp8",
            (n as usize).div_ceil(CHECK_PER_THREAD),
            |b| {
                b.bind_gpu_buf(&x, 0);
                b.bind_gpu_buf(&st, 1);
                b.bind_u32(n, 2);
                b.bind_u32(word, 3);
                b.bind_u32(first, 4);
            },
        );
        sync(rt, "tessl_check_finite_fp8");
        status(&st)
    };
    ledger.credit(rt, "tessl_check_finite_fp8", &["tessl_check_finite_fp8"], || {
        // Elements 4..37: both NaN codes lie outside the window.
        assert_eq!(run(4, 33, 0), [0, 0], "tessl_check_finite_fp8: clean window flagged");
        // 4..38 reaches 0x7f at 37; the flag goes to the word asked for.
        assert_eq!(run(4, 34, 1), [0, 1], "tessl_check_finite_fp8: 0x7f missed");
        // 0xff (negative NaN) alone.
        assert_eq!(run(3, 1, 0), [1, 0], "tessl_check_finite_fp8: 0xff missed");
    });
}

// ---------------------------------------------------------------------------
// ring KV write
// ---------------------------------------------------------------------------

const SENTINEL: u8 = 0x5a;

fn kv_write_typed(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    // [batch, tn, kv_heads * d] into a [batch, cap, kv_heads * d] ring,
    // starting at slot 3 of 5 so the last two positions wrap to slots 0 and 1.
    let (batch, tn, cap, row, at_slot) = (2usize, 4usize, 5usize, 8usize, 3usize);
    let (span, cap_span) = (tn * row, cap * row);
    let n = batch * span;
    let values = conversion_values(n, 81);
    let cases = [
        (DT_BF16, DT_F32, 5usize, 3usize),
        (DT_FP8, DT_F32, 7, 1),
        (DT_BF16, DT_BF16, 1, 2),
        (DT_FP8, DT_FP8, 2, 5),
        (DT_F32, DT_F32, 3, 0),
    ];
    let run = |cache_dtype: u32, src_dtype: u32, cache_first: usize, src_first: usize, st0: [u32; 2]| {
        let src_img = encode(&values, src_dtype, src_first);
        let cache_len = (cache_first + batch * cap_span) * elem_bytes(cache_dtype);
        let (src, cache) = (bytes_buf(rt, &src_img), bytes_buf(rt, &vec![SENTINEL; cache_len]));
        let st = buf_u32(rt, &st0);
        launch_1d(rt, "tessl_kv_write_typed", n, |b| {
            b.bind_gpu_buf(&src, 0);
            b.bind_gpu_buf(&cache, 1);
            b.bind_gpu_buf(&st, 2);
            b.bind_u32(n as u32, 3);
            b.bind_u32(span as u32, 4);
            b.bind_u32(cap_span as u32, 5);
            b.bind_u32(at_slot as u32, 6);
            b.bind_u32(row as u32, 7);
            b.bind_u32(cap as u32, 8);
            b.bind_u32(cache_dtype, 9);
            b.bind_u32(src_dtype, 10);
            b.bind_u32(cache_first as u32, 11);
            b.bind_u32(src_first as u32, 12);
        });
        sync(rt, "tessl_kv_write_typed");
        (src_img, read_bytes(&cache, cache_len), cache_len)
    };
    ledger.credit(rt, "tessl_kv_write_typed", &["tessl_kv_write_typed"], || {
        for (cache_dtype, src_dtype, cache_first, src_first) in cases {
            let what = format!("tessl_kv_write_typed cache {cache_dtype} src {src_dtype}");
            let (src_img, got, cache_len) = run(cache_dtype, src_dtype, cache_first, src_first, [0, 0]);
            let mut want = vec![SENTINEL; cache_len];
            let es = elem_bytes(cache_dtype);
            for i in 0..n {
                let (b, r) = (i / span, i % span);
                let t = r / row;
                let slot = (at_slot + t) % cap;
                let dst = cache_first + b * cap_span + slot * row + (r - t * row);
                want[dst * es..(dst + 1) * es].copy_from_slice(&convert(
                    &src_img,
                    src_dtype,
                    src_first + i,
                    cache_dtype,
                ));
            }
            if let Some(k) = (0..cache_len).find(|&k| got[k] != want[k]) {
                panic!(
                    "{what}: byte {k} (element {}) got {:#04x} want {:#04x}",
                    k / es,
                    got[k],
                    want[k]
                );
            }
        }
        // A status word set by the preceding finite check blocks every write.
        for st0 in [[1, 0], [0, 1]] {
            let (_, got, _) = run(DT_FP8, DT_F32, 0, 0, st0);
            assert!(
                got.iter().all(|&b| b == SENTINEL),
                "tessl_kv_write_typed: wrote with status {st0:?}"
            );
        }
    });
}

// ---------------------------------------------------------------------------
// attention reference
// ---------------------------------------------------------------------------

/// One query row over `keys` (each a `(k, v)` pair of decoded rows): the f64
/// softmax attention, and `scale * sum |q_c k_c|` maximised over the keys.
fn attend(q: &[f32], keys: &[(Vec<f64>, Vec<f64>)], scale: f64) -> (Vec<f64>, f64) {
    let d = q.len();
    let mut smax = 0.0f64;
    let s: Vec<f64> = keys
        .iter()
        .map(|(k, _)| {
            smax = smax.max(scale * (0..d).map(|c| (f64::from(q[c]) * k[c]).abs()).sum::<f64>());
            scale * (0..d).map(|c| f64::from(q[c]) * k[c]).sum::<f64>()
        })
        .collect();
    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let total: f64 = w.iter().sum();
    let mut out = vec![0.0f64; d];
    for ((_, v), wj) in keys.iter().zip(&w) {
        for c in 0..d {
            out[c] += wj * v[c];
        }
    }
    (out.into_iter().map(|o| o / total).collect(), smax)
}

/// Worst-case absolute error of one f32 attention output row, from the
/// kernel's arithmetic: each score is a `d`-term f32 dot product scaled once,
/// so it errs by at most `(d + 1) U smax`; each softmax weight inherits twice
/// that plus the exp error (taken as 4 U); the normalised output turns a
/// weight error `e` into at most `2 e vmax`; the online rescaling and the
/// `keys` weighted sums add `3 keys U vmax`; a split merge adds
/// `8 splits U vmax`. The bound is twice that sum.
fn attn_bound(d: usize, keys: usize, splits: usize, smax: f64, vmax: f64) -> f64 {
    let weight = 2.0 * (d as f64 + 1.0) * smax + 4.0;
    2.0 * (2.0 * weight + 3.0 * keys as f64 + 8.0 * splits as f64) * U * vmax
}

fn assert_rows(what: &str, got: &[f32], want: &[Vec<f64>], bounds: &[f64]) {
    let d = want[0].len();
    let mut worst = 0.0f64;
    for (r, (w, &bound)) in want.iter().zip(bounds).enumerate() {
        for c in 0..d {
            let g = got[r * d + c];
            let err = (f64::from(g) - w[c]).abs();
            assert!(
                g.is_finite() && err <= bound,
                "{what}: row {r} dim {c}: got {g} want {} (err {err:.3e} > bound {bound:.3e})",
                w[c]
            );
            worst = worst.max(err / bound);
        }
    }
    println!("kcheck kv_cache {what}: worst err/bound {worst:.3}");
}

/// Random K/V values for a cache of `elems` elements in `dtype`, already
/// rounded to what the device decodes, and their byte image after `first`
/// zero elements.
fn kv_values(elems: usize, seed: u64, dtype: u32, first: usize) -> (Vec<f64>, Vec<u8>) {
    let raw = random_f32(elems, seed);
    let img = encode(&raw, dtype, first);
    let vals = (0..elems).map(|i| decode(&img, dtype, first + i)).collect();
    (vals, img)
}

// ---------------------------------------------------------------------------
// ring cached attention (+ split merge)
// ---------------------------------------------------------------------------

struct RingCase {
    label: &'static str,
    dtype: u32,
    kv_len: usize,
    window: usize,
    splits: usize,
}

fn cached_attn_typed(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let cases = [
        // Window 32 over 70 positions in a 40-slot ring: keys 36..69 wrap
        // through slot 0, and two splits go through the merge.
        RingCase {
            label: "fp8 window 32 ring wrap, 2 splits",
            dtype: DT_FP8,
            kv_len: 70,
            window: 32,
            splits: 2,
        },
        RingCase {
            label: "bf16 no window, 1 split",
            dtype: DT_BF16,
            kv_len: 40,
            window: 0,
            splits: 1,
        },
    ];
    let names: &[&str] = &["tessl_cached_attn_typed", "tessl_kv_attn_merge"];
    ledger.credit(rt, "tessl_cached_attn_typed", names, || {
        for c in &cases {
            ring_case(rt, c);
        }
    });
}

fn ring_case(rt: &Arc<GpuRuntime>, c: &RingCase) {
    let (batch, tq, heads, kv_heads, d, cap) = (2usize, 3usize, 4usize, 2usize, 64usize, 40usize);
    let (k_first, v_first) = (3usize, 5usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let q = random_f32(batch * tq * heads * d, 91);
    let cache_elems = batch * cap * kv_heads * d;
    let (kv, kimg) = kv_values(cache_elems, 92, c.dtype, k_first);
    let (vv, vimg) = kv_values(cache_elems, 93, c.dtype, v_first);
    // `cached_attn_origin`: query 0's window start, the first key any split reads.
    let first_q = c.kv_len - tq;
    let origin = if c.window > 0 {
        (first_q + 1).saturating_sub(c.window)
    } else {
        0
    };
    let span = c.kv_len - origin;
    let chunk = span.div_ceil(c.splits);
    let groups = tq * heads;
    let rows = groups * batch;

    let mut want = Vec::with_capacity(rows);
    let mut bounds = Vec::with_capacity(rows);
    let vmax = vv.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    for b in 0..batch {
        for i in 0..tq {
            for hh in 0..heads {
                let kh = hh / (heads / kv_heads);
                let pos = c.kv_len - tq + i;
                let lo = if c.window > 0 {
                    (pos + 1).saturating_sub(c.window)
                } else {
                    0
                };
                let keys: Vec<(Vec<f64>, Vec<f64>)> = (lo..=pos)
                    .map(|j| {
                        let base = ((b * cap + j % cap) * kv_heads + kh) * d;
                        (kv[base..base + d].to_vec(), vv[base..base + d].to_vec())
                    })
                    .collect();
                let qb = ((b * tq + i) * heads + hh) * d;
                let (o, smax) = attend(&q[qb..qb + d], &keys, f64::from(scale));
                bounds.push(attn_bound(d, keys.len(), c.splits, smax, vmax));
                want.push(o);
            }
        }
    }

    let run = |kimg: &[u8]| -> (Vec<f32>, [u32; 2]) {
        let (bq, bk, bv) = (buf(rt, &q), bytes_buf(rt, kimg), bytes_buf(rt, &vimg));
        let out = buf(rt, &vec![0.0; rows * d]);
        let st = buf_u32(rt, &[0, 0]);
        let part = if c.splits > 1 {
            buf(rt, &vec![0.0; rows * c.splits * (d + 2)])
        } else {
            buf(rt, &vec![0.0; rows * d])
        };
        launch_tg(
            rt,
            "tessl_cached_attn_typed",
            groups * c.splits,
            batch,
            CA_THREADS,
            |bd| {
                bd.bind_gpu_buf(&bq, 0);
                bd.bind_gpu_buf(&bk, 1);
                bd.bind_gpu_buf(&bv, 2);
                bd.bind_gpu_buf(&out, 3);
                bd.bind_gpu_buf(&st, 4);
                bd.bind_u32(tq as u32, 5);
                bd.bind_u32(heads as u32, 6);
                bd.bind_u32(kv_heads as u32, 7);
                bd.bind_u32(d as u32, 8);
                bd.bind_u32(cap as u32, 9);
                bd.bind_u32(c.kv_len as u32, 10);
                bd.bind_f32(scale, 11);
                bd.bind_u32(c.splits as u32, 12);
                bd.bind_u32(chunk as u32, 13);
                bd.bind_gpu_buf(&part, 14);
                bd.bind_u32(c.window as u32, 15);
                bd.bind_u32(origin as u32, 16);
                bd.bind_u32(c.dtype, 17);
                bd.bind_u32(k_first as u32, 18);
                bd.bind_u32(v_first as u32, 19);
            },
        );
        if c.splits > 1 {
            launch_tg(rt, "tessl_kv_attn_merge", groups, batch, d, |bd| {
                bd.bind_gpu_buf(&part, 0);
                bd.bind_gpu_buf(&out, 1);
                bd.bind_gpu_buf(&st, 2);
                bd.bind_u32(d as u32, 3);
                bd.bind_u32(c.splits as u32, 4);
            });
        }
        sync(rt, "tessl_cached_attn_typed");
        // One host mapping at a time: the output copy's mapping ends here.
        let o = out.contents_f32()[..rows * d].to_vec();
        (o, status(&st))
    };

    let what = format!("tessl_cached_attn_typed [{}]", c.label);
    let (got, st) = run(&kimg);
    assert_eq!(st, [0, 0], "{what}: finite cache set a status word");
    assert_rows(&what, &got, &want, &bounds);

    // A NaN code in a key every query of batch 0 reads (position kv_len - 1)
    // flags ST_IN.
    let mut poisoned = kimg.clone();
    let at = (k_first + ((c.kv_len - 1) % cap) * kv_heads * d) * elem_bytes(c.dtype);
    match c.dtype {
        // E4M3FN NaN.
        DT_FP8 => poisoned[at] = 0x7f,
        // bf16 quiet NaN 0x7fc0, little-endian.
        _ => poisoned[at..at + 2].copy_from_slice(&0x7fc0u16.to_le_bytes()),
    }
    let (_, st) = run(&poisoned);
    assert_eq!(st[ST_IN], 1, "{what}: NaN key not flagged");
}

// ---------------------------------------------------------------------------
// paged KV write (+ slot check)
// ---------------------------------------------------------------------------

fn paged_kv_write(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let (row, total_slots) = (8usize, 12usize);
    let good: [u32; 5] = [7, 0, 11, 3, 4];
    let num_tokens = good.len();
    let n = num_tokens * row;
    let values = conversion_values(n, 101);

    let check = |mapping: &[u32]| -> [u32; 2] {
        let (sm, st) = (buf_u32(rt, mapping), buf_u32(rt, &[0, 0]));
        launch_1d(
            rt,
            "tessl_paged_kv_check",
            mapping.len().div_ceil(CHECK_PER_THREAD),
            |b| {
                b.bind_gpu_buf(&sm, 0);
                b.bind_gpu_buf(&st, 1);
                b.bind_u32(mapping.len() as u32, 2);
                b.bind_u32(total_slots as u32, 3);
            },
        );
        sync(rt, "tessl_paged_kv_check");
        status(&st)
    };
    ledger.credit(rt, "tessl_paged_kv_check", &["tessl_paged_kv_check"], || {
        assert_eq!(check(&good), [0, 0], "tessl_paged_kv_check: valid mapping flagged");
        assert_eq!(
            check(&[7, 0, 12, 3, 4]),
            [1, 0],
            "tessl_paged_kv_check: slot 12 of 12 missed"
        );
        assert_eq!(check(&[u32::MAX]), [1, 0], "tessl_paged_kv_check: u32::MAX missed");
    });

    let write =
        |mapping: &[u32], pool_dtype: u32, src_dtype: u32, pool_first: usize, src_first: usize, st0: [u32; 2]| {
            let src_img = encode(&values, src_dtype, src_first);
            let pool_len = (pool_first + total_slots * row) * elem_bytes(pool_dtype);
            let (src, pool) = (bytes_buf(rt, &src_img), bytes_buf(rt, &vec![SENTINEL; pool_len]));
            let (sm, st) = (buf_u32(rt, mapping), buf_u32(rt, &st0));
            launch_1d(rt, "tessl_paged_kv_write", n, |b| {
                b.bind_gpu_buf(&src, 0);
                b.bind_gpu_buf(&sm, 1);
                b.bind_gpu_buf(&pool, 2);
                b.bind_gpu_buf(&st, 3);
                b.bind_u32(n as u32, 4);
                b.bind_u32(row as u32, 5);
                b.bind_u32(total_slots as u32, 6);
                b.bind_u32(pool_dtype, 7);
                b.bind_u32(src_dtype, 8);
                b.bind_u32(pool_first as u32, 9);
                b.bind_u32(src_first as u32, 10);
            });
            sync(rt, "tessl_paged_kv_write");
            (src_img, read_bytes(&pool, pool_len), pool_len)
        };
    ledger.credit(rt, "tessl_paged_kv_write", &["tessl_paged_kv_write"], || {
        for (pool_dtype, src_dtype, pool_first, src_first) in [
            (DT_FP8, DT_F32, 3usize, 2usize),
            (DT_BF16, DT_BF16, 1, 4),
            (DT_BF16, DT_F32, 0, 0),
        ] {
            let what = format!("tessl_paged_kv_write pool {pool_dtype} src {src_dtype}");
            let (src_img, got, pool_len) = write(&good, pool_dtype, src_dtype, pool_first, src_first, [0, 0]);
            let es = elem_bytes(pool_dtype);
            let mut want = vec![SENTINEL; pool_len];
            for i in 0..n {
                let (t, col) = (i / row, i % row);
                let dst = pool_first + good[t] as usize * row + col;
                want[dst * es..(dst + 1) * es].copy_from_slice(&convert(
                    &src_img,
                    src_dtype,
                    src_first + i,
                    pool_dtype,
                ));
            }
            if let Some(k) = (0..pool_len).find(|&k| got[k] != want[k]) {
                panic!("{what}: byte {k} got {:#04x} want {:#04x}", got[k], want[k]);
            }
        }
        // The kernel's own bound check skips an out-of-range slot even with a
        // clean status, and still writes the valid rows.
        let mapping = [7u32, 0, 12, 3, 4];
        let (src_img, got, pool_len) = write(&mapping, DT_FP8, DT_F32, 0, 0, [0, 0]);
        let mut want = vec![SENTINEL; pool_len];
        for i in 0..n {
            let (t, col) = (i / row, i % row);
            if mapping[t] as usize >= total_slots {
                continue;
            }
            let dst = mapping[t] as usize * row + col;
            want[dst..dst + 1].copy_from_slice(&convert(&src_img, DT_F32, i, DT_FP8));
        }
        assert_eq!(got, want, "tessl_paged_kv_write: out-of-range slot handling");
        // A set status word (the slot check's or the finite check's) blocks all writes.
        let (_, got, _) = write(&good, DT_FP8, DT_F32, 0, 0, [1, 0]);
        assert!(
            got.iter().all(|&b| b == SENTINEL),
            "tessl_paged_kv_write: wrote with ST_IN set"
        );
    });
}

// ---------------------------------------------------------------------------
// paged attention (+ split merge)
// ---------------------------------------------------------------------------

struct PagedCase {
    label: &'static str,
    dtype: u32,
    window: usize,
    splits: usize,
}

fn paged_attn(rt: &Arc<GpuRuntime>, ledger: &mut Ledger) {
    let cases = [
        PagedCase {
            label: "fp8 no window, 1 split",
            dtype: DT_FP8,
            window: 0,
            splits: 1,
        },
        PagedCase {
            label: "bf16 window 5, 3 splits",
            dtype: DT_BF16,
            window: 5,
            splits: 3,
        },
    ];
    let names: &[&str] = &["tessl_paged_attn", "tessl_kv_attn_merge"];
    ledger.credit(rt, "tessl_paged_attn", names, || {
        for c in &cases {
            paged_case(rt, c);
        }
    });
}

fn paged_case(rt: &Arc<GpuRuntime>, c: &PagedCase) {
    let (heads, kv_heads, d) = (4usize, 2usize, 32usize);
    let (block_size, max_blocks, num_blocks) = (4usize, 4usize, 10usize);
    let query_offsets: [u32; 3] = [0, 2, 5];
    let context_lens: [u32; 2] = [9, 13];
    // Sequence 0 uses three blocks (its fourth entry is never read); sequence 1 all four.
    let block_tables: [u32; 8] = [3, 7, 1, 0, 9, 2, 5, 8];
    let (num_seqs, total_q) = (2usize, 5usize);
    let (k_first, v_first) = (2usize, 6usize);
    let scale = 1.0f32 / (d as f32).sqrt();
    let groups = total_q * heads;
    let q = random_f32(groups * d, 111);
    let pool_elems = num_blocks * block_size * kv_heads * d;
    let (kv, kimg) = kv_values(pool_elems, 112, c.dtype, k_first);
    let (vv, vimg) = kv_values(pool_elems, 113, c.dtype, v_first);
    let vmax = vv.iter().fold(0.0f64, |m, x| m.max(x.abs()));

    let mut want = Vec::with_capacity(groups);
    let mut bounds = Vec::with_capacity(groups);
    for s in 0..num_seqs {
        let (q0, q1) = (query_offsets[s] as usize, query_offsets[s + 1] as usize);
        let ctx = context_lens[s] as usize;
        for tok in q0..q1 {
            let q_pos = ctx - (q1 - q0) + (tok - q0);
            let lo = if c.window > 0 {
                (q_pos + 1).saturating_sub(c.window)
            } else {
                0
            };
            for hh in 0..heads {
                let kh = hh / (heads / kv_heads);
                let keys: Vec<(Vec<f64>, Vec<f64>)> = (lo..=q_pos)
                    .map(|j| {
                        let phys = block_tables[s * max_blocks + j / block_size] as usize;
                        let base = ((phys * block_size + j % block_size) * kv_heads + kh) * d;
                        (kv[base..base + d].to_vec(), vv[base..base + d].to_vec())
                    })
                    .collect();
                let row = tok * heads + hh;
                let (o, smax) = attend(&q[row * d..(row + 1) * d], &keys, f64::from(scale));
                bounds.push(attn_bound(d, keys.len(), c.splits, smax, vmax));
                want.push(o);
            }
        }
    }

    let run = |offsets: &[u32]| -> (Vec<f32>, [u32; 2]) {
        let (bq, bk, bv) = (buf(rt, &q), bytes_buf(rt, &kimg), bytes_buf(rt, &vimg));
        let (bt, cl, qo) = (
            buf_u32(rt, &block_tables),
            buf_u32(rt, &context_lens),
            buf_u32(rt, offsets),
        );
        let out = buf(rt, &vec![0.0; groups * d]);
        let st = buf_u32(rt, &[0, 0]);
        let part = if c.splits > 1 {
            buf(rt, &vec![0.0; groups * c.splits * (d + 2)])
        } else {
            buf(rt, &vec![0.0; groups * d])
        };
        launch_tg(rt, "tessl_paged_attn", groups * c.splits, 1, CA_THREADS, |bd| {
            bd.bind_gpu_buf(&bq, 0);
            bd.bind_gpu_buf(&bk, 1);
            bd.bind_gpu_buf(&bv, 2);
            bd.bind_gpu_buf(&bt, 3);
            bd.bind_gpu_buf(&cl, 4);
            bd.bind_gpu_buf(&qo, 5);
            bd.bind_gpu_buf(&out, 6);
            bd.bind_gpu_buf(&st, 7);
            bd.bind_u32(total_q as u32, 8);
            bd.bind_u32(num_seqs as u32, 9);
            bd.bind_u32(max_blocks as u32, 10);
            bd.bind_u32(num_blocks as u32, 11);
            bd.bind_u32(block_size as u32, 12);
            bd.bind_u32(heads as u32, 13);
            bd.bind_u32(kv_heads as u32, 14);
            bd.bind_u32(d as u32, 15);
            bd.bind_f32(scale, 16);
            bd.bind_u32(c.splits as u32, 17);
            bd.bind_gpu_buf(&part, 18);
            bd.bind_u32(c.window as u32, 19);
            bd.bind_u32(c.dtype, 20);
            bd.bind_u32(k_first as u32, 21);
            bd.bind_u32(v_first as u32, 22);
        });
        if c.splits > 1 {
            launch_tg(rt, "tessl_kv_attn_merge", groups, 1, d, |bd| {
                bd.bind_gpu_buf(&part, 0);
                bd.bind_gpu_buf(&out, 1);
                bd.bind_gpu_buf(&st, 2);
                bd.bind_u32(d as u32, 3);
                bd.bind_u32(c.splits as u32, 4);
            });
        }
        sync(rt, "tessl_paged_attn");
        // One host mapping at a time: the output copy's mapping ends here.
        let o = out.contents_f32()[..groups * d].to_vec();
        (o, status(&st))
    };

    let what = format!("tessl_paged_attn [{}]", c.label);
    let (got, st) = run(&query_offsets);
    assert_eq!(st, [0, 0], "{what}: valid metadata and finite pools set a status word");
    assert_rows(&what, &got, &want, &bounds);
    // query_offsets[num_seqs] != total_q: rejected on the device.
    let (_, st) = run(&[0, 2, 4]);
    assert_eq!(st[ST_IN], 1, "{what}: inconsistent query_offsets not flagged");
}
