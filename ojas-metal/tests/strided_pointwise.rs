//! Strided and broadcast pointwise ops, and F16 inputs, against `CpuBackend`
//! (ojas `301b0777`: the elementwise validators accept non-contiguous views,
//! NumPy broadcasting and F16 operands, and `MetalBackend` runs them on
//! `ojas_strided_unary` / `ojas_strided_binary`).
//!
//! `Numerics::Fast`: mul, residual_add, tanh, silu, relu, sigmoid and scale on
//! a transposed `[3, 2]` view of a `[2, 3]` buffer, the same view at a
//! non-zero byte offset, F16 inputs (contiguous and transposed, alone and next
//! to an F32 operand) and the broadcasts `[4, 1] x [1, 5]` and `[3] x [2, 3]`,
//! within the unary and binary tolerances `vision_ops.rs` uses (1e-4 absolute
//! and relative). Every call is held to one dispatch of the strided kernel.
//!
//! `Numerics::Exact`: the modes routed to `exact_strided_unary` (relu, scale)
//! and `exact_strided_binary` (residual_add, mul), on the same matrix, bit for
//! bit against CPU Exact, each call one dispatch of its exact strided kernel.
//! silu and sigmoid were in that set and failed it by one ulp on these inputs
//! (the kernel forms them in f32, CPU Exact's strided path in f64 with one
//! rounding), so under Exact they keep their pre-`301b0777` refusal on a
//! strided or F16 input, which is asserted here with no dispatch. Inputs are
//! multiples of 1/64 in `[-1.875, 1.875]`: exact in F16 and far from the
//! subnormal range, which Metal flushes.

#![cfg(target_os = "macos")]

mod common;

use common::*;
use ojas_core::{Backend, BackendCore, Budget, DType, Numerics, OjasError, Tensor};
use ojas_metal::MetalBackend;

const ATOL: f32 = 1e-4;
const RTOL: f32 = 1e-4;
const SCALE: f32 = -1.75;
const UNARY_FAST: [&str; 5] = ["tanh", "silu", "relu", "sigmoid", "scale"];
const UNARY_EXACT: [&str; 2] = ["relu", "scale"];
const UNARY_EXACT_REFUSED: [&str; 2] = ["silu", "sigmoid"];
const BINARY: [&str; 2] = ["mul", "residual_add"];

/// `n` multiples of 1/64 in `[-1.875, 1.875]`, exact in F16 and F32.
fn grid(n: usize, seed: u64) -> Vec<f32> {
    (0..n)
        .map(|i| ((i as u64 * 37 + seed * 11) % 241) as f32 - 120.0)
        .map(|k| k / 64.0)
        .collect()
}

/// The F16 bit pattern of `x`, which must be zero or a normal F16 value whose
/// F32 mantissa fits in 10 bits (every value of [`grid`]).
fn f16_bits(x: f32) -> u16 {
    if x == 0.0 {
        return if x.is_sign_negative() { 0x8000 } else { 0 };
    }
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    assert!((1..31).contains(&exp), "{x} is not a normal f16");
    assert_eq!(b & 0x1fff, 0, "{x} is not exact in f16");
    sign | ((exp as u16) << 10) | ((b >> 13) & 0x3ff) as u16
}

fn f16_host(vals: &[f32], shape: &[usize]) -> Tensor {
    let bits: Vec<u16> = vals.iter().map(|&x| f16_bits(x)).collect();
    ok("from_f16", Tensor::from_f16(&bits, shape, &Budget::new(1 << 20)))
}

fn unary<B: Backend>(b: &B, op: &str, x: &Tensor) -> Result<Tensor, OjasError> {
    match op {
        "tanh" => b.tanh_forward(x),
        "silu" => b.silu_forward(x),
        "relu" => b.relu_forward(x),
        "sigmoid" => b.sigmoid_forward(x),
        "scale" => b.scale_forward(x, SCALE),
        other => panic!("unknown unary op {other}"),
    }
}

fn binary<B: Backend>(b: &B, op: &str, x: &Tensor, y: &Tensor) -> Result<Tensor, OjasError> {
    match op {
        "mul" => b.mul_forward(x, y),
        "residual_add" => b.residual_add_forward(x, y),
        other => panic!("unknown binary op {other}"),
    }
}

/// One operand on the host and on the device, laid out the same way.
struct Pair {
    host: Tensor,
    dev: Tensor,
}

/// A `[3, 2]` transposed view of a `[2, 3]` buffer, `lead` elements into it.
fn transposed(m: &MetalBackend, seed: u64, lead: usize, f16: bool) -> Pair {
    let vals = grid(lead + 6, seed);
    let base = if f16 {
        f16_host(&vals, &[lead + 6])
    } else {
        host(&vals, &[lead + 6])
    };
    let size = if f16 { 2 } else { 4 };
    let dev_base = up(m, &base);
    let view = |t: &Tensor| ok("view", t.view(&[3, 2], &[1, 3], lead * size));
    let pair = Pair {
        host: view(&base),
        dev: view(&dev_base),
    };
    assert!(!ok("contig", pair.dev.is_contiguous()), "the view must be strided");
    assert_eq!(pair.dev.byte_offset(), lead * size);
    pair
}

fn plain(m: &MetalBackend, shape: &[usize], seed: u64, f16: bool) -> Pair {
    let vals = grid(shape.iter().product(), seed);
    let h = if f16 {
        f16_host(&vals, shape)
    } else {
        host(&vals, shape)
    };
    Pair {
        dev: up(m, &h),
        host: h,
    }
}

/// The unary operands: transposed, transposed at a non-zero byte offset, F16
/// transposed and F16 contiguous.
fn unary_operands(m: &MetalBackend) -> Vec<(&'static str, Pair)> {
    vec![
        ("transposed [3,2] of [2,3]", transposed(m, 1, 0, false)),
        ("transposed at byte offset 20", transposed(m, 2, 5, false)),
        ("f16 transposed", transposed(m, 3, 0, true)),
        ("f16 at byte offset 6", transposed(m, 4, 3, true)),
        ("f16 contiguous [2,3]", plain(m, &[2, 3], 5, true)),
    ]
}

/// The binary operand pairs: a transposed view with a contiguous `[3, 2]`,
/// the two broadcasts, an offset view, and F16 next to F16 and F32.
fn binary_operands(m: &MetalBackend) -> Vec<(&'static str, Pair, Pair)> {
    vec![
        (
            "transposed x [3,2]",
            transposed(m, 10, 0, false),
            plain(m, &[3, 2], 11, false),
        ),
        (
            "[4,1] x [1,5]",
            plain(m, &[4, 1], 12, false),
            plain(m, &[1, 5], 13, false),
        ),
        ("[3] x [2,3]", plain(m, &[3], 14, false), plain(m, &[2, 3], 15, false)),
        (
            "offset transposed x [3,2]",
            transposed(m, 16, 7, false),
            plain(m, &[3, 2], 17, false),
        ),
        (
            "f16 transposed x f32 [3,2]",
            transposed(m, 18, 0, true),
            plain(m, &[3, 2], 19, false),
        ),
        (
            "f16 [2,3] x f16 [2,3]",
            plain(m, &[2, 3], 20, true),
            plain(m, &[2, 3], 21, true),
        ),
    ]
}

#[test]
fn strided_broadcast_offset_and_f16_pointwise_match_cpu() {
    let (m, c) = (metal(), cpu());
    assert_eq!(m.numerics(), Numerics::Fast);
    for (label, x) in unary_operands(&m) {
        for op in UNARY_FAST {
            let tag = format!("{op} on {label}");
            let want = ok(&format!("cpu {tag}"), unary(&c, op, &x.host));
            ok("sync", m.sync());
            let before = m.kernel_dispatches("ojas_strided_unary");
            let got = ok(&tag, unary(&m, op, &x.dev));
            ok("sync", m.sync());
            assert_eq!(
                m.kernel_dispatches("ojas_strided_unary") - before,
                1,
                "{tag}: the strided kernel did not run once"
            );
            same_tensor(&tag, &got, &want, ATOL, RTOL);
        }
    }
    for (label, x, y) in binary_operands(&m) {
        for op in BINARY {
            let tag = format!("{op} on {label}");
            let want = ok(&format!("cpu {tag}"), binary(&c, op, &x.host, &y.host));
            ok("sync", m.sync());
            let before = m.kernel_dispatches("ojas_strided_binary");
            let got = ok(&tag, binary(&m, op, &x.dev, &y.dev));
            ok("sync", m.sync());
            assert_eq!(
                m.kernel_dispatches("ojas_strided_binary") - before,
                1,
                "{tag}: the strided kernel did not run once"
            );
            same_tensor(&tag, &got, &want, ATOL, RTOL);
        }
    }
}

#[test]
fn exact_strided_pointwise_matches_cpu_exact_bit_for_bit() {
    let (m, c) = (metal().with_numerics(Numerics::Exact), cpu());
    assert_eq!(m.numerics(), Numerics::Exact);
    assert_eq!(c.numerics(), Numerics::Exact);
    let mut mismatched = Vec::new();
    for (label, x) in unary_operands(&m) {
        for op in UNARY_EXACT {
            let tag = format!("exact {op} on {label}");
            let want = ok(&format!("cpu {tag}"), unary(&c, op, &x.host));
            ok("sync", m.sync());
            let before = m.kernel_dispatches("exact_strided_unary");
            let got = ok(&tag, unary(&m, op, &x.dev));
            ok("sync", m.sync());
            assert_eq!(
                m.kernel_dispatches("exact_strided_unary") - before,
                1,
                "{tag}: exact_strided_unary did not run once"
            );
            mismatched.extend(bit_mismatch(&tag, &got, &want));
        }
        for op in UNARY_EXACT_REFUSED {
            let tag = format!("exact {op} on {label}");
            ok(&format!("cpu {tag}"), unary(&c, op, &x.host));
            ok("sync", m.sync());
            let before = m.kernel_dispatches("exact_strided_unary");
            let got = unary(&m, op, &x.dev);
            let name = if op == "silu" {
                "silu_forward"
            } else {
                "sigmoid_forward"
            };
            match (&got, x.dev.dtype()) {
                (
                    Err(OjasError::Dtype {
                        op: o,
                        expected: DType::F32,
                        got: DType::F16,
                    }),
                    DType::F16,
                ) if *o == name => {}
                (Err(OjasError::Shape { op: o, detail }), DType::F32)
                    if *o == name && detail == "non-contiguous view is not supported" => {}
                _ => panic!("{tag}: expected the pre-301b0777 refusal, got {got:?}"),
            }
            ok("sync", m.sync());
            assert_eq!(
                m.kernel_dispatches("exact_strided_unary"),
                before,
                "{tag}: a refused call dispatched"
            );
        }
    }
    for (label, x, y) in binary_operands(&m) {
        for op in BINARY {
            let tag = format!("exact {op} on {label}");
            let want = ok(&format!("cpu {tag}"), binary(&c, op, &x.host, &y.host));
            ok("sync", m.sync());
            let before = m.kernel_dispatches("exact_strided_binary");
            let got = ok(&tag, binary(&m, op, &x.dev, &y.dev));
            ok("sync", m.sync());
            assert_eq!(
                m.kernel_dispatches("exact_strided_binary") - before,
                1,
                "{tag}: exact_strided_binary did not run once"
            );
            mismatched.extend(bit_mismatch(&tag, &got, &want));
        }
    }
    assert!(
        mismatched.is_empty(),
        "not bit-identical to CPU Exact:\n{}",
        mismatched.join("\n")
    );
}

/// `None` when `got` and `want` hold the same f32 bits, else a line naming
/// every element that differs.
fn bit_mismatch(tag: &str, got: &Tensor, want: &Tensor) -> Option<String> {
    assert_eq!(got.shape(), want.shape(), "{tag}: shape");
    assert_eq!(got.device(), Some(ojas_core::BackendId::Metal), "{tag}: residency");
    let (g, w) = (bits(&down(got)), bits(&ok(tag, want.to_f32_vec())));
    let diffs: Vec<String> = g
        .iter()
        .zip(&w)
        .enumerate()
        .filter(|(_, (a, b))| a != b)
        .map(|(i, (a, b))| format!("[{i}] {a:#010x} vs cpu {b:#010x}"))
        .collect();
    (!diffs.is_empty()).then(|| format!("{tag}: {}", diffs.join(", ")))
}
