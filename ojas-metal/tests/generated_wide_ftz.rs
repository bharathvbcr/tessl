//! The kernelgen wide-float normaliser flushes a subnormal to the zero of its
//! sign from the bits, as the declared flush-to-zero contract says, instead of
//! leaning on the GPU.
//!
//! `gen_wide_normalize(m, e)` (in the checked-in `kernels/generated_math.metal`)
//! returns `m * 2^e` as a mantissa in `[1, 2)` and an exponent. Its old
//! subnormal branch rescaled `m` by `2^24` in float. The Apple GPU flushes that
//! subnormal operand, so the product was `0`, its exponent field read as the
//! smallest one, and the branch returned `{1.0, e - 151}`: `2^-151` for a
//! subnormal at `e = 0`, a non-zero value that later scaling could carry back
//! into the normal range. This test compiles a probe kernel against the
//! generated source with `build.rs`'s flags and runs it on the GPU: every
//! subnormal must come back as exactly the signed zero, and every normal value
//! must still normalise exactly (so the probe is not vacuous).

#![cfg(all(target_os = "macos", feature = "metal"))]

mod common;

use std::path::Path;

use common::compile_test_metallib;
use tessl::dispatch::{dispatch_1d, set_gpu_buf_offset, set_u32};
use tessl::runtime::GpuRuntime;

const PROBE_MSL: &str = r#"
#include "generated_math.metal"

kernel void probe_gen_wide_normalize(
    device const float *x [[buffer(0)]],
    device const int *e_in [[buffer(1)]],
    device float *m_out [[buffer(2)]],
    device int *e_out [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    const GenWideFloat w = gen_wide_normalize(x[i], e_in[i]);
    m_out[i] = w.m;
    e_out[i] = w.e;
}
"#;

/// `(m bits, e)` for each `(x, e)` input, from the GPU.
fn normalize_on_gpu(inputs: &[(f32, i32)]) -> Vec<(u32, i32)> {
    let kernels = Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels");
    let lib = compile_test_metallib("generated_wide_ftz", PROBE_MSL, &[&kernels]);
    let rt = GpuRuntime::new().expect("a Metal device");
    rt.add_metallib(&lib).expect("load the probe metallib");
    let n = inputs.len();
    let x = rt.alloc_buffer(n * 4).expect("allocate x");
    let e_in = rt.alloc_buffer(n * 4).expect("allocate e");
    let m_out = rt.alloc_buffer(n * 4).expect("allocate m_out");
    let e_out = rt.alloc_buffer(n * 4).expect("allocate e_out");
    x.try_contents_f32().expect("map x")[..n].copy_from_slice(&inputs.iter().map(|p| p.0).collect::<Vec<_>>());
    e_in.try_contents_u32().expect("map e")[..n]
        .copy_from_slice(&inputs.iter().map(|p| p.1 as u32).collect::<Vec<_>>());
    // A sentinel the kernel must overwrite.
    m_out.try_contents_u32().expect("map m_out").fill(0xdead_beef);
    let pipe = rt.pipeline("probe_gen_wide_normalize").expect("pipeline");
    dispatch_1d(&rt, &pipe, n, |b| {
        set_gpu_buf_offset(b, &x, 0, 0);
        set_gpu_buf_offset(b, &e_in, 0, 1);
        set_gpu_buf_offset(b, &m_out, 0, 2);
        set_gpu_buf_offset(b, &e_out, 0, 3);
        set_u32(b, n as u32, 4);
    })
    .expect("dispatch the probe");
    rt.synchronize().expect("synchronize");
    let m = m_out.try_contents_u32().expect("map m_out")[..n].to_vec();
    let e = e_out.try_contents_u32().expect("map e_out")[..n].to_vec();
    m.into_iter().zip(e).map(|(m, e)| (m, e as i32)).collect()
}

#[test]
fn gen_wide_normalize_flushes_subnormals_to_signed_zero_on_the_gpu() {
    let subnormals = [0x0000_0001u32, 0x0000_0002, 0x0040_0000, 0x007f_ffff];
    let exponents = [0i32, -2, 30, 200];
    let normals = [
        1.0f32,
        1.5,
        -3.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::MAX,
        6.1e-5,
        -1.0e30,
    ];
    let mut inputs = Vec::new();
    for &bits in &subnormals {
        for sign in [0u32, 0x8000_0000] {
            for &e in &exponents {
                inputs.push((f32::from_bits(sign | bits), e));
            }
        }
    }
    let n_sub = inputs.len();
    for &x in &normals {
        for &e in &exponents {
            inputs.push((x, e));
        }
    }
    for x in [0.0f32, -0.0] {
        inputs.push((x, 7));
    }
    let got = normalize_on_gpu(&inputs);

    let mut wrong = Vec::new();
    for (i, (&(x, e), &(m, eo))) in inputs.iter().zip(&got).enumerate() {
        let sign = x.to_bits() & 0x8000_0000;
        if i < n_sub || x == 0.0 {
            // Exactly the zero of x's sign, exponent 0: the value is +-0 for every e.
            if m != sign || eo != 0 {
                wrong.push(format!(
                    "x {:#010x} e {e}: got m {:#010x} ({}) e {eo}, value {:e}; want m {sign:#010x} e 0",
                    x.to_bits(),
                    m,
                    f32::from_bits(m),
                    f64::from(f32::from_bits(m)) * 2f64.powi(eo)
                ));
            }
        } else {
            // A normal x: |m| in [1, 2), x's sign, and m * 2^eo == x * 2^e exactly.
            let mf = f32::from_bits(m);
            let exact = f64::from(mf) * 2f64.powi(eo) == f64::from(x) * 2f64.powi(e);
            if !(1.0..2.0).contains(&mf.abs()) || m & 0x8000_0000 != sign || !exact {
                wrong.push(format!(
                    "x {x:e} e {e}: got m {mf} e {eo}, not a normalised {x:e} * 2^{e}"
                ));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "gen_wide_normalize: {} of {} inputs wrong:\n{}",
        wrong.len(),
        inputs.len(),
        wrong.join("\n")
    );
}
