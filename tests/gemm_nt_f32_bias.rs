//! `gemm_nt_f32_bias`: exact-f32 cooperative NT GEMM with fused strict f32
//! per-column bias (`matmul2d_tensorops_nt_f32_exact_bias{,_64x64_sg4}`),
//! compared bit-for-bit against `GemmOperands::ExactF32.nt` + `bert::bias_add`;
//! and `GemmOperands::RelaxedF32` (per-call cooperative 4-simdgroup relaxed-f32
//! NN, TN, NT and NT-bias kernels) against an f64 reference.

mod common;

use std::sync::Arc;

use common::{random_f32, tensor_bf16, tensor_f32, with_gpu};
use tessl::bert::bias_add;
use tessl::gemm::{gemm_nt_f32_bias, gemm_nt_f32_relaxed_bias, GemmOperands};
use tessl::tensor::Tensor;
use tessl::GpuRuntime;

fn read(rt: &Arc<GpuRuntime>, t: &Tensor) -> Vec<f32> {
    rt.synchronize().expect("synchronize");
    t.buffer.read_f32()[..t.numel()].to_vec()
}

fn check(shape: (usize, usize, usize)) {
    with_gpu(|rt| {
        // The cooperative exact-f32 kernels are TensorOps-only.
        if !rt.has_tensorops() {
            return;
        }
        rt.set_relaxed_precision(false);
        let (m, n, k) = shape;
        let mut a_h = random_f32(m * k, 0xd11 ^ (m * 31 + k) as u64);
        let b_h = random_f32(n * k, 0xe22 ^ (n * 17 + k) as u64);
        let mut bias_h: Vec<f32> = random_f32(n, 0xf33 ^ n as u64).iter().map(|x| x * 10.0 + 1.5).collect();
        // A row of zeros: C[0, j] = bias[j] bit-for-bit. Rows 1 and 2 carry NaN and
        // Inf so non-finite products propagate through the fused epilogue too.
        a_h[..k].fill(0.0);
        if m > 2 {
            a_h[k] = f32::NAN;
            a_h[2 * k] = f32::INFINITY;
        }
        // Subnormal, signed-zero and non-finite biases in the first columns.
        let edge_biases: [f32; 8] = [
            f32::from_bits(0x0000_0001),
            f32::from_bits(0x007f_ffff),
            f32::from_bits(0x8040_0000),
            f32::from_bits(0x0080_0000),
            -0.0,
            f32::NAN,
            f32::INFINITY,
            1.0e-30,
        ];
        for (j, &v) in edge_biases.iter().enumerate().take(n) {
            bias_h[j] = v;
        }
        let a = tensor_f32(rt, &[m, k], &a_h);
        let b = tensor_f32(rt, &[n, k], &b_h);
        let bias = tensor_f32(rt, &[n], &bias_h);

        let separate = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
        GemmOperands::ExactF32.nt(&a, &b, &separate).expect("ExactF32.nt");
        bias_add(rt, &separate.buffer, &bias.buffer, m as u32, n as u32).expect("bias_add");
        let want = read(rt, &separate);

        // Pre-fill C with NaN so any unwritten element fails bit-equality.
        let fused = tensor_f32(rt, &[m, n], &vec![f32::from_bits(0x7fa5_a5a5); m * n]);
        gemm_nt_f32_bias(&a, &b, &fused, &bias).expect("gemm_nt_f32_bias");
        let got = read(rt, &fused);

        assert_eq!(got.len(), want.len());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{m}x{n}x{k}: element [{}, {}] fused {g} ({:#010x}) vs separate {w} ({:#010x})",
                i / n,
                i % n,
                g.to_bits(),
                w.to_bits()
            );
        }
    });
}

#[test]
fn exact_f32_nt_bias_matches_separate_passes_bit_for_bit() {
    // Covers narrow (N <= 512, 64x64 sg4), wide (N > 512, 128x64 sg4),
    // exact tile multiples, and ragged edge tiles.
    for shape in [
        (5, 20, 16),
        (61, 100, 96),
        (64, 64, 64),
        (128, 512, 64),
        (130, 520, 40),
        (257, 768, 129),
        (256, 128, 128),
        (201, 256, 256),
        (1, 1, 1),
        (31, 33, 17),
        (128, 64, 64),
        (130, 70, 40),
        (256, 256, 128),
    ] {
        check(shape);
    }
}

#[test]
fn refuses_invalid_operands_and_bias() {
    with_gpu(|rt| {
        // Without TensorOps every call is refused for that reason first, so the
        // bias and operand messages below cannot be reached.
        if !rt.has_tensorops() {
            return;
        }
        let (m, n, k) = (64, 64, 64);
        let a = tensor_f32(rt, &[m, k], &random_f32(m * k, 1));
        let b = tensor_f32(rt, &[n, k], &random_f32(n * k, 2));
        let bias = tensor_f32(rt, &[n], &random_f32(n, 3));
        let out = rt.alloc_tensor_f32(&[m, n]).expect("alloc");

        let short = tensor_f32(rt, &[n - 1], &vec![0.0; n - 1]);
        assert!(gemm_nt_f32_bias(&a, &b, &out, &short)
            .expect_err("short bias")
            .contains("exactly N = 64"));
        let long = tensor_f32(rt, &[n + 1], &vec![0.0; n + 1]);
        assert!(gemm_nt_f32_bias(&a, &b, &out, &long)
            .expect_err("long bias")
            .contains("exactly N = 64"));
        let wrong_c = rt.alloc_tensor_f32(&[m, n + 1]).expect("alloc");
        assert!(gemm_nt_f32_bias(&a, &b, &wrong_c, &bias)
            .expect_err("wrong C shape")
            .contains("GEMM"));
        let half_bias = tensor_bf16(rt, &[n], &vec![0.0; n]);
        assert!(gemm_nt_f32_bias(&a, &b, &out, &half_bias)
            .expect_err("bf16 bias")
            .contains("bias must be f32"));
        let half_a = tensor_bf16(rt, &[m, k], &vec![0.0; m * k]);
        assert!(gemm_nt_f32_bias(&half_a, &b, &out, &bias).is_err());
        let aliased = out.view(&[n], 0);
        assert!(gemm_nt_f32_bias(&a, &b, &out, &aliased)
            .expect_err("aliased bias")
            .contains("must not overlap"));
    });
}

fn ref_matmul(a: &[f32], b: &[f32], m: usize, n: usize, k: usize, trans_a: bool, trans_b: bool) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut sum = 0.0f64;
            for p in 0..k {
                let av = if trans_a { a[p * m + r] } else { a[r * k + p] };
                let bv = if trans_b { b[c * k + p] } else { b[p * n + c] };
                sum += f64::from(av) * f64::from(bv);
            }
            out[r * n + c] = sum;
        }
    }
    out
}

fn rel_l2(got: &[f32], want: &[f64]) -> f64 {
    let mut err2 = 0.0f64;
    let mut ref2 = 0.0f64;
    for (&g, &w) in got.iter().zip(want.iter()) {
        assert!(g.is_finite(), "non-finite output {g}");
        let d = f64::from(g) - w;
        err2 += d * d;
        ref2 += w * w;
    }
    (err2 / ref2.max(1e-30)).sqrt()
}

#[test]
fn relaxed_f32_operands_dispatch_per_call_without_toggling_global_flag() {
    with_gpu(|rt| {
        if !rt.has_tensorops() {
            return;
        }
        rt.set_relaxed_precision(false);
        assert!(!rt.relaxed_precision());

        for &(m, n, k) in &[(1, 1, 1), (37, 53, 29), (130, 70, 64)] {
            let a_nn_h = random_f32(m * k, 0x11 ^ (m * 7 + k) as u64);
            let b_nn_h = random_f32(k * n, 0x22 ^ (k * 11 + n) as u64);
            let a_tn_h = random_f32(k * m, 0x33 ^ (k * 13 + m) as u64);
            let b_nt_h = random_f32(n * k, 0x44 ^ (n * 19 + k) as u64);
            let bias_h = random_f32(n, 0x55 ^ n as u64);

            let a_nn = tensor_f32(rt, &[m, k], &a_nn_h);
            let b_nn = tensor_f32(rt, &[k, n], &b_nn_h);
            let a_tn = tensor_f32(rt, &[k, m], &a_tn_h);
            let b_nt = tensor_f32(rt, &[n, k], &b_nt_h);
            let bias = tensor_f32(rt, &[n], &bias_h);

            // NN
            let c_nn = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
            GemmOperands::RelaxedF32.nn(&a_nn, &b_nn, &c_nn).expect("relaxed nn");
            let err = rel_l2(&read(rt, &c_nn), &ref_matmul(&a_nn_h, &b_nn_h, m, n, k, false, false));
            assert!(err < 1e-2, "relaxed nn ({m},{n},{k}) rel_l2 {err:.3e}");

            // TN
            let c_tn = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
            GemmOperands::RelaxedF32.tn(&a_tn, &b_nn, &c_tn).expect("relaxed tn");
            let err = rel_l2(&read(rt, &c_tn), &ref_matmul(&a_tn_h, &b_nn_h, m, n, k, true, false));
            assert!(err < 1e-2, "relaxed tn ({m},{n},{k}) rel_l2 {err:.3e}");

            // NT
            let c_nt = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
            GemmOperands::RelaxedF32.nt(&a_nn, &b_nt, &c_nt).expect("relaxed nt");
            let want_nt = ref_matmul(&a_nn_h, &b_nt_h, m, n, k, false, true);
            let err = rel_l2(&read(rt, &c_nt), &want_nt);
            assert!(err < 1e-2, "relaxed nt ({m},{n},{k}) rel_l2 {err:.3e}");

            // NT bias
            let c_ntb = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
            gemm_nt_f32_relaxed_bias(&a_nn, &b_nt, &c_ntb, &bias).expect("relaxed nt bias");
            let mut want_ntb = want_nt.clone();
            for r in 0..m {
                for c in 0..n {
                    want_ntb[r * n + c] += f64::from(bias_h[c]);
                }
            }
            let err = rel_l2(&read(rt, &c_ntb), &want_ntb);
            assert!(err < 1e-2, "relaxed nt bias ({m},{n},{k}) rel_l2 {err:.3e}");

            assert!(!rt.relaxed_precision(), "global relaxed_precision must stay off");
        }
    });
}
