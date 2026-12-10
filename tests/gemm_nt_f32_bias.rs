//! `gemm_nt_f32_bias` (exact f32 NT GEMM with fused strict register-epilogue
//! bias) and `GemmOperands::RelaxedF32` (per-call cooperative 4-simdgroup
//! relaxed-f32 NN, TN, NT, NT-bias, and accumulate kernels).

mod common;

use std::sync::Arc;

use common::{random_f32, tensor_f32, with_gpu};
use tessl::bert::bias_add;
use tessl::gemm::{gemm_nt_f32, gemm_nt_f32_bias, gemm_nt_f32_relaxed_bias, GemmBackend, GemmOperands};
use tessl::tensor::Tensor;
use tessl::GpuRuntime;

fn read(rt: &Arc<GpuRuntime>, t: &Tensor) -> Vec<f32> {
    rt.synchronize().expect("synchronize");
    t.buffer.read_f32()[..t.numel()].to_vec()
}

fn assert_bit_identical(tag: &str, n: usize, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{tag}: lengths");
    let bad: Vec<usize> = (0..got.len())
        .filter(|&i| got[i].to_bits() != want[i].to_bits())
        .collect();
    if let Some(&i) = bad.first() {
        panic!(
            "{tag}: {} of {} elements differ; first at [{}, {}]: fused {} ({:#010x}) vs unfused {} ({:#010x})",
            bad.len(),
            got.len(),
            i / n,
            i % n,
            got[i],
            got[i].to_bits(),
            want[i],
            want[i].to_bits()
        );
    }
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
fn gemm_nt_f32_bias_is_bit_identical_to_unfused() {
    with_gpu(|rt| {
        if !rt.has_tensorops() {
            return;
        }
        rt.set_relaxed_precision(false);
        for &(m, n, k) in &[
            (1, 1, 1),
            (31, 33, 17),
            (64, 64, 64),
            (128, 64, 64),
            (130, 70, 40),
            (256, 256, 128),
        ] {
            let mut a_h = random_f32(m * k, 0x101 ^ (m * 31 + k) as u64);
            let b_h = random_f32(n * k, 0x202 ^ (n * 17 + k) as u64);
            let bias_h: Vec<f32> = random_f32(n, 0x303 ^ n as u64).iter().map(|x| x * 10.0 + 1.5).collect();
            a_h[..k].fill(0.0);

            let a = tensor_f32(rt, &[m, k], &a_h);
            let b = tensor_f32(rt, &[n, k], &b_h);
            let bias = tensor_f32(rt, &[n], &bias_h);

            let unfused_out = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
            gemm_nt_f32(&a, &b, &unfused_out, GemmBackend::TensorOps).expect("gemm_nt_f32");
            bias_add(rt, &unfused_out.buffer, &bias.buffer, m as u32, n as u32).expect("bias_add");
            let want = read(rt, &unfused_out);

            let fused_out = tensor_f32(rt, &[m, n], &vec![f32::from_bits(0x7fa5_a5a5); m * n]);
            gemm_nt_f32_bias(&a, &b, &fused_out, &bias).expect("gemm_nt_f32_bias");
            let got = read(rt, &fused_out);

            assert_bit_identical(&format!("exact nt bias ({m},{n},{k})"), n, &got, &want);
        }
    });
}

#[test]
fn relaxed_f32_operands_dispatch_per_call_without_toggling_global_flag() {
    with_gpu(|rt| {
        if !rt.has_tensorops() {
            return;
        }
        rt.set_relaxed_precision(false);
        assert!(!rt.f32_gemm_runs_relaxed());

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

            assert!(!rt.f32_gemm_runs_relaxed(), "global relaxed_precision must stay off");
        }
    });
}
