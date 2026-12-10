//! `gemm_nt_f32_bias`: exact-f32 NT GEMM whose cooperative register epilogue
//! adds an f32 per-column bias (`matmul2d_tensorops_nt_f32_exact_bias`), held
//! bit-for-bit against `gemm_nt_f32` followed by `bert::bias_add`.

mod common;

use std::sync::Arc;

use common::{random_f32, tensor_bf16, tensor_f32, with_gpu};
use tessl::bert::bias_add;
use tessl::gemm::{gemm_nt_f32, gemm_nt_f32_bias, GemmBackend};
use tessl::tensor::Tensor;
use tessl::GpuRuntime;

fn read(rt: &Arc<GpuRuntime>, t: &Tensor) -> Vec<f32> {
    rt.synchronize().expect("synchronize");
    t.buffer.read_f32()[..t.numel()].to_vec()
}

struct Case {
    a: Tensor,
    b: Tensor,
    bias: Tensor,
}

fn case(rt: &Arc<GpuRuntime>, (m, n, k): (usize, usize, usize)) -> Case {
    let mut a_h = random_f32(m * k, 0xa11 ^ (m * 31 + k) as u64);
    let b_h = random_f32(n * k, 0xb22 ^ (n * 17 + k) as u64);
    let mut bias_h: Vec<f32> = random_f32(n, 0xc33 ^ n as u64).iter().map(|x| x * 40.0 + 3.0).collect();
    // A row of zeros: C[0, j] = bias[j] bit-for-bit.
    a_h[..k].fill(0.0);
    if m > 2 {
        a_h[k] = f32::NAN;
        a_h[2 * k] = f32::INFINITY;
    }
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
    Case {
        a: tensor_f32(rt, &[m, k], &a_h),
        b: tensor_f32(rt, &[n, k], &b_h),
        bias: tensor_f32(rt, &[n], &bias_h),
    }
}

fn two_step(rt: &Arc<GpuRuntime>, c: &Case, (m, n): (usize, usize)) -> Vec<f32> {
    let out = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
    gemm_nt_f32(&c.a, &c.b, &out, GemmBackend::TensorOps).expect("gemm_nt_f32");
    bias_add(rt, &out.buffer, &c.bias.buffer, m as u32, n as u32).expect("bias_add");
    read(rt, &out)
}

fn fused(rt: &Arc<GpuRuntime>, c: &Case, (m, n): (usize, usize)) -> Vec<f32> {
    let out = tensor_f32(rt, &[m, n], &vec![f32::from_bits(0x7fa5_a5a5); m * n]);
    gemm_nt_f32_bias(&c.a, &c.b, &out, &c.bias).expect("gemm_nt_f32_bias");
    read(rt, &out)
}

fn check(shape: (usize, usize, usize)) {
    with_gpu(|rt| {
        let (m, n, k) = shape;
        let c = case(rt, shape);
        let want = two_step(rt, &c, (m, n));
        let got = fused(rt, &c, (m, n));
        assert_eq!(got.len(), want.len(), "{m}x{n}x{k}: lengths");
        for i in 0..got.len() {
            assert_eq!(
                got[i].to_bits(),
                want[i].to_bits(),
                "{m}x{n}x{k} at [{}, {}]: fused {} ({:#010x}) vs two-step {} ({:#010x})",
                i / n,
                i % n,
                got[i],
                got[i].to_bits(),
                want[i],
                want[i].to_bits()
            );
        }
    });
}

#[test]
fn interior_and_ragged_shapes_match_two_step_bit_for_bit() {
    for shape in [
        (128, 64, 64),
        (256, 128, 128),
        (201, 256, 256),
        (61, 100, 96),
        (130, 70, 40),
        (257, 129, 33),
        (5, 20, 16),
        (1, 1, 1),
    ] {
        check(shape);
    }
}

#[test]
fn refuses_invalid_bias_and_operands() {
    with_gpu(|rt| {
        let (m, n, k) = (64, 64, 64);
        let c = case(rt, (m, n, k));
        let out = rt.alloc_tensor_f32(&[m, n]).expect("alloc");
        let refused = |bias: &Tensor, out: &Tensor| gemm_nt_f32_bias(&c.a, &c.b, out, bias).expect_err("must refuse");
        let short = tensor_f32(rt, &[n - 1], &vec![0.0; n - 1]);
        assert!(refused(&short, &out).contains("exactly N = 64"), "short bias");
        let long = tensor_f32(rt, &[n + 1], &vec![0.0; n + 1]);
        assert!(refused(&long, &out).contains("exactly N = 64"), "long bias");
        let half = tensor_bf16(rt, &[n], &vec![0.0; n]);
        assert!(refused(&half, &out).contains("bias must be f32"), "bf16 bias");
        let aliased = out.view(&[n], 0);
        assert!(refused(&aliased, &out).contains("must not overlap"), "aliased bias");
        let wrong_c = rt.alloc_tensor_f32(&[m, n + 1]).expect("alloc");
        assert!(refused(&c.bias, &wrong_c).contains("GEMM"), "wrong C shape");
        let a_bf = tensor_bf16(rt, &[m, k], &vec![0.0; m * k]);
        assert!(
            gemm_nt_f32_bias(&a_bf, &c.b, &out, &c.bias).is_err(),
            "bf16 A must be refused"
        );
    });
}
