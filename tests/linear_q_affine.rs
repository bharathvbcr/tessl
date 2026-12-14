//! Fused MLX-affine Q4/Q8 `linear_q_forward_affine_at_offset` and
//! `linear_q_backward_input_affine_at_offset` GPU tests.

mod common;

use common::with_gpu;
use std::sync::Arc;
use tessl::dequant::{
    check_dequant_affine_fault_at_offset, linear_q_backward_input_affine_at_offset, linear_q_forward_affine_at_offset,
    validate_linear_q_backward_input_affine_at_offset, validate_linear_q_forward_affine_at_offset, AffineBits,
    DequantAffineBank, DequantAffineFault, LinearQInputDType, LINEAR_Q_AFFINE_GROUP_SIZE,
};
use tessl::nn::QuantShape;
use tessl::tensor::{bf16_bits_to_f32, f32_to_bf16_bits, GpuBuffer};
use tessl::GpuRuntime;

fn flush(x: f32) -> f32 {
    if x != 0.0 && x.abs() < f32::MIN_POSITIVE {
        0.0f32.copysign(x)
    } else {
        x
    }
}

fn dequant_host(
    bits: AffineBits,
    packed: &[u32],
    scales: &[u16],
    biases: &[u16],
    rows: usize,
    cols: usize,
) -> Vec<f32> {
    let groups = cols / LINEAR_Q_AFFINE_GROUP_SIZE as usize;
    let cpw = (32 / bits.bits()) as usize;
    let wpr = (cols * bits.bits() as usize) / 32;
    let mask = (1u32 << bits.bits()) - 1;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let g = c / LINEAR_Q_AFFINE_GROUP_SIZE as usize;
            let s = flush(bf16_bits_to_f32(scales[r * groups + g]));
            let b = flush(bf16_bits_to_f32(biases[r * groups + g]));
            let w = packed[r * wpr + c / cpw];
            let q = (w >> (bits.bits() * (c % cpw) as u32)) & mask;
            let val = flush(s.mul_add(q as f32, b));
            out[r * cols + c] = bf16_bits_to_f32(f32_to_bf16_bits(val));
        }
    }
    out
}

fn upload_u32(rt: &Arc<GpuRuntime>, data: &[u32]) -> GpuBuffer {
    let buf = rt.alloc_buffer(data.len().max(1) * 4).unwrap();
    buf.try_contents_u32().unwrap()[..data.len()].copy_from_slice(data);
    buf
}

fn upload_u16(rt: &Arc<GpuRuntime>, data: &[u16]) -> GpuBuffer {
    let buf = rt.alloc_buffer((data.len().max(1) * 2).next_multiple_of(4)).unwrap();
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
    buf.try_contents_u8().unwrap()[..bytes.len()].copy_from_slice(&bytes);
    buf
}

fn upload_f32(rt: &Arc<GpuRuntime>, data: &[f32]) -> GpuBuffer {
    let buf = rt.alloc_buffer(data.len().max(1) * 4).unwrap();
    buf.try_contents_f32().unwrap()[..data.len()].copy_from_slice(data);
    buf
}

#[test]
fn linear_q_forward_and_backward_input_match_host_reference_across_shapes_and_dtypes() {
    with_gpu(|rt| {
        let shapes = [(1u32, 1u32, 64u32), (5, 17, 64), (33, 35, 128)];
        let mut rng = 0x5EED_1234u32;
        // One LCG stream shared by the packed words and the f32 draws; free
        // functions over `&mut rng` so the two never hold the state at once.
        fn next_u(rng: &mut u32) -> u32 {
            *rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            *rng
        }
        fn next_f(rng: &mut u32) -> f32 {
            let rng = next_u(rng);
            (((rng >> 8) & 0xFFFF) as f32 / 32768.0) - 1.0
        }

        for bits in [AffineBits::Q4, AffineBits::Q8] {
            for &(m, n, k) in &shapes {
                let groups = (k / LINEAR_Q_AFFINE_GROUP_SIZE) as usize;
                let wpr = (k as usize * bits.bits() as usize) / 32;
                let packed_host: Vec<u32> = (0..n as usize * wpr).map(|_| next_u(&mut rng)).collect();
                let scales_host: Vec<u16> = (0..n as usize * groups)
                    .map(|_| f32_to_bf16_bits(0.05 * next_f(&mut rng)))
                    .collect();
                let biases_host: Vec<u16> = (0..n as usize * groups)
                    .map(|_| f32_to_bf16_bits(0.25 * next_f(&mut rng)))
                    .collect();
                let w_ref = dequant_host(bits, &packed_host, &scales_host, &biases_host, n as usize, k as usize);

                let packed = upload_u32(rt, &packed_host);
                let scales = upload_u16(rt, &scales_host);
                let biases = upload_u16(rt, &biases_host);
                let bank = DequantAffineBank {
                    packed: &packed,
                    scales: &scales,
                    biases: &biases,
                };
                let shape = QuantShape {
                    rows: n,
                    cols: k,
                    group_size: LINEAR_Q_AFFINE_GROUP_SIZE,
                };

                for dtype in [LinearQInputDType::F32, LinearQInputDType::Bf16] {
                    let x_raw: Vec<f32> = (0..(m * k) as usize).map(|_| next_f(&mut rng)).collect();
                    let x_bf: Vec<u16> = x_raw.iter().copied().map(f32_to_bf16_bits).collect();
                    let x_ref: Vec<f32> = match dtype {
                        LinearQInputDType::F32 => x_raw.clone(),
                        LinearQInputDType::Bf16 => x_bf.iter().copied().map(bf16_bits_to_f32).collect(),
                    };
                    let x_buf = match dtype {
                        LinearQInputDType::F32 => upload_f32(rt, &x_raw),
                        LinearQInputDType::Bf16 => upload_u16(rt, &x_bf),
                    };

                    // Sentinel-filled output buffer + guard words
                    let y_len = (m * n) as usize;
                    let y_buf = upload_f32(rt, &vec![f32::NAN; y_len + 8]);
                    let slab = rt.alloc_buffer(256).unwrap();
                    slab.try_zero().unwrap();

                    linear_q_forward_affine_at_offset(rt, bits, dtype, &x_buf, 0, bank, &y_buf, &slab, 36, m, shape)
                        .expect("linear_q_forward_affine_at_offset");
                    rt.synchronize().unwrap();
                    assert_eq!(check_dequant_affine_fault_at_offset(&slab, 36), Ok(()));
                    assert_eq!(check_dequant_affine_fault_at_offset(&slab, 4), Ok(()));

                    let y_got = y_buf.try_contents_f32().unwrap();
                    for row in 0..m as usize {
                        for col in 0..n as usize {
                            let mut acc = 0.0f64;
                            for p in 0..k as usize {
                                acc += f64::from(x_ref[row * k as usize + p]) * f64::from(w_ref[col * k as usize + p]);
                            }
                            let got = y_got[row * n as usize + col];
                            let want = acc as f32;
                            assert!(got.is_finite());
                            assert!(
                                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "fwd {bits:?} {dtype:?} ({m}x{n}x{k}) [{row},{col}]: {got} vs {want}"
                            );
                        }
                    }
                    assert!(y_got[y_len..y_len + 8].iter().all(|v| v.is_nan()));
                    // Release the host mapping before the uploads and slab reset below.
                    drop(y_got);

                    // Backward-input
                    let dy_raw: Vec<f32> = (0..(m * n) as usize).map(|_| next_f(&mut rng)).collect();
                    let dy_bf: Vec<u16> = dy_raw.iter().copied().map(f32_to_bf16_bits).collect();
                    let dy_ref: Vec<f32> = match dtype {
                        LinearQInputDType::F32 => dy_raw.clone(),
                        LinearQInputDType::Bf16 => dy_bf.iter().copied().map(bf16_bits_to_f32).collect(),
                    };
                    let dy_buf = match dtype {
                        LinearQInputDType::F32 => upload_f32(rt, &dy_raw),
                        LinearQInputDType::Bf16 => upload_u16(rt, &dy_bf),
                    };
                    let dx_len = (m * k) as usize;
                    let dx_buf = upload_f32(rt, &vec![f32::NAN; dx_len + 8]);
                    slab.try_zero().unwrap();

                    linear_q_backward_input_affine_at_offset(
                        rt, bits, dtype, &dy_buf, 0, bank, &dx_buf, &slab, 68, m, shape,
                    )
                    .expect("linear_q_backward_input_affine_at_offset");
                    rt.synchronize().unwrap();
                    assert_eq!(check_dequant_affine_fault_at_offset(&slab, 68), Ok(()));

                    let dx_got = dx_buf.try_contents_f32().unwrap();
                    for row in 0..m as usize {
                        for col in 0..k as usize {
                            let mut acc = 0.0f64;
                            for p in 0..n as usize {
                                acc += f64::from(dy_ref[row * n as usize + p]) * f64::from(w_ref[p * k as usize + col]);
                            }
                            let got = dx_got[row * k as usize + col];
                            let want = acc as f32;
                            assert!(got.is_finite());
                            assert!(
                                (got - want).abs() <= 1e-4 * want.abs().max(1.0),
                                "bwd {bits:?} {dtype:?} ({m}x{n}x{k}) [{row},{col}]: {got} vs {want}"
                            );
                        }
                    }
                    assert!(dx_got[dx_len..dx_len + 8].iter().all(|v| v.is_nan()));
                }
            }
        }
    });
}

#[test]
fn linear_q_reports_non_finite_scale_bias_and_input_at_slab_offset_and_validates_offsets() {
    with_gpu(|rt| {
        let (m, n, k) = (4u32, 7u32, 64u32);
        let shape = QuantShape {
            rows: n,
            cols: k,
            group_size: LINEAR_Q_AFFINE_GROUP_SIZE,
        };
        let packed = upload_u32(rt, &vec![u32::MAX; n as usize * 16]);
        let good_s = upload_u16(rt, &vec![0x3F80u16; n as usize]);
        let good_b = upload_u16(rt, &vec![0x0000u16; n as usize]);
        let bad_s = upload_u16(rt, &vec![0x7FC0u16; n as usize]);
        let bad_b = upload_u16(rt, &vec![0x7F80u16; n as usize]);
        let x = upload_f32(rt, &vec![0.5f32; (m * k) as usize]);
        let x_bf = upload_u16(rt, &vec![0x3F00u16; (m * k) as usize + 4]);
        let dy = upload_f32(rt, &vec![0.5f32; (m * n) as usize]);
        let y = upload_f32(rt, &vec![0.0f32; (m * n) as usize]);
        let dx = upload_f32(rt, &vec![0.0f32; (m * k) as usize]);
        let slab = rt.alloc_buffer(256).unwrap();

        let bad_bank = DequantAffineBank {
            packed: &packed,
            scales: &bad_s,
            biases: &good_b,
        };

        // Odd 2-byte BF16 input offset refused before encoding (Metal requires 4-byte alignment).
        assert!(validate_linear_q_forward_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::Bf16,
            &x_bf,
            2,
            bad_bank,
            &y,
            &slab,
            36,
            m,
            shape
        )
        .is_err());

        // Misaligned fault offset refused before encoding.
        assert!(validate_linear_q_forward_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::F32,
            &x,
            0,
            bad_bank,
            &y,
            &slab,
            2,
            m,
            shape
        )
        .is_err());
        assert!(validate_linear_q_backward_input_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::F32,
            &dy,
            0,
            bad_bank,
            &dx,
            &slab,
            256,
            m,
            shape
        )
        .is_err());

        slab.try_zero().unwrap();
        linear_q_forward_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::F32,
            &x,
            0,
            bad_bank,
            &y,
            &slab,
            36,
            m,
            shape,
        )
        .unwrap();
        rt.synchronize().unwrap();
        assert_eq!(check_dequant_affine_fault_at_offset(&slab, 4), Ok(()));
        assert_eq!(
            check_dequant_affine_fault_at_offset(&slab, 36),
            Err(DequantAffineFault::Raised { word: 1 })
        );
        assert_eq!(check_dequant_affine_fault_at_offset(&slab, 68), Ok(()));

        // Non-finite bias in forward
        let bad_bias_bank = DequantAffineBank {
            packed: &packed,
            scales: &good_s,
            biases: &bad_b,
        };
        slab.try_zero().unwrap();
        linear_q_forward_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::F32,
            &x,
            0,
            bad_bias_bank,
            &y,
            &slab,
            36,
            m,
            shape,
        )
        .unwrap();
        rt.synchronize().unwrap();
        assert_eq!(
            check_dequant_affine_fault_at_offset(&slab, 36),
            Err(DequantAffineFault::Raised { word: 1 })
        );

        // Empty batch (m == 0) still validates finite scale+bias pairs that overflow BF16.
        let big_s = upload_u16(rt, &vec![0x7F7Fu16; n as usize]);
        let overflow_bank = DequantAffineBank {
            packed: &packed,
            scales: &big_s,
            biases: &good_b,
        };
        slab.try_zero().unwrap();
        linear_q_forward_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::F32,
            &x,
            0,
            overflow_bank,
            &y,
            &slab,
            36,
            0,
            shape,
        )
        .unwrap();
        rt.synchronize().unwrap();
        assert_eq!(
            check_dequant_affine_fault_at_offset(&slab, 36),
            Err(DequantAffineFault::Raised { word: 1 })
        );

        // Empty reduction (k == 0 in forward) zero-fills nonempty output.
        let y_zero = upload_f32(rt, &vec![f32::NAN; (m * n) as usize]);
        let k0_shape = QuantShape {
            rows: n,
            cols: 0,
            group_size: LINEAR_Q_AFFINE_GROUP_SIZE,
        };
        let good_bank = DequantAffineBank {
            packed: &packed,
            scales: &good_s,
            biases: &good_b,
        };
        slab.try_zero().unwrap();
        linear_q_forward_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::F32,
            &x,
            0,
            good_bank,
            &y_zero,
            &slab,
            36,
            m,
            k0_shape,
        )
        .unwrap();
        rt.synchronize().unwrap();
        assert_eq!(check_dequant_affine_fault_at_offset(&slab, 36), Ok(()));
        assert!(y_zero.try_contents_f32().unwrap()[..(m * n) as usize]
            .iter()
            .all(|&v| v == 0.0));

        // Non-finite grad_output in backward-input
        let mut bad_dy_vals = vec![0.5f32; (m * n) as usize];
        bad_dy_vals[0] = f32::INFINITY;
        let bad_dy = upload_f32(rt, &bad_dy_vals);
        slab.try_zero().unwrap();
        linear_q_backward_input_affine_at_offset(
            rt,
            AffineBits::Q8,
            LinearQInputDType::F32,
            &bad_dy,
            0,
            good_bank,
            &dx,
            &slab,
            68,
            m,
            shape,
        )
        .unwrap();
        rt.synchronize().unwrap();
        assert_eq!(
            check_dequant_affine_fault_at_offset(&slab, 68),
            Err(DequantAffineFault::Raised { word: 1 })
        );
    });
}
