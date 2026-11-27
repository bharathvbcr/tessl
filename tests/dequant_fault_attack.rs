//! Attack on `dequant_affine`'s fault-buffer checks (lane F, f941c32): wrong length, another runtime,
//! aliasing, GPU-private storage on the free-standing reader, and a word other than word 0.

mod common;

use common::{with_gpu, with_two_gpus};
use objc2_metal::{MTLDevice, MTLResourceOptions};
use tessl::dequant::{
    check_dequant_affine_fault, dequant_affine_q8_bf16, validate_dequant_affine_bf16, AffineBits, DequantAffineBank,
    DequantAffineFault,
};
use tessl::nn::QuantShape;
use tessl::tensor::GpuBuffer;
use tessl::{DType, GpuRuntime, Tensor};

const SHAPE: QuantShape = QuantShape {
    rows: 1,
    cols: 64,
    group_size: 64,
};

struct Bufs {
    packed: GpuBuffer,
    scales: GpuBuffer,
    biases: GpuBuffer,
    out: GpuBuffer,
}

fn bufs(rt: &GpuRuntime) -> Bufs {
    Bufs {
        packed: rt.alloc_buffer(64).unwrap(),
        scales: rt.alloc_buffer(8).unwrap(),
        biases: rt.alloc_buffer(8).unwrap(),
        out: rt.alloc_buffer(128).unwrap(),
    }
}

fn bank(b: &Bufs) -> DequantAffineBank<'_> {
    DequantAffineBank {
        packed: &b.packed,
        scales: &b.scales,
        biases: &b.biases,
    }
}

fn private_tensor(rt: &std::sync::Arc<GpuRuntime>) -> Tensor {
    let raw = rt
        .device
        .newBufferWithLength_options(4, MTLResourceOptions::StorageModePrivate)
        .expect("private buffer");
    // SAFETY: a fresh buffer only this runtime touches.
    unsafe { Tensor::from_mtl_buffer(rt, raw, &[1], DType::F32, 0) }.expect("wrap private")
}

/// Both entries refuse `fault` with a message naming it, and the dispatching one encodes nothing.
fn refused(rt: &std::sync::Arc<GpuRuntime>, b: &Bufs, out: &GpuBuffer, fault: &GpuBuffer, shape: QuantShape) -> String {
    let v = validate_dequant_affine_bf16(rt, AffineBits::Q8, bank(b), out, fault, shape);
    let v = v.expect_err("validate must refuse");
    rt.take_dispatch_count();
    let d = dequant_affine_q8_bf16(rt, bank(b), out, fault, shape).expect_err("dispatch must refuse");
    assert_eq!(rt.take_dispatch_count(), 0, "a refused call encoded a dispatch: {d}");
    v
}

#[test]
fn a_fault_buffer_shorter_than_a_u32_is_refused() {
    with_gpu(|rt| {
        let b = bufs(rt);
        let fault = rt.alloc_buffer(2).unwrap();
        let e = refused(rt, &b, &b.out, &fault, SHAPE);
        assert!(e.contains("fault"), "{e}");
    });
}

#[test]
fn a_fault_buffer_from_another_runtime_is_refused() {
    with_two_gpus(|a, other| {
        let b = bufs(a);
        let fault = other.alloc_buffer(4).unwrap();
        let e = refused(a, &b, &b.out, &fault, SHAPE);
        assert!(e.contains("fault"), "{e}");
    });
}

#[test]
fn a_fault_buffer_that_is_the_output_is_refused() {
    with_gpu(|rt| {
        let b = bufs(rt);
        let e = refused(rt, &b, &b.out, &b.out, SHAPE);
        assert!(e.contains("overlap"), "{e}");
    });
}

#[test]
fn a_fault_buffer_that_is_a_scales_biases_or_packed_input_is_refused() {
    with_gpu(|rt| {
        let b = bufs(rt);
        for (what, fault) in [("scales", &b.scales), ("biases", &b.biases), ("packed", &b.packed)] {
            let e = refused(rt, &b, &b.out, fault, SHAPE);
            assert!(e.contains("overlap"), "fault = {what}: {e}");
        }
    });
}

#[test]
fn an_output_that_is_an_input_is_refused() {
    with_gpu(|rt| {
        let b = bufs(rt);
        let fault = rt.alloc_buffer(4).unwrap();
        for (what, out) in [("scales", &b.scales), ("biases", &b.biases), ("packed", &b.packed)] {
            let e = refused(rt, &b, out, &fault, SHAPE);
            assert!(e.contains("overlap") || e.contains("out"), "out = {what}: {e}");
        }
    });
}

/// The reader is public on its own. On a GPU-private buffer it must return `Unread`, not map it.
#[test]
fn the_fault_reader_returns_unread_for_a_private_buffer() {
    with_gpu(|rt| {
        let t = private_tensor(rt);
        match check_dequant_affine_fault(&t.buffer) {
            Err(DequantAffineFault::Unread { .. }) => {}
            other => panic!("a private fault buffer must be Unread, got {other:?}"),
        }
    });
}

/// A zero-row call is "a validated no-op": the validation includes the fault buffer's storage.
#[test]
fn a_private_fault_buffer_is_refused_even_when_there_are_zero_rows() {
    with_gpu(|rt| {
        let b = bufs(rt);
        let t = private_tensor(rt);
        let zero_rows = QuantShape { rows: 0, ..SHAPE };
        let e = refused(rt, &b, &b.out, &t.buffer, zero_rows);
        assert!(e.contains("fault") && e.contains("private"), "{e}");
    });
}

/// The kernel stores to word 0; a larger buffer's other words are neither written nor read.
#[test]
fn only_word_zero_of_a_larger_fault_buffer_is_the_fault_word() {
    with_gpu(|rt| {
        let b = bufs(rt);
        let fault = rt.alloc_buffer(16).unwrap();
        fault.write_u32(&[0, 0xdead_beef, 0, 0]);
        // Packed codes all 1; scale bf16 +1.0 (0x3f80), bias 0: finite output.
        b.packed.write_u32(&[0x0101_0101; 16]);
        b.scales.write_bf16_bits(&[0x3f80, 0, 0, 0]);
        b.biases.write_bf16_bits(&[0, 0, 0, 0]);
        dequant_affine_q8_bf16(rt, bank(&b), &b.out, &fault, SHAPE).unwrap();
        rt.synchronize().unwrap();
        check_dequant_affine_fault(&fault).expect("word 1 is not the fault word");
        assert_eq!(fault.read_u32()[1], 0xdead_beef, "the kernel wrote past word 0");

        // An infinite scale gives infinite outputs: the fault word is raised.
        b.scales.write_bf16_bits(&[0x7f80, 0, 0, 0]);
        dequant_affine_q8_bf16(rt, bank(&b), &b.out, &fault, SHAPE).unwrap();
        rt.synchronize().unwrap();
        match check_dequant_affine_fault(&fault) {
            Err(DequantAffineFault::Raised { word: 1 }) => {}
            other => panic!("an infinite scale must raise the fault word, got {other:?}"),
        }
        assert_eq!(fault.read_u32()[1], 0xdead_beef, "the kernel wrote past word 0");
    });
}
