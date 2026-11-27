//! Attack on lane F's launch checks (f3130b4): `conv2d_nchw`'s fixed threadgroup sizes against every
//! one of its eight pipelines, and the vision qkv-norm-rope SIMD width.
//!
//! `GpuRuntime::pipeline` resolves the primary library first and overlays may not redefine a name, so a
//! pipeline with a lower limit than the device's cannot be substituted from here: the refusal path of
//! `conv2d_nchw` itself cannot be driven, and these tests assert the other direction, that the check
//! does not refuse a launch that used to work.

mod common;

use common::with_gpu;
use objc2_metal::MTLComputePipelineState;
use tessl::conv::{conv2d_nchw, ConvPrecision};

#[test]
fn every_conv2d_pipeline_holds_its_fixed_threadgroup_size() {
    with_gpu(|rt| {
        let mut report = String::new();
        let mut bad = Vec::new();
        for (name, need) in [
            ("conv2d_weights_hwio_f32", 256usize),
            ("conv2d_weights_hwio_f16", 256),
            ("conv2d_pack_nhwc_f32", 256),
            ("conv2d_pack_nhwc_f16", 256),
            ("conv2d_tops_nchw_k3_o16_w32_f32", 128),
            ("conv2d_tops_nchw_k3_o16_w32_f16", 128),
            ("conv2d_tops_nchw_k3_o64_w32_f32", 128),
            ("conv2d_tops_nchw_k3_o64_w32_f16", 128),
        ] {
            let p = rt.pipeline(name).unwrap();
            let limit = p.maxTotalThreadsPerThreadgroup();
            report.push_str(&format!("{name}: limit {limit}, launches {need}\n"));
            if limit < need {
                bad.push(name);
            }
        }
        eprintln!("{report}");
        assert!(bad.is_empty(), "limit below the fixed size: {bad:?}\n{report}");
    });
}

#[test]
fn conv2d_nchw_still_runs_in_every_precision_and_channel_tile() {
    with_gpu(|rt| {
        for precision in [ConvPrecision::F32, ConvPrecision::F16] {
            for c_out in [16usize, 64, 128] {
                let x = rt.alloc_tensor_f32(&[1, 16, 8, 8]).unwrap();
                x.write_f32(&vec![0.5; 16 * 8 * 8]).unwrap();
                let w = rt.alloc_tensor_f32(&[c_out, 16, 3, 3]).unwrap();
                w.write_f32(&vec![0.25; c_out * 16 * 9]).unwrap();
                let y = rt.alloc_tensor_f32(&[1, c_out, 8, 8]).unwrap();
                y.write_f32(&vec![f32::NAN; c_out * 64]).unwrap();
                conv2d_nchw(&x, &w, None, &y, 1, precision)
                    .unwrap_or_else(|e| panic!("{precision:?} c_out {c_out}: {e}"));
                rt.synchronize().unwrap();
                let out = y.read_f32().unwrap();
                assert!(
                    out.iter().all(|v| v.is_finite()),
                    "{precision:?} c_out {c_out}: unwritten outputs"
                );
                // Interior pixel: 16 channels x 9 taps x 0.5 x 0.25.
                let mid = out[3 * 8 + 3];
                assert!((mid - 18.0).abs() < 0.05, "{precision:?} c_out {c_out}: {mid}");
            }
        }
    });
}

#[test]
fn the_vision_qkv_norm_rope_pipelines_are_32_lanes_wide_with_room_for_256_threads() {
    with_gpu(|rt| {
        for name in ["vision_qkv_norm_rope_f32", "vision_qkv_norm_rope_bf16"] {
            let p = rt.pipeline(name).unwrap();
            assert_eq!(p.threadExecutionWidth(), 32, "{name}");
            assert!(p.maxTotalThreadsPerThreadgroup() >= 256, "{name}");
        }
    });
}
