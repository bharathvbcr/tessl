//! The `SharedBuf` fence holds on every route to the buffer, not only the ones
//! that go through `SharedAlloc`.
//!
//! `SharedBuf::to_gpu_buffer` hands out a plain `GpuBuffer` over the same
//! pooled allocation. Mapping it on the host (`try_contents_*`) or binding it
//! (`bind_gpu_buf`) must see the host leases and the GPU stamps of the
//! `SharedBuf`, so a `&[u8]` from `SharedBuf::read` cannot be aliased by a
//! `&mut [T]` or a GPU write.
//!
//! Every assertion here is a deterministic refusal or a stamp check, never a
//! race.

mod common;

use common::with_gpu;
use tessl::decode_icb::{begin_decode_icb_capture, end_decode_icb_capture};
use tessl::dispatch::{dispatch_1d, set_gpu_buf, set_u32};
use tessl::shared_buf::{HostAccessError, SharedAlloc};
use tessl::tensor::GpuBuffer;
use tessl::GpuRuntime;

const WORDS: usize = 64;

/// `dst = src` over `WORDS` words, both bound through the public owned-buffer
/// binders, which carry no role.
fn copy_words(rt: &GpuRuntime, src: &GpuBuffer, dst: &GpuBuffer) -> Result<(), String> {
    let p = rt.pipeline("copy_u32")?;
    dispatch_1d(rt, &p, WORDS, |bnd| {
        set_gpu_buf(bnd, src, 0);
        set_gpu_buf(bnd, dst, 1);
        set_u32(bnd, WORDS as u32, 2);
    })
}

#[test]
fn a_host_read_lease_refuses_a_host_map_of_the_derived_buffer() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().expect("a pooled allocation");

        let lease = shared.read().unwrap();
        let err = gpu
            .try_contents_f32()
            .err()
            .expect("a `&mut [f32]` must not alias a live `HostRead`");
        assert!(err.contains("host lease"), "{err}");
        assert!(
            gpu.try_write_u32(&[0; WORDS]).is_err(),
            "the writers go through the same map"
        );
        drop(lease);

        let write = shared.write().unwrap();
        assert!(gpu.try_contents_f32().is_err(), "nor a live `HostWrite`");
        drop(write);

        drop(gpu.try_contents_f32().expect("no lease is live"));
    });
}

#[test]
fn a_live_map_of_the_derived_buffer_refuses_the_shared_buf_leases() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();

        let mapping = gpu.try_contents_f32().unwrap();
        assert!(
            matches!(shared.read(), Err(HostAccessError::Busy(_))),
            "a `&mut [f32]` is out: a `HostRead` would alias it"
        );
        assert!(matches!(shared.write(), Err(HostAccessError::Busy(_))));
        drop(mapping);

        drop(shared.read().expect("the mapping released its lease"));
        drop(shared.write().expect("and its exclusivity"));
    });
}

#[test]
fn a_bind_of_the_derived_buffer_is_refused_under_a_live_host_lease() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let other = rt.alloc_buffer(WORDS * 4).unwrap();

        let lease = shared.read().unwrap();
        let err = copy_words(rt, &other, &gpu).expect_err("a GPU write under a live `HostRead`");
        assert!(err.contains("bind was refused"), "{err}");
        drop(lease);
    });
}

#[test]
fn an_owned_bind_is_a_write_even_when_the_kernel_only_reads() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let other = rt.alloc_buffer(WORDS * 4).unwrap();

        // `bind_gpu_buf` carries no role, so it is treated as a write and a
        // live reader refuses it, whichever way the kernel uses the buffer.
        let lease = shared.read().unwrap();
        let err = copy_words(rt, &gpu, &other).expect_err("an owned bind is a write");
        assert!(err.contains("bind was refused"), "{err}");
        drop(lease);
    });
}

#[test]
fn a_bind_of_the_derived_buffer_stamps_it_so_host_leases_wait() {
    with_gpu(|rt| {
        rt.set_async_encode(true).unwrap();
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let src = rt.alloc_buffer(WORDS * 4).unwrap();
        assert_eq!((shared.last_use(), shared.last_write()), (0, 0));

        // A GPU write queued on the adopted buffer, not committed.
        copy_words(rt, &src, &gpu).unwrap();
        assert!(shared.last_write() > 0, "the owned bind stamped the shared fence");
        assert_eq!(shared.last_use(), shared.last_write());

        let submitted = rt.last_signaled_value();
        assert!(
            shared.last_write() > submitted,
            "the writer is in an open command buffer"
        );
        for refused in [shared.write().err(), shared.read().err()] {
            let e = refused.expect("a host lease must not run ahead of the queued GPU write");
            assert!(e.is_not_submitted() || matches!(e, HostAccessError::Busy(_)), "{e:?}");
        }
        use ojas_core::DeviceBuffer;
        assert!(shared.read_bytes(0, 16).is_err(), "to_host waits or refuses until sync");

        rt.synchronize().unwrap();
        drop(shared.write().expect("after the sync the lease is granted"));
        assert_eq!(shared.read_bytes(0, 16).unwrap().len(), 16);
    });
}

#[test]
fn a_fenced_buffer_is_refused_during_an_icb_capture_but_a_plain_one_is_not() {
    with_gpu(|rt| {
        let alloc = SharedAlloc::new(rt, WORDS * 4).unwrap();
        let shared = alloc.shared_buf();
        let gpu = shared.to_gpu_buffer().unwrap();
        let other = rt.alloc_buffer(WORDS * 4).unwrap();

        begin_decode_icb_capture();
        let result = copy_words(rt, &other, &gpu);
        end_decode_icb_capture();
        let err = result.expect_err("a replayed tape would skip the stamp");
        assert!(err.contains("ICB capture"), "{err}");
        assert_eq!(shared.last_use(), 0, "a refused capture bind stamps nothing");
    });
    with_gpu(|rt| {
        let a = rt.alloc_buffer(WORDS * 4).unwrap();
        let b = rt.alloc_buffer(WORDS * 4).unwrap();
        begin_decode_icb_capture();
        let result = copy_words(rt, &a, &b);
        end_decode_icb_capture();
        result.expect("a buffer with no fence is still recorded on a tape");
    });
}
