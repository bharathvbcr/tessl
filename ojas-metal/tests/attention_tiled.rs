//! The split-K tiled general-attention kernel (`ojas_xattn_part_dD` and
//! `ojas_xattn_combine_dD`, head dim 16 and 32, non-causal) against the CPU
//! reference: cross-attention (`Tq != Tk`), every bias broadcast layout, key
//! lengths including 0, grouped heads, tile and split edges (a split count
//! that does not divide `Tk`, `Tq = 1`), the log-sum-exp the autograd tape
//! reads, and the contracts around it (a non-finite operand faults under the
//! name that was called, a budget that holds only the outputs refuses the
//! saving form and runs the inference form on the scalar kernel).
//!
//! Since ojas `05a0bf6f` (tessl `acef3d2`) the split-K kernel is the unified
//! TensorOps forward (`ojas_attn_fwd_d{width}` over key ranges, then
//! `ojas_attn_splitk_combine`), and every TensorOps call takes that family:
//! split-K below `FLASH_MIN_GROUPS` threadgroups when the key set spans more
//! than one tile and more than one split, the single pass ("flash")
//! otherwise, at any head dim to the limit, causal or not, with bias or key
//! lengths. The route is the shared model in `common` (`attn_route`), written
//! from the dispatcher's constants. Each call is observed through
//! `MetalBackend::kernel_dispatches`: the planned kernel, the unified
//! forward, the combine, the scalar kernel and the bf16 entry each run as
//! often as the model's route says, and the causal form of the same call
//! (its own route) as often as its route says. `attention_forward_saving`
//! never routes to tessl's `encoder_attn`. The flash route is
//! `attention_flash.rs`.

#![cfg(target_os = "macos")]

mod common;

use std::time::Instant;

use common::*;
use ojas_core::{AttentionOpts, BackendCore, BackendModule, Budget, OjasError, Tensor};
use ojas_metal::MetalBackend;

fn tol(tk: usize) -> f32 {
    4e-5 * (tk as f32).sqrt().max(1.0)
}

#[derive(Clone, Debug)]
struct Case {
    b: usize,
    h: usize,
    hkv: usize,
    tq: usize,
    tk: usize,
    d: usize,
    bias: Option<[usize; 3]>,
    lens: Option<Vec<u32>>,
    /// A query row whose bias is `MASKED` on every key, in every bias plane.
    masked_row: Option<usize>,
}

/// A finite bias that buries a score: the row it covers is not "sees no key"
/// (that is a key length of 0), it is a softmax over scores that all round to
/// the same value.
const MASKED: f32 = -1e30;

impl Case {
    fn new(b: usize, h: usize, hkv: usize, tq: usize, tk: usize, d: usize) -> Self {
        Case {
            b,
            h,
            hkv,
            tq,
            tk,
            d,
            bias: None,
            lens: None,
            masked_row: None,
        }
    }
    fn masked_row(mut self, row: usize) -> Self {
        self.masked_row = Some(row);
        self
    }
    fn bias(mut self, s: [usize; 3]) -> Self {
        self.bias = Some(s);
        self
    }
    fn lens(mut self, l: &[u32]) -> Self {
        self.lens = Some(l.to_vec());
        self
    }
}

struct Operands {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    bias: Option<Tensor>,
    lens: Option<Tensor>,
}

impl Operands {
    fn host(c: &Case, seed: u64) -> Self {
        Operands {
            q: rand(&[c.b, c.h, c.tq, c.d], seed, 1.0),
            k: rand(&[c.b, c.hkv, c.tk, c.d], seed + 1, 1.0),
            v: rand(&[c.b, c.hkv, c.tk, c.d], seed + 2, 1.0),
            bias: c.bias.map(|[b, h, t]| {
                let shape = [b, h, t, c.tk];
                let mut data = values(shape.iter().product(), seed + 3, 2.0);
                if let Some(row) = c.masked_row {
                    for plane in 0..b * h {
                        let at = (plane * t + row) * c.tk;
                        data[at..at + c.tk].fill(MASKED);
                    }
                }
                host(&data, &shape)
            }),
            lens: c.lens.as_ref().map(|l| host_u32(l, &[l.len()])),
        }
    }
    fn up(&self, m: &MetalBackend) -> Operands {
        Operands {
            q: up(m, &self.q),
            k: up(m, &self.k),
            v: up(m, &self.v),
            bias: self.bias.as_ref().map(|t| up(m, t)),
            lens: self.lens.as_ref().map(|t| up(m, t)),
        }
    }
    fn opts(&self, causal: bool) -> AttentionOpts<'_> {
        AttentionOpts {
            causal,
            window: None,
            bias: self.bias.as_ref(),
            key_lens: self.lens.as_ref(),
            ..Default::default()
        }
    }
}

/// The shared route model's view of `c`, as `attention_forward_saving`
/// (`causal` or not) receives it.
fn call_of(c: &Case, causal: bool) -> AttnCall {
    AttnCall {
        bh: c.b * c.h,
        tq: c.tq,
        tk: c.tk,
        d: c.d,
        causal,
        window: false,
        lens: c.lens.is_some(),
        bias: c.bias.is_some(),
        saving: true,
    }
}

/// The attention forward kernels one `attention_forward_saving` call
/// dispatched, and its total dispatches.
fn observed_of(m: &MetalBackend, o: &Operands, d: usize, causal: bool) -> (AttnKernels, u64) {
    ok("sync", m.sync());
    let before = (AttnKernels::read(m, d), m.dispatches());
    let out = ok("saving", m.attention_forward_saving(&o.q, &o.k, &o.v, o.opts(causal)));
    ok("sync", m.sync());
    drop(out);
    (AttnKernels::read(m, d).since(before.0), m.dispatches() - before.1)
}

/// The kernel agrees with the CPU on the output and the log-sum-exp, was
/// planned and ran as the route model says (and so did the causal form of
/// the same call), and repeats bit for bit.
fn check(m: &MetalBackend, c: &Case, seed: u64) {
    let cpu = cpu();
    let host = Operands::host(c, seed);
    let route = attn_route(m, &call_of(c, false));
    let causal_route = attn_route(m, &call_of(c, true));
    {
        let probe = host.up(m);
        assert_eq!(
            ok(
                "planned",
                m.attention_saving_kernel(&probe.q, &probe.k, &probe.v, probe.opts(false))
            ),
            route.planned(),
            "{c:?}: planned kernel"
        );
    }
    let dev = host.up(m);
    let tag = format!("{c:?}");
    let (want, want_lse) = ok(
        &tag,
        cpu.attention_forward_saving(&host.q, &host.k, &host.v, host.opts(false)),
    );
    let (got, got_lse) = ok(
        &tag,
        m.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    ok("sync", m.sync());
    same_tensor(&format!("{tag} output"), &got, &want, tol(c.tk), 1e-4);
    same_tensor(&format!("{tag} lse"), &got_lse, &want_lse, tol(c.tk), 1e-4);
    let (again, again_lse) = ok(
        &tag,
        m.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    ok("sync", m.sync());
    assert_eq!(down(&again), down(&got), "{tag}: not repeatable");
    assert_eq!(down(&again_lse), down(&got_lse), "{tag}: lse not repeatable");
    // Fresh uploads for each call, so no operand scan is skipped in one.
    let (kernels, total) = observed_of(m, &host.up(m), c.d, false);
    let (causal_kernels, causal_total) = observed_of(m, &host.up(m), c.d, true);
    assert_eq!(
        kernels,
        AttnKernels::of(route),
        "{tag}: kernels of the non-causal call ({route:?})"
    );
    assert_eq!(
        causal_kernels,
        AttnKernels::of(causal_route),
        "{tag}: kernels of the causal call ({causal_route:?})"
    );
    assert_eq!(
        total + AttnKernels::dispatches(causal_route),
        causal_total + AttnKernels::dispatches(route),
        "{tag}: split-K is two dispatches, the single pass and the scalar kernel one"
    );
}

#[test]
fn cross_attention_matches_cpu_at_head_dim_32_and_16() {
    let m = metal();
    for (i, c) in [
        Case::new(2, 3, 3, 17, 40, 32),
        Case::new(1, 2, 2, 9, 33, 16),
        Case::new(2, 4, 2, 9, 33, 32),
        Case::new(2, 4, 2, 9, 33, 16),
        Case::new(1, 2, 2, 100, 100, 32),
    ]
    .iter()
    .enumerate()
    {
        check(&m, c, 10 + 5 * i as u64);
    }
}

/// `Tq > Tk` is allowed for the non-causal form.
#[test]
fn a_query_longer_than_the_key_set_matches_cpu() {
    let (m, c) = (metal(), cpu());
    let case = Case::new(1, 2, 2, 50, 7, 32);
    let host = Operands::host(&case, 9);
    let dev = host.up(&m);
    let (want, want_lse) = ok(
        "cpu",
        c.attention_forward_saving(&host.q, &host.k, &host.v, host.opts(false)),
    );
    let (got, got_lse) = ok(
        "metal",
        m.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    ok("sync", m.sync());
    same_tensor("output", &got, &want, tol(7), 1e-4);
    same_tensor("lse", &got_lse, &want_lse, tol(7), 1e-4);
}

#[test]
fn the_detector_bias_case_matches_cpu() {
    let m = metal();
    // [1, 8, 201, 32] over [1, 8, 5184, 32] with a [1, 8, 201, 5184] bias.
    check(&m, &Case::new(1, 8, 8, 201, 5184, 32).bias([1, 8, 201]), 1);
}

#[test]
fn a_short_query_over_a_long_key_set_matches_cpu() {
    let m = metal();
    // The mask decoder's shape: 16 tokens over 4096 image keys, head dim 16.
    check(&m, &Case::new(1, 8, 8, 16, 4096, 16), 2);
    check(&m, &Case::new(1, 8, 8, 4096, 16, 16).bias([1, 8, 4096]), 3);
    // Tq = 1.
    check(&m, &Case::new(1, 2, 2, 1, 700, 32), 4);
    check(&m, &Case::new(2, 2, 2, 1, 1, 32), 5);
}

#[test]
fn tile_and_split_edges_match_cpu() {
    let m = metal();
    // Tq around the 128-row threadgroup, Tk around the 64-key tile, and
    // key counts that no split count divides.
    for (i, (tq, tk)) in [
        (127usize, 63usize),
        (128, 64),
        (129, 65),
        (130, 1000),
        (3, 1),
        (4, 20000),
        (5, 129),
    ]
    .into_iter()
    .enumerate()
    {
        for d in [16usize, 32] {
            check(&m, &Case::new(1, 2, 2, tq, tk, d), 100 + 7 * i as u64 + d as u64);
        }
    }
}

#[test]
fn every_bias_broadcast_layout_matches_cpu() {
    let m = metal();
    let (b, h, tq, tk) = (3usize, 4usize, 50usize, 200usize);
    for (i, layout) in [
        [1usize, 1, 1],
        [b, 1, 1],
        [1, h, 1],
        [1, 1, tq],
        [b, h, 1],
        [1, h, tq],
        [b, 1, tq],
        [b, h, tq],
    ]
    .into_iter()
    .enumerate()
    {
        check(&m, &Case::new(b, h, h, tq, tk, 32).bias(layout), 200 + 3 * i as u64);
    }
}

#[test]
fn key_lengths_including_zero_match_cpu() {
    let m = metal();
    check(&m, &Case::new(3, 2, 2, 20, 300, 32).lens(&[300, 5, 0]), 30);
    check(&m, &Case::new(3, 2, 2, 20, 300, 16).lens(&[1, 64, 65]), 31);
    check(&m, &Case::new(2, 4, 2, 9, 130, 32).lens(&[130, 70]).bias([2, 1, 9]), 32);
    // A batch whose length is 0 writes zeros and an lse of 0, as the CPU does.
    let c = Case::new(2, 2, 2, 6, 100, 32).lens(&[0, 100]);
    let host = Operands::host(&c, 33);
    let dev = host.up(&m);
    let (out, lse) = ok(
        "saving",
        m.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    ok("sync", m.sync());
    let (out, lse) = (down(&out), down(&lse));
    let per_batch = 2 * 6 * 32;
    assert!(out[..per_batch].iter().all(|&x| x == 0.0), "zeros");
    assert!(lse[..2 * 6].iter().all(|&x| x == 0.0), "lse 0");
}

/// A key length past `Tk` reads every key, as the CPU and the D64 scalar test
/// (`attention_general.rs`, `key_lengths_match_cpu_including_empty_and_oversized`)
/// do: the kernel clamps it with `min(Tk, len)`. One key tile and several
/// splits, so the clamp is held at the split bounds too.
#[test]
fn a_key_length_beyond_tk_reads_every_key_as_the_cpu_does() {
    let m = metal();
    for (i, d) in [32usize, 16].into_iter().enumerate() {
        check(&m, &Case::new(2, 2, 2, 6, 40, d).lens(&[99, 7]), 70 + 2 * i as u64);
        check(&m, &Case::new(2, 2, 2, 6, 300, d).lens(&[999, 65]), 71 + 2 * i as u64);
    }
}

/// A query row biased by -1e30 on every key, the other rows normal: the
/// scores of that row all round to one value, so it averages `V` and its
/// log-sum-exp is about -1e30, as on the CPU.
#[test]
fn a_query_row_biased_to_minus_1e30_on_every_key_matches_cpu() {
    let m = metal();
    for (i, d) in [32usize, 16].into_iter().enumerate() {
        check(
            &m,
            &Case::new(2, 3, 3, 5, 200, d).bias([2, 3, 5]).masked_row(2),
            90 + i as u64,
        );
    }
}

#[test]
fn a_non_finite_operand_faults_under_the_name_that_was_called() {
    let m = metal();
    let c = Case::new(1, 2, 2, 5, 130, 32).bias([1, 2, 5]);
    for which in ["q", "k", "v", "bias"] {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut ops = Operands::host(&c, 40);
            let target = match which {
                "q" => &mut ops.q,
                "k" => &mut ops.k,
                "v" => &mut ops.v,
                _ => ops.bias.as_mut().expect("bias"),
            };
            let mut data = ok("host", target.to_f32_vec());
            data[7] = bad;
            *target = host(&data, target.shape());
            let dev = ops.up(&m);
            let r = m.attention_forward(&dev.q, &dev.k, &dev.v, dev.opts(false));
            deferred(&m, &format!("{bad} in {which}"), r, "attention_forward");
            let r = m.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false));
            deferred(&m, &format!("{bad} in {which} (saving)"), r, "attention_forward_saving");
        }
    }
}

/// The case the budget tests run: split-K at every floor (a bias, 2 planes of
/// 40 query rows is 4 threadgroups, under the 56 a biased call needs for flash).
fn pressure_case() -> Case {
    Case::new(1, 2, 2, 40, 3000, 32).bias([1, 2, 40])
}

/// f32 values of the operands the backend holds before the call: Q, K, V and
/// the bias.
fn operand_words(c: &Case) -> usize {
    let planes = c.b * c.h;
    planes * c.tq * c.d + 2 * planes * c.tk * c.d + c.h * c.tq * c.tk
}

/// f32 values of the call's outputs: the attention output and the lse.
fn output_words(c: &Case) -> usize {
    let planes = c.b * c.h;
    planes * c.tq * c.d + planes * c.tq
}

/// f32 values of the split-K partials, `splits * B * H * Tq * (D + 2)`, with
/// `splits` from `xattn_splits` (query tile 128 rows, 384 target threadgroups,
/// at most 64 splits, key tile 64): this mirrors that planner, and the exact
/// budget below fails if the two drift (one value short must refuse).
fn partial_words(c: &Case) -> usize {
    let planes = (c.b * c.h) as u64;
    let groups = c.tq.div_ceil(128) as u64 * planes;
    let wanted = 384u64.div_ceil(groups).max(1);
    let by_keys = c.tk.div_ceil(64);
    let splits = (wanted.min(64) as usize).min(by_keys);
    let per_split = c.tk.div_ceil(splits).div_ceil(64) * 64;
    let splits = c.tk.div_ceil(per_split);
    splits * c.b * c.h * c.tq * (c.d + 2)
}

fn backend_with_room(words: usize) -> MetalBackend {
    MetalBackend::new(Budget::new((words * 4) as u64)).unwrap_or_else(|e| panic!("Metal device unavailable: {e:?}"))
}

/// The saving form's bits do not depend on the budget: with room it is the
/// split-K kernel, bit for bit the forced split-K arm and repeatable, and a
/// budget with exactly the room the partials need gives the same bits.
#[test]
fn the_saving_form_gives_the_split_k_bits_with_or_without_spare_budget() {
    let c = pressure_case();
    let host = Operands::host(&c, 50);
    let roomy = metal();
    let dev = host.up(&roomy);
    assert_eq!(
        ok(
            "planned",
            roomy.attention_saving_kernel(&dev.q, &dev.k, &dev.v, dev.opts(false))
        ),
        "splitk"
    );
    let forced = ok(
        "splitk arm",
        roomy.attention_forward_saving_splitk(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    let first = ok(
        "roomy",
        roomy.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    let again = ok(
        "roomy again",
        roomy.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    ok("sync", roomy.sync());
    assert_eq!(down(&first.0), down(&forced.0), "output, dispatcher vs split-K arm");
    assert_eq!(down(&first.1), down(&forced.1), "lse, dispatcher vs split-K arm");
    assert_eq!(down(&first.0), down(&again.0), "output repeats");
    assert_eq!(down(&first.1), down(&again.1), "lse repeats");
    let (want, want_lse) = ok(
        "cpu",
        cpu().attention_forward_saving(&host.q, &host.k, &host.v, host.opts(false)),
    );
    same_tensor("output", &first.0, &want, tol(c.tk), 1e-4);
    same_tensor("lse", &first.1, &want_lse, tol(c.tk), 1e-4);

    // Operands, outputs and the partials, to the value.
    let exact = backend_with_room(operand_words(&c) + output_words(&c) + partial_words(&c));
    let dev = host.up(&exact);
    let baseline = ok("live", exact.budget().live_bytes());
    let scalar_before = exact.kernel_dispatches("ojas_attn_gen_fwd");
    let got = ok(
        "exact room",
        exact.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    ok("sync", exact.sync());
    assert_eq!(
        exact.kernel_dispatches("ojas_attn_gen_fwd"),
        scalar_before,
        "the scalar kernel did not run"
    );
    assert_eq!(down(&got.0), down(&first.0), "output at exact room");
    assert_eq!(down(&got.1), down(&first.1), "lse at exact room");
    drop(got);
    assert_eq!(ok("live", exact.budget().live_bytes()), baseline);

    // One value short of the partials: refused, so the formula above is tight.
    let short = backend_with_room(operand_words(&c) + output_words(&c) + partial_words(&c) - 1);
    let dev = host.up(&short);
    let r = short.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false));
    let err = r.err();
    assert!(
        matches!(err, Some(OjasError::CapacityExceeded { .. })),
        "one value short: {err:?}"
    );
}

/// A budget with room for the inputs, the output and the log-sum-exp but not
/// for the split partials refuses the saving form (it never narrows to the
/// scalar kernel, whose bits differ), leaving the live bytes where they were
/// and encoding nothing; the inference form on the same backend still runs the
/// scalar kernel and matches the CPU.
#[test]
fn a_budget_without_room_for_the_partials_refuses_the_saving_form() {
    let c = pressure_case();
    let host = Operands::host(&c, 50);
    // Inputs, output and lse, and 1 KiB over; the partials need
    // splits * planes * Tq * (D + 2) * 4 bytes, far more.
    let tight = MetalBackend::new(Budget::new(((operand_words(&c) + output_words(&c)) * 4 + 1024) as u64))
        .unwrap_or_else(|e| panic!("Metal device unavailable: {e:?}"));
    let dev = host.up(&tight);
    assert_eq!(
        ok(
            "planned",
            tight.attention_saving_kernel(&dev.q, &dev.k, &dev.v, dev.opts(false))
        ),
        "splitk"
    );

    // Both attention_forward and attention_forward_saving refuse with
    // CapacityExceeded when split-K partials do not fit, rather than switching
    // kernels under budget pressure.
    let baseline = ok("live", tight.budget().live_bytes());
    let dispatched = tight.dispatches();
    let r = tight.attention_forward(&dev.q, &dev.k, &dev.v, dev.opts(false));
    let err = r.err();
    assert!(
        matches!(err, Some(OjasError::CapacityExceeded { .. })),
        "inference form under a tight budget: {err:?}"
    );
    ok("sync", tight.sync());
    assert_eq!(ok("live", tight.budget().live_bytes()), baseline);
    assert_eq!(
        tight.dispatches(),
        dispatched,
        "inference form enqueued nothing on CapacityExceeded"
    );

    let r = tight.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(false));
    let err = r.err();
    assert!(
        matches!(err, Some(OjasError::CapacityExceeded { .. })),
        "saving form under a tight budget: {err:?}"
    );
    ok("sync", tight.sync());
    assert_eq!(ok("live", tight.budget().live_bytes()), baseline);
    assert_eq!(tight.dispatches(), dispatched, "nothing was enqueued");
    let r = tight.attention_forward_saving_splitk(&dev.q, &dev.k, &dev.v, dev.opts(false));
    let err = r.err();
    assert!(
        matches!(err, Some(OjasError::CapacityExceeded { .. })),
        "split-K arm under a tight budget: {err:?}"
    );
    ok("sync", tight.sync());
    assert_eq!(ok("live", tight.budget().live_bytes()), baseline);
    assert_eq!(tight.dispatches(), dispatched, "the split-K arm enqueued nothing");

    // The scalar arm plans no partials: it still runs under this budget.
    let (got, got_lse) = ok(
        "scalar arm",
        tight.attention_forward_saving_scalar(&dev.q, &dev.k, &dev.v, dev.opts(false)),
    );
    ok("sync", tight.sync());
    let (want, want_lse) = ok(
        "cpu",
        cpu().attention_forward_saving(&host.q, &host.k, &host.v, host.opts(false)),
    );
    same_tensor("scalar arm output", &got, &want, tol(c.tk), 1e-4);
    same_tensor("scalar arm lse", &got_lse, &want_lse, tol(c.tk), 1e-4);
    drop((got, got_lse));
    assert_eq!(ok("live", tight.budget().live_bytes()), baseline);
}

/// Causal calls run on the tiled family too (ojas `05a0bf6f`), at the bucket
/// head dims 16, 32 and 64 and at 24, which pads onto the 32 entry: each
/// matches the CPU, dispatches `ojas_attn_fwd_d{width}` (and the combine where
/// the route model splits it) and never the scalar kernel. A non-causal head
/// dim 64 call with `Tq != Tk` takes the same family.
#[test]
fn causal_and_other_head_dims_run_on_the_tiled_family() {
    let m = metal();
    let cpu = cpu();
    for (i, (tq, tk, d)) in [
        (40usize, 40usize, 16usize),
        (40, 40, 32),
        (40, 40, 64),
        (40, 40, 24),
        (40, 300, 32),
    ]
    .into_iter()
    .enumerate()
    {
        let c = Case::new(1, 2, 2, tq, tk, d);
        let route = attn_route(&m, &call_of(&c, true));
        if m.has_tensorops() {
            assert_ne!(route, AttnRoute::Scalar, "{c:?}: causal is on the tiled family");
        }
        let host = Operands::host(&c, 60 + i as u64);
        let (want, want_lse) = ok(
            "cpu",
            cpu.attention_forward_saving(&host.q, &host.k, &host.v, host.opts(true)),
        );
        let dev = host.up(&m);
        let (got, got_lse) = ok(
            "metal",
            m.attention_forward_saving(&dev.q, &dev.k, &dev.v, dev.opts(true)),
        );
        ok("sync", m.sync());
        let tag = format!("causal {c:?}");
        same_tensor(&format!("{tag} output"), &got, &want, tol(c.tk), 1e-4);
        same_tensor(&format!("{tag} lse"), &got_lse, &want_lse, tol(c.tk), 1e-4);
        let (kernels, _) = observed_of(&m, &host.up(&m), d, true);
        assert_eq!(kernels, AttnKernels::of(route), "{tag}: kernels ({route:?})");
    }
    let other = Case::new(1, 2, 2, 40, 90, 64);
    let route = attn_route(&m, &call_of(&other, false));
    let (kernels, _) = observed_of(&m, &Operands::host(&other, 61).up(&m), 64, false);
    assert_eq!(kernels, AttnKernels::of(route), "head dim 64 with Tq != Tk: {route:?}");
}

/// The detector's bias case and the memory encoder's cross-attention, the
/// split-K tiled kernel (`attention_forward_saving_splitk`; the memory rows'
/// dispatcher call is the flash kernel at these 1296 threadgroups, timed by
/// `attention_flash_bench`) against the pad route (`attention_forward`, which
/// routes at these shapes): minimum of 5 after 2 warm-up calls. Run with
/// `--ignored --nocapture`.
#[test]
#[ignore = "timing, not a correctness check"]
fn tiled_kernel_wall_clock() {
    let m = metal();
    let time = |f: &dyn Fn()| {
        let mut best = f64::MAX;
        for i in 0..7 {
            ok("sync", m.sync());
            let start = Instant::now();
            f();
            ok("sync", m.sync());
            if i >= 2 {
                best = best.min(start.elapsed().as_secs_f64() * 1e3);
            }
        }
        best
    };
    // Detector: [1,8,201,32] x [1,8,5184,32] with a bias.
    let det = Operands::host(&Case::new(1, 8, 8, 201, 5184, 32).bias([1, 8, 201]), 1).up(&m);
    let t = time(&|| {
        drop(ok(
            "det",
            m.attention_forward_saving(&det.q, &det.k, &det.v, det.opts(false)),
        ));
    });
    eprintln!("TILED detector bias [1,8,201,32]x[1,8,5184,32]: {t:.2} ms");
    // Mask decoder row (d): [1,8,16,16] x [1,8,4096,16].
    let dec = Operands::host(&Case::new(1, 8, 8, 16, 4096, 16), 2).up(&m);
    let t = time(&|| {
        drop(ok(
            "dec",
            m.attention_forward_saving(&dec.q, &dec.k, &dec.v, dec.opts(false)),
        ));
    });
    eprintln!("TILED decoder [1,8,16,16]x[1,8,4096,16]: {t:.2} ms");
    // Memory cross-attention: q [1,8,5184,32] over m keys.
    for tk in [5200usize, 10400, 15616, 36544] {
        let mem = Operands::host(&Case::new(1, 8, 8, 5184, tk, 32), 3).up(&m);
        let tiled = time(&|| {
            drop(ok(
                "tiled",
                m.attention_forward_saving_splitk(&mem.q, &mem.k, &mem.v, mem.opts(false)),
            ));
        });
        let padded = time(&|| {
            drop(ok(
                "padded",
                m.attention_forward(&mem.q, &mem.k, &mem.v, mem.opts(false)),
            ));
        });
        // `attention_forward` takes the pad route up to Tk = 2.25 Tq (11664
        // keys here); beyond it, at head dim 32 with these 1296 threadgroups,
        // it runs the flash kernel, which is what that column times.
        let ran = if tk as f64 <= 2.25 * 5184.0 {
            "pad route"
        } else {
            "flash kernel (beyond the pad ratio)"
        };
        eprintln!("TILED memory m={tk}: split-K {tiled:.1} ms, attention_forward {padded:.1} ms ({ran})");
    }
}
