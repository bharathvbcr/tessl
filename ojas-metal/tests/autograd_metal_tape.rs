//! G6 (`Tape::backward_seeded`) on a real Metal device. A seed of 0.5 gives
//! exactly half the seed-1 gradients, bit for bit: scaling by a power of two
//! commutes with every rounding in the backward chain. `seeded.rs` runs the
//! same gate (`common::gate_g6`) on the CPU and the `Resident` doubles,
//! `wgpu_tape.rs` on a wgpu adapter. Readbacks are counted on the Metal
//! backend's own budget (`Budget::device_readbacks`), so parallel tests
//! cannot disturb them. A missing device fails unless `OJAS_ALLOW_NO_GPU=1`.

#![cfg(target_os = "macos")]

mod common;

use std::sync::{Mutex, MutexGuard};

use ojas_autograd::{Tape, Var};
use ojas_core::{Backend, BackendCore, BackendId, Budget, Numerics, OjasError, Tensor};
use ojas_cpu::CpuBackend;
use ojas_metal::MetalBackend;
use ojas_test_support::skip::{open_or_skip, Gpu};

const GRAPH_VOCAB: usize = 7;
const GRAPH_DIM: usize = 5;
const GRAPH_ROWS: usize = 3;

fn data(seed: u32, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let v = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(seed * 97) % 1000;
            v as f32 / 500.0 - 1.0
        })
        .collect()
}

fn bits(t: &Tensor) -> Vec<u32> {
    t.to_f32_vec().unwrap().iter().map(|v| v.to_bits()).collect()
}

struct Graph {
    params: [Var; 3],
    root: Var,
}

fn record<B: Backend>(tape: &mut Tape<B>, doubled: bool) -> Result<Graph, OjasError> {
    let budget = Budget::new(1 << 20);
    let table = tape.leaf(Tensor::from_f32(
        &data(1, GRAPH_VOCAB * GRAPH_DIM),
        &[GRAPH_VOCAB, GRAPH_DIM],
        &budget,
    )?)?;
    let w1 = tape.leaf(Tensor::from_f32(
        &data(2, GRAPH_DIM * GRAPH_DIM),
        &[GRAPH_DIM, GRAPH_DIM],
        &budget,
    )?)?;
    let w2 = tape.leaf(Tensor::from_f32(
        &data(3, GRAPH_VOCAB * GRAPH_DIM),
        &[GRAPH_VOCAB, GRAPH_DIM],
        &budget,
    )?)?;
    let ids = Tensor::from_u32(&[1, 4, 6], &[GRAPH_ROWS], &budget)?;
    let targets = Tensor::from_u32(&[2, 0, 5], &[GRAPH_ROWS], &budget)?;
    let e = tape.embedding(table, ids)?;
    let h = tape.linear(e, w1)?;
    let s = tape.silu(h)?;
    let r = tape.add(h, s)?;
    let r3 = tape.reshape(r, &[1, GRAPH_ROWS, GRAPH_DIM])?;
    let r2 = tape.reshape(r3, &[GRAPH_ROWS, GRAPH_DIM])?;
    let logits = tape.linear(r2, w2)?;
    let loss = tape.cross_entropy(logits, targets, None)?;
    let root = if doubled { tape.add(loss, loss)? } else { loss };
    Ok(Graph {
        params: [table, w1, w2],
        root,
    })
}

fn host_bits<B: Backend>(tape: &Tape<B>, var: Var) -> Vec<u32> {
    let grad = tape.grad(var).unwrap().present().expect("leaf gradient");
    bits(&tape.backend().download(grad).unwrap())
}

fn grads<B: Backend>(backend: B, doubled: bool, seed: f32) -> [Vec<u32>; 3] {
    let mut tape = Tape::new(backend);
    let g = record(&mut tape, doubled).unwrap();
    tape.backward_seeded(g.root, seed).unwrap();
    g.params.map(|p| host_bits(&tape, p))
}

fn scaled(want: &[u32], seed: f32) -> Vec<u32> {
    want.iter().map(|b| (f32::from_bits(*b) * seed).to_bits()).collect()
}

fn gate_g6<B: Backend>(make: impl Fn() -> B, name: &str) {
    for doubled in [false, true] {
        let one = grads(make(), doubled, 1.0);
        for seed in [0.5f32, 0.25, 0.125] {
            let got = grads(make(), doubled, seed);
            for (i, (g, w)) in got.iter().zip(&one).enumerate() {
                assert_eq!(
                    g,
                    &scaled(w, seed),
                    "{name}: doubled {doubled} seed {seed} param {i} is not seed x the seed-1 gradient"
                );
            }
        }
    }
}

fn serial() -> MutexGuard<'static, ()> {
    static SERIAL: Mutex<()> = Mutex::new(());
    SERIAL.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Metal against the CPU `Exact` tape: relative to the gradient's own peak.
const DEVICE_TOL: f32 = 2e-4;

/// The Metal backend, or `None` when `OJAS_ALLOW_NO_GPU=1` and none opens.
fn open() -> Option<MetalBackend> {
    open_or_skip(Gpu::Metal, "MetalBackend::new", MetalBackend::new(Budget::new(1 << 28)))
}

/// G6 on a real device, after checking that Metal repeats its own bits.
#[test]
fn metal_power_of_two_seeds_scale_gradients_bitwise() {
    let _serial = serial();
    let Some(gpu) = open() else {
        return;
    };
    for doubled in [false, true] {
        assert_eq!(
            grads(&gpu, doubled, 1.0),
            grads(&gpu, doubled, 1.0),
            "doubled {doubled}: Metal does not repeat its own bits"
        );
    }
    gate_g6(|| &gpu, "metal");
}

/// The seeded backward on Metal reads nothing back and leaves the leaf
/// gradients on the device, uniquely owned, and the seed means the same
/// thing as on the CPU `Exact` tape: Metal at seed 0.5 is within the device
/// tolerance of each gradient's own peak.
#[test]
fn metal_seeded_backward_stays_on_the_device_and_agrees_with_the_cpu() {
    let _serial = serial();
    let Some(gpu) = open() else {
        return;
    };
    for doubled in [false, true] {
        let mut cpu_tape = Tape::new(CpuBackend::new(Budget::new(1 << 26)).with_numerics(Numerics::Exact));
        let cg = record(&mut cpu_tape, doubled).unwrap();
        cpu_tape.backward_seeded(cg.root, 0.5).unwrap();

        let mut tape = Tape::new(&gpu);
        let g = record(&mut tape, doubled).expect("forward on Metal");
        let before = tape.backend().budget().device_readbacks();
        tape.backward_seeded(g.root, 0.5).expect("backward on Metal");
        assert_eq!(
            tape.backend().budget().device_readbacks(),
            before,
            "seeded backward read a tensor back"
        );
        for (i, (var, cvar)) in g.params.iter().zip(cg.params).enumerate() {
            let mut grad = tape
                .take_grad(*var)
                .expect("leaf gradient result")
                .present()
                .expect("leaf gradient");
            assert_eq!(grad.device(), Some(BackendId::Metal));
            if let Err(e) = grad.device_buffer_mut() {
                panic!("the taken Metal gradient is not uniquely owned: {e}");
            }
            let got = bits(&tape.backend().download(&grad).unwrap());
            let want = bits(cpu_tape.grad(cvar).unwrap().present().unwrap());
            let peak = want.iter().map(|b| f32::from_bits(*b).abs()).fold(0.0f32, f32::max);
            assert!(peak > 0.0, "doubled {doubled} param {i}: the CPU gradient is all zero");
            for (j, (g, w)) in got.iter().zip(&want).enumerate() {
                let (g, w) = (f32::from_bits(*g), f32::from_bits(*w));
                assert!(
                    (g - w).abs() <= DEVICE_TOL * peak,
                    "doubled {doubled} param {i}[{j}]: metal {g} cpu {w} peak {peak}"
                );
            }
        }
    }
}
