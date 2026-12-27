# Fusion and placement: when a compiled graph or a megakernel pays

Architectural placement guidelines and pre-fusion checklist for Apple Silicon (Metal 4 / Core ML). Read this before proposing a megakernel, a fused region, or a Core ML export.

Related: [`coreml_metal_ml.md`](coreml_metal_ml.md) (Core ML is deploy only) ·
[`machine_profile_m5_pro.md`](machine_profile_m5_pro.md) ·
[`bench/claims.json`](../../bench/claims.json) (claim registry).

## The rule

Whole-graph compilation and megakernels remove two costs: the **launch** of each small kernel and the
**round trip of each intermediate** through memory. They pay only when those two costs are a large share
of the time. Measure that share first:

1. **Many small ops on large activations** (vision at batch 1: convs, norms, and attention over
   spatial feature maps): intermediates dominate, so fusion and compiled graphs are worth profiling.
2. **Weight streaming** (LLM decode, a GEMV per matrix): the weights are read once per token whatever
   the kernel boundaries are, so fusion cannot beat the GEMV's own bandwidth. It can still remove the
   time between kernels, so measure per-dispatch kernel time against token time before deciding.
3. **A placement boundary** (Metal -> Core ML -> Metal) costs a host copy of every tensor that crosses it
   unless shared memory (`SharedBuf`) or co-located worker-thread execution eliminates the copy. Offload
   only a region whose compute dwarfs its inputs and outputs, or remove the copies first.

## Retracted external claims (`bench/claims.json`)

Quantitative speedups, latency numbers, and bandwidth fractions previously published in this note
have been **retracted** in `bench/claims.json` because every cited external checkout is absent from
this workspace, no committed paired `--evidence` JSON artifact exists in `tessl`, and the only
committed Q4 GEMV log (`gemv_q4_simd_m5pro.txt`) is marked as an unverified imported snapshot in
`bench/results/PROVENANCE.md` while the cited `ojas` 2026-10-30 3×3 conv log ran under load averages
7–10 ("not quiet") with no PyTorch or Core ML parity check:

| Claim ID | Status | Summary of retracted claim | Reason |
|---|---|---|---|
| `claim:spiketrack-coreml-vit-trunk` | Retracted | Core ML ViT trunk frame-time speedup and dispatch reduction | External SpikeTrack checkout absent; no committed `--evidence` artifact |
| `claim:spiketrack-coreml-memory-attention` | Retracted | Core ML fp16 memory-attention pipeline frame-time speedup | External SpikeTrack checkout absent; no committed `--evidence` artifact |
| `claim:spiketrack-coreml-seghead-vs-conv` | Retracted | Core ML segmentation head latency vs Ojas isolated 3×3 convs | External SpikeTrack checkout absent; Ojas 2026-10-30 conv log ran at load 7–10 with no baseline parity |
| `claim:spiketrack-coreml-necks-e30` | Retracted | Isolated Core ML neck speedups and fp16 worker-thread necks (E30) | External SpikeTrack checkout absent; no committed `--evidence` artifact |
| `claim:spiketrack-ane-vit-trunk` | Retracted | ViT trunk CPU_AND_NE vs CPU_AND_GPU timing | External SpikeTrack checkout absent; no committed `--evidence` artifact |
| `claim:spiketrack-overlap-and-fp16-hota` | Retracted | Cross-frame overlap and fp16 trunk + memory-attention speedups / HOTA | External SpikeTrack checkout absent; no committed `--evidence` artifact |
| `claim:gemma-metal-decode-dispatch-and-mlxlm` | Retracted | External E4B dispatch/token timing and mlx-lm speedup ratio | External gemma-metal checkout absent; no committed `--evidence` artifact |
| `claim:gemma-metal-q4-gemv-bandwidth` | Retracted | `gemv_q4_mlx_simd` bandwidth-ceiling parity with MLX | External gemma-metal checkout absent; no paired MLX-vs-tessl harness; `gemv_q4_simd_m5pro.txt` is an unverified import in `PROVENANCE.md` |

Before re-publishing any quantitative placement or Q4 GEMV comparison here, run a paired interleaved
benchmark with `bench_paired --evidence --clean-env --max-spread 1.25`, commit the passing JSON
artifact under `bench/results/`, and update the corresponding entry in `bench/claims.json` to
`status: "verified"`.

## Checklist before building a fused region or megakernel

1. Profile the region per op and per stage, synced, and record the launch count.
2. Estimate the intermediate bytes (sum of op outputs re-read by the next op) and the weight bytes.
   If weight bytes dominate, fix the kernel's bandwidth first.
3. Time the strongest baseline for the same region: a Core ML program (coremltools, fixed shapes) or
   MLX on the same shapes. If it is no faster, fusion will not be either.
4. If the region crosses a framework boundary, count the copies at the boundary before timing anything.
5. Pre-state the gate (interleaved rounds, min-of-N, noise floor of a repeated arm) and the task-metric
   gate for any precision change.
