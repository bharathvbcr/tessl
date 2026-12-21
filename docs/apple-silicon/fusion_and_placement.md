# Fusion and placement: when a compiled graph or a megakernel pays

Qualitative guidance on when a compiled graph, fused region, or megakernel pays on Apple Silicon.
Read this before proposing a megakernel, a fused region, or a Core ML export.

Related: [`coreml_metal_ml.md`](coreml_metal_ml.md) (Core ML is deploy only) ·
[`machine_profile_m5_pro.md`](machine_profile_m5_pro.md).

**Provenance status:** Earlier quantitative claims from external SpikeTrack and gemma-metal checkouts
and a noisy (load 7–10) ojas im2col log have been **retracted** pending quiet, committed, in-tree
paired runs under `bench_paired --evidence`. Do not publish quantitative speedups, bandwidth claims,
or verification tags in this document without a passing in-tree `--evidence` JSON artifact.

## The rule

Whole-graph compilation and megakernels remove two costs: the **launch** of each small kernel and the
**round trip of each intermediate** through memory. They pay only when those two costs are a large share
of the time. Measure that share first:

1. **Many small ops on large activations** (vision at batch 1: convs, norms and attention over
   72x72 to 288x288 maps): intermediates dominate, so fusion and compiled graphs pay.
2. **Weight streaming** (LLM decode, a GEMV per matrix): the weights are read once per token whatever
   the kernel boundaries are, so fusion cannot beat the GEMV's own bandwidth. It can still remove the
   time between kernels. In gemma-metal that time is most of the token (see LLM decode below), so
   measure kernel time against token time before deciding.
3. **A placement boundary** (Metal -> Core ML -> Metal) costs a host copy of every tensor that crosses it
   today. Offload only a region whose compute dwarfs its inputs and outputs, or remove the copies first
   (tessl ft-77620e66).

## Evidence (Retracted Pending Quiet In-Tree Paired Runs)

### Vision (SAM 3.1) and Core ML placement — retracted

| region (SAM 3.1, batch 1) | status | reason |
|---|---|---|
| ViT trunk (fp32 / fp16 Core ML program) | **Retracted** | Previously cited external SpikeTrack checkout not present in this repository; pending quiet in-tree paired run |
| memory attention (fp16 program) | **Retracted** | Previously cited external SpikeTrack checkout not present in this repository; pending quiet in-tree paired run |
| segmentation head (Core ML vs Ojas 3×3 im2col convs) | **Retracted** | Previously cited external SpikeTrack checkout and a noisy (load 7–10, no torch baseline) ojas im2col log superseded by opt-in `Conv2dTensorOps` in `ojas` |
| detector + propagation necks (inline and worker-thread) | **Retracted** | Previously cited external SpikeTrack checkout not present in this repository; pending quiet in-tree paired run |

### Placement boundaries, Neural Engine, and LLM decode — retracted

- **Placement boundaries:** **Retracted** pending quiet in-tree paired runs. Earlier Core ML speedup and neck-offload ratios cited external SpikeTrack checkouts not present in this repository. Qualitatively, crossing a Metal ↔ Core ML host boundary still incurs host copies unless zero-copy `SharedBuf` sharing is used.
- **The Neural Engine:** **Retracted** pending quiet in-tree paired runs. Earlier `CPU_AND_NE` vs `CPU_AND_GPU` ViT trunk timings cited external SpikeTrack checkouts not present in this repository.
- **LLM decode and Q4 GEMV bandwidth:** **Retracted** pending quiet in-tree paired runs. Earlier Gemma E4B dispatch-count, `mlx-lm` speedup, and Q4 GEMV fraction-of-peak bandwidth claims cited external gemma-metal checkouts not present in this repository. Imported Q4 GEMV snapshots listed in `bench/results/PROVENANCE.md` remain unverified for this tree and cannot back performance claims.

### Cross-frame overlap and precision changes — retracted

- **Overlap across frames:** **Retracted** pending quiet in-tree paired runs (previously cited external SpikeTrack logs).
- **fp16 precision changes (trunk, memory attention, and necks):** **Retracted** pending quiet in-tree paired runs and in-tree accuracy/task-metric artifacts (previously cited external SpikeTrack logs).

## Checklist before building a fused region or megakernel

1. Profile the region per op and per stage, synced, and record the launch count.
2. Estimate the intermediate bytes (sum of op outputs re-read by the next op) and the weight bytes.
   If weight bytes dominate, fix the kernel's bandwidth first.
3. Time the strongest baseline for the same region: a Core ML program (coremltools, fixed shapes) or
   MLX on the same shapes. If it is no faster, fusion will not be either.
4. If the region crosses a framework boundary, count the copies at the boundary before timing anything.
5. Pre-state the gate (interleaved rounds, min-of-N, noise floor of a repeated arm) and the task-metric
   gate for any precision change.
