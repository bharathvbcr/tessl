# AGENTS.md

> **FROZEN / ARCHIVED REPOSITORY:** Standalone `bharathvbcr/tessl` is frozen and superseded by the [`bharathvbcr/ojas`](https://github.com/bharathvbcr/ojas) monorepo (`extensions/tessl` and `ojas-metal`, version `0.4.0+`).
>
> **Do not make code changes here.** Direct all Metal 4 kernel edits, Rust bindings, `ojas-metal` adapter changes, issues, and pull requests to `bharathvbcr/ojas/extensions/tessl` and `bharathvbcr/ojas/ojas-metal`, following `ojas/AGENTS.md`.

## Historical Context (Superseded)

This standalone repository previously hosted `tessl` (`0.3.0`) and a duplicate `ojas-metal` (`0.1.0`) under an external one-way DAG (`gusset <- ojas <- tessl`). That layout is retired: `tessl` (`extensions/tessl`), `gusset` (`ffi/gusset`), and `ojas-metal` now live inside the single `bharathvbcr/ojas` Cargo workspace with `cfg(target_os = "macos")` gating so Linux builds compile stubs without Xcode.

---

Guidance for coding agents (and people) changing `tessl` (historical reference only):

## Role & Architecture

`tessl` is the **dedicated Apple Silicon / Metal 4 acceleration extension of [ojas](https://github.com/bharathvbcr/ojas)** and the high-throughput **Mac inference engine**, now maintained inside [`bharathvbcr/ojas/extensions/tessl`](https://github.com/bharathvbcr/ojas/tree/main/extensions/tessl).

1. **Metal Extension of ojas:** Provides the Metal 4 runtime, unified memory allocator (`SharedBuf`), canonical compute kernels (`DEP_TESSL_KERNELS`), and the compute substrate for `ojas/ojas-metal`, `ojas/ojas-cluster`, and `ojas/ojas-qwen35`.
2. **Mac Inference Engine:** Hand-tuned Qwen3.5 prefill and decode, decode ICB and ping-pong replay, KV caches, MLX Q4/Q8 quantization, EmbeddingGemma 2 multimodal towers, BERT, and fused kernels.

gusset (github.com/bharathvbcr/gusset) is not a path dependency of tessl. The Go
binding's engine crate takes it as a git dependency pinned to a release tag
(`go/engine/Cargo.toml:24`, `tag = "v0.0.3"`), and `go/go.mod` requires
`github.com/bharathvbcr/gusset v0.0.3` from the Go module proxy (no `replace`), so
neither needs a local checkout.

## Invariants a change must keep

- **Metal 4 Only:** Built strictly on Metal 4 primitives (`MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLResidencySet`). Legacy `MTLCommandQueue` and command buffer paths are deliberately absent.
- **Zero Host Wait:** Packed command encoding with bump-allocated constant arenas (16 MiB) and `MTLSharedEvent` synchronization—host threads never block mid-step.
- **Unified Memory Safety via `SharedBuf`:** `SharedBuf` (`src/shared_buf.rs`) implements `ojas_core::MappedBuffer` over pooled `StorageModeShared` allocations and exposes `SharedBuf::to_gpu_buffer()` for zero-copy device buffer adoption. Host access acquires RAII leases (`HostLease`, `HostLeaseMut`) synchronized with GPU completion stamps (`last_use`, `last_write`) on the `Timeline`. Leases prevent concurrent GPU binds (`FenceError::Busy`). Memory allocations are tracked under `ojas_core::Budget` (`PoolLedger` in `src/pool_ledger.rs`) with `BudgetTrimHandler` clearing freelist caches under memory pressure.
- **No Generic Training or IO Logic:** Optimizer scalar formation (`ojas_core::AdamWScalars`), gradient clipping policy, learning-rate schedules, loss scaling, checkpoint/safetensors/JSON/NPY schemas (`ojas-io`), and autograd tape live in `ojas`. `src/lib.rs` re-exports `ojas_io::{npy, safetensors}` and `src/qwen35_adamw.rs` delegates scalars to `ojas_core::AdamWScalars::new`. A training step is driven through `ojas-model::TapeStepProvider`.
- **Fail-Closed Verification:** Entry points validate extents, bounds, and dtypes before command encoding (`validate_gemm`, `nn::require`). Failures return typed errors or descriptive error messages; they never fail silently or corrupt GPU state.

## Testing & Verification

```sh
./scripts/dev_fast_check.sh          # <15s fast inner loop for tessl (check + unit tests; --check-only or --clippy)
./scripts/fmt_check.sh               # rustfmt check across tessl, numcheck, ojas-* workspace crates, and ojas-test-support
./scripts/ci_local.sh                # full local CI mirror (workspace build/clippy/doc/test + ojas-test-support)

# Full workspace (root tessl + ojas-metal + ojas-cluster-metal + ojas-qwen35-metal)
cargo check --workspace
cargo test --workspace --release -- --test-threads=1

# Excluded dev-support crate (runs on Linux or macOS)
cargo clippy --manifest-path ojas-test-support/Cargo.toml --all-targets -- -D warnings
cargo test --manifest-path ojas-test-support/Cargo.toml

# Targeted per-crate ojas-* checks
cargo check -p ojas-metal -p ojas-cluster-metal -p ojas-qwen35-metal
cargo clippy --release --all-targets -p ojas-metal -p ojas-cluster-metal -p ojas-qwen35-metal -- -D warnings
cargo test --release -p ojas-metal -- --test-threads=1
cargo check --no-default-features -p ojas-metal -p ojas-cluster-metal   # non-macOS stub check
```

- Platform requirement: macOS 26+ with Apple Silicon GPU (M-series) and Xcode 26 Metal Toolchain (non-macOS hosts can still run `./scripts/fmt_check.sh`, `ojas-test-support` tests, and `--no-default-features` stub checks).
- Run GPU tests with `--test-threads=1` to prevent GPU memory and command queue contention.
