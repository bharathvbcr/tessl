# AGENTS.md

Guidance for coding agents (and people) changing `tessl`.

## Role & Architecture

`tessl` is a **standalone Apple Silicon / Metal 4 GEMM, tensor runtime, and Mac inference engine** crate with zero `ojas-*` dependencies.

1. **Metal 4 Runtime & Kernels:** Provides the Metal 4 runtime (`GpuRuntime`, `HostFence`), unified memory allocator (`SharedBuf`), `PoolLedger` memory-accounting trait, and canonical compute kernels (`DEP_TESSL_KERNELS`).
2. **Mac Inference Engine:** Hand-tuned Qwen3.5 prefill and decode, decode ICB and ping-pong replay, KV caches, MLX Q4/Q8 quantization, EmbeddingGemma 2 multimodal towers, BERT, and fused kernels, plus internal bounded-file IO (`src/io/`, `src/npy.rs`, `src/safetensors.rs`).

Dependency direction is a strict one-way DAG (`ojas -> tessl`):
- `tessl` is a leaf crate with zero `ojas-*` dependencies and builds standalone without sibling checkouts or Cargo patch overrides.
- `ojas` consumes `tessl` (its Metal backend adapters `ojas-metal`, `ojas-cluster`, `ojas-qwen35` live in `bharathvbcr/ojas`).

gusset (github.com/bharathvbcr/gusset) is not a path dependency of tessl. The Go
binding's engine crate takes it as a git dependency pinned to a release tag
(`go/engine/Cargo.toml:24`, `tag = "v0.0.3"`), and `go/go.mod` requires
`github.com/bharathvbcr/gusset v0.0.3` from the Go module proxy (no `replace`), so
neither needs a local checkout.

## Invariants a change must keep

- **Metal 4 Only:** Built strictly on Metal 4 primitives (`MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable`, `MTLResidencySet`). Legacy `MTLCommandQueue` and command buffer paths are deliberately absent.
- **Zero Host Wait:** Packed command encoding with bump-allocated constant arenas (16 MiB) and `MTLSharedEvent` synchronization—host threads never block mid-step.
- **Unified Memory Safety via `SharedBuf`:** `SharedBuf` (`src/shared_buf.rs`) manages pooled `StorageModeShared` allocations and exposes `SharedBuf::to_gpu_buffer()` for zero-copy device buffer adoption. Host access acquires RAII leases (`SharedHostReadLease`, `SharedHostWriteLease`) synchronized with GPU completion stamps (`last_use`, `last_write`) on `HostFence`. Leases prevent concurrent GPU binds (`FenceError::Busy`). Memory allocations are tracked through the `PoolLedger` trait (`src/pool_ledger.rs`).
- **Fail-Closed Verification:** Entry points validate extents, bounds, and dtypes before command encoding (`validate_gemm`, `nn::require`). Failures return typed errors or descriptive error messages; they never fail silently or corrupt GPU state.

## Testing & Verification

```sh
./scripts/dev_fast_check.sh          # <15s fast inner loop for tessl (check + unit tests; --check-only or --clippy)
./scripts/fmt_check.sh               # rustfmt check across tessl and numcheck
./scripts/ci_local.sh                # full local CI mirror

# Full workspace
cargo check --workspace
cargo test --workspace --release -- --test-threads=1
```

- Platform requirement: macOS 26+ with Apple Silicon GPU (M-series) and Xcode 26 Metal Toolchain (non-macOS hosts can still run `./scripts/fmt_check.sh` and pure-Rust tests).
- Run GPU tests with `--test-threads=1` to prevent GPU memory and command queue contention.
