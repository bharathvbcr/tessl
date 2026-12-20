# ojas-metal

`ojas-metal` is the native Apple Silicon Metal 4 backend for [ojas](https://github.com/bharathvbcr/ojas), implemented in the `tessl` workspace on top of `tessl::GpuRuntime` and `tessl::SharedBuf`.

## Overview

- **Backend trait & autograd:** `MetalBackend` implements `ojas_core::Backend` on device-resident tensors. Training runs through `ojas`'s autograd `Tape` over `MetalBackend`; there is no separate Metal training step.
- **Unified memory & budgeting:** `tessl::SharedBuf` implements `ojas_core::MappedBuffer` (`Payload::Mapped`) for zero-copy host/GPU handoff, and `OjasBudgetLedger` connects `ojas_core::Budget` to `tessl`'s buffer pool with freelist trimming and fail-closed `CapacityExceeded` refusals.
- **Numerics & accumulation:** Defaults to `Numerics::Fast` with `f32` accumulation; supports `Numerics::Exact` (fixed-order GEMMs) and opt-in IEEE-754 RNE `bf16` accumulation via `MetalBackend::with_bf16_accumulation` / `set_bf16_accumulation` (with attention backward explicitly refusing `bf16` accumulation).
- **Deferred finiteness checks:** Kernels fold `ST_IN`/`ST_OUT` finiteness checks and surface `OjasError::NonFinite` at the next `sync`, `download`, or `clip_grad_norm` point, while shape, dtype, placement, capacity, head-dim, and range checks fail immediately before dispatch.
- **Non-macOS builds:** Compiles cleanly as a fail-closed stub with `--no-default-features` on Linux and other non-macOS hosts.

## API Documentation

Authoritative type, method, and invariant documentation lives in rustdoc (`src/lib.rs` and its modules):

```sh
# macOS (Apple Silicon + Metal Toolchain)
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps -p ojas-metal --open

# Non-macOS stub docs
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --no-default-features -p ojas-metal
```

## Related Docs

- [Crate root (`src/lib.rs`)](src/lib.rs) — entry-point rustdoc, supported head dimensions, and kernel inventory.
- [`tessl` README](../README.md) — workspace bootstrap (`./scripts/bootstrap_workspace.sh`), Metal 4 runtime, and kernel overview.
- [`tessl` architecture](../docs/architecture.md) — ownership boundary between `ojas` and `tessl`.
