# ojas-cluster-metal

Apple Silicon Metal 4 clustering adapter for [`ojas-cluster`](https://crates.io/crates/ojas-cluster), built on [`tessl`](https://crates.io/crates/tessl).

On non-macOS targets (or when compiled with `--no-default-features`), requesting Metal clustering fails closed with `OjasError::Unsupported` and never silently falls back to CPU.

## Usage

```toml
[dependencies]
ojas-cluster = "0.1.0"
ojas-cluster-metal = "0.1.0"
```

Register the provider once at process start, then ask `ojas-cluster` for a
Metal engine. Without the `register()` call, `ClusterDevice::Metal` refuses
with `OjasError::Unsupported`.

```rust,ignore
ojas_cluster_metal::register()?;
let engine = ojas_cluster::EmeansEngine::new(
    ojas_cluster::ClusterDevice::Metal { precision: ojas_cluster::MetalPrecision::F32 },
    &budget,
)?;
```

## License

Dual-licensed under MIT OR Apache-2.0.
