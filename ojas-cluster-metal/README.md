# ojas-cluster-metal

Apple Silicon Metal 4 clustering adapter for [`ojas-cluster`](https://crates.io/crates/ojas-cluster), built on [`tessl`](https://crates.io/crates/tessl).

On non-macOS targets (or when compiled with `--no-default-features`), requesting Metal clustering fails closed with `OjasError::Unsupported` and never silently falls back to CPU.

## Usage

```toml
[dependencies]
ojas-cluster = "0.1.0"
ojas-cluster-metal = "0.1.0"
```

## License

Dual-licensed under MIT OR Apache-2.0.
