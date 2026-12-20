//! Apple Silicon Metal 4 clustering adapter for `ojas-cluster` over `tessl`.
//!
//! `ojas-cluster` reaches Metal only through a registered
//! [`ojas_cluster::provider::ClusterEngineProvider`]. Call [`register`] once
//! at process start; [`ojas_cluster::EmeansEngine::new`] with
//! [`ClusterDevice::Metal`] then opens this crate's engine. Until then it
//! refuses with [`OjasError::Unsupported`].
//!
//! Off macOS, or without the `metal` feature, [`register`] fails closed with
//! [`OjasError::Unsupported`] and registers nothing.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use ojas_core::OjasError;

pub use ojas_cluster::{BatchLaw, ClusterDevice, EmeansConfig, EmeansFit, MetalPrecision, ResolvedRecipe};

#[cfg(all(target_os = "macos", feature = "metal"))]
mod metal;

/// Register this crate's Metal engine provider for
/// [`ojas_cluster::provider::ClusterProviderKind::Metal`].
///
/// Idempotent: the provider is one `Arc` kept for the process, so a second
/// call finds that same `Arc` registered and returns `Ok`.
///
/// # Errors
///
/// [`OjasError::OutOfRange`] (op `"emeans"`) if a different provider is
/// already registered for `ClusterProviderKind::Metal`; it is left in place.
/// [`OjasError::Unsupported`] off macOS or without the `metal` feature.
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn register() -> Result<(), OjasError> {
    use std::sync::{Arc, OnceLock};

    use ojas_cluster::provider::{
        cluster_engine_provider, register_cluster_engine_provider, ClusterEngineProvider, ClusterProviderKind,
    };

    static PROVIDER: OnceLock<Arc<dyn ClusterEngineProvider>> = OnceLock::new();
    let ours = PROVIDER.get_or_init(|| Arc::new(metal::MetalClusterProvider));
    match register_cluster_engine_provider(ClusterProviderKind::Metal, Arc::clone(ours)) {
        Ok(()) => Ok(()),
        Err(already) => match cluster_engine_provider(ClusterProviderKind::Metal) {
            Some(current) if Arc::ptr_eq(&current, ours) => Ok(()),
            _ => Err(already),
        },
    }
}

/// Register this crate's Metal engine provider. Off macOS or without the
/// `metal` feature there is none to register.
///
/// # Errors
///
/// Always [`OjasError::Unsupported`] here.
#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn register() -> Result<(), OjasError> {
    Err(OjasError::Unsupported {
        op: "emeans",
        detail: "ojas-cluster-metal requires macOS with the `metal` Cargo feature enabled".to_string(),
    })
}
