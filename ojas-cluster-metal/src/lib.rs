//! Apple Silicon Metal 4 clustering adapter for `ojas-cluster` over `tessl`.
//!
//! Off macOS, or without the `metal` feature, opening a Metal clustering
//! engine fails closed with [`ojas_core::OjasError::Unsupported`].

#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[cfg(not(all(target_os = "macos", feature = "metal")))]
use ojas_core::{Budget, OjasError};

pub use ojas_cluster::{BatchLaw, ClusterDevice, EmeansConfig, EmeansFit, MetalPrecision, ResolvedRecipe};

/// Returns `OjasError::Unsupported` off macOS or without the `metal` feature.
#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn open_metal_clustering(_precision: MetalPrecision, _budget: &Budget) -> Result<(), OjasError> {
    Err(OjasError::Unsupported {
        op: "emeans",
        detail: "ojas-cluster-metal requires macOS with the `metal` Cargo feature enabled".to_string(),
    })
}

#[cfg(all(target_os = "macos", feature = "metal"))]
pub mod metal;
