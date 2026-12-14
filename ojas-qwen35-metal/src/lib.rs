//! Apple Silicon Metal 4 Qwen3.5 binding and `tessl` config cross-check.
//!
//! Keeps `ojas-qwen35` host-neutral in the `ojas` repository while preserving
//! the cross-check against `tessl::qwen35_model::Qwen35Config` and the Metal
//! training integration tests here in `tessl`.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use ojas_qwen35::{Qwen35Error, Qwen35TextConfig, Result};

/// Verify that `ojas-qwen35` and `tessl`'s Qwen3.5 config parser agree on
/// every shared field for `text`.
#[cfg(target_os = "macos")]
pub fn cross_check_with_tessl(text: &str, cfg: &Qwen35TextConfig) -> Result<()> {
    let t = tessl::qwen35_model::Qwen35Config::from_config_json(text)
        .map_err(|e| Qwen35Error::Config(format!("tessl: {e}")))?;
    let kinds: Vec<ojas_qwen35::LayerKind> = t
        .layers
        .iter()
        .map(|k| match k {
            tessl::qwen35_model::LayerKind::LinearAttention => {
                ojas_qwen35::LayerKind::LinearAttention
            }
            tessl::qwen35_model::LayerKind::FullAttention => ojas_qwen35::LayerKind::FullAttention,
        })
        .collect();
    let pairs: [(&str, String, String); 14] = [
        ("hidden_size", t.hidden.to_string(), cfg.hidden.to_string()),
        (
            "intermediate_size",
            t.intermediate.to_string(),
            cfg.intermediate.to_string(),
        ),
        ("vocab_size", t.vocab.to_string(), cfg.vocab.to_string()),
        (
            "layer_types",
            format!("{kinds:?}"),
            format!("{:?}", cfg.layers),
        ),
        (
            "linear_num_key_heads",
            t.gdn.k_heads().to_string(),
            cfg.gdn_key_heads.to_string(),
        ),
        (
            "linear_num_value_heads",
            t.gdn.v_heads().to_string(),
            cfg.gdn_value_heads.to_string(),
        ),
        (
            "linear_value_head_dim",
            t.gdn.v_dim().to_string(),
            cfg.gdn_value_dim.to_string(),
        ),
        (
            "linear_conv_kernel_dim",
            t.conv_kernel.to_string(),
            cfg.conv_kernel.to_string(),
        ),
        (
            "num_attention_heads",
            t.attn.q_heads().to_string(),
            cfg.q_heads.to_string(),
        ),
        (
            "num_key_value_heads",
            t.attn.kv_heads().to_string(),
            cfg.kv_heads.to_string(),
        ),
        (
            "head_dim",
            t.attn.head_dim().to_string(),
            cfg.head_dim.to_string(),
        ),
        (
            "rotary_dim",
            t.rotary_dim.to_string(),
            cfg.rotary_dim.to_string(),
        ),
        (
            "rope_theta (f32)",
            t.rope_theta.to_string(),
            (cfg.rope_theta as f32).to_string(),
        ),
        (
            "rms_norm_eps (f32)",
            t.rms_norm_eps.to_string(),
            (cfg.rms_norm_eps as f32).to_string(),
        ),
    ];
    for (name, theirs, ours) in pairs {
        if theirs != ours {
            return Err(Qwen35Error::Config(format!(
                "{name}: tessl reads {theirs}, ojas-qwen35 reads {ours}; refusing a config the two parsers disagree on"
            )));
        }
    }
    Ok(())
}

/// Off macOS `tessl` is not compiled; fails closed instead of silently skipping.
#[cfg(not(target_os = "macos"))]
pub fn cross_check_with_tessl(_text: &str, _cfg: &Qwen35TextConfig) -> Result<()> {
    Err(Qwen35Error::Tessl {
        op: "cross_check_with_tessl",
        detail: "tessl Qwen3.5 Metal binding requires macOS".to_string(),
    })
}
