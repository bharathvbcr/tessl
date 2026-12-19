//! GPU latency and parity benchmark for `tessl::whisper`.
//!
//! Supports both real HuggingFace Whisper `.safetensors` checkpoints + real
//! speech audio files (`--model <hf-dir> --audio <file>`) and synthetic presets
//! (`tiny`, `small`, `large-v3-turbo`) when `--model` is omitted.
//!
//! Always performs real greedy autoregressive decoding (`argmax` up to EOS or
//! `--max-tokens`), never a hardcoded dummy token loop. When `--check-parity`
//! or `--reference-text`/`--reference-file` is supplied, encoder hidden states,
//! step-0 decoder logits, and transcript WER are verified before any timing
//! output is accepted (exiting non-zero on mismatch).
//!
//! Emits a single-line JSON array on stdout (directly consumable by
//! `bench_paired --format workloads`) with `git_sha` and per-stage spreads,
//! plus a human-readable summary on stderr.
//!
//! Environment overrides (CLI flags take precedence):
//! - `BENCH_MODELS=tiny,small,large-v3-turbo` (synthetic mode only)
//! - `BENCH_PRECISIONS=f32,bf16,f16,i8`
//! - `BENCH_WARMUP=2`
//! - `BENCH_ITERS=5`
//! - `BENCH_DECODE_STEPS=32` (synthetic default; real `--model` defaults to 224)

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use tessl::io::json::{self, JsonLimits, JsonValue};
use tessl::npy::{read_npy, write_npy_f32};
use tessl::whisper::{WhisperConfig, WhisperHostWeights, WhisperModel, WhisperPrecision};
use tessl::whisper_mel::{load_audio_16k, prepare_chunk_padded_30s, CHUNK_SAMPLES, N_FRAMES};
use tessl::GpuRuntime;

const USAGE: &str = "\
usage: bench_whisper [options]

Checkpoint & audio (omit for synthetic presets):
  --model <dir>              HuggingFace Whisper snapshot directory (config.json, model.safetensors, tokenizer.json)
  --audio <file>             Input audio/video file (WAV, MP3, M4A, MP4, MOV; first 30 s chunk)

Benchmark options:
  --precision <list>         Comma-separated precisions: f32,bf16,f16,i8 (default: f16 for --model, all for synthetic)
  --language <code|auto>     Language code for SOT prompt (default: en for --model)
  --max-tokens <N>           Greedy decode token cap (default: 224 for --model, 32 for synthetic)
  --warmup <N>               Warmup iterations (default: 2 or BENCH_WARMUP)
  --iters <N>                Timed iterations (default: 5 or BENCH_ITERS)
  --workload <name>          Workload key in JSON output (default: model dir name or preset)
  --format <json|table>      Stdout format: json (default, for bench_paired) or table

Parity, WER & stability gates:
  --dump-parity <dir>        Write encoder_hidden.npy, decoder_logits_step0.npy, tessl_parity.json
  --check-parity <dir>       Verify encoder hidden states, step-0 logits & WER against reference dir before timing
  --reference-text <text>    Reference transcript for WER gating
  --reference-file <path>    Path to UTF-8 reference transcript file for WER gating
  --max-wer <float>          Maximum allowed WER in [0, 1] (default: 0.0 for f32, 0.05 for bf16/f16/i8)
  --max-spread <float>       Maximum allowed per-stage max/min spread in [1.0, 1.25] (exits 3 on breach)
  -h, --help                 Show this help message";

const MAX_ALLOWED_SPREAD: f64 = 1.25;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Json,
    Table,
}

#[derive(Clone, Debug, PartialEq)]
struct CliArgs {
    model: Option<PathBuf>,
    audio: Option<PathBuf>,
    precisions: Vec<WhisperPrecision>,
    synthetic_models: Vec<String>,
    language: Option<String>,
    max_tokens: usize,
    warmup: usize,
    iters: usize,
    workload: Option<String>,
    format: OutputFormat,
    dump_parity: Option<PathBuf>,
    check_parity: Option<PathBuf>,
    reference_text: Option<String>,
    reference_file: Option<PathBuf>,
    max_wer: Option<f64>,
    max_spread: Option<f64>,
}

enum ParseOutcome {
    Help,
    Run(Box<CliArgs>),
}

enum BenchError {
    Run(String),
    Drift(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Stats {
    median_ms: f64,
    min_ms: f64,
    max_ms: f64,
    spread: f64,
}

fn summarize(mut samples: Vec<f64>) -> Result<Stats, String> {
    if samples.is_empty() {
        return Err("cannot summarize zero samples".into());
    }
    if samples.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err("non-finite or non-positive timing sample".into());
    }
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    let median_ms = if !n.is_multiple_of(2) {
        samples[n / 2]
    } else {
        0.5 * (samples[n / 2 - 1] + samples[n / 2])
    };
    let min_ms = samples[0];
    let max_ms = samples[n - 1];
    Ok(Stats {
        median_ms,
        min_ms,
        max_ms,
        spread: max_ms / min_ms,
    })
}

fn env_usize(name: &str, default: usize) -> Result<usize, String> {
    match std::env::var(name) {
        Ok(raw) => {
            let v: usize = raw
                .parse()
                .map_err(|_| format!("{name}={raw:?} is not a valid positive integer"))?;
            if v == 0 {
                return Err(format!("{name} must be >= 1"));
            }
            Ok(v)
        }
        Err(std::env::VarError::NotPresent) => Ok(default),
        Err(e) => Err(format!("{name}: {e}")),
    }
}

fn parse_positive_usize(flag: &str, raw: &str) -> Result<usize, String> {
    let v: usize = raw
        .parse()
        .map_err(|_| format!("{flag}: expected positive integer, got {raw:?}"))?;
    if v == 0 {
        return Err(format!("{flag}: must be >= 1"));
    }
    Ok(v)
}

fn parse_precisions(raw: &str) -> Result<Vec<WhisperPrecision>, String> {
    let precs: Vec<WhisperPrecision> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(WhisperPrecision::parse)
        .collect::<Result<_, _>>()?;
    if precs.is_empty() {
        return Err("precision list must not be empty".into());
    }
    Ok(precs)
}

fn parse_spread_limit(raw: &str) -> Result<f64, String> {
    let v: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("--max-spread: expected number, got {raw:?}"))?;
    if !v.is_finite() || !(1.0..=MAX_ALLOWED_SPREAD).contains(&v) {
        return Err(format!(
            "--max-spread must be finite and in [1.0, {MAX_ALLOWED_SPREAD}], got {raw:?}"
        ));
    }
    Ok(v)
}

fn parse_max_wer(raw: &str) -> Result<f64, String> {
    let v: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("--max-wer: expected number, got {raw:?}"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!("--max-wer must be finite and in [0.0, 1.0], got {raw:?}"));
    }
    Ok(v)
}

fn parse_args(args: &[String]) -> Result<ParseOutcome, String> {
    let mut model: Option<PathBuf> = None;
    let mut audio: Option<PathBuf> = None;
    let mut precision_raw: Option<String> = None;
    let mut language: Option<String> = None;
    let mut language_set = false;
    let mut max_tokens: Option<usize> = None;
    let mut warmup: Option<usize> = None;
    let mut iters: Option<usize> = None;
    let mut workload: Option<String> = None;
    let mut format = OutputFormat::Json;
    let mut dump_parity: Option<PathBuf> = None;
    let mut check_parity: Option<PathBuf> = None;
    let mut reference_text: Option<String> = None;
    let mut reference_file: Option<PathBuf> = None;
    let mut max_wer: Option<f64> = None;
    let mut max_spread: Option<f64> = None;

    let mut it = args.iter();
    while let Some(arg) = it.next() {
        let (flag, inline_val) = match arg.split_once('=') {
            Some((k, v)) if k.starts_with("--") => (k, Some(v.to_string())),
            _ => (arg.as_str(), None),
        };
        let mut next_val = |flag_name: &str| -> Result<String, String> {
            if let Some(v) = inline_val.clone() {
                return Ok(v);
            }
            it.next()
                .cloned()
                .ok_or_else(|| format!("{flag_name} requires a value\n\n{USAGE}"))
        };
        match flag {
            "-h" | "--help" => return Ok(ParseOutcome::Help),
            "--model" => model = Some(PathBuf::from(next_val(flag)?)),
            "--audio" => audio = Some(PathBuf::from(next_val(flag)?)),
            "--precision" => precision_raw = Some(next_val(flag)?),
            "--language" => {
                let raw = next_val(flag)?;
                language_set = true;
                language = if raw.trim().eq_ignore_ascii_case("auto") {
                    None
                } else {
                    Some(raw.trim().to_string())
                };
            }
            "--max-tokens" => max_tokens = Some(parse_positive_usize(flag, &next_val(flag)?)?),
            "--warmup" => warmup = Some(parse_positive_usize(flag, &next_val(flag)?)?),
            "--iters" => iters = Some(parse_positive_usize(flag, &next_val(flag)?)?),
            "--workload" => {
                let w = next_val(flag)?;
                if w.trim().is_empty() {
                    return Err("--workload must not be empty".into());
                }
                workload = Some(w.trim().to_string());
            }
            "--format" => {
                let raw = next_val(flag)?;
                format = match raw.trim().to_ascii_lowercase().as_str() {
                    "json" => OutputFormat::Json,
                    "table" => OutputFormat::Table,
                    other => return Err(format!("--format: expected json or table, got {other:?}")),
                };
            }
            "--dump-parity" => dump_parity = Some(PathBuf::from(next_val(flag)?)),
            "--check-parity" => check_parity = Some(PathBuf::from(next_val(flag)?)),
            "--reference-text" => reference_text = Some(next_val(flag)?),
            "--reference-file" => reference_file = Some(PathBuf::from(next_val(flag)?)),
            "--max-wer" => max_wer = Some(parse_max_wer(&next_val(flag)?)?),
            "--max-spread" => max_spread = Some(parse_spread_limit(&next_val(flag)?)?),
            other => return Err(format!("unknown argument {other:?}\n\n{USAGE}")),
        }
    }

    if reference_text.is_some() && reference_file.is_some() {
        return Err("specify at most one of --reference-text or --reference-file".into());
    }

    let is_real_model = model.is_some();
    let default_precs = if is_real_model { "f16" } else { "f32,bf16,f16,i8" };
    let precs_str = match precision_raw {
        Some(v) => v,
        None => std::env::var("BENCH_PRECISIONS").unwrap_or_else(|_| default_precs.to_string()),
    };
    let precisions = parse_precisions(&precs_str)?;

    if (dump_parity.is_some() || check_parity.is_some()) && precisions.len() > 1 && is_real_model {
        return Err("--dump-parity / --check-parity requires a single --precision".into());
    }

    let models_env = std::env::var("BENCH_MODELS").unwrap_or_else(|_| "tiny,small,large-v3-turbo".to_string());
    let synthetic_models: Vec<String> = models_env
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    if !is_real_model && synthetic_models.is_empty() {
        return Err("BENCH_MODELS must not be empty when --model is omitted".into());
    }

    let warmup = match warmup {
        Some(v) => v,
        None => env_usize("BENCH_WARMUP", 2)?,
    };
    let iters = match iters {
        Some(v) => v,
        None => env_usize("BENCH_ITERS", 5)?,
    };
    let max_tokens = match max_tokens {
        Some(v) => v,
        None => env_usize("BENCH_DECODE_STEPS", if is_real_model { 224 } else { 32 })?,
    };

    if !language_set && is_real_model {
        language = Some("en".to_string());
    }

    Ok(ParseOutcome::Run(Box::new(CliArgs {
        model,
        audio,
        precisions,
        synthetic_models,
        language,
        max_tokens,
        warmup,
        iters,
        workload,
        format,
        dump_parity,
        check_parity,
        reference_text,
        reference_file,
        max_wer,
        max_spread,
    })))
}

fn config_for_name(name: &str) -> Result<WhisperConfig, String> {
    match name.trim().to_ascii_lowercase().as_str() {
        "tiny" => Ok(WhisperConfig::tiny()),
        "small" => Ok(WhisperConfig::small()),
        "large-v3-turbo" | "turbo" => Ok(WhisperConfig::large_v3_turbo()),
        other => Err(format!(
            "unknown model preset {other:?}; expected tiny, small, or large-v3-turbo"
        )),
    }
}

fn synthetic_pcm_30s() -> Vec<f32> {
    (0..CHUNK_SAMPLES)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                + 0.15 * (2.0 * std::f32::consts::PI * 660.0 * t).cos()
        })
        .collect()
}

/// Exact greedy argmax over a slice of logits; refuses empty or non-finite logits.
fn argmax_f32(logits: &[f32]) -> Result<u32, String> {
    if logits.is_empty() {
        return Err("cannot take argmax of empty logits".into());
    }
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            return Err(format!("non-finite logit {v} at vocab index {idx}"));
        }
        if v > best_val {
            best_val = v;
            best_idx = idx;
        }
    }
    Ok(best_idx as u32)
}

/// Normalize text for Word Error Rate comparison: lowercase, strip ASCII punctuation,
/// collapse whitespace.
fn normalize_words(text: &str) -> Vec<String> {
    let cleaned: String = text
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == '\'' {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect();
    cleaned.split_whitespace().map(String::from).collect()
}

/// Standard Levenshtein Word Error Rate (`edit_distance / ref_words.len()`).
fn word_error_rate(reference: &str, hypothesis: &str) -> f64 {
    let r = normalize_words(reference);
    let h = normalize_words(hypothesis);
    if r.is_empty() {
        return if h.is_empty() { 0.0 } else { 1.0 };
    }
    let m = r.len();
    let n = h.len();
    let mut prev: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];
    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(r[i - 1] != h[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[n] as f64 / m as f64
}

#[derive(Clone, Copy, Debug)]
struct ParityBounds {
    max_rel_err: f64,
    require_argmax_match: bool,
    default_max_wer: f64,
}

fn parity_bounds_for(precision: WhisperPrecision) -> ParityBounds {
    match precision {
        WhisperPrecision::F32 => ParityBounds {
            max_rel_err: 1e-3,
            require_argmax_match: true,
            default_max_wer: 0.0,
        },
        WhisperPrecision::Bf16 | WhisperPrecision::F16 => ParityBounds {
            max_rel_err: 5e-2,
            require_argmax_match: true,
            default_max_wer: 0.05,
        },
        WhisperPrecision::Int8 => ParityBounds {
            max_rel_err: 1.5e-1,
            require_argmax_match: false,
            default_max_wer: 0.05,
        },
    }
}

#[derive(Clone, Copy, Debug)]
struct TensorParityReport {
    max_abs_err: f64,
    max_rel_err: f64,
}

fn check_tensor_parity(
    label: &str,
    reference: &[f32],
    actual: &[f32],
    max_rel_err: f64,
    require_argmax: bool,
) -> Result<TensorParityReport, String> {
    if reference.is_empty() || reference.len() != actual.len() {
        return Err(format!(
            "{label}: length mismatch (ref={}, actual={})",
            reference.len(),
            actual.len()
        ));
    }
    let mut max_abs_err = 0.0f64;
    let mut ref_scale = 0.0f64;
    for (idx, (&r, &a)) in reference.iter().zip(actual.iter()).enumerate() {
        if !r.is_finite() || !a.is_finite() {
            return Err(format!(
                "{label}: non-finite value at index {idx} (ref={r}, actual={a})"
            ));
        }
        ref_scale = ref_scale.max(f64::from(r).abs());
        max_abs_err = max_abs_err.max((f64::from(r) - f64::from(a)).abs());
    }
    let rel = if ref_scale > 0.0 {
        max_abs_err / ref_scale
    } else {
        max_abs_err
    };
    if rel > max_rel_err {
        return Err(format!(
            "{label}: max relative error {rel:.4e} (max_abs={max_abs_err:.4e}, scale={ref_scale:.4e}) exceeds bound {max_rel_err:.4e}"
        ));
    }
    if require_argmax {
        let ref_top = argmax_f32(reference)?;
        let act_top = argmax_f32(actual)?;
        if ref_top != act_top {
            return Err(format!(
                "{label}: top-1 argmax mismatch (ref={ref_top}, actual={act_top})"
            ));
        }
    }
    Ok(TensorParityReport {
        max_abs_err,
        max_rel_err: rel,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn fmt_json_f64(v: f64, decimals: usize) -> Result<String, String> {
    if !v.is_finite() {
        return Err(format!("refusing to emit non-finite float {v} in JSON"));
    }
    Ok(format!("{v:.decimals$}"))
}

fn git_sha() -> String {
    Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_string())
}

fn read_ref_transcript(ref_dir: &Path) -> Result<Option<String>, String> {
    let path = ref_dir.join("ref_parity.json");
    if !path.is_file() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&path).map_err(|e| format!("reading {}: {e}", path.display()))?;
    let limits = JsonLimits {
        max_depth: 16,
        ..JsonLimits::DEFAULT
    };
    let root =
        json::parse_json_with(&text, &limits).map_err(|e| format!("parsing {}: {}", path.display(), e.detail()))?;
    match root.get("transcript") {
        Some(JsonValue::String(s)) => Ok(Some(s.clone())),
        _ => Ok(None),
    }
}

struct GreedyDecodeResult {
    step0_logits: Vec<f32>,
    tokens: Vec<u32>,
    hit_eos: bool,
    transcript: String,
}

fn build_prompt_and_eot(
    model: &WhisperModel,
    cfg: &WhisperConfig,
    language: Option<&str>,
) -> Result<(Vec<u32>, u32), String> {
    if let Some(tok) = model.tokenizer() {
        let prompt = tok.sot_sequence(language, false, false)?;
        Ok((prompt, tok.eot()))
    } else {
        let sot = cfg.decoder_start_token_id.unwrap_or(50258).min(cfg.vocab_size - 1);
        let lang = 50259u32.min(cfg.vocab_size - 1);
        let task = 50359u32.min(cfg.vocab_size - 1);
        let no_ts = cfg.no_timestamps_token_id.unwrap_or(50363).min(cfg.vocab_size - 1);
        let eot = cfg.eos_token_id.unwrap_or(50257).min(cfg.vocab_size - 1);
        Ok((vec![sot, lang, task, no_ts], eot))
    }
}

fn greedy_decode_chunk(
    model: &WhisperModel,
    sess: &mut tessl::whisper::WhisperDecoderSession,
    enc: &tessl::whisper::EncoderOutput,
    prompt: &[u32],
    eot: u32,
    max_tokens: usize,
    capture_step0: bool,
) -> Result<GreedyDecodeResult, String> {
    let cap = max_tokens.min((model.config().max_target_positions as usize).saturating_sub(prompt.len()));
    if cap == 0 {
        return Err("greedy_decode_chunk: prompt fills max_target_positions".into());
    }
    sess.reset();
    let step0 = model.decode_step(sess, enc, prompt)?;
    let mut next_tok = argmax_f32(&step0)?;
    let step0_logits = if capture_step0 { step0 } else { Vec::new() };
    let mut tokens = Vec::with_capacity(cap);
    let mut hit_eos = false;

    for _ in 0..cap {
        if next_tok == eot {
            hit_eos = true;
            break;
        }
        tokens.push(next_tok);
        if tokens.len() >= cap {
            break;
        }
        next_tok = model.decode_step_with(sess, enc, next_tok, |logits| argmax_f32(logits))??;
    }

    let transcript = match model.tokenizer() {
        Some(tok) => tok.decode(&tokens, true).trim().to_string(),
        None => String::new(),
    };
    Ok(GreedyDecodeResult {
        step0_logits,
        tokens,
        hit_eos,
        transcript,
    })
}

struct BenchRow {
    workload: String,
    model_name: String,
    precision: WhisperPrecision,
    checkpoint_mode: &'static str,
    audio_mode: &'static str,
    git_sha: String,
    device: String,
    weight_mib: f64,
    mel: Stats,
    enc: Stats,
    dec: Stats,
    chunk: Stats,
    rtfx: f64,
    tokens_generated: usize,
    hit_eos: bool,
    transcript: String,
    wer: Option<f64>,
    parity_passed: Option<bool>,
    iters: usize,
    warmup: usize,
}

impl BenchRow {
    fn to_json_object(&self) -> Result<String, String> {
        let wer_json = match self.wer {
            Some(w) => fmt_json_f64(w, 6)?,
            None => "null".to_string(),
        };
        let parity_json = match self.parity_passed {
            Some(b) => b.to_string(),
            None => "null".to_string(),
        };
        Ok(format!(
            "{{\"workload\":{},\"backend\":{},\"model\":{},\"precision\":{},\"checkpoint_mode\":{},\"audio_mode\":{},\
             \"git_sha\":{},\"device\":{},\"weight_mib\":{},\
             \"ms_min\":{},\"ms_median\":{},\"ms_max\":{},\"chunk_spread\":{},\"rtfx\":{},\
             \"mel_ms_median\":{},\"mel_ms_min\":{},\"mel_ms_max\":{},\"mel_spread\":{},\
             \"enc_ms_median\":{},\"enc_ms_min\":{},\"enc_ms_max\":{},\"enc_spread\":{},\
             \"dec_ms_per_tok_median\":{},\"dec_ms_per_tok_min\":{},\"dec_ms_per_tok_max\":{},\"dec_spread\":{},\
             \"tokens_generated\":{},\"hit_eos\":{},\"transcript\":{},\"wer\":{},\"parity_passed\":{},\
             \"iters\":{},\"warmup\":{}}}",
            json_escape(&self.workload),
            json_escape(&format!("tessl-{}", self.precision.as_str())),
            json_escape(&self.model_name),
            json_escape(self.precision.as_str()),
            json_escape(self.checkpoint_mode),
            json_escape(self.audio_mode),
            json_escape(&self.git_sha),
            json_escape(&self.device),
            fmt_json_f64(self.weight_mib, 2)?,
            fmt_json_f64(self.chunk.min_ms, 4)?,
            fmt_json_f64(self.chunk.median_ms, 4)?,
            fmt_json_f64(self.chunk.max_ms, 4)?,
            fmt_json_f64(self.chunk.spread, 4)?,
            fmt_json_f64(self.rtfx, 2)?,
            fmt_json_f64(self.mel.median_ms, 4)?,
            fmt_json_f64(self.mel.min_ms, 4)?,
            fmt_json_f64(self.mel.max_ms, 4)?,
            fmt_json_f64(self.mel.spread, 4)?,
            fmt_json_f64(self.enc.median_ms, 4)?,
            fmt_json_f64(self.enc.min_ms, 4)?,
            fmt_json_f64(self.enc.max_ms, 4)?,
            fmt_json_f64(self.enc.spread, 4)?,
            fmt_json_f64(self.dec.median_ms, 4)?,
            fmt_json_f64(self.dec.min_ms, 4)?,
            fmt_json_f64(self.dec.max_ms, 4)?,
            fmt_json_f64(self.dec.spread, 4)?,
            self.tokens_generated,
            self.hit_eos,
            json_escape(&self.transcript),
            wer_json,
            parity_json,
            self.iters,
            self.warmup,
        ))
    }

    fn summary_line(&self) -> String {
        let wer_str = match self.wer {
            Some(w) => format!(" wer={w:.4}"),
            None => String::new(),
        };
        format!(
            "{:<15} {:<5} {:>7.1} MiB | mel {:>5.2}ms ({:.2}x) | enc {:>7.2}ms [{:.2}..{:.2}] ({:.2}x) | \
             dec/tok {:>6.2}ms [{:.2}..{:.2}] ({:.2}x) | 30s({}t) {:>7.2}ms [{:.2}..{:.2}] ({:.2}x, {:>5.1}x RT){}",
            self.model_name,
            self.precision.as_str(),
            self.weight_mib,
            self.mel.median_ms,
            self.mel.spread,
            self.enc.median_ms,
            self.enc.min_ms,
            self.enc.max_ms,
            self.enc.spread,
            self.dec.median_ms,
            self.dec.min_ms,
            self.dec.max_ms,
            self.dec.spread,
            self.tokens_generated,
            self.chunk.median_ms,
            self.chunk.min_ms,
            self.chunk.max_ms,
            self.chunk.spread,
            self.rtfx,
            wer_str,
        )
    }
}

struct BenchContext<'a> {
    rt: &'a Arc<GpuRuntime>,
    args: &'a CliArgs,
    git_sha: &'a str,
    padded_pcm: &'a [f32],
    reference_text: Option<&'a str>,
}

fn check_stage_spread(label: &str, st: &Stats, limit: Option<f64>) -> Result<(), BenchError> {
    if let Some(max_s) = limit {
        if st.spread > max_s {
            return Err(BenchError::Drift(format!(
                "{label}: spread {:.3}x ({:.2}..{:.2} ms) exceeds --max-spread {max_s:.3}x",
                st.spread, st.min_ms, st.max_ms
            )));
        }
    }
    Ok(())
}

fn bench_model(
    ctx: &BenchContext<'_>,
    model: &WhisperModel,
    model_name: &str,
    precision: WhisperPrecision,
    checkpoint_mode: &'static str,
    audio_mode: &'static str,
) -> Result<BenchRow, BenchError> {
    let cfg = model.config();
    let weight_mib = model.weight_bytes() as f64 / (1024.0 * 1024.0);
    let (prompt, eot) = build_prompt_and_eot(model, cfg, ctx.args.language.as_deref()).map_err(BenchError::Run)?;

    // Pre-timing sanity + parity + WER gate (fail closed before emitting any timing).
    let mel_check = model
        .compute_log_mel_gpu(ctx.padded_pcm, N_FRAMES as u32)
        .map_err(BenchError::Run)?;
    let enc_check = model
        .encode_mel_gpu(&mel_check, N_FRAMES as u32)
        .map_err(BenchError::Run)?;
    let hidden_check = enc_check.read_hidden_f32().map_err(BenchError::Run)?;
    if hidden_check.iter().any(|v| !v.is_finite()) || hidden_check.iter().all(|&v| v == 0.0) {
        return Err(BenchError::Run(format!(
            "{model_name}/{}: encoder hidden states invalid",
            precision.as_str()
        )));
    }

    let mut sess = model.new_decoder_session().map_err(BenchError::Run)?;
    let decoded = greedy_decode_chunk(model, &mut sess, &enc_check, &prompt, eot, ctx.args.max_tokens, true)
        .map_err(BenchError::Run)?;

    if let Some(dump_dir) = &ctx.args.dump_parity {
        std::fs::create_dir_all(dump_dir)
            .map_err(|e| BenchError::Run(format!("creating {}: {e}", dump_dir.display())))?;
        let enc_shape = [enc_check.t_enc as usize, cfg.d_model as usize];
        write_npy_f32(&dump_dir.join("encoder_hidden.npy"), &enc_shape, &hidden_check).map_err(BenchError::Run)?;
        write_npy_f32(
            &dump_dir.join("decoder_logits_step0.npy"),
            &[decoded.step0_logits.len()],
            &decoded.step0_logits,
        )
        .map_err(BenchError::Run)?;
        let tok_list: Vec<String> = decoded.tokens.iter().map(u32::to_string).collect();
        let meta = format!(
            "{{\n  \"model\": {},\n  \"precision\": {},\n  \"git_sha\": {},\n  \"tokens\": [{}],\n  \"hit_eos\": {},\n  \"transcript\": {}\n}}\n",
            json_escape(model_name),
            json_escape(precision.as_str()),
            json_escape(ctx.git_sha),
            tok_list.join(", "),
            decoded.hit_eos,
            json_escape(&decoded.transcript),
        );
        std::fs::write(dump_dir.join("tessl_parity.json"), meta)
            .map_err(|e| BenchError::Run(format!("writing tessl_parity.json: {e}")))?;
    }

    let bounds = parity_bounds_for(precision);
    let mut parity_passed: Option<bool> = None;
    let mut ref_transcript_from_parity: Option<String> = None;

    if let Some(ref_dir) = &ctx.args.check_parity {
        let ref_enc = read_npy(&ref_dir.join("ref_encoder_hidden.npy"))
            .map_err(BenchError::Run)?
            .data_f32
            .ok_or_else(|| BenchError::Run("ref_encoder_hidden.npy is not f32".into()))?;
        let ref_logits = read_npy(&ref_dir.join("ref_decoder_logits_step0.npy"))
            .map_err(BenchError::Run)?
            .data_f32
            .ok_or_else(|| BenchError::Run("ref_decoder_logits_step0.npy is not f32".into()))?;
        let enc_rep = check_tensor_parity("encoder_hidden", &ref_enc, &hidden_check, bounds.max_rel_err, false)
            .map_err(BenchError::Run)?;
        let log_rep = check_tensor_parity(
            "decoder_logits_step0",
            &ref_logits,
            &decoded.step0_logits,
            bounds.max_rel_err,
            bounds.require_argmax_match,
        )
        .map_err(BenchError::Run)?;
        eprintln!(
            "bench_whisper: parity ok ({model_name}/{}) enc_rel={:.3e} (abs={:.3e}) logits_rel={:.3e} (abs={:.3e})",
            precision.as_str(),
            enc_rep.max_rel_err,
            enc_rep.max_abs_err,
            log_rep.max_rel_err,
            log_rep.max_abs_err,
        );
        ref_transcript_from_parity = read_ref_transcript(ref_dir).map_err(BenchError::Run)?;
        parity_passed = Some(true);
    }

    let effective_ref_text = ctx.reference_text.or(ref_transcript_from_parity.as_deref());
    let wer = if let Some(ref_text) = effective_ref_text {
        let w = word_error_rate(ref_text, &decoded.transcript);
        let max_w = ctx.args.max_wer.unwrap_or(bounds.default_max_wer);
        if w > max_w {
            return Err(BenchError::Run(format!(
                "{model_name}/{}: WER {w:.4} exceeds limit {max_w:.4} (ref={ref_text:?}, got={:?})",
                precision.as_str(),
                decoded.transcript
            )));
        }
        Some(w)
    } else {
        None
    };

    drop(enc_check);
    drop(mel_check);

    let warmup = ctx.args.warmup;
    let iters = ctx.args.iters;

    // 1. GPU log-mel (30s = 3000 frames).
    let mut mel_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let t0 = Instant::now();
        let mel = model
            .compute_log_mel_gpu(ctx.padded_pcm, N_FRAMES as u32)
            .map_err(BenchError::Run)?;
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        drop(mel);
        if r >= warmup {
            mel_samples.push(dt);
        }
    }
    let mel_st = summarize(mel_samples).map_err(BenchError::Run)?;

    // 2. Full 30s audio encoder + cross-attention K/V precompute.
    let mel_gpu = model
        .compute_log_mel_gpu(ctx.padded_pcm, N_FRAMES as u32)
        .map_err(BenchError::Run)?;
    let mut enc_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let t0 = Instant::now();
        let enc = model
            .encode_mel_gpu(&mel_gpu, N_FRAMES as u32)
            .map_err(BenchError::Run)?;
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        drop(enc);
        if r >= warmup {
            enc_samples.push(dt);
        }
    }
    let enc_st = summarize(enc_samples).map_err(BenchError::Run)?;

    // 3. Real greedy autoregressive decoding (per-token latency).
    let enc = model
        .encode_mel_gpu(&mel_gpu, N_FRAMES as u32)
        .map_err(BenchError::Run)?;
    let mut dec_step_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let t0 = Instant::now();
        let dec = greedy_decode_chunk(model, &mut sess, &enc, &prompt, eot, ctx.args.max_tokens, false)
            .map_err(BenchError::Run)?;
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let denom = dec.tokens.len().max(1) as f64;
        let dt = (t0.elapsed().as_secs_f64() * 1e3) / denom;
        if r >= warmup {
            dec_step_samples.push(dt);
        }
    }
    let dec_st = summarize(dec_step_samples).map_err(BenchError::Run)?;

    // 4. End-to-end 30s chunk (mel + encoder + real greedy autoregressive decode).
    let mut chunk_samples = Vec::with_capacity(iters);
    for r in 0..warmup + iters {
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let t0 = Instant::now();
        let m = model
            .compute_log_mel_gpu(ctx.padded_pcm, N_FRAMES as u32)
            .map_err(BenchError::Run)?;
        let e = model.encode_mel_gpu(&m, N_FRAMES as u32).map_err(BenchError::Run)?;
        let _ = greedy_decode_chunk(model, &mut sess, &e, &prompt, eot, ctx.args.max_tokens, false)
            .map_err(BenchError::Run)?;
        ctx.rt.synchronize().map_err(BenchError::Run)?;
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        if r >= warmup {
            chunk_samples.push(dt);
        }
    }
    let chunk_st = summarize(chunk_samples).map_err(BenchError::Run)?;
    let rtfx = 30_000.0 / chunk_st.median_ms;

    check_stage_spread("mel", &mel_st, ctx.args.max_spread)?;
    check_stage_spread("encoder", &enc_st, ctx.args.max_spread)?;
    check_stage_spread("dec_per_tok", &dec_st, ctx.args.max_spread)?;
    check_stage_spread("chunk_30s", &chunk_st, ctx.args.max_spread)?;

    let workload = ctx
        .args
        .workload
        .clone()
        .unwrap_or_else(|| format!("{model_name}-{}", precision.as_str()));

    Ok(BenchRow {
        workload,
        model_name: model_name.to_string(),
        precision,
        checkpoint_mode,
        audio_mode,
        git_sha: ctx.git_sha.to_string(),
        device: ctx.rt.device_name().to_string(),
        weight_mib,
        mel: mel_st,
        enc: enc_st,
        dec: dec_st,
        chunk: chunk_st,
        rtfx,
        tokens_generated: decoded.tokens.len(),
        hit_eos: decoded.hit_eos,
        transcript: decoded.transcript,
        wer,
        parity_passed,
        iters,
        warmup,
    })
}

fn run(args: &CliArgs) -> Result<(), BenchError> {
    let rt = GpuRuntime::new_inference().map_err(BenchError::Run)?;
    let sha = git_sha();

    let (pcm, audio_mode) = match &args.audio {
        Some(path) => (load_audio_16k(path).map_err(BenchError::Run)?, "real"),
        None => (synthetic_pcm_30s(), "synthetic"),
    };
    let padded_pcm = prepare_chunk_padded_30s(&pcm, 0).map_err(BenchError::Run)?;

    let reference_owned = match (&args.reference_text, &args.reference_file) {
        (Some(t), None) => Some(t.clone()),
        (None, Some(path)) => Some(
            std::fs::read_to_string(path).map_err(|e| BenchError::Run(format!("reading {}: {e}", path.display())))?,
        ),
        _ => None,
    };

    let ctx = BenchContext {
        rt: &rt,
        args,
        git_sha: &sha,
        padded_pcm: &padded_pcm,
        reference_text: reference_owned.as_deref(),
    };

    eprintln!(
        "bench_whisper: device={} git_sha={sha} warmup={} iters={} max_tokens={} audio={audio_mode}",
        rt.device_name(),
        args.warmup,
        args.iters,
        args.max_tokens,
    );

    let mut rows = Vec::new();
    if let Some(model_dir) = &args.model {
        let model_name = model_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("checkpoint")
            .to_string();
        for &prec in &args.precisions {
            let model = WhisperModel::load(&rt, model_dir, prec).map_err(BenchError::Run)?;
            let row = bench_model(&ctx, &model, &model_name, prec, "real", audio_mode)?;
            eprintln!("{}", row.summary_line());
            rows.push(row);
        }
    } else {
        for (idx, name) in args.synthetic_models.iter().enumerate() {
            let cfg = config_for_name(name).map_err(BenchError::Run)?;
            let weights = WhisperHostWeights::synthetic(&cfg, 0x5748_4953 + idx as u64).map_err(BenchError::Run)?;
            for &prec in &args.precisions {
                let model = WhisperModel::from_weights(&rt, cfg.clone(), &weights, prec).map_err(BenchError::Run)?;
                let row = bench_model(&ctx, &model, name, prec, "synthetic", audio_mode)?;
                eprintln!("{}", row.summary_line());
                rows.push(row);
            }
        }
    }

    match args.format {
        OutputFormat::Json => {
            let encoded: Vec<String> = rows
                .iter()
                .map(BenchRow::to_json_object)
                .collect::<Result<_, _>>()
                .map_err(BenchError::Run)?;
            println!("[{}]", encoded.join(","));
        }
        OutputFormat::Table => {
            for row in &rows {
                println!("{}", row.summary_line());
            }
        }
    }
    Ok(())
}

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    match parse_args(&argv) {
        Ok(ParseOutcome::Help) => println!("{USAGE}"),
        Ok(ParseOutcome::Run(args)) => {
            if let Err(err) = run(&args) {
                match err {
                    BenchError::Drift(msg) => {
                        eprintln!("bench_whisper: drift gate failed: {msg}");
                        std::process::exit(3);
                    }
                    BenchError::Run(msg) => {
                        eprintln!("bench_whisper: {msg}");
                        std::process::exit(1);
                    }
                }
            }
        }
        Err(e) => {
            eprintln!("bench_whisper: {e}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        argmax_f32, check_stage_spread, check_tensor_parity, json_escape, parse_args, summarize, word_error_rate,
        BenchRow, OutputFormat, ParseOutcome, Stats,
    };
    use tessl::whisper::WhisperPrecision;

    fn strs(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn cli_parses_model_audio_and_gate_flags() {
        let out = parse_args(&strs(&[
            "--model",
            "/tmp/whisper-tiny",
            "--audio",
            "/tmp/speech.wav",
            "--precision",
            "bf16",
            "--max-tokens",
            "128",
            "--warmup",
            "1",
            "--iters",
            "3",
            "--workload",
            "whisper-30s",
            "--check-parity",
            "/tmp/ref",
            "--max-wer",
            "0.02",
            "--max-spread",
            "1.25",
        ]))
        .unwrap();
        let ParseOutcome::Run(args) = out else {
            panic!("expected Run");
        };
        assert_eq!(args.model.unwrap().to_str(), Some("/tmp/whisper-tiny"));
        assert_eq!(args.audio.unwrap().to_str(), Some("/tmp/speech.wav"));
        assert_eq!(args.precisions, vec![WhisperPrecision::Bf16]);
        assert_eq!(args.language.as_deref(), Some("en"));
        assert_eq!(args.max_tokens, 128);
        assert_eq!(args.warmup, 1);
        assert_eq!(args.iters, 3);
        assert_eq!(args.workload.as_deref(), Some("whisper-30s"));
        assert_eq!(args.max_wer, Some(0.02));
        assert_eq!(args.max_spread, Some(1.25));
        assert_eq!(args.format, OutputFormat::Json);
    }

    #[test]
    fn cli_refuses_invalid_spread_and_wer_bounds() {
        assert!(parse_args(&strs(&["--max-spread", "1.5"])).is_err());
        assert!(parse_args(&strs(&["--max-spread", "0.9"])).is_err());
        assert!(parse_args(&strs(&["--max-wer", "-0.1"])).is_err());
        assert!(parse_args(&strs(&["--max-wer", "1.2"])).is_err());
        assert!(parse_args(&strs(&["--reference-text", "hi", "--reference-file", "/tmp/a"])).is_err());
        assert!(parse_args(&strs(&["--unknown-flag"])).is_err());
    }

    #[test]
    fn argmax_picks_largest_and_refuses_nonfinite() {
        assert_eq!(argmax_f32(&[-2.0, 0.5, 3.25, 3.25]).unwrap(), 2);
        assert!(argmax_f32(&[]).is_err());
        assert!(argmax_f32(&[1.0, f32::NAN, 2.0]).is_err());
        assert!(argmax_f32(&[1.0, f32::INFINITY]).is_err());
    }

    #[test]
    fn wer_handles_normalization_and_edits() {
        assert_eq!(word_error_rate("Hello, World!", "hello world"), 0.0);
        assert!((word_error_rate("the cat sat on the mat", "the dog sat on mat") - (2.0 / 6.0)).abs() < 1e-12);
        assert_eq!(word_error_rate("", ""), 0.0);
        assert_eq!(word_error_rate("", "extra"), 1.0);
    }

    #[test]
    fn tensor_parity_accepts_within_bound_and_refuses_drift_or_argmax_flip() {
        let r = [1.0f32, 2.0, 4.0, 0.5];
        let ok = [1.0001f32, 2.0001, 4.0002, 0.5];
        let rep = check_tensor_parity("logits", &r, &ok, 1e-3, true).unwrap();
        assert!(rep.max_rel_err < 1e-3);

        let drifted = [1.0f32, 2.0, 4.1, 0.5];
        assert!(check_tensor_parity("logits", &r, &drifted, 1e-3, true).is_err());

        let flipped = [1.0f32, 4.001, 4.0, 0.5];
        assert!(check_tensor_parity("logits", &r, &flipped, 0.6, true).is_err());

        let nan = [1.0f32, f32::NAN, 4.0, 0.5];
        assert!(check_tensor_parity("logits", &r, &nan, 1.0, false).is_err());
    }

    #[test]
    fn summarize_and_spread_gate() {
        let st = summarize(vec![10.0, 12.0, 11.0]).unwrap();
        assert_eq!(st.min_ms, 10.0);
        assert_eq!(st.median_ms, 11.0);
        assert_eq!(st.max_ms, 12.0);
        assert!((st.spread - 1.2).abs() < 1e-12);
        assert!(check_stage_spread("enc", &st, Some(1.25)).is_ok());
        assert!(check_stage_spread("enc", &st, Some(1.15)).is_err());
        assert!(summarize(vec![]).is_err());
        assert!(summarize(vec![0.0, 1.0]).is_err());
        assert!(summarize(vec![f64::NAN]).is_err());
    }

    #[test]
    fn json_row_escapes_transcript_and_includes_sha_and_spreads() {
        let st = Stats {
            median_ms: 100.0,
            min_ms: 95.0,
            max_ms: 105.0,
            spread: 105.0 / 95.0,
        };
        let row = BenchRow {
            workload: "whisper-30s".into(),
            model_name: "whisper-tiny".into(),
            precision: WhisperPrecision::Bf16,
            checkpoint_mode: "real",
            audio_mode: "real",
            git_sha: "abc123def456".into(),
            device: "Apple M5 Pro".into(),
            weight_mib: 149.6,
            mel: st,
            enc: st,
            dec: st,
            chunk: st,
            rtfx: 300.0,
            tokens_generated: 42,
            hit_eos: true,
            transcript: "hello \"world\"\nline2".into(),
            wer: Some(0.0),
            parity_passed: Some(true),
            iters: 5,
            warmup: 2,
        };
        let s = row.to_json_object().unwrap();
        assert!(!s.contains('\n'), "JSON row must stay single-line for bench_paired");
        assert!(s.contains("\"git_sha\":\"abc123def456\""));
        assert!(s.contains("\"chunk_spread\":"));
        assert!(s.contains("\"enc_spread\":"));
        assert!(s.contains("\"transcript\":\"hello \\\"world\\\"\\nline2\""));
        assert_eq!(json_escape("a\\b"), "\"a\\\\b\"");
    }
}
