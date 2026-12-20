//! Shared stage-ablation profiling harness for EmbedGemma2 text and vision profilers.
//!
//! Included via `#[path = "common/embedgemma2_profile.rs"] mod embedgemma2_profile;`
//! by binaries that also declare `mod common;`. Keeps `src/bin/common/mod.rs` free of
//! `tessl` library imports while sharing weight helpers, variant registration,
//! interleaved contention-gated sampling, report table formatting, and JSON emitters.

use std::fmt::Write as _;
use std::sync::Arc;
use std::time::Instant;

use tessl::safetensors::SafeTensors;
use tessl::tensor::{GpuBuffer, Tensor};
use tessl::GpuRuntime;

use super::common::{clean_or_all, gated, gpu_utilization, jarr, jbools, jnum, jstr, median_of, min_of, round_order};

// ---------------------------------------------------------------------------
// Weight & tensor helpers
// ---------------------------------------------------------------------------

pub fn norm_buf(
    rt: &Arc<GpuRuntime>,
    st: &SafeTensors,
    prefix: &str,
    name: &str,
    dim: usize,
) -> Result<GpuBuffer, String> {
    let (shape, data) = st.read_f32_widened(&format!("{prefix}{name}"))?;
    if shape != [dim as u64] {
        return Err(format!("{name}: shape {shape:?}, expected [{dim}]"));
    }
    let b = rt.alloc_buffer_hot(dim.max(1) * 4)?;
    b.try_write_f32(&data)?;
    Ok(b)
}

fn pack_parts<T: Copy>(
    parts: &[(String, usize)],
    inf: usize,
    total: usize,
    dst: &mut [T],
    mut read: impl FnMut(&str) -> Result<(Vec<u64>, Vec<T>), String>,
) -> Result<(), String> {
    let mut col0 = 0;
    for (name, out) in parts {
        let (shape, w) = read(name)?;
        if shape != [*out as u64, inf as u64] {
            return Err(format!("{name}: shape {shape:?}, expected [{out}, {inf}]"));
        }
        for o in 0..*out {
            for i in 0..inf {
                dst[i * total + col0 + o] = w[o * inf + i];
            }
        }
        col0 += out;
    }
    Ok(())
}

/// `nn.Linear` weights `[out_i, in]` packed side by side into `[in, sum(out_i)]`,
/// widened to f32, or kept as the checkpoint stores them (bf16) with `bf16`.
pub fn pack_linear(
    rt: &Arc<GpuRuntime>,
    st: &SafeTensors,
    prefix: &str,
    parts: &[(String, usize)],
    inf: usize,
    bf16: bool,
) -> Result<Tensor, String> {
    let total: usize = parts.iter().map(|p| p.1).sum();
    if bf16 {
        let t = rt.alloc_tensor_bf16_hot(&[inf, total])?;
        pack_parts(parts, inf, total, &mut t.buffer.try_contents_u16()?, |name| {
            Ok(st.read_bf16_bits(&format!("{prefix}{name}"))?)
        })?;
        Ok(t)
    } else {
        let t = rt.alloc_tensor_f32_hot(&[inf, total])?;
        pack_parts(parts, inf, total, &mut t.buffer.try_contents_f32()?, |name| {
            Ok(st.read_f32_widened(&format!("{prefix}{name}"))?)
        })?;
        Ok(t)
    }
}

pub fn view(t: &Tensor, rows: u32, cols: u32) -> Result<Tensor, String> {
    t.try_view(&[rows as usize, cols as usize], 0)
}

/// `reps` calls queued, one wait: `(total ms per call, host encode ms per call)`.
pub fn timed_reps(
    rt: &Arc<GpuRuntime>,
    reps: usize,
    mut run: impl FnMut() -> Result<(), String>,
) -> Result<(f64, f64), String> {
    let t0 = Instant::now();
    for _ in 0..reps {
        run()?;
    }
    let enc = t0.elapsed();
    rt.synchronize()?;
    let tot = t0.elapsed();
    Ok((
        tot.as_secs_f64() * 1e3 / reps as f64,
        enc.as_secs_f64() * 1e3 / reps as f64,
    ))
}

// ---------------------------------------------------------------------------
// Cost model
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Cost {
    pub flops: f64,
    /// A lower bound on bytes moved: each operand read or written once.
    pub bytes: f64,
}

/// `eb`: bytes an operand element takes (4.0 for f32, or 2.0 under bf16); the output is f32.
pub fn gemm_cost(m: usize, k: usize, n: usize, count: usize, eb: f64) -> Cost {
    Cost {
        flops: 2.0 * m as f64 * k as f64 * n as f64 * count as f64,
        bytes: (eb * (k * n + m * k) as f64 + 4.0 * (m * n) as f64) * count as f64,
    }
}

// ---------------------------------------------------------------------------
// Stage ablation runner
// ---------------------------------------------------------------------------

pub struct Variant {
    pub name: String,
    /// Class index for `only:`/`skip:` variants.
    pub class: Option<usize>,
    pub kind: &'static str,
    pub mask: u32,
    /// The samples the statistics use: those taken with no other tessl GPU
    /// process running (every kept sample when none was clean).
    pub samples_ms: Vec<f64>,
    pub enc_ms: Vec<f64>,
    /// Every kept sample, with whether another tessl GPU process was seen
    /// before or after it.
    pub raw_ms: Vec<f64>,
    pub raw_enc_ms: Vec<f64>,
    pub contended: Vec<bool>,
    /// Samples thrown away and retaken because another process appeared.
    pub resampled: usize,
    pub dispatches: usize,
}

pub struct ExtraVariant {
    pub name: &'static str,
    pub kind: &'static str,
    pub mask: u32,
}

pub struct StageProfileConfig<'a> {
    pub class_names: &'a [&'a str],
    pub with_skip: bool,
    pub rounds: usize,
    pub probe_target_ms: f64,
    pub max_reps: usize,
    pub extra_variants: &'a [ExtraVariant],
}

pub struct StageProfileResult {
    pub variants: Vec<Variant>,
    pub dispatch_full: usize,
    pub reps: usize,
    pub encode_samples: Vec<f64>,
    pub encode_raw: Vec<f64>,
    pub encode_contended: Vec<bool>,
    pub n_contended: usize,
    pub n_samples: usize,
    pub n_resampled: usize,
    pub util_end: String,
}

impl StageProfileResult {
    pub fn full_min(&self) -> f64 {
        min_of(&self.variants[0].samples_ms)
    }

    pub fn full_median(&self) -> f64 {
        median_of(&self.variants[0].samples_ms)
    }

    pub fn full_enc_min(&self) -> f64 {
        min_of(&self.variants[0].enc_ms)
    }

    pub fn none_min(&self) -> f64 {
        min_of(&self.variants[1].samples_ms)
    }

    pub fn encode_min(&self) -> f64 {
        min_of(&self.encode_samples)
    }
}

pub fn run_stage_profile(
    rt: &Arc<GpuRuntime>,
    cfg: &StageProfileConfig<'_>,
    on_probe: impl FnOnce(usize, usize, f64),
    mut run_mask: impl FnMut(u32) -> Result<(), String>,
    mut run_extra: impl FnMut(&str) -> Result<(f64, f64), String>,
    mut run_baseline: impl FnMut() -> Result<(), String>,
) -> Result<StageProfileResult, String> {
    assert!(cfg.class_names.len() < 32, "stage mask supports up to 31 classes");
    let all_mask = (1u32 << cfg.class_names.len()) - 1;

    let mut variants: Vec<Variant> = Vec::new();
    let mut mk = |name: String, class: Option<usize>, kind: &'static str, mask: u32| -> Result<(), String> {
        rt.synchronize()?;
        rt.take_dispatch_count();
        run_mask(mask)?;
        rt.synchronize()?;
        let dispatches = rt.take_dispatch_count();
        variants.push(Variant {
            name,
            class,
            kind,
            mask,
            samples_ms: Vec::new(),
            enc_ms: Vec::new(),
            raw_ms: Vec::new(),
            raw_enc_ms: Vec::new(),
            contended: Vec::new(),
            resampled: 0,
            dispatches,
        });
        Ok(())
    };
    mk("full".into(), None, "full", all_mask)?;
    mk("none".into(), None, "none", 0)?;
    for extra in cfg.extra_variants {
        mk(extra.name.into(), None, extra.kind, extra.mask)?;
    }
    for (c, nm) in cfg.class_names.iter().enumerate() {
        mk(format!("only:{nm}"), Some(c), "only", 1u32 << c)?;
        if cfg.with_skip {
            mk(format!("skip:{nm}"), Some(c), "skip", all_mask & !(1u32 << c))?;
        }
    }
    let dispatch_full = variants[0].dispatches;

    let probe = {
        timed_reps(rt, 1, || run_mask(all_mask))?;
        timed_reps(rt, 1, || run_mask(all_mask))?.0
    };
    let reps = ((cfg.probe_target_ms / probe).ceil() as usize)
        .clamp(1, cfg.max_reps)
        .min((8000 / dispatch_full.max(1)).max(1));
    on_probe(dispatch_full, reps, probe);

    let n_var = variants.len() + 1; // + baseline encode / encode_images
    for v in &variants {
        timed_reps(rt, reps.min(2), || run_mask(v.mask))?;
    }
    run_baseline()?;
    let mut encode_raw = Vec::with_capacity(cfg.rounds);
    let mut encode_contended = Vec::with_capacity(cfg.rounds);
    let extra_end = 2 + cfg.extra_variants.len();
    for round in 0..cfg.rounds {
        for i in round_order(round, n_var) {
            if i == variants.len() {
                let (ms, contended, _) = gated(|| {
                    let t0 = Instant::now();
                    run_baseline()?;
                    Ok(t0.elapsed().as_secs_f64() * 1e3)
                })?;
                encode_raw.push(ms);
                encode_contended.push(contended);
            } else {
                let (mask, kind) = (variants[i].mask, variants[i].kind);
                let is_extra = (2..extra_end).contains(&i);
                let ((tot, enc), contended, retakes) = gated(|| {
                    if is_extra {
                        run_extra(kind)
                    } else {
                        timed_reps(rt, reps, || run_mask(mask))
                    }
                })?;
                let v = &mut variants[i];
                v.raw_ms.push(tot);
                v.raw_enc_ms.push(enc);
                v.contended.push(contended);
                v.resampled += retakes;
            }
        }
    }
    for v in &mut variants {
        v.samples_ms = clean_or_all(&v.raw_ms, &v.contended);
        v.enc_ms = clean_or_all(&v.raw_enc_ms, &v.contended);
    }
    let encode_samples = clean_or_all(&encode_raw, &encode_contended);
    let n_contended: usize = variants
        .iter()
        .map(|v| v.contended.iter().filter(|&&c| c).count())
        .sum();
    let n_samples: usize = variants.iter().map(|v| v.contended.len()).sum();
    let n_resampled: usize = variants.iter().map(|v| v.resampled).sum();
    let util_end = gpu_utilization();

    Ok(StageProfileResult {
        variants,
        dispatch_full,
        reps,
        encode_samples,
        encode_raw,
        encode_contended,
        n_contended,
        n_samples,
        n_resampled,
        util_end,
    })
}

// ---------------------------------------------------------------------------
// Report table
// ---------------------------------------------------------------------------

pub struct ReportConfig<'a> {
    pub header_lines: &'a [String],
    pub class_width: usize,
    pub filter_zero_dispatch: bool,
    pub util_start: &'a str,
}

pub fn format_report(
    result: &StageProfileResult,
    class_names: &[&str],
    costs: &[Cost],
    cfg: &ReportConfig<'_>,
) -> String {
    let variants = &result.variants;
    let full = result.full_min();
    let w = cfg.class_width;
    let mut out = String::new();
    for line in cfg.header_lines {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(
        out,
        "   {:<w$} {:>5} {:>9} {:>6} {:>10} {:>6} {:>9} {:>8} {:>8}",
        "class", "disp", "only ms", "%full", "full-skip", "%full", "us/disp", "GB/s", "TFLOP/s"
    );
    let find_var = |kind: &str, c: usize| variants.iter().find(|v| v.kind == kind && v.class == Some(c));
    let mut order: Vec<usize> = if cfg.filter_zero_dispatch {
        (0..class_names.len())
            .filter(|&c| find_var("only", c).map_or(0, |v| v.dispatches) > 0)
            .collect()
    } else {
        (0..class_names.len()).collect()
    };
    let only_ms = |c: usize| min_of(&find_var("only", c).unwrap().samples_ms);
    order.sort_by(|&x, &y| only_ms(y).total_cmp(&only_ms(x)));
    let (mut sum_only, mut sum_marg) = (0.0, 0.0);
    for &c in &order {
        let v = find_var("only", c).unwrap();
        let o = min_of(&v.samples_ms);
        sum_only += o;
        let marg = find_var("skip", c).map(|s| full - min_of(&s.samples_ms));
        sum_marg += marg.unwrap_or(0.0);
        let work = costs[c];
        let gbs = if o > 0.0 { work.bytes / (o * 1e-3) / 1e9 } else { 0.0 };
        let tf = if work.flops > 0.0 {
            work.flops / (o * 1e-3) / 1e12
        } else {
            0.0
        };
        let _ = writeln!(
            out,
            "   {:<w$} {:>5} {:>9.3} {:>5.1}% {:>10} {:>6} {:>9.2} {:>8.0} {:>8}",
            class_names[c],
            v.dispatches,
            o,
            100.0 * o / full,
            marg.map_or("-".to_string(), |m| format!("{m:.3}")),
            marg.map_or("-".to_string(), |m| format!("{:.1}%", 100.0 * m / full)),
            1e3 * o / v.dispatches.max(1) as f64,
            gbs,
            if tf > 0.0 { format!("{tf:.2}") } else { "-".into() }
        );
    }
    let marg_note = if variants.iter().any(|v| v.kind == "skip") {
        format!(
            "sum(full-skip) {sum_marg:.3} ms = {:.1}% of full",
            100.0 * sum_marg / full
        )
    } else {
        "no skip variants (PROFILE_SKIP=0)".to_string()
    };
    let _ = writeln!(
        out,
        "   sum(only) {sum_only:.3} ms = {:.1}% of full; {marg_note}; gpu util {}% -> {}%",
        100.0 * sum_only / full,
        cfg.util_start,
        result.util_end
    );
    let _ = writeln!(
        out,
        "   samples: {} kept, {} with another tessl GPU process seen (statistics use the clean ones), {} retaken",
        result.n_samples, result.n_contended, result.n_resampled
    );
    out
}

pub fn print_report(result: &StageProfileResult, class_names: &[&str], costs: &[Cost], cfg: &ReportConfig<'_>) {
    print!("{}", format_report(result, class_names, costs, cfg));
}

// ---------------------------------------------------------------------------
// JSON serialization
// ---------------------------------------------------------------------------

pub fn var_json(variants: &[Variant], suffix: &str) -> Vec<String> {
    variants
        .iter()
        .map(|v| {
            format!(
                "{{\"name\":{},\"kind\":{},\"class\":{},\"mask\":{},\"dispatches\":{},\"ms_{suffix}\":{},\"host_encode_ms_{suffix}\":{},\"ms_min\":{},\"raw_ms_{suffix}\":{},\"contended\":{},\"resampled\":{}}}",
                jstr(&v.name),
                jstr(v.kind),
                v.class.map_or("null".to_string(), |c| c.to_string()),
                v.mask,
                v.dispatches,
                jarr(&v.samples_ms),
                jarr(&v.enc_ms),
                jnum(min_of(&v.samples_ms)),
                jarr(&v.raw_ms),
                jbools(&v.contended),
                v.resampled
            )
        })
        .collect()
}

pub fn cost_json(class_names: &[&str], costs: &[Cost]) -> Vec<String> {
    class_names
        .iter()
        .zip(costs)
        .map(|(&name, cost)| {
            format!(
                "{{\"class\":{},\"flops\":{:.0},\"bytes_min\":{:.0}}}",
                jstr(name),
                cost.flops,
                cost.bytes
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{cost_json, format_report, gemm_cost, var_json, Cost, ReportConfig, StageProfileResult, Variant};

    fn sample_variant(
        name: &str,
        class: Option<usize>,
        kind: &'static str,
        mask: u32,
        samples_ms: Vec<f64>,
        dispatches: usize,
    ) -> Variant {
        let n = samples_ms.len();
        Variant {
            name: name.to_string(),
            class,
            kind,
            mask,
            enc_ms: vec![0.1; n],
            raw_ms: samples_ms.clone(),
            raw_enc_ms: vec![0.1; n],
            contended: vec![false; n],
            samples_ms,
            resampled: 0,
            dispatches,
        }
    }

    #[test]
    fn gemm_cost_f32_and_bf16() {
        let f32_cost = gemm_cost(16, 32, 64, 3, 4.0);
        assert_eq!(f32_cost.flops, 2.0 * 16.0 * 32.0 * 64.0 * 3.0);
        assert_eq!(f32_cost.bytes, 4.0 * (32 * 64 + 16 * 32 + 16 * 64) as f64 * 3.0);

        let bf16_cost = gemm_cost(16, 32, 64, 3, 2.0);
        assert_eq!(bf16_cost.flops, f32_cost.flops);
        assert_eq!(
            bf16_cost.bytes,
            (2.0 * (32 * 64 + 16 * 32) as f64 + 4.0 * (16 * 64) as f64) * 3.0
        );
    }

    #[test]
    fn var_json_preserves_per_forward_and_per_call_keys() {
        let variants = vec![
            sample_variant("full", None, "full", 3, vec![10.5, 10.0], 42),
            sample_variant("only:qkv", Some(0), "only", 1, vec![4.25], 16),
        ];

        let text_json = var_json(&variants, "per_forward");
        assert_eq!(text_json.len(), 2);
        assert_eq!(
            text_json[0],
            "{\"name\":\"full\",\"kind\":\"full\",\"class\":null,\"mask\":3,\"dispatches\":42,\"ms_per_forward\":[10.500000,10.000000],\"host_encode_ms_per_forward\":[0.100000,0.100000],\"ms_min\":10.000000,\"raw_ms_per_forward\":[10.500000,10.000000],\"contended\":[false,false],\"resampled\":0}"
        );
        assert!(text_json[1].contains("\"class\":0"));

        let vision_json = var_json(&variants, "per_call");
        assert_eq!(
            vision_json[0],
            "{\"name\":\"full\",\"kind\":\"full\",\"class\":null,\"mask\":3,\"dispatches\":42,\"ms_per_call\":[10.500000,10.000000],\"host_encode_ms_per_call\":[0.100000,0.100000],\"ms_min\":10.000000,\"raw_ms_per_call\":[10.500000,10.000000],\"contended\":[false,false],\"resampled\":0}"
        );
    }

    #[test]
    fn cost_json_formats_classes_and_costs() {
        let names = ["qkv GEMM", "rms_norm"];
        let costs = [
            Cost {
                flops: 123456.0,
                bytes: 7890.0,
            },
            Cost {
                flops: 0.0,
                bytes: 4096.0,
            },
        ];
        assert_eq!(
            cost_json(&names, &costs),
            vec![
                "{\"class\":\"qkv GEMM\",\"flops\":123456,\"bytes_min\":7890}".to_string(),
                "{\"class\":\"rms_norm\",\"flops\":0,\"bytes_min\":4096}".to_string(),
            ]
        );
    }

    #[test]
    fn format_report_filters_zero_dispatch_only_when_enabled() {
        let names = ["qkv GEMM", "attn output cast f32->bf16", "rms_norm"];
        let costs = [
            gemm_cost(64, 64, 64, 1, 4.0),
            Cost {
                flops: 0.0,
                bytes: 1024.0,
            },
            Cost {
                flops: 0.0,
                bytes: 2048.0,
            },
        ];
        let result = StageProfileResult {
            variants: vec![
                sample_variant("full", None, "full", 7, vec![10.0], 20),
                sample_variant("none", None, "none", 0, vec![0.1], 0),
                sample_variant("only:qkv GEMM", Some(0), "only", 1, vec![6.0], 10),
                sample_variant("only:attn output cast f32->bf16", Some(1), "only", 2, vec![0.05], 0),
                sample_variant("only:rms_norm", Some(2), "only", 4, vec![2.0], 10),
            ],
            dispatch_full: 20,
            reps: 2,
            encode_samples: vec![11.0],
            encode_raw: vec![11.0],
            encode_contended: vec![false],
            n_contended: 0,
            n_samples: 5,
            n_resampled: 0,
            util_end: "12".into(),
        };
        let headers = vec!["== header".to_string()];
        let run = |width, filter| {
            format_report(
                &result,
                &names,
                &costs,
                &ReportConfig {
                    header_lines: &headers,
                    class_width: width,
                    filter_zero_dispatch: filter,
                    util_start: "5",
                },
            )
        };
        let filtered = run(38, true);
        assert!(!filtered.contains("attn output cast f32->bf16"));
        assert!(filtered.find("qkv GEMM").unwrap() < filtered.find("rms_norm").unwrap());
        assert!(filtered.contains("no skip variants (PROFILE_SKIP=0)"));
        assert!(filtered.contains("gpu util 5% -> 12%"));
        assert!(run(34, false).contains("attn output cast f32->bf16"));
    }
}
