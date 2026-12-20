// Shared overflow- and underflow-safe rescaling helpers for Metal
// normalization kernels across `tessl` and `ojas-metal`.
//
// Included by `ojas-metal/kernels/{gemma_ops,ojas_backend,ojas_vision,encoder_bwd}.metal`
// via `DEP_TESSL_KERNELS` (`-I`). Never compiled on its own; `tessl/build.rs`
// tracks all `.h` files under `kernels/`, and both `ojas-metal/build.rs`
// scripts list `norm_rescale.h` in `SHARED_HEADERS`.
//
// Design contract:
//   1. Zero-overhead fast path: normal finite sums of squares (`isfinite(ss) && ss > 0.0f`)
//      never execute an extra global memory pass.
//   2. Dual-trigger fallback: rescaling by `m = max(|v|)` (or `max(|d|)`) triggers
//      on BOTH overflow (`!isfinite(ss)`) and underflow (`ss == 0.0f` when `m > 0.0f`).
//   3. Fail-closed non-finite handling: `NaN` and `Inf` inputs propagate through
//      `tessl_norm_max_prop_nan` (avoiding IEEE `fmax(finite, NaN) == finite`) and
//      return `ok = false` so callers write quiet-NaN bits (`0x7fc00000u`) and
//      flag their `ST_OUT` status word.
//   4. Safe-math / fast-math lint compliance: never spells `NAN`, `INFINITY`,
//      `HUGE_VAL`, `MAXFLOAT`, or self-compares; uses `isnan`/`isfinite` and
//      `as_type<float>(TESSL_NORM_QNAN_BITS)`.
#ifndef TESSL_NORM_RESCALE_H
#define TESSL_NORM_RESCALE_H

#include <metal_stdlib>
using namespace metal;

#define TESSL_NORM_QNAN_BITS 0x7fc00000u

/// Round an f32 value to bfloat16 (round-to-nearest-even, quiet-NaN preserving).
static inline float tessl_norm_bf16(float v)
{
    const uint b = as_type<uint>(v);
    if ((b & 0x7fffffffu) > 0x7f800000u) {
        return as_type<float>((b | 0x00400000u) & 0xffff0000u);
    }
    return as_type<float>((b + (0x7fffu + ((b >> 16) & 1u))) & 0xffff0000u);
}

/// NaN-propagating maximum for magnitude scans. IEEE `max(finite, NaN)` can
/// return the finite operand, which would hide a NaN during `max(|v|)`; this
/// helper guarantees any NaN propagates to the final max.
static inline float tessl_norm_max_prop_nan(float a, float b)
{
    if (isnan(a) || isnan(b)) {
        return as_type<float>(TESSL_NORM_QNAN_BITS);
    }
    return max(a, b);
}

/// True when an unscaled sum of squares or variance requires `max(|v|)`
/// rescaling: either it overflowed / became non-finite (`!isfinite(ss)`), or
/// it underflowed to `0.0f` (which may be a nonzero small-magnitude row).
static inline bool tessl_norm_needs_rescale(float ss)
{
    return !isfinite(ss) || ss == 0.0f;
}

/// Scale `eps` into rescaled variance units `eps / m^2` without forming `m * m`.
static inline float tessl_norm_eps_scaled(float eps, float m)
{
    return precise::divide(precise::divide(eps, m), m);
}

/// Compute `1 / sqrt(var + eps)` with finiteness and positivity guards.
static inline float tessl_norm_rstd_from_var(float var, float eps, thread bool &ok)
{
    const float denom = var + eps;
    ok = isfinite(denom) && denom > 0.0f;
    if (!ok) {
        return 0.0f;
    }
    const float rstd = precise::divide(1.0f, precise::sqrt(denom));
    ok = isfinite(rstd);
    return ok ? rstd : 0.0f;
}

/// Compute rescaled inverse standard deviation `(rstd_u, out_scale)` from a
/// rescaled variance `var_u = mean((d / m)^2)` and scale `m = max(|d|)`.
///
/// - If `!isfinite(m)`: fails closed (`ok = false`, `out_scale = 1.0f`).
/// - If `m == 0.0f`: constant row (`var == 0`), returns unscaled `1 / sqrt(eps)`.
/// - If `unscaled_var == 0.0f && !isfinite(eps / m^2)`: `m^2 << eps` by >38
///   orders of magnitude so `var + eps == eps` in f32; returns unscaled `1 / sqrt(eps)`.
/// - Otherwise: returns `rstd_u = 1 / sqrt(var_u + eps / m^2)` with `out_scale = m`.
static inline float tessl_norm_rstd_rescaled(
    float var_u,
    float eps,
    float m,
    float unscaled_var,
    thread float &out_scale,
    thread bool &ok)
{
    if (!isfinite(m)) {
        out_scale = 1.0f;
        ok = false;
        return 0.0f;
    }
    if (m == 0.0f) {
        out_scale = 1.0f;
        return tessl_norm_rstd_from_var(0.0f, eps, ok);
    }
    const float eps_u = tessl_norm_eps_scaled(eps, m);
    if (isfinite(unscaled_var) && unscaled_var == 0.0f && !isfinite(eps_u)) {
        out_scale = 1.0f;
        return tessl_norm_rstd_from_var(0.0f, eps, ok);
    }
    if (!isfinite(var_u) || !isfinite(eps_u)) {
        out_scale = 1.0f;
        ok = false;
        return 0.0f;
    }
    const float rstd_u = tessl_norm_rstd_from_var(var_u, eps_u, ok);
    out_scale = ok ? m : 1.0f;
    return rstd_u;
}

/// Result of a serial row sum-of-squares reduction with overflow/underflow
/// rescaling.
struct TesslNormRescale {
    float sum_sq;
    float scale;
    bool scaled;
    bool ok;
};

/// Serial sum of squares over `x[0..dim]` in `f32` (`bf16_acc == 0u`) or
/// `bf16`-rounded accumulation (`bf16_acc != 0u`).
///
/// Fast path: normal finite `sum_sq > 0.0f` returns immediately with zero extra
/// memory passes (`scaled = false`, `scale = 1.0f`).
/// Fallback: on overflow (`!isfinite(sum_sq)`) or underflow (`sum_sq == 0.0f`),
/// scans `m = max(|x|)` with NaN propagation and rescales `u = x / m`.
static inline TesslNormRescale tessl_norm_sum_sq_serial(
    device const float *x,
    uint dim,
    uint bf16_acc)
{
    float sum_sq = 0.0f;
    if (bf16_acc != 0u) {
        for (uint c = 0u; c < dim; ++c) {
            const float v = tessl_norm_bf16(x[c]);
            sum_sq = tessl_norm_bf16(sum_sq + tessl_norm_bf16(v * v));
        }
    } else {
        for (uint c = 0u; c < dim; ++c) {
            const float v = x[c];
            sum_sq += v * v;
        }
    }
    if (!tessl_norm_needs_rescale(sum_sq)) {
        return { sum_sq, 1.0f, false, true };
    }
    float m = 0.0f;
    for (uint c = 0u; c < dim; ++c) {
        m = tessl_norm_max_prop_nan(m, fabs(x[c]));
    }
    if (!isfinite(m)) {
        return { 0.0f, 1.0f, false, false };
    }
    if (m == 0.0f) {
        return { 0.0f, 1.0f, false, true };
    }
    float sum_sq_u = 0.0f;
    if (bf16_acc != 0u) {
        for (uint c = 0u; c < dim; ++c) {
            const float u = tessl_norm_bf16(precise::divide(x[c], m));
            sum_sq_u = tessl_norm_bf16(sum_sq_u + tessl_norm_bf16(u * u));
        }
    } else {
        for (uint c = 0u; c < dim; ++c) {
            const float u = precise::divide(x[c], m);
            sum_sq_u += u * u;
        }
    }
    if (!isfinite(sum_sq_u)) {
        return { 0.0f, 1.0f, false, false };
    }
    return { sum_sq_u, m, true, true };
}

/// Result of a serial RMSNorm inverse-RMS reduction.
struct TesslRmsStats {
    float inv;
    float scale;
    bool scaled;
    bool ok;
};

/// Serial RMSNorm `inv = 1 / sqrt(mean(x^2) + eps)` with overflow and underflow
/// rescaling. When `scaled == true`, callers evaluate `x_norm = (x / scale) * inv`.
static inline TesslRmsStats tessl_norm_rms_rstd_serial(
    device const float *x,
    uint dim,
    float eps,
    uint bf16_acc)
{
    const TesslNormRescale ss = tessl_norm_sum_sq_serial(x, dim, bf16_acc);
    if (!ss.ok) {
        return { 0.0f, 1.0f, false, false };
    }
    const float fd = (float)dim;
    if (!ss.scaled) {
        bool ok = false;
        const float inv = tessl_norm_rstd_from_var(precise::divide(ss.sum_sq, fd), eps, ok);
        return { inv, 1.0f, false, ok };
    }
    const float eps_u = tessl_norm_eps_scaled(eps, ss.scale);
    if (!isfinite(eps_u)) {
        // Underflowed nonzero row where `m^2 << eps`: `mean(x^2) + eps == eps` in f32.
        bool ok = false;
        const float inv = tessl_norm_rstd_from_var(0.0f, eps, ok);
        return { inv, 1.0f, false, ok };
    }
    bool ok = false;
    const float inv_u = tessl_norm_rstd_from_var(precise::divide(ss.sum_sq, fd), eps_u, ok);
    return { inv_u, ss.scale, true, ok };
}

/// Result of a serial LayerNorm `(mean, inv)` reduction.
struct TesslLnStats {
    float mean;
    float inv;
    float scale;
    bool scaled;
    bool ok;
};

/// Serial LayerNorm statistics over `x[0..dim]` with overflow and underflow
/// rescaling. When `scaled == true`, `mean` is in `x / scale` units and callers
/// evaluate `x_norm = (x / scale - mean) * inv`.
static inline TesslLnStats tessl_norm_ln_stats_serial(
    device const float *x,
    uint dim,
    float eps,
    uint bf16_acc)
{
    const float fd = (float)dim;
    float sum = 0.0f;
    if (bf16_acc != 0u) {
        for (uint c = 0u; c < dim; ++c) {
            sum = tessl_norm_bf16(sum + tessl_norm_bf16(x[c]));
        }
    } else {
        for (uint c = 0u; c < dim; ++c) {
            sum += x[c];
        }
    }
    const float mean = precise::divide(sum, fd);
    float sq = 0.0f;
    if (bf16_acc != 0u) {
        const float mean_b = tessl_norm_bf16(mean);
        for (uint c = 0u; c < dim; ++c) {
            const float d = tessl_norm_bf16(tessl_norm_bf16(x[c]) - mean_b);
            sq = tessl_norm_bf16(sq + tessl_norm_bf16(d * d));
        }
    } else {
        for (uint c = 0u; c < dim; ++c) {
            const float d = x[c] - mean;
            sq += d * d;
        }
    }
    const float var = precise::divide(sq, fd);
    if (isfinite(mean) && !tessl_norm_needs_rescale(var)) {
        bool ok = false;
        const float inv = tessl_norm_rstd_from_var(var, eps, ok);
        return { mean, inv, 1.0f, false, ok };
    }
    float m = 0.0f;
    for (uint c = 0u; c < dim; ++c) {
        m = tessl_norm_max_prop_nan(m, fabs(x[c]));
    }
    if (!isfinite(m)) {
        return { 0.0f, 0.0f, 1.0f, false, false };
    }
    if (m == 0.0f) {
        bool ok = false;
        const float inv = tessl_norm_rstd_from_var(0.0f, eps, ok);
        return { 0.0f, inv, 1.0f, false, ok };
    }
    const float eps_u = tessl_norm_eps_scaled(eps, m);
    if (isfinite(mean) && isfinite(var) && var == 0.0f && !isfinite(eps_u)) {
        bool ok = false;
        const float inv = tessl_norm_rstd_from_var(0.0f, eps, ok);
        return { mean, inv, 1.0f, false, ok };
    }
    float sum_u = 0.0f;
    if (bf16_acc != 0u) {
        for (uint c = 0u; c < dim; ++c) {
            sum_u = tessl_norm_bf16(sum_u + tessl_norm_bf16(precise::divide(x[c], m)));
        }
    } else {
        for (uint c = 0u; c < dim; ++c) {
            sum_u += precise::divide(x[c], m);
        }
    }
    const float mean_u = precise::divide(sum_u, fd);
    float sq_u = 0.0f;
    if (bf16_acc != 0u) {
        const float mean_ub = tessl_norm_bf16(mean_u);
        for (uint c = 0u; c < dim; ++c) {
            const float u = tessl_norm_bf16(precise::divide(x[c], m));
            const float d = tessl_norm_bf16(u - mean_ub);
            sq_u = tessl_norm_bf16(sq_u + tessl_norm_bf16(d * d));
        }
    } else {
        for (uint c = 0u; c < dim; ++c) {
            const float d = precise::divide(x[c], m) - mean_u;
            sq_u += d * d;
        }
    }
    const float var_u = precise::divide(sq_u, fd);
    if (!isfinite(mean_u) || !isfinite(var_u)) {
        return { 0.0f, 0.0f, 1.0f, false, false };
    }
    bool ok = false;
    const float inv_u = tessl_norm_rstd_from_var(var_u, eps_u, ok);
    return { mean_u, inv_u, m, true, ok };
}

/// Deterministic fixed-tree sum over `tptg` threads (power of two) in `partial`.
/// Returns the total on every thread and synchronizes so `partial` is safe to reuse.
static inline float tessl_norm_tg_tree_sum(
    threadgroup float *partial,
    uint lid,
    uint tptg,
    float v)
{
    partial[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tptg >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            partial[lid] += partial[lid + s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

/// Deterministic fixed-tree NaN-propagating maximum over `tptg` threads (power
/// of two) in `partial`. Returns the max on every thread and synchronizes.
static inline float tessl_norm_tg_tree_max(
    threadgroup float *partial,
    uint lid,
    uint tptg,
    float v)
{
    partial[lid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tptg >> 1u; s > 0u; s >>= 1u) {
        if (lid < s) {
            partial[lid] = tessl_norm_max_prop_nan(partial[lid], partial[lid + s]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = partial[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

/// Deterministic fixed-tree NaN-propagating maximum over `T` threads (power of
/// two) using the `.x` lane of a `threadgroup float4` scratch array.
static inline float tessl_norm_tg_tree_max_f4(
    threadgroup float4 *sh,
    uint t,
    uint T,
    float v)
{
    sh[t].x = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = T >> 1u; s > 0u; s >>= 1u) {
        if (t < s) {
            sh[t].x = tessl_norm_max_prop_nan(sh[t].x, sh[t + s].x);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = sh[0].x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

/// Finalize BatchNorm `invstd` and `unbiased` variance from either unscaled
/// (`scaled == false`, `var_u == var`, `m == 1.0f`) or rescaled
/// (`scaled == true`, `var_u == mean((d / m)^2)`, `m == max(|d|)`) stats.
///
/// On the rescaled path, `unbiased = (var_u * n / (n - 1)) * m * m` avoids
/// intermediate `n * var` overflow when `var <= FLT_MAX < n * var`.
static inline void tessl_norm_bn_finalize(
    float var_u,
    float m,
    float n_f,
    float eps,
    bool scaled,
    thread float &out_iv,
    thread float &out_unbiased,
    thread bool &ok)
{
    if (!scaled) {
        out_iv = tessl_norm_rstd_from_var(var_u, eps, ok);
        out_unbiased = precise::divide(var_u * n_f, n_f - 1.0f);
        ok = ok && isfinite(out_unbiased);
        return;
    }
    if (!isfinite(m) || !isfinite(var_u)) {
        out_iv = as_type<float>(TESSL_NORM_QNAN_BITS);
        out_unbiased = as_type<float>(TESSL_NORM_QNAN_BITS);
        ok = false;
        return;
    }
    if (m == 0.0f) {
        out_iv = tessl_norm_rstd_from_var(0.0f, eps, ok);
        out_unbiased = 0.0f;
        return;
    }
    const float eps_u = tessl_norm_eps_scaled(eps, m);
    if (!isfinite(eps_u)) {
        // Underflowed nonzero deviations where `m^2 << eps`: `var + eps == eps` in f32.
        out_iv = tessl_norm_rstd_from_var(0.0f, eps, ok);
        out_unbiased = (precise::divide(var_u * n_f, n_f - 1.0f) * m) * m;
        ok = ok && isfinite(out_unbiased);
        return;
    }
    bool iv_ok = false;
    const float iv_u = tessl_norm_rstd_from_var(var_u, eps_u, iv_ok);
    out_iv = iv_ok ? precise::divide(iv_u, m) : as_type<float>(TESSL_NORM_QNAN_BITS);
    out_unbiased = (precise::divide(var_u * n_f, n_f - 1.0f) * m) * m;
    ok = iv_ok && isfinite(out_iv) && isfinite(out_unbiased);
}

#endif
