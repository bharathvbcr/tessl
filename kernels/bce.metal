// Native Metal 4 kernels for binary cross-entropy (unweighted and weighted/masked
// with pos_weight, weight, mask, and Mean/Sum/None reductions) and numerically
// stable log-sigmoid.
//
// Determinism & Numerics::Exact contract:
// - Compiled with `-fmetal-math-mode=safe -ffp-contract=off` (no fast-math
//   approximations, no FMA contraction drift).
// - Zero floating-point atomics: reductions use fixed-order two-stage block
//   reductions (`BCE_CHUNK = 4096`, `BCE_THREADS = 256`) with `simd_sum`
//   followed by an ascending threadgroup fold.
// - Explicit deferred fault reporting into the ojas-metal status slab:
//   `st[BCE_ST_IN]` for non-finite inputs, `st[BCE_ST_OUT]` for domain
//   violations (probabilities outside [0, 1] / (0, 1), negative weights/masks,
//   all-masked Mean reduction) or non-finite outputs.
#include <metal_stdlib>
using namespace metal;

#define BCE_ST_IN 0u
#define BCE_ST_OUT 1u
#define BCE_CHUNK 4096u
#define BCE_THREADS 256u

inline float tessl_bce_block_sum(float v, threadgroup float *sh, uint tid, uint sg, uint lane) {
    v = simd_sum(v);
    if (lane == 0u) {
        sh[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (tid == 0u) {
        for (uint k = 0u; k < BCE_THREADS / 32u; ++k) {
            total += sh[k];
        }
    }
    return total;
}

inline float tessl_bce_log1p_exp_neg(float ax) {
    const float e = precise::exp(-ax);
    return (e <= 0.001f)
        ? (e - (e * e) * (0.5f - (0.33333334f * e)))
        : precise::log(1.0f + e);
}

inline float tessl_bce_sigmoid(float x) {
    if (x >= 0.0f) {
        return precise::divide(1.0f, 1.0f + precise::exp(-x));
    }
    const float ex = precise::exp(x);
    return precise::divide(ex, 1.0f + ex);
}

// ---------------------------------------------------------------------------
// Unweighted BCE loss (probabilities in [0, 1])
// ---------------------------------------------------------------------------

kernel void tessl_bce_loss_fwd_partial(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device float *y0 [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    const uint start = tg * BCE_CHUNK;
    bool bad_in = false;
    bool bad_out = false;
    float acc = 0.0f;
    for (uint j = 0u; j < BCE_CHUNK / BCE_THREADS; ++j) {
        const uint i = start + j * BCE_THREADS + tid;
        if (i < n) {
            const float p = x0[i];
            const float t = x1[i];
            if (!isfinite(p) || !isfinite(t)) bad_in = true;
            const bool dom_ok = (p >= 0.0f && p <= 1.0f && t >= 0.0f && t <= 1.0f);
            const float term1 = (t == 0.0f) ? 0.0f : ((p == 0.0f) ? NAN : (t * precise::log(p)));
            const float term2 = (t == 1.0f) ? 0.0f : ((p == 1.0f) ? NAN : ((1.0f - t) * precise::log(1.0f - p)));
            const float val = dom_ok ? -(term1 + term2) : NAN;
            if (!isfinite(val)) bad_out = true;
            acc += val;
        }
    }
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
    const float total = tessl_bce_block_sum(acc, sh, tid, sg, lane);
    if (tid == 0u) {
        if (!isfinite(total)) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
        y0[tg] = total;
    }
}

kernel void tessl_bce_loss_bwd(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device float *y0 [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant float &inv_n [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    const float p = x0[i];
    const float t = x1[i];
    if (!isfinite(p) || !isfinite(t)) bad_in = true;
    const bool dom_ok = (p > 0.0f && p < 1.0f && t >= 0.0f && t <= 1.0f);
    const float dx = dom_ok ? (precise::divide(p - t, p * (1.0f - p)) * inv_n) : NAN;
    if (!isfinite(dx)) bad_out = true;
    y0[i] = dx;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Unweighted BCE with logits
// ---------------------------------------------------------------------------

kernel void tessl_bce_with_logits_fwd_partial(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device float *y0 [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    const uint start = tg * BCE_CHUNK;
    bool bad_in = false;
    bool bad_out = false;
    float acc = 0.0f;
    for (uint j = 0u; j < BCE_CHUNK / BCE_THREADS; ++j) {
        const uint i = start + j * BCE_THREADS + tid;
        if (i < n) {
            const float x = x0[i];
            const float t = x1[i];
            if (!isfinite(x) || !isfinite(t)) bad_in = true;
            const float mx = fmax(x, 0.0f);
            const float l1p = tessl_bce_log1p_exp_neg(fabs(x));
            const float val = (mx - x * t) + l1p;
            if (!isfinite(val)) bad_out = true;
            acc += val;
        }
    }
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
    const float total = tessl_bce_block_sum(acc, sh, tid, sg, lane);
    if (tid == 0u) {
        if (!isfinite(total)) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
        y0[tg] = total;
    }
}

kernel void tessl_bce_with_logits_bwd(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device float *y0 [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    constant float &inv_n [[buffer(5)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    const float x = x0[i];
    const float t = x1[i];
    if (!isfinite(x) || !isfinite(t)) bad_in = true;
    const float sig = tessl_bce_sigmoid(x);
    const float dx = (sig - t) * inv_n;
    if (!isfinite(dx)) bad_out = true;
    y0[i] = dx;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Configurable BCE loss (pos_weight, weight, mask, Mean/Sum/None)
// ---------------------------------------------------------------------------

kernel void tessl_bce_loss_opts_fwd_elem(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device const float *x2 [[buffer(2)]],
    device const float *x3 [[buffer(3)]],
    device const float *x4 [[buffer(4)]],
    device float *y0 [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    constant uint &n [[buffer(7)]],
    constant uint &pw_len [[buffer(8)]],
    constant uint &has_weight [[buffer(9)]],
    constant uint &has_mask [[buffer(10)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    bool dom_ok = true;
    bool active = true;
    if (has_mask != 0u) {
        const float mv = x4[i];
        if (!isfinite(mv)) bad_in = true;
        if (mv < 0.0f) dom_ok = false;
        if (mv == 0.0f) active = false;
    }
    float pw_v = 1.0f;
    if (pw_len != 0u) {
        pw_v = x2[i % pw_len];
        if (!isfinite(pw_v)) bad_in = true;
        if (pw_v < 0.0f) dom_ok = false;
    }
    float w_v = 1.0f;
    if (has_weight != 0u) {
        w_v = x3[i];
        if (!isfinite(w_v)) bad_in = true;
        if (w_v < 0.0f) dom_ok = false;
    }
    const float p = x0[i];
    const float t = x1[i];
    if (!isfinite(p) || !isfinite(t)) bad_in = true;
    const bool pt_ok = dom_ok && p >= 0.0f && p <= 1.0f && t >= 0.0f && t <= 1.0f;
    const float term1 = (t == 0.0f || pw_v == 0.0f) ? 0.0f : ((p == 0.0f) ? NAN : (pw_v * t * precise::log(p)));
    const float term2 = (t == 1.0f) ? 0.0f : ((p == 1.0f) ? NAN : ((1.0f - t) * precise::log(1.0f - p)));
    const float loss_i = pt_ok ? (-w_v * (term1 + term2)) : NAN;
    const float out_v = active ? loss_i : (dom_ok ? 0.0f : NAN);
    if (!isfinite(out_v)) bad_out = true;
    y0[i] = out_v;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}

kernel void tessl_bce_loss_opts_fwd_partial(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device const float *x2 [[buffer(2)]],
    device const float *x3 [[buffer(3)]],
    device const float *x4 [[buffer(4)]],
    device float *y0 [[buffer(5)]],
    device float *y1 [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    constant uint &n [[buffer(8)]],
    constant uint &pw_len [[buffer(9)]],
    constant uint &has_weight [[buffer(10)]],
    constant uint &has_mask [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    const uint start = tg * BCE_CHUNK;
    bool bad_in = false;
    bool bad_out = false;
    float acc_s = 0.0f;
    float acc_c = 0.0f;
    for (uint j = 0u; j < BCE_CHUNK / BCE_THREADS; ++j) {
        const uint i = start + j * BCE_THREADS + tid;
        if (i < n) {
            bool dom_ok = true;
            bool active = true;
            if (has_mask != 0u) {
                const float mv = x4[i];
                if (!isfinite(mv)) bad_in = true;
                if (mv < 0.0f) dom_ok = false;
                if (mv == 0.0f) active = false;
            }
            float pw_v = 1.0f;
            if (pw_len != 0u) {
                pw_v = x2[i % pw_len];
                if (!isfinite(pw_v)) bad_in = true;
                if (pw_v < 0.0f) dom_ok = false;
            }
            float w_v = 1.0f;
            if (has_weight != 0u) {
                w_v = x3[i];
                if (!isfinite(w_v)) bad_in = true;
                if (w_v < 0.0f) dom_ok = false;
            }
            const float p = x0[i];
            const float t = x1[i];
            if (!isfinite(p) || !isfinite(t)) bad_in = true;
            const bool pt_ok = dom_ok && p >= 0.0f && p <= 1.0f && t >= 0.0f && t <= 1.0f;
            const float term1 = (t == 0.0f || pw_v == 0.0f) ? 0.0f : ((p == 0.0f) ? NAN : (pw_v * t * precise::log(p)));
            const float term2 = (t == 1.0f) ? 0.0f : ((p == 1.0f) ? NAN : ((1.0f - t) * precise::log(1.0f - p)));
            const float loss_i = pt_ok ? (-w_v * (term1 + term2)) : NAN;
            if (active) {
                if (!isfinite(loss_i)) bad_out = true;
                acc_s += loss_i;
                acc_c += 1.0f;
            } else if (!dom_ok) {
                bad_out = true;
            }
        }
    }
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
    const float total_s = tessl_bce_block_sum(acc_s, sh, tid, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_c = tessl_bce_block_sum(acc_c, sh, tid, sg, lane);
    if (tid == 0u) {
        if (!isfinite(total_s)) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
        y0[tg] = total_s;
        y1[tg] = total_c;
    }
}

kernel void tessl_bce_loss_opts_bwd(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device const float *x2 [[buffer(2)]],
    device const float *x3 [[buffer(3)]],
    device const float *x4 [[buffer(4)]],
    device const float *x5 [[buffer(5)]],
    device float *y0 [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    constant uint &n [[buffer(8)]],
    constant uint &pw_len [[buffer(9)]],
    constant uint &has_weight [[buffer(10)]],
    constant uint &has_mask [[buffer(11)]],
    constant uint &grad_mode [[buffer(12)]],
    constant float &scale [[buffer(13)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    bool dom_ok = true;
    bool active = true;
    if (has_mask != 0u) {
        const float mv = x4[i];
        if (!isfinite(mv)) bad_in = true;
        if (mv < 0.0f) dom_ok = false;
        if (mv == 0.0f) active = false;
    }
    float pw_v = 1.0f;
    if (pw_len != 0u) {
        pw_v = x2[i % pw_len];
        if (!isfinite(pw_v)) bad_in = true;
        if (pw_v < 0.0f) dom_ok = false;
    }
    float w_v = 1.0f;
    if (has_weight != 0u) {
        w_v = x3[i];
        if (!isfinite(w_v)) bad_in = true;
        if (w_v < 0.0f) dom_ok = false;
    }
    float g_v = 1.0f;
    if (grad_mode == 1u) {
        g_v = x5[0];
        if (!isfinite(g_v)) bad_in = true;
    } else if (grad_mode == 2u) {
        g_v = x5[i];
        if (!isfinite(g_v)) bad_in = true;
    }
    const float p = x0[i];
    const float t = x1[i];
    if (!isfinite(p) || !isfinite(t)) bad_in = true;
    const bool pt_ok = dom_ok && p > 0.0f && p < 1.0f && t >= 0.0f && t <= 1.0f;
    const float num = (1.0f - t) * p - pw_v * t * (1.0f - p);
    const float den = p * (1.0f - p);
    const float d_i = pt_ok ? precise::divide(num, den) : NAN;
    const float out_v = active ? (d_i * w_v * g_v * scale) : (dom_ok ? 0.0f : NAN);
    if (!isfinite(out_v)) bad_out = true;
    y0[i] = out_v;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Configurable BCE with logits (pos_weight, weight, mask, Mean/Sum/None)
// ---------------------------------------------------------------------------

kernel void tessl_bce_with_logits_opts_fwd_elem(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device const float *x2 [[buffer(2)]],
    device const float *x3 [[buffer(3)]],
    device const float *x4 [[buffer(4)]],
    device float *y0 [[buffer(5)]],
    device atomic_uint *st [[buffer(6)]],
    constant uint &n [[buffer(7)]],
    constant uint &pw_len [[buffer(8)]],
    constant uint &has_weight [[buffer(9)]],
    constant uint &has_mask [[buffer(10)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    bool dom_ok = true;
    bool active = true;
    if (has_mask != 0u) {
        const float mv = x4[i];
        if (!isfinite(mv)) bad_in = true;
        if (mv < 0.0f) dom_ok = false;
        if (mv == 0.0f) active = false;
    }
    float pw_v = 1.0f;
    if (pw_len != 0u) {
        pw_v = x2[i % pw_len];
        if (!isfinite(pw_v)) bad_in = true;
        if (pw_v < 0.0f) dom_ok = false;
    }
    float w_v = 1.0f;
    if (has_weight != 0u) {
        w_v = x3[i];
        if (!isfinite(w_v)) bad_in = true;
        if (w_v < 0.0f) dom_ok = false;
    }
    const float x = x0[i];
    const float t = x1[i];
    if (!isfinite(x) || !isfinite(t)) bad_in = true;
    const float max_neg_x = fmax(-x, 0.0f);
    const float log_term = max_neg_x + tessl_bce_log1p_exp_neg(fabs(x));
    const float log_weight = 1.0f + (pw_v - 1.0f) * t;
    const float loss_i = dom_ok ? (w_v * ((1.0f - t) * x + log_weight * log_term)) : NAN;
    const float out_v = active ? loss_i : (dom_ok ? 0.0f : NAN);
    if (!isfinite(out_v)) bad_out = true;
    y0[i] = out_v;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}

kernel void tessl_bce_with_logits_opts_fwd_partial(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device const float *x2 [[buffer(2)]],
    device const float *x3 [[buffer(3)]],
    device const float *x4 [[buffer(4)]],
    device float *y0 [[buffer(5)]],
    device float *y1 [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    constant uint &n [[buffer(8)]],
    constant uint &pw_len [[buffer(9)]],
    constant uint &has_weight [[buffer(10)]],
    constant uint &has_mask [[buffer(11)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    const uint start = tg * BCE_CHUNK;
    bool bad_in = false;
    bool bad_out = false;
    float acc_s = 0.0f;
    float acc_c = 0.0f;
    for (uint j = 0u; j < BCE_CHUNK / BCE_THREADS; ++j) {
        const uint i = start + j * BCE_THREADS + tid;
        if (i < n) {
            bool dom_ok = true;
            bool active = true;
            if (has_mask != 0u) {
                const float mv = x4[i];
                if (!isfinite(mv)) bad_in = true;
                if (mv < 0.0f) dom_ok = false;
                if (mv == 0.0f) active = false;
            }
            float pw_v = 1.0f;
            if (pw_len != 0u) {
                pw_v = x2[i % pw_len];
                if (!isfinite(pw_v)) bad_in = true;
                if (pw_v < 0.0f) dom_ok = false;
            }
            float w_v = 1.0f;
            if (has_weight != 0u) {
                w_v = x3[i];
                if (!isfinite(w_v)) bad_in = true;
                if (w_v < 0.0f) dom_ok = false;
            }
            const float x = x0[i];
            const float t = x1[i];
            if (!isfinite(x) || !isfinite(t)) bad_in = true;
            const float max_neg_x = fmax(-x, 0.0f);
            const float log_term = max_neg_x + tessl_bce_log1p_exp_neg(fabs(x));
            const float log_weight = 1.0f + (pw_v - 1.0f) * t;
            const float loss_i = dom_ok ? (w_v * ((1.0f - t) * x + log_weight * log_term)) : NAN;
            if (active) {
                if (!isfinite(loss_i)) bad_out = true;
                acc_s += loss_i;
                acc_c += 1.0f;
            } else if (!dom_ok) {
                bad_out = true;
            }
        }
    }
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
    const float total_s = tessl_bce_block_sum(acc_s, sh, tid, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_c = tessl_bce_block_sum(acc_c, sh, tid, sg, lane);
    if (tid == 0u) {
        if (!isfinite(total_s)) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
        y0[tg] = total_s;
        y1[tg] = total_c;
    }
}

kernel void tessl_bce_with_logits_opts_bwd(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device const float *x2 [[buffer(2)]],
    device const float *x3 [[buffer(3)]],
    device const float *x4 [[buffer(4)]],
    device const float *x5 [[buffer(5)]],
    device float *y0 [[buffer(6)]],
    device atomic_uint *st [[buffer(7)]],
    constant uint &n [[buffer(8)]],
    constant uint &pw_len [[buffer(9)]],
    constant uint &has_weight [[buffer(10)]],
    constant uint &has_mask [[buffer(11)]],
    constant uint &grad_mode [[buffer(12)]],
    constant float &scale [[buffer(13)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    bool dom_ok = true;
    bool active = true;
    if (has_mask != 0u) {
        const float mv = x4[i];
        if (!isfinite(mv)) bad_in = true;
        if (mv < 0.0f) dom_ok = false;
        if (mv == 0.0f) active = false;
    }
    float pw_v = 1.0f;
    if (pw_len != 0u) {
        pw_v = x2[i % pw_len];
        if (!isfinite(pw_v)) bad_in = true;
        if (pw_v < 0.0f) dom_ok = false;
    }
    float w_v = 1.0f;
    if (has_weight != 0u) {
        w_v = x3[i];
        if (!isfinite(w_v)) bad_in = true;
        if (w_v < 0.0f) dom_ok = false;
    }
    float g_v = 1.0f;
    if (grad_mode == 1u) {
        g_v = x5[0];
        if (!isfinite(g_v)) bad_in = true;
    } else if (grad_mode == 2u) {
        g_v = x5[i];
        if (!isfinite(g_v)) bad_in = true;
    }
    const float x = x0[i];
    const float t = x1[i];
    if (!isfinite(x) || !isfinite(t)) bad_in = true;
    const float sig = tessl_bce_sigmoid(x);
    const float d_i = dom_ok ? (sig * (1.0f + (pw_v - 1.0f) * t) - pw_v * t) : NAN;
    const float out_v = active ? (d_i * w_v * g_v * scale) : (dom_ok ? 0.0f : NAN);
    if (!isfinite(out_v)) bad_out = true;
    y0[i] = out_v;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}

// ---------------------------------------------------------------------------
// Stage-2 deterministic reductions and mask active-count helpers
// ---------------------------------------------------------------------------

kernel void tessl_bce_reduce_mean_finish(
    device const float *part [[buffer(0)]],
    device float *out [[buffer(1)]],
    device atomic_uint *st [[buffer(2)]],
    constant uint &count [[buffer(3)]],
    constant float &n_f32 [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    float acc = 0.0f;
    for (uint j = tid; j < count; j += BCE_THREADS) {
        acc += part[j];
    }
    const float total = tessl_bce_block_sum(acc, sh, tid, sg, lane);
    if (tid == 0u) {
        const float mean = precise::divide(total, n_f32);
        if (!isfinite(mean)) {
            atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
        }
        out[0] = mean;
    }
}

kernel void tessl_bce_reduce_masked_finish(
    device const float *part_s [[buffer(0)]],
    device const float *part_c [[buffer(1)]],
    device float *out [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &count [[buffer(4)]],
    constant uint &mode [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    float acc_s = 0.0f;
    float acc_c = 0.0f;
    for (uint j = tid; j < count; j += BCE_THREADS) {
        acc_s += part_s[j];
        acc_c += part_c[j];
    }
    const float total_s = tessl_bce_block_sum(acc_s, sh, tid, sg, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float total_c = tessl_bce_block_sum(acc_c, sh, tid, sg, lane);
    if (tid == 0u) {
        float res = total_s;
        if (mode == 0u) {
            res = (total_c == 0.0f) ? NAN : precise::divide(total_s, total_c);
        }
        if (!isfinite(res)) {
            atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
        }
        out[0] = res;
    }
}

kernel void tessl_bce_mask_count_partial(
    device const float *mask [[buffer(0)]],
    device float *part [[buffer(1)]],
    device atomic_uint *st [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    const uint start = tg * BCE_CHUNK;
    bool bad_in = false;
    float acc = 0.0f;
    for (uint j = 0u; j < BCE_CHUNK / BCE_THREADS; ++j) {
        const uint i = start + j * BCE_THREADS + tid;
        if (i < n) {
            const float mv = mask[i];
            if (!isfinite(mv) || mv < 0.0f) bad_in = true;
            if (mv > 0.0f) acc += 1.0f;
        }
    }
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    const float total = tessl_bce_block_sum(acc, sh, tid, sg, lane);
    if (tid == 0u) {
        part[tg] = total;
    }
}

kernel void tessl_bce_mask_scale_finish(
    device const float *part [[buffer(0)]],
    device const float *grad [[buffer(1)]],
    device float *out [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &count [[buffer(4)]],
    constant uint &has_grad [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sh[BCE_THREADS / 32u];
    float acc = 0.0f;
    for (uint j = tid; j < count; j += BCE_THREADS) {
        acc += part[j];
    }
    const float total = tessl_bce_block_sum(acc, sh, tid, sg, lane);
    if (tid == 0u) {
        float g = 1.0f;
        if (has_grad != 0u) {
            g = grad[0];
            if (!isfinite(g)) {
                atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
            }
        }
        const float res = (total > 0.0f) ? precise::divide(g, total) : NAN;
        if (!isfinite(res)) {
            atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
        }
        out[0] = res;
    }
}

// ---------------------------------------------------------------------------
// Numerically stable log-sigmoid: log(sigmoid(x)) = -softplus(-x)
// ---------------------------------------------------------------------------

kernel void tessl_log_sigmoid_fwd(
    device const float *x0 [[buffer(0)]],
    device float *y0 [[buffer(1)]],
    device atomic_uint *st [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    const float x = x0[i];
    if (!isfinite(x)) bad_in = true;
    const float l1p = tessl_bce_log1p_exp_neg(fabs(x));
    const float out_v = (x >= 0.0f) ? (-l1p) : (x - l1p);
    if (!isfinite(out_v)) bad_out = true;
    y0[i] = out_v;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}

kernel void tessl_log_sigmoid_bwd(
    device const float *x0 [[buffer(0)]],
    device const float *x1 [[buffer(1)]],
    device float *y0 [[buffer(2)]],
    device atomic_uint *st [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint i [[thread_position_in_grid]])
{
    if (i >= n) return;
    bool bad_in = false;
    bool bad_out = false;
    const float x = x0[i];
    const float g = x1[i];
    if (!isfinite(x) || !isfinite(g)) bad_in = true;
    const float e = precise::exp(-fabs(x));
    const float sig_neg = (x >= 0.0f)
        ? precise::divide(e, 1.0f + e)
        : precise::divide(1.0f, 1.0f + e);
    const float out_v = g * sig_neg;
    if (!isfinite(out_v)) bad_out = true;
    y0[i] = out_v;
    if (bad_in) atomic_store_explicit(&st[BCE_ST_IN], 1u, memory_order_relaxed);
    if (bad_out) atomic_store_explicit(&st[BCE_ST_OUT], 1u, memory_order_relaxed);
}
