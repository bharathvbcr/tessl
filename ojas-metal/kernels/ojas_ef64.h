// Extended-range double-float arithmetic (`ojas_ef64`) for Metal kernels.
//
// Metal Shading Language has no hardware IEEE-754 `double`. Elementwise
// backward kernels whose CPU reference widens intermediates to `f64`
// (`ojas-cpu/src/math_ops.rs`) otherwise overflow or underflow intermediate
// products and denominators in `f32`, silently zeroing gradients or raising
// spurious `ST_OUT` faults.
//
// Representation: `(hi + lo) * 2^exp` where:
//   - for non-zero finite values, `fabs(hi)` is normalized in `[0.5, 1.0)`,
//     `fabs(lo) <= 0.5 * ulp(hi)`, and `exp` is an unbiased `int` base-2
//     exponent;
//   - for zero, `hi` is `+0.0f` or `-0.0f` (preserving signed zero), `lo` is
//     `0.0f`, and `exp` is `0`.
//
// Compiled with `-std=metal4.0 -O2 -ffp-contract=off -fmetal-math-mode=safe`.
// Every Dekker error term and division residual calls `fma(...)` explicitly so
// `-ffp-contract=off` cannot alter rounding.
#ifndef OJAS_EF64_H
#define OJAS_EF64_H

struct ojas_ef64 {
    float hi;
    float lo;
    int exp;
};

/// Convert a finite `f32` to normalized `ojas_ef64`, preserving signed zero.
inline ojas_ef64 ojas_ef64_from_f32(float x)
{
    if (x == 0.0f || !isfinite(x)) {
        return ojas_ef64{ x, 0.0f, 0 };
    }
    int e = 0;
    const float m = frexp(x, e);
    return ojas_ef64{ m, 0.0f, e };
}

/// Negate an `ojas_ef64`, preserving signed zero.
inline ojas_ef64 ojas_ef64_neg(ojas_ef64 a)
{
    return ojas_ef64{ -a.hi, -a.lo, a.exp };
}

/// Renormalize `(a, b)` with `|a| >= |b|` and base-2 exponent `exp` so that
/// `|hi|` lies in `[0.5, 1.0)`.
inline ojas_ef64 ojas_ef64_renorm(float a, float b, int exp)
{
    const float s = a + b;
    if (s == 0.0f || !isfinite(s)) {
        return ojas_ef64{ s, 0.0f, 0 };
    }
    const float err = b - (s - a);
    int shift = 0;
    const float hi = frexp(s, shift);
    const float lo = ldexp(err, -shift);
    return ojas_ef64{ hi, lo, exp + shift };
}

/// Extended-range double-float multiplication using Dekker's exact product
/// (`fma(a.hi, b.hi, -p)`) and integer exponent addition.
inline ojas_ef64 ojas_ef64_mul(ojas_ef64 a, ojas_ef64 b)
{
    if (!isfinite(a.hi) || !isfinite(b.hi) || a.hi == 0.0f || b.hi == 0.0f) {
        return ojas_ef64{ a.hi * b.hi, 0.0f, 0 };
    }
    const float p = a.hi * b.hi;
    const float err = fma(a.hi, b.hi, -p);
    const float lo_raw = err + fma(a.hi, b.lo, a.lo * b.hi);
    return ojas_ef64_renorm(p, lo_raw, a.exp + b.exp);
}

/// Extended-range double-float division using `precise::divide` plus one `fma`
/// residual refinement step and integer exponent subtraction.
inline ojas_ef64 ojas_ef64_div(ojas_ef64 a, ojas_ef64 b)
{
    if (!isfinite(a.hi) || !isfinite(b.hi) || b.hi == 0.0f || a.hi == 0.0f) {
        return ojas_ef64{ precise::divide(a.hi, b.hi), 0.0f, 0 };
    }
    const float q1 = precise::divide(a.hi, b.hi);
    const float r = fma(-q1, b.hi, a.hi) + fma(-q1, b.lo, a.lo);
    const float q2 = precise::divide(r, b.hi);
    return ojas_ef64_renorm(q1, q2, a.exp - b.exp);
}

/// Narrow an `ojas_ef64` once to `f32`, preserving signed zero, single-rounded
/// subnormal conversion (no intermediate rounding of `v.hi + v.lo` before
/// scaling into the subnormal grid), and true overflow to `±inf`.
inline float ojas_ef64_to_f32(ojas_ef64 v)
{
    if (v.hi == 0.0f || !isfinite(v.hi)) {
        return v.hi;
    }
    if (v.exp < -125) {
        if (v.exp < -150) {
            return copysign(0.0f, v.hi);
        }
        const int k = v.exp + 149; // [-1, 23]
        const float sh = ldexp(v.hi, k);
        const float sl = ldexp(v.lo, k);
        const float t = trunc(sh);
        const float frac = sh - t;
        float rounded;
        if (fabs(frac) == 0.5f && sl != 0.0f) {
            rounded = ((frac > 0.0f) == (sl > 0.0f)) ? (t + copysign(1.0f, sh)) : t;
        } else {
            rounded = rint(sh + sl);
        }
        return (rounded == 0.0f) ? copysign(0.0f, v.hi) : ldexp(rounded, -149);
    }
    return ldexp(v.hi + v.lo, v.exp);
}

#endif // OJAS_EF64_H
