// The definitions every kernel file shares, each as tensmath's CPU code defines it, operation for operation. The
// library is compiled from this file followed by the others (src/device.rs), so everything here is seen by them all.
//
// * The pragmas keep the compiler from changing any rounding: no contraction of a product and a sum into one fused
//   operation unless the source writes `fma`, and the safe floating-point mode (no reassociation, no approximate
//   functions). The library is also compiled with fast math off (src/device.rs).
// * `reduce_lanes` is steps 2 to 5 of tensmath's `dot.rs` definition (the 32 running sums added in a fixed order),
//   across the 32 threads of a SIMD group, as tensmath-cuda's `reduce_lanes` does across a warp.

#include <metal_stdlib>
using namespace metal;

#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)

// ---- the defined sums of tensmath's src/dot.rs -------------------------------------------------------------

// Steps 2 to 5 of the dot product's definition across a SIMD group; lane 0 ends with the sum. With lane k holding
// acc[k]: after the first line lane k (k < 24) holds acc[k] + acc[k + 8]; after the second, lane k (k < 8) holds
// (acc[k] + acc[8 + k]) + (acc[16 + k] + acc[24 + k]), the definition's s8[k]; the last three add s8 into s4, s2 and
// s in the definition's pairs. A lane whose partner is past the group gets its own value back, and its result is
// never used.
static inline float reduce_lanes(float sum) {
    sum = sum + simd_shuffle_down(sum, ushort(8));
    sum = sum + simd_shuffle_down(sum, ushort(16));
    sum = sum + simd_shuffle_down(sum, ushort(4));
    sum = sum + simd_shuffle_down(sum, ushort(2));
    sum = sum + simd_shuffle_down(sum, ushort(1));
    return sum;
}

// ---- the defined math of tensmath's src/math.rs ----------------------------------------------------------
//
// tensmath's own exp (not the GPU's): the same reduction and polynomial, operation for operation, as tensmath-cuda's
// defined.cuh writes them; the constants are the CPU's.

#define LN2_HI 0.693145751953125f
#define LN2_LO 1.4286068e-6f
#define LOG2_E 1.44269504088896340736f

static inline float pow2(int k) { return as_type<float>((k + 127) << 23); }

// math::expm1_reduced
static inline float expm1_reduced(float r) {
    float q = 2.7557319e-6f;
    q = fma(q, r, 2.4801587e-5f);
    q = fma(q, r, 1.984127e-4f);
    q = fma(q, r, 1.3888889e-3f);
    q = fma(q, r, 8.333334e-3f);
    q = fma(q, r, 4.1666668e-2f);
    q = fma(q, r, 0.16666667f);
    q = fma(q, r, 0.5f);
    q = fma(q, r, 1.0f);
    return r * q;
}

// math::reduce: k = round(x / ln 2), ties to even (rint is that), and r = x - k ln 2.
static inline float reduce_arg(float x, thread int& k) {
    float kf = rint(x * LOG2_E);
    float r = fma(-kf, LN2_HI, x);
    r = fma(-kf, LN2_LO, r);
    k = int(kf);
    return r;
}

// math::exp
static inline float def_exp(float x) {
    if (isnan(x)) return x;
    if (x > 88.72284f) return as_type<float>(0x7F800000u);
    if (x < -103.97208f) return 0.0f;
    int k;
    float r = reduce_arg(x, k);
    float p = 1.0f + expm1_reduced(r);
    if (k > 127) return p * pow2(127) * 2.0f;
    if (k < -126) return p * pow2(k + 126) * pow2(-126);
    return p * pow2(k);
}

// math::expm1_nonnegative
static inline float expm1_nonnegative(float y) {
    if (y <= 0.3465736f) return expm1_reduced(y);
    int k;
    float r = reduce_arg(y, k);
    float s = pow2(k);
    return fma(s, expm1_reduced(r), s - 1.0f);
}

// math::tanh
static inline float def_tanh(float x) {
    if (isnan(x)) return x;
    float a = abs(x);
    float t;
    if (a >= 9.01f) {
        t = 1.0f;
    } else {
        float e = expm1_nonnegative(2.0f * a);
        t = precise::divide(e, e + 2.0f);
    }
    return copysign(t, x);
}

// ---- sums over a SIMD group ---------------------------------------------------------------------------------

// tensmath's dot of a[0 .. n] and b[0 .. n], by one whole SIMD group of 32 lanes: lane l adds terms l, l + 32, ... of
// the whole groups of 32 in order (fused multiply-adds), the lanes are reduced in the defined order, and lane 0 adds
// the tail. Every lane returns the result.
static inline float simd_dot(device const float* a, device const float* b, uint n, uint lane) {
    uint whole = n - n % 32;
    float s = 0.0f;
    for (uint i = lane; i < whole; i += 32) s = fma(a[i], b[i], s);
    s = reduce_lanes(s);
    if (lane == 0) {
        for (uint i = whole; i < n; i++) s = fma(a[i], b[i], s);
    }
    return simd_broadcast(s, ushort(0));
}

// math::sigmoid: 1 / (1 + exp(-x)), with tensmath's exp.
static inline float def_sigmoid(float x) { return precise::divide(1.0f, 1.0f + def_exp(-x)); }

// math::twice_atanh: 2 atanh(s) for |s| <= 0.1716. The coefficients are the f32 quotients 2/13 ... 2/3 as Rust computes
// them, given by their bits so that no compiler can round them differently.
static inline float twice_atanh(float s) {
    float s2 = s * s;
    float p = as_type<float>(0x3e1d89d9u);       // 2/13
    p = fma(p, s2, as_type<float>(0x3e3a2e8cu));  // 2/11
    p = fma(p, s2, as_type<float>(0x3e638e39u));  // 2/9
    p = fma(p, s2, as_type<float>(0x3e924925u));  // 2/7
    p = fma(p, s2, as_type<float>(0x3ecccccdu));  // 2/5
    p = fma(p, s2, as_type<float>(0x3f2aaaabu));  // 2/3
    return fma(s * s2, p, 2.0f * s);
}

// math::ln_normal, for positive, finite, normal x: x = m 2^k with m in [sqrt(2)/2, sqrt(2)], then 2 atanh((m - 1) /
// (m + 1)) + k ln 2 (ln 2 in two parts).
static inline float ln_normal(float x) {
    uint bits = as_type<uint>(x);
    int k = int((bits >> 23) & 0xFFu) - 127;
    float m = as_type<float>((bits & 0x007FFFFFu) | 0x3F800000u);
    if (m > as_type<float>(0x3fb504f3u)) {  // sqrt(2)
        m = m * 0.5f;
        k += 1;
    }
    float t = twice_atanh(precise::divide(m - 1.0f, m + 1.0f));
    float kf = float(k);
    return fma(kf, LN2_HI, fma(kf, LN2_LO, t));
}

// math::log1p, for y >= 0.
static inline float def_log1p(float y) {
    if (isnan(y) || y == as_type<float>(0x7F800000u)) return y;
    if (y <= as_type<float>(0x3ed413cdu)) return twice_atanh(precise::divide(y, 2.0f + y));  // sqrt(2) - 1
    float u = 1.0f + y;
    return ln_normal(u) * precise::divide(y, u - 1.0f);
}

// math::softplus: x above 20 as it is, else log1p(exp(x)).
static inline float def_softplus(float x) { return x > 20.0f ? x : def_log1p(def_exp(x)); }
