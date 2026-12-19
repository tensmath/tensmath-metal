// The operations on rows between the products, each the bits of tensmath's function of the same name (src/ops.rs and
// src/math.rs): the expression of the CPU code, operation for operation. Divisions and square roots are Metal's
// precise ones (correctly rounded, as the CPU's), never the fast approximations.

// ---- rms_norm ---------------------------------------------------------------------------------------------

struct RowShape {
    uint width;
    float eps;
};

// ops::rms_norm of row `group` (one threadgroup a row): out = x * (1 / sqrt(dot(x, x) / width + eps)) * w. The first
// SIMD group computes the sum of squares as tensmath's dot of the row with itself (32 lanes, the defined order, the
// tail added by lane 0); every thread then writes its values. `out` may be `x`: each value is read before it is
// written, by the thread that writes it.
kernel void rms_norm(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                     device const float* w [[buffer(2)]], constant RowShape& s [[buffer(3)]],
                     uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint threads [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scale;
    device const float* row = x + ulong(group) * s.width;
    if (simd == 0) {
        uint whole = s.width - s.width % 32;
        float acc = 0.0f;
        for (uint i = lane; i < whole; i += 32) acc = fma(row[i], row[i], acc);
        float sum = reduce_lanes(acc);
        if (lane == 0) {
            for (uint i = whole; i < s.width; i++) sum = fma(row[i], row[i], sum);
            float mean = precise::divide(sum, float(s.width));
            scale = precise::divide(1.0f, precise::sqrt(mean + s.eps));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o = out + ulong(group) * s.width;
    for (uint i = tid; i < s.width; i += threads) o[i] = row[i] * scale * w[i];
}

// ---- elementwise ------------------------------------------------------------------------------------------

struct Count {
    uint count;
};

// a = a + b (a residual).
kernel void add(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant Count& s [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    if (i < s.count) a[i] = a[i] + b[i];
}

// ops::swiglu: g = g / (1 + exp(-g)) * u, with tensmath's exp.
kernel void swiglu(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                   constant Count& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float x = g[i];
        g[i] = precise::divide(x, 1.0f + def_exp(-x)) * u[i];
    }
}

// ---- rope -------------------------------------------------------------------------------------------------

struct RopeShape {
    uint tokens;
    uint heads;
    uint d;
    uint n_rot;
    uint neox;
};

// ops::rope_apply: for each token, head and pair i0 / 2 of the first n_rot values, (x0, x1) -> (x0 cos - x1 sin,
// x0 sin + x1 cos) with the token's (cos, sin) of the pair from `table` (n_rot values a token, made by tensmath on the
// CPU). NORM pairs (i0, i0 + 1), NEOX (i0 / 2, i0 / 2 + n_rot / 2). One thread a pair.
kernel void rope(device float* x [[buffer(0)]], device const float* table [[buffer(1)]],
                 constant RopeShape& s [[buffer(2)]], uint id [[thread_position_in_grid]]) {
    uint pairs = s.n_rot / 2;
    if (id >= s.tokens * s.heads * pairs) return;
    uint p = id % pairs, h = (id / pairs) % s.heads, t = id / (pairs * s.heads);
    uint i0 = 2 * p;
    float c = table[ulong(t) * s.n_rot + i0], sn = table[ulong(t) * s.n_rot + i0 + 1];
    uint a = s.neox ? p : i0, b = s.neox ? p + pairs : i0 + 1;
    device float* head = x + (ulong(t) * s.heads + h) * s.d;
    float x0 = head[a], x1 = head[b];
    head[a] = x0 * c - x1 * sn;
    head[b] = x0 * sn + x1 * c;
}

// ---- with one number --------------------------------------------------------------------------------------

struct CountValue {
    uint count;
    float value;
};

// x = x * value.
kernel void scale(device float* x [[buffer(0)]], constant CountValue& s [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    if (i < s.count) x[i] = x[i] * s.value;
}

// Gemma's soft-capping: x = tanh(x / cap) * cap, with tensmath's tanh; `value` is the cap.
kernel void softcap(device float* x [[buffer(0)]], constant CountValue& s [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    if (i < s.count) x[i] = def_tanh(precise::divide(x[i], s.value)) * s.value;
}

// ops::geglu: g = 0.5 * x * (1 + tanh(k * x * (1 + 0.044715 * x * x))) * u, with tensmath's tanh and k = sqrt(2 / pi)
// as the CPU computes it (`value`).
kernel void geglu(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                  constant CountValue& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float x = g[i];
        g[i] = 0.5f * x * (1.0f + def_tanh(s.value * x * (1.0f + 0.044715f * x * x))) * u[i];
    }
}

// ---- memory ---------------------------------------------------------------------------------------------------

// dst[i] = src[i] for `count` 4-byte words (Device::copy).
kernel void copy_words(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                       constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) dst[i] = src[i];
}

// dst[i] = 0 for `count` 4-byte words (Device::fill_zero).
kernel void fill_zero_words(device uint* dst [[buffer(0)]], constant uint& count [[buffer(1)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < count) dst[i] = 0;
}
