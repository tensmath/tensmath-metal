// The operations between the products in the shape the GPU pass of a model calls them (the Rust side is src/ops.rs):
// norms fused with what comes before or after them, the activations of other model families, the reshaping of
// products' results, and stores into a cache. Each value is the bits of tensmath's function of the same name, by the
// same operations in the same order; divisions and square roots are Metal's precise ones.

// The scale rms_norm multiplies a row by, 1 / sqrt(dot(row, row) / width + eps), for the whole threadgroup: the first
// SIMD group sums, through `shared`, which each call is given its own of.
static inline float rms_scale(device const float* row, uint width, float eps, threadgroup float& shared, uint simd,
                              uint lane) {
    if (simd == 0) {
        float sum = simd_dot(row, row, width, lane);
        if (lane == 0) shared = precise::divide(1.0f, precise::sqrt(precise::divide(sum, float(width)) + eps));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return shared;
}

struct NormGroups {
    uint width;
    float eps;
    uint groups;
};

// A group RMS norm: each row of `width` values in `groups` equal slices, each normed on its own with its part of the
// weight; one threadgroup a slice (row group / groups, slice group % groups).
kernel void rms_norm_groups(device const float* x [[buffer(0)]], device float* out [[buffer(1)]],
                            device const float* w [[buffer(2)]], constant NormGroups& s [[buffer(3)]],
                            uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint threads [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared;
    uint slice = s.width / s.groups, part = group % s.groups;
    ulong offset = ulong(group / s.groups) * s.width + ulong(part) * slice;
    float scale = rms_scale(x + offset, slice, s.eps, shared, simd, lane);
    for (uint i = tid; i < slice; i += threads) out[offset + i] = x[offset + i] * scale * w[ulong(part) * slice + i];
}

// rms_norm of row `group` of x with w1 into y1 and with w2 into y2: one sum, two results.
kernel void rms_norm_two(device const float* x [[buffer(0)]], device float* y1 [[buffer(1)]],
                         device const float* w1 [[buffer(2)]], device float* y2 [[buffer(3)]],
                         device const float* w2 [[buffer(4)]], constant RowShape& s [[buffer(5)]],
                         uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint threads [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared;
    ulong offset = ulong(group) * s.width;
    float scale = rms_scale(x + offset, s.width, s.eps, shared, simd, lane);
    for (uint i = tid; i < s.width; i += threads) {
        float r = x[offset + i];
        y1[offset + i] = r * scale * w1[i];
        y2[offset + i] = r * scale * w2[i];
    }
}

struct PairShape {
    uint width;
    float eps;
    uint has_post;
};

// Row `group`: o = rms_norm(o) * w1 + rms_norm(m) * w2, then, with has_post, rms_norm of that with w3, in place on
// o (gemma-4's two feed-forwards joined, and its norm after them).
kernel void rms_norm_pair_add(device float* o [[buffer(0)]], device const float* m [[buffer(1)]],
                              device const float* w1 [[buffer(2)]], device const float* w2 [[buffer(3)]],
                              device const float* w3 [[buffer(4)]], constant PairShape& s [[buffer(5)]],
                              uint group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared_a, shared_b, shared_c;
    ulong offset = ulong(group) * s.width;
    device float* a = o + offset;
    device const float* b = m + offset;
    float sa = rms_scale(a, s.width, s.eps, shared_a, simd, lane);
    float sb = rms_scale(b, s.width, s.eps, shared_b, simd, lane);
    for (uint i = tid; i < s.width; i += threads) a[i] = (a[i] * sa * w1[i]) + (b[i] * sb * w2[i]);
    if (s.has_post == 0) return;
    threadgroup_barrier(mem_flags::mem_device);
    float sc = rms_scale(a, s.width, s.eps, shared_c, simd, lane);
    for (uint i = tid; i < s.width; i += threads) a[i] = a[i] * sc * w3[i];
}

// x = x + y, then rms_norm of the sum into h, row `group`: the residual and the norm after it.
kernel void add_rms_norm(device float* x [[buffer(0)]], device const float* y [[buffer(1)]],
                         device float* h [[buffer(2)]], device const float* w [[buffer(3)]],
                         constant RowShape& s [[buffer(4)]], uint group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]],
                         uint simd [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared;
    ulong offset = ulong(group) * s.width;
    for (uint i = tid; i < s.width; i += threads) x[offset + i] = x[offset + i] + y[offset + i];
    threadgroup_barrier(mem_flags::mem_device);
    float scale = rms_scale(x + offset, s.width, s.eps, shared, simd, lane);
    for (uint i = tid; i < s.width; i += threads) h[offset + i] = x[offset + i] * scale * w[i];
}

struct FinishShape {
    uint n;
    uint out;
    uint first;
    uint dst_stride;
    uint affine;
    uint has_bias;
    float scale;
};

// The last step of a product (ops::linear_rows): the product kernels leave a weight row's n values together; this
// lays them out a token's row at a time, with the scale and bias applied:
//   dst[t * dst_stride + o] = v, or v * scale + b with `affine` (b = bias[first + o], or 0 without one),
//   v = src[(first + o) * n + t], for t < n, o < out.
// A threadgroup of 32 x 8 threads moves a tile of 32 outputs by 32 tokens through threadgroup memory, so that it
// reads and writes whole rows. Grid (ceil(out / 32), ceil(n / 32)).
kernel void finish(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                   device const float* bias [[buffer(2)]], constant FinishShape& s [[buffer(3)]],
                   uint2 group [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {
    threadgroup float tile[32][33];
    uint o0 = group.x * 32, t0 = group.y * 32;
    for (uint r = tid.y; r < 32; r += 8) {
        uint o = o0 + r, t = t0 + tid.x;
        if (o < s.out && t < s.n) tile[r][tid.x] = src[ulong(s.first + o) * s.n + t];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = tid.y; r < 32; r += 8) {
        uint t = t0 + r, o = o0 + tid.x;
        if (o < s.out && t < s.n) {
            float v = tile[tid.x][r];
            if (s.affine != 0) {
                float b = s.has_bias != 0 ? bias[s.first + o] : 0.0f;
                v = v * s.scale + b;
            }
            dst[ulong(t) * s.dst_stride + o] = v;
        }
    }
}

// a = a * sigmoid(b) (qwen35's gated attention).
kernel void sigmoid_mul(device float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                        constant Count& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) a[i] = a[i] * def_sigmoid(b[i]);
}

// a = a * silu(b), silu(z) = z / (1 + exp(-z)) (a linear-attention block's last gate).
kernel void silu_mul(device float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                     constant Count& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        float z = b[i];
        a[i] = a[i] * precise::divide(z, 1.0f + def_exp(-z));
    }
}

// a = a * b (lfm2's short convolution).
kernel void mul(device float* a [[buffer(0)]], device const float* b [[buffer(1)]], constant Count& s [[buffer(2)]],
                uint i [[thread_position_in_grid]]) {
    if (i < s.count) a[i] = a[i] * b[i];
}

struct ScaleRows {
    uint width;
    float c;
    uint count;
};

// x = x * c * w[i % width] (gemma4's router input).
kernel void scale_rows(device float* x [[buffer(0)]], device const float* w [[buffer(1)]],
                       constant ScaleRows& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) x[i] = x[i] * s.c * w[i % s.width];
}

struct Situ {
    uint count;
    float beta;
    float lb;
};

// ops::situ (inkling2_loop's experts), into g: beta * tanh(g / beta) * sigmoid(g) * (lb * tanh(u / lb) if lb > 0
// else u), in that order.
kernel void situ(device float* g [[buffer(0)]], device const float* u [[buffer(1)]], constant Situ& s [[buffer(2)]],
                 uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    float ui = u[i], gi = g[i];
    float up = s.lb > 0.0f ? s.lb * def_tanh(precise::divide(ui, s.lb)) : ui;
    g[i] = s.beta * def_tanh(precise::divide(gi, s.beta)) * def_sigmoid(gi) * up;
}

struct OaiShape {
    uint count;
    uint width;
    uint has_bias;
};

// ops::swiglu_oai (gpt-oss): x = min(g, 7), y = clamp(u, -7, 7), g = x / (1 + exp(-1.702 x)) * (y + 1). With
// has_bias, g and u first take their expert's bias, row r of `width` values being of expert ids[r].
kernel void swiglu_oai(device float* g [[buffer(0)]], device const float* u [[buffer(1)]],
                       device const uint* ids [[buffer(2)]], device const float* gb [[buffer(3)]],
                       device const float* ub [[buffer(4)]], constant OaiShape& s [[buffer(5)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    float gv = g[i], uv = u[i];
    if (s.has_bias != 0) {
        ulong at = ulong(ids[i / s.width]) * s.width + i % s.width;
        gv = gv + gb[at];
        uv = uv + ub[at];
    }
    float x = fmin(gv, 7.0f);
    float y = fmin(fmax(uv, -7.0f), 7.0f);
    g[i] = precise::divide(x, 1.0f + def_exp(-1.702f * x)) * (y + 1.0f);
}

struct CopyCols {
    uint src_stride;
    uint src_col;
    uint src_div;
    uint dst_stride;
    uint dst_col;
    uint width;
    uint rows;
    uint pad;
};

// A reshaping of columns (deepseek2's): dst[r * dst_stride + dst_col + j] = src[(r / src_div) * src_stride + src_col
// + j] for r < rows, j < width; with `pad`, the rest of each row from dst_col + width is set to 0. A thread a value.
kernel void copy_cols(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                      constant CopyCols& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    uint span = s.pad != 0 ? s.dst_stride - s.dst_col : s.width;
    if (ulong(i) >= ulong(s.rows) * span) return;
    uint r = i / span, j = i % span;
    dst[ulong(r) * s.dst_stride + s.dst_col + j] =
        j < s.width ? src[ulong(r / s.src_div) * s.src_stride + s.src_col + j] : 0.0f;
}

struct L2Shape {
    uint heads;
    uint width;
    uint token_stride;
    float eps;
};

// ops::l2_norm of each row of `width` values, `heads` rows a token from x + t * token_stride, in place: v = v /
// sqrt(dot(row, row) + eps). One SIMD group (a threadgroup of 32) a row.
kernel void l2_norm_rows(device float* x [[buffer(0)]], constant L2Shape& s [[buffer(1)]],
                         uint group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint t = group / s.heads, h = group % s.heads;
    device float* row = x + ulong(t) * s.token_stride + ulong(h) * s.width;
    float root = precise::sqrt(simd_dot(row, row, s.width, lane) + s.eps);
    for (uint i = lane; i < s.width; i += 32) row[i] = precise::divide(row[i], root);
}

// A store into a cache of half-precision values: `count` values of src as half (rounded to nearest, ties to even, as
// half::f16::from_f32), into dst.
kernel void kv_store(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]],
                     constant Count& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) dst[i] = half(src[i]);
}

// kv_store of K and of V in one dispatch.
kernel void kv_store2(device const float* k [[buffer(0)]], device const float* v [[buffer(1)]],
                      device half* kd [[buffer(2)]], device half* vd [[buffer(3)]], constant Count& s [[buffer(4)]],
                      uint i [[thread_position_in_grid]]) {
    if (i < s.count) {
        kd[i] = half(k[i]);
        vd[i] = half(v[i]);
    }
}

// The Hadamard rotation (tensmath's hadamard) of every chunk of n values (a power of two, at most 1024), one
// threadgroup of n threads a chunk: v = x * (1 / sqrt(n)), then the butterflies of span 1, 2, 4, ... ((u, v) -> (u +
// v, u - v)), each a float operation. Spans below 32 go between the lanes of a SIMD group, larger ones through
// threadgroup memory.
kernel void fwht_chunks(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]],
                        uint c [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    threadgroup float shared[1024];
    float scale = precise::divide(1.0f, precise::sqrt(float(n)));
    float v = x[ulong(c) * n + t] * scale;
    for (uint span = 1; span < 32 && span < n; span *= 2) {
        float other = simd_shuffle_xor(v, ushort(span));
        v = (t & span) == 0 ? v + other : other - v;
    }
    for (uint span = 32; span < n; span *= 2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        shared[t] = v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float other = shared[t ^ span];
        v = (t & span) == 0 ? v + other : other - v;
    }
    x[ulong(c) * n + t] = v;
}

struct AffineShape {
    uint count;
    uint has_bias;
    float scale;
};

// The affine step of a product written in place, a token's row of `count` outputs: y = y * scale + b (b = bias[i], or
// 0 without one), as `finish` applies it.
kernel void affine_rows(device float* y [[buffer(0)]], device const float* bias [[buffer(1)]],
                        constant AffineShape& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < s.count) y[i] = y[i] * s.scale + (s.has_bias != 0 ? bias[i] : 0.0f);
}

// The fast mode's input for formats packed without integer kernels here: the packed values dequantised,
// out[i] = d[i / block] * q[i] (tensmath's PackedRows::values).
struct DequantShape {
    uint count;
    uint block;
};

kernel void dequantise_packed(device const char* qs [[buffer(0)]], device const float* d [[buffer(1)]],
                              device float* out [[buffer(2)]], constant DequantShape& s [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i < s.count) out[i] = d[i / s.block] * float(qs[i]);
}

// The fast mode's input for BF16 weights: each value rounded to the nearest bfloat16, ties to even, NaN quieted
// (tensmath's round_bf16), kept as f32.
kernel void round_bf16(device const float* x [[buffer(0)]], device float* y [[buffer(1)]],
                       constant Count& s [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= s.count) return;
    uint u = as_type<uint>(x[i]);
    uint h = (u & 0x7FFFFFFFu) > 0x7F800000u ? (u >> 16) | 0x40u : (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16;
    y[i] = as_type<float>(h << 16);
}
