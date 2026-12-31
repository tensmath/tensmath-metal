// The fast mode's products of tensmath's `packed.rs` (Precision::Fast), for one token: the weights' integer codes
// times the activations packed into 8-bit blocks (tensmath's PackedRows, Q8_K for the K formats: 256 values a block,
// an f32 scale `da`, and 24 sums), with the CPU's bits.
//
// Within a block the products are integers, and integer sums are exact in any order: each lane adds the products of
// its positions (lane k: k, k + 32, ... of the block, each weighted by its sub-block's integer scale) and simd_sum
// adds the lanes. The block's float32 step is then the definition's, made by every lane alike (simd_sum gives all
// lanes the same sums), block after block in order:
//
//   Q4_K   y = fma(da, fma(d, I, -(dmin * M)), y)    I = sum over sub-blocks of sc[s] * sum q*a, M = sum m[s] * sum a
//   Q6_K   y = fma(d * da, I, y)                     I = sum over sub-blocks of 16 of sc[s] * sum (q - 32)*a
//
// tensmath-cuda's few-token fast products add their terms in an order of their own and differ from the CPU in the
// last bits; these follow the definition, so the fast mode is the CPU's on an Apple GPU too.

// What a fast product kernel is told: rows `first .. first + rows` of a matrix of rows of `row_bytes` bytes of `cols`
// values, times one packed activation row.
struct FastShape {
    uint cols;
    uint row_bytes;
    uint first;
    uint rows;
    uint n;  // packed activation rows (tokens)
    // The affine step of tensmath's linear_rows, applied as the products are written (fast_one_, fast_two_,
    // fast_many_): v * scale + b, b = bias[first + r] with has_bias, else 0. The other kernels leave it to `finish`.
    uint affine;
    uint has_bias;
    float scale;
};

// A product as a fast kernel writes it: with the affine step where the shape asks for it.
static inline float fast_finish(float v, uint r, device const float* bias, FastShape s) {
    if (s.affine != 0) v = v * s.scale + (s.has_bias != 0 ? bias[s.first + r] : 0.0f);
    return v;
}

// The integer sums need no order, so a lane need not take the positions the exact mode gives it: the kernels below
// take four or sixteen consecutive bytes a load, where the exact mode's lane takes bytes 32 apart one at a time (the
// loads were what bounded the first fast kernels: 102 to 123 GB/s, no faster than exact).
//
// Each kernel is a template over R, the weight rows a SIMD group takes, and T, the tokens it takes at once: a block's
// codes are read and decoded once for its T tokens. fast_one_<format> is R = 8, T = 1; fast_many_<format> R = 4,
// T = 4, passes of 4 tokens for more. Each (row, token) adds its blocks' float32 terms in block order whatever T is,
// so every value is the CPU's. fast_two_<format> is R = 4, T = 2, for two tokens (one drafted token to check), which
// the 4-token kernel took at nearly the cost of four. src/lib.rs launches them with the same numbers.
#define FAST_ONE_ROWS 1
#define FAST_TWO_ROWS 4
#define FAST_MANY_ROWS 4
#define FAST_MANY_TOKENS 4

// Q4_K: each quad of lanes (quad = lane / 4) takes one block of a run of 8 consecutive blocks, and lane c = lane % 4
// takes the block's 32-byte run c of codes (sub-blocks 2 c from the low nibbles, 2 c + 1 from the high), with two
// 16-byte loads, and the 64 activations of each token they meet. A block's integer sums are added across its quad
// alone (two shuffles), and each block's float32 term is folded into the row's sum in block order (every lane alike,
// the quads' terms brought by shuffles). One block a whole SIMD group (two 32-lane sums a block and row) ran a Q4_K
// 14336 x 4096 product at 115 GB/s on an M6; this, at 134.
//
// a: the packed values (cols a token); da: a scale a block; sums: 24 a block (the last 8, the sums of 32 values that
// the minimums are weighted by).
//
// Q5_K (Q5 true) is Q4_K with a fifth bit to each code: blocks of 176 bytes, the codes from byte 48, and the fifth
// bit of position l of sub-block s is bit s of qh byte l (bytes 16 .. 48), as tensmath's k4_block reads it. A lane
// reads the 32 qh bytes with two 16-byte loads (a block is 176 bytes, so it starts at a multiple of 16).
template <uint R, uint T, bool Q5>
static inline void fast_k4(device const uchar* w, device const char* a, device const float* da,
                           device const short* sums, device float* y, device const float* bias, FastShape s, Out o, uint r0, uint lane) {
    const uint block_bytes = Q5 ? 176 : 144, codes_at = Q5 ? 48 : 16;
    if (r0 >= s.rows) return;
    uint nrows = min(R, s.rows - r0);
    uint blocks = s.cols / 256, tblocks = s.cols / 256;
    uint quad = lane / 4, c = lane % 4;
    for (uint t0 = 0; t0 < s.n; t0 += T) {
        uint count = min(T, s.n - t0);
        float acc[R][T];
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < T; t++) acc[r][t] = 0.0f;
        for (uint blk0 = 0; blk0 < blocks; blk0 += 8) {
            uint blk = blk0 + quad;
            bool mine = blk < blocks;
            int4 alo[T][2], ahi[T][2];
            float dab[T];
            int sum_lo[T], sum_hi[T];
            for (uint t = 0; t < T; t++) {
                dab[t] = 0.0f;
                sum_lo[t] = 0;
                sum_hi[t] = 0;
                if (mine && t < count) {
                    uint tb = (t0 + t) * tblocks + blk;
                    device const char* ab = a + ulong(tb) * 256 + 64 * c;
                    for (uint h = 0; h < 2; h++) {
                        alo[t][h] = as_type<int4>(*(device const uint4*)(ab + 16 * h));
                        ahi[t][h] = as_type<int4>(*(device const uint4*)(ab + 32 + 16 * h));
                    }
                    dab[t] = da[tb];
                    sum_lo[t] = int(sums[ulong(tb) * 24 + 16 + 2 * c]);
                    sum_hi[t] = int(sums[ulong(tb) * 24 + 16 + 2 * c + 1]);
                } else {
                    for (uint h = 0; h < 2; h++) {
                        alo[t][h] = int4(0);
                        ahi[t][h] = int4(0);
                    }
                }
            }
            for (uint r = 0; r < R; r++) {
                if (r >= nrows) break;
                int part[T], mins[T];
                float d = 0.0f, dmin = 0.0f;
                for (uint t = 0; t < T; t++) {
                    part[t] = 0;
                    mins[t] = 0;
                }
                if (mine) {
                    device const uchar* b = w + ulong(s.first + r0 + r) * s.row_bytes + block_bytes * blk;
                    uint4 qh[2] = {uint4(0), uint4(0)};
                    if (Q5) {
                        qh[0] = *(device const uint4*)(b + 16);
                        qh[1] = *(device const uint4*)(b + 32);
                    }
                    uint sc_lo, m_lo, sc_hi, m_hi;
                    scale_min_k4(2 * c, b + 4, sc_lo, m_lo);
                    scale_min_k4(2 * c + 1, b + 4, sc_hi, m_hi);
                    int dlo[T], dhi[T];
                    for (uint t = 0; t < T; t++) {
                        dlo[t] = 0;
                        dhi[t] = 0;
                    }
                    for (uint h = 0; h < 2; h++) {
                        // 16 code bytes; their nibbles meet 16 activations of each sub-block.
                        uint4 codes = *(device const uint4*)(b + codes_at + 32 * c + 16 * h);
                        for (uint v = 0; v < 4; v++) {
                            uint word = codes[v];
                            // The fifth bits of these four positions (16 h + 4 v + e): bits 2 c and 2 c + 1 of their
                            // qh bytes, moved to bit 4.
                            uint fifth = Q5 ? qh[h][v] : 0u;
                            for (uint t = 0; t < T; t++) {
                                char4 x_lo = as_type<char4>(as_type<uint4>(alo[t][h])[v]);
                                char4 x_hi = as_type<char4>(as_type<uint4>(ahi[t][h])[v]);
                                for (uint e = 0; e < 4; e++) {
                                    uint bits = (fifth >> (8 * e)) & 255u;
                                    uint q_lo = ((word >> (8 * e)) & 15u) | (((bits >> (2 * c)) & 1u) << 4);
                                    uint q_hi = ((word >> (8 * e + 4)) & 15u) | (((bits >> (2 * c + 1)) & 1u) << 4);
                                    dlo[t] += int(q_lo) * int(x_lo[e]);
                                    dhi[t] += int(q_hi) * int(x_hi[e]);
                                }
                            }
                        }
                    }
                    for (uint t = 0; t < T; t++) {
                        part[t] = int(sc_lo) * dlo[t] + int(sc_hi) * dhi[t];
                        mins[t] = int(m_lo) * sum_lo[t] + int(m_hi) * sum_hi[t];
                    }
                    d = half_to_float(le16(b));
                    dmin = half_to_float(le16(b + 2));
                }
                for (uint t = 0; t < T; t++) {
                    if (t >= count) break;
                    // The block's sums across its quad (integers: exact in any order).
                    int p = part[t] + simd_shuffle_xor(part[t], ushort(1));
                    p += simd_shuffle_xor(p, ushort(2));
                    int m = mins[t] + simd_shuffle_xor(mins[t], ushort(1));
                    m += simd_shuffle_xor(m, ushort(2));
                    float inner = fma(d, float(p), -(dmin * float(m)));
                    // The blocks' terms into the (row, token) sum, in block order.
                    float sum = acc[r][t];
                    for (uint q = 0; q < 8; q++) {
                        if (blk0 + q >= blocks) break;
                        float dq = simd_shuffle(dab[t], ushort(4 * q)), iq = simd_shuffle(inner, ushort(4 * q));
                        sum = fma(dq, iq, sum);
                    }
                    acc[r][t] = sum;
                }
            }
        }
        if (lane == 0)
            for (uint r = 0; r < nrows; r++)
                for (uint t = 0; t < count; t++) y[ulong(r0 + r) * o.row_step + ulong(t0 + t) * o.token_step] = fast_finish(acc[r][t], r0 + r, bias, s);
    }
}

// Q6_K: lane l takes, in half h = l / 16, ql bytes j .. j + 3 (j = 4 (l % 16)): below 32 their low nibbles are
// positions j .. j + 3 of group 0 and their high nibbles of group 2, from 32 on positions j - 32 .. of groups 1 and 3;
// their top two bits are in qh bytes (j % 32) .. + 3 of the half. Every four consecutive positions share one
// sub-block of 16, so a lane needs two scales. A block is 210 bytes, so it starts at an even offset alone: 16-bit
// loads. The block's integer sum across the SIMD group (simd_sum), then y = fma(d * da, I, y) in block order.
template <uint R, uint T>
static inline void fast_q6_k(device const uchar* w, device const char* a, device const float* da,
                             device const short* sums, device float* y, device const float* bias, FastShape s, Out o, uint r0, uint lane) {
    (void)sums;  // Q6_K has no minimums: the block sums are not read.
    if (r0 >= s.rows) return;
    uint nrows = min(R, s.rows - r0);
    uint blocks = s.cols / 256;
    uint h = lane / 16, j = 4 * (lane % 16), pos = j % 32;
    uint g_lo = j < 32 ? 0 : 1, g_hi = g_lo + 2;
    for (uint t0 = 0; t0 < s.n; t0 += T) {
        uint count = min(T, s.n - t0);
        float acc[R][T];
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < T; t++) acc[r][t] = 0.0f;
        for (uint blk = 0; blk < blocks; blk++) {
            char4 alo[T], ahi[T];
            float dab[T];
            for (uint t = 0; t < T; t++) {
                uint tb = (t0 + min(t, count - 1)) * blocks + blk;
                device const char* ab = a + ulong(tb) * 256 + 128 * h + pos;
                alo[t] = *(device const char4*)(ab + 32 * g_lo);
                ahi[t] = *(device const char4*)(ab + 32 * g_hi);
                dab[t] = da[tb];
            }
            for (uint r = 0; r < R; r++) {
                if (r >= nrows) break;
                device const uchar* b = w + ulong(s.first + r0 + r) * s.row_bytes + 210 * blk;
                uint ql = le16(b + 64 * h + j) | (le16(b + 64 * h + j + 2) << 16);
                uint qh = le16(b + 128 + 32 * h + pos) | (le16(b + 128 + 32 * h + pos + 2) << 16);
                int sc_lo = int(as_type<char>(b[192 + 8 * h + 2 * g_lo + pos / 16]));
                int sc_hi = int(as_type<char>(b[192 + 8 * h + 2 * g_hi + pos / 16]));
                int qlo[4], qhi[4];
                for (uint e = 0; e < 4; e++) {
                    uint bits = (qh >> (8 * e)) & 255u;
                    qlo[e] = int(((ql >> (8 * e)) & 15u) | (((bits >> (2 * g_lo)) & 3u) << 4)) - 32;
                    qhi[e] = int(((ql >> (8 * e + 4)) & 15u) | (((bits >> (2 * g_hi)) & 3u) << 4)) - 32;
                }
                float d = half_to_float(le16(b + 208));
                for (uint t = 0; t < T; t++) {
                    if (t >= count) break;
                    int dlo = 0, dhi = 0;
                    for (uint e = 0; e < 4; e++) {
                        dlo += qlo[e] * int(alo[t][e]);
                        dhi += qhi[e] * int(ahi[t][e]);
                    }
                    int i = simd_sum(sc_lo * dlo + sc_hi * dhi);
                    acc[r][t] = fma(d * dab[t], float(i), acc[r][t]);
                }
            }
        }
        if (lane == 0)
            for (uint r = 0; r < nrows; r++)
                for (uint t = 0; t < count; t++) y[ulong(r0 + r) * o.row_step + ulong(t0 + t) * o.token_step] = fast_finish(acc[r][t], r0 + r, bias, s);
    }
}

#define FAST_KERNEL(NAME, BODY, R, T)                                                                             \
    kernel void NAME(device const uchar* w [[buffer(0)]], device const char* a [[buffer(1)]],                  \
                     device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],             \
                     device float* y [[buffer(4)]], device const float* bias [[buffer(5)]],                    \
                     constant FastShape& s [[buffer(6)]], uint group [[threadgroup_position_in_grid]],         \
                     uint simd [[simdgroup_index_in_threadgroup]], uint simds [[simdgroups_per_threadgroup]],  \
                     uint lane [[thread_index_in_simdgroup]]) {                                                \
        BODY(R, T)(w, a, da, sums, y, bias, s, by_rows(s.n), (group * simds + simd) * R, lane);                \
    }

#define FAST_Q4_K(R, T) fast_k4<R, T, false>
#define FAST_Q5_K(R, T) fast_k4<R, T, true>
FAST_KERNEL(fast_one_q4_k, FAST_Q4_K, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q4_k, FAST_Q4_K, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q4_k, FAST_Q4_K, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_q5_k, FAST_Q5_K, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q5_k, FAST_Q5_K, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q5_k, FAST_Q5_K, FAST_MANY_ROWS, FAST_MANY_TOKENS)
#define FAST_Q6_K(R, T) fast_q6_k<R, T>
FAST_KERNEL(fast_one_q6_k, FAST_Q6_K, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q6_k, FAST_Q6_K, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q6_k, FAST_Q6_K, FAST_MANY_ROWS, FAST_MANY_TOKENS)

// A mixture's experts, fast (Metal's names for tensmath-cuda's linear_fast_moe_ and linear_mma_moe_), the bodies of
// the dense kernels: fast_one_moe_<format>, a token's slots (slot y = group.y takes expert ids[y]'s rows, with packed
// row y where `per_slot`, else the one packed row, into y + y * rows); fast_moe_<format>, a prompt's runs (run z:
// expert e, first, m; packed rows first .. first + m into y[(first + t) * ld + r]). Each value v as v * scales[e] + 0
// with `affine` (the shape's affine step without a bias).
struct FastMoeShape {
    uint cols;
    uint row_bytes;
    uint expert_rows;
    uint row_offset;
    uint rows;
    uint step;            // fast_moe_: ld
    uint has_scales;
    uint affine;
    uint per_slot;
    uint block;           // the packing's block: 256 (Q8_K) or 32 (Q8_0, Q8_1)
    uint sums_per_block;  // shorts a block: 24 (Q8_K), 1 (Q8_0) or 2 (Q8_1: a float)
};

#define FAST_MOE_KERNELS(FORMAT, BODY) FAST_MOE_KERNELS_WITH(FORMAT, BODY, BODY, FAST_ONE_ROWS)
// ONE_BODY and ONE_ROWS: the body and rows a SIMD group of one token's kernel (the 32-value formats': a lane a row).
#define FAST_MOE_KERNELS_WITH(FORMAT, BODY, ONE_BODY, ONE_ROWS)                                                   \
    kernel void fast_one_moe_##FORMAT(device const uchar* w [[buffer(0)]], device const uint* ids [[buffer(1)]], \
                                      device const char* a [[buffer(2)]], device const float* da [[buffer(3)]], \
                                      device const short* sums [[buffer(4)]], device float* y [[buffer(5)]],   \
                                      device const float* scales [[buffer(6)]],                                 \
                                      constant FastMoeShape& m [[buffer(7)]],                                   \
                                      uint2 group [[threadgroup_position_in_grid]],                             \
                                      uint simd [[simdgroup_index_in_threadgroup]],                             \
                                      uint simds [[simdgroups_per_threadgroup]],                                \
                                      uint lane [[thread_index_in_simdgroup]]) {                                \
        uint slot = group.y, e = ids[slot], p = m.per_slot != 0 ? slot : 0, pb = m.cols / m.block;            \
        FastShape s = {m.cols, m.row_bytes, e * m.expert_rows + m.row_offset, m.rows, 1, m.affine, 0,            \
                       m.has_scales != 0 ? scales[e] : 1.0f};                                                    \
        ONE_BODY(ONE_ROWS, 1)(w, a + ulong(p) * m.cols, da + ulong(p) * pb,                                    \
                              sums + ulong(p) * pb * m.sums_per_block, y + ulong(slot) * m.rows, y, s,          \
                              Out{1, 1, 1.0f, 0}, (group.x * simds + simd) * ONE_ROWS, lane);                   \
    }                                                                                                             \
    kernel void fast_moe_##FORMAT(device const uchar* w [[buffer(0)]], device const uint* runs [[buffer(1)]],   \
                                  device const char* a [[buffer(2)]], device const float* da [[buffer(3)]],     \
                                  device const short* sums [[buffer(4)]], device float* y [[buffer(5)]],       \
                                  device const float* scales [[buffer(6)]], constant FastMoeShape& m [[buffer(7)]], \
                                  uint3 group [[threadgroup_position_in_grid]],                                 \
                                  uint simd [[simdgroup_index_in_threadgroup]],                                 \
                                  uint simds [[simdgroups_per_threadgroup]],                                    \
                                  uint lane [[thread_index_in_simdgroup]]) {                                    \
        uint e = runs[3 * group.z], first = runs[3 * group.z + 1], count = runs[3 * group.z + 2];               \
        uint pb = m.cols / m.block;                                                                             \
        FastShape s = {m.cols, m.row_bytes, e * m.expert_rows + m.row_offset, m.rows, count, m.affine, 0,        \
                       m.has_scales != 0 ? scales[e] : 1.0f};                                                    \
        BODY(FAST_MANY_ROWS, FAST_MANY_TOKENS)(w, a + ulong(first) * m.cols, da + ulong(first) * pb,            \
                                               sums + ulong(first) * pb * m.sums_per_block,                     \
                                               y + ulong(first) * m.step, y, s, Out{1, m.step, 1.0f, 0},        \
                                               (group.x * simds + simd) * FAST_MANY_ROWS, lane);                \
    }

FAST_MOE_KERNELS(q4_k, FAST_Q4_K)
FAST_MOE_KERNELS(q5_k, FAST_Q5_K)
FAST_MOE_KERNELS(q6_k, FAST_Q6_K)

// ---- packing the activations: tensmath's packing::quantize_row_q8_k ------------------------------------------
//
// One SIMD group a block of 256 values (lane l: positions l, l + 32, ...). The block's maximum is the first value
// whose magnitude is the largest (the reference's strict `>` taken in order; a NaN never wins), found as (magnitude,
// position) with ties to the earlier position; then iscale = -127 / mx, each value round-half-even(iscale v) and at
// most 127 (a NaN, which min ignores, becomes 127, as Rust's f32::min), d = 1 / iscale; an all-zero block packs to
// zeros with d = 0. The sums (16 of 16 values, 8 of 32) are integer sums, exact in any order.

struct PackShape {
    uint cols;
    uint blocks;  // blocks of all the rows
};

kernel void pack_q8k(device const float* x [[buffer(0)]], device char* qs [[buffer(1)]], device float* d [[buffer(2)]],
                     device short* sums [[buffer(3)]], constant PackShape& s [[buffer(4)]],
                     uint group [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                     uint simds [[simdgroups_per_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup char packed[8][256];
    uint blk = group * simds + simd;
    bool live = blk < s.blocks;
    device const float* v = x + ulong(min(blk, s.blocks - 1)) * 256;
    float vals[8];
    float amax = 0.0f, mx = 0.0f;
    uint at = 0xFFFFFFFFu;
    for (uint g = 0; g < 8; g++) {
        vals[g] = v[32 * g + lane];
        if (abs(vals[g]) > amax) {
            amax = abs(vals[g]);
            mx = vals[g];
            at = 32 * g + lane;
        }
    }
    for (ushort step = 16; step > 0; step /= 2) {
        float o_amax = simd_shuffle_xor(amax, step), o_mx = simd_shuffle_xor(mx, step);
        uint o_at = simd_shuffle_xor(at, step);
        if (o_amax > amax || (o_amax == amax && o_at < at)) {
            amax = o_amax;
            mx = o_mx;
            at = o_at;
        }
    }
    if (amax == 0.0f) {
        for (uint g = 0; g < 8; g++) packed[simd][32 * g + lane] = 0;
        if (live && lane == 0) d[blk] = 0.0f;
    } else {
        float iscale = precise::divide(-127.0f, mx);
        for (uint g = 0; g < 8; g++) packed[simd][32 * g + lane] = char(int(min(rint(iscale * vals[g]), 127.0f)));
        if (live && lane == 0) d[blk] = precise::divide(1.0f, iscale);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (live) {
        for (uint g = 0; g < 8; g++) qs[ulong(blk) * 256 + 32 * g + lane] = packed[simd][32 * g + lane];
        if (lane < 24) {
            uint from = lane < 16 ? 16 * lane : 32 * (lane - 16), count = lane < 16 ? 16 : 32;
            int total = 0;
            for (uint i = 0; i < count; i++) total += int(packed[simd][from + i]);
            sums[ulong(blk) * 24 + lane] = short(total);
        }
    }
}

// ---- Q8_0: tensmath's packing::quantize_row_q8_0 and the legacy formats' fast product -------------------------
//
// Packing, one thread a block of 32: amax the largest magnitude (a NaN never wins: fmax), d = amax / 127, each value
// round-half-away(v * (1 / d)) (0 where d is 0; a NaN becomes 0, as Rust's saturating cast), the scale kept as d
// rounded to half precision and widened again, and the block's sum.
kernel void pack_q8_0(device const float* x [[buffer(0)]], device char* qs [[buffer(1)]], device float* d [[buffer(2)]],
                      device short* sums [[buffer(3)]], constant PackShape& s [[buffer(4)]],
                      uint blk [[thread_position_in_grid]]) {
    if (blk >= s.blocks) return;
    device const float* v = x + ulong(blk) * 32;
    float amax = 0.0f;
    for (uint i = 0; i < 32; i++) amax = fmax(amax, abs(v[i]));
    float dd = precise::divide(amax, 127.0f);
    float idv = dd != 0.0f ? precise::divide(1.0f, dd) : 0.0f;
    int total = 0;
    for (uint i = 0; i < 32; i++) {
        float r = round(v[i] * idv);
        int q = isnan(r) ? 0 : int(r);
        qs[ulong(blk) * 32 + i] = char(q);
        total += q;
    }
    d[blk] = float(half(dd));
    sums[blk] = short(total);
}

// tensmath's packing::quantize_row_q8_1: pack_q8_0's values and scales, and each block's sum s = f16(total * dd), with
// total the integer sum of its values and dd the scale before its rounding, written as a float where pack_q8_0 writes
// its 16-bit sum (two shorts a block: the products read it as a float).
kernel void pack_q8_1(device const float* x [[buffer(0)]], device char* qs [[buffer(1)]], device float* d [[buffer(2)]],
                      device short* sums [[buffer(3)]], constant PackShape& s [[buffer(4)]],
                      uint blk [[thread_position_in_grid]]) {
    if (blk >= s.blocks) return;
    device const float* v = x + ulong(blk) * 32;
    float amax = 0.0f;
    for (uint i = 0; i < 32; i++) amax = fmax(amax, abs(v[i]));
    float dd = precise::divide(amax, 127.0f);
    float idv = dd != 0.0f ? precise::divide(1.0f, dd) : 0.0f;
    int total = 0;
    for (uint i = 0; i < 32; i++) {
        float r = round(v[i] * idv);
        int q = isnan(r) ? 0 : int(r);
        qs[ulong(blk) * 32 + i] = char(q);
        total += q;
    }
    d[blk] = float(half(dd));
    ((device float*)sums)[blk] = float(half(float(total) * dd));
}

// The fast product of the legacy formats (KIND 0 Q8_0, 1 Q4_0, 2 Q5_0) with Q8_0-packed rows: per block of 32, I =
// sum w*a and y = fma(dw * da, I, y), the blocks in order; w = q, q - 8 or q - 16 (tensmath's packed.rs). KIND 5 Q4_1
// and 6 Q5_1, with Q8_1-packed rows: w = q (the code), and y = fma(dw * da, I, fma(mw, sa, y)) with the block's
// minimum mw (bytes 2 .. 4) and the packed block's sum sa (a float where Q8_0 keeps its 16-bit sum). As fast_k4:
// a quad of lanes a block of a run of 8, lane c of the quad the block's elements 8 c .. 8 c + 7 and the 8 activations
// they meet (16-bit loads: blocks of 34, 18 and 22 bytes are 2-aligned); the block's sum across its quad; its term
// folded into the (row, token) sum in block order. Element j of Q4_0 is the low nibble of qs[j] below 16 and the high
// nibble of qs[j - 16] from 16; Q5_0 adds bit j of qh as the fifth bit.
// The 32-value formats' blocks by KIND: their bytes, where their 16 code bytes start, their fifth bits (Q5_0, Q5_1), and
// code j as the integer the product multiplies.
#define LEGACY_BLOCK_BYTES(KIND) \
    ((KIND) == 0 ? 34 : (KIND) == 1 ? 18 : (KIND) == 2 ? 22 : (KIND) == 3 ? 18 : (KIND) == 4 ? 17 : (KIND) == 5 ? 20 : (KIND) == 6 ? 24 : 18)
// Where packed block blk's 32 weights are: block blk, or for KIND 7 (Q2_0: blocks of 64 in 18 bytes, `f16 d; u8 qs[16]`, value j's code
// bits 2 (j % 4) of qs[j / 4], w = the code - 1) half blk % 2 of block blk / 2, whose scale both halves have.
#define LEGACY_BLOCK_AT(KIND, blk) ((KIND) == 7 ? 18 * ((blk) / 2) : LEGACY_BLOCK_BYTES(KIND) * (blk))
// Whether the format has minimums (Q4_1, Q5_1).
#define LEGACY_MIN(KIND) ((KIND) == 5 || (KIND) == 6)
#define LEGACY_CODES_AT(KIND) ((KIND) == 2 ? 6 : (KIND) == 4 ? 1 : (KIND) == 5 ? 4 : (KIND) == 6 ? 8 : 2)
#define LEGACY_QH(KIND, b) \
    ((KIND) == 2 ? (le16(b + 2) | (le16(b + 4) << 16)) : (KIND) == 6 ? (le16(b + 4) | (le16(b + 6) << 16)) : 0u)
template <uint KIND>
static inline int legacy_code(uint nibble, uint qh, uint j) {
    if (KIND == 1) return int(nibble) - 8;
    if (KIND == 2) return int(nibble | (((qh >> j) & 1u) << 4)) - 16;
    if (KIND == 3) return iq4nl_value(nibble);
    if (KIND == 4) return fp4_value(nibble);
    if (KIND == 5) return int(nibble);
    return int(nibble | (((qh >> j) & 1u) << 4));
}

template <uint R, uint T, uint KIND>
static inline void fast_legacy(device const uchar* w, device const char* a, device const float* da,
                               device const short* sums, device float* y, device const float* bias, FastShape s, Out o, uint r0, uint lane) {
    (void)sums;
    if (r0 >= s.rows) return;
    uint nrows = min(R, s.rows - r0);
    uint blocks = s.cols / 32;
    uint quad = lane / 4, c = lane % 4;
    for (uint t0 = 0; t0 < s.n; t0 += T) {
        uint count = min(T, s.n - t0);
        float acc[R][T];
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < T; t++) acc[r][t] = 0.0f;
        for (uint blk0 = 0; blk0 < blocks; blk0 += 8) {
            uint blk = blk0 + quad;
            bool mine = blk < blocks;
            char4 x0[T], x1[T];
            float dab[T], sab[T];
            for (uint t = 0; t < T; t++) {
                dab[t] = 0.0f;
                sab[t] = 0.0f;
                x0[t] = char4(0);
                x1[t] = char4(0);
                if (mine && t < count) {
                    uint tb = (t0 + t) * blocks + blk;
                    device const char* ab = a + ulong(tb) * 32 + 8 * c;
                    x0[t] = *(device const char4*)(ab);
                    x1[t] = *(device const char4*)(ab + 4);
                    dab[t] = da[tb];
                    if (LEGACY_MIN(KIND)) sab[t] = ((device const float*)sums)[tb];
                }
            }
            for (uint r = 0; r < R; r++) {
                if (r >= nrows) break;
                int part[T];
                float dw = 0.0f, mw = 0.0f;
                for (uint t = 0; t < T; t++) part[t] = 0;
                if (mine) {
                    device const uchar* b = w + ulong(s.first + r0 + r) * s.row_bytes + LEGACY_BLOCK_AT(KIND, blk);
                    dw = KIND == 4 ? e8m0_half(b[0]) : half_to_float(le16(b));
                    if (LEGACY_MIN(KIND)) mw = half_to_float(le16(b + 2));
                    int q[8];
                    if (KIND == 0) {
                        for (uint e = 0; e < 4; e++) {
                            uint pair = le16(b + 2 + 8 * c + 2 * e);
                            q[2 * e] = int(as_type<char>(uchar(pair & 255u)));
                            q[2 * e + 1] = int(as_type<char>(uchar(pair >> 8)));
                        }
                    } else if (KIND == 7) {
                        uint codes = le16(b + 2 + 8 * (blk & 1u) + 2 * c);
                        for (uint e = 0; e < 8; e++) q[e] = int((codes >> (2 * e)) & 3u) - 1;
                    } else {
                        // The nibbles of elements 8 c ..: qs[8 (c & 1) ..], high nibbles from element 16 on.
                        uint shift = c >= 2 ? 4 : 0;
                        uint qs_at = LEGACY_CODES_AT(KIND) + 8 * (c & 1);
                        uint qh = LEGACY_QH(KIND, b);
                        for (uint e = 0; e < 4; e++) {
                            // MXFP4's blocks are 17 bytes: its codes a byte at a time.
                            uint pair = KIND == 4 ? uint(b[qs_at + 2 * e]) | (uint(b[qs_at + 2 * e + 1]) << 8)
                                                  : le16(b + qs_at + 2 * e);
                            for (uint k = 0; k < 2; k++) {
                                int nibble = int((pair >> (8 * k + shift)) & 15u);
                                uint j = 8 * c + 2 * e + k;
                                q[2 * e + k] = legacy_code<KIND>(uint(nibble), qh, j);
                            }
                        }
                    }
                    for (uint t = 0; t < T; t++) {
                        int sum = 0;
                        for (uint e = 0; e < 4; e++) sum += q[e] * int(x0[t][e]) + q[4 + e] * int(x1[t][e]);
                        part[t] = sum;
                    }
                }
                for (uint t = 0; t < T; t++) {
                    if (t >= count) break;
                    int p = part[t] + simd_shuffle_xor(part[t], ushort(1));
                    p += simd_shuffle_xor(p, ushort(2));
                    float scale = dw * dab[t];
                    float sum = acc[r][t];
                    for (uint qd = 0; qd < 8; qd++) {
                        if (blk0 + qd >= blocks) break;
                        float sq = simd_shuffle(scale, ushort(4 * qd));
                        int iq = simd_shuffle(p, ushort(4 * qd));
                        if (LEGACY_MIN(KIND)) {
                            float mq = simd_shuffle(mw, ushort(4 * qd)), saq = simd_shuffle(sab[t], ushort(4 * qd));
                            sum = fma(mq, saq, sum);
                        }
                        sum = fma(sq, float(iq), sum);
                    }
                    acc[r][t] = sum;
                }
            }
        }
        if (lane == 0)
            for (uint r = 0; r < nrows; r++)
                for (uint t = 0; t < count; t++) y[ulong(r0 + r) * o.row_step + ulong(t0 + t) * o.token_step] = fast_finish(acc[r][t], r0 + r, bias, s);
    }
}

// One token of the 32-value formats, a lane a whole row (fast_one_<format> of these: FAST_ROW_LANES rows a SIMD
// group). Each lane decodes its row's blocks in order and folds each block's term into its own sum, y = fma(dw * da,
// I, y), as the definition orders it, with no value passed between lanes; the token's activations are the same for
// every lane. The quad kernel above passes every block's term along by shuffles, which made it read at a quarter of
// the K formats' rate.
template <uint R, uint T, uint KIND>
static inline void fast_legacy_rows(device const uchar* w, device const char* a, device const float* da,
                                    device const short* sums, device float* y, device const float* bias, FastShape s,
                                    Out o, uint r0, uint lane) {
    uint r = r0 + lane;
    if (r >= s.rows) return;
    uint blocks = s.cols / 32;
    device const uchar* row = w + ulong(s.first + r) * s.row_bytes;
    for (uint t = 0; t < s.n; t++) {
        float acc = 0.0f;
        device const char* at = a + ulong(t) * s.cols;
        for (uint blk = 0; blk < blocks; blk++) {
            device const uchar* b = row + LEGACY_BLOCK_AT(KIND, blk);
            uint qh = LEGACY_QH(KIND, b);
            device const char4* x4 = (device const char4*)(at + 32 * blk);
            int dot = 0;
            if (KIND == 0) {
                // 32 signed codes from byte 2, two at a time.
                for (uint k = 0; k < 8; k++) {
                    char4 x = x4[k];
                    uint lo = le16(b + 2 + 4 * k), hi = le16(b + 4 + 4 * k);
                    dot += int(as_type<char>(uchar(lo & 255u))) * int(x[0]) + int(as_type<char>(uchar(lo >> 8))) * int(x[1]) +
                           int(as_type<char>(uchar(hi & 255u))) * int(x[2]) + int(as_type<char>(uchar(hi >> 8))) * int(x[3]);
                }
            } else if (KIND == 7) {
                // Eight code bytes, two at a time: eight values.
                for (uint k = 0; k < 4; k++) {
                    uint codes = le16(b + 2 + 8 * (blk & 1u) + 2 * k);
                    char4 lo = x4[2 * k], hi = x4[2 * k + 1];
                    for (uint e = 0; e < 4; e++) {
                        dot += (int((codes >> (2 * e)) & 3u) - 1) * int(lo[e]) + (int((codes >> (8 + 2 * e)) & 3u) - 1) * int(hi[e]);
                    }
                }
            } else {
                // 16 code bytes (from byte 2, 6 for Q5_0, 1 for MXFP4, whose blocks are odd: bytes); value j < 16 the
                // low nibble of byte j, value j + 16 the high one.
                const uint qs_at = LEGACY_CODES_AT(KIND);
                uint bytes[16];
                for (uint k = 0; k < 8; k++) {
                    uint pair = KIND == 4 ? uint(b[qs_at + 2 * k]) | (uint(b[qs_at + 2 * k + 1]) << 8) : le16(b + qs_at + 2 * k);
                    bytes[2 * k] = pair & 255u;
                    bytes[2 * k + 1] = pair >> 8;
                }
                for (uint k = 0; k < 8; k++) {
                    char4 x = x4[k];
                    for (uint e = 0; e < 4; e++) {
                        uint j = 4 * k + e;
                        uint nibble = j < 16 ? (bytes[j & 15u] & 15u) : (bytes[j & 15u] >> 4);
                        int q = legacy_code<KIND>(nibble, qh, j);
                        dot += q * int(x[e]);
                    }
                }
            }
            float dw = KIND == 4 ? e8m0_half(b[0]) : half_to_float(KIND == 4 ? 0u : le16(b));
            // Q4_1, Q5_1: the minimum's term first, mw * sa (sa the packed block's sum, a float in `sums`).
            if (LEGACY_MIN(KIND)) acc = fma(half_to_float(le16(b + 2)), ((device const float*)sums)[ulong(t) * blocks + blk], acc);
            acc = fma(dw * da[ulong(t) * blocks + blk], float(dot), acc);
        }
        y[ulong(r) * o.row_step + ulong(t) * o.token_step] = fast_finish(acc, r, bias, s);
    }
}

#define FAST_Q8_0(R, T) fast_legacy<R, T, 0>
#define FAST_Q4_0(R, T) fast_legacy<R, T, 1>
#define FAST_Q5_0(R, T) fast_legacy<R, T, 2>
#define FAST_Q4_1(R, T) fast_legacy<R, T, 5>
#define FAST_Q5_1(R, T) fast_legacy<R, T, 6>
#define FAST_Q2_0(R, T) fast_legacy<R, T, 7>
FAST_KERNEL(fast_one_q8_0, FAST_Q8_0, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q8_0, FAST_Q8_0, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q8_0, FAST_Q8_0, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_q4_0, FAST_Q4_0, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q4_0, FAST_Q4_0, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q4_0, FAST_Q4_0, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_q5_0, FAST_Q5_0, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q5_0, FAST_Q5_0, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q5_0, FAST_Q5_0, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_q4_1, FAST_Q4_1, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q4_1, FAST_Q4_1, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q4_1, FAST_Q4_1, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_q5_1, FAST_Q5_1, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q5_1, FAST_Q5_1, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q5_1, FAST_Q5_1, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_q2_0, FAST_Q2_0, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q2_0, FAST_Q2_0, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q2_0, FAST_Q2_0, FAST_MANY_ROWS, FAST_MANY_TOKENS)
#define FAST_IQ4_NL(R, T) fast_legacy<R, T, 3>
#define FAST_MXFP4(R, T) fast_legacy<R, T, 4>
FAST_KERNEL(fast_one_iq4_nl, FAST_IQ4_NL, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq4_nl, FAST_IQ4_NL, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq4_nl, FAST_IQ4_NL, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_mxfp4, FAST_MXFP4, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_mxfp4, FAST_MXFP4, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_mxfp4, FAST_MXFP4, FAST_MANY_ROWS, FAST_MANY_TOKENS)
// NVFP4 (packed.rs's product_reference): a lane a row, R rows a SIMD group (the lanes from R idle). Per block of 64,
// for each sub-block s of 16: I = sum w * a (w the codes' KVALUES_FP4 values), then y = fma(dw * da, I, y), dw =
// ue4m3_half(d[s]), da the scale of the packed block of 32 it lies in (2 b + s / 2): the sub-blocks in order, in the
// lane's own sum. Blocks of 36 bytes, so 32-bit loads.
template <uint R, uint T>
static inline void fast_nvfp4_rows(device const uchar* w, device const char* a, device const float* da,
                                   device const short* sums, device float* y, device const float* bias, FastShape s,
                                   Out o, uint r0, uint lane) {
    (void)sums;
    uint r = r0 + lane;
    if (lane >= R || r >= s.rows) return;
    uint blocks = s.cols / 64;
    device const uchar* row = w + ulong(s.first + r) * s.row_bytes;
    for (uint t = 0; t < s.n; t++) {
        float acc = 0.0f;
        device const char* at = a + ulong(t) * s.cols;
        for (uint blk = 0; blk < blocks; blk++) {
            device const uint* b = (device const uint*)(row + 36 * blk);
            uint scales = b[0];
            for (uint sb = 0; sb < 4; sb++) {
                uint lo = b[1 + 2 * sb], hi = b[2 + 2 * sb];
                device const char4* x4 = (device const char4*)(at + 64 * blk + 16 * sb);
                int dot = 0;
                for (uint k = 0; k < 4; k++) {
                    char4 x = x4[k];
                    for (uint e = 0; e < 4; e++) {
                        uint j = 4 * k + e;
                        uint byte = ((j & 7u) < 4 ? lo >> (8 * (j & 3u)) : hi >> (8 * (j & 3u))) & 255u;
                        dot += fp4_value(j < 8 ? (byte & 15u) : (byte >> 4)) * int(x[e]);
                    }
                }
                float dw = ue4m3_half((scales >> (8 * sb)) & 255u);
                acc = fma(dw * da[ulong(t) * (s.cols / 32) + 2 * blk + sb / 2], float(dot), acc);
            }
        }
        y[ulong(r) * o.row_step + ulong(t) * o.token_step] = fast_finish(acc, r, bias, s);
    }
}
#define FAST_NVFP4(R, T) fast_nvfp4_rows<R, T>

// Rows a SIMD group of fast_rows_<format> takes: a lane a row (src/lib.rs's FAST_ROW_LANES).
#define FAST_ROW_LANES 32
#define ROWS_Q8_0(R, T) fast_legacy_rows<R, T, 0>
#define ROWS_Q4_0(R, T) fast_legacy_rows<R, T, 1>
#define ROWS_Q5_0(R, T) fast_legacy_rows<R, T, 2>
#define ROWS_Q4_1(R, T) fast_legacy_rows<R, T, 5>
#define ROWS_Q5_1(R, T) fast_legacy_rows<R, T, 6>
#define ROWS_Q2_0(R, T) fast_legacy_rows<R, T, 7>
#define ROWS_IQ4_NL(R, T) fast_legacy_rows<R, T, 3>
#define ROWS_MXFP4(R, T) fast_legacy_rows<R, T, 4>
FAST_KERNEL(fast_rows_q8_0, ROWS_Q8_0, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_rows_q4_0, ROWS_Q4_0, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_rows_q5_0, ROWS_Q5_0, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_rows_q4_1, ROWS_Q4_1, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_rows_q5_1, ROWS_Q5_1, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_rows_q2_0, ROWS_Q2_0, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_rows_iq4_nl, ROWS_IQ4_NL, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_rows_mxfp4, ROWS_MXFP4, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_one_nvfp4, FAST_NVFP4, FAST_ROW_LANES, 1)
FAST_KERNEL(fast_two_nvfp4, FAST_NVFP4, FAST_ROW_LANES, 2)
FAST_KERNEL(fast_many_nvfp4, FAST_NVFP4, FAST_ROW_LANES, FAST_MANY_TOKENS)
FAST_MOE_KERNELS_WITH(nvfp4, FAST_NVFP4, FAST_NVFP4, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(q8_0, FAST_Q8_0, ROWS_Q8_0, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(q4_0, FAST_Q4_0, ROWS_Q4_0, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(q5_0, FAST_Q5_0, ROWS_Q5_0, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(q4_1, FAST_Q4_1, ROWS_Q4_1, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(q5_1, FAST_Q5_1, ROWS_Q5_1, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(q2_0, FAST_Q2_0, ROWS_Q2_0, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(iq4_nl, FAST_IQ4_NL, ROWS_IQ4_NL, FAST_ROW_LANES)
FAST_MOE_KERNELS_WITH(mxfp4, FAST_MXFP4, ROWS_MXFP4, FAST_ROW_LANES)

// ---- the formats of 16 sub-blocks of small signed values (tensmath's Signed16): Q3_K and IQ4_XS ------------------
//
// A block is d, 16 integer sub-block scales sc and 256 small signed values w (quant/codes.rs); its fast product with
// a Q8_K-packed row is I = sum over s of sc[s] * sum w*a over sub-block s, then y = fma(d * da, I, y), the blocks in
// order (packed.rs's signed16_product), as Q6_K's. Lane l takes values 8 l .. 8 l + 7 of a block (sub-block l / 2);
// the block's integer sum across the SIMD group (simd_sum, exact in any order).

// ---- the IQ grid formats and TQ as integers (tensmath's Signed16: quant/codes.rs, module `iq`) -----------------
//
// s16_group<F>(b, ib, g, q, sc): values 8 g .. 8 g + 7 of sub-block ib (32 values) of the block at b, as integers, and
// their sub-block-of-16's integer scale; s16_d<F>(b) the block's float factor (the dequantiser's power of two moved
// into it); value i is d * sc * q, the dequantiser's to the bit. As tensmath-cuda's iq.cuh's iq_sub_<format>, eight
// values at a time. F: 2 IQ2_XXS, 3 IQ2_XS, 4 IQ2_S, 5 IQ3_XXS, 6 IQ3_S, 7 IQ1_S, 8 IQ1_M, 9 TQ1_0, 10 TQ2_0 (0 Q3_K
// and 1 IQ4_XS are s16_decode's own).
constant uint S16_BLOCK_BYTES[11] = {110, 136, 66, 74, 82, 98, 110, 50, 56, 54, 66};

// Four grid bytes of g from bit `shift`, negated where bits 0 .. 3 of `signs` are set, into q[0 .. 4].
static inline void iq_signed4(ulong g, uint shift, uint signs, thread int* q) {
    for (uint t = 0; t < 4; t++) {
        int v = int((g >> (shift + 8 * t)) & 255u);
        q[t] = ((signs >> t) & 1u) != 0 ? -v : v;
    }
}
// IQ1: grid bytes (signed: -1, 0, 1) of g from bit `shift` as 8 g + delta, into q[0 .. 4].
static inline void iq1_values4(ulong g, uint shift, int delta, thread int* q) {
    for (uint t = 0; t < 4; t++) q[t] = 8 * int(as_type<char>(uchar((g >> (shift + 8 * t)) & 255u))) + delta;
}

template <uint F>
static inline float s16_d(device const uchar* b) {
    if (F == 2 || F == 3 || F == 4 || F == 7) return half_to_float(le16(b)) * 0.125f;
    if (F == 5) return half_to_float(le16(b)) * 0.25f;
    if (F == 6) return half_to_float(le16(b));
    if (F == 8) {
        uint w0 = le16(b + 48), w1 = le16(b + 50), w2 = le16(b + 52), w3 = le16(b + 54);
        return half_to_float((w0 >> 12) | ((w1 >> 8) & 0x00F0u) | ((w2 >> 4) & 0x0F00u) | (w3 & 0xF000u)) * 0.125f;
    }
    return half_to_float(le16(b + (F == 9 ? 52 : 64)));
}

template <uint F>
static inline void s16_group(device const uchar* b, uint ib, uint g, thread int* q, thread int& sc) {
    if (F == 2) {
        uint a0 = le32_2(b + 2 + 8 * ib), a1 = le32_2(b + 6 + 8 * ib);
        sc = 2 * int(a1 >> 28) + 1;
        ulong grid = IQ2XXS_GRID[(a0 >> (8 * g)) & 255u];
        uint s = KSIGNS_IQ2XS[(a1 >> (7 * g)) & 127u];
        iq_signed4(grid, 0, s, q);
        iq_signed4(grid, 32, s >> 4, q + 4);
    } else if (F == 3) {
        uint scales = b[66 + ib];
        sc = 2 * int(g < 2 ? (scales & 15u) : (scales >> 4)) + 1;
        uint v = le16(b + 2 + 2 * (4 * ib + g));
        ulong grid = IQ2XS_GRID[v & 511u];
        uint s = KSIGNS_IQ2XS[v >> 9];
        iq_signed4(grid, 0, s, q);
        iq_signed4(grid, 32, s >> 4, q + 4);
    } else if (F == 4) {
        uint scales = b[74 + ib], qh = b[66 + ib];
        sc = 2 * int(g < 2 ? (scales & 15u) : (scales >> 4)) + 1;
        ulong grid = IQ2S_GRID[uint(b[2 + 4 * ib + g]) | ((qh << (8 - 2 * g)) & 0x300u)];
        uint s = b[34 + 4 * ib + g];
        iq_signed4(grid, 0, s, q);
        iq_signed4(grid, 32, s >> 4, q + 4);
    } else if (F == 5) {
        uint a = le32_2(b + 66 + 4 * ib);
        sc = 2 * int(a >> 28) + 1;
        uint s = KSIGNS_IQ2XS[(a >> (7 * g)) & 127u];
        iq_signed4(ulong(IQ3XXS_GRID[b[2 + 8 * ib + 2 * g]]), 0, s, q);
        iq_signed4(ulong(IQ3XXS_GRID[b[2 + 8 * ib + 2 * g + 1]]), 0, s >> 4, q + 4);
    } else if (F == 6) {
        sc = 1 + 2 * int((b[106 + ib / 2] >> (4 * (ib % 2))) & 15u);
        uint h = b[66 + ib];
        uint g1 = IQ3S_GRID[uint(b[2 + 8 * ib + 2 * g]) | ((h << (8 - 2 * g)) & 256u)];
        uint g2 = IQ3S_GRID[uint(b[2 + 8 * ib + 2 * g + 1]) | ((h << (7 - 2 * g)) & 256u)];
        uint s = b[74 + 4 * ib + g];
        iq_signed4(ulong(g1), 0, s, q);
        iq_signed4(ulong(g2), 0, s >> 4, q + 4);
    } else if (F == 7) {
        uint h = le16(b + 34 + 2 * ib);
        sc = 2 * int((h >> 12) & 7u) + 1;
        int delta = (h & 0x8000u) != 0 ? -1 : 1;
        ulong grid = IQ1S_GRID[uint(b[2 + 4 * ib + g]) | (((h >> (3 * g)) & 7u) << 8)];
        iq1_values4(grid, 0, delta, q);
        iq1_values4(grid, 32, delta, q + 4);
    } else if (F == 8) {
        uint word = le16(b + 48 + 2 * (ib / 2));
        sc = 2 * int((word >> (6 * (ib % 2) + (g < 2 ? 0 : 3))) & 7u) + 1;
        uint hb = b[32 + 2 * ib + g / 2];
        uint index = uint(b[4 * ib + g]) | ((hb << ((g % 2) != 0 ? 4 : 8)) & 0x700u);
        int delta = (hb & ((g % 2) != 0 ? 0x80u : 0x08u)) != 0 ? -1 : 1;
        ulong grid = IQ1S_GRID[index];
        iq1_values4(grid, 0, delta, q);
        iq1_values4(grid, 32, delta, q + 4);
    } else if (F == 9) {
        sc = 1;
        for (uint e = 0; e < 8; e++) q[e] = tq1_value(b, 32 * ib + 8 * g + e);
    } else {
        sc = 1;
        uint h = ib / 4, l = ib % 4;
        for (uint e = 0; e < 8; e++) q[e] = int((b[32 * h + 8 * g + e] >> (2 * l)) & 3u) - 1;
    }
}

// Values 8 l .. 8 l + 7 of a block of format F (0 Q3_K, 1 IQ4_XS, from 2 s16_group's), its sub-block's scale, and the
// block's d.
template <uint F>
static inline float s16_decode(device const uchar* b, uint l, thread int* q, thread int& sc) {
    if (F >= 2) {
        s16_group<F>(b, l / 4, l % 4, q, sc);
        return s16_d<F>(b);
    }
    if (F == 0) {
        // quant/codes.rs q3_block: in half h, value 128 h + 32 j + ll is (qs[32 h + ll] >> 2 j) & 3 (qs from byte 32),
        // less 4 unless bit 4 h + j of hmask[ll] is set; scale i the low nibble of byte 96 + i % 8 (its high one from
        // i = 8) with bits 2 (i / 4) of byte 104 + i % 4 above it, less 32; d at byte 108.
        uint h = l / 16, j = (l % 16) / 4, ll0 = 8 * (l % 4);
        // The lane's 8 qs bytes and 8 hmask bytes as two words each (16-bit loads: blocks of 110 bytes are 2-aligned).
        device const uchar* qs = b + 32 + 32 * h + ll0;
        uint qw[2] = {le16(qs) | (le16(qs + 2) << 16), le16(qs + 4) | (le16(qs + 6) << 16)};
        uint hw[2] = {le16(b + ll0) | (le16(b + ll0 + 2) << 16), le16(b + ll0 + 4) | (le16(b + ll0 + 6) << 16)};
        for (uint e = 0; e < 8; e++) {
            uint byte = (qw[e / 4] >> (8 * (e % 4))) & 255u, hm = (hw[e / 4] >> (8 * (e % 4))) & 255u;
            q[e] = int((byte >> (2 * j)) & 3u) - (((hm >> (4 * h + j)) & 1u) != 0 ? 0 : 4);
        }
        uint i = l / 2;
        uint low = (b[96 + i % 8] >> (4 * (i / 8))) & 15u, high = (uint(b[104 + i % 4]) >> (2 * (i / 4))) & 3u;
        sc = int(low | (high << 4)) - 32;
        return half_to_float(le16(b + 108));
    } else {
        // quant/codes.rs iq4xs_block: sub-block of 32 ib's scale ls - 32 (ls: the nibble ib % 2 of byte 4 + ib / 2,
        // bits 2 ib of the 16-bit scales_h at byte 2 above it); its value jj < 16 the KVALUES_IQ4NL entry of the low
        // nibble of byte 8 + 16 ib + jj, jj from 16 the high nibble of byte 8 + 16 ib + jj - 16; d at byte 0.
        uint ib = l / 4, jj0 = 8 * (l % 4);
        // The 8 code bytes the lane's values are nibbles of, as two words (blocks of 136 bytes are 2-aligned).
        device const uchar* qp = b + 8 + 16 * ib + (jj0 & 15u);
        uint qw[2] = {le16(qp) | (le16(qp + 2) << 16), le16(qp + 4) | (le16(qp + 6) << 16)};
        uint shift = jj0 < 16 ? 0u : 4u;
        for (uint e = 0; e < 8; e++) q[e] = iq4nl_value((qw[e / 4] >> (8 * (e % 4) + shift)) & 15u);
        uint sh = le16(b + 2);
        int ls = int((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | int(((sh >> (2 * ib)) & 3u) << 4);
        sc = ls - 32;
        return half_to_float(le16(b));
    }
}

template <uint R, uint T, uint F>
static inline void fast_s16(device const uchar* w, device const char* a, device const float* da,
                            device const short* sums, device float* y, device const float* bias, FastShape s, Out o,
                            uint r0, uint lane) {
    (void)sums;
    const uint block_bytes = S16_BLOCK_BYTES[F];
    if (r0 >= s.rows) return;
    uint nrows = min(R, s.rows - r0);
    uint blocks = s.cols / 256;
    for (uint t0 = 0; t0 < s.n; t0 += T) {
        uint count = min(T, s.n - t0);
        float acc[R][T];
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < T; t++) acc[r][t] = 0.0f;
        for (uint blk = 0; blk < blocks; blk++) {
            char4 x0[T], x1[T];
            float dab[T];
            for (uint t = 0; t < T; t++) {
                uint tb = (t0 + min(t, count - 1)) * blocks + blk;
                device const char* ab = a + ulong(tb) * 256 + 8 * lane;
                x0[t] = *(device const char4*)(ab);
                x1[t] = *(device const char4*)(ab + 4);
                dab[t] = da[tb];
            }
            for (uint r = 0; r < R; r++) {
                if (r >= nrows) break;
                device const uchar* b = w + ulong(s.first + r0 + r) * s.row_bytes + block_bytes * blk;
                int q[8], sc;
                float d = s16_decode<F>(b, lane, q, sc);
                for (uint t = 0; t < T; t++) {
                    if (t >= count) break;
                    int dot = 0;
                    for (uint e = 0; e < 4; e++) dot += q[e] * int(x0[t][e]) + q[4 + e] * int(x1[t][e]);
                    int i = simd_sum(sc * dot);
                    acc[r][t] = fma(d * dab[t], float(i), acc[r][t]);
                }
            }
        }
        if (lane == 0)
            for (uint r = 0; r < nrows; r++)
                for (uint t = 0; t < count; t++)
                    y[ulong(r0 + r) * o.row_step + ulong(t0 + t) * o.token_step] = fast_finish(acc[r][t], r0 + r, bias, s);
    }
}

#define FAST_Q3_K(R, T) fast_s16<R, T, 0>
// IQ4_XS in Q4_K's layout (fast_k4): each quad of lanes takes one block of a run of 8, and lane c = lane % 4 its
// sub-blocks 2 c and 2 c + 1 (code bytes 32 c .. 32 c + 31 from byte 8: in each sub-block's 16 bytes the low nibbles
// are its values 0 .. 15, the high ones 16 .. 31) against activations 64 c .. 64 c + 63. The block's integer sum
// I = sum over sub-blocks of (ls - 32) * sum q*a is added across its quad (exact in any grouping, so the same I as
// fast_s16's), and y = fma(d * da, I, y) folded in block order: fast_s16's float steps, the same bits. One block a
// whole SIMD group (fast_s16) ran Llama-3.2-1B IQ4_XS at 117 tokens/s on the M6 where Q4_K ran at 145. A
// 14336 x 4096 product (tests.rs measure_one_token_formats, M6): 351 us with fast_s16 and the table held in four
// constant words, 301 us with the table as a constant array, 273 us with both this layout and the array (Q4_K 239).
// The blocks are 136 bytes, so a block's codes are 8-aligned only: four-byte loads.
template <uint R, uint T>
static inline void fast_iq4_xs(device const uchar* w, device const char* a, device const float* da,
                               device const short* sums, device float* y, device const float* bias, FastShape s, Out o,
                               uint r0, uint lane) {
    (void)sums;  // IQ4_XS has no minimums.
    if (r0 >= s.rows) return;
    uint nrows = min(R, s.rows - r0);
    uint blocks = s.cols / 256;
    uint quad = lane / 4, c = lane % 4;
    for (uint t0 = 0; t0 < s.n; t0 += T) {
        uint count = min(T, s.n - t0);
        float acc[R][T];
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < T; t++) acc[r][t] = 0.0f;
        for (uint blk0 = 0; blk0 < blocks; blk0 += 8) {
            uint blk = blk0 + quad;
            bool mine = blk < blocks;
            // x[t][k]: activations 64 c + 16 k .. + 15 (k 0, 1: sub-block 2 c's low and high halves; 2, 3: 2 c + 1's).
            int4 x[T][4];
            float dab[T];
            for (uint t = 0; t < T; t++) {
                dab[t] = 0.0f;
                for (uint k = 0; k < 4; k++) x[t][k] = int4(0);
                if (mine && t < count) {
                    uint tb = (t0 + t) * blocks + blk;
                    device const char* ab = a + ulong(tb) * 256 + 64 * c;
                    for (uint k = 0; k < 4; k++) x[t][k] = as_type<int4>(*(device const uint4*)(ab + 16 * k));
                    dab[t] = da[tb];
                }
            }
            for (uint r = 0; r < R; r++) {
                if (r >= nrows) break;
                int part[T];
                float d = 0.0f;
                for (uint t = 0; t < T; t++) part[t] = 0;
                if (mine) {
                    device const uchar* b = w + ulong(s.first + r0 + r) * s.row_bytes + 136 * blk;
                    uint sh = le16(b + 2);
                    int sc[2];
                    for (uint h = 0; h < 2; h++) {
                        uint ib = 2 * c + h;
                        sc[h] = int(((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | (((sh >> (2 * ib)) & 3u) << 4)) - 32;
                    }
                    device const uint* codes = (device const uint*)(b + 8 + 32 * c);
                    for (uint h = 0; h < 2; h++) {
                        int dot[T];
                        for (uint t = 0; t < T; t++) dot[t] = 0;
                        for (uint v = 0; v < 4; v++) {
                            uint word = codes[4 * h + v];
                            for (uint e = 0; e < 4; e++) {
                                int lo = iq4nl_value_array((word >> (8 * e)) & 15u);
                                int hi = iq4nl_value_array((word >> (8 * e + 4)) & 15u);
                                for (uint t = 0; t < T; t++) {
                                    char4 xl = as_type<char4>(as_type<uint4>(x[t][2 * h])[v]);
                                    char4 xh = as_type<char4>(as_type<uint4>(x[t][2 * h + 1])[v]);
                                    dot[t] += lo * int(xl[e]) + hi * int(xh[e]);
                                }
                            }
                        }
                        for (uint t = 0; t < T; t++) part[t] += sc[h] * dot[t];
                    }
                    d = half_to_float(le16(b));
                }
                for (uint t = 0; t < T; t++) {
                    if (t >= count) break;
                    int p = part[t] + simd_shuffle_xor(part[t], ushort(1));
                    p += simd_shuffle_xor(p, ushort(2));
                    float dd = d * dab[t], ip = float(p);
                    float sum = acc[r][t];
                    for (uint q = 0; q < 8; q++) {
                        if (blk0 + q >= blocks) break;
                        sum = fma(simd_shuffle(dd, ushort(4 * q)), simd_shuffle(ip, ushort(4 * q)), sum);
                    }
                    acc[r][t] = sum;
                }
            }
        }
        if (lane == 0)
            for (uint r = 0; r < nrows; r++)
                for (uint t = 0; t < count; t++)
                    y[ulong(r0 + r) * o.row_step + ulong(t0 + t) * o.token_step] = fast_finish(acc[r][t], r0 + r, bias, s);
    }
}

#define FAST_IQ4_XS(R, T) fast_iq4_xs<R, T>
FAST_KERNEL(fast_one_q3_k, FAST_Q3_K, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q3_k, FAST_Q3_K, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q3_k, FAST_Q3_K, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_KERNEL(fast_one_iq4_xs, FAST_IQ4_XS, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq4_xs, FAST_IQ4_XS, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq4_xs, FAST_IQ4_XS, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(q3_k, FAST_Q3_K)
FAST_MOE_KERNELS(iq4_xs, FAST_IQ4_XS)
#define FAST_IQ2_XXS(R, T) fast_s16<R, T, 2>
FAST_KERNEL(fast_one_iq2_xxs, FAST_IQ2_XXS, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq2_xxs, FAST_IQ2_XXS, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq2_xxs, FAST_IQ2_XXS, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(iq2_xxs, FAST_IQ2_XXS)
#define FAST_IQ2_XS(R, T) fast_s16<R, T, 3>
FAST_KERNEL(fast_one_iq2_xs, FAST_IQ2_XS, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq2_xs, FAST_IQ2_XS, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq2_xs, FAST_IQ2_XS, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(iq2_xs, FAST_IQ2_XS)
#define FAST_IQ2_S(R, T) fast_s16<R, T, 4>
FAST_KERNEL(fast_one_iq2_s, FAST_IQ2_S, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq2_s, FAST_IQ2_S, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq2_s, FAST_IQ2_S, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(iq2_s, FAST_IQ2_S)
#define FAST_IQ3_XXS(R, T) fast_s16<R, T, 5>
FAST_KERNEL(fast_one_iq3_xxs, FAST_IQ3_XXS, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq3_xxs, FAST_IQ3_XXS, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq3_xxs, FAST_IQ3_XXS, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(iq3_xxs, FAST_IQ3_XXS)
#define FAST_IQ3_S(R, T) fast_s16<R, T, 6>
FAST_KERNEL(fast_one_iq3_s, FAST_IQ3_S, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq3_s, FAST_IQ3_S, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq3_s, FAST_IQ3_S, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(iq3_s, FAST_IQ3_S)
#define FAST_IQ1_S(R, T) fast_s16<R, T, 7>
FAST_KERNEL(fast_one_iq1_s, FAST_IQ1_S, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq1_s, FAST_IQ1_S, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq1_s, FAST_IQ1_S, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(iq1_s, FAST_IQ1_S)
#define FAST_IQ1_M(R, T) fast_s16<R, T, 8>
FAST_KERNEL(fast_one_iq1_m, FAST_IQ1_M, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_iq1_m, FAST_IQ1_M, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_iq1_m, FAST_IQ1_M, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(iq1_m, FAST_IQ1_M)
#define FAST_TQ1_0(R, T) fast_s16<R, T, 9>
FAST_KERNEL(fast_one_tq1_0, FAST_TQ1_0, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_tq1_0, FAST_TQ1_0, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_tq1_0, FAST_TQ1_0, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(tq1_0, FAST_TQ1_0)
#define FAST_TQ2_0(R, T) fast_s16<R, T, 10>
FAST_KERNEL(fast_one_tq2_0, FAST_TQ2_0, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_tq2_0, FAST_TQ2_0, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_tq2_0, FAST_TQ2_0, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(tq2_0, FAST_TQ2_0)

// ---- Q2_K ------------------------------------------------------------------------------------------------------
//
// packed.rs q2_product: per block I = sum over s of sc[s] * sum q*a and M = sum over s of m[s] * sum a (sub-blocks of
// 16), then y = fma(da, fma(d, I, -(dmin * M)), y), as Q4_K's. Lane l takes values 8 l .. 8 l + 7 (sub-block l / 2):
// in half h, value 128 h + 32 j + ll is (qs[32 h + ll] >> 2 j) & 3 (qs from byte 16); scale byte s = l / 2 holds sc
// (low nibble) and m (high); d and dmin at bytes 80 and 82. Both integer sums across the SIMD group (exact).
template <uint R, uint T>
static inline void fast_q2_k(device const uchar* w, device const char* a, device const float* da,
                             device const short* sums, device float* y, device const float* bias, FastShape s, Out o,
                             uint r0, uint lane) {
    (void)sums;
    if (r0 >= s.rows) return;
    uint nrows = min(R, s.rows - r0);
    uint blocks = s.cols / 256;
    uint h = lane / 16, j = (lane % 16) / 4, ll0 = 8 * (lane % 4);
    for (uint t0 = 0; t0 < s.n; t0 += T) {
        uint count = min(T, s.n - t0);
        float acc[R][T];
        for (uint r = 0; r < R; r++)
            for (uint t = 0; t < T; t++) acc[r][t] = 0.0f;
        for (uint blk = 0; blk < blocks; blk++) {
            char4 x0[T], x1[T];
            float dab[T];
            int asum[T];
            for (uint t = 0; t < T; t++) {
                uint tb = (t0 + min(t, count - 1)) * blocks + blk;
                device const char* ab = a + ulong(tb) * 256 + 8 * lane;
                x0[t] = *(device const char4*)(ab);
                x1[t] = *(device const char4*)(ab + 4);
                dab[t] = da[tb];
                asum[t] = 0;
                for (uint e = 0; e < 4; e++) asum[t] += int(x0[t][e]) + int(x1[t][e]);
            }
            for (uint r = 0; r < R; r++) {
                if (r >= nrows) break;
                device const uchar* b = w + ulong(s.first + r0 + r) * s.row_bytes + 84 * blk;
                int q[8];
                // The lane's 8 qs bytes as two words (blocks of 84 bytes are 2-aligned).
                device const uchar* qs = b + 16 + 32 * h + ll0;
                uint qw[2] = {le16(qs) | (le16(qs + 2) << 16), le16(qs + 4) | (le16(qs + 6) << 16)};
                for (uint e = 0; e < 8; e++) q[e] = int((qw[e / 4] >> (8 * (e % 4) + 2 * j)) & 3u);
                uint sm = b[lane / 2];
                int sc = int(sm & 15u), m = int(sm >> 4);
                float d = half_to_float(le16(b + 80)), dmin = half_to_float(le16(b + 82));
                for (uint t = 0; t < T; t++) {
                    if (t >= count) break;
                    int dot = 0;
                    for (uint e = 0; e < 4; e++) dot += q[e] * int(x0[t][e]) + q[4 + e] * int(x1[t][e]);
                    int i = simd_sum(sc * dot), mins = simd_sum(m * asum[t]);
                    acc[r][t] = fma(dab[t], fma(d, float(i), -(dmin * float(mins))), acc[r][t]);
                }
            }
        }
        if (lane == 0)
            for (uint r = 0; r < nrows; r++)
                for (uint t = 0; t < count; t++)
                    y[ulong(r0 + r) * o.row_step + ulong(t0 + t) * o.token_step] = fast_finish(acc[r][t], r0 + r, bias, s);
    }
}

#define FAST_Q2_K(R, T) fast_q2_k<R, T>
FAST_KERNEL(fast_one_q2_k, FAST_Q2_K, FAST_ONE_ROWS, 1)
FAST_KERNEL(fast_two_q2_k, FAST_Q2_K, FAST_TWO_ROWS, 2)
FAST_KERNEL(fast_many_q2_k, FAST_Q2_K, FAST_MANY_ROWS, FAST_MANY_TOKENS)
FAST_MOE_KERNELS(q2_k, FAST_Q2_K)

// ---- many tokens on the SIMD-group matrices (phase 4's first prototype) ----------------------------------------
//
// The fast product of Q4_K weights with Q8_K-packed rows, for many tokens: a SIMD group a tile of 8 rows by 8 tokens.
// The sub-block sums sum q*a (q 0..15, a -127..127, 32 terms: integers within 60,960) are made by the SIMD-group
// matrices in float32, which is exact for them whatever the order (every partial sum an integer below 2^24): for each
// sub-block the lanes write the rows' codes and the tokens' activations as floats to threadgroup memory, four 8x8
// multiply-accumulates give the 64 sums, and each lane takes two of them (one row, two tokens) into its integer sums
// I and M, then the block's float32 step in block order, as tensmath's definition orders it.
#include <metal_simdgroup_matrix>

kernel void fast_mma_q4_k(device const uchar* w [[buffer(0)]], device const char* a [[buffer(1)]],
                          device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],
                          device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float tile_a[8 * 32];  // rows x positions of a sub-block
    threadgroup float tile_b[32 * 8];  // positions x tokens
    threadgroup float tile_c[8 * 8];   // rows x tokens
    uint r0 = tg.x * 8, t0 = tg.y * 8;
    uint blocks = s.cols / 256;
    // The lane's two elements: row lane / 4, tokens 2 (lane % 4) and + 1.
    uint er = lane / 4, et = 2 * (lane % 4);
    bool row_live = r0 + er < s.rows;
    // What the lane writes of each sub-block: row (and token) lane / 4, positions 8 (lane % 4) .. + 8.
    uint wr = lane / 4, wp = 8 * (lane % 4);
    float yv[2] = {0.0f, 0.0f};
    for (uint b = 0; b < blocks; b++) {
        device const uchar* wb = w + ulong(s.first + min(r0 + wr, s.rows - 1)) * s.row_bytes + 144 * b;
        device const uchar* eb = w + ulong(s.first + min(r0 + er, s.rows - 1)) * s.row_bytes + 144 * b;
        int iv[2] = {0, 0}, mv[2] = {0, 0};
        for (uint sb = 0; sb < 8; sb++) {
            // The codes of row wr, sub-block sb, positions wp .. wp + 8 (zero for a row past the matrix).
            for (uint i = 0; i < 8; i++) {
                uint byte = wb[16 + 32 * (sb / 2) + wp + i];
                uint q = (sb & 1u) ? (byte >> 4) : (byte & 15u);
                tile_a[wr * 32 + wp + i] = r0 + wr < s.rows ? float(q) : 0.0f;
            }
            // The activations of token wr (a token past n: zeros), positions wp .. wp + 8, as positions x tokens.
            uint tt = t0 + wr;
            device const char* ab = a + (ulong(min(tt, s.n - 1)) * blocks + b) * 256 + 32 * sb + wp;
            for (uint i = 0; i < 8; i++) tile_b[(wp + i) * 8 + wr] = tt < s.n ? float(ab[i]) : 0.0f;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 ma, mb, mc = simdgroup_float8x8(0.0f);
            for (uint k = 0; k < 4; k++) {
                simdgroup_load(ma, tile_a, 32, ulong2(8 * k, 0));
                simdgroup_load(mb, tile_b, 8, ulong2(0, 8 * k));
                simdgroup_multiply_accumulate(mc, ma, mb, mc);
            }
            simdgroup_store(mc, tile_c, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            uint sc, m;
            scale_min_k4(sb, eb + 4, sc, m);
            for (uint e = 0; e < 2; e++) {
                uint t = t0 + et + e;
                int dot = int(tile_c[er * 8 + et + e]);
                int sum_a = t < s.n ? int(sums[(ulong(t) * blocks + b) * 24 + 16 + sb]) : 0;
                iv[e] += int(sc) * dot;
                mv[e] += int(m) * sum_a;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        float d = half_to_float(le16(eb)), dmin = half_to_float(le16(eb + 2));
        for (uint e = 0; e < 2; e++) {
            uint t = t0 + et + e;
            float dab = t < s.n ? da[ulong(t) * blocks + b] : 0.0f;
            yv[e] = fma(dab, fma(d, float(iv[e]), -(dmin * float(mv[e]))), yv[e]);
        }
    }
    for (uint e = 0; e < 2; e++) {
        uint t = t0 + et + e;
        if (row_live && t < s.n) y[ulong(r0 + er) * s.n + t] = yv[e];
    }
}

// ---- many tokens on the SIMD-group matrices, tiled (phase 4) -----------------------------------------------------
//
// The fast product of Q4_K weights with Q8_K-packed rows for many tokens, a threadgroup of four SIMD groups a tile of
// 64 rows by 32 tokens, each SIMD group 32 rows by 16 tokens (4 x 2 matrices of 8 x 8). A block of 256 values is taken
// in two halves of 128: the weights go to threadgroup memory as half-precision integers sc * q (at most 63 x 15 = 945,
// exact in half), the activations as halves (-127 .. 127, exact), and the SIMD-group matrices multiply them into
// float32 accumulators. Each half's sums are exact integers: every product is (at most 945 x 127, exact in float32)
// and every partial sum is an integer below 128 x 945 x 127 = 15,361,920 < 2^24, which float32 adds exactly in any
// order (measured on the M6 too: probe_simdgroup_matrices). The halves' sums are added as integers, I of the
// definition; M (the mins times the sub-blocks' activation sums) is an integer sum per element; then the block's step
// y = fma(da, fma(d, I, -(dmin * M)), y), block after block, as tensmath's packed.rs defines it.
//
// A lane's two elements of an 8 x 8 matrix (`thread_elements`, which Apple does not document; measured by
// probe_simdgroup_matrices): row (lane / 16) * 4 + (lane / 2) % 4, columns ((lane / 8) % 2) * 4 + (lane % 2) * 2 and
// the next.

#define MM_ROWS 64
#define MM_TOKENS 32
#define MM_K 32

// A threadgroup steps through the blocks a sub-block (32 values) at a time, staging only that sub-block (64 x 32 and
// 32 x 32 halves): a small threadgroup memory lets several threadgroups share a core, so that one's loads overlap
// another's products. The accumulators run over four sub-blocks (128 values: the bound above) before their sums are
// taken into the integers.
kernel void fast_mm_q4_k(device const uchar* w [[buffer(0)]], device const char* a [[buffer(1)]],
                         device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],
                         device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],
                         uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup half ta[MM_ROWS * MM_K];      // rows x positions of a sub-block
    threadgroup half tb[MM_K * MM_TOKENS];    // positions x tokens
    threadgroup float rd[MM_ROWS], rdmin[MM_ROWS];
    threadgroup uchar rm[MM_ROWS * 8];        // the rows' mins, a sub-block each
    threadgroup short tsum[MM_TOKENS * 8];    // the tokens' activation sums, a sub-block of 32 each
    threadgroup float tda[MM_TOKENS];
    uint r0 = tg.x * MM_ROWS, t0 = tg.y * MM_TOKENS;
    uint blocks = s.cols / 256;
    uint rs = (sg % 2) * 32, ts = (sg / 2) * 16;
    uint prow = (lane / 16) * 4 + (lane / 2) % 4, pcol = ((lane / 8) % 2) * 4 + (lane % 2) * 2;
    // What this thread stages: weight row lrow, positions 16 lpart .. + 16 of a sub-block; token ltok, positions
    // 8 lq .. + 8.
    uint lrow = tid / 2, lpart = tid % 2, ltok = tid / 4, lq = tid % 4;
    uint grow = r0 + lrow, gtok = t0 + ltok;
    bool row_live = grow < s.rows, tok_live = gtok < s.n;
    device const uchar* wrow = w + ulong(s.first + min(grow, s.rows - 1)) * s.row_bytes;
    device const char* arow = a + ulong(min(gtok, s.n - 1)) * blocks * 256;
    float yv[4][2][2];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++) yv[i][j][0] = yv[i][j][1] = 0.0f;
    simdgroup_float8x8 acc[4][2];
    for (uint b = 0; b < blocks; b++) {
        device const uchar* wb = wrow + 144 * b;
        int iv[4][2][2];
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 2; j++) iv[i][j][0] = iv[i][j][1] = 0;
        for (uint sb = 0; sb < 8; sb++) {
            if (sb % 4 == 0)
                for (uint i = 0; i < 4; i++)
                    for (uint j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            uint sc, m;
            scale_min_k4(sb, wb + 4, sc, m);
            uint4 q = row_live ? *(device const uint4*)(wb + 16 + 32 * (sb / 2) + 16 * lpart) : uint4(0);
            uint shift = (sb & 1u) * 4;
            threadgroup half4* dst = (threadgroup half4*)(ta + lrow * MM_K + 16 * lpart);
            for (uint k = 0; k < 4; k++) {
                uint word = q[k] >> shift;
                dst[k] = half4(float(sc * (word & 15u)), float(sc * ((word >> 8) & 15u)), float(sc * ((word >> 16) & 15u)),
                               float(sc * ((word >> 24) & 15u)));
            }
            char4 av0 = char4(0), av1 = char4(0);
            if (tok_live) {
                device const char4* ap = (device const char4*)(arow + 256 * b + 32 * sb + 8 * lq);
                av0 = ap[0];
                av1 = ap[1];
            }
            for (uint k = 0; k < 4; k++) {
                tb[(8 * lq + k) * MM_TOKENS + ltok] = half(av0[k]);
                tb[(8 * lq + 4 + k) * MM_TOKENS + ltok] = half(av1[k]);
            }
            if (sb == 7) {
                // The block's scales, mins and sums, read in its epilogue (written here, after the barriers of this
                // block's earlier sub-blocks, which every thread reaches only once its last epilogue is done).
                for (uint k = 0; k < 4; k++) {
                    uint sck, mk;
                    scale_min_k4(4 * lpart + k, wb + 4, sck, mk);
                    rm[lrow * 8 + 4 * lpart + k] = uchar(mk);
                }
                if (lpart == 0) {
                    rd[lrow] = half_to_float(le16(wb));
                    rdmin[lrow] = half_to_float(le16(wb + 2));
                }
                device const short* sp = sums + (ulong(min(gtok, s.n - 1)) * blocks + b) * 24 + 16;
                tsum[ltok * 8 + 2 * lq] = tok_live ? sp[2 * lq] : short(0);
                tsum[ltok * 8 + 2 * lq + 1] = tok_live ? sp[2 * lq + 1] : short(0);
                if (lq == 0) tda[ltok] = tok_live ? da[ulong(gtok) * blocks + b] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint kk = 0; kk < MM_K; kk += 8) {
                simdgroup_half8x8 ma[4], mb[2];
                for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], ta + (rs + 8 * i) * MM_K + kk, MM_K);
                for (uint j = 0; j < 2; j++)
                    simdgroup_load(mb[j], tb + kk * MM_TOKENS + ts + 8 * j, MM_TOKENS);
                for (uint i = 0; i < 4; i++)
                    for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
            }
            if (sb % 4 == 3)
                for (uint i = 0; i < 4; i++)
                    for (uint j = 0; j < 2; j++) {
                        auto e = acc[i][j].thread_elements();
                        iv[i][j][0] += int(e[0]);
                        iv[i][j][1] += int(e[1]);
                    }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint i = 0; i < 4; i++) {
            uint row = rs + 8 * i + prow;
            float d = rd[row], dmin = rdmin[row];
            for (uint j = 0; j < 2; j++)
                for (uint e = 0; e < 2; e++) {
                    uint tok = ts + 8 * j + pcol + e;
                    int m = 0;
                    for (uint k = 0; k < 8; k++) m += int(rm[row * 8 + k]) * int(tsum[tok * 8 + k]);
                    yv[i][j][e] = fma(tda[tok], fma(d, float(iv[i][j][e]), -(dmin * float(m))), yv[i][j][e]);
                }
        }
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++)
            for (uint e = 0; e < 2; e++) {
                uint row = r0 + rs + 8 * i + prow, tok = t0 + ts + 8 * j + pcol + e;
                if (row < s.rows && tok < s.n) y[ulong(row) * s.n + tok] = yv[i][j][e];
            }
}
