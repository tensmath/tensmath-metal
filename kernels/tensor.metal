// Prompts, a tile of rows by tokens at a time, on the matrix hardware the GPU has. This file is compiled one of two ways
// (`Device::tiles`):
//
//   TILE_TENSORS defined      the matrix units of Apple's newer GPUs (M5 on), through Metal 4's tensor operations, at Metal
//                             language 4.0: integer products into int32, exact by construction
//   not defined               the SIMD-group matrices, which every Apple silicon Mac has (M1 on): the same integers as
//                             half-precision values, multiplied into float32. Exact too: codes and activations are
//                             integers of at most 128 (exact in half), and a sum of 32 of their products at most
//                             32 x 128 x 128 = 2^19, far below the 2^24 up to which float32 adds integers exactly
//
// So both give the CPU's bits, as the other kernels do. Everything but the matrix step (TILE_PRODUCT to TILE_VALUE) is
// shared.
#include <metal_simdgroup_matrix>
#ifdef TILE_TENSORS
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
#endif

#define TM_ROWS 64
#define TM_TOKENS 32
// The elements of a 64 x 32 result each of the 128 threads holds (`get_capacity` of the cooperative tensor; a
// larger capacity would leave elements out, which the tests would see).
#define TM_HELD 16

// A thread's places: in the threadgroup, its SIMD group's there, and its lane's in that.
struct TileThread {
    ushort tid, sg, lane;
};
#define TILE_THREAD                                                                                                  \
    ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],                         \
        ushort lane [[thread_index_in_simdgroup]]
#define TILE_HERE                                                                                                    \
    TileThread { tid, sg, lane }

// The matrix step of a tile: TILE_PRODUCT(K) declares it, for sub-blocks of K values; TILE_RUN(K, codes, a, cols, tokens)
// multiplies the 64 rows of K codes at `codes` (threadgroup int8, rows 256 apart) with the `tokens` rows at `a` (device int8,
// `cols` apart), between barriers of the caller's or its own; then element i < TM_HELD of what this thread holds is
// TILE_VALUE(i), an int, of row TILE_ROW(i) and token TILE_TOKEN(i), where TILE_HAS(i).
#ifdef TILE_TENSORS
#define TM_EXTRA 0
#define TILE_PRODUCT(K)                                                                                              \
    constexpr auto desc = matmul2d_descriptor(TM_ROWS, TM_TOKENS, K, false, true, false,                             \
                                              matmul2d_descriptor::mode::multiply);                                  \
    matmul2d<desc, execution_simdgroups<4>> op;                                                                      \
    using TA = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>;                                      \
    using TB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>;                                           \
    auto cT = op.get_destination_cooperative_tensor<TA, TB, int>();
#define TILE_RUN(K, CODES, A, COLS, TOKENS)                                                                          \
    {                                                                                                                \
        auto tA = TA(CODES, dextents<int32_t, 2>(K, TM_ROWS), array<int32_t, 2>({1, 256}));                          \
        auto tB = TB((device int8_t*)(A), dextents<int32_t, 2>(K, TOKENS), array<int32_t, 2>({1, int(COLS)}));       \
        op.run(tA, tB, cT);                                                                                          \
    }
#define TILE_HAS(i) (i < cT.get_capacity() && cT.is_valid_element(i))
#define TILE_ROW(i) ushort(cT.get_multidimensional_index(i)[1])
#define TILE_TOKEN(i) ushort(cT.get_multidimensional_index(i)[0])
#define TILE_VALUE(i) cT[i]
#else
// The codes and activations of a sub-block as halves, after the codes in threadgroup memory: 64 x 32 and 32 x 32.
#define TM_EXTRA (2 * 32 * (TM_ROWS + TM_TOKENS))
// A SIMD group takes 32 rows by 16 tokens, 4 x 2 matrices of 8 x 8; a lane's two elements of each (`thread_elements`, as
// fast_mm_q4_k has them): row (lane / 16) * 4 + (lane / 2) % 4, columns ((lane / 8) % 2) * 4 + (lane % 2) * 2 and the next.
template <uint K>
static inline void tile_matrices(threadgroup int8_t* memory, threadgroup const int8_t* codes, device const int8_t* a,
                                 uint cols, uint tokens, TileThread th, thread int* out) {
    threadgroup half* ha = (threadgroup half*)(memory + TM_ROWS * 256);
    threadgroup half* hb = ha + TM_ROWS * 32;
    uint row = th.tid / 2, from = (K / 2) * (th.tid % 2);
    threadgroup const char4* c4 = (threadgroup const char4*)(codes + row * 256 + from);
    threadgroup half4* h4 = (threadgroup half4*)(ha + row * K + from);
    for (uint k = 0; k < K / 8; k++) h4[k] = half4(c4[k]);
    uint tok = th.tid / 4, at = (K / 4) * (th.tid % 4);
    device const char4* a4 = (device const char4*)(a + ulong(tok) * cols + at);
    for (uint k = 0; k < K / 16; k++) {
        half4 v = tok < tokens ? half4(a4[k]) : half4(0.0h);
        for (uint e = 0; e < 4; e++) hb[(at + 4 * k + e) * TM_TOKENS + tok] = v[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint rs = (th.sg % 2) * 32, ts = (th.sg / 2) * 16;
    simdgroup_float8x8 acc[4][2];
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0; kk < K; kk += 8) {
        simdgroup_half8x8 ma[4], mb[2];
        for (uint i = 0; i < 4; i++) simdgroup_load(ma[i], ha + (rs + 8 * i) * K + kk, K);
        for (uint j = 0; j < 2; j++) simdgroup_load(mb[j], hb + kk * TM_TOKENS + ts + 8 * j, TM_TOKENS);
        for (uint i = 0; i < 4; i++)
            for (uint j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], ma[i], mb[j], acc[i][j]);
    }
    for (uint i = 0; i < 4; i++)
        for (uint j = 0; j < 2; j++) {
            auto e = acc[i][j].thread_elements();
            out[4 * i + 2 * j] = int(e[0]);
            out[4 * i + 2 * j + 1] = int(e[1]);
        }
    // The next sub-block is written where this one was read.
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
#define TILE_PRODUCT(K) int cT[TM_HELD];
#define TILE_RUN(K, CODES, A, COLS, TOKENS) tile_matrices<K>(ta, CODES, A, COLS, uint(TOKENS), th, cT);
#define TILE_HAS(i) true
#define TILE_ROW(i) ushort((th.sg % 2) * 32 + 8 * (i / 4) + (th.lane / 16) * 4 + (th.lane / 2) % 4)
#define TILE_TOKEN(i) ushort((th.sg / 2) * 16 + 8 * ((i / 2) % 2) + ((th.lane / 8) % 2) * 4 + (th.lane % 2) * 2 + i % 2)
#define TILE_VALUE(i) cT[i]
#endif

// The shape of a laid-out product (tensor_laid_<format>): the product's and the step between tokens' values.
struct LaidShape {
    FastShape f;
    uint stride;
};

// The fast product of Q4_K weights with Q8_K-packed rows (tensmath's packed.rs), many tokens: a threadgroup of four
// SIMD groups a tile of 64 rows by 32 tokens. A block of 256 values at a time: the rows' codes (0 .. 15) staged as
// int8 in threadgroup memory with the block's scales and mins and the tokens' sums; for each sub-block of 32, the
// codes times the tokens' packed activations (int8, read where they are) into int32 by `matmul2d`, exact, and each
// element takes I += sc * that sum; then the block's step y = fma(da, fma(d, I, -(dmin * M)), y), M the mins times the
// sub-blocks' activation sums, block after block as the definition orders it.
// One tile, rows r0 .. + 64 by tokens t0 .. + 32: y[row o.row_step + tok o.token_step] = fast_finish(the sum).
template <bool Q5>
static inline void k4_tile(device const uchar* w, device const int8_t* a, device const float* da,
                             device const short* sums, device float* y, device const float* bias, FastShape s,
                             Out o, uint r0, uint t0,
                             TileThread th, threadgroup int8_t* ta, threadgroup uchar* rsc, threadgroup uchar* rm,
                             threadgroup float* rd, threadgroup float* rdmin, threadgroup short* tsum,
                             threadgroup float* tda) {
    const ushort tid = th.tid;
    uint blocks = s.cols / 256;
    int tokens = int(min(uint(TM_TOKENS), s.n - t0));
    // What this thread stages: weight row lrow, code bytes 64 lpart .. + 64 of a block (sub-blocks 4 lpart .. + 4);
    // and (in a loop) the tokens' sums and scales, four threads a token.
    uint lrow = tid / 2, lpart = tid % 2;
    uint grow = r0 + lrow;
    bool row_live = grow < s.rows;
    device const uchar* wrow = w + ulong(s.first + min(grow, s.rows - 1)) * s.row_bytes;
    constexpr uint block_bytes = Q5 ? 176 : 144, codes_at = Q5 ? 48 : 16;

    TILE_PRODUCT(32)
    // The coordinates of the elements this thread holds, the same for every run.
    ushort erow[TM_HELD], etok[TM_HELD];
    bool held[TM_HELD];
    for (uint16_t i = 0; i < TM_HELD; i++) {
        held[i] = TILE_HAS(i);
        etok[i] = TILE_TOKEN(i);
        erow[i] = TILE_ROW(i);
    }
    float yv[TM_HELD];
    for (uint i = 0; i < TM_HELD; i++) yv[i] = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        device const uchar* wb = wrow + block_bytes * b;
        // The codes: bytes 32 j .. + 32 of the codes hold sub-block 2 j (low nibbles) and 2 j + 1 (high). Q5_K's fifth
        // bit of position l of sub-block sb is bit sb of qh byte l (bytes 16 .. 48 of the block).
        for (uint j = 2 * lpart; j < 2 * lpart + 2; j++) {
            device const uint4* qp = (device const uint4*)(wb + codes_at + 32 * j);
            threadgroup uint* lo = (threadgroup uint*)(ta + lrow * 256 + 64 * j);
            threadgroup uint* hi = (threadgroup uint*)(ta + lrow * 256 + 64 * j + 32);
            for (uint v = 0; v < 2; v++) {
                uint4 q = row_live ? qp[v] : uint4(0);
                uint4 qh = Q5 && row_live ? ((device const uint4*)(wb + 16))[v] : uint4(0);
                for (uint k = 0; k < 4; k++) {
                    lo[4 * v + k] = (q[k] & 0x0F0F0F0Fu) | (((qh[k] >> (2 * j)) & 0x01010101u) << 4);
                    hi[4 * v + k] = ((q[k] >> 4) & 0x0F0F0F0Fu) | (((qh[k] >> (2 * j + 1)) & 0x01010101u) << 4);
                }
            }
        }
        for (uint k = 0; k < 4; k++) {
            uint sc, m;
            scale_min_k4(4 * lpart + k, wb + 4, sc, m);
            rsc[lrow * 8 + 4 * lpart + k] = uchar(sc);
            rm[lrow * 8 + 4 * lpart + k] = uchar(m);
        }
        if (lpart == 0) {
            rd[lrow] = half_to_float(le16(wb));
            rdmin[lrow] = half_to_float(le16(wb + 2));
        }
        for (uint p = tid; p < TM_TOKENS * 4; p += 128) {
            uint lt = p / 4, q = p % 4, gt = t0 + lt;
            bool live = gt < s.n;
            device const short* sp = sums + (ulong(min(gt, s.n - 1)) * blocks + b) * 24 + 16;
            tsum[lt * 8 + 2 * q] = live ? sp[2 * q] : short(0);
            tsum[lt * 8 + 2 * q + 1] = live ? sp[2 * q + 1] : short(0);
            if (q == 0) tda[lt] = live ? da[ulong(gt) * blocks + b] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int iv[TM_HELD];
        for (uint i = 0; i < TM_HELD; i++) iv[i] = 0;
        for (uint sb = 0; sb < 8; sb++) {
            TILE_RUN(32, ta + 32 * sb, a + ulong(t0) * s.cols + 256 * b + 32 * sb, s.cols, tokens)
            for (uint16_t i = 0; i < TM_HELD; i++)
                if (held[i]) iv[i] += int(rsc[erow[i] * 8 + sb]) * TILE_VALUE(i);
        }
        for (uint16_t i = 0; i < TM_HELD; i++) {
            if (!held[i]) continue;
            uint row = erow[i], tok = etok[i];
            int m = 0;
            for (uint k = 0; k < 8; k++) m += int(rm[row * 8 + k]) * int(tsum[tok * 8 + k]);
            yv[i] = fma(tda[tok], fma(rd[row], float(iv[i]), -(rdmin[row] * float(m))), yv[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < TM_HELD; i++) {
        uint row = r0 + erow[i], tok = t0 + etok[i];
        if (held[i] && row < s.rows && tok < s.n)
            y[ulong(row) * o.row_step + ulong(tok) * o.token_step] = fast_finish(yv[i], row, bias, s);
    }
}

#define q4_k_tile k4_tile<false>
#define q5_k_tile k4_tile<true>

// The threadgroup memory of a Q4_K (or Q5_K) tile.
#define Q4_K_MEMORY                                                                                               \
    threadgroup int8_t ta[TM_ROWS * 256 + TM_EXTRA];                                                                         \
    threadgroup uchar rsc[TM_ROWS * 8], rm[TM_ROWS * 8];                                                          \
    threadgroup float rd[TM_ROWS], rdmin[TM_ROWS];                                                                \
    threadgroup short tsum[TM_TOKENS * 8];                                                                        \
    threadgroup float tda[TM_TOKENS];

kernel void tensor_q4_k(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],
                        device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],
                        device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], TILE_THREAD) {
    Q4_K_MEMORY
    FastShape c = s;
    c.affine = 0;  // the affine step after (Gpu::affine_after)
    q4_k_tile(w, a, da, sums, y, y, c, Out{s.n, 1, 1.0f, 0}, tg.x * TM_ROWS, tg.y * TM_TOKENS, TILE_HERE, ta, rsc, rm, rd, rdmin,
              tsum, tda);
}

// A mixture's experts, all in one launch (fast_moe_<format>'s arguments): threadgroup (i, j, z) the tile of rows 64 i
// of run z's expert by its tokens 32 j .., written to y[(first + t) step + r] with the affine step (v * scale + 0).
#define TENSOR_MOE(FORMAT, BLOCK_SUMS, MEMORY, ...)                                                                \
    kernel void tensor_moe_##FORMAT(device const uchar* w [[buffer(0)]], device const uint* runs [[buffer(1)]],   \
                                    device const int8_t* a [[buffer(2)]], device const float* da [[buffer(3)]],   \
                                    device const short* sums [[buffer(4)]], device float* y [[buffer(5)]],       \
                                    device const float* scales [[buffer(6)]],                                     \
                                    constant FastMoeShape& m [[buffer(7)]],                                       \
                                    uint3 tg [[threadgroup_position_in_grid]],                                    \
                                    TILE_THREAD) {                                 \
        uint e = runs[3 * tg.z], first = runs[3 * tg.z + 1], count = runs[3 * tg.z + 2];                          \
        if (tg.y * TM_TOKENS >= count) return;                                                                     \
        MEMORY                                                                                                     \
        uint pb = m.cols / 256;                                                                                    \
        FastShape s = {m.cols, m.row_bytes, e * m.expert_rows + m.row_offset, m.rows, count, m.affine, 0,           \
                       m.has_scales != 0 ? scales[e] : 1.0f};                                                       \
        FORMAT##_tile(w, a + ulong(first) * m.cols, da + ulong(first) * pb, sums + ulong(first) * pb * BLOCK_SUMS, \
                      y + ulong(first) * m.step, y, s, Out{1, m.step, 1.0f, 0}, tg.x * TM_ROWS, tg.y * TM_TOKENS,   \
                      TILE_HERE,                                                                                   \
                      __VA_ARGS__);                                                                                \
    }

TENSOR_MOE(q4_k, 24, Q4_K_MEMORY, ta, rsc, rm, rd, rdmin, tsum, tda)

// A product laid out as tenslib reads it (Gpu::product_mma_laid): token t's values from y + t stride, each v * scale + b
// with the affine step (b = bias[first + r], or 0): what the dense kernel and then `finish` write, in one launch.
#define TENSOR_LAID(FORMAT, MEMORY, ...)                                                                           \
    kernel void tensor_laid_##FORMAT(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],   \
                                     device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]], \
                                     device float* y [[buffer(4)]], device const float* bias [[buffer(5)]],       \
                                     constant LaidShape& l [[buffer(6)]],                                          \
                                     uint2 tg [[threadgroup_position_in_grid]],                                    \
                                     TILE_THREAD) {                                 \
        MEMORY                                                                                                     \
        FORMAT##_tile(w, a, da, sums, y, bias, l.f, Out{1, l.stride, 1.0f, 0}, tg.x * TM_ROWS, tg.y * TM_TOKENS,   \
                      TILE_HERE, __VA_ARGS__);                                                                     \
    }

TENSOR_LAID(q4_k, Q4_K_MEMORY, ta, rsc, rm, rd, rdmin, tsum, tda)

// Q5_K: Q4_K's tile with the fifth bits (codes 0 .. 31, still int8).
kernel void tensor_q5_k(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],
                        device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],
                        device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], TILE_THREAD) {
    Q4_K_MEMORY
    FastShape c = s;
    c.affine = 0;
    q5_k_tile(w, a, da, sums, y, y, c, Out{s.n, 1, 1.0f, 0}, tg.x * TM_ROWS, tg.y * TM_TOKENS, TILE_HERE, ta, rsc, rm, rd, rdmin,
              tsum, tda);
}
TENSOR_MOE(q5_k, 24, Q4_K_MEMORY, ta, rsc, rm, rd, rdmin, tsum, tda)
TENSOR_LAID(q5_k, Q4_K_MEMORY, ta, rsc, rm, rd, rdmin, tsum, tda)

// The fast product of Q6_K weights with Q8_K-packed rows, many tokens, as tensor_q4_k: a block's codes minus 32
// (-32 .. 31) staged as int8 with the rows' sixteen scales and d; for each sub-block of 16, the codes times the
// activations into int32 by `matmul2d`, exact, and each element takes I += sc * that sum; then y = fma(d * da, I, y)
// block after block (tensmath's packed.rs). In half h of a block (210 bytes: ql[128], qh[64], scales[16], d), element
// 128 h + 32 c + l (c < 4, l < 32) is ql[64 h + 32 (c % 2) + l] (low nibble for c < 2, high for c >= 2) with bits
// 2 c, 2 c + 1 of qh[32 h + l] above it; element e takes scale e / 16.
template <uint F>
static inline void s16_tile(device const uchar* w, device const int8_t* a, device const float* da,
                             device const short* sums, device float* y, device const float* bias, FastShape s,
                             Out o, uint r0, uint t0,
                             TileThread th, threadgroup int8_t* ta, threadgroup int8_t* rsc, threadgroup float* rd,
                             threadgroup float* tda) {
    const ushort tid = th.tid;
    (void)sums;
    uint blocks = s.cols / 256;
    int tokens = int(min(uint(TM_TOKENS), s.n - t0));
    // What this thread stages: weight row lrow, half lpart of a block; token tid's scale (tid < 32).
    uint lrow = tid / 2, lpart = tid % 2;
    uint grow = r0 + lrow;
    bool row_live = grow < s.rows;
    device const uchar* wrow = w + ulong(s.first + min(grow, s.rows - 1)) * s.row_bytes;

    TILE_PRODUCT(16)
    ushort erow[TM_HELD], etok[TM_HELD];
    bool held[TM_HELD];
    for (uint16_t i = 0; i < TM_HELD; i++) {
        held[i] = TILE_HAS(i);
        etok[i] = TILE_TOKEN(i);
        erow[i] = TILE_ROW(i);
    }
    float yv[TM_HELD];
    for (uint i = 0; i < TM_HELD; i++) yv[i] = 0.0f;
    // F: 0 Q6_K, then 1 + fast.metal's Signed16 codes: 1 Q3_K, 2 IQ4_XS, 3 IQ2_XXS, 4 IQ2_XS, 5 IQ2_S, 6 IQ3_XXS,
    // 7 IQ3_S, 8 IQ1_S, 9 IQ1_M, 10 TQ1_0, 11 TQ2_0 (tensmath's Signed16 blocks: d, 16 sub-block scales, 256 small
    // signed values).
    const uint block_bytes = F == 0 ? 210 : S16_BLOCK_BYTES[F - 1];
    for (uint b = 0; b < blocks; b++) {
        device const uchar* wb = wrow + block_bytes * b;
        if (F >= 3) {
            // Sub-blocks of 32 4 lpart .. + 4, a group of 8 values at a time (s16_group), two words of threadgroup
            // memory a group; the sub-blocks' two scales of 16.
            threadgroup uint* dst = (threadgroup uint*)(ta + lrow * 256 + 128 * lpart);
            for (uint k = 0; k < 4; k++) {
                uint ib = 4 * lpart + k;
                for (uint g = 0; g < 4; g++) {
                    int q[8], sc;
                    s16_group<F - 1>(wb, ib, g, q, sc);
                    uint w0 = 0, w1 = 0;
                    for (uint e = 0; e < 4; e++) {
                        w0 |= (uint(row_live ? q[e] : 0) & 255u) << (8 * e);
                        w1 |= (uint(row_live ? q[4 + e] : 0) & 255u) << (8 * e);
                    }
                    dst[8 * k + 2 * g] = w0;
                    dst[8 * k + 2 * g + 1] = w1;
                    if (g % 2 == 0) rsc[lrow * 16 + 2 * ib + g / 2] = row_live ? int8_t(sc) : int8_t(0);
                }
            }
            if (lpart == 0) rd[lrow] = s16_d<F - 1>(wb);
            if (tid < TM_TOKENS) tda[tid] = t0 + tid < s.n ? da[ulong(t0 + tid) * blocks + b] : 0.0f;
        } else if (F != 0) {
            // Values 128 lpart .. + 128 and scales 8 lpart .. + 8, as quant/codes.rs's q3_block and iq4xs_block read
            // them, four values a 32-bit word of threadgroup memory.
            threadgroup uint* dst = (threadgroup uint*)(ta + lrow * 256 + 128 * lpart);
            for (uint w4 = 0; w4 < 32; w4++) {
                uint word = 0;
                for (uint e = 0; e < 4; e++) {
                    uint i = 128 * lpart + 4 * w4 + e;
                    int v;
                    if (F == 1) {
                        uint hh = i / 128, j = (i % 128) / 32, ll = i % 32;
                        int low = int((wb[32 + 32 * hh + ll] >> (2 * j)) & 3u);
                        v = low - ((wb[ll] & (1u << (4 * hh + j))) != 0 ? 0 : 4);
                    } else {
                        uint ib = i / 32, jj = i % 32;
                        uint byte = wb[8 + 16 * ib + (jj & 15u)];
                        v = iq4nl_value(jj < 16 ? (byte & 15u) : (byte >> 4));
                    }
                    word |= (uint(row_live ? v : 0) & 255u) << (8 * e);
                }
                dst[w4] = word;
            }
            for (uint k = 0; k < 8; k++) {
                uint sidx = 8 * lpart + k;
                int sc;
                if (F == 1) {
                    uint low = (wb[96 + sidx % 8] >> (4 * (sidx / 8))) & 15u;
                    uint high = (uint(wb[104 + sidx % 4]) >> (2 * (sidx / 4))) & 3u;
                    sc = int(low | (high << 4)) - 32;
                } else {
                    uint ib = sidx / 2, sh = le16(wb + 2);
                    sc = (int((wb[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | int(((sh >> (2 * ib)) & 3u) << 4)) - 32;
                }
                rsc[lrow * 16 + sidx] = row_live ? int8_t(sc) : int8_t(0);
            }
            if (lpart == 0) rd[lrow] = half_to_float(le16(wb + (F == 1 ? 108 : 0)));
            if (tid < TM_TOKENS) tda[tid] = t0 + tid < s.n ? da[ulong(t0 + tid) * blocks + b] : 0.0f;
        } else {
        uint h = lpart;
        device const uchar* ql = wb + 64 * h;
        device const uchar* qh = wb + 128 + 32 * h;
        // Four elements at a time, a byte each of a 32-bit word (the block is 2-aligned: two 16-bit loads a word): the
        // code's bits put together byte by byte, then q - 32 as a signed byte without a borrow between the bytes,
        // ((q | 0x80) - 0x20) ^ 0x80 for every q in 0 .. 63.
        threadgroup uint* dst = (threadgroup uint*)(ta + lrow * 256 + 128 * h);
        for (uint l = 0; l < 32; l += 4) {
            uint x = row_live ? le16(ql + l) | (le16(ql + l + 2) << 16) : 0u;
            uint z = row_live ? le16(ql + 32 + l) | (le16(ql + 32 + l + 2) << 16) : 0u;
            uint g = row_live ? le16(qh + l) | (le16(qh + l + 2) << 16) : 0u;
            uint q[4] = {(x & 0x0F0F0F0Fu) | ((g & 0x03030303u) << 4), (z & 0x0F0F0F0Fu) | ((g & 0x0C0C0C0Cu) << 2),
                         ((x >> 4) & 0x0F0F0F0Fu) | (g & 0x30303030u), ((z >> 4) & 0x0F0F0F0Fu) | ((g >> 2) & 0x30303030u)};
            for (uint c = 0; c < 4; c++)
                dst[8 * c + l / 4] = row_live ? ((q[c] | 0x80808080u) - 0x20202020u) ^ 0x80808080u : 0u;
        }
        for (uint k = 0; k < 8; k++) rsc[lrow * 16 + 8 * h + k] = row_live ? int8_t(wb[192 + 8 * h + k]) : int8_t(0);
        if (lpart == 0) rd[lrow] = half_to_float(le16(wb + 208));
        for (uint p = tid; p < TM_TOKENS; p += 128) tda[p] = t0 + p < s.n ? da[ulong(t0 + p) * blocks + b] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int iv[TM_HELD];
        for (uint i = 0; i < TM_HELD; i++) iv[i] = 0;
        for (uint sb = 0; sb < 16; sb++) {
            TILE_RUN(16, ta + 16 * sb, a + ulong(t0) * s.cols + 256 * b + 16 * sb, s.cols, tokens)
            for (uint16_t i = 0; i < TM_HELD; i++)
                if (held[i]) iv[i] += int(rsc[erow[i] * 16 + sb]) * TILE_VALUE(i);
        }
        for (uint16_t i = 0; i < TM_HELD; i++)
            if (held[i]) yv[i] = fma(rd[erow[i]] * tda[etok[i]], float(iv[i]), yv[i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < TM_HELD; i++) {
        uint row = r0 + erow[i], tok = t0 + etok[i];
        if (held[i] && row < s.rows && tok < s.n)
            y[ulong(row) * o.row_step + ulong(tok) * o.token_step] = fast_finish(yv[i], row, bias, s);
    }
}

#define q6_k_tile s16_tile<0>
#define q3_k_tile s16_tile<1>
#define iq4_xs_tile s16_tile<2>
#define iq2_xxs_tile s16_tile<3>
#define iq2_xs_tile s16_tile<4>
#define iq2_s_tile s16_tile<5>
#define iq3_xxs_tile s16_tile<6>
#define iq3_s_tile s16_tile<7>
#define iq1_s_tile s16_tile<8>
#define iq1_m_tile s16_tile<9>
#define tq1_0_tile s16_tile<10>
#define tq2_0_tile s16_tile<11>

#define Q6_K_MEMORY                                                                                               \
    threadgroup int8_t ta[TM_ROWS * 256 + TM_EXTRA];                                                                         \
    threadgroup int8_t rsc[TM_ROWS * 16];                                                                         \
    threadgroup float rd[TM_ROWS];                                                                                \
    threadgroup float tda[TM_TOKENS];

kernel void tensor_q6_k(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],
                        device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],
                        device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], TILE_THREAD) {
    Q6_K_MEMORY
    FastShape c = s;
    c.affine = 0;
    q6_k_tile(w, a, da, sums, y, y, c, Out{s.n, 1, 1.0f, 0}, tg.x * TM_ROWS, tg.y * TM_TOKENS, TILE_HERE, ta, rsc, rd, tda);
}

TENSOR_MOE(q6_k, 24, Q6_K_MEMORY, ta, rsc, rd, tda)
TENSOR_LAID(q6_k, Q6_K_MEMORY, ta, rsc, rd, tda)

// Q3_K and IQ4_XS: Q6_K's tile with their own staging (their values -4 .. 3 and -127 .. 113, int8).
#define TENSOR_S16(FORMAT)                                                                                         \
    kernel void tensor_##FORMAT(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],        \
                                device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],     \
                                device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],               \
                                uint2 tg [[threadgroup_position_in_grid]],                                        \
                                TILE_THREAD) {                                     \
        Q6_K_MEMORY                                                                                                \
        FastShape c = s;                                                                                           \
        c.affine = 0;                                                                                              \
        FORMAT##_tile(w, a, da, sums, y, y, c, Out{s.n, 1, 1.0f, 0}, tg.x * TM_ROWS, tg.y * TM_TOKENS, TILE_HERE, ta,    \
                      rsc, rd, tda);                                                                               \
    }                                                                                                              \
    TENSOR_MOE(FORMAT, 24, Q6_K_MEMORY, ta, rsc, rd, tda)                                                          \
    TENSOR_LAID(FORMAT, Q6_K_MEMORY, ta, rsc, rd, tda)
TENSOR_S16(q3_k)
TENSOR_S16(iq4_xs)
TENSOR_S16(iq2_xxs)
TENSOR_S16(iq2_xs)
TENSOR_S16(iq2_s)
TENSOR_S16(iq3_xxs)
TENSOR_S16(iq3_s)
TENSOR_S16(iq1_s)
TENSOR_S16(iq1_m)
TENSOR_S16(tq1_0)
TENSOR_S16(tq2_0)

// Q2_K (packed.rs q2_product): per block I = sum over s of sc[s] * sum q*a and M = sum over s of m[s] * sum a over the
// 16 sub-blocks of 16, then y = fma(da, fma(d, I, -(dmin * M)), y), as Q4_K's with sub-blocks of 16. The codes (0 ..
// 3) staged as int8, a matmul2d of 16 a sub-block, exact into int32; the tokens' 16 sums of 16 from the packing.
static inline void q2_k_tile(device const uchar* w, device const int8_t* a, device const float* da,
                             device const short* sums, device float* y, device const float* bias, FastShape s, Out o,
                             uint r0, uint t0, TileThread th, threadgroup int8_t* ta, threadgroup uchar* rsc,
                             threadgroup uchar* rm, threadgroup float* rd, threadgroup float* rdmin,
                             threadgroup short* tsum, threadgroup float* tda) {
    const ushort tid = th.tid;
    uint blocks = s.cols / 256;
    int tokens = int(min(uint(TM_TOKENS), s.n - t0));
    uint lrow = tid / 2, lpart = tid % 2;
    uint grow = r0 + lrow;
    bool row_live = grow < s.rows;
    device const uchar* wrow = w + ulong(s.first + min(grow, s.rows - 1)) * s.row_bytes;
    TILE_PRODUCT(16)
    ushort erow[TM_HELD], etok[TM_HELD];
    bool held[TM_HELD];
    for (uint16_t i = 0; i < TM_HELD; i++) {
        held[i] = TILE_HAS(i);
        etok[i] = TILE_TOKEN(i);
        erow[i] = TILE_ROW(i);
    }
    float yv[TM_HELD];
    for (uint i = 0; i < TM_HELD; i++) yv[i] = 0.0f;
    for (uint b = 0; b < blocks; b++) {
        device const uchar* wb = wrow + 84 * b;
        // Half lpart of the block: value 128 h + 32 j + ll is (qs[32 h + ll] >> 2 j) & 3 (qs from byte 16), four
        // values a word; scale bytes 8 lpart .. + 8 (sc the low nibble, m the high).
        threadgroup uint* dst = (threadgroup uint*)(ta + lrow * 256 + 128 * lpart);
        device const uchar* qs = wb + 16 + 32 * lpart;
        for (uint j = 0; j < 4; j++) {
            for (uint l = 0; l < 32; l += 4) {
                uint q4 = row_live ? (le16(qs + l) | (le16(qs + l + 2) << 16)) : 0u;
                dst[8 * j + l / 4] = (q4 >> (2 * j)) & 0x03030303u;
            }
        }
        for (uint k = 0; k < 8; k++) {
            uint sm = row_live ? uint(wb[8 * lpart + k]) : 0u;
            rsc[lrow * 16 + 8 * lpart + k] = uchar(sm & 15u);
            rm[lrow * 16 + 8 * lpart + k] = uchar(sm >> 4);
        }
        if (lpart == 0) {
            rd[lrow] = half_to_float(le16(wb + 80));
            rdmin[lrow] = half_to_float(le16(wb + 82));
        }
        for (uint p = tid; p < TM_TOKENS * 16; p += 128) {
            uint lt = p / 16, q = p % 16, gt = t0 + lt;
            bool live = gt < s.n;
            tsum[lt * 16 + q] = live ? sums[(ulong(gt) * blocks + b) * 24 + q] : short(0);
            if (q == 0) tda[lt] = live ? da[ulong(gt) * blocks + b] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        int iv[TM_HELD];
        for (uint i = 0; i < TM_HELD; i++) iv[i] = 0;
        for (uint sb = 0; sb < 16; sb++) {
            TILE_RUN(16, ta + 16 * sb, a + ulong(t0) * s.cols + 256 * b + 16 * sb, s.cols, tokens)
            for (uint16_t i = 0; i < TM_HELD; i++)
                if (held[i]) iv[i] += int(rsc[erow[i] * 16 + sb]) * TILE_VALUE(i);
        }
        for (uint16_t i = 0; i < TM_HELD; i++) {
            if (!held[i]) continue;
            uint row = erow[i], tok = etok[i];
            int m = 0;
            for (uint k = 0; k < 16; k++) m += int(rm[row * 16 + k]) * int(tsum[tok * 16 + k]);
            yv[i] = fma(tda[tok], fma(rd[row], float(iv[i]), -(rdmin[row] * float(m))), yv[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < TM_HELD; i++) {
        uint row = r0 + erow[i], tok = t0 + etok[i];
        if (held[i] && row < s.rows && tok < s.n)
            y[ulong(row) * o.row_step + ulong(tok) * o.token_step] = fast_finish(yv[i], row, bias, s);
    }
}

#define Q2_K_MEMORY                                                                                               \
    threadgroup int8_t ta[TM_ROWS * 256 + TM_EXTRA];                                                                         \
    threadgroup uchar rsc[TM_ROWS * 16], rm[TM_ROWS * 16];                                                        \
    threadgroup float rd[TM_ROWS], rdmin[TM_ROWS];                                                                \
    threadgroup short tsum[TM_TOKENS * 16];                                                                       \
    threadgroup float tda[TM_TOKENS];

kernel void tensor_q2_k(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],
                        device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],
                        device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], TILE_THREAD) {
    Q2_K_MEMORY
    FastShape c = s;
    c.affine = 0;
    q2_k_tile(w, a, da, sums, y, y, c, Out{s.n, 1, 1.0f, 0}, tg.x * TM_ROWS, tg.y * TM_TOKENS, TILE_HERE, ta, rsc, rm, rd, rdmin,
              tsum, tda);
}
TENSOR_MOE(q2_k, 24, Q2_K_MEMORY, ta, rsc, rm, rd, rdmin, tsum, tda)
TENSOR_LAID(q2_k, Q2_K_MEMORY, ta, rsc, rm, rd, rdmin, tsum, tda)

// The fast product of the legacy formats (KIND 0 Q8_0, 1 Q4_0, 2 Q5_0, 3 IQ4_NL, 4 MXFP4, 7 Q2_0) with Q8_0-packed rows, many tokens: per block of
// 32, I = sum w*a (w = q, q - 8, q - 16) and y = fma(dw * da, I, y), the blocks in order (tensmath's packed.rs). Eight
// blocks are staged at a time (their codes as int8 and the rows' scales), then one `matmul2d` of 32 a block, exact into
// int32, and each element's step. Q4_0's element j is the low nibble of qs[j] below 16 and the high one of qs[j - 16]
// from 16; Q5_0 adds bit j of qh as the fifth bit. Q2_0's blocks hold 64 values: block b of 32 is half b % 2 of its block b / 2, with that
// block's scale, and w = the 2-bit code - 1.
template <uint KIND>
static inline void tensor_legacy(device const uchar* w, device const int8_t* a, device const float* da,
                                 device float* y, device const float* bias, FastShape s, Out o, uint2 tg, TileThread th,
                                 threadgroup int8_t* ta, threadgroup float* rdw, threadgroup float* tda) {
    const ushort tid = th.tid;
    constexpr uint BB = KIND == 0 ? 34 : KIND == 1 ? 18 : KIND == 2 ? 22 : KIND == 3 ? 18 : 17;
    uint r0 = tg.x * TM_ROWS, t0 = tg.y * TM_TOKENS;
    uint blocks = s.cols / 32;
    int tokens = int(min(uint(TM_TOKENS), s.n - t0));
    TILE_PRODUCT(32)
    ushort erow[TM_HELD], etok[TM_HELD];
    bool held[TM_HELD];
    for (uint16_t i = 0; i < TM_HELD; i++) {
        held[i] = TILE_HAS(i);
        etok[i] = TILE_TOKEN(i);
        erow[i] = TILE_ROW(i);
    }
    float yv[TM_HELD];
    for (uint i = 0; i < TM_HELD; i++) yv[i] = 0.0f;
    for (uint b0 = 0; b0 < blocks; b0 += 8) {
        uint here = min(8u, blocks - b0);
        // Thread tid stages (row, block) pairs tid, tid + 128, ...: a row's eight blocks are eight pairs.
        for (uint p = tid; p < TM_ROWS * 8; p += 128) {
            uint row = p / 8, blk = p % 8;
            uint grow = r0 + row;
            bool live = grow < s.rows && blk < here;
            uint at = b0 + min(blk, here - 1);
            device const uchar* bp = w + ulong(s.first + min(grow, s.rows - 1)) * s.row_bytes + (KIND == 7 ? 18 * (at / 2) : BB * at);
            threadgroup int8_t* dst = ta + row * 256 + 32 * blk;
            rdw[row * 8 + blk] = !live ? 0.0f : KIND == 4 ? e8m0_half(bp[0]) : half_to_float(le16(bp));
            if (KIND == 0) {
                for (uint j = 0; j < 32; j++) dst[j] = live ? int8_t(bp[2 + j]) : int8_t(0);
            } else if (KIND == 7) {
                for (uint k = 0; k < 8; k++) {
                    uint codes = bp[2 + 8 * (at & 1u) + k];
                    for (uint e = 0; e < 4; e++) dst[4 * k + e] = int8_t(live ? int((codes >> (2 * e)) & 3u) - 1 : 0);
                }
            } else {
                uint qh = KIND == 2 ? le16(bp + 2) | (le16(bp + 4) << 16) : 0u;
                device const uchar* qs = bp + (KIND == 2 ? 6 : KIND == 4 ? 1 : 2);
                for (uint j = 0; j < 16; j++) {
                    uint byte = live ? uint(qs[j]) : 0u;
                    int lo = int(byte & 15u), hi = int(byte >> 4);
                    if (KIND == 1) {
                        dst[j] = int8_t(live ? lo - 8 : 0);
                        dst[16 + j] = int8_t(live ? hi - 8 : 0);
                    } else if (KIND == 3) {
                        dst[j] = int8_t(live ? iq4nl_value(uint(lo)) : 0);
                        dst[16 + j] = int8_t(live ? iq4nl_value(uint(hi)) : 0);
                    } else if (KIND == 4) {
                        dst[j] = int8_t(live ? fp4_value(uint(lo)) : 0);
                        dst[16 + j] = int8_t(live ? fp4_value(uint(hi)) : 0);
                    } else {
                        dst[j] = int8_t(live ? (lo | int(((qh >> j) & 1u) << 4)) - 16 : 0);
                        dst[16 + j] = int8_t(live ? (hi | int(((qh >> (j + 16)) & 1u) << 4)) - 16 : 0);
                    }
                }
            }
        }
        for (uint p = tid; p < TM_TOKENS * 8; p += 128) {
            uint tok = p / 8, blk = p % 8;
            tda[p] = t0 + tok < s.n && blk < here ? da[ulong(t0 + tok) * blocks + b0 + blk] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint blk = 0; blk < here; blk++) {
            TILE_RUN(32, ta + 32 * blk, a + ulong(t0) * s.cols + 32 * (b0 + blk), s.cols, tokens)
            for (uint16_t i = 0; i < TM_HELD; i++)
                if (held[i]) {
                    float scale = rdw[erow[i] * 8 + blk] * tda[etok[i] * 8 + blk];
                    yv[i] = fma(scale, float(TILE_VALUE(i)), yv[i]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint16_t i = 0; i < TM_HELD; i++) {
        uint row = r0 + erow[i], tok = t0 + etok[i];
        if (held[i] && row < s.rows && tok < s.n)
            y[ulong(row) * o.row_step + ulong(tok) * o.token_step] = fast_finish(yv[i], row, bias, s);
    }
}

#define TENSOR_LEGACY(NAME, KIND)                                                                                   \
    kernel void NAME(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],                    \
                     device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],                 \
                     device float* y [[buffer(4)]], constant FastShape& s [[buffer(5)]],                           \
                     uint2 tg [[threadgroup_position_in_grid]], TILE_THREAD) {      \
        (void)sums;                                                                                                 \
        threadgroup int8_t ta[TM_ROWS * 256 + TM_EXTRA];                                                                       \
        threadgroup float rdw[TM_ROWS * 8];                                                                         \
        threadgroup float tda[TM_TOKENS * 8];                                                                       \
        FastShape c = s;                                                                                            \
        c.affine = 0;                                                                                               \
        tensor_legacy<KIND>(w, a, da, y, y, c, Out{s.n, 1, 1.0f, 0}, tg, TILE_HERE, ta, rdw, tda);                  \
    }                                                                                                               \
    kernel void NAME##_laid(device const uchar* w [[buffer(0)]], device const int8_t* a [[buffer(1)]],             \
                            device const float* da [[buffer(2)]], device const short* sums [[buffer(3)]],          \
                            device float* y [[buffer(4)]], device const float* bias [[buffer(5)]],                 \
                            constant LaidShape& l [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],        \
                            TILE_THREAD) {                                          \
        (void)sums;                                                                                                 \
        threadgroup int8_t ta[TM_ROWS * 256 + TM_EXTRA];                                                                       \
        threadgroup float rdw[TM_ROWS * 8];                                                                         \
        threadgroup float tda[TM_TOKENS * 8];                                                                       \
        tensor_legacy<KIND>(w, a, da, y, bias, l.f, Out{1, l.stride, 1.0f, 0}, tg, TILE_HERE, ta, rdw, tda);        \
    }
TENSOR_LEGACY(tensor_q8_0, 0)
TENSOR_LEGACY(tensor_q4_0, 1)
TENSOR_LEGACY(tensor_q5_0, 2)
TENSOR_LEGACY(tensor_iq4_nl, 3)
TENSOR_LEGACY(tensor_mxfp4, 4)
TENSOR_LEGACY(tensor_q2_0, 7)

// A mixture's experts of the 32-value formats in one launch (fast_moe_<format>'s arguments), as TENSOR_MOE.
#define TENSOR_MOE_LEGACY(FORMAT, KIND)                                                                            \
    kernel void tensor_moe_##FORMAT(device const uchar* w [[buffer(0)]], device const uint* runs [[buffer(1)]],   \
                                    device const int8_t* a [[buffer(2)]], device const float* da [[buffer(3)]],   \
                                    device const short* sums [[buffer(4)]], device float* y [[buffer(5)]],       \
                                    device const float* scales [[buffer(6)]],                                     \
                                    constant FastMoeShape& m [[buffer(7)]],                                       \
                                    uint3 tg [[threadgroup_position_in_grid]],                                    \
                                    TILE_THREAD) {                                 \
        (void)sums;                                                                                                \
        uint e = runs[3 * tg.z], first = runs[3 * tg.z + 1], count = runs[3 * tg.z + 2];                          \
        if (tg.y * TM_TOKENS >= count) return;                                                                     \
        threadgroup int8_t ta[TM_ROWS * 256 + TM_EXTRA];                                                                      \
        threadgroup float rdw[TM_ROWS * 8];                                                                        \
        threadgroup float tda[TM_TOKENS * 8];                                                                      \
        uint pb = m.cols / 32;                                                                                     \
        FastShape s = {m.cols, m.row_bytes, e * m.expert_rows + m.row_offset, m.rows, count, m.affine, 0,           \
                       m.has_scales != 0 ? scales[e] : 1.0f};                                                       \
        tensor_legacy<KIND>(w, a + ulong(first) * m.cols, da + ulong(first) * pb, y + ulong(first) * m.step, y, s,  \
                            Out{1, m.step, 1.0f, 0}, uint2(tg.x, tg.y), TILE_HERE, ta, rdw, tda);                   \
    }
TENSOR_MOE_LEGACY(q8_0, 0)
TENSOR_MOE_LEGACY(q4_0, 1)
TENSOR_MOE_LEGACY(q5_0, 2)
TENSOR_MOE_LEGACY(iq4_nl, 3)
TENSOR_MOE_LEGACY(mxfp4, 4)
TENSOR_MOE_LEGACY(q2_0, 7)
