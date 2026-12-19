// The exact matrix products of tensmath's `linear::products`, Precision::Exact: y = x @ W.T with every value the bits
// of tensmath's `dot` of the activation row and the dequantised weight row.
//
// One SIMD group (32 threads) computes one weight row's products with up to TOKENS activation rows at a time. Lane k
// keeps the running sums of positions k, k + 32, k + 64, ... of the row, as tensmath's dot.rs defines its 32 lanes;
// reduce_lanes (defined.metal) adds the lanes in the definition's order and lane 0 adds the tail. Each weight value
// is decoded once and used for every token of the group.
//
// The decoders follow tensmath's reference decoders operation for operation, as tensmath-cuda's linear.cu does (the
// comments name the reference function). Fused multiply-adds are written out where the definition has them, and the
// compiler is told never to fuse anything else (defined.metal's pragmas, and fast math off when the source is
// compiled): `dl * code - ml` of Q4_K is a product, then a difference, each rounded.

// ---- reading the stored bytes ------------------------------------------------------------------------

// A 16-bit word at an even offset, a 32-bit one at a multiple of 4: one load each (Apple GPUs are little-endian, as
// the files). Every format here has blocks of an even size, so a block, and with it a row, starts at an even offset,
// and its half-precision scales are at even offsets in it; only F32's values are read 32 bits at a time.
static inline uint le16(device const uchar* p) { return uint(*(device const ushort*)p); }
static inline uint le32(device const uchar* p) { return *(device const uint*)p; }
// IEEE half precision to f32: exact for every value, subnormals and NaNs included.
static inline float half_to_float(uint h) { return float(as_type<half>(ushort(h))); }
// bfloat16 to f32: the 16 bits are the f32's top half.
static inline float bfloat_to_float(uint h) { return as_type<float>(h << 16); }

// ---- one weight value: weight_<format>(row, i) is value i of the row ----------------------------------

static inline float weight_f32(device const uchar* row, uint i) { return as_type<float>(le32(row + 4 * i)); }
static inline float weight_f16(device const uchar* row, uint i) { return half_to_float(le16(row + 2 * i)); }
static inline float weight_bf16(device const uchar* row, uint i) { return bfloat_to_float(le16(row + 2 * i)); }

// legacy::dequant_q4_0: blocks of 32 values in 18 bytes. y = (code - 8) * d; values 0..16 are the low nibbles of the
// 16 code bytes and values 16..32 their high nibbles.
static inline float weight_q4_0(device const uchar* row, uint i) {
    device const uchar* b = row + 18 * (i / 32);
    uint l = i % 32;
    float d = half_to_float(le16(b));
    uint byte = b[2 + (l & 15)];
    int code = int(l < 16 ? (byte & 15u) : (byte >> 4));
    return float(code - 8) * d;
}

// legacy::dequant_q5_0: blocks of 32 values in 22 bytes. As Q4_0 with a fifth bit, bit l of the 32-bit word qh for
// value l, and y = (code - 16) * d.
static inline float weight_q5_0(device const uchar* row, uint i) {
    device const uchar* b = row + 22 * (i / 32);
    uint l = i % 32;
    float d = half_to_float(le16(b));
    uint qh = le16(b + 2) | (le16(b + 4) << 16);
    uint byte = b[6 + (l & 15)];
    uint low = l < 16 ? (byte & 15u) : (byte >> 4);
    int code = int(low | (((qh >> l) & 1u) << 4));
    return float(code - 16) * d;
}

// legacy::dequant_q8_0: blocks of 32 values in 34 bytes. y = code * d with signed 8-bit codes.
static inline float weight_q8_0(device const uchar* row, uint i) {
    device const uchar* b = row + 34 * (i / 32);
    float d = half_to_float(le16(b));
    return float(as_type<char>(b[2 + i % 32])) * d;
}

// kquants::scale_min_k4: the 6-bit scale and minimum of sub-block j (0..8), packed in 12 bytes.
static inline void scale_min_k4(uint j, device const uchar* q, thread uint& scale, thread uint& minimum) {
    if (j < 4) {
        scale = q[j] & 63u;
        minimum = q[j + 4] & 63u;
    } else {
        scale = (q[j + 4] & 15u) | (uint(q[j - 4] >> 6) << 4);
        minimum = uint(q[j + 4] >> 4) | (uint(q[j] >> 6) << 4);
    }
}

// kquants::dequant_q4_k: blocks of 256 values in 144 bytes, in eight sub-blocks of 32. y = (d * scale) * code -
// (dmin * minimum): the multiplication, then the subtraction, each rounded. Sub-blocks 2j and 2j + 1 share 32 code
// bytes: the low nibbles are the first, the high the second.
static inline float weight_q4_k(device const uchar* row, uint i) {
    device const uchar* b = row + 144 * (i / 256);
    uint v = i % 256, sub = v / 32, l = v % 32;
    float d = half_to_float(le16(b)), dmin = half_to_float(le16(b + 2));
    uint scale, minimum;
    scale_min_k4(sub, b + 4, scale, minimum);
    float dl = d * float(scale), ml = dmin * float(minimum);
    uint byte = b[16 + 32 * (sub / 2) + l];
    uint code = (sub & 1u) ? (byte >> 4) : (byte & 15u);
    return dl * float(code) - ml;
}

// kquants::dequant_q5_k: blocks of 256 values in 176 bytes. As Q4_K with a fifth bit: byte l of qh holds the fifth
// bits of value l of all eight sub-blocks, sub-block s in bit s.
static inline float weight_q5_k(device const uchar* row, uint i) {
    device const uchar* b = row + 176 * (i / 256);
    uint v = i % 256, sub = v / 32, l = v % 32;
    float d = half_to_float(le16(b)), dmin = half_to_float(le16(b + 2));
    uint scale, minimum;
    scale_min_k4(sub, b + 4, scale, minimum);
    float dl = d * float(scale), ml = dmin * float(minimum);
    uint byte = b[48 + 32 * (sub / 2) + l];
    uint low = (sub & 1u) ? (byte >> 4) : (byte & 15u);
    uint code = low + (((b[16 + l] >> sub) & 1u) << 4);
    return dl * float(code) - ml;
}

// kquants::dequant_q6_k: blocks of 256 values in 210 bytes, in two halves of 128. In each half, four groups of 32
// six-bit codes: the low four bits are a nibble of ql (groups 0 and 2 from the first 32 bytes of the half, 1 and 3
// from the next 32; groups 0 and 1 the low nibble, 2 and 3 the high), the high two bits are bit pair g of byte l of
// qh. y = (d * scale) * (code - 32), with one signed 8-bit scale per 16 values.
static inline float weight_q6_k(device const uchar* row, uint i) {
    device const uchar* b = row + 210 * (i / 256);
    uint v = i % 256, h = v / 128, w = v % 128, g = w / 32, l = w % 32;
    float d = half_to_float(le16(b + 208));
    uint byte = b[64 * h + ((g & 1u) ? 32 : 0) + l];
    uint low = g < 2 ? (byte & 15u) : (byte >> 4);
    uint high = (b[128 + 32 * h + l] >> (2 * g)) & 3u;
    int code = int(low | (high << 4)) - 32;
    float scale = float(as_type<char>(b[192 + 8 * h + 2 * g + l / 16]));
    return d * scale * float(code);
}

// ---- the values of one block, as one lane needs them ---------------------------------------------------
//
// The kernels walk a row a block at a time. Lane `lane` of the SIMD group needs, of each block, the values with
// index `lane` in each group of 32: one value of a block of 32, eight of a block of 256. group_<format>(row, block,
// lane, v) computes exactly those, v[g] = value (block * BS + 32 * g + lane) of the row, each with the arithmetic of
// weight_<format> above (and so of the reference decoder), but with what a whole block shares (its scales) worked
// out once. BS_<format> is the block's values.

#define BS_f32 32
#define BS_f16 32
#define BS_bf16 32
#define BS_q4_0 32
#define BS_q5_0 32
#define BS_q8_0 32
#define BS_q4_k 256
#define BS_q5_k 256
#define BS_q6_k 256
#define BS_q2_k 256
#define BS_q3_k 256
#define BS_iq4_xs 256
#define BS_iq4_nl 32
#define BS_mxfp4 32

// ---- Q2_K, Q3_K, IQ4_XS, IQ4_NL and MXFP4 ----------------------------------------------------------------------
//
// Each weight_<format> is its reference decoder in tensmath's src/quant/ (kquants.rs, iquants.rs, small.rs),
// operation for operation, as tensmath-cuda's linear.cu writes them; a 256-value format's group_<format> asks it for
// each of a lane's eight values (its block's scales worked out again each time: the same arithmetic). MXFP4's blocks
// are 17 bytes, so it is read a byte at a time.

// KVALUES_IQ4NL[code] for a code below 16: the table's bytes held in four constant words (no memory read).
static inline int iq4nl_value(uint code) {
    uint word = (code & 8u) ? ((code & 4u) ? 0x71594535u : 0x26190d01u) : ((code & 4u) ? 0xf6eaddcfu : 0xbfad9881u);
    return int(as_type<char>(uchar((word >> (8 * (code & 3u))) & 255u)));
}

// The same values as a constant array. In the one-token IQ4_XS product (fast.metal's fast_iq4_xs), whose arithmetic
// bound it, the array was 15% faster than the four words picked by selects and a shift (M6); in the prompt tiles'
// staging (tensor.metal) it was slower, so they keep the words.
constant char KVALUES_IQ4NL_C[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
static inline int iq4nl_value_array(uint code) {
    return int(KVALUES_IQ4NL_C[code & 15u]);
}

// KVALUES_FP4[code]: 0, 1, 2, 3, 4, 6, 8, 12 for codes 0 .. 7, then 0 and the others negated (twice the E2M1
// values), the magnitudes the nibbles of one constant.
static inline int fp4_value(uint code) {
    int magnitude = int((0xC8643210u >> (4 * (code & 7u))) & 15u);
    return (code & 8u) ? -magnitude : magnitude;
}

// small::e8m0_half: half of 2^(e - 127), as f32 bits (a subnormal for e below 2).
static inline float e8m0_half(uint e) { return as_type<float>(e < 2 ? (0x00200000u << e) : ((e - 1) << 23)); }

// kquants::dequant_q2_k: blocks of 256 in 84 bytes, `u8 scales[16]; u8 qs[64]; f16 d; f16 dmin`. Value v is in
// half n = v / 128; there, shift 2 j for j = (v % 128) / 32, the 16 values of sub-block h = (v % 32) / 16 read
// qs[32 n + 16 h + l]; its scale byte is the (8 n + 2 j + h)-th. y = dl * code - ml, dl = d * (s & 15),
// ml = dmin * (s >> 4).
static inline float weight_q2_k(device const uchar* row, uint i) {
    device const uchar* b = row + 84 * (i / 256);
    uint v = i % 256, n = v / 128, j = (v % 128) / 32, h = (v % 32) / 16, l = v % 16;
    float d = half_to_float(le16(b + 80)), dmin = half_to_float(le16(b + 82));
    uint s = b[8 * n + 2 * j + h];
    float dl = d * float(s & 15u), ml = dmin * float(s >> 4);
    uint code = (b[16 + 32 * n + 16 * h + l] >> (2 * j)) & 3u;
    return dl * float(code) - ml;
}

// kquants::dequant_q3_k: blocks of 256 in 110 bytes, `u8 hmask[32]; u8 qs[64]; u8 scales[12]; f16 d`. Value v as
// in Q2_K; its high bit is bit 4 n + j of hmask[16 h + l], and a clear one subtracts 4. Scale k = 8 n + 2 j + h of
// the 16 six-bit scales: the low four bits from byte k % 8 of scales (its low nibble for k < 8, its high one
// beyond), the high two from bits 2 (k / 4) of byte 8 + k % 4. y = dl * (low - high), dl = d * (scale - 32).
static inline float weight_q3_k(device const uchar* row, uint i) {
    device const uchar* b = row + 110 * (i / 256);
    uint v = i % 256, n = v / 128, j = (v % 128) / 32, h = (v % 32) / 16, l = v % 16;
    float d = half_to_float(le16(b + 108));
    uint k = 8 * n + 2 * j + h;
    uint lowsrc = b[96 + k % 8];
    uint scale = (k < 8 ? (lowsrc & 15u) : (lowsrc >> 4)) | (((uint(b[104 + k % 4]) >> (2 * (k / 4))) & 3u) << 4);
    float dl = d * float(int(scale) - 32);
    int low = int((b[32 + 32 * n + 16 * h + l] >> (2 * j)) & 3u);
    int high = (b[16 * h + l] & (1u << (4 * n + j))) != 0 ? 0 : 4;
    return dl * float(low - high);
}

// iquants::dequant_iq4_xs: blocks of 256 in 136 bytes, `f16 d; u16 scales_h; u8 scales_l[4]; u8 qs[128]`. Group
// ib = v / 32 has the six-bit scale ls (low four bits from scales_l, high two from scales_h); y = dl * value,
// dl = d * (ls - 32).
static inline float weight_iq4_xs(device const uchar* row, uint i) {
    device const uchar* b = row + 136 * (i / 256);
    uint v = i % 256, ib = v / 32, l = v % 32;
    float d = half_to_float(le16(b));
    uint sh = le16(b + 2);
    int ls = int((b[4 + ib / 2] >> (4 * (ib % 2))) & 15u) | int(((sh >> (2 * ib)) & 3u) << 4);
    float dl = d * float(ls - 32);
    uint byte = b[8 + 16 * ib + (l & 15)];
    uint code = l < 16 ? (byte & 15u) : (byte >> 4);
    return dl * float(iq4nl_value(code));
}

// iquants::dequant_iq4_nl: blocks of 32 in 18 bytes, `f16 d; u8 qs[16]`; the nibbles index KVALUES_IQ4NL.
static inline float weight_iq4_nl(device const uchar* row, uint i) {
    device const uchar* b = row + 18 * (i / 32);
    uint l = i % 32;
    float d = half_to_float(le16(b));
    uint byte = b[2 + (l & 15)];
    uint code = l < 16 ? (byte & 15u) : (byte >> 4);
    return d * float(iq4nl_value(code));
}

// small::dequant_mxfp4: blocks of 32 in 17 bytes, `u8 e; u8 qs[16]`. y = KVALUES_FP4[code] * e8m0_half(e), values
// 0 .. 16 the low nibbles and 16 .. 32 the high (exact: a small integer times a power of two).
static inline float weight_mxfp4(device const uchar* row, uint i) {
    device const uchar* b = row + 17 * (i / 32);
    uint l = i % 32;
    uint byte = b[1 + (l & 15)];
    uint code = l < 16 ? (byte & 15u) : (byte >> 4);
    return float(fp4_value(code)) * e8m0_half(b[0]);
}

#define GROUP_OF_256(FORMAT)                                                                                      \
    static inline void group_##FORMAT(device const uchar* row, uint blk, uint lane, thread float* v) {          \
        for (uint g = 0; g < 8; g++) v[g] = weight_##FORMAT(row, 256 * blk + lane + 32 * g);                     \
    }
#define GROUP_OF_32(FORMAT)                                                                                       \
    static inline void group_##FORMAT(device const uchar* row, uint blk, uint lane, thread float* v) {          \
        v[0] = weight_##FORMAT(row, 32 * blk + lane);                                                           \
    }
GROUP_OF_256(q2_k)
GROUP_OF_256(q3_k)
GROUP_OF_256(iq4_xs)
GROUP_OF_32(iq4_nl)
GROUP_OF_32(mxfp4)

// ---- Q4_1, Q5_1, the IQ grid formats, TQ1_0 and TQ2_0 ----------------------------------------------------------
//
// weight_<format>: the reference decoder in tensmath's src/quant/ (legacy.rs, iquants.rs, small.rs), operation for
// operation, as tensmath-cuda's linear.cu writes it. Their blocks are an even number of bytes but not always a
// multiple of 4: their 32-bit words are read as two 16-bit loads (le32_2). The grids are kernels/iq.metal's.
static inline uint le32_2(device const uchar* p) { return le16(p) | (le16(p + 2) << 16); }
// sign(s, j) of quant::mod: -1 if bit j of the sign byte s is set, else 1.
static inline float iq_sign(uint s, uint j) { return ((s >> j) & 1u) != 0 ? -1.0f : 1.0f; }

// legacy::dequant_q4_1: blocks of 32 in 20 bytes, `f16 d; f16 m; u8 qs[16]`. y = code * d + m.
static inline float weight_q4_1(device const uchar* row, uint i) {
    device const uchar* b = row + 20 * (i / 32);
    uint l = i % 32;
    float d = half_to_float(le16(b)), m = half_to_float(le16(b + 2));
    uint byte = b[4 + (l & 15)];
    uint code = l < 16 ? (byte & 15u) : (byte >> 4);
    return float(code) * d + m;
}

// legacy::dequant_q5_1: blocks of 32 in 24 bytes, `f16 d; f16 m; u8 qh[4]; u8 qs[16]`. As Q4_1 with a fifth bit,
// bit l of qh for value l.
static inline float weight_q5_1(device const uchar* row, uint i) {
    device const uchar* b = row + 24 * (i / 32);
    uint l = i % 32;
    float d = half_to_float(le16(b)), m = half_to_float(le16(b + 2));
    uint qh = le32(b + 4);
    uint byte = b[8 + (l & 15)];
    uint code = (l < 16 ? (byte & 15u) : (byte >> 4)) | (((qh >> l) & 1u) << 4);
    return float(code) * d + m;
}

// iquants::dequant_iq2_xxs: blocks of 256 in 66 bytes, `f16 d; u16 qs[32]`. Group ib = v / 32 is the words a0, a1
// at 2 + 8 ib: byte l of a0 indexes IQ2XXS_GRID for its eight values l, the 7 bits at 7 l of a1 KSIGNS_IQ2XS, and
// its top four bits the scale: db = d * (0.5 + (a1 >> 28)) * 0.25, y = db * grid * sign.
static inline float weight_iq2_xxs(device const uchar* row, uint i) {
    device const uchar* b = row + 66 * (i / 256);
    uint v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    uint a0 = le32_2(b + 2 + 8 * ib), a1 = le32_2(b + 6 + 8 * ib);
    float db = d * (0.5f + float(a1 >> 28)) * 0.25f;
    uint g = uint(IQ2XXS_GRID[(a0 >> (8 * l)) & 255u] >> (8 * j)) & 255u;
    uint s = KSIGNS_IQ2XS[(a1 >> (7 * l)) & 127u];
    return db * float(g) * iq_sign(s, j);
}

// iquants::dequant_iq2_xs: blocks of 256 in 74 bytes, `f16 d; u16 qs[32]; u8 scales[8]`. Each u16 a 9-bit index
// into IQ2XS_GRID and a 7-bit sign index; two four-bit scales a group, one for each 16 values.
static inline float weight_iq2_xs(device const uchar* row, uint i) {
    device const uchar* b = row + 74 * (i / 256);
    uint v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    uint sc = b[66 + ib];
    float db = d * (0.5f + float(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
    uint q = le16(b + 2 + 2 * (4 * ib + l));
    uint g = uint(IQ2XS_GRID[q & 511u] >> (8 * j)) & 255u;
    uint s = KSIGNS_IQ2XS[q >> 9];
    return db * float(g) * iq_sign(s, j);
}

// iquants::dequant_iq2_s: blocks of 256 in 82 bytes, `f16 d; u8 qs[32]; u8 signs[32]; u8 qh[8]; u8 scales[8]`.
// 10-bit indices into IQ2S_GRID (the low eight bits in qs, the top two in qh), whole sign bytes.
static inline float weight_iq2_s(device const uchar* row, uint i) {
    device const uchar* b = row + 82 * (i / 256);
    uint v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    uint sc = b[74 + ib];
    float db = d * (0.5f + float(l < 2 ? (sc & 15u) : (sc >> 4))) * 0.25f;
    uint index = uint(b[2 + 4 * ib + l]) | ((uint(b[66 + ib]) << (8 - 2 * l)) & 0x300u);
    uint g = uint(IQ2S_GRID[index] >> (8 * j)) & 255u;
    uint s = b[34 + 4 * ib + l];
    return db * float(g) * iq_sign(s, j);
}

// iquants::dequant_iq3_xxs: blocks of 256 in 98 bytes, `f16 d; u8 qs[96]`. qs[8 ib + 2 l] and qs[8 ib + 2 l + 1]
// index IQ3XXS_GRID for four values each; the word at 66 + 4 ib holds four sign indices and the scale:
// db = d * (0.5 + (a >> 28)) * 0.5.
static inline float weight_iq3_xxs(device const uchar* row, uint i) {
    device const uchar* b = row + 98 * (i / 256);
    uint v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    uint a = le32_2(b + 66 + 4 * ib);
    float db = d * (0.5f + float(a >> 28)) * 0.5f;
    uint s = KSIGNS_IQ2XS[(a >> (7 * l)) & 127u];
    uint g = (IQ3XXS_GRID[b[2 + 8 * ib + 2 * l + j / 4]] >> (8 * (j % 4))) & 255u;
    return db * float(g) * iq_sign(s, j);
}

// iquants::dequant_iq3_s: blocks of 256 in 110 bytes, `f16 d; u8 qs[64]; u8 qh[8]; u8 signs[32]; u8 scales[4]`.
// Group G = v / 32: 9-bit indices into IQ3S_GRID (the ninth bit from qh[G]), whole sign bytes, and
// db = d * (1 + 2 s) with s the four-bit scale of G.
static inline float weight_iq3_s(device const uchar* row, uint i) {
    device const uchar* b = row + 110 * (i / 256);
    uint v = i % 256, G = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    uint sc = (b[106 + G / 2] >> (4 * (G % 2))) & 15u;
    float db = d * float(1 + 2 * int(sc));
    uint h = b[66 + G];
    uint index = j < 4 ? (uint(b[2 + 8 * G + 2 * l]) | ((h << (8 - 2 * l)) & 256u))
                       : (uint(b[2 + 8 * G + 2 * l + 1]) | ((h << (7 - 2 * l)) & 256u));
    uint g = (IQ3S_GRID[index] >> (8 * (j % 4))) & 255u;
    uint s = b[74 + 4 * G + l];
    return db * float(g) * iq_sign(s, j);
}

// iquants::dequant_iq1_s: blocks of 256 in 50 bytes, `f16 d; u8 qs[32]; u16 qh[8]`. 11-bit indices into
// IQ1S_GRID, whose bytes are signed; y = dl * (grid + delta), dl = d * (2 ((h >> 12) & 7) + 1), delta -0.125 when
// the top bit of h is set, else 0.125.
static inline float weight_iq1_s(device const uchar* row, uint i) {
    device const uchar* b = row + 50 * (i / 256);
    uint v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    float d = half_to_float(le16(b));
    uint h = le16(b + 34 + 2 * ib);
    float dl = d * float(2 * int((h >> 12) & 7u) + 1);
    float delta = (h & 0x8000u) != 0 ? -0.125f : 0.125f;
    uint index = uint(b[2 + 4 * ib + l]) | (((h >> (3 * l)) & 7u) << 8);
    int g = int(as_type<char>(uchar((IQ1S_GRID[index] >> (8 * j)) & 255u)));
    return dl * (float(g) + delta);
}

// iquants::dequant_iq1_m: blocks of 256 in 56 bytes, `u8 qs[32]; u8 qh[16]; u8 scales[8]`. The f16 scale d is
// the top four bits of each of the four u16 scale words; each group has two three-bit scales and each eight values
// their own delta sign (0.125).
static inline float weight_iq1_m(device const uchar* row, uint i) {
    device const uchar* b = row + 56 * (i / 256);
    uint v = i % 256, ib = v / 32, l = (v % 32) / 8, j = v % 8;
    uint s0 = le16(b + 48), s1 = le16(b + 50), s2 = le16(b + 52), s3 = le16(b + 54);
    float d = half_to_float((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
    uint word = le16(b + 48 + 2 * (ib / 2));
    uint shift = 6 * (ib % 2) + (l < 2 ? 0 : 3);
    float dl = d * float(2 * int((word >> shift) & 7u) + 1);
    uint h = b[32 + 2 * ib + l / 2];
    uint index = uint(b[4 * ib + l]) | ((h << ((l % 2) != 0 ? 4 : 8)) & 0x700u);
    float delta = (h & ((l % 2) != 0 ? 0x80u : 0x08u)) != 0 ? -0.125f : 0.125f;
    int g = int(as_type<char>(uchar((IQ1S_GRID[index] >> (8 * j)) & 255u)));
    return dl * (float(g) + delta);
}

// small::dequant_tq1_0: blocks of 256 in 54 bytes, `u8 qs[48]; u8 qh[4]; f16 d`. Base-3 digits: digit n of
// byte q is ((q 3^n mod 256) * 3 >> 8) - 1. Values 0..160: digit v / 32 of qs[v % 32]; 160..240: digit u / 16 of
// qs[32 + u % 16]; 240..256: digit u / 4 of qh[u % 4]. y = trit * d.
static inline int tq_trit(uint byte, uint n) {
    uint pow3 = n == 0 ? 1u : n == 1 ? 3u : n == 2 ? 9u : n == 3 ? 27u : n == 4 ? 81u : 243u;
    uint q = (byte * pow3) & 255u;
    return int((q * 3) >> 8) - 1;
}
static inline int tq1_value(device const uchar* b, uint v) {
    if (v < 160) return tq_trit(b[v % 32], v / 32);
    if (v < 240) return tq_trit(b[32 + (v - 160) % 16], (v - 160) / 16);
    return tq_trit(b[48 + (v - 240) % 4], (v - 240) / 4);
}
static inline float weight_tq1_0(device const uchar* row, uint i) {
    device const uchar* b = row + 54 * (i / 256);
    return float(tq1_value(b, i % 256)) * half_to_float(le16(b + 52));
}

// small::dequant_tq2_0: blocks of 256 in 66 bytes, `u8 qs[64]; f16 d`. Value v: code (qs[32 (v / 128) + v % 32]
// >> 2 ((v % 128) / 32)) & 3; y = (code - 1) * d.
static inline float weight_tq2_0(device const uchar* row, uint i) {
    device const uchar* b = row + 66 * (i / 256);
    uint v = i % 256;
    int code = int((b[32 * (v / 128) + v % 32] >> (2 * ((v % 128) / 32))) & 3u);
    return float(code - 1) * half_to_float(le16(b + 64));
}

#define BS_q4_1 32
#define BS_q5_1 32
#define BS_iq2_xxs 256
#define BS_iq2_xs 256
#define BS_iq2_s 256
#define BS_iq3_xxs 256
#define BS_iq3_s 256
#define BS_iq1_s 256
#define BS_iq1_m 256
#define BS_tq1_0 256
#define BS_tq2_0 256
GROUP_OF_32(q4_1)
GROUP_OF_32(q5_1)
GROUP_OF_256(iq2_xxs)
GROUP_OF_256(iq2_xs)
GROUP_OF_256(iq2_s)
GROUP_OF_256(iq3_xxs)
GROUP_OF_256(iq3_s)
GROUP_OF_256(iq1_s)
GROUP_OF_256(iq1_m)
GROUP_OF_256(tq1_0)
GROUP_OF_256(tq2_0)

// ---- NVFP4, Q2_0 and Q1_0 --------------------------------------------------------------------------------------
//
// As above, each the reference decoder in tensmath's src/quant/small.rs, as tensmath-cuda's linear.cu writes it.

// small::ue4m3_half: 0 for the bytes 0 and 0x7F, else (exponent e = bits 3..6, mantissa m = bits 0..2) m * 2^-9 when e
// is 0 and (1 + m / 8) * 2^(e - 7) otherwise, halved; every step exact in float32: m * 2^-10, or (8 + m) * 2^(e - 11).
static inline float ue4m3_half(uint x) {
    uint e = (x >> 3) & 15u, m = x & 7u;
    if (x == 0u || x == 0x7Fu) return 0.0f;
    return e == 0u ? float(m) * 0.0009765625f : float(8u + m) * as_type<float>((e + 116u) << 23);
}
// small::dequant_nvfp4: blocks of 64 values in 36 bytes, `u8 d[4]; u8 qs[32]`: sub-block s of 16 values has the
// scale ue4m3_half(d[s]); of its eight bytes (4 + 8 s ..) the low nibbles are its values 0..8 and the high nibbles its
// values 8..16. y = KVALUES_FP4[code] * scale.
static inline float weight_nvfp4(device const uchar* row, uint i) {
    device const uchar* b = row + 36 * (i / 64);
    uint l = i % 64, s = l / 16, j = l % 16;
    uint byte = b[4 + 8 * s + (j & 7u)];
    uint code = j < 8 ? (byte & 15u) : (byte >> 4);
    return float(fp4_value(code)) * ue4m3_half(b[s]);
}
// small::dequant_q2_0: blocks of 64 values in 18 bytes, `f16 d; u8 qs[16]`, four 2-bit codes a byte, the least
// significant first; y = (code - 1) * d.
static inline float weight_q2_0(device const uchar* row, uint i) {
    device const uchar* b = row + 18 * (i / 64);
    uint j = i % 64;
    int code = int((b[2 + j / 4] >> (2 * (j % 4))) & 3u);
    return float(code - 1) * half_to_float(le16(b));
}
// small::dequant_q1_0: blocks of 128 values in 18 bytes, `f16 d; u8 qs[16]`; value j is d where bit j % 8 of byte j / 8
// is set and -d where it is clear.
static inline float weight_q1_0(device const uchar* row, uint i) {
    device const uchar* b = row + 18 * (i / 128);
    uint j = i % 128;
    float d = half_to_float(le16(b));
    return ((b[2 + j / 8] >> (j % 8)) & 1u) != 0 ? d : -d;
}
#define BS_nvfp4 64
#define BS_q2_0 64
#define BS_q1_0 128
#define GROUP_OF_N(FORMAT)                                                                                        \
    static inline void group_##FORMAT(device const uchar* row, uint blk, uint lane, thread float* v) {          \
        for (uint g = 0; g < BS_##FORMAT / 32; g++) v[g] = weight_##FORMAT(row, BS_##FORMAT * blk + lane + 32 * g); \
    }
GROUP_OF_N(nvfp4)
GROUP_OF_N(q2_0)
GROUP_OF_N(q1_0)


static inline void group_f32(device const uchar* row, uint blk, uint lane, thread float* v) {
    v[0] = weight_f32(row, 32 * blk + lane);
}
static inline void group_f16(device const uchar* row, uint blk, uint lane, thread float* v) {
    v[0] = weight_f16(row, 32 * blk + lane);
}
static inline void group_bf16(device const uchar* row, uint blk, uint lane, thread float* v) {
    v[0] = weight_bf16(row, 32 * blk + lane);
}
static inline void group_q4_0(device const uchar* row, uint blk, uint lane, thread float* v) {
    v[0] = weight_q4_0(row, 32 * blk + lane);
}
static inline void group_q5_0(device const uchar* row, uint blk, uint lane, thread float* v) {
    v[0] = weight_q5_0(row, 32 * blk + lane);
}
static inline void group_q8_0(device const uchar* row, uint blk, uint lane, thread float* v) {
    v[0] = weight_q8_0(row, 32 * blk + lane);
}

// Q4_K: value 32 g + lane of the block is in sub-block g, nibble (g & 1) of code byte 16 + 32 (g / 2) + lane.
static inline void group_q4_k(device const uchar* row, uint blk, uint lane, thread float* v) {
    device const uchar* b = row + 144 * blk;
    float d = half_to_float(le16(b)), dmin = half_to_float(le16(b + 2));
    // Sub-block (lane & 7)'s d * scale and dmin * minimum, worked out by that lane (and its copies 8, 16 and 24
    // lanes on) and handed to every lane by a shuffle: the same products, computed once instead of in every lane.
    uint my_scale, my_minimum;
    scale_min_k4(lane & 7u, b + 4, my_scale, my_minimum);
    float my_dl = d * float(my_scale), my_ml = dmin * float(my_minimum);
    for (uint g = 0; g < 8; g++) {
        float dl = simd_shuffle(my_dl, ushort(g)), ml = simd_shuffle(my_ml, ushort(g));
        uint byte = b[16 + 32 * (g / 2) + lane];
        uint code = (g & 1u) ? (byte >> 4) : (byte & 15u);
        v[g] = dl * float(code) - ml;
    }
}

// Q5_K: as Q4_K, the fifth bit of value 32 g + lane being bit g of qh byte lane.
static inline void group_q5_k(device const uchar* row, uint blk, uint lane, thread float* v) {
    device const uchar* b = row + 176 * blk;
    float d = half_to_float(le16(b)), dmin = half_to_float(le16(b + 2));
    uint qh = b[16 + lane];
    // As in group_q4_k: each sub-block's scale products worked out once and shuffled to every lane.
    uint my_scale, my_minimum;
    scale_min_k4(lane & 7u, b + 4, my_scale, my_minimum);
    float my_dl = d * float(my_scale), my_ml = dmin * float(my_minimum);
    for (uint g = 0; g < 8; g++) {
        float dl = simd_shuffle(my_dl, ushort(g)), ml = simd_shuffle(my_ml, ushort(g));
        uint byte = b[48 + 32 * (g / 2) + lane];
        uint low = (g & 1u) ? (byte >> 4) : (byte & 15u);
        uint code = low + (((qh >> g) & 1u) << 4);
        v[g] = dl * float(code) - ml;
    }
}

// Q6_K: value 32 g + lane is in half g / 4, group g % 4 of that half, at position lane.
static inline void group_q6_k(device const uchar* row, uint blk, uint lane, thread float* v) {
    device const uchar* b = row + 210 * blk;
    float d = half_to_float(le16(b + 208));
    for (uint g = 0; g < 8; g++) {
        uint h = g / 4, q = g % 4;
        uint byte = b[64 * h + ((q & 1u) ? 32 : 0) + lane];
        uint low = q < 2 ? (byte & 15u) : (byte >> 4);
        uint high = (b[128 + 32 * h + lane] >> (2 * q)) & 3u;
        int code = int(low | (high << 4)) - 32;
        float scale = float(as_type<char>(b[192 + 8 * h + 2 * q + lane / 16]));
        v[g] = d * scale * float(code);
    }
}

// ---- the products ---------------------------------------------------------------------------------------

// What every product kernel is told: rows `first .. first + rows` of a matrix whose rows are `row_bytes` bytes of
// `cols` values, times the `n` activation rows of x (each `cols` floats). y holds a weight row's `n` values
// together, row after row, as tensmath's `products` lays them out.
struct Shape {
    uint cols;
    uint row_bytes;
    uint first;
    uint rows;
    uint n;
};

// Where a product kernel's body writes the product of weight row r (of its rows) and token t: y[r * row_step + t *
// token_step], as v * scale + 0 with `affine` (finish's step for a mixture's experts, a scale an expert). A dense
// product writes a weight row's tokens together (`by_rows`).
struct Out {
    ulong row_step;
    ulong token_step;
    float scale;
    uint affine;
};

static inline Out by_rows(uint n) { return Out{n, 1, 1.0f, 0}; }

// A format as the kernel template takes it: its block's values (BS), and its decoders.
#define FORMAT_TYPE(FORMAT)                                                                                       \
    struct Format_##FORMAT {                                                                                    \
        enum { BS = BS_##FORMAT };                                                                              \
        static inline void group(device const uchar* row, uint blk, uint lane, thread float* v) {               \
            group_##FORMAT(row, blk, lane, v);                                                                  \
        }                                                                                                       \
        static inline float weight(device const uchar* row, uint i) { return weight_##FORMAT(row, i); }         \
    };
FORMAT_TYPE(f32)
FORMAT_TYPE(f16)
FORMAT_TYPE(bf16)
FORMAT_TYPE(q4_0)
FORMAT_TYPE(q5_0)
FORMAT_TYPE(q8_0)
FORMAT_TYPE(q4_k)
FORMAT_TYPE(q5_k)
FORMAT_TYPE(q6_k)
FORMAT_TYPE(q2_k)
FORMAT_TYPE(q3_k)
FORMAT_TYPE(iq4_xs)
FORMAT_TYPE(iq4_nl)
FORMAT_TYPE(mxfp4)
FORMAT_TYPE(q4_1)
FORMAT_TYPE(q5_1)
FORMAT_TYPE(iq2_xxs)
FORMAT_TYPE(iq2_xs)
FORMAT_TYPE(iq2_s)
FORMAT_TYPE(iq3_xxs)
FORMAT_TYPE(iq3_s)
FORMAT_TYPE(iq1_s)
FORMAT_TYPE(iq1_m)
FORMAT_TYPE(tq1_0)
FORMAT_TYPE(tq2_0)
FORMAT_TYPE(nvfp4)
FORMAT_TYPE(q2_0)
FORMAT_TYPE(q1_0)

// The products of R weight rows with up to T tokens by one SIMD group, SIMD groups side by side in a threadgroup.
//
// Each step takes one block of the rows: a lane loads its values of the block of each token (BS / 32 of them, the
// positions k, k + 32, ... it owns) once, then decodes its values of the block of each of the R rows in turn and adds
// the products into that row's sums. An activation is loaded once for R rows: what bounded the first kernels (one
// row a SIMD group) was a load of x for every weight value. Lane k adds positions k, k + 32, k + 64, ... of each row,
// in order, as tensmath's 32 lanes; a float row's last cols % 32 values are the tail lane 0 adds after the reduction
// (block formats have none: a row is whole blocks). The loops over tokens have a fixed length T (a token past
// `count` is skipped), so that the sums stay in registers.
template <typename F, uint R, uint T>
static inline void products_body(device const uchar* w, device const float* x, device float* y, Shape s, Out o,
                                 uint r0, uint lane) {
    if (r0 >= s.rows) return;
    uint nrows = min(R, s.rows - r0);
    uint blocks = s.cols / F::BS;
    uint whole = blocks * F::BS;
    for (uint t0 = 0; t0 < s.n; t0 += T) {
        uint count = min(T, s.n - t0);
        device const float* xt = x + ulong(t0) * s.cols;
        float acc[R][T];
        for (uint j = 0; j < R; j++)
            for (uint t = 0; t < T; t++) acc[j][t] = 0.0f;
        for (uint blk = 0; blk < blocks; blk++) {
            float xs[F::BS / 32][T];
            for (uint k = 0; k < F::BS / 32; k++)
                for (uint t = 0; t < T; t++)
                    xs[k][t] = t < count ? xt[ulong(t) * s.cols + blk * F::BS + 32 * k + lane] : 0.0f;
            for (uint j = 0; j < R; j++) {
                if (j < nrows) {
                    float v[F::BS / 32];
                    F::group(w + ulong(s.first + r0 + j) * s.row_bytes, blk, lane, v);
                    for (uint k = 0; k < F::BS / 32; k++)
                        for (uint t = 0; t < T; t++)
                            if (t < count) acc[j][t] = fma(xs[k][t], v[k], acc[j][t]);
                }
            }
        }
        for (uint j = 0; j < R; j++) {
            if (j < nrows) {
                device const uchar* row = w + ulong(s.first + r0 + j) * s.row_bytes;
                for (uint t = 0; t < T; t++) {
                    if (t < count) {
                        float sum = reduce_lanes(acc[j][t]);
                        if (lane == 0) {
                            for (uint i = whole; i < s.cols; i++)
                                sum = fma(xt[ulong(t) * s.cols + i], F::weight(row, i), sum);
                            y[ulong(r0 + j) * o.row_step + ulong(t0 + t) * o.token_step] =
                                o.affine != 0 ? sum * o.scale + 0.0f : sum;
                        }
                    }
                }
            }
        }
    }
}

// ---- the exact products of a prompt: each weight chunk decoded once for 32 tokens -------------------------------
//
// products_body decodes a row's values again for every T tokens, so a prompt's exact products of the K and IQ formats
// were decode-bound (about 360 GFLOP/s on an M6). staged_<format>: a threadgroup of STAGE_SIMDS SIMD groups takes
// STAGE_ROWS rows by STAGE_SIMDS * STAGE_TOKENS tokens. For each chunk of STAGE_CHUNK positions, SIMD group j decodes
// row j's values into threadgroup memory (F::group, the same decoders); then each SIMD group adds, for its tokens, the
// products of every row: lane k positions k, k + 32, ... in order, chunk after chunk, fma(x, w, sum) as products_body
// does. The 32 sums a lane holds (8 rows by 4 tokens) are added across the lanes together (lanes_reduce32): each in
// reduce_lanes's pairs and order. The same bits as products_body; rows of whole blocks only (no float tail).
#define STAGE_ROWS 8
#define STAGE_TOKENS 4
#define STAGE_SIMDS 8
#define STAGE_CHUNK 256

// The sum a lane holds after lanes_reduce32: sum (lane & 8) * 2 + (lane & 16) / 2 + lane % 8 of the 32.
static inline uint lanes_reduced_index(uint lane) { return ((lane & 8u) << 1) | ((lane & 16u) >> 1) | (lane & 7u); }

template <uint HALF>
static inline void lanes_reduce_step(thread float* v, uint lane, ushort offset) {
    bool upper = (lane & offset) != 0;
    for (uint i = 0; i < HALF; i++) {
        float give = upper ? v[i] : v[i + HALF];
        float keep = upper ? v[i + HALF] : v[i];
        v[i] = keep + simd_shuffle_xor(give, offset);
    }
}

// reduce_lanes of 32 sums at once: at each of its steps (lane offsets 8, 16, 4, 2, 1) a lane keeps half of its sums
// and hands the other half to its partner, which adds the two (an addition is the same either way round). Lane l
// returns sum lanes_reduced_index(l), with reduce_lanes's bits.
static inline float lanes_reduce32(thread float* v, uint lane) {
    lanes_reduce_step<16>(v, lane, 8);
    lanes_reduce_step<8>(v, lane, 16);
    lanes_reduce_step<4>(v, lane, 4);
    lanes_reduce_step<2>(v, lane, 2);
    lanes_reduce_step<1>(v, lane, 1);
    return v[0];
}

template <typename F>
static inline void staged_body(device const uchar* w, device const float* x, device float* y, Shape s, Out o,
                               uint r0, uint tg0, uint simd, uint lane, threadgroup float* tw) {
    uint nrows = r0 < s.rows ? min(uint(STAGE_ROWS), s.rows - r0) : 0u;
    uint t0 = tg0 + simd * STAGE_TOKENS;
    uint count = t0 < s.n ? min(uint(STAGE_TOKENS), s.n - t0) : 0u;
    float acc[STAGE_ROWS * STAGE_TOKENS];
    for (uint i = 0; i < STAGE_ROWS * STAGE_TOKENS; i++) acc[i] = 0.0f;
    for (uint c0 = 0; c0 < s.cols; c0 += STAGE_CHUNK) {
        uint span = min(uint(STAGE_CHUNK), s.cols - c0);
        if (simd < STAGE_ROWS) {
            device const uchar* row = w + ulong(s.first + r0 + min(simd, max(nrows, 1u) - 1)) * s.row_bytes;
            for (uint blk = c0 / F::BS; blk < (c0 + span) / F::BS; blk++) {
                float v[F::BS / 32];
                F::group(row, blk, lane, v);
                for (uint k = 0; k < F::BS / 32; k++) tw[simd * STAGE_CHUNK + blk * F::BS - c0 + 32 * k + lane] = v[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint p = lane; p < span; p += 32) {
            float xv[STAGE_TOKENS];
            for (uint t = 0; t < STAGE_TOKENS; t++) xv[t] = t < count ? x[ulong(t0 + t) * s.cols + c0 + p] : 0.0f;
            for (uint j = 0; j < STAGE_ROWS; j++) {
                float wv = tw[j * STAGE_CHUNK + p];
                for (uint t = 0; t < STAGE_TOKENS; t++)
                    acc[j * STAGE_TOKENS + t] = fma(xv[t], wv, acc[j * STAGE_TOKENS + t]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint oi = lanes_reduced_index(lane);
    float sum = lanes_reduce32(acc, lane);
    uint j = oi / STAGE_TOKENS, t = oi % STAGE_TOKENS;
    if (j < nrows && t < count)
        y[ulong(r0 + j) * o.row_step + ulong(t0 + t) * o.token_step] = o.affine != 0 ? sum * o.scale + 0.0f : sum;
}

#define STAGED_KERNEL(FORMAT)                                                                                     \
    kernel void staged_##FORMAT(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],       \
                                device float* y [[buffer(2)]], constant Shape& s [[buffer(3)]],                 \
                                uint2 group [[threadgroup_position_in_grid]],                                  \
                                uint simd [[simdgroup_index_in_threadgroup]],                                  \
                                uint lane [[thread_index_in_simdgroup]]) {                                     \
        threadgroup float tw[STAGE_ROWS * STAGE_CHUNK];                                                         \
        staged_body<Format_##FORMAT>(w, x, y, s, by_rows(s.n), group.x * STAGE_ROWS,                            \
                                     group.y * STAGE_SIMDS * STAGE_TOKENS, simd, lane, tw);                     \
    }

// A mixture's experts in one launch, staged (products_moe_<format>'s arguments): threadgroup (i, j, z) the rows 8 i .. of
// run z's expert by its tokens 32 j .., written to y[(first + t) step + r], v * scale + 0 with the affine step.
#define STAGED_MOE_KERNEL(FORMAT)                                                                                 \
    kernel void staged_moe_##FORMAT(device const uchar* w [[buffer(0)]], device const uint* runs [[buffer(1)]], \
                                    device const float* x [[buffer(2)]], device float* y [[buffer(3)]],         \
                                    device const float* scales [[buffer(4)]],                                   \
                                    constant MoeShape& m [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]], \
                                    uint simd [[simdgroup_index_in_threadgroup]],                               \
                                    uint lane [[thread_index_in_simdgroup]]) {                                  \
        uint e = runs[3 * group.z], first = runs[3 * group.z + 1], count = runs[3 * group.z + 2];                 \
        uint tg0 = group.y * STAGE_SIMDS * STAGE_TOKENS;                                                        \
        if (tg0 >= count) return;                                                                               \
        threadgroup float tw[STAGE_ROWS * STAGE_CHUNK];                                                         \
        Shape s = {m.cols, m.row_bytes, e * m.expert_rows + m.row_offset, m.rows, count};                       \
        Out o = {1, m.step, m.has_scales != 0 ? scales[e] : 1.0f, m.affine};                                    \
        staged_body<Format_##FORMAT>(w, x + ulong(first) * m.cols, y + ulong(first) * m.step, s, o,              \
                                     group.x * STAGE_ROWS, tg0, simd, lane, tw);                                \
    }

// The kernels: one_<format> for one token (ONE_ROWS rows a SIMD group), few_<format> for one token of a matrix with
// few rows (FEW_ROWS rows a SIMD group, so that there are threadgroups enough to keep the GPU busy: a 1024-row K
// projection gave 16 threadgroups of one_ and ran at 64 GB/s), products_<format> for more tokens (PRODUCTS_ROWS rows
// and up to PRODUCTS_TOKENS tokens at a time). src/lib.rs launches them with the same numbers.
#define ONE_ROWS 2
#define FEW_ROWS 2
#define PRODUCTS_ROWS 4
#define PRODUCTS_TOKENS 4
// Tokens a threadgroup of products_<format> takes (src/lib.rs's PRODUCTS_CHUNK).
#define PRODUCTS_CHUNK 32

#define KERNELS(FORMAT)                                                                                           \
    kernel void one_##FORMAT(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],        \
                             device float* y [[buffer(2)]], constant Shape& s [[buffer(3)]],                   \
                             uint group [[threadgroup_position_in_grid]],                                      \
                             uint simd [[simdgroup_index_in_threadgroup]],                                     \
                             uint simds [[simdgroups_per_threadgroup]],                                        \
                             uint lane [[thread_index_in_simdgroup]]) {                                        \
        products_body<Format_##FORMAT, ONE_ROWS, 1>(w, x, y, s, by_rows(s.n), (group * simds + simd) * ONE_ROWS, lane);        \
    }                                                                                                           \
    kernel void few_##FORMAT(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],        \
                             device float* y [[buffer(2)]], constant Shape& s [[buffer(3)]],                   \
                             uint group [[threadgroup_position_in_grid]],                                      \
                             uint simd [[simdgroup_index_in_threadgroup]],                                     \
                             uint simds [[simdgroups_per_threadgroup]],                                        \
                             uint lane [[thread_index_in_simdgroup]]) {                                        \
        products_body<Format_##FORMAT, FEW_ROWS, 1>(w, x, y, s, by_rows(s.n), (group * simds + simd) * FEW_ROWS, lane);        \
    }                                                                                                           \
    kernel void products_##FORMAT(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],   \
                                  device float* y [[buffer(2)]], constant Shape& s [[buffer(3)]],              \
                                  uint2 group [[threadgroup_position_in_grid]],                                \
                                  uint simd [[simdgroup_index_in_threadgroup]],                                \
                                  uint simds [[simdgroups_per_threadgroup]],                                   \
                                  uint lane [[thread_index_in_simdgroup]]) {                                   \
        /* Threadgroup row y takes tokens PRODUCTS_CHUNK y .. + PRODUCTS_CHUNK: a matrix of few rows (a router) */ \
        /* still fills the GPU. Each (row, token) sum is its own, in the same order: the same bits.            */ \
        uint t0 = group.y * PRODUCTS_CHUNK;                                                                     \
        if (t0 >= s.n) return;                                                                                  \
        Shape c = {s.cols, s.row_bytes, s.first, s.rows, min(uint(PRODUCTS_CHUNK), s.n - t0)};                   \
        products_body<Format_##FORMAT, PRODUCTS_ROWS, PRODUCTS_TOKENS>(w, x + ulong(t0) * s.cols, y + t0, c,    \
                                                                       Out{s.n, 1, 1.0f, 0},                   \
                                                                       (group.x * simds + simd) * PRODUCTS_ROWS, \
                                                                       lane);                                  \
    }

// A mixture's experts (Metal's names for tensmath-cuda's linear_one_moe_ and linear_tiled_moe_), the same bodies:
// one_moe_<format>, a token's slots: slot y = group.y takes expert ids[y]'s rows (e * expert_rows + row_offset ..)
// with input row x + y * x_step, into y + y * rows; products_moe_<format>, a prompt's runs: run z = group.z (expert e,
// first, m: three uints) takes rows first .. first + m of x into y[(first + t) * ld + r]. Each value v as v * scale +
// 0 with `affine`, the scale scales[e] (1 without has_scales).
struct MoeShape {
    uint cols;
    uint row_bytes;
    uint expert_rows;
    uint row_offset;
    uint rows;
    uint step;        // one_moe_: x's step a slot; products_moe_: ld
    uint has_scales;
    uint affine;
};

#define MOE_KERNELS(FORMAT)                                                                                       \
    kernel void one_moe_##FORMAT(device const uchar* w [[buffer(0)]], device const uint* ids [[buffer(1)]],   \
                                 device const float* x [[buffer(2)]], device float* y [[buffer(3)]],          \
                                 device const float* scales [[buffer(4)]], constant MoeShape& m [[buffer(5)]],\
                                 uint2 group [[threadgroup_position_in_grid]],                                \
                                 uint simd [[simdgroup_index_in_threadgroup]],                                \
                                 uint simds [[simdgroups_per_threadgroup]],                                   \
                                 uint lane [[thread_index_in_simdgroup]]) {                                   \
        uint slot = group.y, e = ids[slot];                                                                   \
        Shape s = {m.cols, m.row_bytes, e * m.expert_rows + m.row_offset, m.rows, 1};                         \
        Out o = {1, 1, m.has_scales != 0 ? scales[e] : 1.0f, m.affine};                                       \
        products_body<Format_##FORMAT, ONE_ROWS, 1>(w, x + ulong(slot) * m.step, y + ulong(slot) * m.rows, s, o, \
                                                    (group.x * simds + simd) * ONE_ROWS, lane);                \
    }                                                                                                           \
    kernel void products_moe_##FORMAT(device const uchar* w [[buffer(0)]], device const uint* runs [[buffer(1)]], \
                                      device const float* x [[buffer(2)]], device float* y [[buffer(3)]],     \
                                      device const float* scales [[buffer(4)]],                               \
                                      constant MoeShape& m [[buffer(5)]], uint3 group [[threadgroup_position_in_grid]], \
                                      uint simd [[simdgroup_index_in_threadgroup]],                           \
                                      uint simds [[simdgroups_per_threadgroup]],                              \
                                      uint lane [[thread_index_in_simdgroup]]) {                              \
        uint e = runs[3 * group.z], first = runs[3 * group.z + 1], count = runs[3 * group.z + 2];             \
        Shape s = {m.cols, m.row_bytes, e * m.expert_rows + m.row_offset, m.rows, count};                     \
        Out o = {1, m.step, m.has_scales != 0 ? scales[e] : 1.0f, m.affine};                                  \
        products_body<Format_##FORMAT, PRODUCTS_ROWS, PRODUCTS_TOKENS>(w, x + ulong(first) * m.cols,          \
                                                                       y + ulong(first) * m.step, s, o,       \
                                                                       (group.x * simds + simd) * PRODUCTS_ROWS, lane); \
    }

KERNELS(f32)
KERNELS(f16)
KERNELS(bf16)
KERNELS(q4_0)
KERNELS(q5_0)
KERNELS(q8_0)
KERNELS(q4_k)
KERNELS(q5_k)
KERNELS(q6_k)
KERNELS(q2_k)
KERNELS(q3_k)
KERNELS(iq4_xs)
KERNELS(iq4_nl)
KERNELS(mxfp4)
KERNELS(q4_1)
KERNELS(q5_1)
KERNELS(iq2_xxs)
KERNELS(iq2_xs)
KERNELS(iq2_s)
KERNELS(iq3_xxs)
KERNELS(iq3_s)
KERNELS(iq1_s)
KERNELS(iq1_m)
KERNELS(tq1_0)
KERNELS(tq2_0)
KERNELS(nvfp4)
KERNELS(q2_0)
KERNELS(q1_0)
STAGED_KERNEL(f32)
STAGED_KERNEL(f16)
STAGED_KERNEL(bf16)
STAGED_KERNEL(q4_0)
STAGED_KERNEL(q5_0)
STAGED_KERNEL(q8_0)
STAGED_KERNEL(q4_k)
STAGED_KERNEL(q5_k)
STAGED_KERNEL(q6_k)
STAGED_KERNEL(q2_k)
STAGED_KERNEL(q3_k)
STAGED_KERNEL(iq4_xs)
STAGED_KERNEL(iq4_nl)
STAGED_KERNEL(mxfp4)
STAGED_KERNEL(q4_1)
STAGED_KERNEL(q5_1)
STAGED_KERNEL(iq2_xxs)
STAGED_KERNEL(iq2_xs)
STAGED_KERNEL(iq2_s)
STAGED_KERNEL(iq3_xxs)
STAGED_KERNEL(iq3_s)
STAGED_KERNEL(iq1_s)
STAGED_KERNEL(iq1_m)
STAGED_KERNEL(tq1_0)
STAGED_KERNEL(tq2_0)
STAGED_KERNEL(nvfp4)
STAGED_KERNEL(q2_0)
STAGED_KERNEL(q1_0)
STAGED_MOE_KERNEL(f32)
STAGED_MOE_KERNEL(f16)
STAGED_MOE_KERNEL(bf16)
STAGED_MOE_KERNEL(q4_0)
STAGED_MOE_KERNEL(q5_0)
STAGED_MOE_KERNEL(q8_0)
STAGED_MOE_KERNEL(q4_k)
STAGED_MOE_KERNEL(q5_k)
STAGED_MOE_KERNEL(q6_k)
STAGED_MOE_KERNEL(q2_k)
STAGED_MOE_KERNEL(q3_k)
STAGED_MOE_KERNEL(iq4_xs)
STAGED_MOE_KERNEL(iq4_nl)
STAGED_MOE_KERNEL(mxfp4)
STAGED_MOE_KERNEL(q4_1)
STAGED_MOE_KERNEL(q5_1)
STAGED_MOE_KERNEL(iq2_xxs)
STAGED_MOE_KERNEL(iq2_xs)
STAGED_MOE_KERNEL(iq2_s)
STAGED_MOE_KERNEL(iq3_xxs)
STAGED_MOE_KERNEL(iq3_s)
STAGED_MOE_KERNEL(iq1_s)
STAGED_MOE_KERNEL(iq1_m)
STAGED_MOE_KERNEL(tq1_0)
STAGED_MOE_KERNEL(tq2_0)
STAGED_MOE_KERNEL(nvfp4)
STAGED_MOE_KERNEL(q2_0)
STAGED_MOE_KERNEL(q1_0)

MOE_KERNELS(f32)
MOE_KERNELS(f16)
MOE_KERNELS(bf16)
MOE_KERNELS(q4_0)
MOE_KERNELS(q5_0)
MOE_KERNELS(q8_0)
MOE_KERNELS(q4_k)
MOE_KERNELS(q5_k)
MOE_KERNELS(q6_k)
MOE_KERNELS(q2_k)
MOE_KERNELS(q3_k)
MOE_KERNELS(iq4_xs)
MOE_KERNELS(iq4_nl)
MOE_KERNELS(mxfp4)
MOE_KERNELS(q4_1)
MOE_KERNELS(q5_1)
MOE_KERNELS(iq2_xxs)
MOE_KERNELS(iq2_xs)
MOE_KERNELS(iq2_s)
MOE_KERNELS(iq3_xxs)
MOE_KERNELS(iq3_s)
MOE_KERNELS(iq1_s)
MOE_KERNELS(iq1_m)
MOE_KERNELS(tq1_0)
MOE_KERNELS(tq2_0)
MOE_KERNELS(nvfp4)
MOE_KERNELS(q2_0)
MOE_KERNELS(q1_0)
