//! A prototype of attention for one token on the GPU, as a library built on this one would write it: its own kernel
//! (compiled with `Gpu::compile` after the shared definitions) launched with `Commands::dispatch`. It is here to prove
//! that seam with a real model step and to measure the step; the kernel belongs to tenslib, and moves there with the
//! device-neutral pass (tenslib-maintainer metal-plan.md, phase 3).
//!
//! The CPU's attention for a token and a head (tenslib's, which these tests write out with tensmath's functions):
//!
//! ```text
//!   s_j = kq_scale * dot(q, k_j)          k_j the cached key j (half precision, widened), dot tensmath's defined one
//!   s   = softmax(s)                      tensmath's: max, s - max, its exp, its defined sum, the divisions
//!   o   = weighted_sum(s_j, v_j)          tensmath's: for each column, 32 running sums by cache index j mod 32
//! ```

use half::f16;
use tensmath_metal::{Error, Gpu};

/// The kernels, three steps in one batch (the batch runs them in order): the scores (a threadgroup a head and run of
/// 64 keys, a SIMD group eight keys, its lanes the definition's 32 lanes over the head's values), the softmax (a SIMD
/// group a head: the defined sum over the run's positions), then the weighted sum (a SIMD group a head and four
/// columns, lane k the terms of the keys k mod 32 in order). One threadgroup a head for all three ran 512 keys in
/// 202 us a layer and 4,096 in 1.6 ms on an M6: 32 threadgroups could not fill the GPU.
const SOURCE: &str = r#"
struct AttentionShape {
    uint d;
    uint n_head;
    uint n_head_kv;
    uint lo;
    uint hi;
    uint stride;   // the cache's values a key (n_head_kv * d)
    float kq_scale;
};

#define KEYS_PER_SIMD 8

// grid: (runs of 64 keys, n_head); 8 SIMD groups of 8 keys.
kernel void attention_scores(device const float* q [[buffer(0)]], device const half* kc [[buffer(1)]],
                             device float* scores [[buffer(2)]], constant AttentionShape& s [[buffer(3)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint simd [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint h = tg.y, len = s.hi - s.lo;
    uint kv_head = h / (s.n_head / s.n_head_kv);
    device const float* qh = q + ulong(h) * s.d;
    uint whole_d = s.d - s.d % 32;
    uint p0 = tg.x * 64 + simd * KEYS_PER_SIMD;
    if (s.d == 128) {
        // A head of 128 (the common size): the lane's four values of q in registers, the eight keys' values loaded
        // before any is used, then each key's sum in the definition's order.
        float qv[4];
        for (uint m = 0; m < 4; m++) qv[m] = qh[lane + 32 * m];
        float kv[KEYS_PER_SIMD][4];
        for (uint k = 0; k < KEYS_PER_SIMD; k++) {
            uint p = min(p0 + k, len - 1);
            device const half* key = kc + ulong(s.lo + p) * s.stride + ulong(kv_head) * s.d;
            for (uint m = 0; m < 4; m++) kv[k][m] = float(key[lane + 32 * m]);
        }
        for (uint k = 0; k < KEYS_PER_SIMD; k++) {
            float acc = 0.0f;
            for (uint m = 0; m < 4; m++) acc = fma(qv[m], kv[k][m], acc);
            float dot = reduce_lanes(acc);
            if (lane == 0 && p0 + k < len) scores[ulong(h) * len + p0 + k] = s.kq_scale * dot;
        }
        return;
    }
    for (uint k = 0; k < KEYS_PER_SIMD; k++) {
        uint p = p0 + k;
        if (p >= len) break;
        device const half* key = kc + ulong(s.lo + p) * s.stride + ulong(kv_head) * s.d;
        float acc = 0.0f;
        for (uint i = lane; i < whole_d; i += 32) acc = fma(qh[i], float(key[i]), acc);
        float dot = reduce_lanes(acc);
        if (lane == 0) {
            for (uint i = whole_d; i < s.d; i++) dot = fma(qh[i], float(key[i]), dot);
            scores[ulong(h) * len + p] = s.kq_scale * dot;
        }
    }
}

// grid: n_head threadgroups of 8 SIMD groups. The maximum (any order) and the exps by every thread; the defined sum
// by the first SIMD group alone (lane k the positions k mod 32, in order, eight loaded ahead); the divisions by all.
kernel void attention_softmax(device float* scores [[buffer(0)]], constant AttentionShape& s [[buffer(1)]],
                              uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                              uint threads [[threads_per_threadgroup]], uint simd [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float shared[8];
    threadgroup float total_shared;
    uint len = s.hi - s.lo;
    device float* sc = scores + ulong(h) * len;
    float m = -INFINITY;
    for (uint p = tid; p < len; p += threads) m = fmax(m, sc[p]);
    m = simd_max(m);
    if (lane == 0) shared[simd] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    m = -INFINITY;
    for (uint k = 0; k < threads / 32; k++) m = fmax(m, shared[k]);
    for (uint p = tid; p < len; p += threads) sc[p] = def_exp(sc[p] - m);
    threadgroup_barrier(mem_flags::mem_device);
    if (simd == 0) {
        uint whole = len - len % 32;
        float acc = 0.0f;
        uint p = lane;
        for (; p + 32 * 7 < whole; p += 32 * 8) {
            float e[8];
            for (uint k = 0; k < 8; k++) e[k] = sc[p + 32 * k];
            for (uint k = 0; k < 8; k++) acc = acc + e[k];
        }
        for (; p < whole; p += 32) acc = acc + sc[p];
        float total = reduce_lanes(acc);
        if (lane == 0) {
            for (uint q = whole; q < len; q++) total = total + sc[q];
            total_shared = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = total_shared;
    for (uint p = tid; p < len; p += threads) sc[p] = precise::divide(sc[p], total);
}

// grid: (d / 8 column groups, n_head_kv) threadgroups of one SIMD group, which takes the query heads that share KV
// head g (at most 8 at a time) and eight columns: each value row's 16 bytes are read once for all of them (one query
// head a SIMD group read every row once a head, four times for Llama 3's groups of 4, and was the slowest step:
// 863 us over 4,096 keys). Lane k adds the terms of the keys k mod 32 in order, for every (head, column).
kernel void attention_weigh(device const float* scores [[buffer(0)]], device const half* vc [[buffer(1)]],
                            device float* out [[buffer(2)]], constant AttentionShape& s [[buffer(3)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint g = tg.y, i0 = 8 * tg.x, len = s.hi - s.lo;
    if (i0 >= s.d) return;
    uint group = s.n_head / s.n_head_kv;
    uint first = s.lo + (lane + 32 - s.lo % 32) % 32;
    for (uint hh0 = 0; hh0 < group; hh0 += 8) {
        uint heads = min(8u, group - hh0);
        float acc[8][8];
        for (uint a = 0; a < 8; a++)
            for (uint c = 0; c < 8; c++) acc[a][c] = 0.0f;
        for (uint j = first; j < s.hi; j += 32) {
            device const half* row = vc + ulong(j) * s.stride + ulong(g) * s.d + i0;
            float v[8];
            for (uint c = 0; c < 8; c++) v[c] = i0 + c < s.d ? float(row[c]) : 0.0f;
            for (uint a = 0; a < 8; a++) {
                if (a >= heads) break;
                float w = scores[ulong(g * group + hh0 + a) * len + (j - s.lo)];
                for (uint c = 0; c < 8; c++) acc[a][c] = fma(w, v[c], acc[a][c]);
            }
        }
        for (uint a = 0; a < 8; a++) {
            if (a >= heads) break;
            for (uint c = 0; c < 8; c++) {
                float o = reduce_lanes(acc[a][c]);
                if (lane == 0 && i0 + c < s.d) out[ulong(g * group + hh0 + a) * s.d + i0 + c] = o;
            }
        }
    }
}
"#;

/// The CPU's attention of one token: tenslib's steps, with tensmath's dot, softmax and weighted sum of halves.
#[allow(clippy::too_many_arguments)]
fn cpu(
    q: &[f32],
    kc: &[f16],
    vc: &[f16],
    lo: usize,
    hi: usize,
    n_head: usize,
    n_head_kv: usize,
    d: usize,
    scale: f32,
) -> Vec<f32> {
    let stride = n_head_kv * d;
    let mut out = vec![0.0f32; n_head * d];
    for h in 0..n_head {
        let kv = h / (n_head / n_head_kv);
        let qh = &q[h * d..(h + 1) * d];
        let mut scores: Vec<f32> = (lo..hi)
            .map(|j| {
                let k: Vec<f32> =
                    kc[j * stride + kv * d..j * stride + (kv + 1) * d].iter().map(|v| v.to_f32()).collect();
                scale * tensmath::dot::dot(qh, &k)
            })
            .collect();
        tensmath::ops::softmax(&mut scores);
        let terms = (lo..hi).zip(&scores).map(|(j, &w)| (j, w, &vc[j * stride + kv * d..j * stride + (kv + 1) * d]));
        tensmath::dot::weighted_sum_halves(&mut out[h * d..(h + 1) * d], terms, &mut Vec::new());
    }
    out
}

/// Values near 1 of both signs, the same on every run.
fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

struct Prototype(tensmath_metal::Library);

/// Runs the kernel on one token's q against keys lo..hi of the cache; returns the output and the GPU's time.
#[allow(clippy::too_many_arguments)]
fn gpu_attention(
    gpu: &Gpu,
    q: &[f32],
    kc: &[f16],
    vc: &[f16],
    lo: usize,
    hi: usize,
    n_head: usize,
    n_head_kv: usize,
    d: usize,
    scale: f32,
) -> (Vec<f32>, f64) {
    let lib = gpu.extension(|g| Ok(Prototype(g.compile(SOURCE)?))).unwrap();
    let halves = |c: &[f16]| -> Vec<f32> {
        // The cache as f32 values whose bytes are the halves' (GpuVec holds f32: two halves a value).
        let bytes: Vec<u8> = c.iter().flat_map(|h| h.to_bits().to_le_bytes()).collect();
        let mut padded = bytes;
        padded.resize(padded.len().div_ceil(4) * 4, 0);
        padded.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };
    let (qv, kv, vv) = (gpu.vec(q).unwrap(), gpu.vec(&halves(kc)).unwrap(), gpu.vec(&halves(vc)).unwrap());
    let (mut out, scratch) = (gpu.zeros(n_head * d).unwrap(), gpu.zeros(n_head * (hi - lo)).unwrap());
    let mut shape: Vec<u8> =
        [d, n_head, n_head_kv, lo, hi, n_head_kv * d].iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
    shape.extend(scale.to_le_bytes());
    let len = hi - lo;
    let mut c = gpu.commands().unwrap();
    // SAFETY: the three kernels' arguments. attention_scores (q, keys, scores, shape): threadgroup (r, h) reads q's
    // head h (n_head * d values) and keys lo + 64 r .. of the cache (it holds hi or more keys of n_head_kv * d
    // halves), and writes positions below len of head h's scores (n_head * len). attention_softmax (scores, shape):
    // head h's run. attention_weigh (scores, values, out, shape): head h's run of scores, values lo..hi, and four
    // columns of out's head h (n_head * d).
    unsafe {
        c.dispatch(
            &lib.0,
            "attention_scores",
            [len.div_ceil(64), n_head, 1],
            [256, 1, 1],
            &[&qv, &kv, &scratch],
            &shape,
        )
        .unwrap();
        c.dispatch(&lib.0, "attention_softmax", [n_head, 1, 1], [256, 1, 1], &[&scratch], &shape).unwrap();
        c.dispatch(
            &lib.0,
            "attention_weigh",
            [d.div_ceil(8), n_head_kv, 1],
            [32, 1, 1],
            &[&scratch, &vv, &out],
            &shape,
        )
        .unwrap();
    }
    let seconds = c.finish().unwrap();
    (out.values().to_vec(), seconds)
}

fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// One token's attention, the CPU's bits: runs that start anywhere (the weighted sum's lanes follow the cache
/// index, not the run's position), lengths that are and are not multiples of 32, grouped heads.
#[test]
fn attention_of_one_token_is_the_cpus() {
    let gpu = match Gpu::open() {
        Ok(gpu) => gpu,
        Err(Error::NoDevice(why)) => {
            eprintln!("no Metal device ({why}): the kernel is not compared");
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let (n_head, n_head_kv, d, cache) = (8, 2, 128, 300);
    let q = values(1, n_head * d);
    let kc: Vec<f16> = values(2, cache * n_head_kv * d).iter().map(|&v| f16::from_f32(v)).collect();
    let vc: Vec<f16> = values(3, cache * n_head_kv * d).iter().map(|&v| f16::from_f32(v)).collect();
    let scale = 1.0 / (d as f32).sqrt();
    for (lo, hi) in [(0, 1), (0, 64), (0, 300), (5, 37), (17, 290)] {
        let want = cpu(&q, &kc, &vc, lo, hi, n_head, n_head_kv, d, scale);
        let (got, _) = gpu_attention(&gpu, &q, &kc, &vc, lo, hi, n_head, n_head_kv, d, scale);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(same(*g, *w), "keys {lo}..{hi}: value {i} {g} != {w}");
        }
    }
}

/// Not a check: one token's attention over 4,096 cached keys of an 8B model's shape (32 heads, 8 KV heads, 128),
/// the GPU's time (`cargo test --release --test attention -- --ignored --nocapture`).
#[test]
#[ignore]
fn measure_attention() {
    let Ok(gpu) = Gpu::open() else { return };
    let (n_head, n_head_kv, d) = (32, 8, 128);
    for cache in [512, 4096] {
        let q = values(1, n_head * d);
        let kc: Vec<f16> = values(2, cache * n_head_kv * d).iter().map(|&v| f16::from_f32(v)).collect();
        let vc: Vec<f16> = values(3, cache * n_head_kv * d).iter().map(|&v| f16::from_f32(v)).collect();
        let best = (0..5)
            .map(|_| gpu_attention(&gpu, &q, &kc, &vc, 0, cache, n_head, n_head_kv, d, 0.088).1)
            .fold(f64::MAX, f64::min);
        println!(
            "attention of one token over {cache} keys: {:.1} us a layer, {:.2} ms for 32 layers",
            best * 1e6,
            best * 32e3
        );
    }
}

/// Not a check: each of the three kernels alone, one batch each, over 4,096 keys of an 8B model's shape.
#[test]
#[ignore]
fn measure_attention_steps() {
    let Ok(gpu) = Gpu::open() else { return };
    let (n_head, n_head_kv, d, cache) = (32usize, 8usize, 128usize, 4096usize);
    let lib = gpu.extension(|g| Ok(Prototype(g.compile(SOURCE)?))).unwrap();
    let halves = |seed: u64| -> Vec<f32> {
        let h: Vec<u8> = values(seed, cache * n_head_kv * d)
            .iter()
            .flat_map(|&v| f16::from_f32(v).to_bits().to_le_bytes())
            .collect();
        h.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect()
    };
    let (qv, kv, vv) =
        (gpu.vec(&values(1, n_head * d)).unwrap(), gpu.vec(&halves(2)).unwrap(), gpu.vec(&halves(3)).unwrap());
    let (out, scratch) = (gpu.zeros(n_head * d).unwrap(), gpu.zeros(n_head * cache).unwrap());
    let mut shape: Vec<u8> =
        [d, n_head, n_head_kv, 0, cache, n_head_kv * d].iter().flat_map(|&v| (v as u32).to_le_bytes()).collect();
    shape.extend(0.088f32.to_le_bytes());
    for step in 0..3 {
        let best = (0..5)
            .map(|_| {
                let mut c = gpu.commands().unwrap();
                // SAFETY: as in gpu_attention, for keys 0..cache.
                unsafe {
                    match step {
                        0 => c.dispatch(
                            &lib.0,
                            "attention_scores",
                            [cache / 64, n_head, 1],
                            [256, 1, 1],
                            &[&qv, &kv, &scratch],
                            &shape,
                        ),
                        1 => c.dispatch(&lib.0, "attention_softmax", [n_head, 1, 1], [256, 1, 1], &[&scratch], &shape),
                        _ => c.dispatch(
                            &lib.0,
                            "attention_weigh",
                            [d / 8, n_head_kv, 1],
                            [32, 1, 1],
                            &[&scratch, &vv, &out],
                            &shape,
                        ),
                    }
                }
                .unwrap();
                c.finish().unwrap()
            })
            .fold(f64::MAX, f64::min);
        println!("{:8}: {:.1} us", ["scores", "softmax", "weigh"][step], best * 1e6);
    }
}
