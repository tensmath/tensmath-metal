//! The kernels against tensmath's CPU code, bit for bit. Without a Metal device (every system but a Mac with Apple
//! silicon) the tests say so and pass.

use super::*;
use tensmath::linear::{Precision, StoredRows, products};

/// The system's Metal device, or None (said on standard error) where there is none.
fn gpu() -> Option<Arc<Gpu>> {
    match Gpu::open() {
        Ok(gpu) => {
            note_flushing(&gpu);
            Some(Arc::new(gpu))
        }
        Err(Error::NoDevice(why)) => {
            eprintln!("no Metal device ({why}): the kernels are not compared");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

/// Bytes that exercise every bit position: an LCG, so the test repeats exactly.
fn noise(seed: u64, n: usize) -> Vec<u8> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            (state >> 56) as u8
        })
        .collect()
}

/// (bytes, values) of one unit of a format: an element or a block.
fn unit(dtype: DTypeId) -> (usize, usize) {
    match (dtype, dtype.info().block) {
        (DTypeId::Float32, _) => (4, 1),
        (DTypeId::Float16 | DTypeId::Bfloat16, _) => (2, 1),
        (_, Some(b)) => (b.bytes as usize, b.elements as usize),
        _ => panic!("{dtype:?} is neither a float nor a block format"),
    }
}

/// Makes the scales of every block of `bytes` ordinary numbers: no NaN, no infinity (tensmath-cuda's tests do the
/// same). Random bytes give such a scale to one block in 32, and a row with one has a NaN for its products, which
/// compares nothing.
fn tame_scales(dtype: DTypeId, bytes: &mut [u8]) {
    let (unit_bytes, _) = unit(dtype);
    // Where the half-precision scales of a block are; the high byte of each holds the exponent.
    let scales: &[usize] = match dtype {
        DTypeId::GgmlQ4_0 | DTypeId::GgmlQ5_0 | DTypeId::GgmlQ8_0 => &[0],
        DTypeId::GgmlQ4K | DTypeId::GgmlQ5K => &[0, 2],
        DTypeId::GgmlQ6K => &[208],
        DTypeId::GgmlQ2K => &[80, 82],
        DTypeId::GgmlQ3K => &[108],
        DTypeId::GgmlIq4Xs | DTypeId::GgmlIq4Nl => &[0],
        DTypeId::GgmlQ4_1 | DTypeId::GgmlQ5_1 => &[0, 2],
        DTypeId::GgmlIq2Xxs
        | DTypeId::GgmlIq2Xs
        | DTypeId::GgmlIq2S
        | DTypeId::GgmlIq3Xxs
        | DTypeId::GgmlIq3S
        | DTypeId::GgmlIq1S => &[0],
        DTypeId::GgmlTq1_0 => &[52],
        DTypeId::GgmlTq2_0 => &[64],
        DTypeId::GgmlQ2_0 | DTypeId::GgmlQ1_0 => &[0],
        // NVFP4's scales are four E4M3 bytes: every one a finite number.
        DTypeId::GgmlNvfp4 => return,
        // IQ1_M's scale is the top nibbles of the 16-bit words at 48 .. 56: its exponent's top bits are those of the
        // word at 54 (bits 12 .. 14) and 52 (bits 10, 11), kept near 1.
        DTypeId::GgmlIq1M => {
            for block in bytes.chunks_exact_mut(unit_bytes) {
                block[55] = (block[55] & 0x0F) | 0x30;
            }
            return;
        }
        // MXFP4's scale is a byte, 2^(e - 127) / 2: kept near 1.
        DTypeId::GgmlMxfp4 => {
            for block in bytes.chunks_exact_mut(unit_bytes) {
                block[0] = 120 + (block[0] & 15);
            }
            return;
        }
        // The float types: every value is its own "scale".
        _ => &[],
    };
    for block in bytes.chunks_exact_mut(unit_bytes) {
        if scales.is_empty() {
            block[unit_bytes - 1] = 0x3C + (block[unit_bytes - 1] & 0x83);
        }
        for &at in scales {
            block[at + 1] = 0x3C + (block[at + 1] & 0x83);
        }
    }
}

/// Activations near 1 in size, of both signs.
fn activations(seed: u64, count: usize) -> Vec<f32> {
    noise(seed, 2 * count)
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| (f32::from(c[0]) - 127.5) / f32::from(c[1].max(1)))
        .collect()
}

/// The same bits, or both NaN.
fn same(a: f32, b: f32) -> bool {
    a.to_bits() == b.to_bits()
        || (a.is_nan() && b.is_nan())
        || (FLUSHES.get().copied().unwrap_or(false)
            && a == 0.0
            && b.abs() < TINY
            && a.is_sign_negative() == b.is_sign_negative())
}

/// Below this, on a GPU that flushes subnormals, a value tensmath computes may have passed through a subnormal (a sigmoid
/// deep in its tail, times a large value: sigmoid_mul's -5.3e-37 was -0 on GitHub's macOS virtual machine): 2^-100.
const TINY: f32 = 7.888_609e-31;

/// Whether this GPU flushes subnormal results to zero (GitHub's macOS virtual machines do; Apple silicon's GPUs do not):
/// there a result tensmath gives below [`TINY`] may be a zero of the same sign, and nothing else may differ.
static FLUSHES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn note_flushing(gpu: &Gpu) {
    FLUSHES.get_or_init(|| {
        let tiny = f32::from_bits(0x0000_1000);
        let mut v = gpu.vec(&[tiny, -tiny]).unwrap();
        let mut c = gpu.commands().unwrap();
        c.scale(&v, 1.0).unwrap();
        c.finish().unwrap();
        let flushes = v.values()[0] == 0.0;
        if flushes {
            eprintln!("this GPU flushes subnormal results to zero: those compare as zeros of their sign");
        }
        flushes
    });
}

/// Every format's exact products, for widths that are and are not whole groups of 32, several row ranges and
/// token counts, against tensmath's `products`.
#[test]
fn the_exact_products_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    for &dtype in FORMATS {
        let (unit_bytes, unit_values) = unit(dtype);
        let widths: &[usize] = match unit_values {
            1 => &[1, 31, 100, 4096],
            32 => &[32, 96, 4096],
            _ => &[256, 768, 4096],
        };
        for &cols in widths {
            let rows = 37;
            let row_bytes = cols / unit_values * unit_bytes;
            let mut bytes = noise(cols as u64 * 31 + dtype as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
            for (first, count) in [(0, rows), (3, 9), (36, 1)] {
                for n in [1, 2, 9, 17] {
                    let x = activations(n as u64 + 7 * cols as u64, n * cols);
                    let want = products(&x, n, &stored, Precision::Exact, first, count).unwrap();
                    let got = weights.products(first, count, &x, n, Precision::Exact).unwrap();
                    assert_eq!(got.len(), want.len());
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!(same(*g, *w), "{dtype:?} cols {cols} rows {first}+{count} n {n}: value {i} {g} != {w}");
                    }
                }
            }
        }
    }
}

/// A format without a kernel is refused, and sizes that do not fit are an error, not a kernel out of bounds.
#[test]
fn what_cannot_be_computed_is_refused() {
    let Some(gpu) = gpu() else { return };
    let (unit_bytes, unit_values) = unit(DTypeId::GgmlQ8_1);
    let zeros = vec![0u8; unit_bytes];
    assert!(matches!(GpuWeights::upload(&gpu, DTypeId::GgmlQ8_1, &zeros, unit_bytes, unit_values), Ok(None)));
    assert!(matches!(GpuWeights::upload(&gpu, DTypeId::Float32, &[0; 12], 8, 2), Err(Error::Shape(_))));
    let weights = GpuWeights::upload(&gpu, DTypeId::Float32, &[0; 32], 8, 2).unwrap().unwrap();
    assert!(matches!(weights.products(3, 2, &[0.0; 2], 1, Precision::Exact), Err(Error::Shape(_))));
    assert!(matches!(weights.products(0, 4, &[0.0; 3], 1, Precision::Exact), Err(Error::Shape(_))));
    assert_eq!(weights.products(0, 4, &[1.0; 2], 1, Precision::Exact).unwrap(), vec![0.0; 4]);
}

/// Not a check: the read rate of one-token products on matrices of an 8B model's sizes (`cargo test --release --
/// --ignored --nocapture measure`). Each product is one command buffer, waited for: what a token's product costs
/// alone, the launch and the wait included.
#[test]
#[ignore]
fn measure_one_token_products() {
    let Some(gpu) = gpu() else { return };
    println!("{}: working set {:.1} GiB", gpu.name(), gpu.working_set() as f64 / f64::from(1u32 << 30));
    for (dtype, rows, cols) in [
        (DTypeId::GgmlQ4K, 14336, 4096),
        (DTypeId::GgmlQ6K, 4096, 14336),
        (DTypeId::GgmlQ8_0, 4096, 4096),
        (DTypeId::Float16, 4096, 4096),
    ] {
        let (unit_bytes, unit_values) = unit(dtype);
        let row_bytes = cols / unit_values * unit_bytes;
        let mut bytes = noise(5, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
        for n in [1, 4, 16] {
            let x = activations(3, n * cols);
            weights.products(0, rows, &x, n, Precision::Exact).unwrap();
            let (mut best, mut gpu_best) = (f64::MAX, f64::MAX);
            for _ in 0..20 {
                let start = std::time::Instant::now();
                let (_, gpu_seconds) = weights.products_timed(0, rows, &x, n).unwrap();
                best = best.min(start.elapsed().as_secs_f64());
                gpu_best = gpu_best.min(gpu_seconds);
            }
            gpu.device.set_repeat(50);
            let (_, fifty) = weights.products_timed(0, rows, &x, n).unwrap();
            gpu.device.set_repeat(1);
            println!(
                "{dtype:?} {rows}x{cols}, {n} token(s): call {:.3} ms, GPU {:.3} ms = {:.0} GB/s; back to back {:.3} ms = \
                 {:.0} GB/s",
                best * 1e3,
                gpu_best * 1e3,
                bytes.len() as f64 / gpu_best / 1e9,
                fifty / 50.0 * 1e3,
                bytes.len() as f64 / (fifty / 50.0) / 1e9
            );
        }
    }
}

/// Values for the row operations: ordinary ones, and (`wide`) ones that reach every branch of tensmath's exp
/// (overflow above 88.7, the subnormal results below -87, zero below -104).
fn row_values(seed: u64, count: usize, wide: bool) -> Vec<f32> {
    let mut v = activations(seed, count);
    if wide {
        let edges = [-120.0, -103.5, -100.0, -95.0, -88.0, -87.5, -20.0, 20.0, 88.5, 88.8, 95.0, 0.0, -0.0];
        for (i, e) in edges.iter().enumerate() {
            if i < count {
                v[i * count / edges.len()] = *e;
            }
        }
    }
    v
}

fn assert_same(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(same(*g, *w), "{what}: value {i} {g} != {w}");
    }
}

/// rms_norm, add, swiglu and rope, each against tensmath's function.
#[test]
fn the_row_operations_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    for (rows, width) in [(1, 4096), (3, 100), (5, 31), (2, 2560)] {
        let x = row_values(width as u64, rows * width, false);
        let w = row_values(width as u64 + 1, width, false);
        let mut want = x.clone();
        tensmath::ops::rms_norm(&mut want, width, 1e-6, &w);
        let (xv, wv, mut out) = (gpu.vec(&x).unwrap(), gpu.vec(&w).unwrap(), gpu.zeros(rows * width).unwrap());
        let mut c = gpu.commands().unwrap();
        c.rms_norm(&xv, &out, width, 1e-6, &wv).unwrap();
        c.finish().unwrap();
        assert_same(&format!("rms_norm {rows} x {width}"), out.values(), &want);
    }
    for count in [1, 255, 4097] {
        let (a, b) = (row_values(1, count, true), row_values(2, count, true));
        let mut want_add = a.clone();
        want_add.iter_mut().zip(&b).for_each(|(x, y)| *x += y);
        let mut want_swiglu = a.clone();
        tensmath::ops::swiglu(&mut want_swiglu, &b);
        let (mut av, bv) = (gpu.vec(&a).unwrap(), gpu.vec(&b).unwrap());
        let mut c = gpu.commands().unwrap();
        c.add(&av, &bv).unwrap();
        c.finish().unwrap();
        assert_same(&format!("add {count}"), av.values(), &want_add);
        let mut gv = gpu.vec(&a).unwrap();
        let mut c = gpu.commands().unwrap();
        c.swiglu(&gv, &bv).unwrap();
        c.finish().unwrap();
        assert_same(&format!("swiglu {count}"), gv.values(), &want_swiglu);
    }
    for (tokens, heads, d, n_rot, neox) in [(1, 32, 128, 128, false), (3, 8, 64, 64, true), (2, 4, 128, 64, true)] {
        let x = row_values(9, tokens * heads * d, false);
        let table = row_values(10, tokens * n_rot, false);
        let mut want = x.clone();
        tensmath::ops::rope_apply(&mut want, &table, heads, d, n_rot, neox);
        let (mut xv, tv) = (gpu.vec(&x).unwrap(), gpu.vec(&table).unwrap());
        let mut c = gpu.commands().unwrap();
        c.rope(&xv, &tv, tokens, heads, d, n_rot, neox).unwrap();
        c.finish().unwrap();
        assert_same(&format!("rope {tokens} x {heads} x {d}, n_rot {n_rot}, neox {neox}"), xv.values(), &want);
    }
}

/// Several kernels in one batch, each using the one before's output (a feed-forward block's steps): the same bits
/// as the CPU doing them in turn.
#[test]
fn a_batch_runs_its_kernels_in_order() {
    let Some(gpu) = gpu() else { return };
    let (width, hidden) = (512, 1536);
    let dtype = DTypeId::GgmlQ4K;
    let make = |seed: u64, rows: usize, cols: usize| {
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(seed, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        (bytes, row_bytes)
    };
    let (gate, gate_rb) = make(1, hidden, width);
    let (up, up_rb) = make(2, hidden, width);
    let (down, down_rb) = make(3, width, hidden);
    let x = row_values(4, width, false);
    let norm_w = row_values(5, width, false);
    // The CPU: h = x + down(swiglu(gate(n), up(n))), n = rms_norm(x).
    let mut n = x.clone();
    tensmath::ops::rms_norm(&mut n, width, 1e-5, &norm_w);
    let cpu = |bytes: &[u8], rb: usize, cols: usize, input: &[f32]| {
        let stored = StoredRows::new(dtype, bytes, rb, cols);
        products(input, 1, &stored, Precision::Exact, 0, bytes.len() / rb).unwrap()
    };
    let mut g = cpu(&gate, gate_rb, width, &n);
    let u = cpu(&up, up_rb, width, &n);
    tensmath::ops::swiglu(&mut g, &u);
    let d = cpu(&down, down_rb, hidden, &g);
    let want: Vec<f32> = x.iter().zip(&d).map(|(a, b)| a + b).collect();
    // The GPU: the same steps, one batch.
    let gate_w = GpuWeights::upload(&gpu, dtype, &gate, gate_rb, width).unwrap().unwrap();
    let up_w = GpuWeights::upload(&gpu, dtype, &up, up_rb, width).unwrap().unwrap();
    let down_w = GpuWeights::upload(&gpu, dtype, &down, down_rb, hidden).unwrap().unwrap();
    let (mut xv, nwv) = (gpu.vec(&x).unwrap(), gpu.vec(&norm_w).unwrap());
    let (nv, gv, uv, dv) =
        (gpu.zeros(width).unwrap(), gpu.zeros(hidden).unwrap(), gpu.zeros(hidden).unwrap(), gpu.zeros(width).unwrap());
    let mut c = gpu.commands().unwrap();
    c.rms_norm(&xv, &nv, width, 1e-5, &nwv).unwrap();
    c.products(&gate_w, 0, hidden, &nv, 1, &gv).unwrap();
    c.products(&up_w, 0, hidden, &nv, 1, &uv).unwrap();
    c.swiglu(&gv, &uv).unwrap();
    c.products(&down_w, 0, width, &gv, 1, &dv).unwrap();
    c.add(&xv, &dv).unwrap();
    c.finish().unwrap();
    assert_same("a feed-forward block in one batch", xv.values(), &want);
}

/// Not a check: one token of a Llama 3.1 8B shaped model in one batch, the products and row operations of 32 layers
/// and the output head (`cargo test --release -- --ignored --nocapture measure_a_token`). Q4_K_M's formats (Q4_K,
/// with Q6_K for attn_v, ffn_down and the output head). Attention itself is not here (a model's own step, to come with
/// the pass); one layer's weights serve all 32 (each is far larger than any cache, so the reads are as real).
#[test]
#[ignore]
fn measure_a_token() {
    let Some(gpu) = gpu() else { return };
    let (hidden, kv, ffn, vocab, layers) = (4096, 1024, 14336, 128_256, 32);
    let weights = |dtype: DTypeId, rows: usize, cols: usize, seed: u64| {
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(seed, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap()
    };
    let (q4, q6) = (DTypeId::GgmlQ4K, DTypeId::GgmlQ6K);
    let wq = weights(q4, hidden, hidden, 1);
    let wk = weights(q4, kv, hidden, 2);
    let wv = weights(q6, kv, hidden, 3);
    let wo = weights(q4, hidden, hidden, 4);
    let wg = weights(q4, ffn, hidden, 5);
    let wu = weights(q4, ffn, hidden, 6);
    let wd = weights(q6, hidden, ffn, 7);
    let head = weights(q6, vocab, hidden, 8);
    let x = gpu.vec(&row_values(9, hidden, false)).unwrap();
    let norm_w = gpu.vec(&row_values(10, hidden, false)).unwrap();
    let table = gpu.vec(&row_values(11, 128, false)).unwrap();
    let z = |n: usize| gpu.zeros(n).unwrap();
    let (n, q, k, v, o, g, u, d, logits) =
        (z(hidden), z(hidden), z(kv), z(kv), z(hidden), z(ffn), z(ffn), z(hidden), z(vocab));
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut c = gpu.commands().unwrap();
        for _ in 0..layers {
            c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
            c.products(&wq, 0, hidden, &n, 1, &q).unwrap();
            c.products(&wk, 0, kv, &n, 1, &k).unwrap();
            c.products(&wv, 0, kv, &n, 1, &v).unwrap();
            c.rope(&q, &table, 1, 32, 128, 128, false).unwrap();
            c.rope(&k, &table, 1, 8, 128, 128, false).unwrap();
            // (attention would read q, k, v and the cache here, and write o's input)
            c.products(&wo, 0, hidden, &q, 1, &o).unwrap();
            c.add(&x, &o).unwrap();
            c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
            c.products(&wg, 0, ffn, &n, 1, &g).unwrap();
            c.products(&wu, 0, ffn, &n, 1, &u).unwrap();
            c.swiglu(&g, &u).unwrap();
            c.products(&wd, 0, hidden, &g, 1, &d).unwrap();
            c.add(&x, &d).unwrap();
        }
        c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
        c.products(&head, 0, vocab, &n, 1, &logits).unwrap();
        best = best.min(c.finish().unwrap());
    }
    let bytes: usize = [&wq, &wk, &wv, &wo, &wg, &wu, &wd].iter().map(|w| w.rows * w.row_bytes).sum::<usize>() * layers
        + head.rows * head.row_bytes;
    println!(
        "a token of an 8B model (no attention): {:.2} ms on the GPU, {:.1} tokens a second; {:.2} GB of weights read, \
         {:.0} GB/s",
        best * 1e3,
        1.0 / best,
        bytes as f64 / 1e9,
        bytes as f64 / best / 1e9
    );
}

/// Not a check: each kernel of an 8B layer alone, run 50 times back to back (`cargo test --release -- --ignored
/// --nocapture measure_the_parts`).
#[test]
#[ignore]
fn measure_the_parts() {
    let Some(gpu) = gpu() else { return };
    let weights = |dtype: DTypeId, rows: usize, cols: usize, seed: u64| {
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(seed, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap()
    };
    // The best of 3 batches of the kernel 50 times, a run.
    macro_rules! time {
        ($what:expr, $bytes:expr, |$c:ident| $encode:expr) => {{
            gpu.device.set_repeat(50);
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut $c = gpu.commands().unwrap();
                $encode;
                best = best.min($c.finish().unwrap() / 50.0);
            }
            gpu.device.set_repeat(1);
            println!("{:32} {:8.1} us  {:5.0} GB/s", $what, best * 1e6, $bytes as f64 / best / 1e9);
        }};
    }
    let (q4, q6) = (DTypeId::GgmlQ4K, DTypeId::GgmlQ6K);
    for (name, dtype, rows, cols) in [
        ("q, o: Q4_K 4096 x 4096", q4, 4096, 4096),
        ("k: Q4_K 1024 x 4096", q4, 1024, 4096),
        ("v: Q6_K 1024 x 4096", q6, 1024, 4096),
        ("gate, up: Q4_K 14336 x 4096", q4, 14336, 4096),
        ("down: Q6_K 4096 x 14336", q6, 4096, 14336),
        ("head: Q6_K 128256 x 4096", q6, 128_256, 4096),
    ] {
        let w = weights(dtype, rows, cols, 1);
        let (x, y) = (gpu.vec(&row_values(2, cols, false)).unwrap(), gpu.zeros(rows).unwrap());
        time!(name, w.rows * w.row_bytes, |c| c.products(&w, 0, rows, &x, 1, &y).unwrap());
    }
    let (a, b) = (gpu.vec(&row_values(3, 14336, false)).unwrap(), gpu.vec(&row_values(4, 14336, false)).unwrap());
    let (h, hw) = (gpu.vec(&row_values(5, 4096, false)).unwrap(), gpu.vec(&row_values(6, 4096, false)).unwrap());
    let (qv, table) = (gpu.vec(&row_values(7, 4096, false)).unwrap(), gpu.vec(&row_values(8, 128, false)).unwrap());
    time!("rms_norm 4096", 3 * 4 * 4096, |c| c.rms_norm(&h, &h, 4096, 1e-5, &hw).unwrap());
    time!("rope 32 heads", 2 * 4 * 4096, |c| c.rope(&qv, &table, 1, 32, 128, 128, false).unwrap());
    time!("swiglu 14336", 3 * 4 * 14336, |c| c.swiglu(&a, &b).unwrap());
    time!("add 4096", 3 * 4 * 4096, |c| c.add(&h, &hw).unwrap());
}

/// The fast mode's one-token products of Q4_K and Q6_K, against tensmath's `products` with `Precision::Fast`.
#[test]
fn the_fast_products_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    for dtype in [DTypeId::GgmlQ4K, DTypeId::GgmlQ5K, DTypeId::GgmlQ6K] {
        for cols in [256, 4096, 14336] {
            let rows = 37;
            let row_bytes = dtype.bytes_for(cols).unwrap();
            let mut bytes = noise(cols as u64 + dtype as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
            let x = row_values(cols as u64, cols, false);
            let packed = tensmath::packing::PackedRows::pack(&x, 1, cols, tensmath::packing::Packing::Q8K);
            let gp = GpuPacked::upload(&gpu, &packed).unwrap();
            for (first, count) in [(0, rows), (5, 11)] {
                let want = products(&x, 1, &stored, Precision::Fast, first, count).unwrap();
                let mut y = gpu.zeros(count).unwrap();
                let mut c = gpu.commands().unwrap();
                c.products_fast(&weights, first, count, &gp, &y).unwrap();
                c.finish().unwrap();
                assert_same(&format!("fast {dtype:?} cols {cols} rows {first}+{count}"), y.values(), &want);
            }
        }
    }
}

/// Not a check: the fast products of an 8B layer's large matrices alone, and a whole token's products and row
/// operations with fast products (`cargo test --release -- --ignored --nocapture measure_fast`). The activations
/// are packed once, on the CPU, and reused (a pass would pack each product's input on the GPU: a small kernel).
#[test]
#[ignore]
fn measure_fast() {
    let Some(gpu) = gpu() else { return };
    let weights = |dtype: DTypeId, rows: usize, cols: usize, seed: u64| {
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(seed, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap()
    };
    let pack = |cols: usize| {
        let x = row_values(cols as u64, cols, false);
        GpuPacked::upload(&gpu, &tensmath::packing::PackedRows::pack(&x, 1, cols, tensmath::packing::Packing::Q8K))
            .unwrap()
    };
    let (q4, q6) = (DTypeId::GgmlQ4K, DTypeId::GgmlQ6K);
    let (hidden, kv, ffn, vocab, layers) = (4096, 1024, 14336, 128_256, 32);
    let (p_hidden, p_ffn) = (pack(hidden), pack(ffn));
    for (name, dtype, rows, cols) in [
        ("fast q, o: Q4_K 4096 x 4096", q4, 4096, 4096),
        ("fast gate, up: Q4_K 14336 x 4096", q4, 14336, 4096),
        ("fast gate, up: Q5_K 14336 x 4096", DTypeId::GgmlQ5K, 14336, 4096),
        ("fast down: Q6_K 4096 x 14336", q6, 4096, 14336),
        ("fast head: Q6_K 128256 x 4096", q6, 128_256, 4096),
    ] {
        let w = weights(dtype, rows, cols, 1);
        let y = gpu.zeros(rows).unwrap();
        let p = if cols == hidden { &p_hidden } else { &p_ffn };
        gpu.device.set_repeat(50);
        let mut best = f64::MAX;
        for _ in 0..3 {
            let mut c = gpu.commands().unwrap();
            c.products_fast(&w, 0, rows, p, &y).unwrap();
            best = best.min(c.finish().unwrap() / 50.0);
        }
        gpu.device.set_repeat(1);
        println!("{name:34} {:8.1} us  {:5.0} GB/s", best * 1e6, (w.rows * w.row_bytes) as f64 / best / 1e9);
    }
    let (wq, wk, wv, wo) = (
        weights(q4, hidden, hidden, 1),
        weights(q4, kv, hidden, 2),
        weights(q6, kv, hidden, 3),
        weights(q4, hidden, hidden, 4),
    );
    let (wg, wu, wd, head) = (
        weights(q4, ffn, hidden, 5),
        weights(q4, ffn, hidden, 6),
        weights(q6, hidden, ffn, 7),
        weights(q6, vocab, hidden, 8),
    );
    let x = gpu.vec(&row_values(9, hidden, false)).unwrap();
    let norm_w = gpu.vec(&row_values(10, hidden, false)).unwrap();
    let table = gpu.vec(&row_values(11, 128, false)).unwrap();
    let z = |n: usize| gpu.zeros(n).unwrap();
    let (n, q, k, v, o, g, u, d, logits) =
        (z(hidden), z(hidden), z(kv), z(kv), z(hidden), z(ffn), z(ffn), z(hidden), z(vocab));
    let (pn, pg) = (GpuPacked::q8k(&gpu, 1, hidden).unwrap(), GpuPacked::q8k(&gpu, 1, ffn).unwrap());
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut c = gpu.commands().unwrap();
        for _ in 0..layers {
            c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
            c.pack_q8k(&n, &pn).unwrap();
            c.products_fast(&wq, 0, hidden, &p_hidden, &q).unwrap();
            c.products_fast(&wk, 0, kv, &p_hidden, &k).unwrap();
            c.products_fast(&wv, 0, kv, &p_hidden, &v).unwrap();
            c.rope(&q, &table, 1, 32, 128, 128, false).unwrap();
            c.rope(&k, &table, 1, 8, 128, 128, false).unwrap();
            c.products_fast(&wo, 0, hidden, &p_hidden, &o).unwrap();
            c.add(&x, &o).unwrap();
            c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
            c.products_fast(&wg, 0, ffn, &p_hidden, &g).unwrap();
            c.products_fast(&wu, 0, ffn, &p_hidden, &u).unwrap();
            c.swiglu(&g, &u).unwrap();
            c.pack_q8k(&g, &pg).unwrap();
            c.products_fast(&wd, 0, hidden, &p_ffn, &d).unwrap();
            c.add(&x, &d).unwrap();
        }
        c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
        c.products_fast(&head, 0, vocab, &p_hidden, &logits).unwrap();
        best = best.min(c.finish().unwrap());
    }
    let bytes: usize = [&wq, &wk, &wv, &wo, &wg, &wu, &wd].iter().map(|w| w.rows * w.row_bytes).sum::<usize>() * layers
        + head.rows * head.row_bytes;
    println!(
        "a token of an 8B model, fast mode (no attention; packing on the GPU timed, its results unused): {:.2} ms, \
         {:.1} tokens a second, {:.0} GB/s",
        best * 1e3,
        1.0 / best,
        bytes as f64 / best / 1e9
    );
}

/// Packing on the GPU gives tensmath's bytes: values, scales and sums, with ties of the largest magnitude, zeros and
/// an all-zero block among them.
#[test]
fn the_q8k_packing_is_tensmaths() {
    let Some(gpu) = gpu() else { return };
    for cols in [256, 4096, 14336] {
        let mut x = row_values(cols as u64 + 3, cols, false);
        // Ties: the largest magnitude twice, with both signs, in the first block; an all-zero second block.
        x[5] = -1000.0;
        x[200] = 1000.0;
        if cols > 256 {
            x[256..512].iter_mut().for_each(|v| *v = 0.0);
        }
        // A NaN in the third block: never the maximum; packed as 127 (Rust's f32::min ignores it).
        if cols > 512 {
            x[600] = f32::NAN;
        }
        let want = tensmath::packing::PackedRows::pack(&x, 1, cols, tensmath::packing::Packing::Q8K);
        let (xv, mut out) = (gpu.vec(&x).unwrap(), GpuPacked::q8k(&gpu, 1, cols).unwrap());
        let mut c = gpu.commands().unwrap();
        c.pack_q8k(&xv, &out).unwrap();
        c.finish().unwrap();
        let (values, scales, sums) = out.parts();
        let (wv, ws, wsums) = want.row(0);
        assert_eq!(values, wv, "values, cols {cols}");
        assert_same(&format!("scales, cols {cols}"), &scales, ws);
        assert_eq!(sums, wsums, "sums, cols {cols}");
    }
}

/// A feed-forward block in the fast mode, in one batch with its activations packed on the GPU: the bits of the CPU's
/// fast products (which pack their input themselves) and row operations.
#[test]
fn a_fast_block_is_the_cpus() {
    let Some(gpu) = gpu() else { return };
    let (width, hidden) = (1024, 2816);
    let make = |dtype: DTypeId, seed: u64, rows: usize, cols: usize| {
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(seed, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        (bytes, row_bytes)
    };
    let (q4, q6) = (DTypeId::GgmlQ4K, DTypeId::GgmlQ6K);
    let (gate, gate_rb) = make(q4, 1, hidden, width);
    let (up, up_rb) = make(q4, 2, hidden, width);
    let (down, down_rb) = make(q6, 3, width, hidden);
    let x = row_values(4, width, false);
    let norm_w = row_values(5, width, false);
    let mut n = x.clone();
    tensmath::ops::rms_norm(&mut n, width, 1e-5, &norm_w);
    let cpu = |dtype: DTypeId, bytes: &[u8], rb: usize, cols: usize, input: &[f32]| {
        let stored = StoredRows::new(dtype, bytes, rb, cols);
        products(input, 1, &stored, Precision::Fast, 0, bytes.len() / rb).unwrap()
    };
    let mut g = cpu(q4, &gate, gate_rb, width, &n);
    let u = cpu(q4, &up, up_rb, width, &n);
    tensmath::ops::swiglu(&mut g, &u);
    let d = cpu(q6, &down, down_rb, hidden, &g);
    let want: Vec<f32> = x.iter().zip(&d).map(|(a, b)| a + b).collect();
    let gate_w = GpuWeights::upload(&gpu, q4, &gate, gate_rb, width).unwrap().unwrap();
    let up_w = GpuWeights::upload(&gpu, q4, &up, up_rb, width).unwrap().unwrap();
    let down_w = GpuWeights::upload(&gpu, q6, &down, down_rb, hidden).unwrap().unwrap();
    let (mut xv, nwv) = (gpu.vec(&x).unwrap(), gpu.vec(&norm_w).unwrap());
    let (nv, gv, uv, dv) =
        (gpu.zeros(width).unwrap(), gpu.zeros(hidden).unwrap(), gpu.zeros(hidden).unwrap(), gpu.zeros(width).unwrap());
    let (pn, pg) = (GpuPacked::q8k(&gpu, 1, width).unwrap(), GpuPacked::q8k(&gpu, 1, hidden).unwrap());
    let mut c = gpu.commands().unwrap();
    c.rms_norm(&xv, &nv, width, 1e-5, &nwv).unwrap();
    c.pack_q8k(&nv, &pn).unwrap();
    c.products_fast(&gate_w, 0, hidden, &pn, &gv).unwrap();
    c.products_fast(&up_w, 0, hidden, &pn, &uv).unwrap();
    c.swiglu(&gv, &uv).unwrap();
    c.pack_q8k(&gv, &pg).unwrap();
    c.products_fast(&down_w, 0, width, &pg, &dv).unwrap();
    c.add(&xv, &dv).unwrap();
    c.finish().unwrap();
    assert_same("a fast feed-forward block in one batch", xv.values(), &want);
}

/// Weights used where they are in the program's memory (as in a memory-mapped model file), at an offset in it: the
/// same products as a copy's, exact and fast; and memory not at a page boundary is refused.
#[test]
fn weights_in_the_programs_memory_need_no_copy() {
    let Some(gpu) = gpu() else { return };
    let page = Gpu::page_size();
    let (dtype, rows, cols, offset) = (DTypeId::GgmlQ4K, 300, 4096, 4 * 1024 + 32);
    let row_bytes = dtype.bytes_for(cols).unwrap();
    let mut bytes = noise(77, rows * row_bytes);
    tame_scales(dtype, &mut bytes);
    let size = (offset + bytes.len()).div_ceil(page) * page;
    let layout = std::alloc::Layout::from_size_align(size, page).unwrap();
    // SAFETY: a non-zero size; the memory is freed below, after everything made from it is dropped.
    let base = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!base.is_null());
    // SAFETY: `size` bytes from `base` were just allocated, and nothing else refers to them yet.
    let memory = unsafe { std::slice::from_raw_parts_mut(base, size) };
    memory[offset..offset + bytes.len()].copy_from_slice(&bytes);
    {
        // SAFETY: page-aligned (the layout's alignment), whole pages, unchanged and alive until the block ends.
        let wrapped = unsafe { gpu.wrap(memory) }.unwrap();
        let weights = GpuWeights::in_memory(&gpu, &wrapped, offset, dtype, rows, row_bytes, cols).unwrap();
        let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
        let x = row_values(78, cols, false);
        let want = products(&x, 1, &stored, Precision::Exact, 0, rows).unwrap();
        assert_same(
            "exact products of weights in place",
            &weights.products(0, rows, &x, 1, Precision::Exact).unwrap(),
            &want,
        );
        let want_fast = products(&x, 1, &stored, Precision::Fast, 0, rows).unwrap();
        let (xv, packed, mut y) =
            (gpu.vec(&x).unwrap(), GpuPacked::q8k(&gpu, 1, cols).unwrap(), gpu.zeros(rows).unwrap());
        let mut c = gpu.commands().unwrap();
        c.pack_q8k(&xv, &packed).unwrap();
        c.products_fast(&weights, 0, rows, &packed, &y).unwrap();
        c.finish().unwrap();
        assert_same("fast products of weights in place", y.values(), &want_fast);
        assert!(matches!(
            GpuWeights::in_memory(&gpu, &wrapped, offset + 8, dtype, rows, row_bytes, cols),
            Err(Error::Shape(_))
        ));
        assert!(matches!(
            GpuWeights::in_memory(&gpu, &wrapped, offset, dtype, rows + 100, row_bytes, cols),
            Err(Error::Shape(_))
        ));
        // SAFETY: as above; one byte past a page boundary is refused before Metal is asked.
        assert!(matches!(unsafe { gpu.wrap(&memory[1..]) }, Err(Error::Shape(_))));
    }
    // SAFETY: allocated above with this layout; the wrapped memory and the weights are dropped.
    unsafe { std::alloc::dealloc(base, layout) };
}

/// Not a check: 1 GiB of the program's memory made usable by the GPU in place, against a copy into a new buffer
/// (`cargo test --release -- --ignored --nocapture measure_wrapping`).
#[test]
#[ignore]
fn measure_wrapping() {
    let Some(gpu) = gpu() else { return };
    let size = 1 << 30;
    let layout = std::alloc::Layout::from_size_align(size, Gpu::page_size()).unwrap();
    // SAFETY: a non-zero size; freed below, after the wrapped memory is dropped.
    let base = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!base.is_null());
    // SAFETY: just allocated, `size` bytes, referred to by nothing else.
    let memory = unsafe { std::slice::from_raw_parts_mut(base, size) };
    memory.iter_mut().step_by(4096).for_each(|b| *b = 1);
    let start = std::time::Instant::now();
    {
        // SAFETY: page-aligned whole pages, alive and unchanged until the block ends.
        let _wrapped = unsafe { gpu.wrap(memory) }.unwrap();
        println!("1 GiB in the GPU's reach in place: {:.3} ms", start.elapsed().as_secs_f64() * 1e3);
    }
    let start = std::time::Instant::now();
    let _copy = gpu.device.upload(memory).unwrap();
    println!("1 GiB copied into a new buffer: {:.1} ms", start.elapsed().as_secs_f64() * 1e3);
    // SAFETY: allocated above with this layout; the wrapped memory is dropped (the copy is the GPU's own).
    unsafe { std::alloc::dealloc(base, layout) };
}

/// The fast products of several tokens (as a draft's verification asks for), against tensmath's: every token's
/// values the CPU's, packed on the GPU.
#[test]
fn the_fast_products_of_several_tokens_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    for dtype in [DTypeId::GgmlQ4K, DTypeId::GgmlQ5K, DTypeId::GgmlQ6K] {
        for cols in [256, 2304, 4096] {
            let rows = 21;
            let row_bytes = dtype.bytes_for(cols).unwrap();
            let mut bytes = noise(cols as u64 + 7 * dtype as u64, rows * row_bytes);
            tame_scales(dtype, &mut bytes);
            let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
            let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
            for n in [2, 3, 4, 5, 9] {
                let x = row_values(n as u64 * 13 + cols as u64, n * cols, false);
                let want = products(&x, n, &stored, Precision::Fast, 2, rows - 2).unwrap();
                let (xv, packed, mut y) =
                    (gpu.vec(&x).unwrap(), GpuPacked::q8k(&gpu, n, cols).unwrap(), gpu.zeros((rows - 2) * n).unwrap());
                let mut c = gpu.commands().unwrap();
                c.pack_q8k(&xv, &packed).unwrap();
                c.products_fast(&weights, 2, rows - 2, &packed, &y).unwrap();
                c.finish().unwrap();
                assert_same(&format!("fast {dtype:?} cols {cols} n {n}"), y.values(), &want);
            }
        }
    }
}

/// Not a check: the fast products of several tokens, against as many one-token products
/// (`cargo test --release -- --ignored --nocapture measure_tokens`).
#[test]
#[ignore]
fn measure_tokens() {
    let Some(gpu) = gpu() else { return };
    for (name, dtype, rows, cols) in [
        ("Q4_K 14336 x 4096", DTypeId::GgmlQ4K, 14336, 4096),
        ("Q6_K 4096 x 14336", DTypeId::GgmlQ6K, 4096, 14336),
        ("Q8_0 4096 x 4096", DTypeId::GgmlQ8_0, 4096, 4096),
    ] {
        let packing =
            if dtype == DTypeId::GgmlQ8_0 { tensmath::packing::Packing::Q8_0 } else { tensmath::packing::Packing::Q8K };
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(3, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
        for n in [1, 2, 4, 8] {
            let x = row_values(4, n * cols, false);
            let packed = GpuPacked::upload(&gpu, &tensmath::packing::PackedRows::pack(&x, n, cols, packing)).unwrap();
            let y = gpu.zeros(rows * n).unwrap();
            gpu.device.set_repeat(20);
            let mut best = f64::MAX;
            for _ in 0..3 {
                let mut c = gpu.commands().unwrap();
                c.products_fast(&w, 0, rows, &packed, &y).unwrap();
                best = best.min(c.finish().unwrap() / 20.0);
            }
            gpu.device.set_repeat(1);
            println!(
                "fast {name}, {n} token(s): {:7.1} us, {:6.1} us a token, {:4.0} GB/s",
                best * 1e6,
                best * 1e6 / n as f64,
                bytes.len() as f64 / best / 1e9
            );
        }
    }
}

/// geglu, softcap and scale, against tensmath (softcap's formula with tensmath's tanh, as the CPU's pass writes it),
/// with values that reach each branch of tanh (saturated above 9.01, the polynomial near 0, a NaN).
#[test]
fn geglu_softcap_and_scale_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    for count in [1, 300, 5000] {
        let mut g = row_values(21, count, true);
        let u = row_values(22, count, false);
        g[count / 2] = 0.01;
        if count > 2 {
            g[count - 1] = f32::NAN;
        }
        let mut want = g.clone();
        tensmath::ops::geglu(&mut want, &u);
        let (mut gv, uv) = (gpu.vec(&g).unwrap(), gpu.vec(&u).unwrap());
        let mut c = gpu.commands().unwrap();
        c.geglu(&gv, &uv).unwrap();
        c.finish().unwrap();
        assert_same(&format!("geglu {count}"), gv.values(), &want);
        for cap in [30.0f32, 50.0] {
            let want: Vec<f32> = g.iter().map(|&x| tensmath::math::tanh(x / cap) * cap).collect();
            let mut xv = gpu.vec(&g).unwrap();
            let mut c = gpu.commands().unwrap();
            c.softcap(&xv, cap).unwrap();
            c.finish().unwrap();
            assert_same(&format!("softcap {count} cap {cap}"), xv.values(), &want);
        }
        let want: Vec<f32> = g.iter().map(|&x| x * 0.125).collect();
        let mut xv = gpu.vec(&g).unwrap();
        let mut c = gpu.commands().unwrap();
        c.scale(&xv, 0.125).unwrap();
        c.finish().unwrap();
        assert_same(&format!("scale {count}"), xv.values(), &want);
    }
}

/// A library built on this one compiles its own kernels after the shared definitions and launches them in a batch
/// beside this crate's; its value is kept with the GPU, made once.
#[test]
fn a_library_built_on_this_one_adds_its_kernels() {
    let Some(gpu) = gpu() else { return };
    struct Mine(Library);
    let source = "kernel void exp_all(device float* x [[buffer(0)]], constant uint& n [[buffer(1)]], \
                  uint i [[thread_position_in_grid]]) { if (i < n) x[i] = def_exp(x[i]); }";
    let made = std::cell::Cell::new(0);
    let mine = gpu.extension(|g| {
        made.set(made.get() + 1);
        Ok(Mine(g.compile(source)?))
    });
    let mine = mine.unwrap();
    let again = gpu.extension(|g| Ok(Mine(g.compile(source)?))).unwrap();
    assert!(Arc::ptr_eq(&mine, &again) && made.get() == 1, "made once, then kept");
    let x = row_values(31, 1000, true);
    let (mut xv, other) = (gpu.vec(&x).unwrap(), gpu.vec(&x).unwrap());
    let mut c = gpu.commands().unwrap();
    c.scale(&other, 2.0).unwrap();
    // SAFETY: exp_all's arguments (x, n); thread i < n touches x[i], and x holds n values.
    unsafe { c.dispatch(&mine.0, "exp_all", [4, 1, 1], [256, 1, 1], &[&xv], &1000u32.to_le_bytes()) }.unwrap();
    c.finish().unwrap();
    let want: Vec<f32> = x.iter().map(|&v| tensmath::math::exp(v)).collect();
    assert_same("an extension's kernel with the shared exp", xv.values(), &want);
    assert!(matches!(gpu.compile("this is not Metal"), Err(Error::Compile(_))));
}

/// Q8_0: the packing gives tensmath's bytes, and the fast products of one and several tokens its values.
#[test]
fn the_q8_0_packing_and_products_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let dtype = DTypeId::GgmlQ8_0;
    for cols in [32, 96, 4096] {
        let rows = 19;
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(cols as u64 + 41, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
        let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
        for n in [1, 2, 3, 4, 5, 9] {
            let mut x = row_values(n as u64 + cols as u64, n * cols, false);
            x[0] = 0.0;
            if cols > 32 {
                x[32..64].iter_mut().for_each(|v| *v = 0.0);
            }
            let want_packed = tensmath::packing::PackedRows::pack(&x, n, cols, tensmath::packing::Packing::Q8_0);
            let (xv, mut packed, mut y) =
                (gpu.vec(&x).unwrap(), GpuPacked::q8_0(&gpu, n, cols).unwrap(), gpu.zeros(rows * n).unwrap());
            let mut c = gpu.commands().unwrap();
            c.pack_q8_0(&xv, &packed).unwrap();
            c.products_fast(&weights, 0, rows, &packed, &y).unwrap();
            c.finish().unwrap();
            let (values, scales, sums) = packed.parts();
            let (mut wv, mut ws, mut wsums) = (Vec::new(), Vec::new(), Vec::new());
            for t in 0..n {
                let (v, d, s) = want_packed.row(t);
                wv.extend_from_slice(v);
                ws.extend_from_slice(d);
                wsums.extend_from_slice(s);
            }
            assert_eq!(values, wv, "Q8_0 packed values, cols {cols} n {n}");
            assert_same(&format!("Q8_0 scales, cols {cols} n {n}"), &scales, &ws);
            assert_eq!(sums, wsums, "Q8_0 sums, cols {cols} n {n}");
            let want = products(&x, n, &stored, Precision::Fast, 0, rows).unwrap();
            assert_same(&format!("fast Q8_0 cols {cols} n {n}"), y.values(), &want);
        }
    }
}

/// Many tokens of Q4_K on the SIMD-group matrices: tensmath's fast bits, for token counts and row counts that are and
/// are not whole tiles of 8.
#[test]
fn the_fast_products_of_many_tokens_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let dtype = DTypeId::GgmlQ4K;
    for (rows, cols) in [(21, 256), (40, 2304)] {
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(cols as u64 + 5, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        let weights = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
        let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
        for n in [16, 17, 40] {
            let x = row_values(n as u64 * 3 + cols as u64, n * cols, false);
            let want = products(&x, n, &stored, Precision::Fast, 1, rows - 1).unwrap();
            let (xv, packed, mut y) =
                (gpu.vec(&x).unwrap(), GpuPacked::q8k(&gpu, n, cols).unwrap(), gpu.zeros((rows - 1) * n).unwrap());
            let mut c = gpu.commands().unwrap();
            c.pack_q8k(&xv, &packed).unwrap();
            c.products_fast(&weights, 1, rows - 1, &packed, &y).unwrap();
            c.finish().unwrap();
            assert_same(&format!("fast Q4_K on the matrices, {rows} x {cols}, n {n}"), y.values(), &want);
        }
    }
}

/// Not a check: a prompt's products, every kind an 8B Q4_K_M prompt has (`cargo test --release -- --ignored
/// --nocapture measure_prompt`): the fast ones (Q4_K on the SIMD-group matrices, Q6_K and Q8_0 on their many-token
/// kernels), the exact ones, and the packing, each the best of three batches.
#[test]
#[ignore]
fn measure_prompt() {
    let Some(gpu) = gpu() else { return };
    println!("tensor kernels: {:?}", gpu.tensor_kernels());
    let n = 512;
    for (dtype, rows, cols) in
        [(DTypeId::GgmlQ4K, 14336, 4096), (DTypeId::GgmlQ6K, 4096, 14336), (DTypeId::GgmlQ8_0, 4096, 4096)]
    {
        let row_bytes = dtype.bytes_for(cols).unwrap();
        let mut bytes = noise(3, rows * row_bytes);
        tame_scales(dtype, &mut bytes);
        let w = GpuWeights::upload(&gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap();
        let x = row_values(4, n * cols, false);
        let packing = w.fast_packing().unwrap();
        let packed = GpuPacked::upload(&gpu, &tensmath::packing::PackedRows::pack(&x, n, cols, packing)).unwrap();
        let (xv, y) = (gpu.vec(&x).unwrap(), gpu.zeros(rows * n).unwrap());
        macro_rules! time {
            ($c:ident, $call:expr) => {
                (0..3)
                    .map(|_| {
                        let mut $c = gpu.commands().unwrap();
                        $call;
                        $c.finish().unwrap()
                    })
                    .fold(f64::MAX, f64::min)
            };
        }
        let flop = 2.0 * (rows * cols * n) as f64;
        let fast = time!(c, c.products_fast(&w, 0, rows, &packed, &y).unwrap());
        let exact = time!(c, c.products(&w, 0, rows, &xv, n, &y).unwrap());
        // The queue's way (Gpu::products_fast: the matrix units where there are), timed with the wait.
        let xb = buffer_at(&gpu, &x, 0);
        let qpacked = gpu.pack(&xb, 0, n, cols, packing).unwrap();
        let mut yb = gpu.zeroed(4 * rows * n).unwrap();
        let mut queued = f64::MAX;
        for _ in 0..3 {
            gpu.wait().unwrap();
            let t = std::time::Instant::now();
            gpu.products_fast(&[(&w, 0, rows)], &qpacked, &mut yb).unwrap();
            gpu.wait().unwrap();
            queued = queued.min(t.elapsed().as_secs_f64());
        }
        println!("{dtype:?} queue's fast: {:.2} ms ({:.0} GFLOP/s)", queued * 1e3, flop / queued / 1e9);
        let mut queued_exact = f64::MAX;
        for _ in 0..3 {
            gpu.wait().unwrap();
            let t = std::time::Instant::now();
            crate::launch_products(&[(&w, 0, rows)], &xb, 0, n * cols, n, &mut yb).unwrap();
            gpu.wait().unwrap();
            queued_exact = queued_exact.min(t.elapsed().as_secs_f64());
        }
        println!("{dtype:?} queue's exact: {:.2} ms ({:.0} GFLOP/s)", queued_exact * 1e3, flop / queued_exact / 1e9);
        println!(
            "{dtype:?} {rows} x {cols}, {n} tokens: fast {:.2} ms ({:.0} GFLOP/s), exact {:.2} ms ({:.0} GFLOP/s)",
            fast * 1e3,
            flop / fast / 1e9,
            exact * 1e3,
            flop / exact / 1e9
        );
    }
    let x = gpu.vec(&row_values(5, n * 4096, false)).unwrap();
    let out = GpuPacked::q8k(&gpu, n, 4096).unwrap();
    let mut c = gpu.commands().unwrap();
    c.pack_q8k(&x, &out).unwrap();
    println!("pack_q8k of {n} x 4096: {:.3} ms", c.finish().unwrap() * 1e3);
}

#[test]
fn the_queue_runs_kernels_in_order_and_transfers_wait_for_it() {
    let Some(gpu) = gpu() else { return };
    // Uploads and downloads at offsets.
    let values: Vec<f32> = (0..1000).map(|i| i as f32 * 0.5 - 7.0).collect();
    let mut a = gpu.zeroed(4 * 1200).unwrap();
    gpu.upload_f32(&values, &mut a, 100).unwrap();
    let mut back = vec![0.0f32; 1000];
    gpu.download_f32(&a, 100, &mut back).unwrap();
    assert_eq!(back, values);
    let mut head = vec![1.0f32; 100];
    gpu.download_f32(&a, 0, &mut head).unwrap();
    assert!(head.iter().all(|v| *v == 0.0), "a new buffer is zeroed");
    // Copies back and forth, more than a command buffer holds (SUBMIT_EVERY), each depending on the one before: a
    // window of the values walks one element along per round trip.
    let mut b = gpu.zeroed(4 * 1200).unwrap();
    let rounds = 3 * device::SUBMIT_EVERY / 2 + 5;
    for _ in 0..rounds {
        gpu.copy_f32(&a, 100, &mut b, 101, 1000).unwrap();
        gpu.copy_f32(&b, 101, &mut a, 100, 1000).unwrap();
        gpu.copy_f32(&a, 101, &mut b, 0, 999).unwrap();
        gpu.copy_f32(&b, 0, &mut a, 100, 999).unwrap();
    }
    gpu.download_f32(&a, 100, &mut back).unwrap();
    for (i, v) in back[..999 - rounds].iter().enumerate() {
        assert_eq!(*v, values[i + rounds], "element {i} after {rounds} rounds");
    }
    // An upload waits for the kernels queued before it, which read the values it overwrites.
    gpu.upload_f32(&values, &mut a, 0).unwrap();
    gpu.copy_f32(&a, 0, &mut b, 0, 1000).unwrap();
    gpu.upload_f32(&vec![9.0; 1000], &mut a, 0).unwrap();
    gpu.download_f32(&b, 0, &mut back).unwrap();
    assert_eq!(back, values);
    // Clearing.
    gpu.fill_zero_f32(&mut b, 10, 20).unwrap();
    gpu.download_f32(&b, 0, &mut back).unwrap();
    assert!(back[10..30].iter().all(|v| *v == 0.0));
    assert_eq!(back[9], values[9]);
    assert_eq!(back[30], values[30]);
    // Ranges outside a buffer are refused, before anything is queued.
    assert!(matches!(gpu.download_f32(&a, 1100, &mut back), Err(Error::OutOfBounds { .. })));
    assert!(matches!(gpu.copy_f32(&a, 0, &mut b, 201, 1000), Err(Error::OutOfBounds { .. })));
    assert!(matches!(gpu.upload_f32(&values, &mut a, usize::MAX / 2), Err(Error::OutOfBounds { .. })));
    gpu.wait().unwrap();
}

#[test]
fn working_memory_is_reused_and_a_vector_waits_for_the_queue() {
    let Some(gpu) = gpu() else { return };
    let values: Vec<f32> = (0..300).map(|i| i as f32).collect();
    let mut s = gpu.scratch(300).unwrap();
    assert_eq!(s.len(), 1200);
    assert_eq!(s.buffer().len(), pool::size_class(1200));
    gpu.upload_f32(&values, s.buffer_mut(), 0).unwrap();
    drop(s);
    // The same size class comes back with what its last owner left.
    let s = gpu.scratch(290).unwrap();
    let mut back = vec![0.0f32; 300];
    gpu.download_f32(s.buffer(), 0, &mut back).unwrap();
    assert_eq!(back, values, "the buffer given back is handed out again");
    // A vector's values wait for the kernels queued that write it.
    let mut v = gpu.zeros(300).unwrap();
    gpu.copy_f32(s.buffer(), 0, &mut v.buffer, 0, 300).unwrap();
    assert_eq!(v.values(), &values[..]);
    // A batch runs after what the queue holds.
    let mut w = gpu.zeros(300).unwrap();
    gpu.copy_f32(s.buffer(), 0, &mut w.buffer, 0, 300).unwrap();
    let mut commands = gpu.commands().unwrap();
    commands.scale(&w, 2.0).unwrap();
    commands.finish().unwrap();
    let doubled: Vec<f32> = values.iter().map(|v| v * 2.0).collect();
    assert_eq!(w.values(), &doubled[..]);
}

/// `values` in a new buffer from element `at` (the elements before it zero).
fn buffer_at(gpu: &Gpu, values: &[f32], at: usize) -> GpuBuffer {
    let mut b = gpu.zeroed(4 * (at + values.len())).unwrap();
    gpu.upload_f32(values, &mut b, at).unwrap();
    b
}

/// `count` values of `b` from element `at`.
fn values_at(gpu: &Gpu, b: &GpuBuffer, at: usize, count: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; count];
    gpu.download_f32(b, at, &mut out).unwrap();
    out
}

/// The shared definitions' log1p and softplus against tensmath's, through every branch (small arguments, the ln
/// path, 20 and beyond, NaN and infinity).
#[test]
fn log1p_and_softplus_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let source = "kernel void lp(device float* x [[buffer(0)]], device float* out [[buffer(1)]], \
                  constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) { \
                  if (i < n) { out[2 * i] = def_log1p(fabs(x[i])); out[2 * i + 1] = def_softplus(x[i]); } }";
    let lib = gpu.compile(source).unwrap();
    let mut x = row_values(41, 4000, true);
    x.extend([0.0, 1e-30, 0.4142, 0.41422, 19.999, 20.0, 20.001, 1e30, f32::INFINITY, f32::NAN, -1e30]);
    let xb = buffer_at(&gpu, &x, 0);
    let out = gpu.zeroed(8 * x.len()).unwrap();
    // SAFETY: lp(x, out, n): thread i < n reads x[i] and writes out[2 i], out[2 i + 1]; the buffers hold them.
    unsafe {
        gpu.enqueue(
            &lib,
            "lp",
            [x.len().div_ceil(256), 1, 1],
            [256, 1, 1],
            &[(&xb, 0), (&out, 0)],
            &(x.len() as u32).to_le_bytes(),
        )
    }
    .unwrap();
    let got = values_at(&gpu, &out, 0, 2 * x.len());
    let want: Vec<f32> =
        x.iter().flat_map(|&v| [tensmath::math::log1p(v.abs()), tensmath::math::softplus(v)]).collect();
    assert_same("log1p and softplus", &got, &want);
}

/// The norms in tensmath-cuda's shape, at offsets, fused or in parts, against tensmath's `rms_norm`.
#[test]
fn the_norms_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let eps = 1e-6;
    for (rows, width) in [(1, 4096), (3, 100), (5, 31), (2, 2560)] {
        let count = rows * width;
        let x = row_values(width as u64, count, false);
        let m = row_values(width as u64 + 7, count, false);
        let ws: Vec<Vec<f32>> = (0..3).map(|i| row_values(width as u64 + 11 + i, width, false)).collect();
        let w: Vec<GpuVec> = ws.iter().map(|w| gpu.vec(w).unwrap()).collect();
        let norm = |v: &[f32], w: &[f32]| {
            let mut v = v.to_vec();
            tensmath::ops::rms_norm(&mut v, width, eps, w);
            v
        };
        // rms_norm at offsets, and in place.
        let xb = buffer_at(&gpu, &x, 7);
        let mut yb = gpu.zeroed(4 * (count + 3)).unwrap();
        gpu.rms_norm(&xb, 7, &mut yb, 3, &w[0], rows, width, eps).unwrap();
        assert_same("rms_norm", &values_at(&gpu, &yb, 3, count), &norm(&x, &ws[0]));
        let mut xb = buffer_at(&gpu, &x, 5);
        gpu.rms_norm_in_place(&mut xb, 5, &w[1], rows, width, eps).unwrap();
        assert_same("rms_norm_in_place", &values_at(&gpu, &xb, 5, count), &norm(&x, &ws[1]));
        // Two weights, one sum.
        let xb = buffer_at(&gpu, &x, 0);
        let (mut y1, mut y2) = (gpu.zeroed(4 * count).unwrap(), gpu.zeroed(4 * count).unwrap());
        gpu.rms_norm_two(&xb, &mut y1, &w[0], &mut y2, &w[2], rows, width, eps).unwrap();
        assert_same("rms_norm_two 1", &values_at(&gpu, &y1, 0, count), &norm(&x, &ws[0]));
        assert_same("rms_norm_two 2", &values_at(&gpu, &y2, 0, count), &norm(&x, &ws[2]));
        // Parts of different numbers of rows.
        let (mut p0, mut p1) = (buffer_at(&gpu, &x, 0), buffer_at(&gpu, &m[..width], 0));
        gpu.rms_norm_parts(&mut [(&mut p0, rows, &w[0]), (&mut p1, 1, &w[1])], width, eps).unwrap();
        assert_same("rms_norm_parts 0", &values_at(&gpu, &p0, 0, count), &norm(&x, &ws[0]));
        assert_same("rms_norm_parts 1", &values_at(&gpu, &p1, 0, width), &norm(&m[..width], &ws[1]));
        // The pair joined, with and without the norm after.
        for post in [false, true] {
            let mut o = buffer_at(&gpu, &x, 0);
            let mb = buffer_at(&gpu, &m, 0);
            gpu.rms_norm_pair_add(&mut o, &mb, &w[0], &w[1], post.then_some(&w[2]), rows, width, eps).unwrap();
            let (a, b) = (norm(&x, &ws[0]), norm(&m, &ws[1]));
            let mut want: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a + b).collect();
            if post {
                want = norm(&want, &ws[2]);
            }
            assert_same("rms_norm_pair_add", &values_at(&gpu, &o, 0, count), &want);
        }
        // The residual and the norm after it.
        let (mut xb, yb, mut h) = (buffer_at(&gpu, &x, 0), buffer_at(&gpu, &m, 0), gpu.zeroed(4 * count).unwrap());
        gpu.add_rms_norm(&mut xb, &yb, &mut h, &w[0], rows, width, eps).unwrap();
        let sum: Vec<f32> = x.iter().zip(&m).map(|(a, b)| a + b).collect();
        assert_same("add_rms_norm sum", &values_at(&gpu, &xb, 0, count), &sum);
        assert_same("add_rms_norm norm", &values_at(&gpu, &h, 0, count), &norm(&sum, &ws[0]));
    }
    // Groups: rows of 512 in 4 slices of 128, and of 96 in 3 of 32.
    for (rows, width, groups) in [(3, 512, 4), (2, 96, 3)] {
        let x = row_values(groups as u64, rows * width, false);
        let w = row_values(groups as u64 + 1, width, false);
        let slice = width / groups;
        let mut want = x.clone();
        for (k, piece) in want.chunks_mut(slice).enumerate() {
            let part = k % groups;
            tensmath::ops::rms_norm(piece, slice, eps, &w[part * slice..(part + 1) * slice]);
        }
        let (xb, mut yb) = (buffer_at(&gpu, &x, 2), gpu.zeroed(4 * rows * width).unwrap());
        gpu.rms_norm_groups(&xb, 2, &mut yb, 0, &gpu.vec(&w).unwrap(), rows, width, groups, eps).unwrap();
        assert_same("rms_norm_groups", &values_at(&gpu, &yb, 0, rows * width), &want);
    }
}

/// The operations on values one by one, against tensmath's functions (or its arithmetic where it has none).
#[test]
fn the_activations_and_scalings_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let count = 3000;
    let a = row_values(1, count, true);
    let b = row_values(2, count, true);
    let pair = |name: &str, want: Vec<f32>, run: &dyn Fn(&mut GpuBuffer, &GpuBuffer)| {
        let (mut ab, bb) = (buffer_at(&gpu, &a, 9), buffer_at(&gpu, &b, 4));
        run(&mut ab, &bb);
        assert_same(name, &values_at(&gpu, &ab, 9, count), &want);
    };
    pair("add", a.iter().zip(&b).map(|(a, b)| a + b).collect(), &|x, y| gpu.add(x, 9, y, 4, count).unwrap());
    pair("mul", a.iter().zip(&b).map(|(a, b)| a * b).collect(), &|x, y| gpu.mul(x, 9, y, 4, count).unwrap());
    let sig: Vec<f32> = a.iter().zip(&b).map(|(a, b)| a * tensmath::math::sigmoid(*b)).collect();
    pair("sigmoid_mul", sig, &|x, y| gpu.sigmoid_mul(x, 9, y, 4, count).unwrap());
    let mut silu = b.clone();
    tensmath::ops::silu(&mut silu);
    pair("silu_mul", a.iter().zip(&silu).map(|(a, s)| a * s).collect(), &|x, y| {
        gpu.silu_mul(x, 9, y, 4, count).unwrap()
    });
    let mut sw = a.clone();
    tensmath::ops::swiglu(&mut sw, &b);
    pair("gate swiglu", sw, &|x, y| gpu.gate(x, 9, y, 4, count, None).unwrap());
    let mut ge = a.clone();
    tensmath::ops::geglu(&mut ge, &b);
    let k = (2.0 / std::f32::consts::PI).sqrt();
    pair("gate geglu", ge, &|x, y| gpu.gate(x, 9, y, 4, count, Some(k)).unwrap());
    // In place on one buffer.
    let one = |name: &str, want: Vec<f32>, run: &dyn Fn(&mut GpuBuffer)| {
        let mut ab = buffer_at(&gpu, &a, 3);
        run(&mut ab);
        assert_same(name, &values_at(&gpu, &ab, 3, count), &want);
    };
    one("scale", a.iter().map(|v| v * 0.125).collect(), &|x| gpu.scale(x, 3, count, 0.125).unwrap());
    let cap = 30.0f32;
    let capped = a.iter().map(|v| tensmath::math::tanh(v / cap) * cap).collect();
    one("softcap", capped, &|x| gpu.softcap(x, 3, count, cap).unwrap());
    // From element 0.
    let zero = |name: &str, want: Vec<f32>, run: &dyn Fn(&mut GpuBuffer, &GpuBuffer)| {
        let (mut ab, bb) = (buffer_at(&gpu, &a, 0), buffer_at(&gpu, &b, 0));
        run(&mut ab, &bb);
        assert_same(name, &values_at(&gpu, &ab, 0, count), &want);
    };
    for (beta, lb) in [(1.5, 0.0), (2.0, 3.0)] {
        let mut s = a.clone();
        tensmath::ops::situ(&mut s, &b, beta, lb);
        zero("situ", s, &|g, u| gpu.situ(g, u, count, beta, lb).unwrap());
    }
    let mut oai = a.clone();
    tensmath::ops::swiglu_oai(&mut oai, &b);
    zero("swiglu_oai", oai, &|g, u| gpu.swiglu_oai(g, u, count, None).unwrap());
    // With experts' biases: rows of 100, expert ids[r] of 4.
    let width = 100;
    let ids: Vec<u32> = (0..count / width).map(|r| (r * 7 % 4) as u32).collect();
    let (gbias, ubias) = (row_values(5, 4 * width, false), row_values(6, 4 * width, false));
    let biased = |v: &[f32], bias: &[f32]| -> Vec<f32> {
        v.iter().enumerate().map(|(i, x)| x + bias[ids[i / width] as usize * width + i % width]).collect()
    };
    let mut oai = biased(&a, &gbias);
    tensmath::ops::swiglu_oai(&mut oai, &biased(&b, &ubias));
    let mut idb = gpu.zeroed(4 * ids.len()).unwrap();
    let id_bytes: Vec<u8> = ids.iter().flat_map(|i| i.to_le_bytes()).collect();
    gpu.upload_bytes(&id_bytes, &mut idb, 0).unwrap();
    let (gv, uv) = (gpu.vec(&gbias).unwrap(), gpu.vec(&ubias).unwrap());
    zero("swiglu_oai biased", oai, &|g, u| gpu.swiglu_oai(g, u, count, Some((&idb, &gv, &uv, width))).unwrap());
    // Scaled rows.
    let w = row_values(8, width, false);
    let want = a.iter().enumerate().map(|(i, v)| v * 0.5 * w[i % width]).collect();
    let wv = gpu.vec(&w).unwrap();
    zero("scale_rows", want, &|x, _| gpu.scale_rows(x, &wv, width, 0.5, count).unwrap());
}

/// RoPE, l2 norms, finishing products, reshaping columns, half-precision stores and the Hadamard rotation.
#[test]
fn the_layout_operations_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    // RoPE of Q and of K, at offsets, against rope_apply with the same table.
    let (n, hq, hk, d, n_rot) = (3, 4, 2, 64, 48);
    for neox in [false, true] {
        let table = row_values(1, n * n_rot, false);
        let (q, k) = (row_values(2, n * hq * d, false), row_values(3, n * hk * d, false));
        let rotate = |x: &[f32], heads: usize| {
            let mut x = x.to_vec();
            for t in 0..n {
                let row = &mut x[t * heads * d..(t + 1) * heads * d];
                tensmath::ops::rope_apply(row, &table[t * n_rot..(t + 1) * n_rot], heads, d, n_rot, neox);
            }
            x
        };
        let cs = buffer_at(&gpu, &table, 5);
        let mut qb = buffer_at(&gpu, &q, 2);
        gpu.rope(&mut qb, 2, &cs, 5, n, hq, d, n_rot, neox).unwrap();
        assert_same("rope", &values_at(&gpu, &qb, 2, q.len()), &rotate(&q, hq));
        let (mut qb, mut kb) = (buffer_at(&gpu, &q, 0), buffer_at(&gpu, &k, 0));
        gpu.rope_qk(&mut qb, &mut kb, &cs, 5, n, hq, hk, d, n_rot, neox).unwrap();
        assert_same("rope_qk q", &values_at(&gpu, &qb, 0, q.len()), &rotate(&q, hq));
        assert_same("rope_qk k", &values_at(&gpu, &kb, 0, k.len()), &rotate(&k, hk));
    }
    // l2 norms of heads within tokens' rows (a stride wider than the heads).
    let (n, heads, width, stride) = (3, 4, 70, 300);
    let x = row_values(4, (n - 1) * stride + heads * width + 10, false);
    let mut want = x.clone();
    for t in 0..n {
        tensmath::ops::l2_norm(&mut want[t * stride + 1..t * stride + 1 + heads * width], width, 1e-6);
    }
    let mut xb = buffer_at(&gpu, &x, 0);
    gpu.l2_norm_rows(&mut xb, 1, n, heads, width, stride, 1e-6).unwrap();
    assert_same("l2_norm_rows", &values_at(&gpu, &xb, 0, x.len()), &want);
    // Finishing products: weight rows' values together into tokens' rows, plain and affine with a bias.
    let (n, out, first, stride) = (37, 70, 5, 80);
    let src = row_values(5, (first + out) * n, false);
    let bias = row_values(6, first + out + 3, false);
    for (affine, with_bias, scale) in [(false, false, 1.0f32), (true, false, 1.0), (true, true, 0.3)] {
        let mut want = vec![0.0f32; (n - 1) * stride + out];
        for t in 0..n {
            for o in 0..out {
                let mut v = src[(first + o) * n + t];
                if affine {
                    v = v * scale + if with_bias { bias[first + o] } else { 0.0 };
                }
                want[t * stride + o] = v;
            }
        }
        let sb = buffer_at(&gpu, &src, 0);
        let bv = gpu.vec(&bias).unwrap();
        let mut dst = gpu.zeroed(4 * (want.len() + 2)).unwrap();
        gpu.finish(&sb, 0, &mut dst, 2, with_bias.then_some(&bv), n, out, first, stride, affine, scale).unwrap();
        assert_same("finish", &values_at(&gpu, &dst, 2, want.len()), &want);
    }
    // Columns: rows of 50 from rows of 40 (each source row twice), with and without the padding.
    let (src_stride, src_col, src_div, dst_stride, dst_col, width, rows) = (40usize, 3, 2, 50, 10, 20, 7usize);
    let src = row_values(7, rows.div_ceil(src_div) * src_stride, false);
    for pad in [false, true] {
        let mut want = vec![1.0f32; rows * dst_stride];
        for r in 0..rows {
            for j in 0..dst_stride - dst_col {
                if j < width {
                    want[r * dst_stride + dst_col + j] = src[(r / src_div) * src_stride + src_col + j];
                } else if pad {
                    want[r * dst_stride + dst_col + j] = 0.0;
                }
            }
        }
        let sb = buffer_at(&gpu, &src, 0);
        let mut db = buffer_at(&gpu, &vec![1.0f32; rows * dst_stride], 0);
        gpu.copy_cols(&sb, src_stride, src_col, src_div, &mut db, dst_stride, dst_col, width, rows, pad).unwrap();
        assert_same("copy_cols", &values_at(&gpu, &db, 0, want.len()), &want);
    }
    // Half-precision stores, through every kind of value (subnormal, too large, NaN, ties).
    let mut v = row_values(8, 1000, true);
    v.extend([65504.0, 65520.0, 1e-8, 6.1e-5, 5.96e-8, 2.98e-8, f32::INFINITY, -0.0, 1.0 + 1.0 / 2048.0]);
    let want: Vec<u16> = v.iter().map(|x| tensmath::dtype::f32_to_f16_bits(*x)).collect();
    let halves = |b: &GpuBuffer, at: usize| -> Vec<u16> {
        let mut bytes = vec![0u8; 2 * v.len()];
        gpu.download_bytes(b, 2 * at, &mut bytes).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()
    };
    let (kb, vb) = (buffer_at(&gpu, &v, 0), buffer_at(&gpu, &v, 0));
    let mut kd = gpu.zeroed(2 * (v.len() + 6)).unwrap();
    gpu.kv_store(&kb, 0, &mut kd, 6, v.len()).unwrap();
    assert_eq!(halves(&kd, 6), want, "kv_store");
    let mut vd = gpu.zeroed(2 * (v.len() + 6)).unwrap();
    gpu.kv_store2(&kb, &vb, &mut kd, &mut vd, 3, v.len()).unwrap();
    assert_eq!(halves(&kd, 3), want, "kv_store2 k");
    assert_eq!(halves(&vd, 3), want, "kv_store2 v");
    // The Hadamard rotation: the scale first, then the butterflies of span 1, 2, 4, ...
    for n in [8usize, 32, 128, 1024] {
        let x = row_values(n as u64, 3 * n, false);
        let mut want = x.clone();
        for chunk in want.chunks_mut(n) {
            let scale = 1.0f32 / (n as f32).sqrt();
            chunk.iter_mut().for_each(|v| *v *= scale);
            let mut span = 1;
            while span < n {
                for i in 0..n {
                    if i & span == 0 {
                        let (u, w) = (chunk[i], chunk[i + span]);
                        chunk[i] = u + w;
                        chunk[i + span] = u - w;
                    }
                }
                span *= 2;
            }
        }
        let mut xb = buffer_at(&gpu, &x, 4);
        gpu.fwht(&mut xb, 4, 3 * n, n).unwrap();
        assert_same("fwht", &values_at(&gpu, &xb, 4, 3 * n), &want);
    }
}

/// Weights of `dtype`, `rows` rows of `cols` values, on the GPU and as tensmath's stored rows (the same bytes).
fn matrix(gpu: &Arc<Gpu>, dtype: DTypeId, rows: usize, cols: usize, seed: u64) -> (GpuWeights, Vec<u8>, usize) {
    let (unit_bytes, unit_values) = unit(dtype);
    let row_bytes = cols / unit_values * unit_bytes;
    let mut bytes = noise(seed * 131 + dtype as u64, rows * row_bytes);
    tame_scales(dtype, &mut bytes);
    (GpuWeights::upload(gpu, dtype, &bytes, row_bytes, cols).unwrap().unwrap(), bytes, row_bytes)
}

/// `want` (a weight row's n values together, rows `first ..`) laid out a token's row at a time, `stride` apart, with
/// the affine step `v * scale + bias[first + r]` when asked.
fn laid_out(want: &[f32], n: usize, first: usize, stride: usize, affine: Option<(&[f32], f32)>) -> Vec<f32> {
    let rows = want.len() / n;
    let mut out = vec![0.0f32; (n - 1) * stride + rows];
    for r in 0..rows {
        for t in 0..n {
            let v = want[r * n + t];
            out[t * stride + r] = match affine {
                Some((bias, scale)) => v * scale + bias[first + r],
                None => v,
            };
        }
    }
    out
}

/// The products in tensmath-cuda's shape: one token written where asked with its affine step, several parts, many
/// tokens a weight row at a time and laid out by `finish_rows`, exact and fast (and the fast mode's rewritten input
/// for formats without fast kernels), against tensmath's `products`.
#[test]
fn the_products_in_tensmath_cudas_shape_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let (rows, scale) = (45, 0.3f32);
    for &dtype in FORMATS {
        let cols = if unit(dtype).1 == 1 { 300 } else { 1024 };
        let (w, bytes, row_bytes) = matrix(&gpu, dtype, rows, cols, 1);
        let (w2, bytes2, _) = matrix(&gpu, dtype, 20, cols, 2);
        let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
        let stored2 = StoredRows::new(dtype, &bytes2, row_bytes, cols);
        let bias = row_values(3, rows, false);
        let bias_v = gpu.vec(&bias).unwrap();
        for precision in [Precision::Exact, Precision::Fast] {
            let what = format!("{dtype:?} {precision:?}");
            let fast = precision == Precision::Fast;
            // One token, rows 4 .. 34, into dst from element 6, with and without the affine step. Its first values
            // lie exactly between two bfloat16 values (the rounding of BF16 weights' input breaks the tie to even).
            let mut x = row_values(cols as u64, cols, false);
            x[..4].copy_from_slice(&[1.0 + 1.0 / 256.0, -(1.0 + 3.0 / 256.0), 0.5 + 1.0 / 512.0, 3.0 + 3.0 / 128.0]);
            let xb = buffer_at(&gpu, &x, 5);
            let want = products(&x, 1, &stored, precision, 4, 30).unwrap();
            let packing = w.fast_packing().filter(|_| fast);
            let packed = packing.map(|p| gpu.pack(&xb, 5, 1, cols, p).unwrap());
            let rewritten = w.fast_rewrite().filter(|_| fast).map(|r| gpu.rewrite(&xb, 5, 1, cols, r).unwrap());
            for affine in [false, true] {
                let mut dst = gpu.zeroed(4 * 40).unwrap();
                let b = affine.then_some(&bias_v);
                match (&packed, &rewritten) {
                    (Some(p), _) => gpu.product_fast_into(&w, 4, 30, p, &mut dst, 6, b, affine, scale).unwrap(),
                    (None, Some(r)) => {
                        gpu.product_one_into(&w, 4, 30, r.buffer(), 0, &mut dst, 6, b, affine, scale).unwrap()
                    }
                    (None, None) => gpu.product_one_into(&w, 4, 30, &xb, 5, &mut dst, 6, b, affine, scale).unwrap(),
                }
                let want = laid_out(&want, 1, 4, 1, affine.then_some((&bias[..], scale)));
                assert_same(&format!("{what} one token affine {affine}"), &values_at(&gpu, &dst, 6, 30), &want);
            }
            // Two parts of one token.
            let (mut d1, mut d2) = (gpu.zeroed(4 * rows).unwrap(), gpu.zeroed(4 * 20).unwrap());
            let mut parts = [
                OnePart {
                    weights: &w,
                    first_row: 0,
                    rows,
                    dst: &mut d1,
                    dst_at: 0,
                    bias: Some(&bias_v),
                    affine: true,
                    scale,
                },
                OnePart {
                    weights: &w2,
                    first_row: 0,
                    rows: 20,
                    dst: &mut d2,
                    dst_at: 0,
                    bias: None,
                    affine: false,
                    scale,
                },
            ];
            let done = match (&packed, &rewritten) {
                (Some(p), _) => gpu.product_fast_parts(&mut parts, p).unwrap(),
                (None, Some(r)) => gpu.product_one_parts(&mut parts, r.buffer(), 0).unwrap(),
                (None, None) => gpu.product_one_parts(&mut parts, &xb, 5).unwrap(),
            };
            assert!(done);
            let want1 = laid_out(&products(&x, 1, &stored, precision, 0, rows).unwrap(), 1, 0, 1, Some((&bias, scale)));
            let want2 = products(&x, 1, &stored2, precision, 0, 20).unwrap();
            assert_same(&format!("{what} part 1"), &values_at(&gpu, &d1, 0, rows), &want1);
            assert_same(&format!("{what} part 2"), &values_at(&gpu, &d2, 0, 20), &want2);
            // Many tokens: both matrices a weight row at a time (on the CPU's values, through products_of), and laid
            // out with a stride and the affine step (the fast mode's laid-out products).
            for n in [2, 7, 20, 45] {
                let x = row_values(n as u64 + 9, n * cols, false);
                let want_a = products(&x, n, &stored, precision, 2, 40).unwrap();
                let want_b = products(&x, n, &stored2, precision, 0, 20).unwrap();
                let got = products_of(&[(&w, 2, 40), (&w2, 0, 20)], &x, n, precision).unwrap();
                assert_same(&format!("{what} products_of n {n}"), &got, &[want_a.clone(), want_b].concat());
                if let Some(p) = packing {
                    let xb = buffer_at(&gpu, &x, 0);
                    let packed = gpu.pack(&xb, 0, n, cols, p).unwrap();
                    let stride = 50;
                    let mut dst = gpu.zeroed(4 * ((n - 1) * stride + 40)).unwrap();
                    let laid = Laid { at: 0, stride, bias: Some(&bias_v), affine: true, scale };
                    gpu.product_mma_laid(&w, 2, 40, &packed, &mut dst, laid).unwrap();
                    let want = laid_out(&want_a, n, 2, stride, Some((&bias, scale)));
                    let got = values_at(&gpu, &dst, 0, want.len());
                    for t in 0..n {
                        let row = t * stride..t * stride + 40;
                        assert_same(&format!("{what} laid n {n} token {t}"), &got[row.clone()], &want[row]);
                    }
                }
            }
        }
    }
    // The legacy formats' many-token fast products at widths that are not whole steps of eight blocks (the matrix
    // units' last step holds fewer), with a partial tile of rows and of tokens.
    for dtype in [
        DTypeId::GgmlQ8_0,
        DTypeId::GgmlQ4_0,
        DTypeId::GgmlQ5_0,
        DTypeId::GgmlIq4Nl,
        DTypeId::GgmlMxfp4,
        DTypeId::GgmlQ2_0,
    ] {
        // Q2_0's blocks hold 64 values.
        for cols in if dtype == DTypeId::GgmlQ2_0 { [64, 192, 320] } else { [96, 160, 288] } {
            let (w, bytes, row_bytes) = matrix(&gpu, dtype, 70, cols, 6);
            let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
            let x = row_values(cols as u64 + 1, 20 * cols, false);
            let want = products(&x, 20, &stored, Precision::Fast, 0, 70).unwrap();
            let got = products_of(&[(&w, 0, 70)], &x, 20, Precision::Fast).unwrap();
            assert_same(&format!("{dtype:?} cols {cols} fast, 20 tokens"), &got, &want);
        }
    }
    // Exact products of many tokens from an offset, by launch_products.
    let (w, bytes, row_bytes) = matrix(&gpu, DTypeId::GgmlQ6K, 30, 512, 4);
    let stored = StoredRows::new(DTypeId::GgmlQ6K, &bytes, row_bytes, 512);
    let x = row_values(77, 3 * 512, false);
    let xb = buffer_at(&gpu, &x, 11);
    let mut y = gpu.zeroed(4 * 3 * 30).unwrap();
    launch_products(&[(&w, 0, 30)], &xb, 11, 3 * 512, 3, &mut y).unwrap();
    let want = products(&x, 3, &stored, Precision::Exact, 0, 30).unwrap();
    assert_same("launch_products", &values_at(&gpu, &y, 0, 90), &want);
    // swiglu_packed: the gated values packed (g left as it was), against the CPU's products of swiglu's values.
    let (w, bytes, row_bytes) = matrix(&gpu, DTypeId::GgmlQ4K, 16, 512, 5);
    let stored = StoredRows::new(DTypeId::GgmlQ4K, &bytes, row_bytes, 512);
    let (g, u) = (row_values(81, 3 * 512, true), row_values(82, 3 * 512, false));
    let mut gated = g.clone();
    tensmath::ops::swiglu(&mut gated, &u);
    let want = products(&gated, 3, &stored, Precision::Fast, 0, 16).unwrap();
    let (gb, ub) = (buffer_at(&gpu, &g, 2), buffer_at(&gpu, &u, 1));
    let packed = gpu.swiglu_packed(&gb, 2, &ub, 1, 3, 512, Packing::Q8K).unwrap();
    let mut y = gpu.zeroed(4 * 48).unwrap();
    gpu.products_fast(&[(&w, 0, 16)], &packed, &mut y).unwrap();
    assert_same("swiglu_packed", &values_at(&gpu, &y, 0, 48), &want);
    assert_same("swiglu_packed leaves g", &values_at(&gpu, &gb, 2, 3 * 512), &g);
}

/// Not a check: what the SIMD-group matrices do that Apple does not document, which a kernel may rely on only once
/// measured (`cargo test --release -- --ignored --nocapture probe_simdgroup_matrices`): which two elements of an 8x8
/// matrix each lane holds (`thread_elements`), and whether half inputs are multiplied and added exactly in a float32
/// accumulator (products up to 945 x 127 and sums near 2^24, as a Q4_K kernel's would be).
#[test]
#[ignore]
fn probe_simdgroup_matrices() {
    let Some(gpu) = gpu() else { return };
    let source = r#"
#include <metal_simdgroup_matrix>
kernel void layout(device float* out [[buffer(0)]], constant uint& unused [[buffer(1)]],
                   uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float m[64];
    m[lane] = float(lane);
    m[lane + 32] = float(lane + 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 a;
    simdgroup_load(a, m, 8);
    auto e = a.thread_elements();
    out[2 * lane] = e[0];
    out[2 * lane + 1] = e[1];
}
// C = A x B with A 8 x K (halves), B K x 8 (halves), K = 128, accumulated in float32; out the 64 values.
kernel void mixed(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]], device float* out [[buffer(2)]],
                  constant uint& unused [[buffer(3)]], uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint k = 0; k < 128; k += 8) {
        simdgroup_half8x8 ma, mb;
        simdgroup_load(ma, a + k, 128);
        simdgroup_load(mb, b + k * 8, 8);
        simdgroup_multiply_accumulate(c, ma, mb, c);
    }
    simdgroup_store(c, out, 8);
}
"#;
    let lib = gpu.compile(source).unwrap();
    let out = gpu.zeroed(4 * 64).unwrap();
    // SAFETY: layout(out, unused): one SIMD group writes out[0 .. 64], which holds 64 floats.
    unsafe { gpu.enqueue(&lib, "layout", [1, 1, 1], [32, 1, 1], &[(&out, 0)], &0u32.to_le_bytes()) }.unwrap();
    let mut v = vec![0.0f32; 64];
    gpu.download_f32(&out, 0, &mut v).unwrap();
    for lane in 0..32 {
        let (e0, e1) = (v[2 * lane] as usize, v[2 * lane + 1] as usize);
        println!("lane {lane:2}: ({}, {}) ({}, {})", e0 / 8, e0 % 8, e1 / 8, e1 % 8);
    }
    // Mixed precision: integer inputs, exact sums wanted. Rows of A: codes times scales up to 945, and B: -127..127.
    let mut state = 7u64;
    let mut next = |m: i32| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % (2 * m as u64 + 1)) as i32 - m
    };
    let mut worst = 0i64;
    let mut wrong = 0;
    for case in 0..50 {
        let (a, b): (Vec<i32>, Vec<i32>) = if case < 2 {
            // The extreme: every product 945 x 127 (or its negative), sums of 128 of them, 15,361,920.
            (vec![945; 8 * 128], (0..128 * 8).map(|i| if case == 0 || i % 3 > 0 { 127 } else { -127 }).collect())
        } else {
            ((0..8 * 128).map(|_| next(945)).collect(), (0..128 * 8).map(|_| next(127)).collect())
        };
        let halves = |v: &[i32]| -> Vec<u8> {
            v.iter().flat_map(|&x| half::f16::from_f32(x as f32).to_bits().to_le_bytes()).collect()
        };
        let (mut ab, mut bb) = (gpu.zeroed(2 * a.len()).unwrap(), gpu.zeroed(2 * b.len()).unwrap());
        gpu.upload_bytes(&halves(&a), &mut ab, 0).unwrap();
        gpu.upload_bytes(&halves(&b), &mut bb, 0).unwrap();
        // SAFETY: mixed(a, b, out, unused): one SIMD group reads 8 x 128 halves of a and 128 x 8 of b and writes 64
        // floats of out; the buffers hold them.
        unsafe { gpu.enqueue(&lib, "mixed", [1, 1, 1], [32, 1, 1], &[(&ab, 0), (&bb, 0), (&out, 0)], &[0; 4]) }
            .unwrap();
        gpu.download_f32(&out, 0, &mut v).unwrap();
        for r in 0..8 {
            for c in 0..8 {
                let want: i64 = (0..128).map(|k| a[r * 128 + k] as i64 * b[k * 8 + c] as i64).sum();
                worst = worst.max(want.abs());
                if v[r * 8 + c] as f64 != want as f64 {
                    wrong += 1;
                }
            }
        }
    }
    println!("mixed half x half into float32: {wrong} of {} sums wrong (largest {worst})", 50 * 64);
}

/// Not a check: Metal 4's tensor operations on this GPU (`cargo test --release -- --ignored --nocapture
/// probe_tensor_ops`): an int8 x int8 product into int32 through `matmul2d` (64 rows x 32 tokens x K 32, as a Q4_K
/// kernel's sub-block would be), against the integer sums, which coordinates `get_multidimensional_index` gives, and
/// its rate on a prompt's sizes (every row and token tile of 14336 x 4096 by 512 tokens, K in steps of 32).
#[test]
#[ignore]
fn probe_tensor_ops() {
    let Some(gpu) = gpu() else { return };
    let source = r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

// c[m * 32 + n] = sum over k of a[m * K + k] * b[n * K + k], rows m of tile tg.x, tokens n of tile tg.y, K = shape.
kernel void probe_mm(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]], device int* c [[buffer(2)]],
                     constant uint4& shape [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                     ushort tid [[thread_index_in_threadgroup]]) {
    uint K = shape.x, n = shape.z;
    threadgroup int8_t ta[64 * 32];
    constexpr auto desc = matmul2d_descriptor(64, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto tA = tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline>(ta, dextents<int32_t, 2>(32, 64));
    int total[16];
    for (uint i = 0; i < 16; i++) total[i] = 0;
    for (uint k0 = 0; k0 < K; k0 += 32) {
        for (uint i = tid; i < 64 * 32; i += 128) ta[i] = a[ulong(tg.x * 64 + i / 32) * K + k0 + i % 32];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
            (device int8_t*)b + ulong(tg.y * 32) * K + k0, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, int(K)}));
        auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int>();
        op.run(tA, tB, cT);
        for (uint16_t i = 0; i < cT.get_capacity(); ++i)
            if (cT.is_valid_element(i)) total[i] += cT[i];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>, int>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            c[ulong(tg.x * 64 + idx[1]) * n + tg.y * 32 + idx[0]] = total[i];
        }
}

// The same product with both operands read from device memory: K whole in one run (`whole`), or in runs of 32.
kernel void probe_direct(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]],
                         device int* c [[buffer(2)]], constant uint4& shape [[buffer(3)]],
                         uint2 tg [[threadgroup_position_in_grid]]) {
    uint K = shape.x, n = shape.z, whole = shape.w;
    auto tA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t*)a + ulong(tg.x * 64) * K, dextents<int32_t, 2>(int(K), 64), array<int32_t, 2>({1, int(K)}));
    auto tB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
        (device int8_t*)b + ulong(tg.y * 32) * K, dextents<int32_t, 2>(int(K), 32), array<int32_t, 2>({1, int(K)}));
    constexpr auto desc = matmul2d_descriptor(64, 32, static_cast<int>(dynamic_extent), false, true, false,
                                              matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cT = op.get_destination_cooperative_tensor<decltype(tA), decltype(tB), int>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = 0;
    if (whole != 0) {
        op.run(tA, tB, cT);
    } else {
        for (uint k0 = 0; k0 < K; k0 += 32) {
            auto sA = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                (device int8_t*)a + ulong(tg.x * 64) * K + k0, dextents<int32_t, 2>(32, 64), array<int32_t, 2>({1, int(K)}));
            auto sB = tensor<device int8_t, dextents<int32_t, 2>, tensor_inline>(
                (device int8_t*)b + ulong(tg.y * 32) * K + k0, dextents<int32_t, 2>(32, 32), array<int32_t, 2>({1, int(K)}));
            op.run(sA, sB, cT);
        }
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            c[ulong(tg.x * 64 + idx[1]) * n + tg.y * 32 + idx[0]] = cT[i];
        }
}
"#;
    let lib = match gpu.compile_tensors(source) {
        Ok(lib) => lib,
        Err(e) => panic!("{e}"),
    };
    let mut state = 11u64;
    let mut next = |m: i32| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % (2 * m as u64 + 1)) as i32 - m
    };
    for (rows, n, k) in [(64usize, 32usize, 64usize), (14336, 512, 4096)] {
        let a: Vec<i8> = (0..rows * k).map(|_| next(127) as i8).collect();
        let b: Vec<i8> = (0..n * k).map(|_| next(127) as i8).collect();
        let bytes = |v: &[i8]| -> Vec<u8> { v.iter().map(|x| *x as u8).collect() };
        let (mut ab, mut bb) = (gpu.zeroed(a.len()).unwrap(), gpu.zeroed(b.len()).unwrap());
        gpu.upload_bytes(&bytes(&a), &mut ab, 0).unwrap();
        gpu.upload_bytes(&bytes(&b), &mut bb, 0).unwrap();
        let out = gpu.zeroed(4 * rows * n).unwrap();
        let shape: Vec<u8> = [k as u32, rows as u32, n as u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            // SAFETY: probe_mm(a, b, c, shape), grid (rows / 64, n / 32) of 128 threads: it reads rows x K of a and n x K
            // of b and writes rows x n ints of c; the buffers hold them (rows and n whole tiles).
            unsafe {
                gpu.enqueue(
                    &lib,
                    "probe_mm",
                    [rows / 64, n / 32, 1],
                    [128, 1, 1],
                    &[(&ab, 0), (&bb, 0), (&out, 0)],
                    &shape,
                )
            }
            .unwrap();
            gpu.wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        let mut got = vec![0u8; 4 * rows * n];
        gpu.download_bytes(&out, 0, &mut got).unwrap();
        let got: Vec<i32> = got.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
        let mut wrong = 0;
        let check = if rows == 64 { rows } else { 3 };
        for m in (0..rows).step_by(rows / check) {
            for t in 0..n {
                let want: i32 = (0..k).map(|j| a[m * k + j] as i32 * b[t * k + j] as i32).sum();
                if got[m * n + t] != want {
                    wrong += 1;
                }
            }
        }
        for whole in [1u32, 0] {
            let shape: Vec<u8> =
                [k as u32, rows as u32, n as u32, whole].iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut direct = f64::MAX;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                // SAFETY: probe_direct(a, b, c, shape): as probe_mm, the operands read through tensors of their extents.
                unsafe {
                    gpu.enqueue(
                        &lib,
                        "probe_direct",
                        [rows / 64, n / 32, 1],
                        [128, 1, 1],
                        &[(&ab, 0), (&bb, 0), (&out, 0)],
                        &shape,
                    )
                }
                .unwrap();
                gpu.wait().unwrap();
                direct = direct.min(t.elapsed().as_secs_f64());
            }
            println!(
                "  both from device memory, K {}: {:.2} ms ({:.0} GOP/s)",
                if whole == 1 { "whole" } else { "in 32s" },
                direct * 1e3,
                2.0 * (rows * n * k) as f64 / direct / 1e9
            );
        }
        println!(
            "int8 tensor matmul {rows} x {n} x {k}: {wrong} wrong of {} checked; {:.2} ms ({:.0} GOP/s, with a wait)",
            check * n,
            best * 1e3,
            2.0 * (rows * n * k) as f64 / best / 1e9
        );
    }
}

/// A mixture's experts' products, one token (three slots) and a prompt (three runs), exact and fast, against tensmath's
/// products of each chosen expert's rows with the affine step `v * scale + 0`.
#[test]
fn the_experts_products_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let (n_expert, expert_rows, row_offset, rows) = (4, 40, 8, 24);
    let ids: Vec<u32> = vec![2, 0, 3];
    let scales = vec![0.5f32, 1.5, 2.0, 0.3];
    let scales_v = gpu.vec(&scales).unwrap();
    let u32s = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|i| i.to_le_bytes()).collect() };
    let mut idb = gpu.zeroed(4 * (2 + ids.len())).unwrap();
    gpu.upload_bytes(&u32s(&ids), &mut idb, 8).unwrap();
    let runs: Vec<(usize, usize, usize)> = vec![(1, 0, 5), (3, 5, 9), (0, 14, 2)];
    let table: Vec<u32> = runs.iter().flat_map(|&(e, f, m)| [e as u32, f as u32, m as u32]).collect();
    let mut tb = gpu.zeroed(4 * (3 + table.len())).unwrap();
    gpu.upload_bytes(&u32s(&table), &mut tb, 12).unwrap();
    for dtype in [
        DTypeId::GgmlQ4K,
        DTypeId::GgmlQ8_0,
        DTypeId::Float16,
        DTypeId::GgmlQ2K,
        DTypeId::GgmlQ3K,
        DTypeId::GgmlIq4Xs,
        DTypeId::GgmlIq4Nl,
        DTypeId::GgmlMxfp4,
        DTypeId::GgmlIq2Xxs,
        DTypeId::GgmlIq1M,
        DTypeId::GgmlTq1_0,
        DTypeId::GgmlQ4_1,
        DTypeId::GgmlNvfp4,
        DTypeId::GgmlQ1_0,
        DTypeId::GgmlQ2_0,
    ] {
        let cols = 512;
        let (w, bytes, row_bytes) = matrix(&gpu, dtype, n_expert * expert_rows, cols, 9);
        let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
        for precision in [Precision::Exact, Precision::Fast] {
            let fast = precision == Precision::Fast;
            if fast && w.fast_packing().is_none() {
                continue;
            }
            let what = format!("{dtype:?} {precision:?}");
            // One token: three slots, the input rows at element 5 on, cols apart.
            let x = row_values(cols as u64 + 3, ids.len() * cols, false);
            let xb = buffer_at(&gpu, &x, 5);
            for affine in [false, true] {
                let mut want = Vec::new();
                for (s, &e) in ids.iter().enumerate() {
                    let first = e as usize * expert_rows + row_offset;
                    let v = products(&x[s * cols..(s + 1) * cols], 1, &stored, precision, first, rows).unwrap();
                    want.extend(v.iter().map(|&v| if affine { v * scales[e as usize] + 0.0 } else { v }));
                }
                let mut dst = gpu.zeroed(4 * (4 + ids.len() * rows)).unwrap();
                let sc = affine.then_some(&scales_v);
                if fast {
                    let packing = w.fast_packing().unwrap();
                    let packed = gpu.pack(&xb, 5, ids.len(), cols, packing).unwrap();
                    gpu.product_fast_moe(
                        &w,
                        n_expert,
                        expert_rows,
                        row_offset,
                        rows,
                        &idb,
                        2,
                        3,
                        &packed,
                        true,
                        &mut dst,
                        4,
                        sc,
                        affine,
                    )
                    .unwrap();
                    assert_same(
                        &format!("{what} one token, a packed row a slot"),
                        &values_at(&gpu, &dst, 4, want.len()),
                        &want,
                    );
                    // One packed row for every slot: each slot's expert with the first row.
                    let one = gpu.pack(&xb, 5, 1, cols, packing).unwrap();
                    let mut shared = Vec::new();
                    for &e in &ids {
                        let first = e as usize * expert_rows + row_offset;
                        let v = products(&x[..cols], 1, &stored, precision, first, rows).unwrap();
                        shared.extend(v.iter().map(|&v| if affine { v * scales[e as usize] + 0.0 } else { v }));
                    }
                    gpu.product_fast_moe(
                        &w,
                        n_expert,
                        expert_rows,
                        row_offset,
                        rows,
                        &idb,
                        2,
                        3,
                        &one,
                        false,
                        &mut dst,
                        4,
                        sc,
                        affine,
                    )
                    .unwrap();
                    assert_same(
                        &format!("{what} one token, one packed row"),
                        &values_at(&gpu, &dst, 4, shared.len()),
                        &shared,
                    );
                } else {
                    gpu.product_one_moe(
                        &w,
                        n_expert,
                        expert_rows,
                        row_offset,
                        rows,
                        &idb,
                        2,
                        3,
                        &xb,
                        5,
                        cols,
                        &mut dst,
                        4,
                        sc,
                        affine,
                    )
                    .unwrap();
                    assert_same(&format!("{what} one token"), &values_at(&gpu, &dst, 4, want.len()), &want);
                }
            }
            // A prompt: 16 token rows in runs, the products laid out token by token, rows of 30.
            let ld = 30;
            let x = row_values(cols as u64 + 4, 16 * cols, false);
            let xb = buffer_at(&gpu, &x, 0);
            let mut want = vec![-1.0f32; 16 * ld];
            for &(e, first, m) in &runs {
                let start = e * expert_rows + row_offset;
                let v = products(&x[first * cols..(first + m) * cols], m, &stored, precision, start, rows).unwrap();
                for r in 0..rows {
                    for t in 0..m {
                        want[(first + t) * ld + r] = v[r * m + t] * scales[e] + 0.0;
                    }
                }
            }
            let mut dst = buffer_at(&gpu, &vec![-1.0f32; 16 * ld], 0);
            if fast {
                let packed = gpu.pack(&xb, 0, 16, cols, w.fast_packing().unwrap()).unwrap();
                gpu.products_moe_fast(
                    &w,
                    n_expert,
                    expert_rows,
                    row_offset,
                    rows,
                    &runs,
                    &tb,
                    3,
                    &packed,
                    &mut dst,
                    ld,
                    Some(&scales_v),
                    true,
                )
                .unwrap();
            } else {
                gpu.products_moe_exact(
                    &w,
                    n_expert,
                    expert_rows,
                    row_offset,
                    rows,
                    &runs,
                    &tb,
                    3,
                    &xb,
                    &mut dst,
                    ld,
                    Some(&scales_v),
                    true,
                )
                .unwrap();
            }
            assert_same(&format!("{what} a prompt's runs"), &values_at(&gpu, &dst, 0, want.len()), &want);
        }
    }
}

/// A prompt's experts on the matrix units (`tensor_moe_<format>`, where the GPU has them): several row tiles, a partial
/// one, runs longer than a token tile and shorter, against tensmath's fast products with `v * scale + 0`.
#[test]
fn a_prompts_experts_on_the_matrix_units_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let (n_expert, expert_rows, row_offset, rows, ld) = (3, 160, 16, 130, 136);
    let scales = vec![0.75f32, 1.25, 0.3];
    let scales_v = gpu.vec(&scales).unwrap();
    let runs: Vec<(usize, usize, usize)> = vec![(2, 0, 40), (0, 40, 7), (1, 47, 53)];
    let n = 100;
    let table: Vec<u8> =
        runs.iter().flat_map(|&(e, f, m)| [e as u32, f as u32, m as u32]).flat_map(|v| v.to_le_bytes()).collect();
    let mut tb = gpu.zeroed(table.len()).unwrap();
    gpu.upload_bytes(&table, &mut tb, 0).unwrap();
    for dtype in [
        DTypeId::GgmlQ4K,
        DTypeId::GgmlQ5K,
        DTypeId::GgmlQ6K,
        DTypeId::GgmlQ8_0,
        DTypeId::GgmlMxfp4,
        DTypeId::GgmlQ3K,
        DTypeId::GgmlIq4Xs,
        DTypeId::GgmlQ2K,
        DTypeId::GgmlIq2Xxs,
        DTypeId::GgmlIq2Xs,
        DTypeId::GgmlIq2S,
        DTypeId::GgmlIq3Xxs,
        DTypeId::GgmlIq3S,
        DTypeId::GgmlIq1S,
        DTypeId::GgmlIq1M,
        DTypeId::GgmlTq1_0,
        DTypeId::GgmlTq2_0,
    ] {
        let cols = 512;
        let (w, bytes, row_bytes) = matrix(&gpu, dtype, n_expert * expert_rows, cols, 11);
        assert!(w.grouped_fast());
        let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
        let x = row_values(cols as u64 + 7, n * cols, false);
        let xb = buffer_at(&gpu, &x, 0);
        let mut want = vec![-1.0f32; n * ld];
        for &(e, first, m) in &runs {
            let start = e * expert_rows + row_offset;
            let v = products(&x[first * cols..(first + m) * cols], m, &stored, Precision::Fast, start, rows).unwrap();
            for r in 0..rows {
                for t in 0..m {
                    want[(first + t) * ld + r] = v[r * m + t] * scales[e] + 0.0;
                }
            }
        }
        let mut dst = buffer_at(&gpu, &vec![-1.0f32; n * ld], 0);
        let packed = gpu.pack(&xb, 0, n, cols, w.fast_packing().unwrap()).unwrap();
        gpu.products_moe_fast(
            &w,
            n_expert,
            expert_rows,
            row_offset,
            rows,
            &runs,
            &tb,
            0,
            &packed,
            &mut dst,
            ld,
            Some(&scales_v),
            true,
        )
        .unwrap();
        assert_same(&format!("{dtype:?} a prompt's experts"), &values_at(&gpu, &dst, 0, want.len()), &want);
    }
}

/// Not a check: one token's experts (`product_fast_moe`, 4 of 32 experts of 3,584 rows of 2,048 Q4_K values, as
/// LFM2.5-8B-A1B's gate and up) against the same rows as one dense matrix, 400 calls queued then waited for
/// (`cargo test --release -- --ignored --nocapture measure_one_token_experts`).
#[test]
#[ignore]
fn measure_one_token_experts() {
    let Some(gpu) = gpu() else { return };
    let (n_expert, rows, cols, k) = (32, 3584, 2048, 4);
    let dtype = DTypeId::GgmlQ4K;
    let (w, _, _) = matrix(&gpu, dtype, n_expert * rows, cols, 5);
    let (dense, _, _) = matrix(&gpu, dtype, k * rows, cols, 6);
    let ids: Vec<u8> = [3u32, 17, 9, 28].iter().flat_map(|v| v.to_le_bytes()).collect();
    let mut idb = gpu.zeroed(ids.len()).unwrap();
    gpu.upload_bytes(&ids, &mut idb, 0).unwrap();
    let x = row_values(cols as u64, cols, false);
    let xb = buffer_at(&gpu, &x, 0);
    let packed = gpu.pack(&xb, 0, 1, cols, w.fast_packing().unwrap()).unwrap();
    let mut dst = gpu.zeroed(4 * k * rows).unwrap();
    let bytes = (k * rows * w.row_bytes) as f64;
    for round in 0..3 {
        let started = std::time::Instant::now();
        for _ in 0..400 {
            gpu.product_fast_moe(&w, n_expert, rows, 0, rows, &idb, 0, k, &packed, false, &mut dst, 0, None, false)
                .unwrap();
        }
        gpu.synchronize().unwrap();
        let moe = started.elapsed().as_secs_f64() / 400.0;
        let started = std::time::Instant::now();
        for _ in 0..400 {
            gpu.products_fast(&[(&dense, 0, k * rows)], &packed, &mut dst).unwrap();
        }
        gpu.synchronize().unwrap();
        let one = started.elapsed().as_secs_f64() / 400.0;
        println!(
            "round {round}: experts {:.1} us ({:.0} GB/s), dense {:.1} us ({:.0} GB/s)",
            moe * 1e6,
            bytes / moe / 1e9,
            one * 1e6,
            bytes / one / 1e9
        );
    }
}

/// Not a check: one token's fast product of a 14336 x 4096 matrix in each quantised format, 200 calls queued then
/// waited for, the best of three rounds, and the rate its weights are read at
/// (`cargo test --release -- --ignored --nocapture measure_one_token_formats`).
#[test]
#[ignore]
fn measure_one_token_formats() {
    let Some(gpu) = gpu() else { return };
    let (rows, cols) = (14336, 4096);
    let x = row_values(cols as u64, cols, false);
    let xb = buffer_at(&gpu, &x, 0);
    for dtype in [
        DTypeId::GgmlQ4K,
        DTypeId::GgmlQ5K,
        DTypeId::GgmlQ6K,
        DTypeId::GgmlQ8_0,
        DTypeId::GgmlQ4_0,
        DTypeId::GgmlQ5_0,
        DTypeId::GgmlQ2K,
        DTypeId::GgmlQ3K,
        DTypeId::GgmlIq4Xs,
        DTypeId::GgmlIq4Nl,
        DTypeId::GgmlMxfp4,
        DTypeId::GgmlQ2_0,
    ] {
        let (w, _, row_bytes) = matrix(&gpu, dtype, rows, cols, 3);
        let packed = gpu.pack(&xb, 0, 1, cols, w.fast_packing().unwrap()).unwrap();
        let mut y = gpu.zeroed(4 * rows).unwrap();
        let mut best = f64::MAX;
        for _ in 0..3 {
            gpu.synchronize().unwrap();
            let started = std::time::Instant::now();
            for _ in 0..200 {
                gpu.products_fast(&[(&w, 0, rows)], &packed, &mut y).unwrap();
            }
            gpu.synchronize().unwrap();
            best = best.min(started.elapsed().as_secs_f64() / 200.0);
        }
        println!("{dtype:?}: {:.1} us, {:.0} GB/s", best * 1e6, (rows * row_bytes) as f64 / best / 1e9);
    }
}

/// A prompt's experts, exact, staged (`staged_moe_<format>`): several row tiles and a partial one, runs longer than
/// a threadgroup's 32 tokens and shorter, against tensmath's exact products with `v * scale + 0`.
#[test]
fn a_prompts_exact_experts_are_tensmaths() {
    let Some(gpu) = gpu() else { return };
    let (n_expert, expert_rows, row_offset, rows, ld) = (3, 160, 16, 130, 136);
    let scales = vec![0.75f32, 1.25, 0.3];
    let scales_v = gpu.vec(&scales).unwrap();
    let runs: Vec<(usize, usize, usize)> = vec![(2, 0, 40), (0, 40, 7), (1, 47, 53)];
    let n = 100;
    let table: Vec<u8> =
        runs.iter().flat_map(|&(e, f, m)| [e as u32, f as u32, m as u32]).flat_map(|v| v.to_le_bytes()).collect();
    let mut tb = gpu.zeroed(table.len()).unwrap();
    gpu.upload_bytes(&table, &mut tb, 0).unwrap();
    for dtype in [DTypeId::GgmlQ4K, DTypeId::GgmlQ8_0, DTypeId::Float16, DTypeId::GgmlIq2Xxs, DTypeId::GgmlQ4_1] {
        let cols = 512;
        let (w, bytes, row_bytes) = matrix(&gpu, dtype, n_expert * expert_rows, cols, 13);
        let stored = StoredRows::new(dtype, &bytes, row_bytes, cols);
        let x = row_values(cols as u64 + 9, n * cols, false);
        let xb = buffer_at(&gpu, &x, 0);
        let mut want = vec![-1.0f32; n * ld];
        for &(e, first, m) in &runs {
            let start = e * expert_rows + row_offset;
            let v = products(&x[first * cols..(first + m) * cols], m, &stored, Precision::Exact, start, rows).unwrap();
            for r in 0..rows {
                for t in 0..m {
                    want[(first + t) * ld + r] = v[r * m + t] * scales[e] + 0.0;
                }
            }
        }
        let mut dst = buffer_at(&gpu, &vec![-1.0f32; n * ld], 0);
        gpu.products_moe_exact(
            &w,
            n_expert,
            expert_rows,
            row_offset,
            rows,
            &runs,
            &tb,
            0,
            &xb,
            &mut dst,
            ld,
            Some(&scales_v),
            true,
        )
        .unwrap();
        assert_same(&format!("{dtype:?} a prompt's exact experts"), &values_at(&gpu, &dst, 0, want.len()), &want);
    }
}

/// Not a check: Metal 4's `matmul2d` with half operands into float32 (64 rows x 32 tokens, K in runs of 128), against
/// int8 into int32 in runs of 128 and of 32, on a prompt's sizes (14336 x 4096 by 512 tokens), both operands read from
/// device memory (`cargo test --release -- --ignored --nocapture probe_half_tensor_ops`). Then whether a run of 128
/// of integers below 946 times integers below 128 comes out exact (every partial sum below 2^24).
#[test]
#[ignore]
fn probe_half_tensor_ops() {
    let Some(gpu) = gpu() else { return };
    let source = r#"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <typename E, typename C, uint RUN>
static inline void probe_body(device const E* a, device const E* b, device C* c, uint K, uint n, uint2 tg) {
    constexpr auto desc = matmul2d_descriptor(64, 32, RUN, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    using T = tensor<device E, dextents<int32_t, 2>, tensor_inline>;
    auto cT = op.template get_destination_cooperative_tensor<T, T, C>();
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) cT[i] = C(0);
    for (uint k0 = 0; k0 < K; k0 += RUN) {
        auto sA = T((device E*)a + ulong(tg.x * 64) * K + k0, dextents<int32_t, 2>(RUN, 64), array<int32_t, 2>({1, int(K)}));
        auto sB = T((device E*)b + ulong(tg.y * 32) * K + k0, dextents<int32_t, 2>(RUN, 32), array<int32_t, 2>({1, int(K)}));
        op.run(sA, sB, cT);
    }
    for (uint16_t i = 0; i < cT.get_capacity(); ++i)
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            c[ulong(tg.x * 64 + idx[1]) * n + tg.y * 32 + idx[0]] = cT[i];
        }
}
kernel void probe_half128(device const half* a [[buffer(0)]], device const half* b [[buffer(1)]], device float* c [[buffer(2)]],
                          constant uint4& s [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    probe_body<half, float, 128>(a, b, c, s.x, s.z, tg);
}
kernel void probe_int128(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]], device int* c [[buffer(2)]],
                         constant uint4& s [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    probe_body<int8_t, int, 128>(a, b, c, s.x, s.z, tg);
}
kernel void probe_int32(device const int8_t* a [[buffer(0)]], device const int8_t* b [[buffer(1)]], device int* c [[buffer(2)]],
                        constant uint4& s [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    probe_body<int8_t, int, 32>(a, b, c, s.x, s.z, tg);
}
"#;
    let lib = match gpu.compile_tensors(source) {
        Ok(lib) => lib,
        Err(e) => panic!("{e}"),
    };
    let mut state = 17u64;
    let mut next = |m: i32| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 33) % (2 * m as u64 + 1)) as i32 - m
    };
    let time = |name: &'static str, a: &GpuBuffer, b: &GpuBuffer, out: &GpuBuffer, rows: usize, n: usize, k: usize| {
        let shape: Vec<u8> = [k as u32, rows as u32, n as u32, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut best = f64::MAX;
        for _ in 0..3 {
            let t = std::time::Instant::now();
            // SAFETY: probe_<kind>(a, b, c, shape), grid (rows / 64, n / 32) of 128 threads: it reads rows x K of a and
            // n x K of b and writes rows x n of c; the buffers hold them (whole tiles, K a multiple of the run).
            unsafe {
                gpu.enqueue(&lib, name, [rows / 64, n / 32, 1], [128, 1, 1], &[(a, 0), (b, 0), (out, 0)], &shape)
            }
            .unwrap();
            gpu.wait().unwrap();
            best = best.min(t.elapsed().as_secs_f64());
        }
        best
    };
    let (rows, n, k) = (14336usize, 512usize, 4096usize);
    let flop = 2.0 * (rows * n * k) as f64;
    let ai: Vec<u8> = (0..rows * k).map(|_| next(15) as i8 as u8).collect();
    let bi: Vec<u8> = (0..n * k).map(|_| next(127) as i8 as u8).collect();
    let (mut ab, mut bb) = (gpu.zeroed(ai.len()).unwrap(), gpu.zeroed(bi.len()).unwrap());
    gpu.upload_bytes(&ai, &mut ab, 0).unwrap();
    gpu.upload_bytes(&bi, &mut bb, 0).unwrap();
    let out = gpu.zeroed(4 * rows * n).unwrap();
    for name in ["probe_int32", "probe_int128"] {
        let t = time(name, &ab, &bb, &out, rows, n, k);
        println!("{name}: {:.2} ms ({:.0} GOP/s)", t * 1e3, flop / t / 1e9);
    }
    let halves = |v: &[i32]| -> Vec<u8> {
        v.iter().flat_map(|&x| half::f16::from_f32(x as f32).to_bits().to_le_bytes()).collect()
    };
    let ah: Vec<i32> = (0..rows * k).map(|_| next(945)).collect();
    let bh: Vec<i32> = (0..n * k).map(|_| next(127)).collect();
    let (mut ahb, mut bhb) = (gpu.zeroed(2 * ah.len()).unwrap(), gpu.zeroed(2 * bh.len()).unwrap());
    gpu.upload_bytes(&halves(&ah), &mut ahb, 0).unwrap();
    gpu.upload_bytes(&halves(&bh), &mut bhb, 0).unwrap();
    let t = time("probe_half128", &ahb, &bhb, &out, rows, n, k);
    println!("probe_half128: {:.2} ms ({:.0} GFLOP/s)", t * 1e3, flop / t / 1e9);
    // Exactness: one run of 128 (K = 128), every (row, token) against the integer sum.
    let (r1, n1, k1) = (64usize, 32usize, 128usize);
    let a1: Vec<i32> = (0..r1 * k1).map(|i| if i % 3 == 0 { 945 } else { next(945) }).collect();
    let b1: Vec<i32> = (0..n1 * k1).map(|i| if i % 3 == 0 { 127 } else { next(127) }).collect();
    let (mut a1b, mut b1b) = (gpu.zeroed(2 * a1.len()).unwrap(), gpu.zeroed(2 * b1.len()).unwrap());
    gpu.upload_bytes(&halves(&a1), &mut a1b, 0).unwrap();
    gpu.upload_bytes(&halves(&b1), &mut b1b, 0).unwrap();
    let o1 = gpu.zeroed(4 * r1 * n1).unwrap();
    time("probe_half128", &a1b, &b1b, &o1, r1, n1, k1);
    let mut got = vec![0f32; r1 * n1];
    gpu.download_f32(&o1, 0, &mut got).unwrap();
    let mut wrong = 0;
    for m in 0..r1 {
        for t in 0..n1 {
            let want: i64 = (0..k1).map(|j| a1[m * k1 + j] as i64 * b1[t * k1 + j] as i64).sum();
            if got[m * n1 + t] as i64 != want {
                wrong += 1;
            }
        }
    }
    println!("half runs of 128 with codes to 945: {wrong} of {} sums not exact", r1 * n1);
}

/// Not a check: a prompt's experts on the matrix units at DeepSeek-V2-Lite's shape (64 experts of 1408 x 2048 Q4_K, 512
/// tokens each choosing 6, runs of the tokens of each expert), against the same rows and tokens as one dense product
/// (`cargo test --release -- --ignored --nocapture measure_prompt_experts`).
#[test]
#[ignore]
fn measure_prompt_experts() {
    let Some(gpu) = gpu() else { return };
    let (n_expert, rows, cols, n, k) = (64usize, 1408usize, 2048usize, 512usize, 6usize);
    let (w, _, _) = matrix(&gpu, DTypeId::GgmlQ4K, n_expert * rows, cols, 21);
    // Each token's 6 experts from an LCG; the runs: each expert's slots together, in expert order.
    let mut state = 5u64;
    let mut counts = vec![0usize; n_expert];
    for _ in 0..n * k {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        counts[((state >> 33) % n_expert as u64) as usize] += 1;
    }
    let mut runs = Vec::new();
    let mut first = 0;
    for (e, &m) in counts.iter().enumerate() {
        if m > 0 {
            runs.push((e, first, m));
            first += m;
        }
    }
    let total = first;
    let table: Vec<u8> =
        runs.iter().flat_map(|&(e, f, m)| [e as u32, f as u32, m as u32]).flat_map(|v| v.to_le_bytes()).collect();
    let mut tb = gpu.zeroed(table.len()).unwrap();
    gpu.upload_bytes(&table, &mut tb, 0).unwrap();
    let x = row_values(9, total * cols, false);
    let xb = buffer_at(&gpu, &x, 0);
    let packed = gpu.pack(&xb, 0, total, cols, w.fast_packing().unwrap()).unwrap();
    let mut dst = gpu.zeroed(4 * total * rows).unwrap();
    let flop = 2.0 * (total * rows * cols) as f64;
    let mut best = f64::MAX;
    for _ in 0..3 {
        gpu.wait().unwrap();
        let t = std::time::Instant::now();
        gpu.products_moe_fast(&w, n_expert, rows, 0, rows, &runs, &tb, 0, &packed, &mut dst, rows, None, false)
            .unwrap();
        gpu.wait().unwrap();
        best = best.min(t.elapsed().as_secs_f64());
    }
    let longest = runs.iter().map(|r| r.2).max().unwrap_or(0);
    println!(
        "experts: {} runs ({} to {} tokens), {:.2} ms ({:.0} GFLOP/s)",
        runs.len(),
        runs.iter().map(|r| r.2).min().unwrap_or(0),
        longest,
        best * 1e3,
        flop / best / 1e9
    );
    let mut dense = f64::MAX;
    let mut y = gpu.zeroed(4 * rows * total).unwrap();
    for _ in 0..3 {
        gpu.wait().unwrap();
        let t = std::time::Instant::now();
        gpu.products_fast(&[(&w, 0, rows)], &packed, &mut y).unwrap();
        gpu.wait().unwrap();
        dense = dense.min(t.elapsed().as_secs_f64());
    }
    println!("dense, the same rows and tokens: {:.2} ms ({:.0} GFLOP/s)", dense * 1e3, flop / dense / 1e9);
}
