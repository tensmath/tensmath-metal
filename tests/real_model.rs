//! A real model's weights, used where they are in the file's memory map (`Gpu::wrap`, `GpuWeights::in_memory`): their
//! products, exact and fast, against tensmath's, and a whole token's products and row operations with every layer's
//! own tensors. The tests run when `TENSMATH_METAL_GGUF` names a GGUF file (on a Mac), and say so and pass otherwise.
//!
//! The GGUF header is read here, as much as these tests need (the tensors' names, shapes, formats and places).

use std::os::fd::AsRawFd;
use tensmath::DTypeId;
use tensmath::linear::{Precision, StoredRows, products};
use tensmath_metal::{Error, Gpu, GpuPacked, GpuWeights};

/// One tensor of the file: its name, the values in a row, its rows, its format, and where its bytes start in the file.
struct Tensor {
    name: String,
    cols: usize,
    rows: usize,
    dtype: Option<DTypeId>,
    at: usize,
}

/// A cursor over the header's bytes.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> &'a [u8] {
        let s = &self.bytes[self.at..self.at + n];
        self.at += n;
        s
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take(4).try_into().unwrap())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take(8).try_into().unwrap())
    }
    fn string(&mut self) -> String {
        let n = self.u64() as usize;
        String::from_utf8_lossy(self.take(n)).to_string()
    }
    /// A value of GGUF type `t`, passed over; a u32 is returned (the alignment is one).
    fn value(&mut self, t: u32) -> Option<u64> {
        match t {
            8 => {
                self.string();
                None
            }
            9 => {
                let et = self.u32();
                for _ in 0..self.u64() {
                    self.value(et);
                }
                None
            }
            4 => Some(u64::from(self.u32())),
            0 | 1 | 7 => {
                self.take(1);
                None
            }
            2 | 3 => {
                self.take(2);
                None
            }
            5 | 6 => {
                self.take(4);
                None
            }
            _ => {
                self.take(8);
                None
            }
        }
    }
}

/// The tensors of a GGUF file, from its header.
fn tensors(bytes: &[u8]) -> Vec<Tensor> {
    let mut r = Reader { bytes, at: 0 };
    assert_eq!(r.take(4), b"GGUF", "not a GGUF file");
    let _version = r.u32();
    let n_tensors = r.u64() as usize;
    let n_kv = r.u64() as usize;
    let mut alignment = 32usize;
    for _ in 0..n_kv {
        let key = r.string();
        let t = r.u32();
        let v = r.value(t);
        if key == "general.alignment" {
            alignment = v.unwrap() as usize;
        }
    }
    let mut out = Vec::new();
    for _ in 0..n_tensors {
        let name = r.string();
        let dims = r.u32() as usize;
        let shape: Vec<usize> = (0..dims).map(|_| r.u64() as usize).collect();
        let ggml = r.u32();
        let offset = r.u64() as usize;
        let dtype = match ggml {
            0 => Some(DTypeId::Float32),
            1 => Some(DTypeId::Float16),
            8 => Some(DTypeId::GgmlQ8_0),
            12 => Some(DTypeId::GgmlQ4K),
            13 => Some(DTypeId::GgmlQ5K),
            14 => Some(DTypeId::GgmlQ6K),
            _ => None,
        };
        out.push(Tensor { name, cols: shape[0], rows: shape[1..].iter().product(), dtype, at: offset });
    }
    let data = r.at.div_ceil(alignment) * alignment;
    out.iter_mut().for_each(|t| t.at += data);
    out
}

unsafe extern "C" {
    fn mmap(
        addr: *mut std::ffi::c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut std::ffi::c_void;
    fn munmap(addr: *mut std::ffi::c_void, len: usize) -> i32;
}

/// The file at `path`, mapped read-only: its bytes, page-aligned, alive until `unmap`.
fn map(path: &str) -> (&'static [u8], usize) {
    let file = std::fs::File::open(path).unwrap();
    let len = file.metadata().unwrap().len() as usize;
    // SAFETY: a read-only private map (PROT_READ 1, MAP_PRIVATE 2) of the whole of an open file; the mapping stays
    // after the file is closed, until munmap.
    let p = unsafe { mmap(std::ptr::null_mut(), len, 1, 2, file.as_raw_fd(), 0) };
    assert!(p as isize != -1 && !p.is_null(), "mmap failed");
    // SAFETY: `len` readable bytes at `p` until `unmap`; the tests unmap only after everything made from them is gone.
    (unsafe { std::slice::from_raw_parts(p as *const u8, len) }, len)
}

fn unmap(bytes: &[u8], len: usize) {
    // SAFETY: the mapping `map` made, `len` bytes, no longer used.
    unsafe { munmap(bytes.as_ptr() as *mut std::ffi::c_void, len) };
}

fn setup() -> Option<(std::sync::Arc<Gpu>, String)> {
    let path = std::env::var("TENSMATH_METAL_GGUF").ok()?;
    match Gpu::open() {
        Ok(gpu) => Some((std::sync::Arc::new(gpu), path)),
        Err(Error::NoDevice(why)) => {
            eprintln!("no Metal device ({why})");
            None
        }
        Err(e) => panic!("{e}"),
    }
}

fn values(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed | 1;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
        })
        .collect()
}

/// Every weight matrix of the first and last layers and the output, exact and fast (the formats that have fast
/// kernels), against tensmath on the same mapped bytes.
#[test]
fn a_real_models_products_are_tensmaths() {
    let Some((gpu, path)) = setup() else {
        eprintln!("TENSMATH_METAL_GGUF names no file: nothing compared");
        return;
    };
    let (bytes, len) = map(&path);
    {
        // SAFETY: a read-only map, page-aligned, of whole pages, alive and unchanged until `unmap` below.
        let memory = unsafe { gpu.wrap(bytes) }.unwrap();
        let all = tensors(bytes);
        let last = all
            .iter()
            .filter_map(|t| t.name.strip_prefix("blk.")?.split('.').next()?.parse::<usize>().ok())
            .max()
            .unwrap();
        let mut compared = 0;
        for t in &all {
            let wanted = t.name.starts_with("blk.0.")
                || t.name.starts_with(&format!("blk.{last}."))
                || t.name == "output.weight";
            let Some(dtype) = t.dtype else { continue };
            if !wanted || t.rows < 2 || !tensmath_metal::FORMATS.contains(&dtype) {
                continue;
            }
            let row_bytes = dtype.bytes_for(t.cols).unwrap();
            let rows = t.rows.min(4096);
            let w = GpuWeights::in_memory(&gpu, &memory, t.at, dtype, t.rows, row_bytes, t.cols).unwrap();
            let stored = StoredRows::new(dtype, &bytes[t.at..t.at + t.rows * row_bytes], row_bytes, t.cols);
            let x = values(compared + 1, t.cols);
            let want = products(&x, 1, &stored, Precision::Exact, 0, rows).unwrap();
            let got = w.products(0, rows, &x, 1, tensmath::linear::Precision::Exact).unwrap();
            assert!(
                got.iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
                "{}: exact products differ",
                t.name
            );
            if matches!(dtype, DTypeId::GgmlQ4K | DTypeId::GgmlQ5K | DTypeId::GgmlQ6K) {
                let want = products(&x, 1, &stored, Precision::Fast, 0, rows).unwrap();
                let (xv, packed, mut y) =
                    (gpu.vec(&x).unwrap(), GpuPacked::q8k(&gpu, 1, t.cols).unwrap(), gpu.zeros(rows).unwrap());
                let mut c = gpu.commands().unwrap();
                c.pack_q8k(&xv, &packed).unwrap();
                c.products_fast(&w, 0, rows, &packed, &y).unwrap();
                c.finish().unwrap();
                assert!(
                    y.values().iter().zip(&want).all(|(g, w)| g.to_bits() == w.to_bits()),
                    "{}: fast products differ",
                    t.name
                );
            }
            compared += 1;
        }
        eprintln!("{compared} tensors of {path} compared, exact and fast");
        assert!(compared > 0);
    }
    unmap(bytes, len);
}

/// Not a check: one token of the real model, every layer's own tensors in place (no copy), the fast products and the
/// row operations in one batch, no attention (`TENSMATH_METAL_GGUF=... cargo test --release --test real_model --
/// --ignored --nocapture`). Llama-shaped models (attn_q, attn_k, attn_v, attn_output, ffn_gate, ffn_up, ffn_down).
#[test]
#[ignore]
fn measure_a_real_token() {
    let Some((gpu, path)) = setup() else { return };
    let (bytes, len) = map(&path);
    {
        let start = std::time::Instant::now();
        // SAFETY: as above.
        let memory = unsafe { gpu.wrap(bytes) }.unwrap();
        let all = tensors(bytes);
        let find = |name: &str| all.iter().find(|t| t.name == name);
        let weights = |name: &str| {
            let t = find(name).unwrap_or_else(|| panic!("no {name}"));
            let dtype = t.dtype.unwrap();
            GpuWeights::in_memory(&gpu, &memory, t.at, dtype, t.rows, dtype.bytes_for(t.cols).unwrap(), t.cols).unwrap()
        };
        let layers = all.iter().filter(|t| t.name.ends_with(".attn_q.weight")).count();
        let mut ws = Vec::new();
        for l in 0..layers {
            let w = |p: &str| weights(&format!("blk.{l}.{p}.weight"));
            ws.push([
                w("attn_q"),
                w("attn_k"),
                w("attn_v"),
                w("attn_output"),
                w("ffn_gate"),
                w("ffn_up"),
                w("ffn_down"),
            ]);
        }
        let head = weights("output.weight");
        println!("{layers} layers' weights in place in {:.1} ms (no copy)", start.elapsed().as_secs_f64() * 1e3);
        let (hidden, kv, ffn) = (ws[0][0].cols(), ws[0][1].rows(), ws[0][4].rows());
        let x = gpu.vec(&values(9, hidden)).unwrap();
        let norm_w = gpu.vec(&values(10, hidden)).unwrap();
        let table = gpu.vec(&values(11, 128)).unwrap();
        let z = |n: usize| gpu.zeros(n).unwrap();
        let (n, q, k, v, o, g, u, d, logits) =
            (z(hidden), z(hidden), z(kv), z(kv), z(hidden), z(ffn), z(ffn), z(hidden), z(head.rows()));
        let (pn, pg) = (GpuPacked::q8k(&gpu, 1, hidden).unwrap(), GpuPacked::q8k(&gpu, 1, ffn).unwrap());
        let mut best = f64::MAX;
        for _ in 0..5 {
            let mut c = gpu.commands().unwrap();
            for w in &ws {
                c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
                c.pack_q8k(&n, &pn).unwrap();
                c.products_fast(&w[0], 0, hidden, &pn, &q).unwrap();
                c.products_fast(&w[1], 0, kv, &pn, &k).unwrap();
                c.products_fast(&w[2], 0, kv, &pn, &v).unwrap();
                c.rope(&q, &table, 1, hidden / 128, 128, 128, false).unwrap();
                c.rope(&k, &table, 1, kv / 128, 128, 128, false).unwrap();
                c.pack_q8k(&q, &pn).unwrap();
                c.products_fast(&w[3], 0, hidden, &pn, &o).unwrap();
                c.add(&x, &o).unwrap();
                c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
                c.pack_q8k(&n, &pn).unwrap();
                c.products_fast(&w[4], 0, ffn, &pn, &g).unwrap();
                c.products_fast(&w[5], 0, ffn, &pn, &u).unwrap();
                c.swiglu(&g, &u).unwrap();
                c.pack_q8k(&g, &pg).unwrap();
                c.products_fast(&w[6], 0, hidden, &pg, &d).unwrap();
                c.add(&x, &d).unwrap();
            }
            c.rms_norm(&x, &n, hidden, 1e-5, &norm_w).unwrap();
            c.pack_q8k(&n, &pn).unwrap();
            c.products_fast(&head, 0, head.rows(), &pn, &logits).unwrap();
            best = best.min(c.finish().unwrap());
        }
        println!(
            "a token of {path}: {:.2} ms on the GPU (no attention), {:.1} tokens a second",
            best * 1e3,
            1.0 / best
        );
    }
    unmap(bytes, len);
}
