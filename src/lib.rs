//! # tensmath on an Apple GPU
//!
//! tensmath defines the arithmetic of running a language model on the CPU, every result to the bit. This library
//! computes the same results on an Apple GPU through Metal: a weight matrix stays in the format it has in its model
//! file, in memory the CPU and the GPU share, and its products with rows of activations are computed on the GPU.
//!
//! ```text
//!   Gpu::open() --> the system's Metal device, this library's kernels compiled (kernels/*.metal)
//!
//!   GpuWeights::upload(matrix bytes) --> a buffer of shared memory
//!
//!   products: activations --> products_<format> --> x @ W.T, tensmath's layout and bits
//! ```
//!
//! ## The results are the CPU's, bit for bit
//!
//! DECISION: as in tensmath-cuda, every kernel computes the value tensmath's CPU code defines, to the last bit: the
//! weights of the reference decoders (tensmath's `src/quant/`), the dot product of tensmath's `dot.rs` (32 running
//! sums, added in a fixed order), and no other rounding (fast math off, no contraction the source does not write).
//! The tests compare every format with tensmath's `linear::products`.
//!
//! - One definition of a model's output: a reply does not depend on whether the weights were on the GPU.
//! - Every kernel has the CPU as its oracle.
//! - The definition maps onto the hardware: an Apple GPU's SIMD group is 32 threads, one for each of the
//!   definition's 32 running sums, as a CUDA warp is.
//!
//! ## What is here
//!
//! - The exact matrix products for the formats of [`FORMATS`]; [`GpuWeights::upload`] gives `None` for another format,
//!   whose products stay with tensmath on the CPU.
//! - The fast mode's products of the quantised formats among them, with the activations packed on the GPU, as
//!   tensmath's fast mode packs them (its bits too).
//! - Prompts (many tokens) on the matrix units of Apple's newer GPUs (Metal 4's tensor operations), as integer
//!   products: exact by construction, so the same bits.
//! - A mixture's experts: one token's chosen experts, and a prompt's runs of tokens an expert, each in one launch.
//! - The operations on rows a model's pass needs between the products (RMS norm, the residual add, SwiGLU, GeGLU,
//!   RoPE's rotation, scale, Gemma's soft cap, ...), each tensmath's bits.
//! - Values in [`GpuVec`]s and [`GpuBuffer`]s in the shared memory; weights used in place in the program's memory (a
//!   model file's memory map, [`GpuWeights::in_memory`]), with no copy.
//! - A queue of kernels in calling order, as a CUDA stream, with pooled working memory, and batches of their own
//!   ([`Commands`]); a library built on this one compiles its own kernels against [`HEADERS`] ([`Gpu::compile`]).
//! - Apple silicon alone: on other systems [`Gpu::open`] says there is no Metal device, and the crate builds.
//!
//! ```no_run
//! use std::sync::Arc;
//! use tensmath::DTypeId;
//! use tensmath::linear::Precision;
//! use tensmath_metal::{Gpu, GpuWeights};
//!
//! # fn main() -> tensmath_metal::Result<()> {
//! # let (bytes, row_bytes, cols, x, n) = (vec![0u8; 34 * 4], 34, 32, vec![0f32; 32], 1);
//! let gpu = Arc::new(Gpu::open()?);
//! // `None` for a format without kernels here: its products stay with tensmath on the CPU.
//! let weights = GpuWeights::upload(&gpu, DTypeId::GgmlQ8_0, &bytes, row_bytes, cols)?.expect("Q8_0 has kernels");
//! // tensmath's `linear::products` of these rows, bit for bit.
//! let y = weights.products(0, weights.rows(), &x, n, Precision::Exact)?;
//! # let _ = y;
//! # Ok(())
//! # }
//! ```

#[cfg(target_os = "macos")]
mod device;
#[cfg(not(target_os = "macos"))]
#[path = "device_none.rs"]
mod device;
mod error;
mod memory;
mod ops;
pub mod pool;
mod products;

use std::sync::Arc;

use device::{Batch, Buffer, Device, Kernels, PAGE};
pub use error::{Error, Result};
pub use memory::GpuBuffer;
pub use products::{
    ExpertRun, FAST_TOKENS, Laid, OnGpu, OnePart, Packed, PackedFp4, Packing, Rewrite, exact_lays_out, in_lanes,
    launch_exact_laid, launch_products, launch_products_fast, products_of,
};
use tensmath::DTypeId;

/// The definitions every kernel shares (`kernels/defined.metal`): tensmath's sums and math functions, and the pragmas
/// that forbid any other rounding. A library built on this one starts the source of its own kernels with them
/// ([`Gpu::compile`] does), so that its sums and functions are these.
pub const HEADERS: &str = include_str!("../kernels/defined.metal");

/// The formats with a Metal kernel for their exact products.
pub const FORMATS: &[DTypeId] = &[
    DTypeId::Float32,
    DTypeId::Float16,
    DTypeId::Bfloat16,
    DTypeId::GgmlQ4_0,
    DTypeId::GgmlQ5_0,
    DTypeId::GgmlQ8_0,
    DTypeId::GgmlQ4K,
    DTypeId::GgmlQ5K,
    DTypeId::GgmlQ6K,
    DTypeId::GgmlQ2K,
    DTypeId::GgmlQ3K,
    DTypeId::GgmlIq4Xs,
    DTypeId::GgmlIq4Nl,
    DTypeId::GgmlMxfp4,
    DTypeId::GgmlQ4_1,
    DTypeId::GgmlQ5_1,
    DTypeId::GgmlIq2Xxs,
    DTypeId::GgmlIq2Xs,
    DTypeId::GgmlIq2S,
    DTypeId::GgmlIq3Xxs,
    DTypeId::GgmlIq3S,
    DTypeId::GgmlIq1S,
    DTypeId::GgmlIq1M,
    DTypeId::GgmlTq1_0,
    DTypeId::GgmlTq2_0,
    DTypeId::GgmlNvfp4,
    DTypeId::GgmlQ2_0,
    DTypeId::GgmlQ1_0,
];

/// The kernels of `dtype`'s exact products (`kernels/linear.metal`): one token of a matrix with many rows, one token
/// of one with few, and more tokens.
fn products_kernels(dtype: DTypeId) -> Option<[&'static str; 3]> {
    Some(match dtype {
        DTypeId::Float32 => ["one_f32", "few_f32", "products_f32"],
        DTypeId::Float16 => ["one_f16", "few_f16", "products_f16"],
        DTypeId::Bfloat16 => ["one_bf16", "few_bf16", "products_bf16"],
        DTypeId::GgmlQ4_0 => ["one_q4_0", "few_q4_0", "products_q4_0"],
        DTypeId::GgmlQ5_0 => ["one_q5_0", "few_q5_0", "products_q5_0"],
        DTypeId::GgmlQ8_0 => ["one_q8_0", "few_q8_0", "products_q8_0"],
        DTypeId::GgmlQ4K => ["one_q4_k", "few_q4_k", "products_q4_k"],
        DTypeId::GgmlQ5K => ["one_q5_k", "few_q5_k", "products_q5_k"],
        DTypeId::GgmlQ6K => ["one_q6_k", "few_q6_k", "products_q6_k"],
        DTypeId::GgmlQ2K => ["one_q2_k", "few_q2_k", "products_q2_k"],
        DTypeId::GgmlQ3K => ["one_q3_k", "few_q3_k", "products_q3_k"],
        DTypeId::GgmlIq4Xs => ["one_iq4_xs", "few_iq4_xs", "products_iq4_xs"],
        DTypeId::GgmlIq4Nl => ["one_iq4_nl", "few_iq4_nl", "products_iq4_nl"],
        DTypeId::GgmlMxfp4 => ["one_mxfp4", "few_mxfp4", "products_mxfp4"],
        DTypeId::GgmlQ4_1 => ["one_q4_1", "few_q4_1", "products_q4_1"],
        DTypeId::GgmlQ5_1 => ["one_q5_1", "few_q5_1", "products_q5_1"],
        DTypeId::GgmlIq2Xxs => ["one_iq2_xxs", "few_iq2_xxs", "products_iq2_xxs"],
        DTypeId::GgmlIq2Xs => ["one_iq2_xs", "few_iq2_xs", "products_iq2_xs"],
        DTypeId::GgmlIq2S => ["one_iq2_s", "few_iq2_s", "products_iq2_s"],
        DTypeId::GgmlIq3Xxs => ["one_iq3_xxs", "few_iq3_xxs", "products_iq3_xxs"],
        DTypeId::GgmlIq3S => ["one_iq3_s", "few_iq3_s", "products_iq3_s"],
        DTypeId::GgmlIq1S => ["one_iq1_s", "few_iq1_s", "products_iq1_s"],
        DTypeId::GgmlIq1M => ["one_iq1_m", "few_iq1_m", "products_iq1_m"],
        DTypeId::GgmlTq1_0 => ["one_tq1_0", "few_tq1_0", "products_tq1_0"],
        DTypeId::GgmlTq2_0 => ["one_tq2_0", "few_tq2_0", "products_tq2_0"],
        DTypeId::GgmlNvfp4 => ["one_nvfp4", "few_nvfp4", "products_nvfp4"],
        DTypeId::GgmlQ2_0 => ["one_q2_0", "few_q2_0", "products_q2_0"],
        DTypeId::GgmlQ1_0 => ["one_q1_0", "few_q1_0", "products_q1_0"],
        _ => return None,
    })
}

/// The staged exact kernel of `dtype` (`staged_<format>`, kernels/linear.metal): many tokens, each weight chunk decoded
/// once for 32 of them.
fn staged_kernel(dtype: DTypeId) -> Option<&'static str> {
    Some(match dtype {
        DTypeId::Float32 => "staged_f32",
        DTypeId::Float16 => "staged_f16",
        DTypeId::Bfloat16 => "staged_bf16",
        DTypeId::GgmlQ4_0 => "staged_q4_0",
        DTypeId::GgmlQ5_0 => "staged_q5_0",
        DTypeId::GgmlQ8_0 => "staged_q8_0",
        DTypeId::GgmlQ4K => "staged_q4_k",
        DTypeId::GgmlQ5K => "staged_q5_k",
        DTypeId::GgmlQ6K => "staged_q6_k",
        DTypeId::GgmlQ2K => "staged_q2_k",
        DTypeId::GgmlQ3K => "staged_q3_k",
        DTypeId::GgmlIq4Xs => "staged_iq4_xs",
        DTypeId::GgmlIq4Nl => "staged_iq4_nl",
        DTypeId::GgmlMxfp4 => "staged_mxfp4",
        DTypeId::GgmlQ4_1 => "staged_q4_1",
        DTypeId::GgmlQ5_1 => "staged_q5_1",
        DTypeId::GgmlIq2Xxs => "staged_iq2_xxs",
        DTypeId::GgmlIq2Xs => "staged_iq2_xs",
        DTypeId::GgmlIq2S => "staged_iq2_s",
        DTypeId::GgmlIq3Xxs => "staged_iq3_xxs",
        DTypeId::GgmlIq3S => "staged_iq3_s",
        DTypeId::GgmlIq1S => "staged_iq1_s",
        DTypeId::GgmlIq1M => "staged_iq1_m",
        DTypeId::GgmlTq1_0 => "staged_tq1_0",
        DTypeId::GgmlTq2_0 => "staged_tq2_0",
        DTypeId::GgmlNvfp4 => "staged_nvfp4",
        DTypeId::GgmlQ2_0 => "staged_q2_0",
        DTypeId::GgmlQ1_0 => "staged_q1_0",
        _ => return None,
    })
}

/// Tokens from which an exact product takes the staged kernel (STAGE_SIMDS * STAGE_TOKENS there: a threadgroup's).
const STAGED_FROM: usize = 32;
/// Rows below which a one-token product takes FEW_ROWS rows a SIMD group (`few_<format>`): ONE_ROWS would leave
/// fewer than 32 threadgroups for the GPU's cores. Measured on an M6 (2026-12-15): a 1024-row Q4_K matrix ran at 64
/// GB/s with one_ and its 4096-row sibling at 110.
const FEW_BELOW: usize = 32 * 8 * 8;
/// Weight rows a SIMD group of `few_<format>` takes (FEW_ROWS in kernels/linear.metal).
const FEW_ROWS: usize = 2;

/// Weight rows a SIMD group of `one_<format>` takes (ONE_ROWS in kernels/linear.metal).
///
/// DECISION: 2, measured on the M6 with an 8B Q4_K_M's whole pass, exact mode: generation 21.2 tokens/s with 8, 25.1
/// with 2, 24.6 with 1 (more SIMD groups in flight, each with fewer loads waiting on each other).
const ONE_ROWS: usize = 2;
/// Weight rows a SIMD group of `products_<format>` takes (PRODUCTS_ROWS there).
const PRODUCTS_ROWS: usize = 4;
/// Tokens a threadgroup of `products_<format>` takes (PRODUCTS_CHUNK there): the grid's second dimension.
///
/// DECISION: 32. Before, a threadgroup took every token, so a router of 32 rows was one threadgroup for a whole prompt
/// (LFM2.5-8B-A1B, 512 tokens: 3.7 ms a call, 81 ms of a 438 ms prompt).
const PRODUCTS_CHUNK: usize = 32;
/// Weight rows a SIMD group of `fast_one_<format>` takes (FAST_ONE_ROWS in kernels/fast.metal).
///
/// DECISION: 1, measured on the M6: a token's fast products of an 8B Q4_K_M 43.5 ms with 8 rows, 39.9 with 4, 38.6
/// with 2, 37.1 with 1 (Q4_K 144 GB/s, Q6_K 135); the whole pass's generation 23.8 to 27.5 tokens/s (llama.cpp 29.2).
/// Threadgroups of 4, 8 or 16 SIMD groups were the same.
const FAST_ONE_ROWS: usize = 1;
/// Rows a SIMD group of `fast_rows_<format>` takes, a lane a row (FAST_ROW_LANES there): one token of the 32-value
/// formats.
const FAST_ROW_LANES: usize = 32;
/// Tokens from which a fast product of Q4_K is made on the SIMD-group matrices (`fast_mma_q4_k`), and a mixture's on the
/// tensors.
const MMA_FROM: usize = 16;

/// Weight rows a SIMD group of `fast_two_<format>` takes (FAST_TWO_ROWS there).
const FAST_TWO_ROWS: usize = 4;
/// Weight rows a SIMD group of `fast_many_<format>` takes (FAST_MANY_ROWS there).
const FAST_MANY_ROWS: usize = 4;
/// SIMD groups in a threadgroup of the product kernels.
const SIMDS_PER_GROUP: usize = 8;

/// What libraries built on this one keep with a GPU, one value a type ([`Gpu::extension`]).
type Extensions = std::sync::Mutex<std::collections::HashMap<std::any::TypeId, Arc<dyn std::any::Any + Send + Sync>>>;

/// An Apple GPU with this library's kernels compiled. Cloning shares the device.
#[derive(Clone)]
pub struct Gpu {
    device: Arc<Device>,
    extensions: Arc<Extensions>,
    /// Working memory, reused ([`Gpu::scratch`]).
    scratch: Arc<pool::BufferPool>,
}

/// The most bytes of working memory kept for reuse when given back.
///
/// DECISION: 1 GiB, a guess to be measured: a long prompt's working memory on an 8B model is a few hundred MiB.
const SCRATCH_KEPT: usize = 1 << 30;

/// Kernels a library built on this one compiled for a GPU ([`Gpu::compile`]), launched with [`Commands::dispatch`].
pub struct Library {
    kernels: Kernels,
}

impl std::fmt::Debug for Library {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Library").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Gpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gpu").field("name", &self.name()).finish()
    }
}

impl Gpu {
    /// The system's Metal device, with the kernels compiled from their source (about a second, once a process).
    ///
    /// # Errors
    ///
    /// [`Error::NoDevice`] where there is no Metal device (other systems included); [`Error::Compile`] if the
    /// kernels do not compile (a bug here).
    pub fn open() -> Result<Gpu> {
        let device = Arc::new(Device::open()?);
        let scratch = Arc::new(pool::BufferPool::new(Arc::clone(&device), SCRATCH_KEPT));
        Ok(Gpu { device, extensions: Arc::default(), scratch })
    }

    /// `source`, kernels of a library built on this one, compiled after [`HEADERS`] (so they may use its sums and
    /// functions) and as this crate's own are (fast math off).
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] with Metal's message if the source does not compile.
    pub fn compile(&self, source: &str) -> Result<Library> {
        Ok(Library { kernels: self.device.compile(&format!("{HEADERS}\n{source}"), false)? })
    }

    /// [`compile`](Self::compile) at Metal language 4.0, whose tensor operations (`<metal_tensor>`, Metal Performance
    /// Primitives' `matmul2d`) reach the matrix units of Apple's newer GPUs.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] with Metal's message if the source does not compile: on a system whose compiler has no
    /// Metal 4, too.
    pub fn compile_tensors(&self, source: &str) -> Result<Library> {
        Ok(Library { kernels: self.device.compile(&format!("{HEADERS}\n{source}"), true)? })
    }

    /// What a library built on this one keeps with this GPU, one value per type: the value made before, or the one
    /// `make` makes now (its kernels, compiled with [`compile`](Self::compile)).
    ///
    /// # Errors
    ///
    /// Those of `make`.
    ///
    /// # Panics
    ///
    /// Never: a value is kept under its own type, so it is of that type when found.
    pub fn extension<T: Send + Sync + 'static>(&self, make: impl FnOnce(&Gpu) -> Result<T>) -> Result<Arc<T>> {
        let mut held = self.extensions.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        let key = std::any::TypeId::of::<T>();
        if let Some(value) = held.get(&key) {
            return Ok(Arc::clone(value).downcast::<T>().expect("an extension is kept under its own type"));
        }
        let made = Arc::new(make(self)?);
        held.insert(key, Arc::clone(&made) as Arc<dyn std::any::Any + Send + Sync>);
        Ok(made)
    }

    /// Whether prompts' products take the matrix units through Metal 4's tensor operations: `Err` with the
    /// compiler's reason where its kernels did not compile here.
    ///
    /// # Errors
    ///
    /// The reason, as a message.
    pub fn tensor_kernels(&self) -> std::result::Result<(), String> {
        self.device.tensors().map(|_| ()).map_err(str::to_string)
    }

    /// Tokens from which a fast product of weights in `dtype` is made a tile at a time (kernels/tensor.metal).
    ///
    /// DECISION: from two tokens on (Q4_K on the tensors from three). A tile takes 32 tokens, and a few cost nearly what 32 do,
    /// but the kernels of a few tokens cost nearly a token's time for each. A pass of 2, 8, 15 and 32 tokens on an M6, in ms:
    ///
    /// ```text
    ///                                            one    few tokens' kernels      tiles
    ///   gemma-4-E2B Q8_0, tensors                 28     73  278  522   -     37   38   40   41
    ///   the same, SIMD-group matrices                    73  278  522 1102    71   72   75   76
    ///   Llama-3.1-8B Q4_K_M, tensors              36     62  218  419   -     67   68   70   73
    /// ```
    ///
    /// Q4_K without tensors has a kernel of its own (`fast_mm_q4_k`), a little faster than the tiles (32 tokens of the 8B: 173
    /// and 188 ms), from [`Gpu::matrices_from`] tokens on.
    fn tiles_from(&self, dtype: DTypeId) -> usize {
        match (dtype, self.device.tensors()) {
            (DTypeId::GgmlQ4K, Ok(_)) => 3,
            (DTypeId::GgmlQ4K, Err(_)) => usize::MAX,
            _ => 2,
        }
    }

    /// Tokens from which `fast_mm_q4_k` makes a fast product of Q4_K, where the tiles do not: a tile of it costs about what
    /// `fast_many_q4_k` takes for five or six tokens.
    const fn matrices_from() -> usize {
        6
    }

    /// The device's name, as Metal gives it ("Apple M6").
    pub fn name(&self) -> String {
        self.device.name()
    }

    /// The memory Metal recommends a program use on this device at most, in bytes: part of the Mac's memory, which
    /// the GPU shares with everything else.
    pub fn working_set(&self) -> u64 {
        self.device.working_set()
    }

    /// `bytes`, where they are, in the GPU's reach: no copy is made, so a model's weights cost no second copy and no
    /// time to load. Apple silicon's CPU and GPU share one memory, and Metal can read the program's memory directly.
    ///
    /// # Safety
    ///
    /// `bytes` must start at a page boundary (16 KB) and the memory from there to the end of its last page must stay
    /// readable, and unchanged, for as long as the returned [`GpuMemory`] and every [`GpuWeights`] made from it live
    /// (a read-only memory map of a file the program does not write is: it is mapped in whole pages).
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `bytes` does not start at a page boundary; [`Error::Metal`] if Metal does not take it.
    pub unsafe fn wrap(&self, bytes: &[u8]) -> Result<GpuMemory> {
        let pointer = std::ptr::NonNull::from(bytes).cast::<u8>();
        // SAFETY: the caller's promise is the one `Device::wrap` asks for.
        let buffer = unsafe { self.device.wrap(pointer, bytes.len()) }?;
        Ok(GpuMemory { buffer: Arc::new(Held { buffer, device: Arc::clone(&self.device) }), len: bytes.len() })
    }

    /// The size of a page of memory: what [`wrap`](Self::wrap) needs its memory aligned to.
    pub fn page_size() -> usize {
        PAGE
    }

    /// A vector holding a copy of `values`.
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if Metal has no memory for it.
    pub fn vec(&self, values: &[f32]) -> Result<GpuVec> {
        let buffer = GpuBuffer { inner: self.device.upload(&f32_bytes(values))?, device: Arc::clone(&self.device) };
        Ok(GpuVec { buffer, len: values.len() })
    }

    /// A vector of `len` zeros.
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if Metal has no memory for it.
    pub fn zeros(&self, len: usize) -> Result<GpuVec> {
        Ok(GpuVec { buffer: self.zeroed(4 * len)?, len })
    }

    /// A new batch of kernels ([`Commands`]): each of its methods adds one, and [`Commands::finish`] runs them in
    /// order and waits for them.
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if Metal gives no command buffer.
    pub fn commands(&self) -> Result<Commands<'_>> {
        Ok(Commands { device: &self.device, batch: self.device.batch()? })
    }
}

/// The program's own memory in the GPU's reach without a copy (a memory-mapped model file): weights are then made
/// from it by [`GpuWeights::in_memory`]. Made by [`Gpu::wrap`].
pub struct GpuMemory {
    buffer: Arc<Held>,
    len: usize,
}

/// A buffer of weights, shared by the [`GpuWeights`] made from it. When the last of them goes, the kernels queued that
/// may read it are waited for: memory the program lent ([`Gpu::wrap`]) is the program's again after that.
struct Held {
    buffer: Buffer,
    device: Arc<Device>,
}

impl Drop for Held {
    fn drop(&mut self) {
        self.device.wait_quietly();
    }
}

impl std::fmt::Debug for GpuMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuMemory").field("len", &self.len).finish()
    }
}

/// Values in the memory the CPU and the GPU share: a kernel's input or output, or values that live on the GPU for as
/// long as a model does (norm weights, biases: [`Gpu::upload_vector`]), read and written by the CPU in place (no copy
/// to or from the GPU). The CPU's view needs `&mut`, so that it cannot be taken while a batch of [`Commands`] that uses
/// the vector, which the GPU may be running, is alive; and it waits for the kernels queued first.
pub struct GpuVec {
    /// Where the values are.
    pub buffer: GpuBuffer,
    len: usize,
}

impl std::fmt::Debug for GpuVec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuVec").field("len", &self.len).finish()
    }
}

impl GpuVec {
    /// Its number of values.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it holds no values.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Where the values are.
    pub fn buffer(&self) -> &GpuBuffer {
        &self.buffer
    }

    /// Its values, once the kernels queued so far are done (a failure among them is reported by the next
    /// [`Gpu::wait`] or download).
    pub fn values(&mut self) -> &[f32] {
        self.buffer.device.wait_quietly();
        let bytes = self.buffer.inner.bytes();
        // SAFETY: the buffer holds 4 * len bytes at a pointer Metal aligns to at least 16 bytes, written as f32 (or
        // zero); every bit pattern is an f32.
        unsafe { std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), self.len) }
    }

    /// Its values, writable, once the kernels queued so far are done (as for [`values`](Self::values)).
    pub fn values_mut(&mut self) -> &mut [f32] {
        self.buffer.device.wait_quietly();
        let len = self.len;
        let bytes = self.buffer.inner.bytes_mut();
        // SAFETY: as for `values`, and `&mut self` makes this the only access.
        unsafe { std::slice::from_raw_parts_mut(bytes.as_mut_ptr().cast::<f32>(), len) }
    }
}

/// Rows of activations packed for the fast mode (tensmath's `PackedRows`), in the shared memory: the 8-bit values,
/// a scale a block and the block sums, row after row.
pub struct GpuPacked {
    packing: tensmath::packing::Packing,
    n: usize,
    cols: usize,
    values: Buffer,
    scales: Buffer,
    sums: Buffer,
    /// The device whose queue may write it (`parts` waits for it).
    device: Arc<Device>,
}

impl std::fmt::Debug for GpuPacked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuPacked")
            .field("packing", &self.packing)
            .field("n", &self.n)
            .field("cols", &self.cols)
            .finish()
    }
}

impl GpuPacked {
    /// Room for `n` rows of `cols` values packed as Q8_K (blocks of 256), zeroed: [`Commands::pack_q8k`] fills it.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `cols` is not whole blocks of 256 or `n` is 0; [`Error::Metal`] if Metal has no memory.
    pub fn q8k(gpu: &Gpu, n: usize, cols: usize) -> Result<GpuPacked> {
        if n == 0 || cols == 0 || !cols.is_multiple_of(256) {
            return Err(Error::Shape(format!("{n} rows of {cols} values are not whole Q8_K blocks of 256")));
        }
        let blocks = n * cols / 256;
        Ok(GpuPacked {
            packing: tensmath::packing::Packing::Q8K,
            n,
            cols,
            values: gpu.device.allocate(n * cols)?,
            scales: gpu.device.allocate(4 * blocks)?,
            sums: gpu.device.allocate(2 * 24 * blocks)?,
            device: Arc::clone(&gpu.device),
        })
    }

    /// Room for `n` rows of `cols` values packed as Q8_0 (blocks of 32, for Q8_0 weights), zeroed:
    /// [`Commands::pack_q8_0`] fills it.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `cols` is not whole blocks of 32 or `n` is 0; [`Error::Metal`] if Metal has no memory.
    pub fn q8_0(gpu: &Gpu, n: usize, cols: usize) -> Result<GpuPacked> {
        if n == 0 || cols == 0 || !cols.is_multiple_of(32) {
            return Err(Error::Shape(format!("{n} rows of {cols} values are not whole Q8_0 blocks of 32")));
        }
        let blocks = n * cols / 32;
        Ok(GpuPacked {
            packing: tensmath::packing::Packing::Q8_0,
            n,
            cols,
            values: gpu.device.allocate(n * cols)?,
            scales: gpu.device.allocate(4 * blocks)?,
            sums: gpu.device.allocate(2 * blocks)?,
            device: Arc::clone(&gpu.device),
        })
    }

    /// Its packed values, block scales and sums, every row's after the one before (as tensmath's `PackedRows::row`
    /// gives each row's), once the kernels queued so far are done.
    pub fn parts(&mut self) -> (Vec<i8>, Vec<f32>, Vec<i16>) {
        self.device.wait_quietly();
        let values = self.values.bytes().iter().map(|b| *b as i8).collect();
        let scales = self.scales.bytes().as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let sums = self.sums.bytes().as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes(*c)).collect();
        (values, scales, sums)
    }

    /// A copy of `packed`.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `packed` holds no row; [`Error::Metal`] if Metal has no memory.
    pub fn upload(gpu: &Gpu, packed: &tensmath::packing::PackedRows) -> Result<GpuPacked> {
        if packed.n() == 0 {
            return Err(Error::Shape("no packed row".into()));
        }
        let (mut values, mut scales, mut sums) = (Vec::new(), Vec::new(), Vec::new());
        for t in 0..packed.n() {
            let (v, d, s) = packed.row(t);
            values.extend(v.iter().map(|v| v.to_le_bytes()[0]));
            scales.extend_from_slice(d);
            // Q8_1's sums are its own floats (`PackedRows::q8_1_sums`), as pack_q8_1 writes them.
            if packed.packing() == tensmath::packing::Packing::Q8_1 {
                sums.extend(packed.q8_1_sums(t).iter().flat_map(|s| s.to_le_bytes()));
            } else {
                sums.extend(s.iter().flat_map(|s| s.to_le_bytes()));
            }
        }
        Ok(GpuPacked {
            packing: packed.packing(),
            n: packed.n(),
            cols: packed.cols(),
            values: gpu.device.upload(&values)?,
            scales: gpu.device.upload(&f32_bytes(&scales))?,
            sums: gpu.device.upload(&sums)?,
            device: Arc::clone(&gpu.device),
        })
    }
}

/// A weight matrix in the GPU's reach, in its file's format: `rows` rows of `cols` values, `row_bytes` bytes each.
pub struct GpuWeights {
    gpu: Arc<Gpu>,
    dtype: DTypeId,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    buffer: Arc<Held>,
    /// Where the matrix starts in `buffer`: 0 for a copy, the tensor's place for one in a [`GpuMemory`].
    offset: usize,
}

impl std::fmt::Debug for GpuWeights {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuWeights")
            .field("dtype", &self.dtype)
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .finish()
    }
}

impl GpuWeights {
    /// A copy of `bytes`, whole rows of `cols` values of `dtype`, `row_bytes` bytes each.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `bytes` is not whole rows of that size, or a row of `cols` values of `dtype` is not
    /// `row_bytes` bytes; [`Error::Metal`] if Metal has no memory. `None`, and nothing copied, for a format without a
    /// kernel here (its products stay on the CPU), as tensmath-cuda's `upload` says.
    pub fn upload(gpu: &Arc<Gpu>, dtype: DTypeId, bytes: &[u8], row_bytes: usize, cols: usize) -> Result<Option<Self>> {
        if products_kernels(dtype).is_none() {
            return Ok(None);
        }
        if dtype.bytes_for(cols) != Some(row_bytes) {
            return Err(Error::Shape(format!("a row of {cols} values of {dtype:?} is not {row_bytes} bytes")));
        }
        if row_bytes == 0 || !bytes.len().is_multiple_of(row_bytes) {
            return Err(Error::Shape(format!("{} bytes are not whole rows of {row_bytes}", bytes.len())));
        }
        let rows = bytes.len() / row_bytes;
        let buffer = Arc::new(Held { buffer: gpu.device.upload(bytes)?, device: Arc::clone(&gpu.device) });
        Ok(Some(GpuWeights { gpu: Arc::clone(gpu), dtype, rows, cols, row_bytes, buffer, offset: 0 }))
    }

    /// The matrix of `rows` rows of `cols` values of `dtype`, `row_bytes` bytes each, at `offset` in `memory`, used
    /// where it is: nothing is copied (a model file's tensor, in the file's memory map).
    ///
    /// # Errors
    ///
    /// As [`upload`](Self::upload); [`Error::Shape`] also if the matrix is not inside `memory` or `offset` is not a
    /// multiple of 16 (GGUF places tensors at multiples of 32).
    pub fn in_memory(
        gpu: &Arc<Gpu>,
        memory: &GpuMemory,
        offset: usize,
        dtype: DTypeId,
        rows: usize,
        row_bytes: usize,
        cols: usize,
    ) -> Result<GpuWeights> {
        products_kernels(dtype).ok_or(Error::format(dtype))?;
        if dtype.bytes_for(cols) != Some(row_bytes) {
            return Err(Error::Shape(format!("a row of {cols} values of {dtype:?} is not {row_bytes} bytes")));
        }
        let end = rows.checked_mul(row_bytes).and_then(|b| b.checked_add(offset));
        if end.is_none_or(|e| e > memory.len) || !offset.is_multiple_of(16) {
            return Err(Error::Shape(format!(
                "{rows} rows of {row_bytes} bytes at {offset} in {} bytes of memory (offsets: multiples of 16)",
                memory.len
            )));
        }
        Ok(GpuWeights { gpu: Arc::clone(gpu), dtype, rows, cols, row_bytes, buffer: memory.buffer.clone(), offset })
    }

    /// Its format.
    pub fn dtype(&self) -> DTypeId {
        self.dtype
    }

    /// Its number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Its number of rows (tensmath-cuda's name).
    pub fn total_rows(&self) -> usize {
        self.rows
    }

    /// The GPU the weights are for.
    pub fn gpu(&self) -> &Arc<Gpu> {
        &self.gpu
    }

    /// The GPU's number: 0, a Mac's one GPU (tensmath-cuda's `cuda:<ordinal>`).
    pub fn ordinal(&self) -> u32 {
        0
    }

    /// Bytes of a row.
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// The values in a row.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The products of rows `first .. first + rows` with the `n` rows of `x` (each `cols` values), as `precision`
    /// says: the bits and the layout of tensmath's `linear::products` (a weight row's `n` values together, row after
    /// row), with `x` and the result copied in and out ([`products_of`] of this matrix alone).
    ///
    /// # Errors
    ///
    /// As [`products_of`].
    pub fn products(
        &self,
        first: usize,
        rows: usize,
        x: &[f32],
        n: usize,
        precision: tensmath::linear::Precision,
    ) -> Result<Vec<f32>> {
        products_of(&[(self, first, rows)], x, n, precision)
    }

    /// The exact [`products`](Self::products) in a batch of their own, and the GPU's time for the kernel in seconds
    /// (the measurements).
    #[cfg(test)]
    fn products_timed(&self, first: usize, rows: usize, x: &[f32], n: usize) -> Result<(Vec<f32>, f64)> {
        let x = self.gpu.vec(x)?;
        let mut y = self.gpu.zeros(rows * n)?;
        let mut commands = self.gpu.commands()?;
        commands.products(self, first, rows, &x, n, &y)?;
        let seconds = commands.finish()?;
        Ok((y.values().to_vec(), seconds))
    }
}

/// A batch of kernels: each method adds one, to run after those added before it; [`finish`](Self::finish) submits
/// them together (one command buffer) and waits. Every vector and matrix a kernel was given stays borrowed until
/// then. Dropped unfinished, the batch runs and is waited for all the same.
pub struct Commands<'a> {
    device: &'a Device,
    batch: Batch<'a>,
}

impl std::fmt::Debug for Commands<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Commands").finish_non_exhaustive()
    }
}

/// The bytes of a fast kernel's FastShape: the product's sizes, then its affine step (applied as the products are
/// written by the one-, two- and many-token kernels; ignored by the others, which `finish` follows).
fn fast_shape(
    w: &GpuWeights,
    first: usize,
    rows: usize,
    n: usize,
    affine: bool,
    has_bias: bool,
    scale: f32,
) -> Result<Vec<u8>> {
    let mut bytes = shape_bytes(&[w.cols, w.row_bytes, first, rows, n, usize::from(affine), usize::from(has_bias)])?;
    bytes.extend(scale.to_le_bytes());
    Ok(bytes)
}

/// `values` as u32, little-endian bytes (a kernel's struct of sizes), or an error if one is over 32 bits.
fn shape_bytes(values: &[usize]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(4 * values.len());
    for &v in values {
        let v = u32::try_from(v).map_err(|_| Error::Shape(format!("{v} is over the kernels' 32 bits")))?;
        out.extend(v.to_le_bytes());
    }
    Ok(out)
}

/// Threads in a threadgroup of the elementwise kernels.
const ELEMENTWISE_THREADS: usize = 256;

impl<'a> Commands<'a> {
    /// The exact products of rows `first .. first + rows` of `w` with the `n` rows of `x` into `y`: the bits and the
    /// layout of tensmath's `linear::products` with `Precision::Exact` (a weight row's `n` values together, row after
    /// row).
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if the rows are not the matrix's, `x` is not `n` rows of `cols`, `y` not `rows * n` values,
    /// or `x` and `y` are one vector.
    pub fn products(
        &mut self,
        w: &'a GpuWeights,
        first: usize,
        rows: usize,
        x: &'a GpuVec,
        n: usize,
        y: &'a GpuVec,
    ) -> Result<()> {
        if first + rows > w.rows {
            return Err(Error::Shape(format!("rows {first}..{} of a matrix of {}", first + rows, w.rows)));
        }
        if x.len != n * w.cols {
            return Err(Error::Shape(format!("{} values are not {n} rows of {}", x.len, w.cols)));
        }
        if y.len != rows * n {
            return Err(Error::Shape(format!("{} values for {rows} rows of {n} products", y.len)));
        }
        if std::ptr::eq(x, y) {
            return Err(Error::Shape("the products' input and output are one vector".into()));
        }
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let shape = shape_bytes(&[w.cols, w.row_bytes, first, rows, n])?;
        let [one, few, more] = products_kernels(w.dtype).ok_or(Error::format(w.dtype))?;
        let (kernel, rows_per_simd) = match (n, rows) {
            (1, r) if r < FEW_BELOW => (few, FEW_ROWS),
            (1, _) => (one, ONE_ROWS),
            _ => (more, PRODUCTS_ROWS),
        };
        let per_group = SIMDS_PER_GROUP.min(self.device.max_threads(kernel)? / 32).max(1);
        let groups = rows.div_ceil(rows_per_simd * per_group);
        let chunks = if n > 1 { n.div_ceil(PRODUCTS_CHUNK) } else { 1 };
        // SAFETY: the arguments are one_<format>'s, few_<format>'s and products_<format>'s (weights, x, y, Shape), the
        // grid's second dimension products_'s chunks of PRODUCTS_CHUNK tokens (one for the others). A SIMD group reads
        // rows `first + r` of the weights for its r < rows alone (which `upload` and the check above keep inside the
        // buffer), the `n` rows of x (n * cols floats, checked), and writes y[r * n + t] for t < n (y holds rows * n
        // floats, checked).
        unsafe {
            self.batch.dispatch(
                kernel,
                [groups, chunks, 1],
                [32 * per_group, 1, 1],
                &[(&w.buffer.buffer, w.offset), (&x.buffer.inner, 0), (&y.buffer.inner, 0)],
                &shape,
            )
        }
    }

    /// The fast mode's products of rows `first .. first + rows` of `w` with the packed activation rows of `x`, into
    /// `y`: the bits and the layout of tensmath's `linear::products` with `Precision::Fast` (a weight row's `n` values
    /// together, row after row). Q4_K, Q5_K and Q6_K (with Q8_K packing) and Q8_0 (with Q8_0 packing) for now.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] for another format; [`Error::Shape`] if the rows are not the matrix's, the packing is
    /// not the format's (Q8_K or Q8_0) of `cols` values, or `y` is not `rows * n` values.
    pub fn products_fast(
        &mut self,
        w: &'a GpuWeights,
        first: usize,
        rows: usize,
        x: &'a GpuPacked,
        y: &'a GpuVec,
    ) -> Result<()> {
        use tensmath::packing::Packing;
        let (one, two, many, packing) = match w.dtype {
            DTypeId::GgmlQ4K => ("fast_one_q4_k", "fast_two_q4_k", "fast_many_q4_k", Packing::Q8K),
            DTypeId::GgmlQ5K => ("fast_one_q5_k", "fast_two_q5_k", "fast_many_q5_k", Packing::Q8K),
            DTypeId::GgmlQ6K => ("fast_one_q6_k", "fast_two_q6_k", "fast_many_q6_k", Packing::Q8K),
            DTypeId::GgmlQ8_0 => ("fast_one_q8_0", "fast_two_q8_0", "fast_many_q8_0", Packing::Q8_0),
            other => return Err(Error::format(other)),
        };
        // Many tokens of Q4_K: the SIMD-group matrices (a tile of 8 rows by 8 tokens a threadgroup).
        if w.dtype == DTypeId::GgmlQ4K
            && x.n >= MMA_FROM
            && x.packing == packing
            && x.cols == w.cols
            && y.len == rows * x.n
        {
            if first + rows > w.rows {
                return Err(Error::Shape(format!("rows {first}..{} of a matrix of {}", first + rows, w.rows)));
            }
            let shape = fast_shape(w, first, rows, x.n, false, false, 1.0)?;
            // SAFETY: fast_mm_q4_k's arguments (weights, values, scales, sums, y, FastShape), threadgroups of 128
            // threads. Threadgroup (i, j) reads rows first + 64 i .. (clamped below `rows`, inside the matrix: checked)
            // and the packed rows 32 j .. (clamped below n), and writes y[r * n + t] for r < rows and t < n alone (rows
            // * n values: checked).
            return unsafe {
                self.batch.dispatch(
                    "fast_mm_q4_k",
                    [rows.div_ceil(64), x.n.div_ceil(32), 1],
                    [128, 1, 1],
                    &[(&w.buffer.buffer, w.offset), (&x.values, 0), (&x.scales, 0), (&x.sums, 0), (&y.buffer.inner, 0)],
                    &shape,
                )
            };
        }
        let (kernel, rows_per_simd) = match x.n {
            1 => (one, FAST_ONE_ROWS),
            2 => (two, FAST_TWO_ROWS),
            _ => (many, FAST_MANY_ROWS),
        };
        if first + rows > w.rows {
            return Err(Error::Shape(format!("rows {first}..{} of a matrix of {}", first + rows, w.rows)));
        }
        if x.packing != packing || x.cols != w.cols || y.len != rows * x.n {
            return Err(Error::Shape(format!(
                "fast products of {} rows of {} values with {:?} packing of {} rows of {} values into {}",
                rows, w.cols, x.packing, x.n, x.cols, y.len
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let shape = fast_shape(w, first, rows, x.n, false, false, 1.0)?;
        let per_group = SIMDS_PER_GROUP.min(self.device.max_threads(kernel)? / 32).max(1);
        let groups = rows.div_ceil(rows_per_simd * per_group);
        // SAFETY: fast_one_, fast_two_ and fast_many_<format>'s arguments (weights, values, scales, sums, y, bias,
        // FastShape; y in the bias's place, not read without the affine step).
        // A SIMD group reads rows `first + r` for its r < rows alone (inside the matrix, checked), the n packed rows'
        // `cols` values, `cols / 256` scales and 24 sums a block (their Q8_K packing of `cols` values, checked), and
        // writes y[r * n + t] for t < n (rows * n values, checked).
        unsafe {
            self.batch.dispatch(
                kernel,
                [groups, 1, 1],
                [32 * per_group, 1, 1],
                &[
                    (&w.buffer.buffer, w.offset),
                    (&x.values, 0),
                    (&x.scales, 0),
                    (&x.sums, 0),
                    (&y.buffer.inner, 0),
                    (&y.buffer.inner, 0),
                ],
                &shape,
            )
        }
    }

    /// Packs `x` (`out`'s rows of its `cols` values) into `out` as tensmath's `PackedRows::pack` with Q8_K packing
    /// does: the same values, scales and sums, for [`products_fast`](Self::products_fast).
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `out` is not Q8_K room for `x`'s values.
    pub fn pack_q8k(&mut self, x: &'a GpuVec, out: &'a GpuPacked) -> Result<()> {
        if out.packing != tensmath::packing::Packing::Q8K || out.n * out.cols != x.len {
            return Err(Error::Shape(format!("Q8_K packing of {} values into room for {}", x.len, out.cols)));
        }
        let blocks = x.len / 256;
        let shape = shape_bytes(&[x.len, blocks])?;
        // SAFETY: pack_q8k's arguments (x, values, scales, sums, PackShape); SIMD group `blk` below `blocks` reads
        // values 256 blk .. of x (x holds 256 blocks values) and writes block blk of the values, scales and sums (out
        // has room for `blocks` blocks: checked); a SIMD group past the last block writes nothing.
        unsafe {
            self.batch.dispatch(
                "pack_q8k",
                [blocks.div_ceil(8), 1, 1],
                [256, 1, 1],
                &[(&x.buffer.inner, 0), (&out.values, 0), (&out.scales, 0), (&out.sums, 0)],
                &shape,
            )
        }
    }

    /// Packs `x` (`out`'s rows of its `cols` values) into `out` as tensmath's `PackedRows::pack` with Q8_0 packing
    /// does: the same values, scales and sums, for [`products_fast`](Self::products_fast) with Q8_0 weights.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `out` is not Q8_0 room for `x`'s values.
    pub fn pack_q8_0(&mut self, x: &'a GpuVec, out: &'a GpuPacked) -> Result<()> {
        if out.packing != tensmath::packing::Packing::Q8_0 || out.n * out.cols != x.len {
            return Err(Error::Shape(format!("Q8_0 packing of {} values into room for {}", x.len, out.n * out.cols)));
        }
        let blocks = x.len / 32;
        let shape = shape_bytes(&[x.len, blocks])?;
        // SAFETY: pack_q8_0's arguments (x, values, scales, sums, PackShape); thread `blk` below `blocks` reads values
        // 32 blk .. of x and writes block blk of the values, scales and sums (out has room for `blocks`: checked).
        unsafe {
            self.batch.dispatch(
                "pack_q8_0",
                [blocks.div_ceil(ELEMENTWISE_THREADS), 1, 1],
                [ELEMENTWISE_THREADS, 1, 1],
                &[(&x.buffer.inner, 0), (&out.values, 0), (&out.scales, 0), (&out.sums, 0)],
                &shape,
            )
        }
    }

    /// tensmath's `ops::rms_norm` of each row of `width` values of `x`, into `out` (which may be `x`):
    /// `x * (1 / sqrt(dot(x, x) / width + eps)) * w`.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `x` is not whole rows of `width`, `out` is not as long as `x`, or `w` not `width` values.
    pub fn rms_norm(&mut self, x: &'a GpuVec, out: &'a GpuVec, width: usize, eps: f32, w: &'a GpuVec) -> Result<()> {
        if width == 0 || !x.len.is_multiple_of(width) || out.len != x.len || w.len != width {
            return Err(Error::Shape(format!("rms_norm of {} values in rows of {width}, weight {}", x.len, w.len)));
        }
        let mut shape = shape_bytes(&[width])?;
        shape.extend(eps.to_le_bytes());
        let threads = 256.min(self.device.max_threads("rms_norm")?);
        // SAFETY: rms_norm's arguments (x, out, w, RowShape); threadgroup r reads and writes row r of x and out, r
        // below their number of rows, and w's `width` values (checked).
        unsafe {
            self.batch.dispatch(
                "rms_norm",
                [x.len / width, 1, 1],
                [threads, 1, 1],
                &[(&x.buffer.inner, 0), (&out.buffer.inner, 0), (&w.buffer.inner, 0)],
                &shape,
            )
        }
    }

    /// `a = a + b`.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if the lengths differ.
    pub fn add(&mut self, a: &'a GpuVec, b: &'a GpuVec) -> Result<()> {
        self.elementwise("add", a, b)
    }

    /// tensmath's `ops::swiglu`: `g = g / (1 + exp(-g)) * u`, with tensmath's `exp`.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if the lengths differ.
    pub fn swiglu(&mut self, g: &'a GpuVec, u: &'a GpuVec) -> Result<()> {
        self.elementwise("swiglu", g, u)
    }

    /// tensmath's `ops::geglu`: `g = 0.5 g (1 + tanh(k g (1 + 0.044715 g g))) * u`, with tensmath's `tanh` and
    /// `k = sqrt(2 / pi)` as the CPU computes it.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if the lengths differ.
    pub fn geglu(&mut self, g: &'a GpuVec, u: &'a GpuVec) -> Result<()> {
        if g.len != u.len {
            return Err(Error::Shape(format!("geglu of {} and {} values", g.len, u.len)));
        }
        let k = (2.0 / std::f32::consts::PI).sqrt();
        self.with_value("geglu", &[(&g.buffer.inner, 0), (&u.buffer.inner, 0)], g.len, k)
    }

    /// `x = x * s`.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `x` holds more values than the kernels count in 32 bits.
    pub fn scale(&mut self, x: &'a GpuVec, s: f32) -> Result<()> {
        self.with_value("scale", &[(&x.buffer.inner, 0)], x.len, s)
    }

    /// Gemma's soft-capping, `x = tanh(x / cap) * cap`, with tensmath's `tanh`.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `x` holds more values than the kernels count in 32 bits.
    pub fn softcap(&mut self, x: &'a GpuVec, cap: f32) -> Result<()> {
        self.with_value("softcap", &[(&x.buffer.inner, 0)], x.len, cap)
    }

    /// A kernel of (buffers..., CountValue) over `count` values.
    fn with_value(
        &mut self,
        kernel: &'static str,
        buffers: &[(&'a Buffer, usize)],
        count: usize,
        value: f32,
    ) -> Result<()> {
        let mut shape = shape_bytes(&[count])?;
        shape.extend(value.to_le_bytes());
        // SAFETY: scale's, softcap's and geglu's arguments (their buffers, CountValue); thread i touches value i of
        // each buffer, below `count`, which every buffer holds (the callers' checks).
        unsafe {
            self.batch.dispatch(
                kernel,
                [count.div_ceil(ELEMENTWISE_THREADS).max(1), 1, 1],
                [ELEMENTWISE_THREADS, 1, 1],
                buffers,
                &shape,
            )
        }
    }

    /// A kernel of (a, b, Count) over every value of `a`.    /// A kernel of (a, b, Count) over every value of `a`.
    fn elementwise(&mut self, kernel: &'static str, a: &'a GpuVec, b: &'a GpuVec) -> Result<()> {
        if a.len != b.len {
            return Err(Error::Shape(format!("{kernel} of {} and {} values", a.len, b.len)));
        }
        let shape = shape_bytes(&[a.len])?;
        // SAFETY: the kernel's arguments (a, b, Count); thread i touches value i of each, below `count` (both are
        // that long, checked).
        unsafe {
            self.batch.dispatch(
                kernel,
                [a.len.div_ceil(ELEMENTWISE_THREADS).max(1), 1, 1],
                [ELEMENTWISE_THREADS, 1, 1],
                &[(&a.buffer.inner, 0), (&b.buffer.inner, 0)],
                &shape,
            )
        }
    }

    /// tensmath's `ops::rope_apply` on `x` (`tokens` rows of `heads` heads of `d` values), with `table` the
    /// tokens' (cos, sin) pairs (`n_rot` values a token, as tensmath's `rope_table` makes them).
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if the sizes do not fit together.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &mut self,
        x: &'a GpuVec,
        table: &'a GpuVec,
        tokens: usize,
        heads: usize,
        d: usize,
        n_rot: usize,
        neox: bool,
    ) -> Result<()> {
        if x.len != tokens * heads * d || table.len != tokens * n_rot || n_rot > d || !n_rot.is_multiple_of(2) {
            return Err(Error::Shape(format!(
                "rope of {} values as {tokens} x {heads} x {d}, table {} for n_rot {n_rot}",
                x.len, table.len
            )));
        }
        let shape = shape_bytes(&[tokens, heads, d, n_rot, usize::from(neox)])?;
        let pairs = tokens * heads * (n_rot / 2);
        // SAFETY: rope's arguments (x, table, RopeShape); thread `id` below tokens * heads * n_rot / 2 touches one
        // pair of one head of one token of x (inside its tokens * heads * d values, n_rot <= d) and reads that
        // token's row of the table (checked).
        unsafe {
            self.batch.dispatch(
                "rope",
                [pairs.div_ceil(ELEMENTWISE_THREADS).max(1), 1, 1],
                [ELEMENTWISE_THREADS, 1, 1],
                &[(&x.buffer.inner, 0), (&table.buffer.inner, 0)],
                &shape,
            )
        }
    }

    /// Adds kernel `kernel` of `library` on `groups` threadgroups of `threads` threads, with `vecs` as its arguments
    /// 0, 1, ... and `bytes` (a struct passed by value) as the one after them: a step of a library built on this one.
    ///
    /// # Safety
    ///
    /// The vectors and the bytes must be the kernel's arguments, in its order and of its types, and the kernel must
    /// read and write only inside the vectors for this grid: Metal does not check a kernel's accesses.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] if `library` has no kernel of that name.
    pub unsafe fn dispatch(
        &mut self,
        library: &'a Library,
        kernel: &'static str,
        groups: [usize; 3],
        threads: [usize; 3],
        vecs: &[&'a GpuVec],
        bytes: &[u8],
    ) -> Result<()> {
        let buffers: Vec<(&'a Buffer, usize)> = vecs.iter().map(|v| (&v.buffer.inner, 0)).collect();
        // SAFETY: the caller's promise is the one `Batch::dispatch_in` asks for.
        unsafe { self.batch.dispatch_in(&library.kernels, kernel, groups, threads, &buffers, bytes) }
    }

    /// The most threads a threadgroup of kernel `kernel` of `library` may have.
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] if `library` has no kernel of that name.
    pub fn max_threads(&self, library: &Library, kernel: &'static str) -> Result<usize> {
        self.device.max_threads_in(&library.kernels, kernel)
    }

    /// Submits the batch and waits for it. Returns the GPU's time for it in seconds.
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if the GPU reports the batch failed.
    pub fn finish(self) -> Result<f64> {
        self.batch.finish()
    }
}

/// `values` as little-endian bytes, as the kernels read them.
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests;
