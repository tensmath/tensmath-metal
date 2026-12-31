//! # The products, in tensmath-cuda's shape
//!
//! Matrix products on the queue, with the names and arguments of tensmath-cuda's, so that a library drives either GPU
//! with the same calls: one token's products written where the caller wants them (with the affine step of tensmath's
//! `linear_rows`), several tokens' laid out a weight row at a time (tensmath's `linear::products`) and then
//! [`Gpu::finish_rows`], the fast mode's packing and its products, and the fast mode's input for formats it packs
//! without integer kernels here ([`Rewrite`]). Every value is the bits of tensmath's.
//!
//! What tensmath-cuda does on an NVIDIA GPU's tensor cores (FP4, BF16 and many-token tiles) and its mixtures'
//! products are not here: their "covers" answer false and the calls are refused ([`Error::Unsupported`]), so that a
//! caller takes its general way, which gives the same bits.

use std::sync::Arc;

use tensmath::DTypeId;
use tensmath::linear::{FastCpu, Precision};
pub use tensmath::packing::Packing;

use crate::pool::PooledBuffer;
use crate::{
    Error, FAST_MANY_ROWS, FAST_ONE_ROWS, FAST_TWO_ROWS, FEW_BELOW, FEW_ROWS, Gpu, GpuBuffer, GpuVec, GpuWeights,
    ONE_ROWS, PRODUCTS_ROWS, Result, SIMDS_PER_GROUP, products_kernels,
};

/// Tokens from which tensmath-cuda lays out the fast products of many tokens in their own launch
/// ([`Gpu::product_mma_laid`]); here that is the fast products and [`Gpu::finish_rows`], as below it.
pub const FAST_TOKENS: usize = 16;

/// A run of a mixture's expert products: the expert, its first token, and how many tokens.
pub type ExpertRun = (usize, usize, usize);

/// Threads of a threadgroup for the kernels with a thread a value.
const BLOCK: usize = 256;

/// What the fast mode's exact products read in place of the activations, by the weights' format, where the format
/// has no integer kernel here: [`GpuWeights::fast_rewrite`], made by [`Gpu::rewrite`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rewrite {
    /// Rounded to bfloat16 (BF16 weights).
    Bf16,
    /// Packed, then dequantised (tensmath's `PackedRows::values`): what the CPU's fast mode multiplies such a format
    /// with.
    Dequantised(Packing),
}

/// `n` rows of `cols` activations packed for the fast mode (tensmath's `PackedRows`): the 8-bit values, a scale a
/// block and the block sums, in working memory. Made by [`Gpu::pack`].
#[derive(Debug)]
pub struct Packed {
    values: PooledBuffer,
    scales: PooledBuffer,
    sums: PooledBuffer,
    packing: Packing,
    n: usize,
    cols: usize,
}

impl Packed {
    /// The packing.
    pub fn packing(&self) -> Packing {
        self.packing
    }

    /// Rows packed.
    pub fn n(&self) -> usize {
        self.n
    }

    /// Values a row.
    pub fn cols(&self) -> usize {
        self.cols
    }
}

/// tensmath-cuda's input packed for its 4-bit products, which Metal does not have: never made here
/// ([`Gpu::pack_fp4`] refuses).
#[derive(Debug)]
pub struct PackedFp4 {
    dtype: DTypeId,
}

impl PackedFp4 {
    /// The format of the weights it was packed for.
    pub fn dtype(&self) -> DTypeId {
        self.dtype
    }
}

/// Where the products of many tokens go when laid out as `finish` lays them: token `t`'s values from element `at + t
/// * stride` of the destination, each as `v * scale + b` when `affine` (`b` from `bias`, by weight row, or 0).
#[derive(Debug, Clone, Copy)]
pub struct Laid<'a> {
    /// The element of the destination token 0's values start at.
    pub at: usize,
    /// Elements from one token's values to the next's.
    pub stride: usize,
    /// The bias of each weight row, added when `affine`.
    pub bias: Option<&'a GpuVec>,
    /// Whether each product becomes `v * scale + b`.
    pub affine: bool,
    /// The scale of the affine step.
    pub scale: f32,
}

/// One matrix of a one-token product of several matrices ([`Gpu::product_one_parts`], [`Gpu::product_fast_parts`]):
/// rows `first_row ..` of `weights`, written to `dst` from element `dst_at`, with `v * scale + b` when `affine`.
pub struct OnePart<'a> {
    /// The matrix.
    pub weights: &'a GpuWeights,
    /// The first of its rows multiplied.
    pub first_row: usize,
    /// How many rows are multiplied.
    pub rows: usize,
    /// Where the products go.
    pub dst: &'a mut GpuBuffer,
    /// The element of `dst` the first product goes to.
    pub dst_at: usize,
    /// The bias of each row, added when `affine`.
    pub bias: Option<&'a GpuVec>,
    /// Whether each product becomes `v * scale + b`.
    pub affine: bool,
    /// The scale of the affine step.
    pub scale: f32,
}

/// Weights for one use: the matrix placed when the model was loaded, or a copy made for this use.
#[derive(Debug)]
pub enum OnGpu<'a> {
    /// The copy placed when the model was loaded.
    Resident(&'a GpuWeights),
    /// A copy made for this use, freed when dropped.
    Staged(GpuWeights),
}

impl std::ops::Deref for OnGpu<'_> {
    type Target = GpuWeights;
    fn deref(&self) -> &GpuWeights {
        match self {
            OnGpu::Resident(weights) => weights,
            OnGpu::Staged(weights) => weights,
        }
    }
}

/// The kernel, the threadgroups and the threads of an exact product of `rows` rows of `w` with `n` tokens.
fn exact_plan(gpu: &Gpu, w: &GpuWeights, rows: usize, n: usize) -> Result<(&'static str, usize, usize)> {
    let [one, few, more] = products_kernels(w.dtype).ok_or(Error::format(w.dtype))?;
    let (kernel, rows_per_simd) = match (n, rows) {
        (1, r) if r < FEW_BELOW => (few, FEW_ROWS),
        (1, _) => (one, ONE_ROWS),
        _ => (more, PRODUCTS_ROWS),
    };
    let per_group = SIMDS_PER_GROUP.min(gpu.device.max_threads(kernel)? / 32).max(1);
    Ok((kernel, rows.div_ceil(rows_per_simd * per_group), 32 * per_group))
}

/// The threadgroups along the tokens of an exact product of `n` tokens: products_<format> takes chunks of
/// PRODUCTS_CHUNK tokens, the one-token kernels one.
fn token_chunks(n: usize) -> usize {
    if n > 1 { n.div_ceil(crate::PRODUCTS_CHUNK) } else { 1 }
}

/// The fast kernel, threadgroups and threads of a fast product of `rows` rows of `w` with `n` packed tokens, and the
/// packing it reads.
fn fast_plan(gpu: &Gpu, w: &GpuWeights, rows: usize, n: usize) -> Result<(&'static str, usize, usize)> {
    let (one, two, many) = match w.dtype {
        DTypeId::GgmlQ4K => ("fast_one_q4_k", "fast_two_q4_k", "fast_many_q4_k"),
        DTypeId::GgmlQ5K => ("fast_one_q5_k", "fast_two_q5_k", "fast_many_q5_k"),
        DTypeId::GgmlQ6K => ("fast_one_q6_k", "fast_two_q6_k", "fast_many_q6_k"),
        DTypeId::GgmlQ8_0 => ("fast_one_q8_0", "fast_two_q8_0", "fast_many_q8_0"),
        DTypeId::GgmlQ4_0 => ("fast_one_q4_0", "fast_two_q4_0", "fast_many_q4_0"),
        DTypeId::GgmlQ5_0 => ("fast_one_q5_0", "fast_two_q5_0", "fast_many_q5_0"),
        DTypeId::GgmlQ4_1 => ("fast_one_q4_1", "fast_two_q4_1", "fast_many_q4_1"),
        DTypeId::GgmlQ5_1 => ("fast_one_q5_1", "fast_two_q5_1", "fast_many_q5_1"),
        DTypeId::GgmlQ2K => ("fast_one_q2_k", "fast_two_q2_k", "fast_many_q2_k"),
        DTypeId::GgmlQ3K => ("fast_one_q3_k", "fast_two_q3_k", "fast_many_q3_k"),
        DTypeId::GgmlIq4Xs => ("fast_one_iq4_xs", "fast_two_iq4_xs", "fast_many_iq4_xs"),
        DTypeId::GgmlIq4Nl => ("fast_one_iq4_nl", "fast_two_iq4_nl", "fast_many_iq4_nl"),
        DTypeId::GgmlMxfp4 => ("fast_one_mxfp4", "fast_two_mxfp4", "fast_many_mxfp4"),
        DTypeId::GgmlIq2Xxs => ("fast_one_iq2_xxs", "fast_two_iq2_xxs", "fast_many_iq2_xxs"),
        DTypeId::GgmlIq2Xs => ("fast_one_iq2_xs", "fast_two_iq2_xs", "fast_many_iq2_xs"),
        DTypeId::GgmlIq2S => ("fast_one_iq2_s", "fast_two_iq2_s", "fast_many_iq2_s"),
        DTypeId::GgmlIq3Xxs => ("fast_one_iq3_xxs", "fast_two_iq3_xxs", "fast_many_iq3_xxs"),
        DTypeId::GgmlIq3S => ("fast_one_iq3_s", "fast_two_iq3_s", "fast_many_iq3_s"),
        DTypeId::GgmlIq1S => ("fast_one_iq1_s", "fast_two_iq1_s", "fast_many_iq1_s"),
        DTypeId::GgmlIq1M => ("fast_one_iq1_m", "fast_two_iq1_m", "fast_many_iq1_m"),
        DTypeId::GgmlTq1_0 => ("fast_one_tq1_0", "fast_two_tq1_0", "fast_many_tq1_0"),
        DTypeId::GgmlTq2_0 => ("fast_one_tq2_0", "fast_two_tq2_0", "fast_many_tq2_0"),
        DTypeId::GgmlNvfp4 => ("fast_one_nvfp4", "fast_two_nvfp4", "fast_many_nvfp4"),
        DTypeId::GgmlQ2_0 => ("fast_one_q2_0", "fast_two_q2_0", "fast_many_q2_0"),
        other => return Err(Error::format(other)),
    };
    let (kernel, rows_per_simd) = match n {
        1 => (one, FAST_ONE_ROWS),
        2 => (two, FAST_TWO_ROWS),
        _ => (many, FAST_MANY_ROWS),
    };
    // One token of the 32-value formats: a lane a row (`fast_rows_<format>`).
    let rows_kernel = match w.dtype {
        DTypeId::GgmlQ8_0 => Some("fast_rows_q8_0"),
        DTypeId::GgmlQ4_0 => Some("fast_rows_q4_0"),
        DTypeId::GgmlQ5_0 => Some("fast_rows_q5_0"),
        DTypeId::GgmlQ4_1 => Some("fast_rows_q4_1"),
        DTypeId::GgmlQ5_1 => Some("fast_rows_q5_1"),
        DTypeId::GgmlIq4Nl => Some("fast_rows_iq4_nl"),
        DTypeId::GgmlMxfp4 => Some("fast_rows_mxfp4"),
        DTypeId::GgmlQ2_0 => Some("fast_rows_q2_0"),
        _ => None,
    };
    let (kernel, rows_per_simd) = match (n, rows_kernel) {
        (1, Some(k)) => (k, crate::FAST_ROW_LANES),
        _ => (kernel, rows_per_simd),
    };
    // NVFP4's kernels take a row a lane for any number of tokens.
    let rows_per_simd = if w.dtype == DTypeId::GgmlNvfp4 { crate::FAST_ROW_LANES } else { rows_per_simd };
    let per_group = SIMDS_PER_GROUP.min(gpu.device.max_threads(kernel)? / 32).max(1);
    Ok((kernel, rows.div_ceil(rows_per_simd * per_group), 32 * per_group))
}

/// Whether `dtype` has fast kernels here (`fast_plan`).
fn has_fast_kernels(dtype: DTypeId) -> bool {
    matches!(
        dtype,
        DTypeId::GgmlQ2_0
            | DTypeId::GgmlQ4K
            | DTypeId::GgmlQ5K
            | DTypeId::GgmlQ6K
            | DTypeId::GgmlQ8_0
            | DTypeId::GgmlQ4_0
            | DTypeId::GgmlQ5_0
            | DTypeId::GgmlQ4_1
            | DTypeId::GgmlQ5_1
            | DTypeId::GgmlQ2K
            | DTypeId::GgmlQ3K
            | DTypeId::GgmlIq4Xs
            | DTypeId::GgmlIq4Nl
            | DTypeId::GgmlMxfp4
            | DTypeId::GgmlIq2Xxs
            | DTypeId::GgmlIq2Xs
            | DTypeId::GgmlIq2S
            | DTypeId::GgmlIq3Xxs
            | DTypeId::GgmlIq3S
            | DTypeId::GgmlIq1S
            | DTypeId::GgmlIq1M
            | DTypeId::GgmlTq1_0
            | DTypeId::GgmlTq2_0
            | DTypeId::GgmlNvfp4
    )
}

/// The bytes of a product kernel's shape (cols, row_bytes, first, rows, n), each 32 bits.
fn shape(w: &GpuWeights, first: usize, rows: usize, n: usize) -> Result<Vec<u8>> {
    crate::shape_bytes(&[w.cols, w.row_bytes, first, rows, n])
}

/// The affine step of a product written by its own kernel: the bias of each row (by the matrix's row) or none, and
/// the scale.
type Affine<'a> = Option<(Option<&'a GpuVec>, f32)>;

/// Checks that rows `first .. first + rows` are the matrix's.
fn check_rows(w: &GpuWeights, first: usize, rows: usize) -> Result<()> {
    if first.checked_add(rows).is_none_or(|end| end > w.rows) {
        return Err(Error::Shape(format!("rows {first}..+{rows} of a matrix of {}", w.rows)));
    }
    Ok(())
}

/// The byte offset of `count` floats from element `at` of `b`, checked to lie inside it.
fn floats_at(b: &GpuBuffer, at: usize, count: usize) -> Result<usize> {
    let (Some(offset), Some(len)) = (at.checked_mul(4), count.checked_mul(4)) else {
        return Err(Error::OutOfBounds { offset: at, len: count, size: b.len() });
    };
    b.check_range(offset, len)?;
    Ok(offset)
}

impl GpuWeights {
    /// A copy of `bytes` for one use (tensmath-cuda copies streamed weights in this way): on a Mac, as
    /// [`upload`](Self::upload), into the memory the CPU and the GPU share. `None` where `upload` gives it.
    ///
    /// # Errors
    ///
    /// As for `upload`.
    pub fn stage(gpu: &Arc<Gpu>, dtype: DTypeId, bytes: &[u8], row_bytes: usize, cols: usize) -> Result<Option<Self>> {
        GpuWeights::upload(gpu, dtype, bytes, row_bytes, cols)
    }

    /// The packing a fast product with these weights reads: where tensmath's fast mode multiplies them with integer
    /// products (`linear::fast_cpu`), whose kernels are here for every format with exact ones.
    pub fn fast_packing(&self) -> Option<Packing> {
        match tensmath::linear::fast_cpu(self.dtype, self.row_bytes, self.cols) {
            FastCpu::Integer(p) if has_fast_kernels(self.dtype) => Some(p),
            _ => None,
        }
    }

    /// What the fast mode's exact products with these weights read in place of the activations ([`Rewrite`]), as
    /// tensmath's fast mode does (`linear::fast_cpu`): rounded to bfloat16 for BF16, packed and dequantised for the
    /// formats it multiplies so; None where it reads them as they are (F32, F16) or uses integer products.
    ///
    /// Q8_1's dequantised form is Q8_0's (its block sums are not values).
    pub fn fast_rewrite(&self) -> Option<Rewrite> {
        match tensmath::linear::fast_cpu(self.dtype, self.row_bytes, self.cols) {
            FastCpu::Bf16 => Some(Rewrite::Bf16),
            FastCpu::Dequantised(Packing::Q8_1) => Some(Rewrite::Dequantised(Packing::Q8_0)),
            FastCpu::Dequantised(p) => Some(Rewrite::Dequantised(p)),
            FastCpu::Integer(_) | FastCpu::Exact => None,
        }
    }

    /// Whether the fast mode multiplies a mixture's experts in these weights all in one launch
    /// ([`Gpu::products_moe_fast`]): every format with fast kernels.
    pub fn grouped_fast(&self) -> bool {
        moe_kernels(self.dtype).is_some_and(|k| k.2.is_some())
    }
}

impl Gpu {
    /// Whether the GPU multiplies weights of the format `dtype`.
    pub fn supports(&self, dtype: DTypeId) -> bool {
        products_kernels(dtype).is_some()
    }

    /// `n` rows of `cols` values of `x` from element `x_at` packed for the fast mode as `packing` says: tensmath's
    /// `PackedRows::pack`, the same values, scales and sums.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] if `cols` is not whole blocks; [`Error::OutOfBounds`] if `x` is too small; [`Error::Metal`]
    /// if Metal has no memory.
    pub fn pack(&self, x: &GpuBuffer, x_at: usize, n: usize, cols: usize, packing: Packing) -> Result<Packed> {
        let block = packing.block();
        if n == 0 || cols == 0 || !cols.is_multiple_of(block) {
            return Err(Error::Shape(format!("{n} rows of {cols} values are not whole blocks of {block}")));
        }
        let xo = floats_at(x, x_at, n * cols)?;
        let blocks = n * cols / block;
        // The sums' bytes: Q8_K's 24 shorts a block, Q8_0's one, Q8_1's float.
        let sums = match packing {
            Packing::Q8K => 2 * 24 * blocks,
            Packing::Q8_0 => 2 * blocks,
            Packing::Q8_1 => 4 * blocks,
        };
        let pool = &self.scratch;
        let packed = Packed {
            values: pool.take(n * cols)?,
            scales: pool.take(4 * blocks)?,
            sums: pool.take(sums)?,
            packing,
            n,
            cols,
        };
        let bytes = crate::shape_bytes(&[n * cols, blocks])?;
        let buffers = [(x, xo), (packed.values.buffer(), 0), (packed.scales.buffer(), 0), (packed.sums.buffer(), 0)];
        let (kernel, groups, threads) = match packing {
            Packing::Q8K => ("pack_q8k", blocks.div_ceil(8), 256),
            Packing::Q8_0 => ("pack_q8_0", blocks.div_ceil(BLOCK), BLOCK),
            Packing::Q8_1 => ("pack_q8_1", blocks.div_ceil(BLOCK), BLOCK),
        };
        // SAFETY: pack_q8k, pack_q8_0 and pack_q8_1(x, values, scales, sums, PackShape), a SIMD group a block of 256 or
        // a thread a block of 32: they read the n * cols values of x from the offset (checked) and write `blocks`
        // blocks of values, scales and sums (the buffers above hold them); threads past the last block write nothing.
        unsafe { self.queue(kernel, [groups, 1, 1], [threads, 1, 1], &buffers, &bytes) }?;
        Ok(packed)
    }

    /// `n` rows of `cols` values of `x` from element `x_at` as the fast mode's exact products read them for weights
    /// whose [`GpuWeights::fast_rewrite`] is `rewrite`: rounded to bfloat16, or packed and dequantised.
    ///
    /// # Errors
    ///
    /// As for [`pack`](Self::pack).
    pub fn rewrite(&self, x: &GpuBuffer, x_at: usize, n: usize, cols: usize, rewrite: Rewrite) -> Result<PooledBuffer> {
        let count = n * cols;
        let xo = floats_at(x, x_at, count)?;
        let out = self.scratch(count)?;
        match rewrite {
            Rewrite::Bf16 => {
                let bytes = crate::shape_bytes(&[count])?;
                // SAFETY: round_bf16(const float* x, float* y, Count): count values of each (checked; `out` holds
                // count floats).
                unsafe {
                    self.queue(
                        "round_bf16",
                        [count.div_ceil(BLOCK), 1, 1],
                        [BLOCK, 1, 1],
                        &[(x, xo), (out.buffer(), 0)],
                        &bytes,
                    )
                }?;
            }
            Rewrite::Dequantised(packing) => {
                let packed = self.pack(x, x_at, n, cols, packing)?;
                let bytes = crate::shape_bytes(&[count, packing.block()])?;
                // SAFETY: dequantise_packed(const char* qs, const float* d, float* out, DequantShape): count values of
                // qs and out and count / block scales, which the packing holds.
                unsafe {
                    self.queue(
                        "dequantise_packed",
                        [count.div_ceil(BLOCK), 1, 1],
                        [BLOCK, 1, 1],
                        &[(packed.values.buffer(), 0), (packed.scales.buffer(), 0), (out.buffer(), 0)],
                        &bytes,
                    )
                }?;
            }
        }
        Ok(out)
    }

    /// Queues the exact products of rows `first .. first + rows` of `w` with `n` tokens of `x` (byte offset `xo`)
    /// into `y` from byte `yo`, a weight row's `n` values together.
    #[allow(clippy::too_many_arguments)]
    fn exact_into(
        &self,
        w: &GpuWeights,
        first: usize,
        rows: usize,
        x: &GpuBuffer,
        xo: usize,
        n: usize,
        y: &GpuBuffer,
        yo: usize,
    ) -> Result<()> {
        check_rows(w, first, rows)?;
        x.check_range(xo, 4 * n * w.cols)?;
        y.check_range(yo, 4 * rows * n)?;
        if rows == 0 || n == 0 {
            return Ok(());
        }
        let bytes = shape(w, first, rows, n)?;
        // A prompt: the staged kernel, where the rows are whole blocks of the format.
        let block = w.dtype.info().block.map_or(32, |b| b.elements as usize);
        if let Some(kernel) =
            crate::staged_kernel(w.dtype).filter(|_| n >= crate::STAGED_FROM && w.cols.is_multiple_of(block.max(32)))
        {
            // SAFETY: staged_<format>(weights, x, y, Shape), threadgroups of 256 threads, grid (ceil(rows / 8),
            // ceil(n / 32)): threadgroup (i, j) reads rows first + 8 i .. (clamped below `rows`: inside the matrix,
            // checked), the tokens 32 j .. below n of x and writes y[r * n + t] for r < rows and t < n alone (inside
            // from the offsets: checked); the rows are whole blocks (checked), so no position is past a block.
            return unsafe {
                self.queue_weights(
                    kernel,
                    [rows.div_ceil(8), n.div_ceil(32), 1],
                    [256, 1, 1],
                    w,
                    &[(x, xo), (y, yo)],
                    &bytes,
                )
            };
        }
        let (kernel, groups, threads) = exact_plan(self, w, rows, n)?;
        // SAFETY: one_, few_ and products_<format>(weights, x, y, Shape): a SIMD group reads rows first + r of the
        // weights for its r < rows (inside the matrix: checked), the n tokens' cols values of x and writes y[r * n +
        // t] (both inside their buffers from the offsets: checked).
        unsafe {
            self.queue_weights(kernel, [groups, token_chunks(n), 1], [threads, 1, 1], w, &[(x, xo), (y, yo)], &bytes)
        }
    }

    /// Queues the fast products of rows `first .. first + rows` of `w` with the packed tokens into `y` from byte
    /// `yo`, a weight row's values together, each as `v * scale + b` with `affine` (b the bias of the matrix's row
    /// `first + r`, or 0): applied as the one-, two- and many-token kernels write them, else after.
    #[allow(clippy::too_many_arguments)]
    fn fast_into(
        &self,
        w: &GpuWeights,
        first: usize,
        rows: usize,
        packed: &Packed,
        y: &GpuBuffer,
        yo: usize,
        affine: Affine<'_>,
    ) -> Result<()> {
        check_rows(w, first, rows)?;
        if w.fast_packing() != Some(packed.packing) || packed.cols != w.cols {
            return Err(Error::Shape(format!(
                "fast products of {:?} rows of {} values with {:?} packing of rows of {}",
                w.dtype, w.cols, packed.packing, packed.cols
            )));
        }
        y.check_range(yo, 4 * rows * packed.n)?;
        if let Some((Some(b), _)) = affine
            && b.len() < first + rows
        {
            return Err(Error::Shape(format!("a bias of {} values for rows {first}..+{rows}", b.len())));
        }
        if rows == 0 {
            return Ok(());
        }
        // Many tokens of Q4_K: the matrix units (Metal 4's tensor operations) where the GPU has them, else the
        // SIMD-group matrices; a tile of 64 rows by 32 tokens a threadgroup of 128 threads either way.
        let (on, bias, scale) = match affine {
            Some((bias, scale)) => (true, bias, scale),
            None => (false, None, 1.0),
        };
        let bytes = crate::fast_shape(w, first, rows, packed.n, on, bias.is_some(), scale)?;
        let tensor_kernel = match w.dtype {
            DTypeId::GgmlQ4K => Some("tensor_q4_k"),
            DTypeId::GgmlQ5K => Some("tensor_q5_k"),
            DTypeId::GgmlQ3K => Some("tensor_q3_k"),
            DTypeId::GgmlQ2K => Some("tensor_q2_k"),
            DTypeId::GgmlIq4Xs => Some("tensor_iq4_xs"),
            DTypeId::GgmlIq2Xxs => Some("tensor_iq2_xxs"),
            DTypeId::GgmlIq2Xs => Some("tensor_iq2_xs"),
            DTypeId::GgmlIq2S => Some("tensor_iq2_s"),
            DTypeId::GgmlIq3Xxs => Some("tensor_iq3_xxs"),
            DTypeId::GgmlIq3S => Some("tensor_iq3_s"),
            DTypeId::GgmlIq1S => Some("tensor_iq1_s"),
            DTypeId::GgmlIq1M => Some("tensor_iq1_m"),
            DTypeId::GgmlTq1_0 => Some("tensor_tq1_0"),
            DTypeId::GgmlTq2_0 => Some("tensor_tq2_0"),
            DTypeId::GgmlQ6K => Some("tensor_q6_k"),
            DTypeId::GgmlQ8_0 => Some("tensor_q8_0"),
            DTypeId::GgmlQ4_0 => Some("tensor_q4_0"),
            DTypeId::GgmlQ5_0 => Some("tensor_q5_0"),
            DTypeId::GgmlIq4Nl => Some("tensor_iq4_nl"),
            DTypeId::GgmlMxfp4 => Some("tensor_mxfp4"),
            DTypeId::GgmlQ2_0 => Some("tensor_q2_0"),
            _ => None,
        }
        .filter(|_| packed.n >= self.tiles_from(w.dtype));
        if let (Some(kernel), Some(lib)) = (tensor_kernel, self.device.tiles()) {
            let buffers = [
                (&w.buffer.buffer, w.offset),
                (&packed.values.buffer().inner, 0),
                (&packed.scales.buffer().inner, 0),
                (&packed.sums.buffer().inner, 0),
                (&y.inner, yo),
            ];
            // SAFETY: tensor_<format>(weights, values, scales, sums, y, FastShape), threadgroups of 128 threads,
            // grid
            // (ceil(rows / 64), ceil(n / 32)): threadgroup (i, j) reads rows first + 64 i .. (clamped below `rows`,
            // inside the matrix: checked) and the packed tokens 32 j .. below n through tensors of those extents, their
            // scales and sums, and writes y[r * n + t] for r < rows and t < n alone (inside from the offset: checked).
            unsafe {
                self.device.enqueue(
                    Some(lib),
                    kernel,
                    [rows.div_ceil(64), packed.n.div_ceil(32), 1],
                    [128, 1, 1],
                    &buffers,
                    &bytes,
                )
            }?;
            return self.affine_after(y, yo, rows, packed.n, first, affine);
        }
        let packed_buffers = [(packed.values.buffer(), 0), (packed.scales.buffer(), 0), (packed.sums.buffer(), 0)];
        if w.dtype == DTypeId::GgmlQ4K && packed.n >= Gpu::matrices_from() {
            let mut buffers = packed_buffers.to_vec();
            buffers.push((y, yo));
            let groups = [rows.div_ceil(64), packed.n.div_ceil(32), 1];
            // SAFETY: fast_mm_q4_k(weights, values, scales, sums, y, FastShape): threadgroup (i, j), its tile clamped
            // below `rows` and n, reads rows first + r for its r < rows (inside: checked), the n packed rows of cols
            // values with their scales and sums (checked) and writes y[r * n + t] (inside from the offset: checked).
            unsafe { self.queue_weights("fast_mm_q4_k", groups, [128, 1, 1], w, &buffers, &bytes) }?;
            return self.affine_after(y, yo, rows, packed.n, first, affine);
        }
        let (kernel, groups, threads) = fast_plan(self, w, rows, packed.n)?;
        let mut buffers = packed_buffers.to_vec();
        buffers.push((y, yo));
        buffers.push((bias.map_or(y, |b| &b.buffer), 0));
        // SAFETY: fast_one_, fast_two_ and fast_many_<format>(weights, values, scales, sums, y, bias, FastShape): a SIMD
        // group reads rows first + r for its r < rows (inside: checked), the n packed rows of cols values with their
        // scales and sums (the packing of cols values: checked), bias[first + r] with a bias (long enough: checked; y
        // in its place is not read), and writes y[r * n + t] (inside from the offset: checked).
        unsafe { self.queue_weights(kernel, [groups, 1, 1], [threads, 1, 1], w, &buffers, &bytes) }
    }

    /// The affine step after products a kernel wrote without it (one token, the only call with a step, takes the
    /// kernels that apply it themselves).
    fn affine_after(
        &self,
        y: &GpuBuffer,
        yo: usize,
        rows: usize,
        n: usize,
        first: usize,
        affine: Affine<'_>,
    ) -> Result<()> {
        match affine {
            Some((bias, scale)) if n == 1 => self.affine(y, yo, rows, bias, first, scale),
            Some(_) => Err(Error::Shape("an affine step on products of more than one token".into())),
            None => Ok(()),
        }
    }

    /// Queues kernel `name` with `w`'s weights as argument 0 and `buffers` after them.
    ///
    /// # Safety
    ///
    /// As for `queue`, the weights' memory at their offset counting as the first buffer.
    unsafe fn queue_weights(
        &self,
        name: &'static str,
        groups: [usize; 3],
        threads: [usize; 3],
        w: &GpuWeights,
        buffers: &[(&GpuBuffer, usize)],
        bytes: &[u8],
    ) -> Result<()> {
        let mut all = vec![(&w.buffer.buffer, w.offset)];
        all.extend(buffers.iter().map(|(b, offset)| (&b.inner, *offset)));
        // SAFETY: the caller's promise, passed on.
        unsafe { self.device.enqueue(None, name, groups, threads, &all, bytes) }
    }

    /// Queues the affine step on `rows` values of `dst` from byte `offset`: `v * scale + b`, b from `bias` (element
    /// `bias_at` on) or 0.
    fn affine(
        &self,
        dst: &GpuBuffer,
        offset: usize,
        rows: usize,
        bias: Option<&GpuVec>,
        bias_at: usize,
        scale: f32,
    ) -> Result<()> {
        let (bias_buffer, bias_offset) = match bias {
            Some(b) if b.len() >= bias_at + rows => (&b.buffer, 4 * bias_at),
            Some(b) => return Err(Error::Shape(format!("a bias of {} values for rows {bias_at}..+{rows}", b.len()))),
            None => (dst, offset),
        };
        let mut bytes = crate::shape_bytes(&[rows, usize::from(bias.is_some())])?;
        bytes.extend(scale.to_le_bytes());
        // SAFETY: affine_rows(float* y, const float* bias, AffineShape): `rows` values of y from the offset (the
        // caller checked) and of the bias from its offset (checked above; not read without a bias).
        unsafe {
            self.queue(
                "affine_rows",
                [rows.div_ceil(BLOCK), 1, 1],
                [BLOCK, 1, 1],
                &[(dst, offset), (bias_buffer, bias_offset)],
                &bytes,
            )
        }
    }

    /// One token's exact products with rows `first_row .. first_row + rows` of `weights`, the token from element
    /// `x_at` of `x`, into `dst` from element `dst_at`, each as `v * scale + b` when `affine` (b from `bias` by
    /// row, or 0): tensmath's `linear_rows` of one token.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] for rows outside the matrix or a bias too short; [`Error::OutOfBounds`] for a range outside
    /// its buffer; [`Error::Unsupported`] for a format without a kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn product_one_into(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        x: &GpuBuffer,
        x_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        let xo = floats_at(x, x_at, weights.cols)?;
        let dso = floats_at(dst, dst_at, rows)?;
        self.exact_into(weights, first_row, rows, x, xo, 1, dst, dso)?;
        if affine && rows > 0 {
            self.affine(dst, dso, rows, bias, first_row, scale)?;
        }
        Ok(())
    }

    /// [`product_one_into`](Self::product_one_into) of each part, the token from element `x_at` of `x`. Returns
    /// true: every part is done (tensmath-cuda merges two or three into one launch and says false where it cannot;
    /// here each is its own, the same bits).
    ///
    /// # Errors
    ///
    /// As for `product_one_into`.
    pub fn product_one_parts(&self, parts: &mut [OnePart<'_>], x: &GpuBuffer, x_at: usize) -> Result<bool> {
        for p in parts.iter_mut() {
            let (w, first, rows, at, bias, affine, scale) =
                (p.weights, p.first_row, p.rows, p.dst_at, p.bias, p.affine, p.scale);
            self.product_one_into(w, first, rows, x, x_at, p.dst, at, bias, affine, scale)?;
        }
        Ok(true)
    }

    /// Which packing a fast product of every part reads, if every part has fast kernels with one packing (and so
    /// the fast products take them); None otherwise.
    pub fn products_fast_cover(parts: &[(&GpuWeights, usize, usize)], n: usize) -> Option<Packing> {
        let first = parts.first()?.0.fast_packing()?;
        let all = parts.iter().all(|(w, _, _)| w.fast_packing() == Some(first) && w.cols.is_multiple_of(first.block()));
        (n > 0 && all).then_some(first)
    }

    /// One token's fast products with rows `first_row ..` of `weights`, the token packed, into `dst` from element
    /// `dst_at`, with the affine step as [`product_one_into`](Self::product_one_into).
    ///
    /// # Errors
    ///
    /// As for `product_one_into`; [`Error::Shape`] also if the packing is not the weights' or of more than one
    /// token.
    #[allow(clippy::too_many_arguments)]
    pub fn product_fast_into(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        packed: &Packed,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        if packed.n != 1 {
            return Err(Error::Shape(format!("one token's products with {} packed tokens", packed.n)));
        }
        let dso = floats_at(dst, dst_at, rows)?;
        self.fast_into(weights, first_row, rows, packed, dst, dso, affine.then_some((bias, scale)))
    }

    /// [`product_fast_into`](Self::product_fast_into) of each part. Returns false, having done nothing, if a part's
    /// weights do not read this packing; true when every part is done.
    ///
    /// # Errors
    ///
    /// As for `product_fast_into`.
    pub fn product_fast_parts(&self, parts: &mut [OnePart<'_>], packed: &Packed) -> Result<bool> {
        if parts.iter().any(|p| p.weights.fast_packing() != Some(packed.packing) || p.weights.cols != packed.cols) {
            return Ok(false);
        }
        for p in parts.iter_mut() {
            let (w, first, rows, at, bias, affine, scale) =
                (p.weights, p.first_row, p.rows, p.dst_at, p.bias, p.affine, p.scale);
            self.product_fast_into(w, first, rows, packed, p.dst, at, bias, affine, scale)?;
        }
        Ok(true)
    }

    /// The fast products of every part `(weights, first row, rows)` with the packed tokens into `y` from element 0,
    /// part after part, each a weight row's `n` values together (tensmath's `linear::products`, fast).
    ///
    /// # Errors
    ///
    /// As for [`product_fast_into`](Self::product_fast_into).
    pub fn products_fast(
        &self,
        parts: &[(&GpuWeights, usize, usize)],
        packed: &Packed,
        y: &mut GpuBuffer,
    ) -> Result<()> {
        let mut at = 0;
        for &(w, first, rows) in parts {
            self.fast_into(w, first, rows, packed, y, 4 * at, None)?;
            at += rows * packed.n;
        }
        Ok(())
    }

    /// The fast products of rows `first_row ..` of `weights` with the packed tokens, laid out as `laid` says: the
    /// fast products and [`finish_rows`](Self::finish_rows) (tensmath-cuda does it in one launch on its tensor
    /// cores).
    ///
    /// # Errors
    ///
    /// As for `products_fast` and `finish_rows`.
    pub fn product_mma_laid(
        &self,
        weights: &GpuWeights,
        first_row: usize,
        rows: usize,
        packed: &Packed,
        dst: &mut GpuBuffer,
        laid: Laid,
    ) -> Result<()> {
        let n = packed.n;
        // On the matrix units, where the GPU has them: the product written laid out, in one launch.
        let laid_kernel = match weights.dtype {
            DTypeId::GgmlQ4K => Some("tensor_laid_q4_k"),
            DTypeId::GgmlQ5K => Some("tensor_laid_q5_k"),
            DTypeId::GgmlQ3K => Some("tensor_laid_q3_k"),
            DTypeId::GgmlQ2K => Some("tensor_laid_q2_k"),
            DTypeId::GgmlIq4Xs => Some("tensor_laid_iq4_xs"),
            DTypeId::GgmlIq2Xxs => Some("tensor_laid_iq2_xxs"),
            DTypeId::GgmlIq2Xs => Some("tensor_laid_iq2_xs"),
            DTypeId::GgmlIq2S => Some("tensor_laid_iq2_s"),
            DTypeId::GgmlIq3Xxs => Some("tensor_laid_iq3_xxs"),
            DTypeId::GgmlIq3S => Some("tensor_laid_iq3_s"),
            DTypeId::GgmlIq1S => Some("tensor_laid_iq1_s"),
            DTypeId::GgmlIq1M => Some("tensor_laid_iq1_m"),
            DTypeId::GgmlTq1_0 => Some("tensor_laid_tq1_0"),
            DTypeId::GgmlTq2_0 => Some("tensor_laid_tq2_0"),
            DTypeId::GgmlQ6K => Some("tensor_laid_q6_k"),
            DTypeId::GgmlQ8_0 => Some("tensor_q8_0_laid"),
            DTypeId::GgmlQ4_0 => Some("tensor_q4_0_laid"),
            DTypeId::GgmlQ5_0 => Some("tensor_q5_0_laid"),
            DTypeId::GgmlIq4Nl => Some("tensor_iq4_nl_laid"),
            DTypeId::GgmlMxfp4 => Some("tensor_mxfp4_laid"),
            DTypeId::GgmlQ2_0 => Some("tensor_q2_0_laid"),
            _ => None,
        }
        .filter(|_| n >= self.tiles_from(weights.dtype) && rows > 0 && weights.fast_packing() == Some(packed.packing));
        if let (Some(kernel), Some(lib)) = (laid_kernel, self.device.tiles()) {
            if packed.cols != weights.cols || first_row + rows > weights.rows || rows > laid.stride {
                return Err(Error::Shape(format!(
                    "rows {first_row}..+{rows} of {} laid out in steps of {} with packing of rows of {}",
                    weights.rows, laid.stride, packed.cols
                )));
            }
            dst.check_range(4 * laid.at, 4 * ((n - 1) * laid.stride + rows))?;
            if let Some(b) = laid.bias
                && b.len() < first_row + rows
            {
                return Err(Error::Shape(format!("a bias of {} values for rows {first_row}..+{rows}", b.len())));
            }
            let mut bytes =
                crate::fast_shape(weights, first_row, rows, n, laid.affine, laid.bias.is_some(), laid.scale)?;
            bytes.extend(crate::shape_bytes(&[laid.stride])?);
            let bias = laid.bias.map_or(&packed.values.buffer().inner, |b| &b.buffer.inner);
            let buffers = [
                (&weights.buffer.buffer, weights.offset),
                (&packed.values.buffer().inner, 0),
                (&packed.scales.buffer().inner, 0),
                (&packed.sums.buffer().inner, 0),
                (&dst.inner, 4 * laid.at),
                (bias, 0),
            ];
            // SAFETY: tensor_laid_<format> / tensor_<format>_laid(weights, values, scales, sums, y, bias, LaidShape),
            // threadgroups of 128 threads, grid (ceil(rows / 64), ceil(n / 32)): threadgroup (i, j) reads rows
            // first_row + 64 i .. clamped below `rows` (inside the matrix: checked), the packed tokens 32 j .. below n
            // (the packing of these weights' rows: checked) with their scales and sums, bias[first_row + r] for r <
            // rows only with a bias (long enough: checked; the packed values in its place are not read), and writes
            // y[t * stride + r] for t < n, r < rows <= stride (inside from the offset: checked).
            return unsafe {
                self.device.enqueue(
                    Some(lib),
                    kernel,
                    [rows.div_ceil(64), n.div_ceil(32), 1],
                    [128, 1, 1],
                    &buffers,
                    &bytes,
                )
            };
        }
        let mut by = self.scratch(rows * packed.n)?;
        self.products_fast(&[(weights, first_row, rows)], packed, by.buffer_mut())?;
        self.finish_rows(
            by.buffer(),
            0,
            dst,
            laid.at,
            laid.bias,
            first_row,
            n,
            rows,
            laid.stride,
            laid.affine,
            laid.scale,
        )
    }

    /// tensmath's `swiglu` of `n` rows of `cols` values of `g` (from element `g_at`) with `u` (from `u_at`), packed as
    /// `packing` says for the down projection's fast product: what `gate` then [`pack`](Self::pack) give. `g` is left
    /// as it was (the gated values go to working memory).
    ///
    /// # Errors
    ///
    /// As for `gate` and `pack`.
    #[allow(clippy::too_many_arguments)]
    pub fn swiglu_packed(
        &self,
        g: &GpuBuffer,
        g_at: usize,
        u: &GpuBuffer,
        u_at: usize,
        n: usize,
        cols: usize,
        packing: Packing,
    ) -> Result<Packed> {
        let count = n * cols;
        let mut gated = self.scratch(count)?;
        self.copy_f32(g, g_at, gated.buffer_mut(), 0, count)?;
        self.gate(gated.buffer_mut(), 0, u, u_at, count, None)?;
        self.pack(gated.buffer(), 0, n, cols, packing)
    }

    /// Whether the fast mode multiplies `weights` by many tokens on BF16 tensor cores: never here.
    pub fn bf16_mma_covers(&self, _weights: &GpuWeights, _n: usize) -> bool {
        false
    }

    /// tensmath-cuda's input rounded to bfloat16 for its tensor cores: refused here.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] always.
    pub fn pack_bf16(&self, _x: &GpuBuffer, _x_at: usize, _count: usize) -> Result<PooledBuffer> {
        Err(Error::not_here("BF16 tensor-core products"))
    }

    /// tensmath-cuda's BF16 tensor-core products: refused here ([`bf16_mma_covers`](Self::bf16_mma_covers) is
    /// false).
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] always.
    #[allow(clippy::too_many_arguments)]
    pub fn product_bf16_laid(
        &self,
        _weights: &GpuWeights,
        _first_row: usize,
        _rows: usize,
        _halves: &GpuBuffer,
        _n: usize,
        _dst: &mut GpuBuffer,
        _laid: Laid,
    ) -> Result<()> {
        Err(Error::not_here("BF16 tensor-core products"))
    }

    /// Whether the GPU has 4-bit floating-point products: not here.
    pub fn has_fp4(&self) -> bool {
        false
    }

    /// Whether the 4-bit prompt mode multiplies `weights`: never here.
    pub fn fp4_covers(&self, _weights: &GpuWeights) -> bool {
        false
    }

    /// tensmath-cuda's 4-bit packing of the input: refused here.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] always.
    pub fn pack_fp4(
        &self,
        _x: &GpuBuffer,
        _x_at: usize,
        _n: usize,
        _cols: usize,
        _dtype: DTypeId,
    ) -> Result<PackedFp4> {
        Err(Error::not_here("4-bit prompt products"))
    }

    /// tensmath-cuda's 4-bit products: refused here.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] always.
    #[allow(clippy::too_many_arguments)]
    pub fn product_fp4_laid(
        &self,
        _weights: &GpuWeights,
        _first_row: usize,
        _rows: usize,
        _packed: &PackedFp4,
        _dst: &mut GpuBuffer,
        _laid: Laid,
    ) -> Result<()> {
        Err(Error::not_here("4-bit prompt products"))
    }

    /// A mixture's experts' 4-bit products: refused here.
    ///
    /// # Errors
    ///
    /// [`Error::Unsupported`] always.
    #[allow(clippy::too_many_arguments)]
    pub fn products_moe_fp4(
        &self,
        _weights: &GpuWeights,
        _n_expert: usize,
        _expert_rows: usize,
        _row_offset: usize,
        _rows: usize,
        _runs: &[ExpertRun],
        _table: &GpuBuffer,
        _runs_at: usize,
        _packed: &PackedFp4,
        _dst: &mut GpuBuffer,
        _ld: usize,
        _scales: Option<&GpuVec>,
        _affine: bool,
    ) -> Result<()> {
        Err(Error::not_here("experts' products"))
    }

    /// Waits for every kernel queued so far (tensmath-cuda's name for [`wait`](Self::wait)).
    ///
    /// # Errors
    ///
    /// As for `wait`.
    pub fn synchronize(&self) -> Result<()> {
        self.wait()
    }
}

/// A mixture's kernels: one token's and a prompt's, exact, then fast where the format has them.
type MoeKernels = (&'static str, &'static str, Option<(&'static str, &'static str)>);

/// The kernels of a mixture's experts for `dtype`: one token's and a prompt's, exact, then fast where the format has
/// fast kernels.
fn moe_kernels(dtype: DTypeId) -> Option<MoeKernels> {
    Some(match dtype {
        DTypeId::Float32 => ("one_moe_f32", "products_moe_f32", None),
        DTypeId::Float16 => ("one_moe_f16", "products_moe_f16", None),
        DTypeId::Bfloat16 => ("one_moe_bf16", "products_moe_bf16", None),
        DTypeId::GgmlQ4_0 => ("one_moe_q4_0", "products_moe_q4_0", Some(("fast_one_moe_q4_0", "fast_moe_q4_0"))),
        DTypeId::GgmlQ5_0 => ("one_moe_q5_0", "products_moe_q5_0", Some(("fast_one_moe_q5_0", "fast_moe_q5_0"))),
        DTypeId::GgmlQ8_0 => ("one_moe_q8_0", "products_moe_q8_0", Some(("fast_one_moe_q8_0", "fast_moe_q8_0"))),
        DTypeId::GgmlQ4K => ("one_moe_q4_k", "products_moe_q4_k", Some(("fast_one_moe_q4_k", "fast_moe_q4_k"))),
        DTypeId::GgmlQ5K => ("one_moe_q5_k", "products_moe_q5_k", Some(("fast_one_moe_q5_k", "fast_moe_q5_k"))),
        DTypeId::GgmlQ6K => ("one_moe_q6_k", "products_moe_q6_k", Some(("fast_one_moe_q6_k", "fast_moe_q6_k"))),
        DTypeId::GgmlQ2K => ("one_moe_q2_k", "products_moe_q2_k", Some(("fast_one_moe_q2_k", "fast_moe_q2_k"))),
        DTypeId::GgmlQ3K => ("one_moe_q3_k", "products_moe_q3_k", Some(("fast_one_moe_q3_k", "fast_moe_q3_k"))),
        DTypeId::GgmlIq4Xs => {
            ("one_moe_iq4_xs", "products_moe_iq4_xs", Some(("fast_one_moe_iq4_xs", "fast_moe_iq4_xs")))
        }
        DTypeId::GgmlIq4Nl => {
            ("one_moe_iq4_nl", "products_moe_iq4_nl", Some(("fast_one_moe_iq4_nl", "fast_moe_iq4_nl")))
        }
        DTypeId::GgmlMxfp4 => ("one_moe_mxfp4", "products_moe_mxfp4", Some(("fast_one_moe_mxfp4", "fast_moe_mxfp4"))),
        DTypeId::GgmlQ4_1 => ("one_moe_q4_1", "products_moe_q4_1", Some(("fast_one_moe_q4_1", "fast_moe_q4_1"))),
        DTypeId::GgmlQ5_1 => ("one_moe_q5_1", "products_moe_q5_1", Some(("fast_one_moe_q5_1", "fast_moe_q5_1"))),
        DTypeId::GgmlIq2Xxs => {
            ("one_moe_iq2_xxs", "products_moe_iq2_xxs", Some(("fast_one_moe_iq2_xxs", "fast_moe_iq2_xxs")))
        }
        DTypeId::GgmlIq2Xs => {
            ("one_moe_iq2_xs", "products_moe_iq2_xs", Some(("fast_one_moe_iq2_xs", "fast_moe_iq2_xs")))
        }
        DTypeId::GgmlIq2S => ("one_moe_iq2_s", "products_moe_iq2_s", Some(("fast_one_moe_iq2_s", "fast_moe_iq2_s"))),
        DTypeId::GgmlIq3Xxs => {
            ("one_moe_iq3_xxs", "products_moe_iq3_xxs", Some(("fast_one_moe_iq3_xxs", "fast_moe_iq3_xxs")))
        }
        DTypeId::GgmlIq3S => ("one_moe_iq3_s", "products_moe_iq3_s", Some(("fast_one_moe_iq3_s", "fast_moe_iq3_s"))),
        DTypeId::GgmlIq1S => ("one_moe_iq1_s", "products_moe_iq1_s", Some(("fast_one_moe_iq1_s", "fast_moe_iq1_s"))),
        DTypeId::GgmlIq1M => ("one_moe_iq1_m", "products_moe_iq1_m", Some(("fast_one_moe_iq1_m", "fast_moe_iq1_m"))),
        DTypeId::GgmlTq1_0 => ("one_moe_tq1_0", "products_moe_tq1_0", Some(("fast_one_moe_tq1_0", "fast_moe_tq1_0"))),
        DTypeId::GgmlTq2_0 => ("one_moe_tq2_0", "products_moe_tq2_0", Some(("fast_one_moe_tq2_0", "fast_moe_tq2_0"))),
        DTypeId::GgmlNvfp4 => ("one_moe_nvfp4", "products_moe_nvfp4", Some(("fast_one_moe_nvfp4", "fast_moe_nvfp4"))),
        DTypeId::GgmlQ2_0 => ("one_moe_q2_0", "products_moe_q2_0", Some(("fast_one_moe_q2_0", "fast_moe_q2_0"))),
        DTypeId::GgmlQ1_0 => ("one_moe_q1_0", "products_moe_q1_0", None),
        _ => return None,
    })
}

/// The bytes of the expert kernels' MoeShape (and FastMoeShape's first eight words).
fn moe_shape(
    w: &GpuWeights,
    expert_rows: usize,
    row_offset: usize,
    rows: usize,
    step: usize,
    scaled: bool,
    affine: bool,
) -> Result<Vec<u8>> {
    crate::shape_bytes(&[
        w.cols,
        w.row_bytes,
        expert_rows,
        row_offset,
        rows,
        step,
        usize::from(scaled),
        usize::from(affine),
    ])
}

/// Checks the experts' rows: `n_expert` experts of `expert_rows` rows inside the matrix, and rows `row_offset ..
/// row_offset + rows` inside an expert.
fn check_experts(w: &GpuWeights, n_expert: usize, expert_rows: usize, row_offset: usize, rows: usize) -> Result<()> {
    if n_expert.checked_mul(expert_rows).is_none_or(|r| r > w.rows) || row_offset + rows > expert_rows {
        return Err(Error::Shape(format!(
            "rows {row_offset}..+{rows} of {n_expert} experts of {expert_rows} rows in a matrix of {}",
            w.rows
        )));
    }
    Ok(())
}

/// Checks a scale an expert.
fn check_scales(scales: Option<&GpuVec>, n_expert: usize) -> Result<()> {
    match scales {
        Some(s) if s.len() < n_expert => Err(Error::Shape(format!("{} scales for {n_expert} experts", s.len()))),
        _ => Ok(()),
    }
}

impl Gpu {
    /// One token's exact products with the experts it chose: slot `s` (of `slots`) takes expert `ids[s]` (from element
    /// `ids_at`), rows `row_offset .. row_offset + rows` of its `expert_rows`, with the input row at element `x_at + s *
    /// x_step` of `x`, into `dst` from element `dst_at + s * rows`; each value as `v * scales[e] + 0` when `affine` (a
    /// scale of 1 without `scales`): what one token's products and then `finish` compute for that expert's rows.
    ///
    /// # Errors
    ///
    /// [`Error::Shape`] for experts or rows outside the matrix; [`Error::OutOfBounds`] for a range outside its buffer;
    /// [`Error::Unsupported`] for a format without a kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn product_one_moe(
        &self,
        weights: &GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        ids: &GpuBuffer,
        ids_at: usize,
        slots: usize,
        x: &GpuBuffer,
        x_at: usize,
        x_step: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        scales: Option<&GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let (one, _, _) = moe_kernels(weights.dtype).ok_or(Error::format(weights.dtype))?;
        check_experts(weights, n_expert, expert_rows, row_offset, rows)?;
        check_scales(scales, n_expert)?;
        if slots == 0 || rows == 0 {
            return Ok(());
        }
        ids.check_range(4 * ids_at, 4 * slots)?;
        x.check_range(4 * x_at, 4 * ((slots - 1) * x_step + weights.cols))?;
        dst.check_range(4 * dst_at, 4 * slots * rows)?;
        let bytes = moe_shape(weights, expert_rows, row_offset, rows, x_step, scales.is_some(), affine)?;
        let per_group = SIMDS_PER_GROUP.min(self.device.max_threads(one)? / 32).max(1);
        let groups = [rows.div_ceil(crate::ONE_ROWS * per_group), slots, 1];
        let scale_buffer = scales.map_or(x, |s| &s.buffer);
        // SAFETY: one_moe_<format>(weights, ids, x, y, scales, MoeShape), grid (row groups, slots): slot s reads ids[s]
        // (inside, checked) and weight rows ids[s] * expert_rows + row_offset .. + rows, inside the matrix when every id
        // is below n_expert (the router's choices, which the caller promises; the experts' rows checked above), its input
        // row (checked) and scales[e] with a scale (checked), and writes `rows` values from dst_at + s * rows (checked).
        unsafe {
            self.queue_weights(
                one,
                groups,
                [32 * per_group, 1, 1],
                weights,
                &[(ids, 4 * ids_at), (x, 4 * x_at), (dst, 4 * dst_at), (scale_buffer, 0)],
                &bytes,
            )
        }
    }

    /// A prompt's exact products with a mixture's experts, run by run: run `(e, first, m)` of `runs` (the same three
    /// u32 a run in `table` from element `runs_at`) multiplies rows `row_offset .. row_offset + rows` of expert `e` with
    /// rows `first .. first + m` of `x` (rows of the matrix's width) and writes `dst[(first + t) * ld + r]`, each value
    /// as `v * scales[e] + 0` when `affine`.
    ///
    /// # Errors
    ///
    /// As for [`product_one_moe`](Self::product_one_moe); [`Error::Shape`] also for a run outside the products.
    #[allow(clippy::too_many_arguments)]
    pub fn products_moe_exact(
        &self,
        weights: &GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        runs: &[ExpertRun],
        table: &GpuBuffer,
        runs_at: usize,
        x: &GpuBuffer,
        dst: &mut GpuBuffer,
        ld: usize,
        scales: Option<&GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let (_, many, _) = moe_kernels(weights.dtype).ok_or(Error::format(weights.dtype))?;
        check_experts(weights, n_expert, expert_rows, row_offset, rows)?;
        check_scales(scales, n_expert)?;
        if rows > ld {
            return Err(Error::Shape(format!("{rows} rows in token rows of {ld}")));
        }
        for &(e, first, m) in runs {
            if e >= n_expert || (first + m) * weights.cols * 4 > x.len() || (first + m) * ld * 4 > dst.len() {
                return Err(Error::Shape(format!("expert {e}'s rows {first}..{} outside the products", first + m)));
            }
        }
        if runs.is_empty() || rows == 0 {
            return Ok(());
        }
        table.check_range(4 * runs_at, 12 * runs.len())?;
        let bytes = moe_shape(weights, expert_rows, row_offset, rows, ld, scales.is_some(), affine)?;
        let scale_buffer = scales.map_or(x, |s| &s.buffer);
        // A prompt's experts: the staged kernel (each chunk of an expert's rows decoded once for 32 of its tokens), where
        // the rows are whole blocks of the format.
        let total: usize = runs.iter().map(|r| r.2).sum();
        let block = weights.dtype.info().block.map_or(32, |b| b.elements as usize);
        if let Some(staged) = crate::staged_kernel(weights.dtype)
            .filter(|_| total >= crate::STAGED_FROM && weights.cols.is_multiple_of(block.max(32)))
        {
            let kernel: &'static str = staged_moe_name(staged);
            let most = runs.iter().map(|r| r.2).max().unwrap_or(0);
            // SAFETY: staged_moe_<format>(weights, runs, x, y, scales, MoeShape), threadgroups of 256 threads, grid
            // (ceil(rows / 8), ceil(most / 32), runs): threadgroup (i, j, z) reads run z's three u32 (inside the table,
            // checked) and returns unless 32 j is below its count; then expert e's rows 8 i .. clamped below `rows`
            // (inside the matrix: checked for the runs given, which the table holds), rows first + 32 j .. below
            // first + count of x, and writes y[(first + t) * ld + r] for r < rows <= ld (both inside, checked above);
            // the rows are whole blocks (checked).
            return unsafe {
                self.queue_weights(
                    kernel,
                    [rows.div_ceil(8), most.div_ceil(32), runs.len()],
                    [256, 1, 1],
                    weights,
                    &[(table, 4 * runs_at), (x, 0), (dst, 0), (scale_buffer, 0)],
                    &bytes,
                )
            };
        }
        let per_group = SIMDS_PER_GROUP.min(self.device.max_threads(many)? / 32).max(1);
        let groups = [rows.div_ceil(crate::PRODUCTS_ROWS * per_group), 1, runs.len()];
        // SAFETY: products_moe_<format>(weights, runs, x, y, scales, MoeShape), grid (row groups, 1, runs): run z reads its
        // three u32 (inside the table, checked), expert e's rows (inside the matrix: e < n_expert, checked for the runs
        // given, which the table holds, as the caller promises), rows first .. first + m of x and writes y[(first + t) *
        // ld + r] for r < rows <= ld (both inside, checked above).
        unsafe {
            self.queue_weights(
                many,
                groups,
                [32 * per_group, 1, 1],
                weights,
                &[(table, 4 * runs_at), (x, 0), (dst, 0), (scale_buffer, 0)],
                &bytes,
            )
        }
    }

    /// One token's fast products with the experts it chose: as [`product_one_moe`](Self::product_one_moe), with the
    /// input packed: packed row `s` for slot `s` where `per_slot`, else the one packed row for every slot.
    ///
    /// # Errors
    ///
    /// As for `product_one_moe`; [`Error::Shape`] also if the packing does not suit these weights.
    #[allow(clippy::too_many_arguments)]
    pub fn product_fast_moe(
        &self,
        weights: &GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        ids: &GpuBuffer,
        ids_at: usize,
        slots: usize,
        packed: &Packed,
        per_slot: bool,
        dst: &mut GpuBuffer,
        dst_at: usize,
        scales: Option<&GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let fast = moe_kernels(weights.dtype).and_then(|k| k.2).ok_or(Error::format(weights.dtype))?;
        let needed = if per_slot { slots } else { 1 };
        if weights.fast_packing() != Some(packed.packing) || packed.cols != weights.cols || packed.n < needed {
            return Err(Error::Shape("the packed activations do not suit these weights".into()));
        }
        check_experts(weights, n_expert, expert_rows, row_offset, rows)?;
        check_scales(scales, n_expert)?;
        if slots == 0 || rows == 0 {
            return Ok(());
        }
        ids.check_range(4 * ids_at, 4 * slots)?;
        dst.check_range(4 * dst_at, 4 * slots * rows)?;
        let mut bytes = moe_shape(weights, expert_rows, row_offset, rows, 0, scales.is_some(), affine)?;
        // Shorts of sums a block: Q8_K's 24, Q8_0's one, Q8_1's float (two).
        let spb = match packed.packing {
            Packing::Q8K => 24,
            Packing::Q8_0 => 1,
            Packing::Q8_1 => 2,
        };
        bytes.extend(crate::shape_bytes(&[usize::from(per_slot), packed.packing.block(), spb])?);
        let per_group = SIMDS_PER_GROUP.min(self.device.max_threads(fast.0)? / 32).max(1);
        // The 32-value formats' one-token kernels take a row a lane.
        let one_rows = match weights.dtype {
            DTypeId::GgmlQ8_0
            | DTypeId::GgmlQ4_0
            | DTypeId::GgmlQ5_0
            | DTypeId::GgmlIq4Nl
            | DTypeId::GgmlMxfp4
            | DTypeId::GgmlQ2_0
            | DTypeId::GgmlNvfp4 => crate::FAST_ROW_LANES,
            _ => crate::FAST_ONE_ROWS,
        };
        let groups = [rows.div_ceil(one_rows * per_group), slots, 1];
        let scale_buffer = scales.map_or(packed.values.buffer(), |s| &s.buffer);
        // SAFETY: fast_one_moe_<format>(weights, ids, values, scales, sums, y, expert scales, FastMoeShape), grid (row
        // groups, slots): slot s reads ids[s] (checked), expert ids[s]'s rows (inside when every id is below n_expert,
        // which the caller promises), its packed row (packed row s with per_slot, else 0: inside, checked) with its block
        // scales and sums, scales[e] with a scale (checked), and writes `rows` values from dst_at + s * rows (checked).
        unsafe {
            self.queue_weights(
                fast.0,
                groups,
                [32 * per_group, 1, 1],
                weights,
                &[
                    (ids, 4 * ids_at),
                    (packed.values.buffer(), 0),
                    (packed.scales.buffer(), 0),
                    (packed.sums.buffer(), 0),
                    (dst, 4 * dst_at),
                    (scale_buffer, 0),
                ],
                &bytes,
            )
        }
    }

    /// A prompt's fast products with a mixture's experts, run by run: as
    /// [`products_moe_exact`](Self::products_moe_exact), with the input packed (packed rows `first .. first + m` of run
    /// `(e, first, m)`).
    ///
    /// # Errors
    ///
    /// As for `products_moe_exact`; [`Error::Shape`] also if the packing does not suit these weights.
    #[allow(clippy::too_many_arguments)]
    pub fn products_moe_fast(
        &self,
        weights: &GpuWeights,
        n_expert: usize,
        expert_rows: usize,
        row_offset: usize,
        rows: usize,
        runs: &[ExpertRun],
        table: &GpuBuffer,
        runs_at: usize,
        packed: &Packed,
        dst: &mut GpuBuffer,
        ld: usize,
        scales: Option<&GpuVec>,
        affine: bool,
    ) -> Result<()> {
        let fast = moe_kernels(weights.dtype).and_then(|k| k.2).ok_or(Error::format(weights.dtype))?;
        if weights.fast_packing() != Some(packed.packing) || packed.cols != weights.cols {
            return Err(Error::Shape("the packed activations do not suit these weights".into()));
        }
        check_experts(weights, n_expert, expert_rows, row_offset, rows)?;
        check_scales(scales, n_expert)?;
        if rows > ld {
            return Err(Error::Shape(format!("{rows} rows in token rows of {ld}")));
        }
        for &(e, first, m) in runs {
            if e >= n_expert || first + m > packed.n || (first + m) * ld * 4 > dst.len() {
                return Err(Error::Shape(format!("expert {e}'s rows {first}..{} outside the products", first + m)));
            }
        }
        if runs.is_empty() || rows == 0 {
            return Ok(());
        }
        table.check_range(4 * runs_at, 12 * runs.len())?;
        let mut bytes = moe_shape(weights, expert_rows, row_offset, rows, ld, scales.is_some(), affine)?;
        // Shorts of sums a block: Q8_K's 24, Q8_0's one, Q8_1's float (two).
        let spb = match packed.packing {
            Packing::Q8K => 24,
            Packing::Q8_0 => 1,
            Packing::Q8_1 => 2,
        };
        bytes.extend(crate::shape_bytes(&[0, packed.packing.block(), spb])?);
        // A prompt's experts of a format with tensor kernels: the matrix units, all experts in one launch, where the GPU has them.
        let tensor_kernel = match weights.dtype {
            DTypeId::GgmlQ4K => Some("tensor_moe_q4_k"),
            DTypeId::GgmlQ5K => Some("tensor_moe_q5_k"),
            DTypeId::GgmlQ3K => Some("tensor_moe_q3_k"),
            DTypeId::GgmlQ2K => Some("tensor_moe_q2_k"),
            DTypeId::GgmlIq4Xs => Some("tensor_moe_iq4_xs"),
            DTypeId::GgmlIq2Xxs => Some("tensor_moe_iq2_xxs"),
            DTypeId::GgmlIq2Xs => Some("tensor_moe_iq2_xs"),
            DTypeId::GgmlIq2S => Some("tensor_moe_iq2_s"),
            DTypeId::GgmlIq3Xxs => Some("tensor_moe_iq3_xxs"),
            DTypeId::GgmlIq3S => Some("tensor_moe_iq3_s"),
            DTypeId::GgmlIq1S => Some("tensor_moe_iq1_s"),
            DTypeId::GgmlIq1M => Some("tensor_moe_iq1_m"),
            DTypeId::GgmlTq1_0 => Some("tensor_moe_tq1_0"),
            DTypeId::GgmlTq2_0 => Some("tensor_moe_tq2_0"),
            DTypeId::GgmlQ6K => Some("tensor_moe_q6_k"),
            DTypeId::GgmlQ8_0 => Some("tensor_moe_q8_0"),
            DTypeId::GgmlQ4_0 => Some("tensor_moe_q4_0"),
            DTypeId::GgmlQ5_0 => Some("tensor_moe_q5_0"),
            DTypeId::GgmlIq4Nl => Some("tensor_moe_iq4_nl"),
            DTypeId::GgmlMxfp4 => Some("tensor_moe_mxfp4"),
            DTypeId::GgmlQ2_0 => Some("tensor_moe_q2_0"),
            _ => None,
        }
        .filter(|_| packed.n >= crate::MMA_FROM);
        if let (Some(kernel), Some(lib)) = (tensor_kernel, self.device.tiles()) {
            let most = runs.iter().map(|r| r.2).max().unwrap_or(0);
            let scale_buffer = scales.map_or(&packed.values.buffer().inner, |s| &s.buffer.inner);
            let buffers = [
                (&weights.buffer.buffer, weights.offset),
                (&table.inner, 4 * runs_at),
                (&packed.values.buffer().inner, 0),
                (&packed.scales.buffer().inner, 0),
                (&packed.sums.buffer().inner, 0),
                (&dst.inner, 0),
                (scale_buffer, 0),
            ];
            // SAFETY: tensor_moe_<format>(weights, runs, values, scales, sums, y, expert scales, FastMoeShape),
            // threadgroups of 128 threads, grid (ceil(rows / 64), ceil(most / 32), runs): threadgroup (i, j, z) reads
            // run z's three u32 (inside the table, checked) and returns unless 32 j is below its count; then expert e's
            // rows 64 i .. clamped below `rows` (inside: checked for the runs given, which the table holds), the packed
            // rows first + 32 j .. below first + count (inside, checked) with their scales and sums, and writes
            // y[(first + t) * ld + r] for r < rows <= ld and t < count (inside, checked).
            return unsafe {
                self.device.enqueue(
                    Some(lib),
                    kernel,
                    [rows.div_ceil(64), most.div_ceil(32), runs.len()],
                    [128, 1, 1],
                    &buffers,
                    &bytes,
                )
            };
        }
        let per_group = SIMDS_PER_GROUP.min(self.device.max_threads(fast.1)? / 32).max(1);
        let groups = [rows.div_ceil(crate::FAST_MANY_ROWS * per_group), 1, runs.len()];
        let scale_buffer = scales.map_or(packed.values.buffer(), |s| &s.buffer);
        // SAFETY: fast_moe_<format>(weights, runs, values, scales, sums, y, expert scales, FastMoeShape), grid (row
        // groups, 1, runs): run z reads its three u32 (inside the table, checked), expert e's rows (inside: checked for
        // the runs given, which the table holds), packed rows first .. first + m (inside, checked) with their scales and
        // sums, and writes y[(first + t) * ld + r] for r < rows <= ld (inside, checked).
        unsafe {
            self.queue_weights(
                fast.1,
                groups,
                [32 * per_group, 1, 1],
                weights,
                &[
                    (table, 4 * runs_at),
                    (packed.values.buffer(), 0),
                    (packed.scales.buffer(), 0),
                    (packed.sums.buffer(), 0),
                    (dst, 0),
                    (scale_buffer, 0),
                ],
                &bytes,
            )
        }
    }
}

/// The exact products of every part `(weights, first row, rows)` with the `n` tokens of `x` (`x_len` values from
/// element `x_at`) into `y` from element 0, part after part, each a weight row's `n` values together (tensmath's
/// `linear::products`, exact).
///
/// # Errors
///
/// [`Error::Shape`] if `x_len` is not `n` rows of a part's width, or for rows outside a matrix;
/// [`Error::OutOfBounds`] for a range outside its buffer; [`Error::Unsupported`] for a format without a kernel.
pub fn launch_products(
    parts: &[(&GpuWeights, usize, usize)],
    x: &GpuBuffer,
    x_at: usize,
    x_len: usize,
    n: usize,
    y: &mut GpuBuffer,
) -> Result<()> {
    let xo = floats_at(x, x_at, x_len)?;
    let mut at = 0;
    for &(w, first, rows) in parts {
        if x_len != n * w.cols {
            return Err(Error::Shape(format!("{x_len} values are not {n} rows of {}", w.cols)));
        }
        w.gpu.exact_into(w, first, rows, x, xo, n, y, 4 * at)?;
        at += rows * n;
    }
    Ok(())
}

/// The fast mode's products of every part `(weights, first row, rows)` with the `n` tokens of `x` (`x_len` values
/// from element `x_at`) into `y` from element 0, part after part, as [`launch_products`] lays them: each part the way
/// tensmath's fast mode takes for its format (`linear::fast_cpu`): packed for the fast kernels, the input rewritten
/// for the exact ones, or as it is.
///
/// # Errors
///
/// As for `launch_products` and [`Gpu::pack`].
pub fn launch_products_fast(
    parts: &[(&GpuWeights, usize, usize)],
    x: &GpuBuffer,
    x_at: usize,
    x_len: usize,
    n: usize,
    y: &mut GpuBuffer,
) -> Result<()> {
    let xo = floats_at(x, x_at, x_len)?;
    let mut at = 0;
    for &(w, first_row, rows) in parts {
        if x_len != n * w.cols {
            return Err(Error::Shape(format!("{x_len} values are not {n} rows of {}", w.cols)));
        }
        let gpu = &w.gpu;
        if let Some(packing) = Gpu::products_fast_cover(&[(w, first_row, rows)], n) {
            let packed = gpu.pack(x, x_at, n, w.cols, packing)?;
            gpu.fast_into(w, first_row, rows, &packed, y, 4 * at, None)?;
        } else if let Some(rewrite) = w.fast_rewrite() {
            let rewritten = gpu.rewrite(x, x_at, n, w.cols, rewrite)?;
            gpu.exact_into(w, first_row, rows, rewritten.buffer(), 0, n, y, 4 * at)?;
        } else {
            gpu.exact_into(w, first_row, rows, x, xo, n, y, 4 * at)?;
        }
        at += rows * n;
    }
    Ok(())
}

/// Whether the exact products of `n` tokens of `cols` values are laid out by their own launch: never here (they go
/// through [`launch_products`] and [`Gpu::finish_rows`]).
pub fn exact_lays_out(_gpu: &Gpu, _n: usize, _cols: usize) -> bool {
    false
}

/// tensmath-cuda's input reordered for its laid-out exact products: refused here ([`exact_lays_out`] is false).
///
/// # Errors
///
/// [`Error::Unsupported`] always.
pub fn in_lanes(_gpu: &Gpu, _x: &GpuBuffer, _x_at: usize, _n: usize, _cols: usize) -> Result<PooledBuffer> {
    Err(Error::not_here("laid-out exact products"))
}

/// tensmath-cuda's laid-out exact products: refused here ([`exact_lays_out`] is false).
///
/// # Errors
///
/// [`Error::Unsupported`] always.
pub fn launch_exact_laid(
    _weights: &GpuWeights,
    _first_row: usize,
    _rows: usize,
    _x_lanes: &GpuBuffer,
    _n: usize,
    _dst: &mut GpuBuffer,
    _laid: Laid,
) -> Result<()> {
    Err(Error::not_here("laid-out exact products"))
}

/// The products of every part `(weights, first row, rows)` with `n` tokens of `x` (values on the CPU), as `precision`
/// says, back on the CPU: the layout of [`launch_products`].
///
/// # Errors
///
/// As for `launch_products` and [`Gpu::pack`].
pub fn products_of(
    parts: &[(&GpuWeights, usize, usize)],
    x: &[f32],
    n: usize,
    precision: Precision,
) -> Result<Vec<f32>> {
    let Some(&(first, _, _)) = parts.first() else { return Ok(Vec::new()) };
    let gpu = &first.gpu;
    let outputs: usize = parts.iter().map(|&(_, _, rows)| rows * n).sum();
    let mut products = vec![0.0f32; outputs];
    if outputs == 0 {
        return Ok(products);
    }
    let mut xb = gpu.scratch(x.len())?;
    let mut y = gpu.scratch(outputs)?;
    gpu.upload_f32(x, xb.buffer_mut(), 0)?;
    match precision {
        Precision::Exact => launch_products(parts, xb.buffer(), 0, x.len(), n, y.buffer_mut())?,
        Precision::Fast => launch_products_fast(parts, xb.buffer(), 0, x.len(), n, y.buffer_mut())?,
    }
    gpu.download_f32(y.buffer(), 0, &mut products)?;
    Ok(products)
}

/// The experts' staged exact kernel beside a dense one (`staged_<format>` to `staged_moe_<format>`).
fn staged_moe_name(staged: &str) -> &'static str {
    match staged {
        "staged_f32" => "staged_moe_f32",
        "staged_f16" => "staged_moe_f16",
        "staged_bf16" => "staged_moe_bf16",
        "staged_q4_0" => "staged_moe_q4_0",
        "staged_q5_0" => "staged_moe_q5_0",
        "staged_q8_0" => "staged_moe_q8_0",
        "staged_q4_k" => "staged_moe_q4_k",
        "staged_q5_k" => "staged_moe_q5_k",
        "staged_q6_k" => "staged_moe_q6_k",
        "staged_q2_k" => "staged_moe_q2_k",
        "staged_q3_k" => "staged_moe_q3_k",
        "staged_iq4_xs" => "staged_moe_iq4_xs",
        "staged_iq4_nl" => "staged_moe_iq4_nl",
        "staged_mxfp4" => "staged_moe_mxfp4",
        "staged_q4_1" => "staged_moe_q4_1",
        "staged_q5_1" => "staged_moe_q5_1",
        "staged_iq2_xxs" => "staged_moe_iq2_xxs",
        "staged_iq2_xs" => "staged_moe_iq2_xs",
        "staged_iq2_s" => "staged_moe_iq2_s",
        "staged_iq3_xxs" => "staged_moe_iq3_xxs",
        "staged_iq3_s" => "staged_moe_iq3_s",
        "staged_iq1_s" => "staged_moe_iq1_s",
        "staged_iq1_m" => "staged_moe_iq1_m",
        "staged_tq1_0" => "staged_moe_tq1_0",
        "staged_tq2_0" => "staged_moe_tq2_0",
        "staged_nvfp4" => "staged_moe_nvfp4",
        "staged_q2_0" => "staged_moe_q2_0",
        "staged_q1_0" => "staged_moe_q1_0",
        other => unreachable!("{other} is not a staged kernel"),
    }
}
