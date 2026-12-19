//! # The operations between the products, in tensmath-cuda's shape
//!
//! Each takes buffers and the element it starts at, checks every range, and queues its kernel (`kernels/ops.metal`,
//! `kernels/rows.metal`); the names and arguments are tensmath-cuda's, so that a library drives either GPU with the
//! same calls. Every value is the bits of tensmath's function of the same name. Where tensmath-cuda fuses several
//! steps into one launch only to save launches (norms of several parts, RoPE of Q and K), this queues the separate
//! kernels: the same bits.

use crate::{Error, Gpu, GpuBuffer, GpuVec, Result};

/// Threads of a threadgroup for the kernels with a thread a value.
const BLOCK: usize = 256;

/// The bytes of a kernel's struct of sizes: 4-byte words, in the struct's order.
#[derive(Default)]
struct Words(Vec<u8>);

impl Words {
    /// A count or size, which the kernels take as 32 bits.
    fn u(mut self, value: usize) -> Result<Self> {
        let value =
            u32::try_from(value).map_err(|_| Error::Shape(format!("{value} does not fit a kernel's 32 bits")))?;
        self.0.extend(value.to_le_bytes());
        Ok(self)
    }

    fn f(mut self, value: f32) -> Self {
        self.0.extend(value.to_le_bytes());
        self
    }

    fn flag(self, value: bool) -> Self {
        let mut words = self;
        words.0.extend(u32::from(value).to_le_bytes());
        words
    }
}

/// The byte offset of `count` values of `size` bytes from element `at` of `buffer`, checked to lie inside it.
fn range(buffer: &GpuBuffer, at: usize, count: usize, size: usize) -> Result<usize> {
    let offset = at.checked_mul(size).ok_or(Error::OutOfBounds { offset: at, len: count, size: buffer.len() })?;
    let len = count.checked_mul(size).ok_or(Error::OutOfBounds { offset, len: count, size: buffer.len() })?;
    buffer.check_range(offset, len)?;
    Ok(offset)
}

/// The error of a norm weight that is not a value per column.
fn weight(w: &GpuVec, width: usize) -> Result<()> {
    if w.len() == width && width > 0 {
        Ok(())
    } else {
        Err(Error::Shape(format!("a norm weight of {} values for rows of {width}", w.len())))
    }
}

impl Gpu {
    /// Queues kernel `name` of this crate.
    ///
    /// # Safety
    ///
    /// As for `Device::enqueue`: the buffers (at byte offsets inside them) and the bytes are the kernel's arguments,
    /// and the kernel stays inside them on this grid.
    pub(crate) unsafe fn queue(
        &self,
        name: &'static str,
        groups: [usize; 3],
        threads: [usize; 3],
        buffers: &[(&GpuBuffer, usize)],
        bytes: &[u8],
    ) -> Result<()> {
        let buffers: Vec<_> = buffers.iter().map(|(b, offset)| (&b.inner, *offset)).collect();
        // SAFETY: the caller's promise, passed on.
        unsafe { self.device.enqueue(None, name, groups, threads, &buffers, bytes) }
    }

    /// Queues a kernel with a thread a value, `count` values, whose arguments are `buffers` and a count.
    ///
    /// # Safety
    ///
    /// The kernel takes the buffers then `Count` (or a struct starting with the count and `extra` after it), and
    /// touches values below the count of each buffer from its offset, which hold that many (the caller checked).
    unsafe fn each(
        &self,
        name: &'static str,
        buffers: &[(&GpuBuffer, usize)],
        count: usize,
        extra: Words,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let mut bytes = Words::default().u(count)?;
        bytes.0.extend(extra.0);
        // SAFETY: the caller's promise; the grid covers `count` threads and the kernels return above the count.
        unsafe { self.queue(name, [count.div_ceil(BLOCK), 1, 1], [BLOCK, 1, 1], buffers, &bytes.0) }
    }

    /// Threads of a threadgroup for the norms (a threadgroup a row): at most 256, and what the kernel allows.
    fn row_threads(&self, name: &'static str) -> Result<usize> {
        Ok(BLOCK.min(self.device.max_threads(name)?))
    }

    /// tensmath's `rms_norm` of `rows` rows of `width` values of `x` (from element `x_at`) into `y` (from `y_at`),
    /// with the weights `w`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer; [`Error::Shape`] if `w` is not `width` values.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        x: &GpuBuffer,
        x_at: usize,
        y: &mut GpuBuffer,
        y_at: usize,
        w: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        let xo = range(x, x_at, rows * width, 4)?;
        let yo = range(y, y_at, rows * width, 4)?;
        weight(w, width)?;
        self.norm_rows(&[(x, xo), (y, yo), (&w.buffer, 0)], rows, width, eps)
    }

    /// Queues `rms_norm` (x, out, w, RowShape) on `rows` rows.
    fn norm_rows(&self, buffers: &[(&GpuBuffer, usize)], rows: usize, width: usize, eps: f32) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let bytes = Words::default().u(width)?.f(eps);
        let threads = self.row_threads("rms_norm")?;
        // SAFETY: rms_norm(const float* x, float* out, const float* w, RowShape), a threadgroup a row: rows rows of
        // width values of x and out from their offsets and width weights (the callers checked).
        unsafe { self.queue("rms_norm", [rows, 1, 1], [threads, 1, 1], buffers, &bytes.0) }
    }

    /// [`rms_norm`](Self::rms_norm) in place.
    ///
    /// # Errors
    ///
    /// As for `rms_norm`.
    pub fn rms_norm_in_place(
        &self,
        x: &mut GpuBuffer,
        at: usize,
        w: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        let xo = range(x, at, rows * width, 4)?;
        weight(w, width)?;
        self.norm_rows(&[(x, xo), (x, xo), (&w.buffer, 0)], rows, width, eps)
    }

    /// A group RMS norm: each row of `width` values in `groups` equal slices, each normed on its own with its part of
    /// `w` (k2-horizon's). One group is [`rms_norm`](Self::rms_norm).
    ///
    /// # Errors
    ///
    /// As for `rms_norm`; [`Error::Shape`] also if the slices are not equal.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_groups(
        &self,
        x: &GpuBuffer,
        x_at: usize,
        y: &mut GpuBuffer,
        y_at: usize,
        w: &GpuVec,
        rows: usize,
        width: usize,
        groups: usize,
        eps: f32,
    ) -> Result<()> {
        if groups <= 1 {
            return self.rms_norm(x, x_at, y, y_at, w, rows, width, eps);
        }
        let xo = range(x, x_at, rows * width, 4)?;
        let yo = range(y, y_at, rows * width, 4)?;
        weight(w, width)?;
        if !width.is_multiple_of(groups) {
            return Err(Error::Shape(format!("rows of {width} values in {groups} equal slices")));
        }
        if rows == 0 {
            return Ok(());
        }
        let bytes = Words::default().u(width)?.f(eps).u(groups)?;
        let threads = self.row_threads("rms_norm_groups")?;
        // SAFETY: rms_norm_groups(const float* x, float* out, const float* w, NormGroups), a threadgroup a slice:
        // rows rows of width values of x and y from their offsets (checked) and width weights.
        unsafe {
            self.queue(
                "rms_norm_groups",
                [rows * groups, 1, 1],
                [threads, 1, 1],
                &[(x, xo), (y, yo), (&w.buffer, 0)],
                &bytes.0,
            )
        }
    }

    /// [`rms_norm_in_place`](Self::rms_norm_in_place) of up to three sets of rows of the same width: each part is
    /// (buffer, rows, weight), the rows from element 0.
    ///
    /// # Errors
    ///
    /// As for `rms_norm`; [`Error::Shape`] also for more than three parts.
    pub fn rms_norm_parts(&self, parts: &mut [(&mut GpuBuffer, usize, &GpuVec)], width: usize, eps: f32) -> Result<()> {
        if parts.len() > 3 {
            return Err(Error::Shape(format!("{} parts of norms: three at most", parts.len())));
        }
        for (x, rows, w) in parts.iter() {
            range(x, 0, rows * width, 4)?;
            weight(w, width)?;
        }
        for (x, rows, w) in parts.iter() {
            self.norm_rows(&[(x, 0), (x, 0), (&w.buffer, 0)], *rows, width, eps)?;
        }
        Ok(())
    }

    /// `rms_norm` of `rows` rows of `x` (from element 0) with `w1` into `y1` and with `w2` into `y2`.
    ///
    /// # Errors
    ///
    /// As for `rms_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_two(
        &self,
        x: &GpuBuffer,
        y1: &mut GpuBuffer,
        w1: &GpuVec,
        y2: &mut GpuBuffer,
        w2: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        for b in [x, &*y1, &*y2] {
            range(b, 0, rows * width, 4)?;
        }
        weight(w1, width)?;
        weight(w2, width)?;
        if rows == 0 {
            return Ok(());
        }
        let bytes = Words::default().u(width)?.f(eps);
        let threads = self.row_threads("rms_norm_two")?;
        // SAFETY: rms_norm_two(const float* x, float* y1, const float* w1, float* y2, const float* w2, RowShape), a
        // threadgroup a row: rows rows of width values of x, y1 and y2 (checked) and width weights of each.
        unsafe {
            self.queue(
                "rms_norm_two",
                [rows, 1, 1],
                [threads, 1, 1],
                &[(x, 0), (y1, 0), (&w1.buffer, 0), (y2, 0), (&w2.buffer, 0)],
                &bytes.0,
            )
        }
    }

    /// Row by row: `o = rms_norm(o) * w1 + rms_norm(m) * w2`, then, with `post`, `rms_norm` of that with `post`, in
    /// place on `o` (gemma-4's two feed-forwards joined and its norm after them).
    ///
    /// # Errors
    ///
    /// As for `rms_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_pair_add(
        &self,
        o: &mut GpuBuffer,
        m: &GpuBuffer,
        w1: &GpuVec,
        w2: &GpuVec,
        post: Option<&GpuVec>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        range(o, 0, rows * width, 4)?;
        range(m, 0, rows * width, 4)?;
        weight(w1, width)?;
        weight(w2, width)?;
        if let Some(w3) = post {
            weight(w3, width)?;
        }
        if rows == 0 {
            return Ok(());
        }
        let bytes = Words::default().u(width)?.f(eps).flag(post.is_some());
        let threads = self.row_threads("rms_norm_pair_add")?;
        let w3 = post.unwrap_or(w1);
        // SAFETY: rms_norm_pair_add(float* o, const float* m, const float* w1, w2, w3, PairShape), a threadgroup a
        // row: rows rows of width values of o and m (checked) and width weights of each (w3 read with has_post).
        unsafe {
            self.queue(
                "rms_norm_pair_add",
                [rows, 1, 1],
                [threads, 1, 1],
                &[(o, 0), (m, 0), (&w1.buffer, 0), (&w2.buffer, 0), (&w3.buffer, 0)],
                &bytes.0,
            )
        }
    }

    /// `x += y`, then `rms_norm` of the sum into `h` with `w`, `rows` rows of `width` from element 0: the residual
    /// and the norm after it.
    ///
    /// # Errors
    ///
    /// As for `rms_norm`.
    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_norm(
        &self,
        x: &mut GpuBuffer,
        y: &GpuBuffer,
        h: &mut GpuBuffer,
        w: &GpuVec,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<()> {
        for b in [&*x, y, &*h] {
            range(b, 0, rows * width, 4)?;
        }
        weight(w, width)?;
        if rows == 0 {
            return Ok(());
        }
        let bytes = Words::default().u(width)?.f(eps);
        let threads = self.row_threads("add_rms_norm")?;
        // SAFETY: add_rms_norm(float* x, const float* y, float* h, const float* w, RowShape), a threadgroup a row:
        // rows rows of width values of x, y and h (checked) and width weights.
        unsafe {
            self.queue(
                "add_rms_norm",
                [rows, 1, 1],
                [threads, 1, 1],
                &[(x, 0), (y, 0), (h, 0), (&w.buffer, 0)],
                &bytes.0,
            )
        }
    }

    /// The last step of a product: the products, which the product kernels leave a weight row's `n` values
    /// together (in `src` from element `src_at`, output `first + o` at `(first + o) * n`), laid out a token's row at a
    /// time into `dst` from element `dst_at` (token `t`'s row at `t * dst_stride`), `out` outputs, with
    /// `v * scale + b` applied when `affine` (b from `bias`, element `first + o`, or 0 without one).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer; [`Error::Shape`] for a bias too short.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        n: usize,
        out: usize,
        first: usize,
        dst_stride: usize,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        self.finish_from(src, src_at, dst, dst_at, bias, 0, n, out, first, dst_stride, affine, scale)
    }

    /// [`finish`](Self::finish) of a run of weight rows from `first_row` whose products start at `src_at` (output
    /// `o` at `o * n`), the bias taken from element `first_row + o`.
    ///
    /// # Errors
    ///
    /// As for `finish`.
    #[allow(clippy::too_many_arguments)]
    pub fn finish_rows(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        first_row: usize,
        n: usize,
        out: usize,
        dst_stride: usize,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        self.finish_from(src, src_at, dst, dst_at, bias, first_row, n, out, 0, dst_stride, affine, scale)
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_from(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        bias: Option<&GpuVec>,
        bias_at: usize,
        n: usize,
        out: usize,
        first: usize,
        dst_stride: usize,
        affine: bool,
        scale: f32,
    ) -> Result<()> {
        let so = range(src, src_at, (first + out) * n, 4)?;
        let dso = if n > 0 { range(dst, dst_at, (n - 1) * dst_stride + out, 4)? } else { 0 };
        if let Some(bias) = bias
            && bias.len() < bias_at + first + out
        {
            return Err(Error::Shape(format!("a bias of {} values for {} outputs", bias.len(), bias_at + first + out)));
        }
        if n * out == 0 {
            return Ok(());
        }
        let (bias_buffer, bias_offset) = match bias {
            Some(b) => (&b.buffer, range(&b.buffer, bias_at, b.len() - bias_at, 4)?),
            None => (src, 0),
        };
        let bytes = Words::default().u(n)?.u(out)?.u(first)?.u(dst_stride)?.flag(affine).flag(bias.is_some()).f(scale);
        // SAFETY: finish(const float* src, float* dst, const float* bias, FinishShape), grid (ceil(out / 32),
        // ceil(n / 32)) of 32 x 8 threads, skipping t >= n and o >= out: it reads src[(first + o) * n + t] and
        // writes dst[t * dst_stride + o] (both inside, checked above) and bias[first + o] with a bias (checked).
        unsafe {
            self.queue(
                "finish",
                [out.div_ceil(32), n.div_ceil(32), 1],
                [32, 8, 1],
                &[(src, so), (dst, dso), (bias_buffer, bias_offset)],
                &bytes.0,
            )
        }
    }

    /// tensmath's `rope` of `n` tokens of `heads` heads of `d` values of `x` (from element `at`), in place, the first
    /// `n_rot` values of each head turned in pairs (NEOX's halves with `neox`), with each token's cosine and sine of
    /// each pair in `cs` (from element `cs_at`: a token's `n_rot` values, cos then sin a pair).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer; [`Error::Shape`] if `n_rot` is odd or above `d`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope(
        &self,
        x: &mut GpuBuffer,
        at: usize,
        cs: &GpuBuffer,
        cs_at: usize,
        n: usize,
        heads: usize,
        d: usize,
        n_rot: usize,
        neox: bool,
    ) -> Result<()> {
        if n_rot > d || !n_rot.is_multiple_of(2) {
            return Err(Error::Shape(format!("RoPE of {n_rot} values in heads of {d}")));
        }
        let xo = range(x, at, n * heads * d, 4)?;
        let co = range(cs, cs_at, n * n_rot, 4)?;
        let pairs = n * heads * n_rot / 2;
        if pairs == 0 {
            return Ok(());
        }
        let bytes = Words::default().u(n)?.u(heads)?.u(d)?.u(n_rot)?.flag(neox);
        // SAFETY: rope(float* x, const float* table, RopeShape), a thread a (token, head, pair), the rest return: n *
        // heads heads of d values of x and n rows of n_rot of cs from their offsets (checked); a pair's two
        // values are below n_rot <= d.
        unsafe { self.queue("rope", [pairs.div_ceil(BLOCK), 1, 1], [BLOCK, 1, 1], &[(x, xo), (cs, co)], &bytes.0) }
    }

    /// [`rope`](Self::rope) of Q (`hq` heads) and of K (`hk` heads), both from element 0, with the same table.
    ///
    /// # Errors
    ///
    /// As for `rope`.
    #[allow(clippy::too_many_arguments)]
    pub fn rope_qk(
        &self,
        q: &mut GpuBuffer,
        k: &mut GpuBuffer,
        cs: &GpuBuffer,
        cs_at: usize,
        n: usize,
        hq: usize,
        hk: usize,
        d: usize,
        n_rot: usize,
        neox: bool,
    ) -> Result<()> {
        range(q, 0, n * hq * d, 4)?;
        range(k, 0, n * hk * d, 4)?;
        self.rope(q, 0, cs, cs_at, n, hq, d, n_rot, neox)?;
        self.rope(k, 0, cs, cs_at, n, hk, d, n_rot, neox)
    }

    /// `x[i] *= s` for `count` values from element `at`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside the buffer.
    pub fn scale(&self, x: &mut GpuBuffer, at: usize, count: usize, s: f32) -> Result<()> {
        let xo = range(x, at, count, 4)?;
        // SAFETY: scale(float* x, CountValue): count values of x from the offset (checked).
        unsafe { self.each("scale", &[(x, xo)], count, Words::default().f(s)) }
    }

    /// Gemma's soft-capping, `x = tanh(x / cap) * cap` with tensmath's tanh, for `count` values from element `at`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside the buffer.
    pub fn softcap(&self, x: &mut GpuBuffer, at: usize, count: usize, cap: f32) -> Result<()> {
        let xo = range(x, at, count, 4)?;
        // SAFETY: softcap(float* x, CountValue): count values of x from the offset (checked).
        unsafe { self.each("softcap", &[(x, xo)], count, Words::default().f(cap)) }
    }

    /// `x[i] += y[i]` for `count` values.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn add(&self, x: &mut GpuBuffer, x_at: usize, y: &GpuBuffer, y_at: usize, count: usize) -> Result<()> {
        self.pairwise("add", x, x_at, y, y_at, count)
    }

    /// `a *= b` for `count` values (lfm2's short convolution).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn mul(&self, a: &mut GpuBuffer, a_at: usize, b: &GpuBuffer, b_at: usize, count: usize) -> Result<()> {
        self.pairwise("mul", a, a_at, b, b_at, count)
    }

    /// `a *= sigmoid(gate)` for `count` values (qwen35's gated attention).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn sigmoid_mul(
        &self,
        a: &mut GpuBuffer,
        a_at: usize,
        gate: &GpuBuffer,
        gate_at: usize,
        count: usize,
    ) -> Result<()> {
        self.pairwise("sigmoid_mul", a, a_at, gate, gate_at, count)
    }

    /// `o *= silu(z)` for `count` values (a linear-attention block's last gate).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn silu_mul(&self, o: &mut GpuBuffer, o_at: usize, z: &GpuBuffer, z_at: usize, count: usize) -> Result<()> {
        self.pairwise("silu_mul", o, o_at, z, z_at, count)
    }

    /// Queues kernel `name` (a: in place, b: read, Count) on `count` values.
    fn pairwise(
        &self,
        name: &'static str,
        a: &mut GpuBuffer,
        a_at: usize,
        b: &GpuBuffer,
        b_at: usize,
        count: usize,
    ) -> Result<()> {
        let ao = range(a, a_at, count, 4)?;
        let bo = range(b, b_at, count, 4)?;
        // SAFETY: the kernels add, mul, sigmoid_mul and silu_mul take (float* a, const float* b, Count): count
        // values of each from its offset (checked).
        unsafe { self.each(name, &[(a, ao), (b, bo)], count, Words::default()) }
    }

    /// The gated activation of `count` values, in place on `g` (from element `g_at`) with `u` (from `u_at`):
    /// tensmath's `swiglu`, or with `gelu_k` its `geglu` (the constant `sqrt(2 / pi)` as the caller computes it).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn gate(
        &self,
        g: &mut GpuBuffer,
        g_at: usize,
        u: &GpuBuffer,
        u_at: usize,
        count: usize,
        gelu_k: Option<f32>,
    ) -> Result<()> {
        let go = range(g, g_at, count, 4)?;
        let uo = range(u, u_at, count, 4)?;
        match gelu_k {
            // SAFETY: swiglu(float* g, const float* u, Count): count values of each (checked).
            None => unsafe { self.each("swiglu", &[(g, go), (u, uo)], count, Words::default()) },
            // SAFETY: geglu(float* g, const float* u, CountValue): as swiglu.
            Some(k) => unsafe { self.each("geglu", &[(g, go), (u, uo)], count, Words::default().f(k)) },
        }
    }

    /// tensmath's `swiglu_oai` (gpt-oss) of `count` values, in place on `g` with `u`, both from element 0. With
    /// `biases` (ids, g's biases, u's biases, width), row `r` of `width` values first takes the biases of expert
    /// `ids[r]`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer; [`Error::Shape`] if `count` is not whole rows.
    pub fn swiglu_oai(
        &self,
        g: &mut GpuBuffer,
        u: &GpuBuffer,
        count: usize,
        biases: Option<(&GpuBuffer, &GpuVec, &GpuVec, usize)>,
    ) -> Result<()> {
        range(g, 0, count, 4)?;
        range(u, 0, count, 4)?;
        let (ids, gb, ub, width) = match biases {
            Some((ids, gb, ub, width)) => {
                if width == 0 || !count.is_multiple_of(width) {
                    return Err(Error::Shape(format!("{count} values are not whole rows of {width}")));
                }
                range(ids, 0, count / width, 4)?;
                (ids, &gb.buffer, &ub.buffer, width)
            }
            None => (u, u, u, 1),
        };
        let extra = Words::default().u(width)?.flag(biases.is_some());
        // SAFETY: swiglu_oai(float* g, const float* u, const uint* ids, const float* gb, const float* ub, OaiShape):
        // count values of g and u (checked); with biases, count / width ids (checked) and the biases at ids[r] *
        // width + j, j < width: the callers' ids are experts the biases hold `width` values for.
        unsafe { self.each("swiglu_oai", &[(g, 0), (u, 0), (ids, 0), (gb, 0), (ub, 0)], count, extra) }
    }

    /// tensmath's `situ` (inkling2_loop's experts) of `count` values, in place on `g` with `u`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn situ(&self, g: &mut GpuBuffer, u: &GpuBuffer, count: usize, beta: f32, linear_beta: f32) -> Result<()> {
        range(g, 0, count, 4)?;
        range(u, 0, count, 4)?;
        // SAFETY: situ(float* g, const float* u, Situ): count values of each (checked).
        unsafe { self.each("situ", &[(g, 0), (u, 0)], count, Words::default().f(beta).f(linear_beta)) }
    }

    /// `x = x * c * w[j]` on the first `count` values of `x`, `w` a value per column of rows of `width` (gemma4's
    /// router input).
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside the buffer; [`Error::Shape`] if `w` is not a value per column.
    pub fn scale_rows(&self, x: &mut GpuBuffer, w: &GpuVec, width: usize, c: f32, count: usize) -> Result<()> {
        range(x, 0, count, 4)?;
        weight(w, width)?;
        if !count.is_multiple_of(width) {
            return Err(Error::Shape(format!("{count} values are not whole rows of {width}")));
        }
        if count == 0 {
            return Ok(());
        }
        let bytes = Words::default().u(width)?.f(c).u(count)?;
        // SAFETY: scale_rows(float* x, const float* w, ScaleRows): count values of x and width of w (checked).
        unsafe {
            self.queue("scale_rows", [count.div_ceil(BLOCK), 1, 1], [BLOCK, 1, 1], &[(x, 0), (&w.buffer, 0)], &bytes.0)
        }
    }

    /// A reshaping of columns (deepseek2's): for each row `r < rows`, `width` values of `src` from row
    /// `r / src_div` (rows of `src_stride`), column `src_col`, into `dst`'s row `r` (rows of `dst_stride`) from
    /// column `dst_col`; with `pad`, the rest of each row of `dst` after them set to 0.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer; [`Error::Shape`] for columns outside a row.
    #[allow(clippy::too_many_arguments)]
    pub fn copy_cols(
        &self,
        src: &GpuBuffer,
        src_stride: usize,
        src_col: usize,
        src_div: usize,
        dst: &mut GpuBuffer,
        dst_stride: usize,
        dst_col: usize,
        width: usize,
        rows: usize,
        pad: bool,
    ) -> Result<()> {
        if src_div == 0 || src_col + width > src_stride || dst_col + width > dst_stride {
            return Err(Error::Shape("columns outside a row".into()));
        }
        if rows == 0 {
            return Ok(());
        }
        range(src, 0, rows.div_ceil(src_div) * src_stride, 4)?;
        range(dst, 0, rows * dst_stride, 4)?;
        let span = if pad { dst_stride - dst_col } else { width };
        let bytes = Words::default()
            .u(src_stride)?
            .u(src_col)?
            .u(src_div)?
            .u(dst_stride)?
            .u(dst_col)?
            .u(width)?
            .u(rows)?
            .flag(pad);
        if u32::try_from(rows * span).is_err() {
            return Err(Error::Shape(format!("{rows} rows of {span} values: more than a dispatch counts")));
        }
        // SAFETY: copy_cols(const float* src, float* dst, CopyCols), a thread a value written: rows of src below
        // ceil(rows / src_div) and `rows` rows of dst (checked), at columns inside a row (checked).
        unsafe {
            self.queue(
                "copy_cols",
                [(rows * span).div_ceil(BLOCK), 1, 1],
                [BLOCK, 1, 1],
                &[(src, 0), (dst, 0)],
                &bytes.0,
            )
        }
    }

    /// tensmath's `l2_norm` of `heads` rows of `width` values a token, `n` tokens, token `t`'s from element
    /// `at + t * token_stride`, in place.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside the buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn l2_norm_rows(
        &self,
        x: &mut GpuBuffer,
        at: usize,
        n: usize,
        heads: usize,
        width: usize,
        token_stride: usize,
        eps: f32,
    ) -> Result<()> {
        if n * heads * width == 0 {
            return Ok(());
        }
        let xo = range(x, at, (n - 1) * token_stride + heads * width, 4)?;
        let bytes = Words::default().u(heads)?.u(width)?.u(token_stride)?.f(eps);
        // SAFETY: l2_norm_rows(float* x, L2Shape), a threadgroup of 32 a (token, head): heads rows of width from
        // the offset + t * token_stride for t < n, the last ending inside x (checked).
        unsafe { self.queue("l2_norm_rows", [n * heads, 1, 1], [32, 1, 1], &[(x, xo)], &bytes.0) }
    }

    /// Stores `count` values of `src` (from element `src_at`) as half precision into `dst` (from element `dst_at`,
    /// 2 bytes each): a cache's keys or values, rounded to nearest, ties to even.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn kv_store(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        count: usize,
    ) -> Result<()> {
        let so = range(src, src_at, count, 4)?;
        let dso = range(dst, dst_at, count, 2)?;
        // SAFETY: kv_store(const float* src, half* dst, Count): count values of each from its offset (checked, at 4
        // and 2 bytes a value).
        unsafe { self.each("kv_store", &[(src, so), (dst, dso)], count, Words::default()) }
    }

    /// [`kv_store`](Self::kv_store) of K and of V (both from element 0) into `kd` and `vd` from element `dst_at`.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside its buffer.
    pub fn kv_store2(
        &self,
        k: &GpuBuffer,
        v: &GpuBuffer,
        kd: &mut GpuBuffer,
        vd: &mut GpuBuffer,
        dst_at: usize,
        count: usize,
    ) -> Result<()> {
        range(k, 0, count, 4)?;
        range(v, 0, count, 4)?;
        let ko = range(kd, dst_at, count, 2)?;
        let vo = range(vd, dst_at, count, 2)?;
        // SAFETY: kv_store2(const float* k, const float* v, half* kd, half* vd, Count): count values of each
        // (checked).
        unsafe { self.each("kv_store2", &[(k, 0), (v, 0), (kd, ko), (vd, vo)], count, Words::default()) }
    }

    /// The Hadamard rotation (tensmath's `hadamard`) of every chunk of `n` values (a power of two, at most 1,024) of
    /// the `count` values of `x` from element `at`, in place. Its own inverse.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside the buffer; [`Error::Shape`] for chunks that are not a power of two
    /// up to 1,024 or do not divide `count`.
    pub fn fwht(&self, x: &mut GpuBuffer, at: usize, count: usize, n: usize) -> Result<()> {
        if !n.is_power_of_two() || n > 1024 || !count.is_multiple_of(n) {
            return Err(Error::Shape(format!("{count} values in chunks of {n}")));
        }
        let xo = range(x, at, count, 4)?;
        let chunks = count / n;
        if chunks == 0 {
            return Ok(());
        }
        if n > self.device.max_threads("fwht_chunks")? {
            return Err(Error::Shape(format!("chunks of {n}: more than a threadgroup of this GPU")));
        }
        let bytes = Words::default().u(n)?;
        // SAFETY: fwht_chunks(float* x, uint n), a threadgroup of n threads a chunk: chunks * n values of x from the
        // offset (checked).
        unsafe { self.queue("fwht_chunks", [chunks, 1, 1], [n, 1, 1], &[(x, xo)], &bytes.0) }
    }
}
