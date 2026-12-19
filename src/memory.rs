//! # Memory on the GPU, and the queue
//!
//! [`GpuBuffer`] is a block of the memory the CPU and the GPU share, in bytes, addressed by offsets; the operations
//! take a buffer and the element they start at, as tensmath-cuda's do, so that a library can drive either GPU with
//! the same calls. Kernels are queued and run in calling order without the caller waiting; reading a result
//! ([`Gpu::download_f32`]), writing from the CPU ([`Gpu::upload_f32`]) and [`Gpu::wait`] wait for what is queued.

use std::sync::Arc;

use crate::device::{Buffer, Device};
use crate::pool::PooledBuffer;
use crate::{Error, Gpu, GpuVec, Library, Result};

/// A block of the memory the CPU and the GPU share, made by the GPU's operations ([`Gpu::scratch`],
/// [`Gpu::upload_vector`], [`Gpu::zeroed`]). The CPU reaches it only through the [`Gpu`]'s calls, which wait for the
/// kernels queued before them.
pub struct GpuBuffer {
    pub(crate) inner: Buffer,
    pub(crate) device: Arc<Device>,
}

impl std::fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuBuffer").field("len", &self.inner.len()).finish()
    }
}

impl GpuBuffer {
    /// The size, in bytes.
    pub fn len(&self) -> usize {
        self.inner.len()
    }

    /// True if the buffer holds no bytes.
    pub fn is_empty(&self) -> bool {
        self.inner.len() == 0
    }

    /// Checks that `offset .. offset + len` lies inside the buffer, without overflowing.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if it does not.
    pub fn check_range(&self, offset: usize, len: usize) -> Result<()> {
        match offset.checked_add(len) {
            Some(end) if end <= self.len() => Ok(()),
            _ => Err(Error::OutOfBounds { offset, len, size: self.len() }),
        }
    }
}

/// `values` as their bytes, in place.
fn f32_slice_bytes(values: &[f32]) -> &[u8] {
    // SAFETY: an f32 slice is `4 * len` initialised bytes at an address aligned for u8; the bytes borrow the slice.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

/// `values` as their bytes, writable in place.
fn f32_slice_bytes_mut(values: &mut [f32]) -> &mut [u8] {
    // SAFETY: as for `f32_slice_bytes`; every bit pattern is an f32, so any bytes written leave valid values, and the
    // mutable borrow of the slice is the only access.
    unsafe { std::slice::from_raw_parts_mut(values.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(values)) }
}

/// The byte range of `count` floats from element `at`, checked against `buffer`.
fn floats(buffer: &GpuBuffer, at: usize, count: usize) -> Result<(usize, usize)> {
    let (Some(offset), Some(len)) = (at.checked_mul(4), count.checked_mul(4)) else {
        return Err(Error::OutOfBounds { offset: at, len: count, size: buffer.len() });
    };
    buffer.check_range(offset, len)?;
    Ok((offset, len))
}

impl Gpu {
    /// A buffer of `len` bytes, zeroed, for as long as the caller keeps it.
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if Metal has no memory for it.
    pub fn zeroed(&self, len: usize) -> Result<GpuBuffer> {
        Ok(GpuBuffer { inner: self.device.allocate(len)?, device: Arc::clone(&self.device) })
    }

    /// Working memory for `floats` f32 values, from the pool of reused buffers (what its last owner left in it).
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if Metal has no memory for it, after the kept buffers are freed.
    pub fn scratch(&self, floats: usize) -> Result<PooledBuffer> {
        self.scratch.take(4 * floats.max(1))
    }

    /// Copies `values` to the GPU to stay there. Always `Some` here: the GPU shares the Mac's memory, and there is no
    /// separate budget for weights (tensmath-cuda's `None` says its budget is used up).
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if Metal has no memory for it.
    pub fn upload_vector(&self, values: &[f32]) -> Result<Option<GpuVec>> {
        Ok(Some(self.vec(values)?))
    }

    /// Copies `values` to the GPU, into `dst` from element `at`, after the kernels queued so far (which may use those
    /// values) are done; done when this returns.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if `dst` is too small; [`Error::Metal`] if a kernel queued before failed.
    pub fn upload_f32(&self, values: &[f32], dst: &mut GpuBuffer, at: usize) -> Result<()> {
        let (offset, _) = floats(dst, at, values.len())?;
        self.device.write(f32_slice_bytes(values), &mut dst.inner, offset)
    }

    /// Copies `bytes` to the GPU, into `dst` from byte `offset`, as [`upload_f32`](Self::upload_f32) does.
    ///
    /// # Errors
    ///
    /// As for `upload_f32`.
    pub fn upload_bytes(&self, bytes: &[u8], dst: &mut GpuBuffer, offset: usize) -> Result<()> {
        self.device.write(bytes, &mut dst.inner, offset)
    }

    /// Copies `out.len()` values from element `at` of `src` back from the GPU. Waits for every kernel queued before
    /// it, and reports a failure in any of them.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] if `src` is too small; [`Error::Metal`] if a kernel queued before failed.
    pub fn download_f32(&self, src: &GpuBuffer, at: usize, out: &mut [f32]) -> Result<()> {
        let (offset, _) = floats(src, at, out.len())?;
        self.device.read(&src.inner, offset, f32_slice_bytes_mut(out))
    }

    /// Copies `out.len()` bytes of `src` from byte `offset` back from the GPU, as [`download_f32`](Self::download_f32)
    /// does.
    ///
    /// # Errors
    ///
    /// As for `download_f32`.
    pub fn download_bytes(&self, src: &GpuBuffer, offset: usize, out: &mut [u8]) -> Result<()> {
        self.device.read(&src.inner, offset, out)
    }

    /// Queues a copy of `count` floats from element `src_at` of `src` to element `dst_at` of `dst`, in order with the
    /// kernels queued before and after.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside either buffer; [`Error::Metal`] if Metal gives no command buffer.
    pub fn copy_f32(
        &self,
        src: &GpuBuffer,
        src_at: usize,
        dst: &mut GpuBuffer,
        dst_at: usize,
        count: usize,
    ) -> Result<()> {
        let (from, len) = floats(src, src_at, count)?;
        let (to, _) = floats(dst, dst_at, count)?;
        self.device.copy(&src.inner, from, &dst.inner, to, len)
    }

    /// Queues setting `count` floats of `dst` from element `at` to zero.
    ///
    /// # Errors
    ///
    /// [`Error::OutOfBounds`] for a range outside the buffer; [`Error::Metal`] if Metal gives no command buffer.
    pub fn fill_zero_f32(&self, dst: &mut GpuBuffer, at: usize, count: usize) -> Result<()> {
        let (offset, len) = floats(dst, at, count)?;
        self.device.fill_zero(&dst.inner, offset, len)
    }

    /// Queues kernel `kernel` of `library` (a library built on this one compiled it: [`Gpu::compile`]) on `groups`
    /// threadgroups of `threads` threads, with `buffers` (each at its byte offset) as its arguments 0, 1, ... and
    /// `bytes` (a struct of sizes, copied now) as the one after them. It runs after the kernels queued before it and
    /// before those queued after it; this returns without waiting.
    ///
    /// # Safety
    ///
    /// The buffers and the bytes must be the kernel's arguments, in its order and of its types; each offset must lie
    /// inside its buffer; and the kernel must read and write only inside the buffers for this grid, and write only
    /// those the caller holds `&mut` of where the library's own calls would (Metal does not check a kernel's
    /// accesses).
    ///
    /// # Errors
    ///
    /// [`Error::Compile`] if the library has no such kernel; [`Error::Metal`] if Metal gives no command buffer.
    pub unsafe fn enqueue(
        &self,
        library: &Library,
        kernel: &'static str,
        groups: [usize; 3],
        threads: [usize; 3],
        buffers: &[(&GpuBuffer, usize)],
        bytes: &[u8],
    ) -> Result<()> {
        let buffers: Vec<(&Buffer, usize)> = buffers.iter().map(|(b, offset)| (&b.inner, *offset)).collect();
        // SAFETY: the caller's promise is the one `Device::enqueue` asks for.
        unsafe { self.device.enqueue(Some(&library.kernels), kernel, groups, threads, &buffers, bytes) }
    }

    /// Submits the kernels queued so far, so that the GPU starts on them, without waiting.
    pub fn flush(&self) {
        self.device.flush();
    }

    /// Waits for every kernel queued so far, and reports a failure in any of them.
    ///
    /// # Errors
    ///
    /// [`Error::Metal`] if a kernel failed.
    pub fn wait(&self) -> Result<()> {
        self.device.wait()
    }
}
