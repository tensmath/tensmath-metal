//! # Working memory, reused
//!
//! A pass over a model asks for the same sizes of working memory token after token; making a Metal buffer each time
//! costs more than many of the kernels that use it. A [`PooledBuffer`] goes back to its pool when dropped and is
//! handed out again for the next request of its size class. The queue makes this safe without waiting: the GPU runs
//! kernels in the order they were queued, so a buffer's next owner's kernels run after its last owner's, and the CPU
//! reaches its memory only after waiting for the queue.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::GpuBuffer;
use crate::device::{Buffer, Device};

/// The smallest size class, in bytes.
const MIN_CLASS: usize = 256;

/// The size a buffer for `len` bytes is made with, so that requests of nearby sizes share buffers: a power of two up
/// to 4 KiB, then steps of a quarter of the power of two below (at most a quarter wasted, over a page).
pub fn size_class(len: usize) -> usize {
    if len <= MIN_CLASS {
        return MIN_CLASS;
    }
    if len <= 4096 {
        return len.next_power_of_two();
    }
    let floor_power = 1usize << (usize::BITS - 1 - len.leading_zeros());
    let step = floor_power / 4;
    len.checked_next_multiple_of(step).unwrap_or(len)
}

/// Buffers given back and kept for reuse, by size class.
pub(crate) struct BufferPool {
    inner: Arc<PoolInner>,
}

struct PoolInner {
    device: Arc<Device>,
    /// The most bytes kept for reuse; a buffer given back beyond them is freed.
    max_cached_bytes: usize,
    state: Mutex<PoolState>,
}

#[derive(Default)]
struct PoolState {
    free: HashMap<usize, Vec<Buffer>>,
    cached_bytes: usize,
}

impl PoolInner {
    fn lock(&self) -> std::sync::MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl BufferPool {
    /// An empty pool of `device`'s memory, keeping at most `max_cached_bytes` for reuse.
    pub(crate) fn new(device: Arc<Device>, max_cached_bytes: usize) -> Self {
        BufferPool { inner: Arc::new(PoolInner { device, max_cached_bytes, state: Mutex::default() }) }
    }

    /// A buffer of at least `len` bytes: one given back before, or a new one. A reused buffer holds what its last
    /// owner left (a new one zeros).
    pub(crate) fn take(&self, len: usize) -> crate::Result<PooledBuffer> {
        let class = size_class(len);
        let reused = {
            let mut state = self.inner.lock();
            let buffer = state.free.get_mut(&class).and_then(Vec::pop);
            if buffer.is_some() {
                state.cached_bytes -= class;
            }
            buffer
        };
        let buffer = match reused {
            Some(buffer) => buffer,
            None => match self.inner.device.allocate(class) {
                Ok(buffer) => buffer,
                // The buffers kept for reuse, of other sizes, may hold the room: give them back and ask again.
                Err(_) => {
                    self.trim();
                    self.inner.device.allocate(class)?
                }
            },
        };
        let buffer = GpuBuffer { inner: buffer, device: Arc::clone(&self.inner.device) };
        Ok(PooledBuffer { buffer: Some(buffer), len, pool: Arc::clone(&self.inner) })
    }

    /// Frees every buffer kept for reuse.
    pub(crate) fn trim(&self) {
        let mut state = self.inner.lock();
        state.free.clear();
        state.cached_bytes = 0;
    }
}

/// A buffer borrowed from a pool of working memory ([`Gpu::scratch`](crate::Gpu::scratch)). It goes back to the pool
/// when dropped.
pub struct PooledBuffer {
    /// Always `Some` until `drop` takes it.
    buffer: Option<GpuBuffer>,
    /// The length the caller asked for. The buffer itself may be longer (its size class).
    len: usize,
    pool: Arc<PoolInner>,
}

impl std::fmt::Debug for PooledBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledBuffer").field("len", &self.len).finish()
    }
}

impl PooledBuffer {
    /// The length asked for, in bytes. Use this rather than `buffer().len()`.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True if the length asked for was 0.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The underlying buffer, which may be longer than [`len`](PooledBuffer::len).
    ///
    /// # Panics
    ///
    /// Never in practice: the buffer is only taken out in `drop`, after which this cannot be called.
    pub fn buffer(&self) -> &GpuBuffer {
        self.buffer.as_ref().expect("buffer is present until drop")
    }

    /// The underlying buffer, mutably.
    ///
    /// # Panics
    ///
    /// Never in practice: the buffer is only taken out in `drop`, after which this cannot be called.
    pub fn buffer_mut(&mut self) -> &mut GpuBuffer {
        self.buffer.as_mut().expect("buffer is present until drop")
    }
}

impl Drop for PooledBuffer {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        let class = buffer.inner.len();
        let mut state = self.pool.lock();
        if state.cached_bytes + class <= self.pool.max_cached_bytes {
            state.cached_bytes += class;
            state.free.entry(class).or_default().push(buffer.inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_classes() {
        assert_eq!(size_class(0), 256);
        assert_eq!(size_class(257), 512);
        assert_eq!(size_class(4096), 4096);
        assert_eq!(size_class(4097), 5120);
        assert_eq!(size_class((1 << 30) + 1), (1 << 30) + (1 << 28));
        for len in [1usize, 300, 5000, 123_456, 9_999_999] {
            let class = size_class(len);
            assert!(class >= len);
            assert!(class <= (len * 2).max(MIN_CLASS), "waste bounded for {len}");
        }
    }
}
