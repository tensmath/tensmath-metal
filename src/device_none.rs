//! The device where there is no Metal (every system but macOS): it is never there, and nothing else is reached.

use std::marker::PhantomData;

use crate::{Error, Result};

/// A page of memory, as on macOS (where it matters).
pub(crate) const PAGE: usize = 16384;

/// As on macOS, for the tests that size their work by it.
#[cfg(test)]
pub(crate) const SUBMIT_EVERY: usize = 64;
/// Never made.
pub(crate) struct Device;

/// Never made.
pub(crate) struct Buffer;

/// Never made.
pub(crate) struct Kernels;

/// Never made.
pub(crate) struct Batch<'a>(PhantomData<&'a Buffer>);

impl Device {
    /// Metal is on macOS alone.
    pub(crate) fn open() -> Result<Self> {
        Err(Error::NoDevice("Metal is on macOS alone".into()))
    }

    pub(crate) fn name(&self) -> String {
        unreachable!("no device is made")
    }

    pub(crate) fn working_set(&self) -> u64 {
        unreachable!("no device is made")
    }

    pub(crate) fn allocate(&self, _len: usize) -> Result<Buffer> {
        unreachable!("no device is made")
    }

    pub(crate) fn upload(&self, _bytes: &[u8]) -> Result<Buffer> {
        unreachable!("no device is made")
    }

    #[cfg(test)]
    pub(crate) fn set_repeat(&self, _times: usize) {
        unreachable!("no device is made")
    }

    pub(crate) fn max_threads(&self, _name: &'static str) -> Result<usize> {
        unreachable!("no device is made")
    }

    pub(crate) fn max_threads_in(&self, _kernels: &Kernels, _name: &'static str) -> Result<usize> {
        unreachable!("no device is made")
    }

    pub(crate) fn tiles(&self) -> Option<&Kernels> {
        unreachable!("no device is made")
    }

    pub(crate) fn tensors(&self) -> std::result::Result<&Kernels, &str> {
        unreachable!("no device is made")
    }
    pub(crate) fn compile(&self, _source: &str, _tensors: bool) -> Result<Kernels> {
        unreachable!("no device is made")
    }

    /// # Safety
    ///
    /// Never called: no device is made.
    pub(crate) unsafe fn wrap(&self, _pointer: std::ptr::NonNull<u8>, _len: usize) -> Result<Buffer> {
        unreachable!("no device is made")
    }

    pub(crate) fn batch(&self) -> Result<Batch<'_>> {
        unreachable!("no device is made")
    }
}

impl Device {
    /// # Safety
    ///
    /// Never called: no device is made.
    pub(crate) unsafe fn enqueue(
        &self,
        _kernels: Option<&Kernels>,
        _name: &'static str,
        _groups: [usize; 3],
        _threads: [usize; 3],
        _buffers: &[(&Buffer, usize)],
        _bytes: &[u8],
    ) -> Result<()> {
        unreachable!("no device is made")
    }
    pub(crate) fn flush(&self) {
        unreachable!("no device is made")
    }
    pub(crate) fn wait(&self) -> Result<()> {
        unreachable!("no device is made")
    }
    pub(crate) fn wait_quietly(&self) {
        unreachable!("no device is made")
    }
    pub(crate) fn write(&self, _bytes: &[u8], _dst: &mut Buffer, _offset: usize) -> Result<()> {
        unreachable!("no device is made")
    }
    pub(crate) fn read(&self, _src: &Buffer, _offset: usize, _out: &mut [u8]) -> Result<()> {
        unreachable!("no device is made")
    }
    pub(crate) fn copy(&self, _src: &Buffer, _from: usize, _dst: &Buffer, _to: usize, _len: usize) -> Result<()> {
        unreachable!("no device is made")
    }
    pub(crate) fn fill_zero(&self, _dst: &Buffer, _offset: usize, _len: usize) -> Result<()> {
        unreachable!("no device is made")
    }
}

impl<'a> Batch<'a> {
    /// # Safety
    ///
    /// Never called: no device is made.
    pub(crate) unsafe fn dispatch(
        &mut self,
        _name: &'static str,
        _groups: [usize; 3],
        _threads: [usize; 3],
        _buffers: &[(&'a Buffer, usize)],
        _bytes: &[u8],
    ) -> Result<()> {
        unreachable!("no device is made")
    }

    /// # Safety
    ///
    /// Never called: no device is made.
    pub(crate) unsafe fn dispatch_in(
        &mut self,
        _kernels: &'a Kernels,
        _name: &'static str,
        _groups: [usize; 3],
        _threads: [usize; 3],
        _buffers: &[(&'a Buffer, usize)],
        _bytes: &[u8],
    ) -> Result<()> {
        unreachable!("no device is made")
    }

    pub(crate) fn finish(self) -> Result<f64> {
        unreachable!("no device is made")
    }
}

impl Buffer {
    pub(crate) fn len(&self) -> usize {
        unreachable!("no buffer is made")
    }
    pub(crate) fn bytes(&self) -> &[u8] {
        unreachable!("no buffer is made")
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        unreachable!("no buffer is made")
    }
}
