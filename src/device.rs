//! # The GPU itself, through Metal
//!
//! The device, its memory and its queue; the kernels of `kernels/` compiled from their source when the device is
//! opened; and batches of kernels, each batch one command buffer, run in order and waited for. Everything
//! Metal-specific of the crate is in this file, compiled on macOS alone (`lib.rs` gives other systems a device that is
//! never there).
//!
//! ## Memory
//!
//! A Mac's CPU and GPU share one memory. Buffers are made in Metal's shared storage mode, so the CPU reads and writes
//! them in place (no copies through a staging buffer as on a discrete GPU), and the GPU's results are there to read
//! as soon as the batch has completed.
//!
//! ## Compiling
//!
//! The kernels are compiled from their source at run time, by the Metal framework every Mac has: an offline
//! compiler comes with Xcode alone, and a library a program loads should need no developer tools. The source is
//! `kernels/defined.metal` followed by the other files, with fast math off and the files' pragmas (the safe math
//! mode, no contraction), so that no rounding differs from the source's.
//!
//! ## The queue
//!
//! The GPU operations queue their kernels in the order they are called and return without waiting, as kernels go on
//! a CUDA stream: the kernels are encoded into a command buffer, submitted every [`SUBMIT_EVERY`] kernels so that the
//! GPU starts on them, and waited for when a result is read ([`Device::read`]), memory is written from the CPU
//! ([`Device::write`]) or the caller waits ([`Device::wait`]). The encoder is Metal's default (serial) one and the
//! buffers are tracked, so each kernel sees the writes of the ones before it; command buffers of one queue run in the
//! order they were submitted. A command buffer holds a reference to every buffer it uses (Metal's default), so a
//! buffer dropped while kernels that use it are queued lives until they are done.
//!
//! ## Batches
//!
//! A [`Batch`] encodes kernels into one command buffer of its own and submits them together when finished: a
//! command buffer costs 0.1 to 0.3 ms to submit and wait for, more than many of a token's kernels take. A batch
//! keeps a borrow of every buffer it was given until it is finished (or dropped, which waits too), so the CPU cannot
//! touch a buffer the GPU may still be using. Making a batch submits what the queue holds first, so that the batch
//! runs after it.
//!
//! ## Threads
//!
//! Apple documents a device, its command queues, buffers, libraries and pipeline states as safe to use from any
//! thread; a batch's command buffer and encoder belong to the batch and are never shared.

use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLLibrary,
    MTLResourceOptions, MTLSize,
};

use crate::{Error, Result};

// MTLCreateSystemDefaultDevice finds no device in a command-line program unless CoreGraphics is loaded (Apple's
// developer forums): linking it is enough.
#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {}

/// `source` compiled with fast math off; at Metal language 4.0 with `tensors` (the tensor operations of Metal 4, whose
/// headers the compiler gives at that version alone).
fn compile(device: &ProtocolObject<dyn MTLDevice>, source: &str, tensors: bool) -> Result<Kernels> {
    let options = MTLCompileOptions::new();
    #[allow(deprecated)]
    options.setFastMathEnabled(false);
    if tensors {
        options.setLanguageVersion(objc2_metal::MTLLanguageVersion::Version4_0);
    }
    let library = device
        .newLibraryWithSource_options_error(&NSString::from_str(source), Some(&options))
        .map_err(|e| Error::Compile(e.localizedDescription().to_string()))?;
    Ok(Kernels { library, pipelines: Mutex::new(HashMap::new()) })
}

impl Kernels {
    /// The pipeline of kernel `name`, made on its first use.
    fn pipeline(
        &self,
        device: &ProtocolObject<dyn MTLDevice>,
        name: &'static str,
    ) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = pipelines.get(name) {
            return Ok(p.clone());
        }
        let function = self
            .library
            .newFunctionWithName(&NSString::from_str(name))
            .ok_or_else(|| Error::Compile(format!("no kernel {name}")))?;
        let pipeline = device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|e| Error::Compile(format!("{name}: {}", e.localizedDescription())))?;
        pipelines.insert(name, pipeline.clone());
        Ok(pipeline)
    }
}

/// A page of Apple silicon's memory (macOS on ARM64 has 16 KB pages): memory Metal uses without a copy starts at a
/// page boundary and is taken in whole pages.
pub(crate) const PAGE: usize = 16384;

/// The source of the kernels, in the order it is compiled.
const SOURCE: [&str; 6] = [
    include_str!("../kernels/defined.metal"),
    include_str!("../kernels/iq.metal"),
    include_str!("../kernels/linear.metal"),
    include_str!("../kernels/ops.metal"),
    include_str!("../kernels/fast.metal"),
    include_str!("../kernels/rows.metal"),
];

/// The kernels of many tokens, a tile at a time, compiled apart (`Device::tiles`): on Metal 4's tensor operations with
/// `TILE_TENSORS` defined, on the SIMD-group matrices without.
const TENSOR_SOURCE: &str = include_str!("../kernels/tensor.metal");

/// A compiled library of kernels: this crate's own, or one a library built on this one compiled (`Device::compile`).
pub(crate) struct Kernels {
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    /// The kernels made into pipelines so far, by name: each is made on its first use.
    pipelines: Mutex<HashMap<&'static str, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
}

// SAFETY: Apple documents MTLLibrary and MTLComputePipelineState objects as safe to use from several threads at once;
// the map of pipelines is behind its Mutex.
unsafe impl Send for Kernels {}
// SAFETY: as for Send.
unsafe impl Sync for Kernels {}

/// Kernels the queue encodes into one command buffer before submitting it, so that the GPU works while the CPU
/// encodes more.
///
/// DECISION: 64, a guess to be measured with a whole token on the GPU: about a tenth of an 8B model's token.
pub(crate) const SUBMIT_EVERY: usize = 64;

/// A Metal device with this library's kernels compiled, and its queue.
pub(crate) struct Device {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    kernels: Kernels,
    /// The kernels on Metal 4's tensor operations (`kernels/tensor.metal`, after the others, at Metal language 4.0),
    /// or why the compiler did not take them (a system without Metal 4).
    tensors: std::result::Result<Kernels, String>,
    /// The same on the SIMD-group matrices, compiled where `tensors` is not there; none where the GPU refuses them.
    matrices: Option<Kernels>,
    /// How many times a batch encodes each kernel: 1, but for measurements of a kernel run back to back
    /// (`set_repeat`, the tests alone).
    repeat: AtomicUsize,
    /// The kernels the GPU operations queued (the module's docs, "The queue").
    stream: Mutex<Stream>,
}

/// The command buffers of the queue: the one being encoded, and those submitted and not yet waited for.
#[derive(Default)]
struct Stream {
    /// The command buffer kernels are being encoded into, its encoder and how many kernels it holds.
    pending: Option<Pending>,
    /// Command buffers submitted and not yet waited for, oldest first.
    submitted: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// A failure found by a wait that could not report it ([`Device::wait_quietly`]), reported by the next wait.
    failure: Option<String>,
}

/// A command buffer being encoded.
struct Pending {
    commands: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    kernels: usize,
}

impl Stream {
    /// Ends the command buffer being encoded, if any, and submits it.
    fn submit(&mut self) {
        if let Some(pending) = self.pending.take() {
            pending.encoder.endEncoding();
            pending.commands.commit();
            self.submitted.push(pending.commands);
        }
    }

    /// Submits what is encoded and waits for every command buffer submitted; the first failure, with one found by an
    /// earlier quiet wait, if there is one.
    fn wait(&mut self) -> Option<String> {
        self.submit();
        for commands in self.submitted.drain(..) {
            commands.waitUntilCompleted();
            if commands.status() != MTLCommandBufferStatus::Completed && self.failure.is_none() {
                let message = commands.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
                self.failure = Some(message);
            }
        }
        self.failure.take()
    }

    /// Whether nothing is queued that the GPU has not finished.
    fn idle(&self) -> bool {
        self.pending.is_none() && self.submitted.iter().all(|c| c.status() == MTLCommandBufferStatus::Completed)
    }
}

// SAFETY: Apple documents MTLDevice and MTLCommandQueue objects as safe to use from several threads at once; the
// kernels are Sync (above); the queue's command buffers and encoder are reached only behind its Mutex, one thread at a
// time.
unsafe impl Send for Device {}
// SAFETY: as for Send.
unsafe impl Sync for Device {}

/// A block of the memory the CPU and the GPU share.
pub(crate) struct Buffer {
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
}

// SAFETY: a buffer is a range of memory with Metal's reference count; Apple documents MTLBuffer as usable from any
// thread. A batch the GPU may still be running holds a shared borrow of every buffer it uses (`Batch`); the CPU reads
// or writes a buffer's contents only after waiting for the queue ([`Device::read`], [`Device::write`],
// `GpuVec::values`), and through `&mut` of the type that owns it to write, so the CPU never touches a buffer the GPU
// may be using.
unsafe impl Send for Buffer {}
// SAFETY: as for Send.
unsafe impl Sync for Buffer {}

/// Kernels encoded into one command buffer, run in order when the batch is finished.
pub(crate) struct Batch<'a> {
    device: &'a Device,
    commands: Retained<ProtocolObject<dyn MTLCommandBuffer>>,
    encoder: Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>,
    /// Set once the command buffer is submitted and waited for.
    done: bool,
    /// The buffers the encoded kernels use stay borrowed for as long as the batch lives.
    _buffers: PhantomData<&'a Buffer>,
}

impl Device {
    /// The system's default Metal device, with the kernels compiled.
    pub(crate) fn open() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or_else(|| Error::NoDevice("Metal found no device".into()))?;
        let queue = device.newCommandQueue().ok_or_else(|| Error::Metal("no command queue".into()))?;
        let kernels = compile(&device, &SOURCE.concat(), false)?;
        // The tensor operations' kernels, where the compiler takes them and the GPU makes their pipelines: a library
        // can compile and the GPU still refuse every pipeline of it (GitHub's macOS virtual machines, macOS 26:
        // "unsupported deferred-static-alloca-size function body"), so one pipeline is made now, and a refusal counts
        // as no tensor kernels (the products then take the others).
        let tensors = if std::env::var_os("TENSMATH_METAL_TENSORS").is_some_and(|v| v == "0") {
            Err("turned off (TENSMATH_METAL_TENSORS=0)".to_string())
        } else {
            compile(&device, &format!("#define TILE_TENSORS\n{}{TENSOR_SOURCE}", SOURCE.concat()), true)
                .and_then(|k| k.pipeline(&device, "tensor_q4_0").map(|_| k))
                .map_err(|e| e.to_string())
        };
        // Without them, the same kernels on the SIMD-group matrices, asked for a pipeline likewise: a GPU that refuses them too
        // still has the kernels of a few tokens for everything.
        let matrices = match &tensors {
            Ok(_) => None,
            Err(_) => compile(&device, &format!("{}{TENSOR_SOURCE}", SOURCE.concat()), false)
                .and_then(|k| k.pipeline(&device, "tensor_q2_k").map(|_| k))
                .ok(),
        };
        Ok(Device { device, queue, kernels, tensors, matrices, repeat: AtomicUsize::new(1), stream: Mutex::default() })
    }

    /// The kernels of many tokens (kernels/tensor.metal): on the tensor operations where the GPU has them, else on the
    /// SIMD-group matrices; none where it takes neither.
    pub(crate) fn tiles(&self) -> Option<&Kernels> {
        self.tensors.as_ref().ok().or(self.matrices.as_ref())
    }

    /// The kernels on the tensor operations, where the compiler took them.
    pub(crate) fn tensors(&self) -> std::result::Result<&Kernels, &str> {
        self.tensors.as_ref().map_err(String::as_str)
    }

    /// `source` compiled as this crate's own kernels are (fast math off; the source is expected to start with the
    /// shared definitions, `defined.metal`, whose pragmas forbid other roundings).
    pub(crate) fn compile(&self, source: &str, tensors: bool) -> Result<Kernels> {
        compile(&self.device, source, tensors)
    }

    /// The device's name, as Metal gives it ("Apple M4").
    pub(crate) fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// The memory Metal recommends a program use on this device at most, in bytes.
    pub(crate) fn working_set(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// A buffer of `len` bytes, zeroed.
    pub(crate) fn allocate(&self, len: usize) -> Result<Buffer> {
        let buffer = self
            .device
            .newBufferWithLength_options(len.max(1), MTLResourceOptions::StorageModeShared)
            .ok_or_else(|| Error::Metal(format!("no buffer of {len} bytes")))?;
        Ok(Buffer { buffer, len })
    }

    /// A buffer holding a copy of `bytes`.
    pub(crate) fn upload(&self, bytes: &[u8]) -> Result<Buffer> {
        let mut buffer = self.allocate(bytes.len())?;
        buffer.bytes_mut().copy_from_slice(bytes);
        Ok(buffer)
    }

    /// A buffer over the `len` bytes at `pointer`, which stay where they are: no copy is made.
    ///
    /// # Safety
    ///
    /// `pointer` must be aligned to [`PAGE`], the memory from it to `len` rounded up to [`PAGE`] must be readable for
    /// as long as the buffer lives (a memory-mapped file is: it is mapped in whole pages), and nothing may change it
    /// while a batch that reads it can run. The kernels given such a buffer only read it.
    pub(crate) unsafe fn wrap(&self, pointer: NonNull<u8>, len: usize) -> Result<Buffer> {
        if !(pointer.as_ptr() as usize).is_multiple_of(PAGE) {
            return Err(Error::Shape(format!("memory at {:p} is not at a page boundary ({PAGE} bytes)", pointer)));
        }
        let pages = len.max(1).div_ceil(PAGE) * PAGE;
        // SAFETY: the caller vouches for the memory (page-aligned, readable in whole pages for the buffer's life,
        // unchanged while read); with no deallocator Metal leaves it to the caller when the buffer goes.
        let buffer = unsafe {
            self.device.newBufferWithBytesNoCopy_length_options_deallocator(
                pointer.cast::<c_void>(),
                pages,
                MTLResourceOptions::StorageModeShared,
                None,
            )
        }
        .ok_or_else(|| Error::Metal(format!("Metal did not take {len} bytes of the program's memory")))?;
        Ok(Buffer { buffer, len })
    }

    /// The pipeline of this crate's kernel `name`, made on its first use.
    fn pipeline(&self, name: &'static str) -> Result<Retained<ProtocolObject<dyn MTLComputePipelineState>>> {
        self.kernels.pipeline(&self.device, name)
    }

    /// Makes a batch encode each kernel `times` times: a kernel's time back to back, as in a whole pass, for
    /// measurements. Not for results: a kernel that works in place would run `times` times on its own output.
    #[cfg(test)]
    pub(crate) fn set_repeat(&self, times: usize) {
        self.repeat.store(times, Ordering::Relaxed);
    }

    /// The most threads a threadgroup of kernel `name` may have.
    pub(crate) fn max_threads(&self, name: &'static str) -> Result<usize> {
        Ok(self.pipeline(name)?.maxTotalThreadsPerThreadgroup())
    }

    /// The most threads a threadgroup of kernel `name` of `kernels` may have.
    pub(crate) fn max_threads_in(&self, kernels: &Kernels, name: &'static str) -> Result<usize> {
        Ok(kernels.pipeline(&self.device, name)?.maxTotalThreadsPerThreadgroup())
    }

    /// A new, empty batch. What the queue holds is submitted first, so that the batch runs after it.
    pub(crate) fn batch(&self) -> Result<Batch<'_>> {
        self.stream().submit();
        let commands = self.queue.commandBuffer().ok_or_else(|| Error::Metal("no command buffer".into()))?;
        let encoder = commands.computeCommandEncoder().ok_or_else(|| Error::Metal("no compute encoder".into()))?;
        Ok(Batch { device: self, commands, encoder, done: false, _buffers: PhantomData })
    }
}

impl Device {
    /// The queue, locked.
    fn stream(&self) -> std::sync::MutexGuard<'_, Stream> {
        self.stream.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues kernel `name` (of `kernels`, or this crate's own) on `groups` threadgroups of `threads` threads, with
    /// `buffers` (each at its offset) as its arguments 0, 1, ... and `bytes` as the one after them: it runs after the
    /// kernels queued before it and before those queued after it, and this returns without waiting for it.
    ///
    /// # Safety
    ///
    /// As for [`Batch::dispatch`]; and a buffer the kernel writes must not be read or written by the CPU until the
    /// queue has been waited for (the library's types see to it: the CPU reaches memory after a wait alone).
    pub(crate) unsafe fn enqueue(
        &self,
        kernels: Option<&Kernels>,
        name: &'static str,
        groups: [usize; 3],
        threads: [usize; 3],
        buffers: &[(&Buffer, usize)],
        bytes: &[u8],
    ) -> Result<()> {
        let pipeline = match kernels {
            Some(kernels) => kernels.pipeline(&self.device, name)?,
            None => self.pipeline(name)?,
        };
        let mut stream = self.stream();
        if stream.pending.is_none() {
            let commands = self.queue.commandBuffer().ok_or_else(|| Error::Metal("no command buffer".into()))?;
            let encoder = commands.computeCommandEncoder().ok_or_else(|| Error::Metal("no compute encoder".into()))?;
            stream.pending = Some(Pending { commands, encoder, kernels: 0 });
        }
        let pending = stream.pending.as_mut().expect("made above");
        let repeat = self.repeat.load(Ordering::Relaxed);
        // SAFETY: the caller's promise, passed on.
        unsafe { encode(&pending.encoder, &pipeline, groups, threads, buffers, bytes, repeat) };
        pending.kernels += 1;
        if pending.kernels >= SUBMIT_EVERY {
            stream.submit();
        }
        Ok(())
    }

    /// Submits what the queue holds, so that the GPU starts on it, without waiting.
    pub(crate) fn flush(&self) {
        self.stream().submit();
    }

    /// Waits for every kernel queued so far, and reports a failure in any of them (or one found by a quiet wait).
    pub(crate) fn wait(&self) -> Result<()> {
        match self.stream().wait() {
            None => Ok(()),
            Some(message) => Err(Error::Metal(format!("a kernel failed: {message}"))),
        }
    }

    /// [`wait`](Self::wait) where no error can be returned: a failure is kept for the next wait to report.
    pub(crate) fn wait_quietly(&self) {
        let mut stream = self.stream();
        if let Some(message) = stream.wait() {
            stream.failure = Some(message);
        }
    }

    /// Copies `bytes` into `dst` from byte `offset`, after the kernels queued so far are done (they may read or
    /// write those bytes); done when this returns. Reports a failure of a kernel queued before.
    pub(crate) fn write(&self, bytes: &[u8], dst: &mut Buffer, offset: usize) -> Result<()> {
        let end = offset.checked_add(bytes.len()).filter(|&end| end <= dst.len);
        let Some(end) = end else { return Err(out_of_bounds(offset, bytes.len(), dst.len)) };
        let mut stream = self.stream();
        if !stream.idle()
            && let Some(message) = stream.wait()
        {
            return Err(Error::Metal(format!("a kernel failed: {message}")));
        }
        dst.bytes_mut()[offset..end].copy_from_slice(bytes);
        Ok(())
    }

    /// Copies `out.len()` bytes of `src` from byte `offset` into `out`, after the kernels queued so far are done.
    /// Reports a failure of a kernel queued before.
    pub(crate) fn read(&self, src: &Buffer, offset: usize, out: &mut [u8]) -> Result<()> {
        let end = offset.checked_add(out.len()).filter(|&end| end <= src.len);
        let Some(end) = end else { return Err(out_of_bounds(offset, out.len(), src.len)) };
        self.wait()?;
        out.copy_from_slice(&src.bytes()[offset..end]);
        Ok(())
    }

    /// Queues a copy of `len` bytes of `src` from byte `src_offset` to `dst` from byte `dst_offset`. The offsets and
    /// the length are whole 4-byte words.
    pub(crate) fn copy(
        &self,
        src: &Buffer,
        src_offset: usize,
        dst: &Buffer,
        dst_offset: usize,
        len: usize,
    ) -> Result<()> {
        check(src, src_offset, len)?;
        check(dst, dst_offset, len)?;
        if !(src_offset | dst_offset | len).is_multiple_of(4) {
            return Err(Error::Shape(format!(
                "a copy of {len} bytes from byte {src_offset} to {dst_offset}: not whole words"
            )));
        }
        let words = u32::try_from(len / 4).map_err(|_| Error::Shape(format!("a copy of {len} bytes: too many")))?;
        if words == 0 {
            return Ok(());
        }
        // SAFETY: copy_words(const uint* src, uint* dst, uint count) reads and writes `count` words from the two
        // offsets, inside both buffers (checked above), on a grid of at least `count` threads (the rest return).
        unsafe {
            self.enqueue(
                None,
                "copy_words",
                [(words as usize).div_ceil(256), 1, 1],
                [256, 1, 1],
                &[(src, src_offset), (dst, dst_offset)],
                &words.to_ne_bytes(),
            )
        }
    }

    /// Queues setting `len` bytes of `dst` from byte `offset` to zero (whole 4-byte words).
    pub(crate) fn fill_zero(&self, dst: &Buffer, offset: usize, len: usize) -> Result<()> {
        check(dst, offset, len)?;
        if !(offset | len).is_multiple_of(4) {
            return Err(Error::Shape(format!("clearing {len} bytes from byte {offset}: not whole words")));
        }
        let words = u32::try_from(len / 4).map_err(|_| Error::Shape(format!("clearing {len} bytes: too many")))?;
        if words == 0 {
            return Ok(());
        }
        // SAFETY: fill_zero_words(uint* dst, uint count) writes `count` words from the offset, inside the buffer
        // (checked above), on a grid of at least `count` threads (the rest return).
        unsafe {
            self.enqueue(
                None,
                "fill_zero_words",
                [(words as usize).div_ceil(256), 1, 1],
                [256, 1, 1],
                &[(dst, offset)],
                &words.to_ne_bytes(),
            )
        }
    }
}

/// The error of a range `offset .. offset + len` outside a buffer of `size` bytes.
fn out_of_bounds(offset: usize, len: usize, size: usize) -> Error {
    Error::OutOfBounds { offset, len, size }
}

/// Checks that `offset .. offset + len` lies inside `buffer`.
fn check(buffer: &Buffer, offset: usize, len: usize) -> Result<()> {
    match offset.checked_add(len) {
        Some(end) if end <= buffer.len => Ok(()),
        _ => Err(out_of_bounds(offset, len, buffer.len)),
    }
}

/// Encodes `pipeline` with its arguments, `repeat` times.
///
/// # Safety
///
/// As for [`Batch::dispatch`].
unsafe fn encode(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
    groups: [usize; 3],
    threads: [usize; 3],
    buffers: &[(&Buffer, usize)],
    bytes: &[u8],
    repeat: usize,
) {
    encoder.setComputePipelineState(pipeline);
    for (index, (b, offset)) in buffers.iter().enumerate() {
        // SAFETY: a live buffer at an offset inside it (the caller's checks); the caller vouches that the kernel
        // takes a buffer here.
        unsafe { encoder.setBuffer_offset_atIndex(Some(&b.buffer), *offset, index) }
    }
    let pointer = NonNull::new(bytes.as_ptr() as *mut c_void).expect("a slice's pointer is not null");
    // SAFETY: Metal copies `bytes.len()` bytes from the pointer while encoding; the slice outlives the call.
    unsafe { encoder.setBytes_length_atIndex(pointer, bytes.len().max(1), buffers.len()) }
    let size = |s: [usize; 3]| MTLSize { width: s[0], height: s[1], depth: s[2] };
    for _ in 0..repeat.max(1) {
        encoder.dispatchThreadgroups_threadsPerThreadgroup(size(groups), size(threads));
    }
}

impl<'a> Batch<'a> {
    /// Encodes kernel `name` on `groups` threadgroups of `threads` threads, with `buffers` (each at its offset) as its
    /// arguments 0, 1, ... and `bytes` (a struct of sizes, passed by value: copied now) as the one after them; it runs after the kernels
    /// encoded before it, and before those after it.
    ///
    /// # Safety
    ///
    /// The buffers and the bytes must be the kernel's arguments, in its order and of its types, and the kernel must
    /// read and write only inside them for this grid: Metal does not check a kernel's accesses.
    pub(crate) unsafe fn dispatch(
        &mut self,
        name: &'static str,
        groups: [usize; 3],
        threads: [usize; 3],
        buffers: &[(&'a Buffer, usize)],
        bytes: &[u8],
    ) -> Result<()> {
        let pipeline = self.device.pipeline(name)?;
        // SAFETY: the caller's promise, passed on.
        unsafe { self.encode(&pipeline, groups, threads, buffers, bytes) };
        Ok(())
    }

    /// [`dispatch`](Self::dispatch) of kernel `name` of `kernels` (a library built on this one compiled them).
    ///
    /// # Safety
    ///
    /// As for `dispatch`.
    pub(crate) unsafe fn dispatch_in(
        &mut self,
        kernels: &'a Kernels,
        name: &'static str,
        groups: [usize; 3],
        threads: [usize; 3],
        buffers: &[(&'a Buffer, usize)],
        bytes: &[u8],
    ) -> Result<()> {
        let pipeline = kernels.pipeline(&self.device.device, name)?;
        // SAFETY: the caller's promise, passed on.
        unsafe { self.encode(&pipeline, groups, threads, buffers, bytes) };
        Ok(())
    }

    /// Encodes `pipeline` with its arguments.
    ///
    /// # Safety
    ///
    /// As for `dispatch`.
    unsafe fn encode(
        &mut self,
        pipeline: &ProtocolObject<dyn MTLComputePipelineState>,
        groups: [usize; 3],
        threads: [usize; 3],
        buffers: &[(&'a Buffer, usize)],
        bytes: &[u8],
    ) {
        let repeat = self.device.repeat.load(Ordering::Relaxed);
        // SAFETY: the caller's promise, passed on; the buffers stay borrowed for the batch's life.
        unsafe { encode(&self.encoder, pipeline, groups, threads, buffers, bytes, repeat) }
    }

    /// Submits the batch and waits for it. Returns the GPU's time for it in seconds (its command buffer's start to
    /// end, as the GPU timed it).
    pub(crate) fn finish(mut self) -> Result<f64> {
        self.submit_and_wait();
        if self.commands.status() != MTLCommandBufferStatus::Completed {
            let message = self.commands.error().map(|e| e.localizedDescription().to_string()).unwrap_or_default();
            return Err(Error::Metal(format!("a batch of kernels failed: {message}")));
        }
        Ok(self.commands.GPUEndTime() - self.commands.GPUStartTime())
    }

    fn submit_and_wait(&mut self) {
        if !self.done {
            self.encoder.endEncoding();
            self.commands.commit();
            self.commands.waitUntilCompleted();
            self.done = true;
        }
    }
}

impl Drop for Batch<'_> {
    /// A batch dropped unfinished (an error on the way) is run and waited for all the same: what it encoded may
    /// write to its buffers, which must not be freed or touched while the GPU could.
    fn drop(&mut self) {
        self.submit_and_wait();
    }
}

impl Buffer {
    /// Its size in bytes.
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Its contents, as the CPU sees them.
    pub(crate) fn bytes(&self) -> &[u8] {
        // SAFETY: a shared-storage buffer's contents are `len` bytes the CPU may read at this pointer for the
        // buffer's lifetime; see the Send impl for why no GPU write can be under way.
        unsafe { std::slice::from_raw_parts(self.buffer.contents().as_ptr() as *const u8, self.len) }
    }

    /// Its contents, writable.
    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: as for `bytes`, and `&mut self` makes this the only access.
        unsafe { std::slice::from_raw_parts_mut(self.buffer.contents().as_ptr() as *mut u8, self.len) }
    }
}
