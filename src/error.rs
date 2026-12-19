//! The one error type of the library.

use tensmath::DTypeId;

/// What went wrong.
///
/// The enum is `#[non_exhaustive]`, as tensmath-cuda's: match the variants you handle and keep a `_` arm.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// No Metal device here: not a Mac, or a Mac without one (an Intel Mac's GPU is not used: Apple silicon alone).
    #[error("no Metal GPU: {0}")]
    NoDevice(String),
    /// The kernels did not compile. A bug of this library, with Metal's message.
    #[error("the Metal kernels did not compile: {0}")]
    Compile(String),
    /// Metal refused a request (a buffer it could not allocate, a command buffer that failed), with its message.
    #[error("Metal: {0}")]
    Metal(String),
    /// A call the kernels do not take: a format without a kernel here (its products stay with tensmath on the CPU),
    /// or a way of computing this GPU does not have.
    #[error("{detail}")]
    Unsupported {
        /// What was asked for and why it is not done.
        detail: String,
    },
    /// A byte range outside the buffer it was asked of.
    #[error("range {offset}..{offset}+{len} is outside a buffer of {size} bytes")]
    OutOfBounds {
        /// Start of the range, in bytes from the start of the buffer.
        offset: usize,
        /// Length of the range, in bytes.
        len: usize,
        /// Size of the buffer, in bytes.
        size: usize,
    },
    /// Sizes that do not fit together (the caller's mistake), said in words.
    #[error("{0}")]
    Shape(String),
}

impl Error {
    /// The error of a format without a kernel here.
    pub(crate) fn format(dtype: DTypeId) -> Self {
        Error::Unsupported { detail: format!("no Metal kernel for {dtype:?}") }
    }

    /// The error of a way of computing this GPU does not have (tensmath-cuda's FP4 and tensor-core products).
    pub(crate) fn not_here(what: &str) -> Self {
        Error::Unsupported { detail: format!("{what}: not on Metal") }
    }
}

/// The library's result.
pub type Result<T> = std::result::Result<T, Error>;
