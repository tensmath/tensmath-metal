# tensmath-metal

tensmath on Apple GPUs. [tensmath](https://github.com/tensmath/tensmath) defines the arithmetic of running a language
model on the CPU, every result to the bit; this library computes the same results on an Apple silicon GPU through
Metal. A weight matrix stays in the format it has in its model file (F16, Q8_0, Q4_K, ...), in the memory the CPU and
the GPU share, and its products with rows of activations are computed on the GPU, with the bits tensmath gives.

```rust
use std::sync::Arc;
use tensmath::DTypeId;
use tensmath::linear::Precision;
use tensmath_metal::{Gpu, GpuWeights};

let gpu = Arc::new(Gpu::open()?);
// `None` for a format without kernels here: its products stay with tensmath on the CPU.
let weights = GpuWeights::upload(&gpu, DTypeId::GgmlQ8_0, &bytes, row_bytes, cols)?.expect("Q8_0 has kernels");
// tensmath's `linear::products` of these rows, bit for bit.
let y = weights.products(0, weights.rows(), &x, n, Precision::Exact)?;
```

## Status

Each kernel is compared with tensmath bit for bit by the tests:

- the exact products of F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, the IQ formats
  (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS), TQ1_0, TQ2_0, Q1_0, Q2_0, MXFP4 and NVFP4;
- the fast mode's products of the quantised ones among them, with the activations packed on the GPU;
- prompts (many tokens) of every quantised format above on the matrix units of Apple's newer GPUs (Metal 4's tensor
  operations): integer products, exact by construction, so the same bits;
- a mixture's experts: one token's chosen experts and a prompt's runs of tokens an expert, each in one launch;
- the operations on rows a model's pass needs (norms, the residual add, the activations, RoPE's rotation);
- weights used in place in the program's memory (a model file's memory map): no copy;
- a queue of kernels, as a CUDA stream, with pooled working memory.

On an M6 Mac mini, in the fast mode, a token of an 8B model (Q4_K_M) reads its weights at about 135 GB/s (27.5
tokens a second with tenslib), and a 512-token prompt of it runs at about 10 TFLOP/s in its Q4_K products.
Prompts of Q4_1, Q5_1, Q1_0, Q2_0 and NVFP4 are not on the matrix units yet.

Apple silicon only. On other systems `Gpu::open` says there is no Metal device, and the crate builds.

## Building and testing

```bash
make check
```

No Xcode is needed: the kernels (`kernels/*.metal`) are compiled from their source by the Metal framework when a
device is opened. On a Mac with Apple silicon the tests compare every kernel with tensmath's CPU code; elsewhere they
say there is no device and pass.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode).

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

The lookup tables in `kernels/iq.metal`, and those in `kernels/linear.metal` (`iq4nl_value`, `fp4_value`), are
ggml's, under the MIT licence: [NOTICE.md](NOTICE.md) has its notice.
