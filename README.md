# tensmath-metal

[tensmath](https://github.com/tensmath/tensmath) on Apple silicon graphics, with the same answers down to the last bit.

tensmath is the arithmetic behind running a language model, on an ordinary processor. This does the same sums on a Mac's graphics, through
Metal. The weights stay as they are in the model's file, in the memory the processor and the graphics share, so there's nothing to copy.

It's part of a spare time project I started to learn how language models work, by building every part of one. To run a whole model, see [tenslib](https://github.com/tenslib/tenslib).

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

## What works

All of this is tested against tensmath, bit for bit:

- **Exact products** with F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, the IQ formats (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS,
  IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS), TQ1_0, TQ2_0, Q1_0, Q2_0, MXFP4 and NVFP4.
- **Fast products** with all of those that are quantised.
- **Prompts on the matrix units** of Apple's newer chips (Metal 4's tensor operations). They multiply whole numbers there, so nothing is lost. Q4_1,
  Q5_1, Q1_0, Q2_0 and NVFP4 don't use them yet, so prompts are slower with those.
- **MoE models' experts,** for one token or a whole prompt.
- **The steps in between:** norms, adding, the activations and rotary positions.
- **Weights straight from the file,** mapped into memory, with no copy.
- **A queue for kernels,** with working memory that gets reused.

On an M6 Mac mini in fast mode, an 8B model (Q4_K_M) writes 27.5 tokens a second with tenslib, reading its weights at about 135 GB/s. The Q4_K
products for a 512-token prompt run at about 10 TFLOP/s.

It's only for Apple silicon. It still builds on other systems, where `Gpu::open` tells you there's no Metal device.

## Working on it

```bash
make check
```

You don't need Xcode: macOS compiles the kernels (`kernels/*.metal`) when the program opens the device. On an Apple silicon Mac the tests compare
every kernel with the processor's version. Anywhere else they say there's no device, and pass.

## Licence

Copyright (c) 2026 Nick Reynolds (goldnode).

Licensed under either of

- the Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))
- the MIT licence ([LICENSE-MIT](LICENSE-MIT))

at your option.

The lookup tables in `kernels/iq.metal`, and those in `kernels/linear.metal` (`iq4nl_value`, `fp4_value`), are
ggml's, under the MIT licence: [NOTICE.md](NOTICE.md) has its notice.
