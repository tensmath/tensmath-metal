# Changelog

## 0.2.2

- Q2_0's fast products are integer products, as tensmath 0.2.1 defines them (its bits): one token, a few, a prompt's on the matrix units,
  and a mixture's experts. They were the exact product with rounded activations. One token reads its weights at 89 GB/s on an M6.

## 0.2.1

- Fast products of several tokens on the Macs without Metal 4's tensor operations (M1 to M4) are made on the SIMD-group matrices for every
  format that has a tensor kernel, by the same kernels compiled the other way (kernels/tensor.metal); only Q4_K was. The same values, and much
  faster: a pass of 64 tokens of gemma-4-E2B Q8_0 took 2,200 ms and takes 128 (on an M6 with its tensors turned off; not measured on an older Mac).
  `TENSMATH_METAL_TENSORS=0` turns the tensors off, to compare.
- Fast products of 2 to 15 tokens are made as those of 16 and more were: up to 13 times as fast with the tensors (a pass of 15 tokens of
  gemma-4-E2B Q8_0 on an M6: 522 ms, now 40). A few tokens at a time is how guessed tokens are checked, and how a short message is read.

## 0.2.0

- Q4_1 and Q5_1 in the fast mode, as tensmath 0.2.0 defines them: their
  activations packed as Q8_1 (`pack_q8_1`: Q8_0's values and scales, and each block's f16 sum, kept as a float where
  Q8_0 keeps its 16-bit sum), and integer products for one, two and more tokens, one token a lane a row, and a
  mixture's experts (`fast_*_q4_1`, `fast_*_q5_1`): per block `fma(dw * da, I, fma(mw, sa, y))`, tensmath's bits. They
  were the exact product of the activations as they are. No tensor (SIMD-group matrix) kernels for them yet: prompts
  take the `fast_many_` kernels.
- The tensor operations' kernels count as missing where the GPU refuses their pipelines, not only where the compiler
  refuses their library (GitHub's macOS 26 virtual machines: "unsupported deferred-static-alloca-size function body"):
  one is made when the device opens, and the products take the other kernels there.
- The tests compare a result tensmath gives below 2^-100 (a subnormal, or computed through one) with a zero of its sign
  on a GPU that flushes subnormals (those virtual machines); on Apple silicon's GPUs every bit is compared, as before.
- Breaking, through tensmath 0.2.0: `Packing` has a third variant, `Q8_1`.

## 0.1.0

The first release: tensmath's arithmetic on Apple silicon GPUs, through Metal. Every kernel gives the bits of
tensmath's CPU definition, and the tests compare each with it.

- `Gpu`: the system's Metal device, with the kernels compiled from their source when it is opened (no Xcode needed).
  Apple silicon only; on other systems `Gpu::open` says there is no Metal device, and the crate builds.
- `GpuWeights`: a weight matrix in its file's format, uploaded or used in place in the program's memory (a model
  file's memory map, `GpuWeights::in_memory`), and its exact products with rows of activations, as tensmath's
  `linear::products` gives them, for F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
  IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, TQ1_0, TQ2_0, Q1_0, Q2_0, MXFP4 and NVFP4.
- The fast mode's products of the quantised formats, for one token and for several, with the activations packed on
  the GPU: tensmath's fast-mode bits.
- Prompts (many tokens) on the matrix units of Apple's newer GPUs (Metal 4's tensor operations), as integer products:
  exact by construction. Q4_1, Q5_1, Q1_0, Q2_0 and NVFP4 prompts are not on them yet.
- A mixture's experts: one token's chosen experts, and a prompt's runs of tokens an expert, each in one launch.
- The operations on rows of a model's pass (RMS norm, the residual add, SwiGLU, GeGLU, RoPE's rotation, scale, Gemma's
  soft cap and the rest a pass needs), each tensmath's bits.
- A queue of kernels in calling order with pooled working memory, batches of their own (`Commands`), and `HEADERS` and
  `Gpu::compile` for a library that writes its own kernels against tensmath's definitions.
