# Changelog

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
