# Notices

tensmath-metal is under the MIT licence or the Apache License 2.0, at your option (LICENSE-MIT, LICENSE-APACHE). One
part of it is copied from another work under the MIT licence, whose notice below goes with that part.

## ggml's lookup tables

`kernels/iq.metal` holds the lookup tables of ggml's IQ formats (the grids and the sign table), and
`kernels/linear.metal` two more written as constants (`iq4nl_value`: the 16 values of IQ4_NL and IQ4_XS; `fp4_value`:
the 16 values of MXFP4), for the GPU's decoders, as tensmath's `src/generated/ggml_tables.rs` has them. Their values are copied from ggml's `src/ggml-common.h`
(https://github.com/ggml-org/ggml). ggml's licence:

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The decoders and fast products in `kernels/` are written here, to compute what tensmath computes (and so what ggml
and llama.cpp compute) for the same bytes.
