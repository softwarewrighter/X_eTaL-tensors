<p align="center">
  <img src="images/xetal-logo-violet.png" alt="X_eTaL: X underlined, a raised e, T, a raised a, L" width="121">
</p>

# X_eTaL tensors

Tensors for [X_eTaL](https://github.com/softwarewrighter/X_eTaL), the
eXperimental Extensible Typed Array Language -- built from the three
kinds of value the language already has, scalars, arrays and tuples,
with no new type: tensor libraries written in X_eTaL, educational
demos that connect the mathematics to array programs, static types and
memory layout, and, later, shape analysis, a tensor inspector, a live
site, and Rust-backed and GPU execution.

## What a tensor is here

A tensor is an X_eTaL array. X_eTaL arrays are rectangular and of any
rank, so a number is already a rank-0 tensor, a vector rank 1, a
matrix rank 2, a batch of color images rank 4:

| Value | Shape | Rank | Elements |
| ----- | ----- | ---- | -------- |
| `7.0` | (empty) | 0 | 1 |
| `1 2 3 4` | `4` | 1 | 4 |
| `3 4 r_eshape r_ange 12` | `3 4` | 2 | 12 |
| `4 3 3 4 r_eshape 0.0` | `4 3 3 4` | 4 | 144 |

The number of elements is the product of the shape, and the product of
no lengths is 1: that is why a scalar has one element. Shapes are
values, checked when a program runs, so tensors of any size stay
statically typed: the type says Int or Float, the shape is data.

A single number extends over an array (`2 * M` doubles every
element); arrays of two different shapes are an error, never silently
broadcast. Broadcasting is something a program asks for by name.

## Status

Set up: the plan, the process and the research it starts from. The
libraries are next.

| Library | Alias | What |
| ------- | ----- | ---- |
| Tensor | `tn:` | rank, size, creation, shape transformations, explicit broadcasting |
| Layout | `ly:` | flat and strided representations, views without copying, memory sizes |
| Contract | `ct:` | dot, outer, matrix products, contraction, einsum |
| Neural | `nn:` | activations, softmax, dense layers, losses |
| Conv | `cv:` | convolution and pooling |
| Quantize | `qz:` | int8 quantization, LoRA parameter counts |

## Documentation

- [docs/plan.md](docs/plan.md) -- decisions and roadmap
- [docs/research.pdf](docs/research.pdf) -- the design discussion this
  repository starts from (archival)

## Related repositories

- [X_eTaL](https://github.com/softwarewrighter/X_eTaL) -- the language
  ([live](https://softwarewrighter.github.io/X_eTaL/))
- [X_eTaL-libraries](https://github.com/softwarewrighter/X_eTaL-libraries) --
  libraries written in X_eTaL, whose layout and process this
  repository follows
- [X_eTaL-extensions](https://github.com/softwarewrighter/X_eTaL-extensions) --
  native Rust extensions for X_eTaL
- [X_eTaL-graphics](https://github.com/softwarewrighter/X_eTaL-graphics) --
  portable GPU graphics for X_eTaL

## Links

- Blog: [Software Wrighter Lab](https://software-wrighter-lab.github.io/)
- Discord: [Join the community](https://discord.com/invite/Ctzk5uHggZ)
- YouTube: [Software Wrighter](https://www.youtube.com/@SoftwareWrighter)

## Copyright

Copyright (c) 2026 Michael A Wright

## License

MIT. See [`LICENSE`](LICENSE) and [`COPYRIGHT`](COPYRIGHT).
