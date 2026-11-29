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

## Two meanings of "tensor"

The word means different things to a mathematician and to a machine
learning engineer.

- **In mathematics and physics**, a tensor is a multilinear map, or an
  element of a tensor product of vector spaces, defined by how it
  behaves under a change of basis. Its components form an array only
  once a basis is chosen; it has a type (p, q) counting its
  contravariant and covariant indices; and the metric raises and
  lowers indices. A stress tensor or the metric of general relativity
  is the same object in every coordinate system, while its array of
  numbers changes.
- **In machine learning** (PyTorch, NumPy, TensorFlow, JAX), a tensor is
  a rectangular multidimensional array of numbers: a shape, an element
  type and the data, often with strides and a device. There is no basis,
  no transformation law and no upper or lower index. A batch of images
  of shape `32 3 224 224` is a tensor because it has four axes, not
  because it transforms in a particular way.

**This repository is about the second meaning.** The libraries work
with shapes, axes, broadcasting, reshaping, contraction, einsum,
activations, layers, convolution, memory layout and quantization: the
vocabulary of deep learning frameworks. Where the mathematics shows
through, as in contraction and Einstein notation, the libraries keep to
its index bookkeeping (which axes pair up and are summed) and leave out
covariance, contravariance and metrics.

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

## Start here

```sh
git clone https://github.com/softwarewrighter/X_eTaL-tensors
cd X_eTaL-tensors
just xetal          # X_eTaL at the known-good commit (XETAL_COMMIT): work/xetal, bin/xetal
just libraries      # X_eTaL-libraries at LIBRARIES_COMMIT: work/libraries
just eval "s_hape 2 3 r_eshape r_ange 6"   # an expression, every library on XETAL_PATH
just libs           # the libraries here: name, alias, what
just gate           # every check: baselines, pinned types, spelling, CHANGES, markdown
```

([`just`](https://github.com/casey/just) runs the recipes; `just` alone
lists them. The tests are reg-rs
baselines; the scripts run Python only through
[uv](https://docs.astral.sh/uv/).) To use the libraries from your own
programs, put their directories on `XETAL_PATH`:
`export XETAL_PATH="$(just path)"`.

## Status

The libraries are being written, one at a time, each with its tests,
pinned types, reference page and demos:

| Library | Alias | What |
| ------- | ----- | ---- |
| [Tensor](libs/Tensor/docs/README.md) | `tn:` | rank, size, creation, checks, shape transformations, explicit broadcasting |
| [Layout](libs/Layout/docs/README.md) | `ly:` | flat and strided representations, views without copying, memory sizes |
| [Contract](libs/Contract/docs/README.md) | `ct:` | dot, outer, matrix products, sums over axes, contraction, einsum (the spec checked when the program is compiled) |
| [Neural](libs/Neural/docs/README.md) | `nn:` | activations, softmax, dense layers, an MLP forward pass, losses |
| [Conv](libs/Conv/docs/README.md) | `cv:` | 2-D convolution (stride, padding, channels, batches), im2col, pooling |
| [Quantize](libs/Quantize/docs/README.md) | `qz:` | int8 quantization (symmetric, affine, per channel), its error, LoRA parameter counts |

## Layout

```
libs/<Name>/src/        a library, <Name>.xtl
libs/<Name>/tests/      reg-rs baselines: test programs, pinned export types, demos
libs/<Name>/docs/       its reference page
libs/<Name>/demos/      programs that use it
templates/Library/      what just new-lib starts a library from
scripts/                the gate, the tests, the pinned clones
docs/                   the plan, the asks, the research
```

## Documentation

- [docs/plan.md](docs/plan.md) -- decisions and roadmap
- [docs/xetal-asks.md](docs/xetal-asks.md) -- what the libraries need
  from X_eTaL
- [docs/xetal-libraries-asks.md](docs/xetal-libraries-asks.md) -- what
  they need from X_eTaL-libraries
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
