<p align="center">
  <img src="images/xetal-logo-violet.png" alt="X_eTaL: X underlined, a raised e, T, a raised a, L" width="121">
</p>

# X_eTaL tensors

Tensors for [X_eTaL](https://github.com/softwarewrighter/X_eTaL), the
eXperimental Extensible Typed Array Language -- built from the three
kinds of value the language already has, scalars, arrays and tuples,
with no new type: tensor libraries written in X_eTaL, educational
demos that connect the mathematics to array programs, static types and
memory layout, and an interactive site; later, shape analysis, a
tensor inspector, and Rust-backed and GPU execution.

## Try it live

In your browser, on X_eTaL's own engine (WebAssembly): each page's
controls write an X_eTaL program, shown beside what it printed, and
run it; the state rides in the address, so a link shares it.

| Page | What you can do |
| ---- | --------------- |
| [Tensor playground](https://softwarewrighter.github.io/X_eTaL-tensors/play/#playground) | add or remove axes, pick an element, a slice and a view (a transpose or a reshape); see the tensor, its flat memory and its strides |
| [RGB images](https://softwarewrighter.github.io/X_eTaL-tensors/play/#rgb) | an 8 by 8 picture as a tensor [8,8,3]: each channel's gain, brightness and contrast, a crop, gray as a contraction, channels first (CHW) as a permute |
| [Tensor operations](https://softwarewrighter.github.io/X_eTaL-tensors/play/#operations) | every product, contraction, sum and einsum with the shapes you choose, and the error a mismatch gives |
| [Convolution explorer](https://softwarewrighter.github.io/X_eTaL-tensors/play/#convolution) | a kernel moving across an image window by window: kernel, stride, padding, channels and batch, the output size and the feature maps |
| [A network as tensor shapes](https://softwarewrighter.github.io/X_eTaL-tensors/play/#network) | a batch through the layers you choose to the logits and the loss, with each layer's parameters |
| [Transformer microscope](https://softwarewrighter.github.io/X_eTaL-tensors/play/#attention) | batch, heads, tokens and head dimension: queries, keys, values, scores and attention weights for one head, each row a softmax |
| [LoRA's parameters](https://softwarewrighter.github.io/X_eTaL-tensors/play/#lora) | a matrix, a rank and a precision: the trained parameters, their share and their bytes at every rank |
| [Memory calculator](https://softwarewrighter.github.io/X_eTaL-tensors/play/#memory) | a shape, a precision and a device: the bytes at 32, 16, 8 and 4 bits and the share of the device |

And [every demo, live](https://softwarewrighter.github.io/X_eTaL-tensors/play/): edit it, check it (a type error, or
a shape error in a tensor library call, found before it runs and
marked at its line and column), run it, or step through it as a
notebook with every tensor's shape, rank and bytes, those not run yet
as the shape analyzer knows them.

**The site:** [softwarewrighter.github.io/X_eTaL-tensors](https://softwarewrighter.github.io/X_eTaL-tensors/)
-- every demo drawn as X_eTaL shows it, beside the output its test
recorded, each library's reference page, and its source with every
name linked to its definition.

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

## A short tour

With `m := 2 3 r_eshape 1 2 3 4 5 6`, `a := 2 3 r_eshape 1 2 3 4 5 6`,
`b := 3 2 r_eshape 1 0 0 1 1 1`, and the research's 5 by 5 image `img`
and Laplacian kernel `lap` (each line is from a demo, and its result is
a recorded test output):

```
      tn:d_escribe 4 3 32 32 r_eshape 0.0
shape 4 3 32 32, rank 4, 12288 elements
      m + (s_hape m) tn:b_roadcastTo 100 200 300
101 202 303
104 205 306
      "ij,jk->ik" ct:e_insum< c"(a, b)"
 4  5
10 11
      img cv:c_onv2d lap
-18 27 -18
 27  0  27
-18 27 -18
      16 qz:l_oraParameters 4096 4096
131072
```

## Demos

The research's educational demos, each a short program using the
libraries (`just demos` runs them all, `just demos 07` one), each with
its output recorded and checked by the gate:

1. [Scalar to tensor](demos/01-scalar-to-tensor.xtl): a number, a vector, a matrix, a batch of images
2. [Shape and rank](demos/02-shape-and-rank.xtl): lengths, axes, empty tensors, element types
3. [Reshape and strides](demos/03-reshape-and-strides.xtl): memory, strides, a transpose that moves no data
4. [Scalar extension](demos/04-scalar-extension.xtl): one number over a tensor; broadcasting by name
5. [RGB images](demos/05-rgb-images.xtl): HWC to CHW, gray as a contraction, batches, bytes
6. [Tensor arithmetic](demos/06-tensor-arithmetic.xtl): elementwise operations and reductions over axes
7. [Contraction](demos/07-tensor-contraction.xtl): dot, outer, matmul, einsum, tensordot
8. [Convolution](demos/08-convolution.xtl): the Laplacian kernel, padding, stride, channels, pooling
9. [Neural networks](demos/09-neural-networks.xtl): 32 784 to 32 128 to 32 10 to a scalar loss
10. [Transformer tensors](demos/10-transformer-tensors.xtl): attention's Q, K, V, scores and softmax
11. [LoRA](demos/11-lora.xtl): 131,072 trainable parameters for a 4096 by 4096 matrix, 0.78%
12. [Quantization](demos/12-quantization.xtl): int8, its scale and its error

Each library has demos of its own, listed on its reference page.

## Start here

```sh
git clone https://github.com/softwarewrighter/X_eTaL-tensors
cd X_eTaL-tensors
just xetal          # X_eTaL at the known-good commit (XETAL_COMMIT): work/xetal, bin/xetal
just libraries      # X_eTaL-libraries at LIBRARIES_COMMIT: work/libraries
just eval "s_hape 2 3 r_eshape r_ange 6"   # an expression, every library on XETAL_PATH
just libs           # the libraries here: name, alias, what
just demos          # the numbered demos
just shapes prog.xtl   # shape errors in its tensor library calls, found before it runs
just inspect prog.xtl  # each binding's shape, rank, type, bytes, strides and maker (--run fills in the rest)
just pages          # the site and its live demos, into pages/ (just publish puts it on GitHub Pages)
just gate           # every check: baselines, pinned types, the site, spelling, CHANGES, markdown
```

([`just`](https://github.com/casey/just) runs the recipes; `just` alone
lists them. The tests are reg-rs
baselines; the scripts run Python only through
[uv](https://docs.astral.sh/uv/).) To use the libraries from your own
programs, put their directories on `XETAL_PATH`:
`export XETAL_PATH="$(just path)"`.

## Libraries

Six libraries, each with its tests, pinned types, reference page and
demos:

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
demos/                  the numbered demos; demos/baselines/ their recorded outputs
templates/Library/      what just new-lib starts a library from
crates/                 the live site's Rust crates: the engine (X_eTaL's own, with these libraries), the Yew app
scripts/                the gate, the tests, the site, the pinned clones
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
