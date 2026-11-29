# Tensor

Tensors as X_eTaL arrays: rank, size, creation, shapes, explicit
broadcasting.

```
"tn:" u_se< "Tensor"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `tn:` is the
recommended alias.

A tensor is an X_eTaL array of any rank, and nothing more: a number is
a rank-0 tensor, a vector rank 1, a matrix rank 2. Its shape is the
built-in `s_hape t`, the length of each axis, and its element type
(Int or Float) is part of its static type, which `xetal type` shows;
the shape is not part of the type, so one function serves every rank.
Shapes are checked when the program runs: a function given a shape it
cannot use stops with an error naming the shapes (`shape-mismatch`,
`length-mismatch`, `rank`, `domain`), never a silent repair.

A shape is a vector of lengths. One length alone is a one-axis shape,
as `r_eshape` takes it (`tn:z_eros 3`), and the empty shape, written
`0 t_ake 1` (an Int vector with no items), is a scalar's.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `tn:r_ank t` | `a -> Int` | the number of axes; 0 for a scalar |
| `tn:s_ize t` | `a -> Int` | the number of elements: the product of the shape, 1 for a scalar, 0 with an empty axis |
| `tn:s_calar? t` | `Truthy b => a -> b` | whether t has rank 0 |
| `tn:a_xes t` | `a -> Int` | the axis numbers, 1 to the rank |
| `tn:d_escribe t` | `a -> Char` | a line saying t's shape, rank and number of elements |
| `a tn:s_ameShape? b` | `Truthy c => a -> b -> c` | whether a and b have the same shape |
| `a tn:r_equireSame b` | `a -> b -> b` | b, when it has a's shape; `shape-mismatch` naming both otherwise |
| `shape tn:f_ill v` | `Int -> a -> a` | that shape, every element the scalar v |
| `tn:z_eros shape` | `Num a => Int -> a` | zeros of that shape (Int unless the context wants Float) |
| `tn:z_erosF shape` | `Int -> Float` | Float zeros |
| `tn:o_nes shape` | `Num a => Int -> a` | ones of that shape |
| `tn:o_nesF shape` | `Int -> Float` | Float ones |
| `tn:a_range n` | `Int -> Int` | the Ints 0 to n - 1 |
| `shape tn:f_romData d` | `Int -> a -> a` | the vector d laid into the shape, row after row; `length-mismatch` unless d fills it exactly |

The built-in `r_equireShape` checks a tensor against a shape written
out (`2 3 r_equireShape t`), and `xetal lint` reads it as a fact
about t's shape from there on.

## Examples

From `../tests/core.xtl`, each checked against the value written out
(`ok: ...` is the Check library's report):

```
      tn:r_ank 7.0
0
      tn:s_ize 4 3 3 4 r_eshape 0.0
144
      tn:s_ize 0 3 r_eshape 0
0
      tn:a_range 5
0 1 2 3 4
      3 4 tn:f_romData r_ange 12
1  2  3  4
5  6  7  8
9 10 11 12
      tn:d_escribe 3 4 r_eshape r_ange 12
shape 3 4, rank 2, 12 elements
      tn:d_escribe 7.0
shape (scalar), rank 0, 1 element
```

The errors, from the `../tests/panic-*.xtl` programs:

```
      2 2 tn:f_romData r_ange 6
error[length-mismatch]: 6 values for shape 2 2 (4 places)
      2 2 tn:f_ill 1 2
error[rank]: f_ill takes one value, got shape 2
      (2 3 r_eshape 0) tn:r_equireSame 3 2 r_eshape 0
error[shape-mismatch]: shapes 2 3 and 3 2 differ
      tn:z_eros 2 -1
error[domain]: a length is 0 or more, got shape 2 -1
```

## Demos

- [`demos/scalar-to-tensor.xtl`](../demos/scalar-to-tensor.xtl): a
  scalar, a one-element vector and a one-element matrix (one element
  each, ranks 0, 1 and 2), empty tensors, and why the product of no
  lengths is 1.

## Provenance

Written for X_eTaL-tensors from the documented behavior of NumPy
(`ndim`, `size`, `zeros`, `ones`, `full`, `arange`) and PyTorch (`dim`,
`numel`, `tensor(...).reshape`), and the research behind this
repository (`docs/research.txt`, sections 1 and 3), with X_eTaL's axes
counted from 1 and `f_romData` refusing data that does not fit where
`r_eshape` would repeat or drop items.
