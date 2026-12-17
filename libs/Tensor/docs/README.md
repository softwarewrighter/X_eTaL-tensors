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

### Shapes

Axes count from 1, as X_eTaL's axis subscripts do; an axis given as a
value works for any rank (the function moves it with `t_ranspose`).
None of these moves an element in the row-after-row order except
`p_ermute` and `m_oveAxis`, which reorder the axes themselves.

| Function | Type | What |
| -------- | ---- | ---- |
| `shape tn:r_eshapeTo t` | `Int -> a -> a` | t's elements in that shape; one length may be -1, inferred; never repeats or drops an element (`length-mismatch`) |
| `tn:f_latten t` | `a -> a` | every element as one vector (a scalar becomes a one-element vector) |
| `tn:s_queeze t` | `a -> a` | t without its length-1 axes |
| `axis tn:i_nsertAxis t` | `Int -> a -> a` | a new length-1 axis at that position, 1 to the rank + 1 |
| `axis tn:r_emoveAxis t` | `Int -> a -> a` | t without that axis, which must have length 1 |
| `perm tn:p_ermute t` | `Int -> a -> a` | the axes reordered: axis i of the result is axis i of perm in t |
| `from to tn:m_oveAxis t` | `Int -> a -> a` | axis from moved to position to, the others in order |

`perm tn:p_ermute t` is PyTorch's `permute` and NumPy's `transpose`
with axes. X_eTaL's built-in `t_ranspose` (APL's dyadic transpose)
takes the inverse order -- the left argument says where each axis goes,
not where each comes from -- so `perm tn:p_ermute t` is
`(g_rade perm) t_ranspose t`. Use whichever reads better.

### Broadcasting

X_eTaL extends a single value over an array (`10 * m`) and refuses two
arrays of different shapes. To combine them, broadcast one explicitly:

| Function | Type | What |
| -------- | ---- | ---- |
| `sa tn:b_roadcastShape sb` | `Num a => a -> a -> a` | the shape both broadcast to: aligned from the right, at each axis equal lengths or a 1 |
| `shape tn:b_roadcastTo t` | `Int -> a -> a` | t repeated to that shape: its length-1 axes (and missing leading axes) repeat; never removes an axis or stretches another length |
| `a tn:e_xpandAs b` | `a -> b -> b` | b broadcast to a's shape |
| `axis n tn:r_epeatAxis t` | `Int -> a -> a` | each item along that axis repeated n times |

The rules are NumPy's: `m + (s_hape m) tn:b_roadcastTo bias` adds a
bias row to every row of m, where NumPy would write `m + bias` and
broadcast without being asked.

The rank, the number of axes (0 for a scalar), is X_eTaL's built-in
`r_ankOf t`, and the functions here use it; X_eTaL's `r_ank` is the
rank form, `k 'f r_ank x`, which applies a function to each rank-k
cell.

The built-in `r_equireShape` checks a tensor against a shape written
out (`2 3 r_equireShape t`), and `xetal lint` reads it as a fact
about t's shape from there on.

## Shapes

What each function takes and gives, as [`shapes.txt`](../shapes.txt)
states it for tools to read; the notation is in
[docs/shape-rules.md](../../../docs/shape-rules.md). `<*s>` is an operand whose values are a shape (or axes), as `r_eshapeTo`
and `b_roadcastTo` take it.

```text
s_ize : [*s] -> [] = <prod(s)>
s_calar? : _ -> []
a_xes : [*s] -> [rank(s)] = <*axes(s)>
d_escribe : _ -> [_]

s_ameShape? : _ _ -> []
r_equireSame : [*s] [*s] -> [*s]

f_ill : <*s> [] -> [*s]
z_eros : <*s> -> [*s]
z_erosF : <*s> -> [*s]
o_nes : <*s> -> [*s]
o_nesF : <*s> -> [*s]
a_range : [] = <n> -> [n]
f_romData : <*s> [n] -> [*s] where prod(s) = n

r_eshapeTo : <*z> [*s] -> [*reshape(z, s)]
f_latten : [*s] -> [prod(s)]
s_queeze : [*s] -> [*squeeze(s)]
i_nsertAxis : [] = <a> [*s] -> [*insert(a, s)]
r_emoveAxis : [] = <a> [*s] -> [*drop(a, s)] where at(a, s) = 1
p_ermute : <*p> [*s] -> [*permute(p, s)]
m_oveAxis : <from, to> [*s] -> [*move(from, to, s)]

b_roadcastShape : <*a> <*b> -> [rank(broadcast(a, b))] = <*broadcast(a, b)>
b_roadcastTo : <*z> [*s] -> [*expand(z, s)]
e_xpandAs : [*z] [*s] -> [*expand(z, s)]
r_epeatAxis : <a, n> [*s] -> [*repeat(a, n, s)]
```

## Examples

From `../tests/core.xtl`, each checked against the value written out
(`ok: ...` is the Check library's report):

```
      r_ankOf 7.0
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

Shapes and broadcasting, from `../tests/examples.xtl` (each also
checked in `../tests/shape.xtl`):

```
      3 -1 tn:r_eshapeTo tn:a_range 6
0 1
2 3
4 5
      s_hape 2 tn:i_nsertAxis 2 3 r_eshape 0
2 1 3
      s_hape tn:s_queeze 1 2 1 3 r_eshape 0
2 3
      s_hape 3 1 2 tn:p_ermute 4 5 3 r_eshape 0
3 4 5
      s_hape 3 1 tn:m_oveAxis 4 5 3 r_eshape 0
3 4 5
      2 3 tn:b_roadcastTo 100 200 300
100 200 300
100 200 300
      2 3 tn:b_roadcastTo 2 1 r_eshape 1 2
1 1 1
2 2 2
      (8 1 6 1) tn:b_roadcastShape 7 1 5
8 7 6 5
      1 2 tn:r_epeatAxis 2 2 r_eshape 1 2 3 4
1 2
1 2
3 4
3 4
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
      2 2 tn:r_eshapeTo r_ange 6
error[length-mismatch]: shape 2 2 has 4 places for 6 elements
      4 -1 tn:r_eshapeTo r_ange 6
error[length-mismatch]: no length for the -1 in shape 4 -1 makes 6 elements
      2 -1 -1 tn:r_eshapeTo r_ange 12
error[domain]: a shape has one -1 at most, got 2 -1 -1
      3 tn:r_emoveAxis 2 3 r_eshape 0
error[axis]: axis 3 of a rank-2 tensor, whose axes are 1 to 2
      1 tn:r_emoveAxis 2 3 r_eshape 0
error[shape-mismatch]: axis 1 has length 2; only a length-1 axis can be removed
      4 tn:i_nsertAxis 2 3 r_eshape 0
error[axis]: a new axis goes at position 1 to 3 of a rank-2 tensor, got 4
      1 2 tn:i_nsertAxis 2 3 r_eshape 0
error[axis]: an axis is one number, got 1 2
      1 1 tn:p_ermute 2 3 r_eshape 0
error[domain]: a permutation lists each of the axes 1 to 2 once, got 1 1
      2 3 tn:b_roadcastTo 1 2
error[shape-mismatch]: shape 2 cannot broadcast to 2 3: each length must be 1 or the target's
      3 tn:b_roadcastTo 2 3 r_eshape 0
error[rank]: broadcasting never removes an axis: shape 2 3 to 3
      (2 3) tn:b_roadcastShape 4
error[shape-mismatch]: shapes 2 3 and 4 do not broadcast: lengths 3 and 4 at axis 2
```

## Demos

- [`demos/scalar-to-tensor.xtl`](../demos/scalar-to-tensor.xtl): a
  scalar, a one-element vector and a one-element matrix (one element
  each, ranks 0, 1 and 2), empty tensors, and why the product of no
  lengths is 1.
- [`demos/reshape-and-broadcast.xtl`](../demos/reshape-and-broadcast.xtl):
  one vector in three shapes, an image from HWC to CHW, a scalar
  extending by itself and a bias row broadcast by name.

## Provenance

Written for X_eTaL-tensors from the documented behavior of NumPy
(`ndim`, `size`, `zeros`, `ones`, `full`, `arange`, `reshape`, `squeeze`,
`expand_dims`, `transpose`, `moveaxis`, `broadcast_shapes`,
`broadcast_to`, `repeat`) and PyTorch (`dim`, `numel`, `reshape`,
`unsqueeze`, `squeeze`, `permute`, `movedim`, `expand`, `expand_as`), and
the research behind this repository (`docs/research.txt`, sections 1, 3
and 5), with X_eTaL's axes
counted from 1 and `f_romData` refusing data that does not fit where
`r_eshape` would repeat or drop items.
