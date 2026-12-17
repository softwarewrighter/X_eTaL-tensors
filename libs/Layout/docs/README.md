# Layout

Flat and strided tensor layouts: strides, offsets, views without
copying, memory sizes.

```
"ly:" u_se< "Layout"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `ly:` is the
recommended alias.

A tensor is an X_eTaL array (the [Tensor](../../Tensor/docs/README.md)
library). This library shows how such a tensor sits in memory, as two
tuples of ordinary values:

| Form | Tuple | Meaning |
| ---- | ----- | ------- |
| flat | `(shape, data)` | the elements as one vector, row after row |
| strided | `(shape, strides, offset, data)` | a view: the element at index i is data element `offset + strides +.x (i - 1)` |

Indexes count from 1, as X_eTaL counts; offsets into the data count
from 0, as memory addresses do. A transpose, a slice or a broadcast is
a new view of the same data -- only the shape, the strides and the
offset change -- which is how PyTorch and NumPy avoid copying.
`ly:m_aterialize` turns a view back into an array, and every view
operation is tested against the array operation it stands for. The
data is a value, so two views of it are two values; sharing the memory
itself is for Rust-backed storage, later.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `ly:f_lat a` | `a -> (Int, a)` | `(shape, data)` |
| `ly:u_nflat (shape, data)` | `(Int, a) -> a` | the array again; `length-mismatch` unless the data fills the shape |
| `ly:s_trides shape` | `Num a => a -> a` | row-major strides in elements, the last axis 1; none for a scalar |
| `ly:v_iew a` | `Num b => a -> (Int, Int, b, a)` | a's view: its shape, row-major strides, offset 0, its data |
| `ly:a_ddresses view` | `Any a => (Int, Int, Int, a) -> Int` | the data offset of each element, in the view's shape |
| `ly:m_aterialize view` | `(Int, Int, Int, a) -> a` | the array the view describes; `domain` when it reaches outside its data |
| `index ly:o_ffsetOf view` | `(Num a, Any b) => a -> (a, a, a, b) -> a` | the data offset of one element |
| `ly:t_ransposeView view` | `(a, b, c, d) -> (a, b, c, d)` | the axes reversed (`o_\` as a view) |
| `perm ly:p_ermuteView view` | `Int -> (a, b, c, d) -> (a, b, c, d)` | axis i of the result is axis i of perm (Tensor's `p_ermute` as a view) |
| `axis start count ly:s_liceView view` | `Int -> (Int, Int, Int, a) -> (Int, Int, Int, a)` | count items from start along that axis: the offset moves |
| `shape ly:b_roadcastView view` | `a -> (a, b, c, d) -> (a, b, c, d)` | the view repeated to that shape by stride 0 (NumPy's broadcasting rules) |
| `ly:c_ontiguous? view` | `(a, a, b, c) -> d` | whether it reads its elements in row-major order with no gaps |
| `shape ly:r_eshapeView view` | `a -> (a, a, b, c) -> (a, a, b, c)` | the same elements in another shape, for a contiguous view; `not-contiguous` otherwise |
| `bits ly:b_ytes shape` | `Int -> Int -> Int` | bytes at that many bits per element, rounded up |

The types are shown without their constraints (`Num`, `Any`, `Truthy`;
`just types Layout` gives them in full). A precision is a number of
bits (32 for FP32, 16 for FP16 and BF16, 8 for INT8, 4 for INT4), a
value rather than a type.

## Shapes

What each function takes and gives, as [`shapes.txt`](../shapes.txt)
states it for tools to read; the notation is in
[docs/shape-rules.md](../../../docs/shape-rules.md). A view's shape and strides are values, so the rules follow them: a
transpose reverses both, and `r_eshapeView` needs strides that are
contiguous.

```text
# A view is (shape, strides, offset, data): s and t are its shape's and
# its strides' items, o and d the rest as they come.
f_lat : [*s] -> ([rank(s)] = <*s>, [prod(s)])
u_nflat : (<*s>, [*d]) -> [*s] where prod(s) = tally(d), prod(s) <= prod(d)

s_trides : <*s> -> [rank(s)] = <*strides(s)>
v_iew : [*s] -> ([rank(s)] = <*s>, [rank(s)] = <*strides(s)>, [] = <0>, [prod(s)])

a_ddresses : (<*s>, <*t>, [], _) -> [*s] where rank(t) = rank(s)
m_aterialize : (<*s>, <*t>, [] = <o>, [n]) -> [*s] where rank(t) = rank(s), reaches(s, t, o, n)
o_ffsetOf : <*i> (<*s>, <*t>, [*o], _) -> [*o] where rank(i) = rank(s), rank(t) = rank(s), i >= 1, i <= s

t_ransposeView : ([*x] = <*s>, [*y] = <*t>, o, d) -> ([*x] = <*reverse(s)>, [*y] = <*reverse(t)>, o, d)
p_ermuteView : <*p> (<*s>, <*t>, o, d) -> ([rank(s)] = <*permute(p, s)>, [rank(s)] = <*pick(p, t)>, o, d)
s_liceView : <a, b, n> (<*s>, <*t>, [*x] = <*o>, d) -> ([rank(s)] = <*set(a, n, s)>, [rank(t)] = <*t>, [*x] = <*o + (b - 1) * at(a, t)>, d)
               where b >= 1, n >= 0, b + n - 1 <= at(a, s)
b_roadcastView : [*x] = <*z> (<*s>, <*t>, o, d) -> ([*x] = <*expand(z, s)>, [rank(z)], o, d) where rank(t) = rank(s)

c_ontiguous? : (<*s>, <*t>, _, _) -> [] where rank(t) = rank(s)
r_eshapeView : <*z> (<*s>, <*t>, o, d) -> ([rank(z)] = <*z>, [rank(z)] = <*strides(z)>, o, d)
                 where prod(z) = prod(s), rank(t) = rank(s), contiguous(s, t)

b_ytes : [] = <b> <*s> -> [] = <(7 + b * prod(s)) / 8> where b >= 1
```

## Examples

From `../tests/examples.xtl` (each also checked in `../tests/views.xtl`):

```
      ly:f_lat m
(2 3, 1 2 3 4 5 6)
      ly:s_trides 2 3 4
12 4 1
      ly:v_iew m
(2 3, 3 1, 0, 1 2 3 4 5 6)
      ly:a_ddresses ly:v_iew m
0 1 2
3 4 5
      2 3 ly:o_ffsetOf ly:v_iew m
5
      ly:t_ransposeView ly:v_iew m
(3 2, 1 3, 0, 1 2 3 4 5 6)
      ly:m_aterialize ly:t_ransposeView ly:v_iew m
1 4
2 5
3 6
      2 2 2 ly:s_liceView ly:v_iew m
(2 2, 3 1, 1, 1 2 3 4 5 6)
      ly:c_ontiguous? ly:t_ransposeView ly:v_iew m
0
      3 2 ly:r_eshapeView ly:v_iew m
(3 2, 2 1, 0, 1 2 3 4 5 6)
      2 3 ly:b_roadcastView ly:v_iew 10 20 30
(2 3, 0 1, 0, 10 20 30)
      16 ly:b_ytes 4 32 2048 128
67108864
```

Here `m` is `2 3 r_eshape 1 2 3 4 5 6`. The errors, from the
`../tests/panic-*.xtl` programs:

```
      3 2 ly:r_eshapeView ly:t_ransposeView ly:v_iew 2 3 r_eshape 0
error[not-contiguous]: a view with strides 1 3 for shape 3 2 is not contiguous: reshaping it needs a copy (m_aterialize it first)
      (2 3 2) ly:s_liceView ly:v_iew 2 3 r_eshape 0
error[index]: items 3 to 4 along axis 2 of length 3
      3 1 ly:o_ffsetOf ly:v_iew 2 3 r_eshape 0
error[index]: index 3 1 is outside shape 2 3
      ly:m_aterialize (2 3, 3 1, 2, r_ange 6)
error[domain]: the view of shape 2 3, strides 3 1, offset 2 reaches outside its 6 data elements
      2 3 ly:b_roadcastView ly:v_iew 1 2
error[shape-mismatch]: shape 2 cannot broadcast to 2 3: each length must be 1 or the target's
      ly:u_nflat (2 2, r_ange 6)
error[length-mismatch]: 6 values for shape 2 2 (4 places)
      0 ly:b_ytes 2 3
error[domain]: bits per element are 1 or more, got 0
```

## Workarounds

- The tests compare tuples with `m_atch` under Check's `ch:t_rue`,
  because `ch:i_s` takes arrays only
  ([ask L1](../../../docs/xetal-libraries-asks.md)).

## Demos

- [`demos/memory-explorer.xtl`](../demos/memory-explorer.xtl): a 2 by 3
  matrix in memory, its addresses, the transpose that moves no data, a
  slice and a stride-0 broadcast.
- [`demos/memory-calculator.xtl`](../demos/memory-calculator.xtl): the
  bytes an attention tensor (4 32 2048 128) takes at FP32, FP16, INT8
  and INT4, and its share of a 6 to 64 GiB device (with X_eTaL-libraries'
  Format for the table).

## Provenance

Written for X_eTaL-tensors from the documented behavior of PyTorch's
strided tensors (`stride`, `storage_offset`, `view`, `transpose`,
`permute`, `narrow`, `expand`, `is_contiguous`) and NumPy's (`strides`,
basic slicing, `broadcast_to`), with strides counted in elements, not
bytes, and the research behind this repository (`docs/research.txt`,
sections 2 and 10: approaches B and C, the memory explorer and the
memory calculator).
