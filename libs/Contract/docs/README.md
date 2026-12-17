# Contract

Tensor products and contractions: dot, outer, matmul, batched matmul,
sums over axes, tensordot, einsum.

```
"ct:" u_se< "Contract"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `ct:` is the
recommended alias. Contract imports the
[Tensor](../../Tensor/docs/README.md) library.

The operations that pair the elements of two tensors, and the sums
that contract axes away. Axes count from 1. Every function checks the
lengths it pairs and stops with an error naming both shapes; none
broadcasts (broadcast first, with Tensor's `tn:b_roadcastTo`, when
that is what is meant).

| Operation | Input shapes | Output shape | Function |
| --------- | ------------ | ------------ | -------- |
| element-wise multiplication | `[3]`, `[3]` | `[3]` | `ct:h_adamard` |
| dot product | `[3]`, `[3]` | `[]` | `ct:d_ot` |
| outer product | `[3]`, `[4]` | `[3 4]` | `ct:o_uter` |
| matrix multiplication | `[2 3]`, `[3 4]` | `[2 4]` | `ct:m_atmul` |
| batched matrix multiplication | `[8 2 3]`, `[8 3 4]` | `[8 2 4]` | `ct:b_atchMatmul` |
| sum over the middle axis | `[2 3 4]` | `[2 4]` | `2 ct:s_umAxes` |
| sum over all axes | `[2 3 4]` | `[]` | `1 2 3 ct:s_umAxes` |

Contraction generalizes all of them: a sum, over pairs of axes, of the
products of the paired elements. In Einstein's notation, where a
repeated index is summed, the dot product is `a_i b_i`, the matrix
product `C_ik = A_ij B_jk` and the trace `A_ii`.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `a ct:h_adamard b` | `Num a => a -> a -> a` | the elementwise product of two tensors of one shape |
| `a ct:d_ot b` | `Num a => a -> a -> a` | the dot product of two vectors of one length, rank 0 |
| `a ct:o_uter b` | `Num a => a -> a -> a` | every element of a times every element of b: shape a's then b's |
| `a ct:m_atmul b` | `Num a => a -> a -> a` | the matrix product, n by k with k by m giving n by m |
| `a ct:b_atchMatmul b` | `Num a => a -> a -> a` | the matrix product of each pair along equal leading batch axes |
| `axes ct:s_umAxes t` | `Num a => Int -> a -> a` | the sum over those axes (any order; all give rank 0; none change nothing) |
| `axes ct:m_axAxes t` | `Num a => Int -> a -> a` | the largest element over those axes |
| `axes ct:m_inAxes t` | `Num a => Int -> a -> a` | the smallest element over those axes |
| `axes ct:m_eanAxes t` | `Num a => Int -> a -> Float` | the mean over those axes |
| `(axesA, axesB) ct:c_ontract (a, b)` | `Num a => (Int, Int) -> (a, a) -> a` | the sum over each pair of axes (NumPy `tensordot`): a's other axes, then b's |

### Einsum

| Function | Type | What |
| -------- | ---- | ---- |
| `"spec" ct:e_insum< c"(a, b)"` | a macro | the spec checked when the program is compiled, then the call below that its terms ask for |
| `spec ct:e_insum2 (a, b)` | `Num a => Char -> (a, a) -> a` | Einstein summation of two tensors |
| `spec ct:e_insum1 t` | `Num a => Char -> a -> a` | Einstein summation of one tensor |
| `ct:s_pecProblem spec` | `Char -> Char` | `""` for a well-formed spec, else what is wrong with it |

A spec is one or two terms of lowercase letters, a comma between
them, `->` and the output's letters. Each letter names an axis; a
letter in both terms pairs those axes (their lengths must match); a
letter left out of the output is summed; the output's letters give its
axes in their order; a letter repeated in one term reads its diagonal.
The arrow is required: the output is always said, never inferred.

| Spec | Equals |
| ---- | ------ |
| `ij,jk->ik` | `ct:m_atmul` |
| `i,i->` | `ct:d_ot` |
| `i,j->ij` | `ct:o_uter` |
| `i,i->i` | `ct:h_adamard` |
| `bij,bjk->bik` | `ct:b_atchMatmul` |
| `ijk,kl->ijl` | `(3, 1) ct:c_ontract` |
| `ii->` | the trace |
| `ii->i` | the diagonal |
| `ij->ji` | `o_\` |
| `ij->j` | `1 ct:s_umAxes` |

**Write a spec with the macro.** `"ij,jk->ik" ct:e_insum< c"(a, b)"`
checks the spec when the program is compiled: a malformed spec stops
the compiler with `error[bad-einsum]` underlining the spec, even in a
function that is never called, and a correct one becomes
`"ij,jk->ik" ct:e_insum2 ((a, b))` (one operand, `c"t"`, becomes
`ct:e_insum1`): `xetal expand` shows it. The operands are a code
string, one tensor or a tuple of two. The function the call becomes
checks the shapes when it runs, since X_eTaL knows shapes only then.
Use `ct:e_insum1` and `ct:e_insum2` directly only for a spec computed
while the program runs; they check it then.

Both tensors of a product have one element type: X_eTaL does not mix
Int and Float, so `f_loat` one of them first.

## Shapes

What each function takes and gives, as [`shapes.txt`](../shapes.txt)
states it for tools to read; the notation is in
[docs/shape-rules.md](../../../docs/shape-rules.md). Two operands that share a name agree there: `k` in `m_atmul` is the
contracted length.

```text
h_adamard : [*s] [*s] -> [*s]
d_ot : [n] [n] -> []
o_uter : [*a] [*b] -> [*a, *b]
m_atmul : [n, k] [k, m] -> [n, m]
b_atchMatmul : [*t, n, k] [*t, k, m] -> [*t, n, m]

s_umAxes : <*x> [*s] -> [*drop(x, s)]
m_axAxes : <*x> [*s] -> [*drop(x, s)] where prod(pick(x, s)) >= 1
m_inAxes : <*x> [*s] -> [*drop(x, s)] where prod(pick(x, s)) >= 1
m_eanAxes : <*x> [*s] -> [*drop(x, s)] where prod(pick(x, s)) >= 1

c_ontract : (<*x>, <*y>) ([*a], [*b]) -> [*drop(x, a), *drop(y, b)] where pick(x, a) = pick(y, b)

s_pecProblem : _ -> [_]
e_insum2 : <*spec> ([*a], [*b]) -> [*einsum(spec, a, b)]
e_insum1 : <*spec> [*a] -> [*einsum(spec, a)]
```

## Examples

From `../tests/examples.xtl` (each also checked in
`../tests/products.xtl`):

```
      1 2 3 ct:h_adamard 4 5 6
4 10 18
      1 2 3 ct:d_ot 4 5 6
32
      1 2 ct:o_uter 1 2 3
1 2 3
2 4 6
      (2 2 r_eshape 1 2 3 4) ct:m_atmul 2 2 r_eshape 1 2 3 4
 7 10
15 22
      s_hape (8 2 3 r_eshape 1) ct:b_atchMatmul 8 3 4 r_eshape 1
8 2 4
      2 ct:s_umAxes 2 3 4 r_eshape r_ange 24
15 18 21 24
51 54 57 60
      1 2 3 ct:s_umAxes 2 3 4 r_eshape r_ange 24
300
      3 ct:m_axAxes 2 3 4 r_eshape r_ange 24
 4  8 12
16 20 24
      1 ct:m_eanAxes 2 3 r_eshape r_ange 6
2.5 3.5 4.5
      (2, 1) ct:c_ontract (2 3 r_eshape r_ange 6, 3 2 r_eshape 1)
 6  6
15 15
      s_hape (3, 1) ct:c_ontract (2 3 4 r_eshape 1, 4 5 r_eshape 1)
2 3 5
```

Einsum, from the same program (each spec also checked against the
function it equals in `../tests/einsum.xtl` and, through the macro, in
`../tests/einsum-macro.xtl`):

```
      "ij,jk->ik" ct:e_insum2 (2 3 r_eshape r_ange 6, 3 2 r_eshape r_ange 6)
22 28
49 64
      "ii->" ct:e_insum1 3 3 r_eshape r_ange 9
15
      "ij->ji" ct:e_insum1 2 3 r_eshape r_ange 6
1 4
2 5
3 6
      "ij,jk->ik" ct:e_insum< c"(2 3 r_eshape r_ange 6, 3 2 r_eshape r_ange 6)"
22 28
49 64
      ct:s_pecProblem "ij,jk->il"
output letter l is in no term of ij,jk->il
```

The errors, from the `../tests/panic-*.xtl` programs:

```
      (2 3 r_eshape 1) ct:m_atmul 5 4 r_eshape 1
error[shape-mismatch]: contracted lengths 3 and 5 differ: shapes 2 3 and 5 4
      1 2 3 ct:m_atmul 3 2 r_eshape 1
error[rank]: m_atmul takes two matrices, got shapes 3 and 3 2
      1 2 3 ct:h_adamard 1 2
error[shape-mismatch]: shapes 3 and 2 differ
      1 2 3 ct:d_ot 1 2
error[length-mismatch]: contracted lengths 3 and 2 differ: shapes 3 and 2
      (2 2 r_eshape 1) ct:d_ot 1 2
error[rank]: d_ot takes two vectors, got shapes 2 2 and 2
      (8 2 3 r_eshape 1) ct:b_atchMatmul 7 3 4 r_eshape 1
error[shape-mismatch]: batch shapes 8 and 7 differ: shapes 8 2 3 and 7 3 4
      1 1 ct:s_umAxes 2 3 r_eshape 1
error[axis]: axes 1 1 of a rank-2 tensor: each axis once, from 1 to 2
      3 ct:s_umAxes 2 3 r_eshape 1
error[axis]: axes 3 of a rank-2 tensor: each axis once, from 1 to 2
      (2, 1) ct:c_ontract (2 3 r_eshape 1, 4 2 r_eshape 1)
error[shape-mismatch]: contracted lengths 3 and 4 differ: shapes 2 3 and 4 2
      (1 2, 1) ct:c_ontract (2 3 r_eshape 1, 2 3 r_eshape 1)
error[length-mismatch]: c_ontract pairs axes, one of a with one of b: got 2 and 1
```

Einsum's errors. The macro's stop the compiler, at the spec, before
anything runs:

```
      "ij,jk" ct:e_insum< c"(a, a)"
error[bad-einsum]: a spec gives its output after ->, like ij,jk->ik: got ij,jk
      "ij,jk->il" ct:e_insum< c"(a, a)"
error[bad-einsum]: output letter l is in no term of ij,jk->il
      "i J->i" ct:e_insum< c"a"
error[bad-einsum]: only lowercase letters name axes, and a comma parts two terms: got " " in i J->i
      u:n_ever := { t -> "ij,jk->ik,i" ct:e_insum< c"(t, t)" }
error[bad-einsum]: only lowercase letters name the output's axes: got "," in ij,jk->ik,i
```

The functions' are found when the call runs:

```
      "ij,jk" ct:e_insum2 (2 2 r_eshape 1, 2 2 r_eshape 1)
error[bad-einsum]: a spec gives its output after ->, like ij,jk->ik: got ij,jk
      "ij,jk->ik" ct:e_insum2 (2 3 r_eshape 1, 4 2 r_eshape 1)
error[shape-mismatch]: letter j has lengths 3 and 4: shapes 2 3 and 4 2
      "ij->ji" ct:e_insum1 1 2 3
error[rank]: term ij has 2 letters for a tensor of shape 3
      "ij->ji" ct:e_insum2 (2 2 r_eshape 1, 2 2 r_eshape 1)
error[bad-einsum]: e_insum2 takes a spec with two terms, like ij,jk->ik: got ij->ji
```

## Demos

- [`demos/operations.xtl`](../demos/operations.xtl): the table above,
  each row computed, and contraction giving the matrix and dot products.
- [`demos/einsum.xtl`](../demos/einsum.xtl): matrix and dot products,
  outer product, trace, diagonal, transpose and column sums, each one
  spec checked when the program is compiled; and a spec computed at run
  time, given to the function.

## Provenance

Written for X_eTaL-tensors from the documented behavior of NumPy
(`multiply`, `dot`, `outer`, `matmul`, `sum`/`max`/`min`/`mean` with a
tuple of axes, `tensordot`) and PyTorch (`mul`, `dot`, `outer`, `mm`,
`bmm`, `tensordot`), and the research behind this repository
(`docs/research.txt`, section 8, demo 3: tensor operations and
contractions, and its suggestion of Einstein notation); einsum after
NumPy's and PyTorch's `einsum` with an explicit output. Why einsum has
a macro: docs/plan.md T13 (a spec is checked when the program is
compiled, X_eTaL-libraries' macro rule 2). `m_atmul` is X_eTaL's inner product `'+ '* i_nner`;
`c_ontract` is one matrix product after a permute and a reshape, as
`tensordot` is usually computed.
