# Shape rules

Every export of every tensor library has a shape rule: what shapes its
operands have and what shape it gives, written as data in the library's
directory, `libs/<Name>/shapes.txt`, and shown on its page under
"Shapes". The library itself checks shapes as a program runs; the rule
says the same thing where a tool can read it without running anything.

```text
m_atmul : [n, k] [k, m] -> [n, m]
```

`a ct:m_atmul b` takes two matrices, the second axis of `a` as long as
the first of `b` (both are `k`), and gives an `n` by `m` matrix. Shapes 2
3 and 3 4 give 2 4; shapes 2 3 and 5 4 are refused, since `k` cannot be
both 3 and 5.

## An entry

```text
NAME : OPERANDS -> RESULT where CONDITION, CONDITION
     | OPERANDS -> RESULT
```

- The name is the export's, without `l:`. The operands are in the order
  a call writes them, left to right.
- `where` adds conditions, each of which must hold.
- `|` begins another form, for an export that takes operands of
  different ranks (`c_onv`). A call fits one form; when it fits none, it
  is refused.
- An entry begins at the left margin and its further lines are indented.
  A line beginning with `#` is a comment.

## Operands

| Written | The operand is |
| ------- | -------------- |
| `[n, k]` | an array with two axes, of lengths `n` and `k` |
| `[]` | a scalar |
| `[*s]` | an array of any shape, which is called `s` |
| `[*s, n]` | an array with one axis or more: the last is `n`, the others `s` |
| `[3, _]` | a matrix of 3 rows and any number of columns |
| `<a, n>` | two numbers, whose values are `a` and `n` |
| `<*s>` | a number or a vector, whose values are `s`: a shape, or axes |
| `[*z] = <*v>` | an array of shape `z` whose values are `v` |
| `(P, Q)` | a tuple of those parts |
| `o` | anything, which the result may give back as it is |
| `_` | anything |

A name is one length (or number) wherever it stands in a form, and a name
after `*` is one run of them: `[*t, n, k] [*t, k, m]` are two batches of
matrices with the same batch axes `t`. A shape has one run at most.

## Results

A result is written the same way, each length computed from the
operands' names:

- `n`, `3`, `_` (a length the shapes do not settle), and `+`, `-`, `*`
  and `/` (rounded down), with parentheses.
- `*E` puts the items of a list in place: `[*a, *b]` is a shape of all of
  `a` and then all of `b`.
- `[rank(s)] = <*s>` also says the result's values, where they are a
  shape or an axis that a later call may use.

An operation on a run is done for each of its items: `<*s * 2>` is each
length of `s`, doubled.

| Function | What it gives |
| -------- | ------------- |
| `prod(s)` | the product: how many elements a shape has (1 for none) |
| `rank(s)`, `count(v)` | how many items the list has |
| `tally(s)` | the first length, 1 for a scalar |
| `at(a, s)` | the length of axis `a` |
| `pick(x, s)` | the lengths of the axes `x`, in that order |
| `drop(x, s)` | `s` without the axes `x`, each given once |
| `insert(a, s)` | `s` with a new axis of length 1 at `a` |
| `set(a, n, s)` | `s` with axis `a` made `n` long |
| `repeat(a, n, s)` | `s` with axis `a` made `n` times as long |
| `move(a, b, s)` | `s` with axis `a` moved to position `b` |
| `permute(p, s)` | `s` in the order `p`, which lists each axis once |
| `reverse(s)` | `s` from last to first |
| `squeeze(s)` | `s` without its axes of length 1 |
| `axes(s)` | the numbers of its axes, from 1 |
| `reshape(z, s)` | `z`, a -1 in it replaced, when it has as many places as `s` |
| `expand(z, s)` | `z`, when a tensor of shape `s` broadcasts to it |
| `broadcast(a, b)` | the shape both broadcast to |
| `extend(a, b)` | the shape of an item-by-item operation: one is a scalar, or they are the same |
| `strides(s)` | its row-major strides, in elements |
| `einsum(spec, a, b)` | the output's shape of an einsum spec (one tensor or two) |

A function that cannot give an answer refuses the call: `at(3, s)` when
`s` has two axes, `expand(z, s)` when `s` does not broadcast to `z`.

## Conditions

`=`, `<=` and `>=` between two expressions, item by item for runs (two
runs of different lengths do not compare, and the call is refused); and
three that are true or false: `nonzero(n)`, `contiguous(s, t)` (a view of
shape `s` with strides `t` reads its data in order with no gaps) and
`reaches(s, t, o, n)` (that view, from offset `o`, stays inside `n`
elements).

## What a rule does not know

A tool reading a program knows some shapes and not others. A rule then
says what it still can, and never guesses: a length that is not known
agrees with any other. Given a matrix it knows nothing of and one of
shape 3 4, `m_atmul` gives `[_, 4]`; given a vector, it refuses, since no
first operand would make that work.

Some failures are not failures of shapes. Quantizing with a scale of 0.0
stops the program and the rule does not say so: the scale's value is a
Float, and the rules read only whole numbers. The library's own check
always has the last word.

## How the rules are checked

`crates/shape-rules` reads the notation and applies a rule;
`crates/shape-observer` runs a program on X_eTaL's own machine and
reports each library call with the shapes it was given and gave. Its
tests, in `just web-test` and `just gate`, require that:

- every export has a rule, with the operands and tuples its type has;
- no rule refuses a call that works, or says another shape than it gave,
  in any test or demo program, and every export is called in one;
- the same holds when any one thing about the operands is not known;
- each panic program's call is refused, but for those listed with the
  reason (the scale above);
- of some sixteen thousand calls generated from the rules, right and
  nearly right, each fails just when its rule refuses it.

The generated calls leave out two exports whose operand is a vector of
boxes (Neural's `m_lp` and `p_arameters`), which the tests and demos
call. The functions that go wrong when an axis is empty are listed in the
test, and an entry that is no longer needed fails it.
