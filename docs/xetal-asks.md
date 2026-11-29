# Asks for X_eTaL

Features the tensor libraries need that X_eTaL does not have yet, and
bugs they uncovered. This repository does not change X_eTaL: each ask
is filed here (and taken to `../X_eTaL`), the library uses the
workaround noted below or waits, and the workaround is removed when
the ask lands in the known-good commit (`XETAL_COMMIT`, now 8c49bd8).

Each entry: status (open, filed, landed, dropped), kind (feature, bug,
speed or question), which library or libraries need it, why, a minimal
repro or example, and the workaround in use.

| # | Status | Kind | Ask | Libraries | Workaround |
| - | ------ | ---- | --- | --------- | ---------- |
| T1 | open (the same as X_eTaL-libraries X17, filed there; unanswered upstream at 8c49bd8) | question | A comparison's result has an open numeric type (`(Num b, Truthy b)`), so a shape computed with one infers a result type the caller must fix: `p + (p = 1) * q - p` (the broadcast length) made `tn:b_roadcastShape` `(Num a, Truthy a) => a -> a -> a` | Tensor | the same length by `m_ax` and `m_in` only, `(p m_ax q) * 1 m_in p m_in q`: `Num a => a -> a -> a` |

## Checked and not needed

What the research (docs/research.txt) expected might be missing, and
what X_eTaL 8c49bd8 already does:

- A typed empty shape: `0 t_ake 1` (or `0 r_eshape 0`) is an empty
  Int vector, and `(0 t_ake 1) r_eshape 7.0` is the scalar 7.0.
- A scalar as a rank-0 tensor: `s_hape 7` is empty, its product 1.
- Tuples of arrays of different element types: `(2 3, 1.0 2.0 3.0)`,
  destructured by `(s, d) := ...` and in lambda parameters.
- Permuting axes by a runtime value: `t_ranspose` takes its
  permutation as an ordinary Int vector.
