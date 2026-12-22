# Asks for X_eTaL

Features the tensor libraries need that X_eTaL does not have yet, and
bugs they uncovered. This repository does not change X_eTaL: each ask
is filed here (and taken to `../X_eTaL`), the library uses the
workaround noted below or waits, and the workaround is removed when
the ask lands in the known-good commit (`XETAL_COMMIT`, now d02110b).

Each entry: status (open, filed, landed, dropped), kind (feature, bug,
speed or question), which library or libraries need it, why, a minimal
repro or example, and the workaround in use.

| # | Status | Kind | Ask | Libraries | Workaround |
| - | ------ | ---- | --- | --------- | ---------- |
| T1 | dropped: declined upstream (2026-12-11, X_eTaL step 274's note: the `m_ax`/`m_in` form stays; X_eTaL-libraries X17; upstream step 197 (T10, D204) answered part of it, a comparison's number in a function's result is Int, but at 0249529 and again at bcdd353 `{ p q -> (p = 1) * q }` is still `(Num a, Num b, Truthy b) => a -> b -> b`) | question | A comparison's result has an open numeric type (`(Num b, Truthy b)`), so a shape computed with one infers a result type the caller must fix: `p + (p = 1) * q - p` (the broadcast length) made `tn:b_roadcastShape` `(Num a, Truthy a) => a -> a -> a` | Tensor | the same length by `m_ax` and `m_in` only, `(p m_ax q) * 1 m_in p m_in q`: `Num a => a -> a -> a` |
| T2 | landed at 63421ce (X_eTaL step 274; decided as B30, step 219; not built at 0249529 nor at bcdd353) | feature | `r_ankOf t`, the number of axes (`t_ally s_hape t`): X_eTaL's `r_ank` became the rank form (`k 'f r_ank x`, step 148), so Tensor's export of that name would shadow a built-in | Tensor, Contract, Conv, Neural, Quantize | none now: the built-in `r_ankOf : Any a => a -> Int`; Tensor's `tn:r_ankOf` (`t_ally s_hape t`) is gone and every library calls the built-in |
| T3 | landed at d02110b (X_eTaL step 275, D246; new at 0249529: the Never type, step 199, T11, D205; not at 8c49bd8, where `[]S_IGNAL` was `Any a => ... -> a`; still so at bcdd353 and 63421ce) | bug | A guard whose value is a tuple, with an error (`[]S_IGNAL`, `p_anic<`) on another branch, types every part of the tuple `Never`: `u:g_ := { a b -> 1 = 1 ? (a, b); "x" []S_IGNAL "y" }` is `Never -> Never -> (Never, Never)` (expected `a -> b -> (a, b)`); the program still runs. An array result is fine (`{ a -> 1 = 1 ? a; ... }` is `a -> a`) | Layout (every function returning a view) | none now: the guards raise with `[]S_IGNAL` themselves, the exports' pinned types unchanged; the helper `h:r_aise` is gone, and an error points at the guard that raised it |
| T4 | landed at 63421ce (X_eTaL step 274; found at bcdd353) | feature | A rounding built-in: at bcdd353 `r_ound 2.5` was `error[unknown-builtin]`; `f_loor` and `c_eiling` existed. Quantization rounds to the nearest integer, and ML libraries round a half to the even integer (PyTorch `round`, NumPy `rint`), which does not drift upward on average. A built-in would say which halves rule it follows | Quantize | none now: the built-in `r_ound` rounds a half to the even integer (`r_ound 2.5 3.5 -2.5` is `2 4 -2`); Quantize's `qz:r_oundEven` (from `f_loor`, `m_od` and `m_ax`/`m_in`, T1) is gone |
| T5 | landed at d02110b (X_eTaL step 276, D247; found at bcdd353) | feature | The live demo's notebook (`xetal-play`'s `notebook_to`, `Interactive::notebook`) hands each statement's source and output but not the top-level bindings it made: a hook (or a list after the run) giving each binding's name, type and value, or at least its shape, would let a notebook show them without running anything extra. `x := 2 3 r_eshape r_ange 6` binds x : Int of shape 2 3 and nothing reports it but the program's own text | the site (crates/tensors-play) | none now: the notebook reads each binding's shape from the run's `Run::bindings`; nothing is appended to the program, and it runs once |
| T6 | open (found at d02110b) | question | `r_ank` over no cells gives a result without the cells' axes: `s_hape 1 'r_ev r_ank 0 2 r_eshape 1` is `0`, not `0 2`, though `r_ev` keeps a row's length; with no cell to apply the function to, its result's shape is not known, and nothing says so. So a function written with `r_ank` silently gives an empty batch of another rank. APL and BQN apply the function to a cell of fill elements to learn the shape; an error, or a note in the reference, would also do | Neural (`s_oftmax`, `l_ogSoftmax`), Conv (`p_ad`, `f_lip` and what uses them) | these exports test for a tensor with no elements first and give the result its shape themselves (Saga 2 step 3, empty-axes) |
| T7 | open (found at d02110b) | feature | X_eTaL's shape lint (`xetal-shape`, in `xetal lint`) carries shapes through Core from literals, `r_eshape` and `r_equireShape`, by the catalog's rules for built-ins; its only API is `shapes(&Program) -> Vec<Diagnostic>`, and its facts and rules are private. A library cannot give it rules for its own exports, so `(2 3 r_eshape 1) ct:m_atmul 4 5 r_eshape 1` is not found before the run, and a tool for library calls must infer again the shapes the lint already knows. Asked: (a) a way to give the lint a library's rules (a `shapes_with(program, rules)` taking rules for `Global` names, or a `## shape:` line on an export read by X_eTaL itself, as this repository's `libs/<Name>/shapes.txt` writes them), and (b) its facts exposed, each node's known shape and items (`facts(&Program) -> HashMap<NodeId, Fact>`) | Saga 2's analyzer (crates/shape-analyzer), all libraries | the analyzer (Saga 2 steps 5 to 7) infers the shapes it needs itself and reports only library calls, leaving built-ins to `xetal lint`, so nothing is reported twice; it reads each built-in's rule name from the catalog (`xetal_catalog::find`) and applies it with its own code, since the lint's is private |
| T8 | open (found at d02110b) | feature | The catalog's shape rules (`shape` in builtins.toml) leave out built-ins whose result's shape follows from their operands: `r_ange` and `o_ffsets` (`n` gives a vector of `n`), `t_able` (`a 'f t_able b` gives `a`'s shape then `b`'s), `t_ranspose` and `o_\` (the shape reversed), `e_ach` (the operand's shape, when the function gives a single value). And `e_nclose` (a box: a scalar, whose contents' shape a rule could carry). The shape lint, and a tool reusing its rules, knows nothing after one: in `rows := r_ange 10`, `rows`'s shape 10 is not known before the run. Asked: rules for these (new rule kinds where none fits) | Saga 2's analyzer, every demo using them (Conv's edge-detect) | the analyzer leaves their results unknown rather than writing rules for built-ins itself; with every library's rules applied (Saga 2 step 6), 19 of the demos' 97 bound shapes are unknown before the run, most of them after one of these; and 6 of the 60 panic programs are not reported before the run (`just shapes`), since their data comes from `r_ange` or `e_nclose` |

## Checked and not needed

What the research (docs/research.txt) expected might be missing, and
what X_eTaL already does (checked at 8c49bd8, again at 0249529 and at
bcdd353):

- A typed empty shape: `0 t_ake 1` (or `0 r_eshape 0`) is an empty
  Int vector, and `(0 t_ake 1) r_eshape 7.0` is the scalar 7.0.
- A scalar as a rank-0 tensor: `s_hape 7` is empty, its product 1.
- Tuples of arrays of different element types: `(2 3, 1.0 2.0 3.0)`,
  destructured by `(s, d) := ...` and in lambda parameters.
- Permuting axes by a runtime value: `t_ranspose` takes its
  permutation as an ordinary Int vector.
- Working along the last axis of any rank: the rank form `1 'f r_ank t`
  (Neural's softmax and argmax, Conv's padding).
- A list of differently shaped layers: a vector of boxed tuples,
  `(e_nclose (w1, b1)) c_at e_nclose (w2, b2)`, opened by `d_isclose`;
  and recursion over it by a function calling itself (Neural's m_lp).
- Gathering many windows at once: `s_elect` with an index array of any
  rank gives a result of that shape (Conv's index tensor).
