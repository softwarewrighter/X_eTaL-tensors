# Changes

Every commit, newest first, grouped by day in Pacific time, as committed.

Categories: `feat` new capability, `fix` a bug or wrong behavior,
`refactor` structure without behavior change, `test` tests only,
`build` build and tooling, `lib` a library or a change to one, `demo`
an educational demo, `docs` documentation, `plan` saga planning and
reordering, `release` milestone release, `chore` agentrail bookkeeping
(step complete, saga archive), `vendor` a move of a pinned commit
(XETAL_COMMIT, LIBRARIES_COMMIT).

Each entry begins with its commit's time (HH:MM, Pacific), as in
X_eTaL; `scripts/check-changes.py` (in the gate) checks the form.

## Versions

Each version is an annotated tag (`git tag -l --format='%(contents)'
TAG` gives its notes).

| Version | Commit | Date | Built against X_eTaL | What |
| ------- | ------ | ---- | -------------------- | ---- |
| (untagged) | main | since 2026-11-28 | bcdd353 (8c49bd8, then 0249529, until 2026-11-29) | everything below |

## 2026-11-29

- 12:11 `docs` README: a section on the two meanings of "tensor" -- a mathematician's (a multilinear object defined by how it transforms under a change of basis: covariant and contravariant indices, a metric) and a machine learning engineer's (a rectangular array: shape, element type, data, strides) -- and that this repository is about the second, keeping only the index bookkeeping of contraction and Einstein notation.
- 10:41 `chore` agentrail: step 11 (xetal-bump-bcdd353) added and closed against e912034 and 5582624; the cursor stays on step 7.
- 10:40 `docs` docs/xetal-asks.md rechecked at bcdd353: T1 (a comparison in arithmetic still types `(Num b, Truthy b)`), T2 (`r_ankOf` still not a built-in) and T3 (a tuple guard with an error branch still types `Never`) stay open; the checked-and-not-needed list still holds.
- 10:40 `vendor` X_eTaL pin moved from 0249529 to bcdd353 (X_eTaL main 2026-11-29: adds the built-ins w_ithout and e_nlist, pads empty text with spaces under t_ake and r_eshape, a help line on error[empty]). Every baseline re-run unchanged (Contract 32, Layout 12, Tensor 22, types included); check-examples and the whole gate pass. Versions table and plan T9 updated.
- 10:00 `chore` agentrail: step 6 (einsum) complete.
- 10:00 `lib` einsum (Saga 1 step 6, einsum), decided as docs/plan.md T13 (the user: prefer a macro if it finds bad code earlier): Contract.xtlm's `e_insum<` checks a spec when the program is compiled -- a malformed one stops the compiler with error[bad-einsum] underlining the spec, even in a function never called -- and becomes `ct:e_insum1` or `ct:e_insum2` as the spec's terms ask (no function could choose); those functions (one general evaluator over every letter's index grid; a repeated letter reads a diagonal) check shapes when they run and serve specs computed at run time; `ct:s_pecProblem` is the one checker both use. Tests first: 17 specs, each against the function it equals (matmul, dot, outer, hadamard, batched matmul, tensordot, trace, diagonal, transpose, sums, permute), the macro through its expansion baselines, four compile-time and four run-time errors (the baselines show the macro's program never starts and the function's does). demos/einsum.xtl; the page's einsum section.
- 09:54 `chore` agentrail: step 5 (contract) complete.
- 09:54 `lib` Contract (Saga 1 step 5, contract): libs/Contract, alias ct:, imports Tensor; tests first (29 checks, the research's operations table row by row, each against hand-written values or the native operation): h_adamard, d_ot (rank 0), o_uter, m_atmul ("contracted lengths 3 and 5 differ: shapes 2 3 and 5 4"), b_atchMatmul (equal leading batch axes, by explicit broadcasting and a sum), s_umAxes, m_axAxes, m_inAxes, m_eanAxes (any axes, any order), c_ontract (NumPy tensordot, one matmul after a permute and a reshape); ten panic programs; demos/operations.xtl computes the research's table (with Format); the page with the Einstein-notation view. The tests found m_eanAxes typed Int -> Int -> Float (/ wants one type on both sides; now f_loat both). At this pin Int and Float do not mix in arithmetic (noted on the page).
- 09:50 `chore` agentrail: step 4 (layout) complete.
- 09:50 `lib` Layout (Saga 1 step 4, layout): libs/Layout, alias ly:, the research's approaches B and C as tuples, tests first (39 checks against the native operation each view stands for): f_lat, u_nflat, s_trides, v_iew, a_ddresses, m_aterialize, o_ffsetOf (indexes from 1, offsets from 0), t_ransposeView, p_ermuteView, s_liceView, b_roadcastView (stride 0, PyTorch expand), c_ontiguous?, r_eshapeView (refuses a non-contiguous view, as PyTorch view), b_ytes (bits per element: a value, not a type); seven panic programs; demos memory-explorer (a 2 by 3 matrix's addresses, the transpose that moves no data) and memory-calculator (the research's table: 64.00 MiB at FP16, 1.04% of 6 GiB), with X_eTaL-libraries' Format (now used, with Lists). Ask T3 filed, a bug new at this pin: a guard's error makes every part of a tuple result Never; worked around by raising through a helper typed as returning the view. Ask L1 filed with X_eTaL-libraries: Check's ch:i_s refuses tuples; tuples compared by m_atch under ch:t_rue.
- 09:44 `vendor` XETAL_COMMIT 8c49bd8 to 0249529 (X_eTaL main 2026-11-29, 93 commits; the user: pick up the latest fixes): the rank form, mix, amend, n-wise reduction, without and enlist, a_ssert< that stops and c_heck<, the Never type, the debugger. Every library baseline unchanged but one collision: X_eTaL's new built-in `r_ank` (the rank form) is the name of Tensor's rank export, renamed `tn:r_ankOf` after X_eTaL's decided built-in (B30, not yet built; ask T2: the export goes when it lands); the rebased baselines differ only by the name and two error columns (reviewed). scripts/libs.py check (in the gate) now fails an export named like a built-in, so the next pin move finds such a collision itself. Ask T1 rechecked: still open at 0249529. X_eTaL-libraries' Check runs unchanged. docs/plan.md T1 and T9, the Versions table and docs/xetal-asks.md updated.

## 2026-11-28

- 18:01 `chore` agentrail: step 3 (tensor-shape) complete.
- 18:01 `lib` Tensor shapes and explicit broadcasting (Saga 1 step 3, tensor-shape), tests first (40 checks in tests/shape.xtl, against hand-written values or the native operation each equals): r_eshapeTo (one -1 inferred; never repeats or drops an element), f_latten, s_queeze, i_nsertAxis, r_emoveAxis, p_ermute (PyTorch's order; the built-in t_ranspose takes the inverse, documented), m_oveAxis, b_roadcastShape, b_roadcastTo (NumPy's rules, by index arithmetic for every rank: e_ncode of each target index, offsets by strides with 0 on a repeated axis), e_xpandAs, r_epeatAxis; runtime axes by t_ranspose (plan T5); an axis given as a vector is an axis error of our own, not X_eTaL's not-a-scalar. The tests caught two right-to-left parsing bugs (s_queeze and r_emoveAxis reshaped before replicating; s_queeze typed Int -> Int). Eleven new panic programs; demos/reshape-and-broadcast.xtl (HWC to CHW, a bias row broadcast by name); the page's Shapes and Broadcasting sections with every example in tests/examples.xtl. Ask T1 filed (an open comparison type, X_eTaL-libraries X17): b_roadcastShape computes with m_ax and m_in instead.
- 17:54 `chore` agentrail: step 2 (tensor-core) complete.
- 17:53 `lib` Tensor (Saga 1 step 2, tensor-core): libs/Tensor, alias tn:, tests first with Check (X_eTaL-libraries): r_ank, s_ize, s_calar?, a_xes, d_escribe, s_ameShape?, r_equireSame, f_ill, z_eros, z_erosF, o_nes, o_nesF, a_range, f_romData; scalars, one-element tensors and empty axes tested explicitly; one length alone is a one-axis shape, as r_eshape takes it; every error names its shapes (`[]S_IGNAL` with xetal's own codes: shape-mismatch, length-mismatch, rank, domain), five panic programs; demos/scalar-to-tensor.xtl (the research's table); the reference page, with every example in tests/examples.xtl; scripts/check-examples.py (copied from X_eTaL-libraries) in the gate: a page cannot show a result its baselines do not hold. README catalog links the page.
- 17:50 `chore` agentrail: step 1 (scaffold) complete.
- 17:50 `build` the scaffold (Saga 1 step 1), after X_eTaL-libraries: XETAL_COMMIT (8c49bd8) and LIBRARIES_COMMIT (c7e812e); scripts/xetal.sh (clone, build, link bin/xetal; refuses an edited clone; no rebuild when the binary already names the pin), scripts/libraries.sh (X_eTaL-libraries into work/libraries; Check, with Strings and Parsing, which Check imports), scripts/xt (both sets of libraries on XETAL_PATH, relative), test-libs.sh, run-lib.sh, new-lib.sh with templates/Library, libs.py, selftest-libs.sh, check-xetal.sh (copied from X_eTaL-libraries), check-spelling.py (skips the archival research text), check-changes.py (this repository's categories), gate.sh; the justfile; docs/xetal-asks.md (with what the research feared missing and 8c49bd8 already has) and docs/xetal-libraries-asks.md; README: Start here, layout, documentation. The gate passes with no library yet.
- 17:46 `plan` setup: CLAUDE.md (AGENTS.md a symlink) with the agentrail briefing and this repository's policy, COPYRIGHT and LICENSE (MIT, as X_eTaL), the copyright and license in the README, .gitignore, docs/research.txt (text of docs/research.pdf), docs/plan.md (decisions T1-T12, checked against X_eTaL 8c49bd8: a scalar is a rank-0 array, `0 t_ake 1` is a typed empty shape; the library catalog; the saga roadmap), the reference saga's ten steps.
- 17:32 `chore` the empty repository.
