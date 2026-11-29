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
| (untagged) | main | since 2026-11-28 | 8c49bd8 | everything below |

## 2026-11-28

- 17:53 `lib` Tensor (Saga 1 step 2, tensor-core): libs/Tensor, alias tn:, tests first with Check (X_eTaL-libraries): r_ank, s_ize, s_calar?, a_xes, d_escribe, s_ameShape?, r_equireSame, f_ill, z_eros, z_erosF, o_nes, o_nesF, a_range, f_romData; scalars, one-element tensors and empty axes tested explicitly; one length alone is a one-axis shape, as r_eshape takes it; every error names its shapes (`[]S_IGNAL` with xetal's own codes: shape-mismatch, length-mismatch, rank, domain), five panic programs; demos/scalar-to-tensor.xtl (the research's table); the reference page, with every example in tests/examples.xtl; scripts/check-examples.py (copied from X_eTaL-libraries) in the gate: a page cannot show a result its baselines do not hold. README catalog links the page.
- 17:50 `chore` agentrail: step 1 (scaffold) complete.
- 17:50 `build` the scaffold (Saga 1 step 1), after X_eTaL-libraries: XETAL_COMMIT (8c49bd8) and LIBRARIES_COMMIT (c7e812e); scripts/xetal.sh (clone, build, link bin/xetal; refuses an edited clone; no rebuild when the binary already names the pin), scripts/libraries.sh (X_eTaL-libraries into work/libraries; Check, with Strings and Parsing, which Check imports), scripts/xt (both sets of libraries on XETAL_PATH, relative), test-libs.sh, run-lib.sh, new-lib.sh with templates/Library, libs.py, selftest-libs.sh, check-xetal.sh (copied from X_eTaL-libraries), check-spelling.py (skips the archival research text), check-changes.py (this repository's categories), gate.sh; the justfile; docs/xetal-asks.md (with what the research feared missing and 8c49bd8 already has) and docs/xetal-libraries-asks.md; README: Start here, layout, documentation. The gate passes with no library yet.
- 17:46 `plan` setup: CLAUDE.md (AGENTS.md a symlink) with the agentrail briefing and this repository's policy, COPYRIGHT and LICENSE (MIT, as X_eTaL), the copyright and license in the README, .gitignore, docs/research.txt (text of docs/research.pdf), docs/plan.md (decisions T1-T12, checked against X_eTaL 8c49bd8: a scalar is a rank-0 array, `0 t_ake 1` is a typed empty shape; the library catalog; the saga roadmap), the reference saga's ten steps.
- 17:32 `chore` the empty repository.
