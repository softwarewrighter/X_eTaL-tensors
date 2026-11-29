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

- 17:46 `plan` setup: CLAUDE.md (AGENTS.md a symlink) with the agentrail briefing and this repository's policy, COPYRIGHT and LICENSE (MIT, as X_eTaL), the copyright and license in the README, .gitignore, docs/research.txt (text of docs/research.pdf), docs/plan.md (decisions T1-T12, checked against X_eTaL 8c49bd8: a scalar is a rank-0 array, `0 t_ake 1` is a typed empty shape; the library catalog; the saga roadmap), the reference saga's ten steps.
- 17:32 `chore` the empty repository.
