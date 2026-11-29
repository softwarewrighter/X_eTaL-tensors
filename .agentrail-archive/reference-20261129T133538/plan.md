# reference

Saga 1 of X_eTaL-tensors (docs/plan.md). Goal: X_eTaL-only reference
tensor libraries -- Tensor, Layout, Contract, Neural, Conv, Quantize --
built from X_eTaL's scalars, arrays and tuples with no new language
type, each with reg-rs tests, pinned export types, a reference page
and demos; then the numbered educational demos and a retro.

Governing decisions: docs/plan.md T1-T12. Source discussion
(archival): docs/research.txt.

X_eTaL is used only at XETAL_COMMIT, X_eTaL-libraries only at
LIBRARIES_COMMIT (clones in work/, never edited). Missing X_eTaL
features or bugs go in docs/xetal-asks.md; X_eTaL-libraries needs in
docs/xetal-libraries-asks.md.

Every step: TDD, tests pass (just gate), docs updated, .gitignore
sane, a CHANGES.md line, a detailed commit to main (with .agentrail/),
agentrail complete, push, then report what was pushed, next steps,
blockers and questions.
