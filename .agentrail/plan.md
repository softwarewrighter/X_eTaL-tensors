# shape-analysis

Saga 2 of X_eTaL-tensors (docs/plan.md; the user confirmed its steps
2026-12-15). Goal: a shape error in a tensor library's call reported
at the call before the program runs, and a tensor inspector, on the
command line and in the live site.

Governing decision T4 (docs/plan.md): shapes are runtime values, and
static shape analysis is external tooling, never a type-system change.
X_eTaL's own shape lint (`xetal lint`, its crate xetal-shape) already
proves mismatches for built-ins, by the shape rules in its catalog,
but knows nothing of a function call's result. This saga covers the
library calls: each export's shape rule is data in this repository,
the analyzer is a crate here over X_eTaL's parsed program (Core), the
catalog's rules are reused and not copied, and what `xetal lint`
already reports is not reported twice. It speaks only where it proves
a failure; where data decides, it says nothing and the library's
run-time check stays the backstop.

X_eTaL is used only at XETAL_COMMIT, X_eTaL-libraries only at
LIBRARIES_COMMIT. Missing X_eTaL features or bugs go in
docs/xetal-asks.md.

Every step: TDD, just gate and just warnings pass, docs updated,
.gitignore sane, a CHANGES.md line, a detailed commit to main (with
.agentrail/), agentrail complete, push, just publish when the site
changed, then report what was pushed, next steps, blockers and
questions.
