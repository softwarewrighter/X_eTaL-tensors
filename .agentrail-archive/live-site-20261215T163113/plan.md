# live-site

Saga 3 of X_eTaL-tensors (docs/plan.md; the user chose it before
Saga 2, 2026-11-29). Goal: the interactive site the research
describes, in Rust, Yew and WASM with minimal JavaScript, on GitHub
Pages beside the static site (T14): every demo editable and run in
the browser, its types and each statement's shapes shown, step by
step; then the research's interactive demos (tensor playground, RGB
images, operations and convolution explorers, network flow,
transformer microscope, LoRA and memory calculators).

Governing decision T15 (docs/plan.md): the language in the browser is
X_eTaL's own engine (xetal-play, the crates of X_eTaL's live demo),
used by path from the pinned clone work/xetal (XETAL_COMMIT; never
edited), with this repository's libraries and the X_eTaL-libraries
ones it uses embedded as a collection. Every interactive control
writes an X_eTaL program, shown, and runs it: the libraries stay the
only definition of what an operation does. A conformance test runs
every demo through the engine and compares it with its baseline.

X_eTaL is used only at XETAL_COMMIT, X_eTaL-libraries only at
LIBRARIES_COMMIT. Missing X_eTaL features or bugs go in
docs/xetal-asks.md.

Every step: TDD, just gate passes, docs updated, .gitignore sane, a
CHANGES.md line, a detailed commit to main (with .agentrail/),
agentrail complete, push, just publish when the site changed, then
report what was pushed, next steps, blockers and questions.
