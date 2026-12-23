# X_eTaL-tensors -- Implementation Plan

Tensors for X_eTaL (the eXperimental Extensible Typed Array Language,
`../X_eTaL`), built from the three kinds of value the language already
has -- scalars, arrays and tuples -- with no new language type:
reference tensor libraries written in X_eTaL, educational demos, and
later the tooling (shape analysis, an inspector, a live site) and the
Rust-backed and GPU execution that sit beside them.

Development is driven by agentrail sagas (one active saga in
`.agentrail/`, finished sagas archived to `.agentrail-archive/`). Each
saga delivers one demonstrable milestone. Every step is TDD (Red /
Green / Refactor) and ends with the checks in CLAUDE.md, a CHANGES.md
line, a commit to `main` and a push before `agentrail complete`.

Source: `docs/research.pdf` (text in `docs/research.txt`), an archival
design conversation. It is NOT normative: the decisions below govern
where it disagrees. The research names functions and syntax it had not
checked against the compiler; T1-T3 record what was checked.

## Decisions

- **T1 No tensor type.** A tensor is an X_eTaL array: X_eTaL arrays
  are already rectangular and of any rank, so the research's
  "Approach A" holds with nothing added. A number is a rank-0 tensor
  as it stands. Checked at XETAL_COMMIT 8c49bd8, and again at 0249529:

  | Expression | Result | Meaning |
  | ---------- | ------ | ------- |
  | `s_hape 7` | (empty) | a scalar's shape is the empty vector |
  | `t_ally s_hape 7` | `0` | rank 0 |
  | `'* r_/ s_hape 7` | `1` | one element: the product of no lengths is 1 |
  | `(0 t_ake 1) r_eshape 7.0` | `7.0` | the empty shape makes a scalar back |
  | `s_hape 0 3 r_eshape 0` | `0 3` | an empty matrix keeps its shape |

  The research's open question of a typed empty shape is answered:
  `0 t_ake 1` (or `0 r_eshape 0`) is an empty Int vector, typed by
  the 1 it was taken from.
- **T2 Types.** Element types are those X_eTaL has, Int and Float;
  arrays carry no rank or length in their type (`Num a => a -> a`),
  so one function serves every rank. No function changes an element
  type silently: a Float result is a Float for every input (via
  `f_loat`, `/`), and a conversion to Int is a named operation
  (quantization, `f_loor`). Where the type checker would leave a
  result open (`Num a`), the library says which in its doc comment.
- **T3 Scalar extension, never implicit broadcasting.** X_eTaL's
  arithmetic extends a single value over an array; two arrays of
  different shapes are an error, as the language already decides.
  Broadcasting is explicit: `b_roadcastTo`, `i_nsertAxis`,
  `r_epeatAxis` and friends say what is repeated.
- **T4 Shapes are runtime values.** A dynamically sized tensor is not
  a dynamically typed one. Every library function validates its
  shapes and stops with an error naming them (`p_anic<`, the message
  in the research's form: "contracted lengths 3 and 5 differ"). A
  function whose result shape is known may state it with
  `r_equireShape`, which `xetal lint` reads as a fact. Static shape
  analysis is external tooling first (Saga 2), never a type-system
  change.
- **T5 Runtime axes.** X_eTaL's axis subscripts (`'+ r_/_2`) are
  literal digits. A library function taking an axis as a value moves
  that axis to the front with `t_ranspose` (whose permutation is a
  runtime value), works along axis 1 and moves it back. Axes count
  from 1, as X_eTaL's subscripts do.
- **T6 Three representations, one meaning.** The native array is the
  tensor (T1). Two more representations exist to teach memory layout
  and are converted to and from arrays by the Layout library: the
  flat `(shape, data)` tuple (the research's Approach B) and the
  strided `(shape, strides, offset, data)` tuple (Approach C), where
  a transpose or a slice is a new view of the same data. Every
  Layout operation is checked against the native array operation
  it models (`ly:m_aterialize (ly:t_ransposeView v)` matches `o_\ a`).
- **T7 This repository's role.** X_eTaL-tensors holds the tensor
  libraries while they are designed (`libs/`), the educational demos,
  and later the shape analyzer, inspector, live site and benchmarks.
  A library that settles is offered to X_eTaL-libraries (an entry in
  `docs/xetal-libraries-asks.md`), never copied there from here.
- **T8 Library layout and conventions** are X_eTaL-libraries' (its
  plan A6 and A7): each library is `libs/<Name>/` with `src/<Name>.xtl`,
  `tests/` (reg-rs baselines, `types.rgt` pinning the exports' types,
  `demo-D.rgt` per demo), `docs/README.md` (the reference page),
  `demos/` and a short `README.md`; exports `l:`, helpers `h:`, doc
  comments on everything; no export shadows a built-in. Functions are
  written from documented behavior (NumPy, PyTorch, APL, the research)
  and cited, never copied.
- **T9 Pinned dependencies.** X_eTaL is used only at `XETAL_COMMIT`
  (d02110b, X_eTaL main of 2026-12-14, moved from 8c49bd8 to 0249529
  for the latest fixes, on to bcdd353 for w_ithout, e_nlist and the
  empty-text fill, and on to 63421ce for the built-ins r_ankOf and
  r_ound, asks T2 and T4,
  and on to d02110b for asks T3 and T5; X_eTaL-libraries' Check runs unchanged on
  it) and
  X_eTaL-libraries
  only at `LIBRARIES_COMMIT` (c7e812e): `just xetal` and
  `just libraries` clone them into `work/` (gitignored); never edit a
  clone. The libraries used from there are listed in
  `scripts/libraries.sh` (Check, for tests, with Strings and Parsing,
  which it imports; Format, for numbers in demos, with Lists) and are
  on `XETAL_PATH`
  with ours. Move a pin at a saga start or when an ask lands, in its
  own commit.
- **T10 Asks.** A missing X_eTaL feature or an X_eTaL bug goes in
  `docs/xetal-asks.md`; a fix or feature needed in X_eTaL-libraries
  goes in `docs/xetal-libraries-asks.md` (status, kind, libraries,
  why, minimal repro, workaround). Neither repository is changed from
  here, and a workaround is named on the library's page.
- **T11 Monomorphic where X_eTaL needs it.** X_eTaL has no
  user-visible generics or dispatch; one function covers Int and
  Float through `Num a`. Where a precision matters (the memory
  calculator's FP32, FP16, INT8, INT4), it is a value (a byte count),
  not a type.
- **T12 Process.** Work is committed directly to `main` and pushed
  (the user's choice). `CHANGES.md` gets a line per commit. Docs are
  ASCII-only markdown; American spellings only. User-facing docs say
  what and how; saga and step talk lives only in this file.
- **T13 Einsum: a macro that checks the spec, over functions that
  compute it** (the user, 2026-11-29: "if a macro has benefits, such
  as earlier detection of bad code, prefer it").

  *The problem.* An einsum spec (`"ij,jk->ik"`) is a small language
  inside a string: terms of axis letters, a comma between operands, an
  arrow, the output's letters. Two kinds of error are possible. A
  malformed spec (no arrow, a character that is not a letter, three
  terms, an output letter in no term or written twice) is visible in
  the text alone. A shape error (a letter whose lengths differ between
  operands, a term with more letters than its operand has axes) needs
  the operands' shapes, which X_eTaL knows only when the program runs
  (T2: ranks and lengths are not in types).

  | Choice | For | Against |
  | ------ | --- | ------- |
  | A function, `spec ct:e_insum2 (a, b)` | a spec may be computed; one implementation; no macro machinery | a malformed spec is found only when that line runs -- in a branch the tests miss, or never; the error points into the library, not at the spec |
  | A macro, `spec ct:e_insum< c"a, b"` | a malformed spec stops the compiler at the spec's own file, line and column (X_eTaL now locates a macro's error there), even in code that never runs; the spec's term count picks the one-operand or two-operand function, which a function could not (no dispatch, T11); `xetal expand` shows the plain call each spec becomes | the spec must be written out, not computed; parsing code in a `.xtlm`; shape errors are still found when the program runs |
  | Both | the macro for every spec written out, the functions for computed specs and as the one definition of what a spec means | two names to learn |

  *Decision: both.* `m:e_insum<` (X_eTaL-libraries' macro rule 2:
  check an embedded notation when the program is compiled) validates
  the spec with the same exported checker the functions use
  (`ct:s_pecProblem`), rejects a malformed one with `error[bad-einsum]`
  at the spec, and expands to `ct:e_insum1` or `ct:e_insum2`, which
  check the shapes when they run. The arrow is required (NumPy's
  implicit output is not supported: the output is always said).
  Lowering a spec at compile time to the specific function it equals
  (`ij,jk->ik` to `m_atmul`) is left for later: it would duplicate the
  functions' semantics in the macro, and the general function is the
  reference.
- **T14 A static site now, the interactive site later** (the user,
  2026-11-29: "add the static Pages site in step 10"). `scripts/pages.py`
  (`just pages`) writes `pages/` (gitignored) from tracked files only:
  the README as the index, each library's reference page, and a page
  per demo with the program drawn as X_eTaL shows it (`xetal render
  --html` at the pinned commit) beside the output its baseline
  recorded, so the site shows nothing the tests do not produce. Plain
  HTML and CSS, no JavaScript. The gate builds it into a temporary
  directory and checks that every demo has a page and every link
  resolves. `just publish` force-pushes `pages/` as one orphan commit to
  `gh-pages` from a clean, pushed `main` (X_eTaL's own
  `publish-pages.sh`), which GitHub Pages serves at
  softwarewrighter.github.io/X_eTaL-tensors. No GitHub Actions: the
  site needs the pinned xetal, built locally, as X_eTaL's does. Saga 3
  replaces the demo pages with interactive ones. The site is its own
  cross-reference (the user, 2026-11-29: "How do I find the source for
  d_escribe ... on the live site (not in the repo)"): each library has
  a source page, `lib-NAME-source.html`, every definition an anchor
  (`#d_escribe`, a macro `#e_insum-macro`, a helper `#h-s_hown`), and
  every library name in a program, a session line, inline code or a
  library's own source links to its definition, qualified names by the
  file's `u_se<` aliases. The gate fails on a definition with no
  anchor, an export its reference page does not link, or a `#` link
  that names no anchor.
- **T15 The browser runs X_eTaL's own engine** (Saga 3). The live site
  does not reimplement anything: `crates/tensors-play` depends by path
  on X_eTaL's live-demo engine (`xetal-play`, with `xetal-macro`,
  `xetal-store`, `xetal-grid`) in the pinned clone `work/xetal`, so the
  browser runs the language at `XETAL_COMMIT`, exactly as the tests do
  (seed 1, ASCII pictures); a path, not a git dependency, keeps one pin
  (`XETAL_COMMIT`) and builds from the same clone the gate checks.
  `build.rs` embeds this repository's libraries and the X_eTaL-libraries
  ones used here (from `work/libraries` at `LIBRARIES_COMMIT`), found
  by file name after the standard libraries (X_eTaL's
  `add_collection`), and the demos with their recorded outputs. A
  conformance test runs every demo through the engine and requires its
  baseline's output exactly: the browser shows what the gate checks.
  Every interactive control (Saga 3's explorers) writes an X_eTaL
  program, shown to the user, and runs it, so the libraries stay the
  only definition of what an operation does.

## Library catalog (Saga 1)

| Library | Alias | What | Step |
| ------- | ----- | ---- | ---- |
| Tensor | `tn:` | rank, size, creation, inspection, shape transformations, explicit broadcasting, validation | 2, 3 |
| Layout | `ly:` | flat and strided representations, row-major strides, views (transpose, slice, reshape) without moving data, bytes per precision | 4 |
| Contract | `ct:` | Hadamard, dot, outer, matmul, batched matmul, sums over axes, contraction of axis pairs, einsum for two operands | 5, 6 |
| Neural | `nn:` | relu, sigmoid, GELU (tanh is built in), softmax and log softmax along the last axis, argmax, dense layers with the bias broadcast by name, an MLP forward pass over boxed (weights, bias) layers, parameter counts, MSE and cross-entropy to a rank-0 tensor (classes from 1) | 7 |
| Conv | `cv:` | 2-D convolution as ML libraries define it (cross-correlation; `f_lip` for the textbook form) with stride, padding, channels and batches, the output-size formula, padding, im2col, max and average pooling | 8 |
| Quantize | `qz:` | symmetric (-127..127), affine (unsigned 0..255 with a zero point) and per-channel int8 quantization, dequantization, round-half-to-even, the round-trip error; LoRA parameter counts and ratio | 9 |

## Saga 1 -- reference  [DONE 2026-11-29]

X_eTaL-only reference tensor libraries (the research's phases 1-4),
showing how far the language goes before any Rust-backed acceleration.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | scaffold | justfile, scripts adapted from X_eTaL-libraries (xetal, libraries, xt, test-libs, run-lib, libs, new-lib, gate, spelling, CHANGES check), the library template, both asks docs, README tour |
| 2 | tensor-core | Tensor: rank, size, scalar as tensor, zeros, ones, fill, arange, validation helpers |
| 3 | tensor-shape | Tensor: reshape with an inferred length, flatten, squeeze, insert and remove axes, move and permute axes, explicit broadcasting |
| 4 | layout | Layout: flat and strided tuples, strides, offsets, views, materialization, contiguity, memory sizes |
| 5 | contract | Contract: Hadamard, dot, outer, matmul, batched matmul, sum over axes, contraction |
| 6 | einsum | Contract: einsum for one and two operands from a spec string; the `e_insum<` macro checks the spec at compile time (T13) |
| 7 | neural | Neural: activations, softmax, dense layers, MLP forward, losses; the research's 32 784 -> 32 128 -> 32 10 -> loss network in a test and the network-shapes demo |
| 8 | convolution | Conv: 2-D convolution and pooling, single and multi-channel, batched; every window read by one index tensor and contracted with Contract's tensordot; checked by hand and against im2col and matmul; the edge-detect demo |
| 9 | quantize | Quantize: int8 quantization and LoRA parameter accounting; the research's LoRA table reproduced (131,072 parameters, 0.78%) |
| 10 | reference-retro | the numbered educational demos (01 scalar to tensor ... 12 quantization) as programs, the README tour, a static GitHub Pages site generated from the sources and their recorded baselines (the user's choice, 2026-11-29; the interactive site stays Saga 3), a retro, Saga 2's steps |

### Retro

*Delivered.* Six libraries (Tensor, Layout, Contract, Neural, Conv,
Quantize) with 120 baselines, pinned types for every export, reference
pages whose every example is recorded output, and 22 demos (the
research's twelve numbered ones and ten in the libraries), on a static
site. Every phase-1 to phase-4 item of the research is a function or a
demo, done in X_eTaL alone, with no new type.

*What X_eTaL did well.*
- Arrays of any rank are tensors already: a scalar is rank 0 with one
  element, and `0 t_ake 1` is the scalar's shape. T1 held: no tensor
  type was ever wanted.
- The static type says Int or Float and nothing about shape, so one
  function serves every rank; runtime shape errors, named, were enough.
- Scalar extension without implicit broadcasting made every
  broadcast visible in the code (`d_ense`'s bias, the batched matmul).
- The rank form `k 'f r_ank t` gave "along the last axis, any rank"
  for free (softmax, argmax, padding); `s_elect` with an index array of
  any rank gave convolution as one gather and one tensordot.
- Macros were the right tool for einsum: a malformed spec stops the
  compiler at the spec (T13), even in code that never runs.
- The type checker found real bugs: `m_eanAxes` typed Int -> Float, a
  reversed `m_od`, Int and Float mixed in demos.

*The asks.* X_eTaL: T1 (a comparison in arithmetic leaves the type
open; `m_ax`/`m_in` instead), T2 (`r_ankOf`, planned upstream), T3
(a tuple guard with an error branch types `Never`; Layout's
`h:r_aise`), T4 (no rounding built-in; `qz:r_oundEven`).
X_eTaL-libraries: L1 (Check on tuples), and the offers L2 to L4.

*What moved.* The X_eTaL pin went 8c49bd8 -> 0249529 -> bcdd353; the
built-in `r_ank` arrived and the export took the name `r_ankOf`.
Einsum gained a macro (T13). The live site split into a static site
now (T14) and the interactive one later.

*What to watch.* Right-to-left evaluation with no precedence was the
most common source of wrong test expectations (an application not
parenthesized); `r_/` reduces the first axis, which surprised more
than once. Both are X_eTaL as designed, not asks; the libraries' doc
comments show the parentheses.

## Saga 2 -- shape analysis and the inspector  [ACTIVE]

External tooling first (T4): a Rust crate that reads a program through
X_eTaL's own front end (at the pinned commit) and tracks known shapes
through the tensor libraries' calls, reporting "contracted lengths 3
and 5 differ" before the program runs; a tensor inspector (shape,
rank, element type, bytes, strides, producing operation) for the CLI.

Re-proposed after Saga 3 (2026-12-14) and confirmed by the user
(2026-12-15; the saga is named `shape-analysis`). The first proposal (2026-11-29) is kept in substance; what
changed is that the analyzer now has a home in the browser: the live
site's editor already checks types through X_eTaL's own front end
(`xetal-play`), so the analyzer is a crate the site's engine links,
and its errors appear in the editor before Run, at the call, as type
errors do now. The inspector is half built: the notebook shows each
binding's shape, rank and bytes from probe lines (T5's workaround);
the analyzer gives them without running.

What X_eTaL already does (found on starting, 2026-12-15): `xetal lint`
has a shape lint (its crate `xetal-shape`, from shape rules in its
catalog) that proves mismatches for built-ins: with `a` of shape 2 3
and `b` of shape 4 5 it reports `a + b` before the run. It does not
follow a function call's result, so it says nothing of
`a ct:m_atmul b`. This saga therefore covers the library calls: the
catalog's rules are reused, not copied, and what `xetal lint` reports
is not reported twice.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | xetal-pin | X_eTaL pinned at d02110b8, where T3 and T5 have landed (upstream steps 275 and 276): Layout's `h:r_aise` and the notebook's probe lines gave way (done: pinned types and messages unchanged, 7 panic baselines rebased for positions; the notebook runs the program once, as written) |
| 2 | shape-spec | each export's shape rule written as data (`m_atmul`: `[n,k] [k,m] -> [n,m]`), checked against the baselines' shapes (done: `libs/<Name>/shapes.txt` for all 86 exports, the notation in docs/shape-rules.md, read and applied by `crates/shape-rules`; `crates/shape-observer` runs a program on X_eTaL's steppable machine and reports each library call; in the gate, every rule is checked against every call in the tests and demos, the panic programs, and 16,353 generated calls, each of which fails just when its rule refuses it) |
| 3 | empty-axes | the exports step 2's sweep found wrong for a tensor with an axis of length 0 (an empty batch), in Neural and Conv, put right (inserted, 2026-12-16; ask T6) (done: an empty batch in gives an empty batch out, as in PyTorch; padding an image with no elements is a `domain` error; the sweep of generated calls passes with no exceptions) |
| 4 | front-end | a Rust crate (`crates/shape-analyzer`) reading a program through X_eTaL's front end at the pinned commit, as `xetal-play`'s check does (an ask if no API exposes the parsed program) (done: `crates/shape-analyzer` reads a program as xetal-play's check does and finds each call; in all 103 test and demo programs and the six libraries, the 717 calls written are found exactly where they are, and every call a run makes is among them; X_eTaL's API sufficed; ask T7 filed for `xetal-shape` to take a library's rules and expose its facts) |
| 5 | known-shapes | shapes known from literals, `r_eshape`, `r_equireShape` and Tensor's creators, propagated through bindings (done: `Read::known` in `crates/shape-analyzer` gives each expression's known shape, by the catalog's rules for built-ins and Tensor's `shapes.txt` for its creators, through bindings, blocks, lambdas applied at once, tuple bindings and guards; checked against a notebook run of all 103 programs: no shape wrong; known before the run, 47 of the demos' 97 bound shapes and 106 of all programs' 189, the rest mostly other libraries' calls (step 6) and built-ins the catalog has no rule for, ask T8) |
| 6 | rules | the shape rules applied to library calls: matmul, broadcasting, contraction, convolution's output size, einsum specs (done: every export's rule in `libs/<Name>/shapes.txt` applied by `Read::known` at each call the front end finds, through a name bound to an export too, an einsum spec read from its text; a refused call gives nothing known; a result flows on to later calls; against a notebook run of all 103 programs no shape is wrong, and 78 of the demos' 97 bound shapes are known before the run (47 before this step), 161 of all 189; the rest follow built-ins without a catalog rule (ask T8) or the programs' own functions, which the analyzer does not follow into) |
| 7 | diagnostics | errors before the program runs, at the call, in X_eTaL's error format; the panic programs here as its test cases (done: `just shapes prog.xtl`, exit 1 on an error; the message is the library's own, got by calling the export on stand-ins of the known shapes, filled with zeros and with ones, the rule's reason where none can be made; of the 60 panic programs, 52 are reported with the run's own first line, 1 in the rule's words, and 7 are listed with the reason they cannot be (6 follow `r_ange` or `e_nclose`, ask T8; 1 is a Float's value) in `crates/shape-analyzer/tests/unreported.txt`; no finding on any demo or passing test, none at a place `xetal lint` reports) |
| 8 | inspector | `just inspect prog.xtl`: each binding's shape, rank, element type, bytes and strides, and the operation that made it (done: a table of the top-level bindings, each shape known before the run, in part, or not, from `Read::known`; `--run` fills in the rest from a notebook run (xetal-play's `Run::bindings`); bytes at Layout's b_ytes widths, row-major strides as Layout's s_trides; on every demo, `--run` leaves no array the run binds unknown and changes no shape known before it) |
| 9 | live-analysis | the analyzer in the live site: the editor's Check reports shape errors at the call before Run, and the notebook's shapes come from it, not from probes, where it knows them (done: Check is `shape_analyzer::check`, X_eTaL's check then the shape errors before the run, marked at the call as a type error is, with the library's own message, its stand-in calls running in the browser too; the notebook's table lists every binding from the start, the run's shape for each statement run and the analyzer's for the rest (`before the run`, `in part`, or `?`); `?notebook=K` opens it with K statements run; web-smoke checks an edited demo with a shape error and demo 10 before its run) |
| 10 | retro | the analyzer on every demo, the page for it, offers and asks |

## Saga 3 -- the live site  [DONE 2026-12-14]

The static site (T14) shows each demo and its recorded output; this
saga makes it interactive (the user chose it before Saga 2,
2026-11-29). Rust, Yew and WASM, minimal JavaScript, published to GitHub Pages:
each demo with its X_eTaL source, inferred types, shapes, equations
and step-by-step execution; the tensor playground and memory explorer
of the research first.

| Step | Slug | What |
| ---- | ---- | ---- |
| 1 | engine | `crates/tensors-play`: X_eTaL's engine (`xetal-play`) by path from the pinned clone, this repository's libraries and Format and Lists embedded; every demo through it equals its baseline |
| 2 | app-shell | `crates/tensors-web`, the Yew app at `pages/play/`: pick a demo, see it decorated, run it in the browser |
| 3 | source-xref | the static site as its own cross-reference: a source page per library, an anchor per definition, every library name linked to it (inserted, the user's request, 2026-11-29) |
| 4 | editor | edit a demo, check its types, see errors at their line and column, share edits by link (done: the drawn program beside the textarea links library names to the static source pages; `?check` beside `?run`) |
| 5 | notebook | statement by statement: each output, each binding's shape, rank, type and bytes; stepping (done: the types from Check, the shapes and bytes from lines appended to the program, Layout's b_ytes at 64 bits for Int and Float and 32 for Char, ask T5; Step reveals the run's cells one at a time rather than pausing the engine, the same output since every run rolls from seed 1, at the cost of one run) |
| 6 | xetal-pin-builtins | X_eTaL pinned at 63421ce, where asks T2 and T4 landed: Tensor's `tn:r_ankOf` and Quantize's `qz:r_oundEven` give way to the built-ins `r_ankOf` and `r_ound` (inserted, 2026-12-11) |
| 7 | playground | the research's Demo 1: axes, lengths, indexing, slicing, strides, flat memory (done: `#playground`; each control state writes a program, Tensor and Layout, run on the engine with probe lines appended, not shown, that print what the page paints, as the notebook's inspection does; limits of 4 axes, length 6 and 120 elements keep every element on the page; Int or Float elements, the type from Check) |
| 8 | rgb-images | Demo 2: an RGB image as [8,8,3]: channels, brightness, grayscale, cropping, HWC and CHW (done: `#rgb`; an original 8 by 8 picture built by `pic s_elect colors`; the same pattern as the playground, a program per state run with probes appended; channel gains through `tn:b_roadcastTo`, brightness and contrast clamped by `m_ax`/`m_in`, a crop by `s_elect` and `s_elect_2`, gray by `ct:c_ontract`, CHW by `tn:p_ermute`; rounding by the built-in `r_ound`) |
| 9 | explorers | Demos 3 and 4: the operations table and the convolution explorer (done: `#operations`, every row a Contract program run live, shapes typed and checked (lengths 1 to 9, 4 axes, 200 elements), an einsum spec typed or picked (only letters, `,`, `-` and `>` kept), a mismatch or a bad spec giving the library's or the macro's error; `#convolution`, Conv's `c_onv` from [H,W] to [B,C,H,W] with weights [O,C,KH,KW] (output channel 2 the kernel's transpose), the output size by `o_utSize`, each window's elements by `i_m2col`, stepped or played; App's interactive pages now one table) |
| 10 | networks | Demos 5 to 7 and the memory calculator: network shapes, the transformer microscope, LoRA (done: `#network`, a Neural forward pass with random weights (He's uniform scale) from [B,N] through up to 3 hidden layers to the logits and the loss, each layer's parameters, the batch made smaller past 4 million multiply-adds; `#attention`, Q, K, V [B,H,T,D] through `tn:p_ermute`, `ct:b_atchMatmul` and `nn:s_oftmax`, one head's matrices shown; `#lora`, Quantize's LoRA counts and Layout's bytes at every power-of-2 rank; `#memory`, `ly:b_ytes` at 32, 16, 8 and 4 bits for shapes up to 10^15 elements and a device's share; App's pages each carry their view) |
| 11 | live-retro | the site led by the live demos, published; a retro; Saga 2 re-proposed (done: the README, the site's index, opens with "Try it live", a table of the eight interactive pages; each static demo page links the interactive pages that explore it, and the demos page lists them; the page check knows every interactive route (`LIVE` in scripts/pages.py, matched against each module's `ROUTE`)) |

### Retro

*Delivered.* The live site at `play/`: every one of the 22 demos
editable, type-checked (an error marked at its line and column), run,
compared with its recorded output, or stepped through as a notebook
with each binding's shape, rank and bytes; edits shared by link. And
the research's interactive demos, all eight: the tensor playground,
RGB images, the operations table, the convolution explorer, the
network as tensor shapes, the transformer microscope, LoRA and the
memory calculator. The static site cross-references its source (a
page per library, an anchor per definition). 63 native tests in
tensors-play, a conformance test running every demo through the
browser's engine against its baseline, and web-smoke opening every
page in headless Chrome.

*What the engine made easy (T15).*
- Using X_eTaL's own engine by path meant the browser runs exactly
  what the gate runs: no second interpreter, no drift, and a demo's
  output in the browser equals its baseline by test.
- One pattern served all eight interactive pages: controls are a
  state, the state writes a program (shown), the program runs with
  probe lines appended (not shown), and the page paints what the
  probes printed. The libraries stayed the only definition of every
  operation; the Rust side only writes text and reads numbers.
- The type checker's errors, with line and column, made the editor
  and the operations table's mismatch errors free: the page shows the
  library's own `error[shape-mismatch]` naming both shapes.
- The state in the URL's hash, updated without a hashchange, made
  every page shareable and kept the router simple: one table of pages,
  each with its route, title and view.

*The asks.* T2 (`r_ankOf`) and T4 (`r_ound`) landed at 63421ce and
their workarounds are gone (step 6). T3 (a tuple guard typed `Never`)
and T5 (a notebook's bindings) are planned upstream as steps 275 and
276; T1 was declined, so `m_ax`/`m_in` stays. No new ask came from
the interactive pages: everything they needed was already in X_eTaL
and the libraries, which is the best evidence for the plan's decision T1 (no tensor type).
X_eTaL-libraries: L1 open; the offer L2 updated (Tensor's rank is the
built-in now).

*What moved.* The X_eTaL pin went bcdd353 -> 63421ce, an inserted
step with 29 panic baselines re-blessed (line numbers only).
`just warnings` gained a fix for bash 3.2's empty arrays. The
explorers' pages grew a shared program view and the networks' pages
shared controls, as the fourth and fifth pages made the repetition
plain.

*What to watch.* Engine runs are quick (the research's network, 3.25
million multiply-adds, under half a second natively), but every
control change reruns the whole program; the network page caps a pass
at 4 million multiply-adds, and a slower page would want a debounce.
A CSS class named for a page (`.memory`) collided with an earlier
page's class: page classes are now distinct. Hand-written expectations
were wrong twice (a sum in a test, a count in CHANGES); the run was
right both times.

## Saga 4 -- Rust-backed storage

Through X_eTaL-extensions (ABI V1 and a `.xtl` facade): shared
storage and views without copies, and opaque, validated resource
handles (an ask if the ABI lacks them).

## Saga 5 -- GPU execution and benchmarks

With X_eTaL-gpu and X_eTaL-graphics (wgpu compute): uploads,
kernels, downloads, a chain of operations kept on the device; the
cross-hardware benchmark suite (transfer, kernel time, bandwidth,
accuracy).

## Later

Transformer and fine-tuning tensors with X_eTaL-ML; FPGA and embedded
implementations; manifolds and scientific tensors.
