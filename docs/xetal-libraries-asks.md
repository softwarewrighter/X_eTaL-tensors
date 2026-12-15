# Asks for X_eTaL-libraries

Fixes and features the tensor libraries need from
[X_eTaL-libraries](https://github.com/softwarewrighter/X_eTaL-libraries),
and the libraries offered to it once they settle (docs/plan.md T7).
This repository does not change X_eTaL-libraries: each ask is filed
here (and taken there), the library here uses the workaround noted
below or waits, and the workaround is removed when the ask lands in
the pinned commit (`LIBRARIES_COMMIT`, now c7e812e).

Each entry: status (open, filed, landed, dropped), kind (fix, feature
or offer), which library here needs it, why, a minimal repro or
example, and the workaround in use.

The libraries used from there (`scripts/libraries.sh`): Check, with
Strings and Parsing, which Check imports; Format, for numbers in
demos, with Lists, which it imports.

| # | Status | Kind | Ask | Libraries | Workaround |
| - | ------ | ---- | --- | --------- | ---------- |
| L1 | open | fix | Check's `ch:i_s` (and `ch:n_ear`, `ch:t_est` around them) on tuples: `(1 2, 3.5) ch:i_s (1 2, 3.5)` is `error[type-mismatch]: expected an array, found a tuple`, because `h:s_hown` (the failure text) takes `s_hape` of the value; `m_atch` itself compares tuples part by part. Tensor layouts are tuples (`(shape, data)`, `(shape, strides, offset, data)`) | Layout's tests | `"name" ch:t_est ch:t_rue want m_atch got`, which loses the expected and got values in a failure |
| L2 | open | offer | Tensor (`tn:`), settled: rank, size, creation, shape transformations and explicit broadcasting, with errors naming the shapes; every other library here builds on it. Rank is X_eTaL's built-in `r_ankOf` (docs/xetal-asks.md T2, landed at 63421ce), so Tensor no longer exports it | Tensor | none: the library stays here until taken |
| L3 | open | offer | Contract (`ct:`), settled: products, reductions over axes, tensordot, and einsum with its spec checked by a macro (docs/plan.md T13); a candidate for X_eTaL-libraries' Linear-algebra area | Contract | none |
| L4 | open | offer (later) | Neural, Conv and Quantize: complete for the forward pass and int8, offered once a training or ML repository uses them and their APIs have met real programs; Layout stays here, as teaching material for memory layout | Neural, Conv, Quantize | none |
