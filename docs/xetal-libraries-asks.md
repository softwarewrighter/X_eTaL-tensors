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
