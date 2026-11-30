# crates

The live site's Rust crates, one Cargo workspace (`cargo test` here, or
`just web-test`).

| Crate | What |
| ----- | ---- |
| [`tensors-play`](tensors-play/) | the engine: X_eTaL's own live-demo engine at the pinned commit, with this repository's libraries and the X_eTaL-libraries ones it uses embedded; its conformance test runs every demo and compares it with the recorded output; the site's pure parts (routes, titles, the decorated program) |
| [`tensors-web`](tensors-web/) | the live site (Yew, WebAssembly): pick a demo, read it decorated, run it in the browser, compare with the recorded output; built by trunk into `pages/play/` (`just pages`); `?run` runs the demo on opening |

`just web-smoke` opens every live demo in headless Chrome and requires
the output its test recorded (`just publish` runs it first).

X_eTaL's crates come by path from `../work/xetal`, the clone of X_eTaL
at `XETAL_COMMIT` (`just xetal` makes it), and the X_eTaL-libraries
libraries from `../work/libraries` (`just libraries`).
