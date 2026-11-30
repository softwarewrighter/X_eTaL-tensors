# crates

The live site's Rust crates, one Cargo workspace (`cargo test` here, or
`just web-test`).

| Crate | What |
| ----- | ---- |
| [`tensors-play`](tensors-play/) | the engine: X_eTaL's own live-demo engine at the pinned commit, with this repository's libraries and the X_eTaL-libraries ones it uses embedded; its conformance test runs every demo and compares it with the recorded output; the site's pure parts (routes, titles, the program drawn line by line with library names linked to their source pages, edits in the URL's hash, where Check puts an error) |
| [`tensors-web`](tensors-web/) | the live site (Yew, WebAssembly): pick a demo, edit it beside its drawing, Check its types (an error marked at its line and column), Run it in the browser, compare an unedited demo with its recorded output, Reset; edits ride in the address (`#ROUTE&src=...`), so a link shares them; built by trunk into `pages/play/` (`just pages`); `?run` runs and `?check` checks the program on opening |

`just web-smoke` opens every live demo in headless Chrome and requires
the output its test recorded, then runs and checks an edited program
carried in a link (`just publish` runs it first).

X_eTaL's crates come by path from `../work/xetal`, the clone of X_eTaL
at `XETAL_COMMIT` (`just xetal` makes it), and the X_eTaL-libraries
libraries from `../work/libraries` (`just libraries`).
