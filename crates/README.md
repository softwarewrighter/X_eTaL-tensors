# crates

The live site's Rust crates, one Cargo workspace (`cargo test` here, or
`just web-test`).

| Crate | What |
| ----- | ---- |
| [`tensors-play`](tensors-play/) | the engine: X_eTaL's own live-demo engine at the pinned commit, with this repository's libraries and the X_eTaL-libraries ones it uses embedded; its conformance test runs every demo and compares it with the recorded output; the site's pure parts (routes, titles, the program drawn line by line with library names linked to their source pages, edits in the URL's hash, where Check puts an error; the notebook: each statement's output and each top-level binding's type, shape, rank, elements and bytes) |
| [`tensors-web`](tensors-web/) | the live site (Yew, WebAssembly): pick a demo, edit it beside its drawing, Check its types (an error marked at its line and column), Run it in the browser, compare an unedited demo with its recorded output, Reset; edits ride in the address (`#ROUTE&src=...`), so a link shares them; built by trunk into `pages/play/` (`just pages`); Notebook shows each statement with its output and a table of the bindings, Step goes one statement at a time; `?run` runs, `?check` checks and `?notebook` opens the notebook on opening; `#playground` is the tensor playground: controls for the shape, element type, an index, a slice and a view write a program (`tensors_play::playground`), run it, and paint what it printed: the values a matrix at a time, the flat memory, Layout's strides and the view, the index's element and the slice marked in each; its state rides in the address; `#rgb` is RGB images as tensors (`tensors_play::rgb`): channel gains (a vector broadcast by `tn:b_roadcastTo`), brightness and contrast, a crop (a slice), gray (`ct:c_ontract` over the channels) and HWC or CHW (`tn:p_ermute`), painted as colored cells, the three channel matrices, gray and the memory as stored; `#operations` is the operations table (`tensors_play::ops`): every Contract operation and einsum with shapes typed by the user, each row run live, a mismatch giving the library's error; `#convolution` is the convolution explorer (`tensors_play::conv`): kernel, stride, padding, channels, output channels and batch write a Conv program, and the kernel moves across the padded image window by window (each window's elements from `cv:i_m2col`), its products summed beside the feature map; `#network` (`tensors_play::network`): batch, inputs, hidden widths and classes write a Neural program, run forward to the loss, each tensor's shape and each layer's parameters drawn from input to loss; `#attention` (`tensors_play::attention`): batch, heads, tokens and head dimension write a self-attention program, every tensor's shape shown and one head's Q, K, V, scores, softmax weights (each row's sum) and output; `#lora` (`tensors_play::lora`): matrix size, rank and precision give `qz:l_oraParameters`, `qz:l_oraRatio` and `ly:b_ytes`, every rank listed; `#memory` (`tensors_play::memory`): a shape, a precision and a device give the bytes at each precision (`ly:b_ytes`) and the device's share |

`just web-smoke` opens every live demo in headless Chrome and requires
the output its test recorded, then runs and checks an edited program
carried in a link, opens a demo as a notebook and paints a playground
state, an RGB image, an operation and a convolution from their links (`just publish` runs it first).

X_eTaL's crates come by path from `../work/xetal`, the clone of X_eTaL
at `XETAL_COMMIT` (`just xetal` makes it), and the X_eTaL-libraries
libraries from `../work/libraries` (`just libraries`).
