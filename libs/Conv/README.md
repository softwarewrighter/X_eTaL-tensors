# Conv

2-D convolution (stride, padding, channels, batches), im2col, pooling.

```
"cv:" u_se< "Conv"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Conv.xtl` |
| [`shapes.txt`](shapes.txt) | each export's shape rule ([the notation](../../docs/shape-rules.md)) |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Conv         # run its demos
just run Conv          # run its test programs
just test-lib Conv     # check every baseline
```
