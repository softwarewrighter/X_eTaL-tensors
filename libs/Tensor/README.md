# Tensor

Tensors as X_eTaL arrays: rank, size, creation, shapes, explicit
broadcasting.

```
"tn:" u_se< "Tensor"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Tensor.xtl` |
| [`shapes.txt`](shapes.txt) | each export's shape rule ([the notation](../../docs/shape-rules.md)) |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Tensor         # run its demos
just run Tensor          # run its test programs
just test-lib Tensor     # check every baseline
```
