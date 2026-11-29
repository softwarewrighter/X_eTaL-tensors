# Neural

Activations, softmax, dense layers, an MLP forward pass, losses.

```
"nn:" u_se< "Neural"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Neural.xtl` |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Neural         # run its demos
just run Neural          # run its test programs
just test-lib Neural     # check every baseline
```
