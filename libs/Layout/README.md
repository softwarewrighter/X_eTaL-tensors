# Layout

Flat and strided tensor layouts: strides, offsets, views without
copying, memory sizes.

```
"ly:" u_se< "Layout"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Layout.xtl` |
| [`shapes.txt`](shapes.txt) | each export's shape rule ([the notation](../../docs/shape-rules.md)) |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Layout         # run its demos
just run Layout          # run its test programs
just test-lib Layout     # check every baseline
```
