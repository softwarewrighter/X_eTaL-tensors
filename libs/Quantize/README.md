# Quantize

Int8 quantization (symmetric, affine, per channel), its error, LoRA parameter counts.

```
"qz:" u_se< "Quantize"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Quantize.xtl` |
| [`shapes.txt`](shapes.txt) | each export's shape rule ([the notation](../../docs/shape-rules.md)) |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Quantize         # run its demos
just run Quantize          # run its test programs
just test-lib Quantize     # check every baseline
```
