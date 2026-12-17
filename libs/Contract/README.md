# Contract

Tensor products and contractions: dot, outer, matmul, batched matmul,
sums over axes, tensordot, einsum.

```
"ct:" u_se< "Contract"
```

| Directory | What |
| --------- | ---- |
| [`src/`](src/) | the library, `Contract.xtl`, and its macro library, `Contract.xtlm` (`e_insum<`) |
| [`shapes.txt`](shapes.txt) | each export's shape rule ([the notation](../../docs/shape-rules.md)) |
| [`docs/`](docs/README.md) | the reference: every function, its type, examples, provenance |
| [`demos/`](demos/) | programs that use it |
| [`tests/`](tests/) | reg-rs baselines: the test programs, the pinned export types (`types.rgt`) and the demos (`demo-*.rgt`) |

```bash
just demo Contract         # run its demos
just run Contract          # run its test programs
just test-lib Contract     # check every baseline
```
