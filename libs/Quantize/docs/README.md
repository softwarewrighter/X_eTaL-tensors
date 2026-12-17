# Quantize

Int8 quantization (symmetric, affine, per channel), its error, LoRA
parameter counts.

```
"qz:" u_se< "Quantize"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `qz:` is the
recommended alias. Quantize imports Tensor.

Quantization stores a Float tensor as small integers and a scale,
`q = round(x / scale)`, so that `x` is about `scale * q`. Here the
integers are X_eTaL Ints whose values fit in 8 bits: the element type
changes from Float to Int, and only by an explicit call, never
silently. Memory is counted by Layout's `ly:b_ytes` at 8 bits per
element, a quarter of FP32. Rounding is to the nearest integer, and
exactly half rounds to the even integer (as PyTorch and NumPy round):
X_eTaL's built-in `r_ound`, which the functions here use.

## Functions

### Symmetric (signed 8 bits)

| Function | Type | What |
| -------- | ---- | ---- |
| `qz:s_cale t` | `Num a => a -> Float` | the largest magnitude over 127; 1.0 for zeros |
| `scale qz:q_uantize t` | `Num a => Float -> a -> Int` | round(t / scale), clamped to -127..127 |
| `scale qz:d_equantize q` | `Num a => Float -> a -> Float` | scale * q |
| `qz:s_ymmetric t` | `Num a => a -> (Int, Float)` | (q, scale) with t's own scale |

The range is -127..127: -128 is left unused so that every q has its
negative, and 0.0 is always exactly 0.

### Affine (unsigned 8 bits)

| Function | Type | What |
| -------- | ---- | ---- |
| `qz:a_ffineParams t` | `Num a => a -> (Float, Int)` | (scale, zero point): t's range, widened to include 0, over 255, and the Int in 0..255 that stands for 0.0 |
| `(scale, zero) qz:q_uantizeAffine t` | `Num a => (Float, Int) -> a -> Int` | round(t / scale) + zero, clamped to 0..255 |
| `(scale, zero) qz:d_equantizeAffine q` | `Num a => (Float, a) -> a -> Float` | scale * (q - zero) |
| `qz:a_ffine t` | `Num a => a -> (Int, Float, Int)` | (q, scale, zero) with t's own parameters |

Affine quantization spends all 256 levels on the range a tensor
actually has. For activations after ReLU, which are never negative,
the zero point is 0 and symmetric quantization would waste the
negative half. This library uses the unsigned range 0..255 (PyTorch's
`quint8`); the signed form (-128..127) is the same with the zero point
moved by 128.

### Per channel

| Function | Type | What |
| -------- | ---- | ---- |
| `qz:s_cales t` | `Num a => a -> Float` | one symmetric scale per item along the first axis (each output channel) |
| `scales qz:q_uantizeChannels t` | `Num a => Float -> a -> Int` | each channel with its own scale |
| `scales qz:d_equantizeChannels q` | `Num a => Float -> a -> Float` | each channel times its scale |
| `qz:p_erChannel t` | `Num a => a -> (Int, Float)` | (q, scales) |

One scale for a whole weight matrix is set by its largest element, so a
row of small weights gets only a few levels; a scale per row (PyTorch's
per-channel quantization along axis 0) gives each row all 255.

### Error and helpers

| Function | Type | What |
| -------- | ---- | ---- |
| `t qz:e_rrors r` | `(Num a, Num b) => a -> b -> (Float, Float)` | (largest, mean) absolute difference between t and its reconstruction r |
| `lo hi qz:c_lamp q` | `Num a => a -> a -> a` | each element moved into lo..hi |

### LoRA

| Function | Type | What |
| -------- | ---- | ---- |
| `r qz:l_oraParameters d_out d_in` | `Num a => a -> a -> a` | the trainable parameters of a rank-r update: B (d_out by r) and A (r by d_in), r (d_in + d_out) |
| `r qz:l_oraRatio d_out d_in` | `Num a => a -> a -> Float` | those as a fraction of the full matrix |

LoRA's rank is a matrix rank (the rank of the update B A), not a tensor
rank: B and A are rank-2 tensors whatever the LoRA rank is.

## Shapes

What each function takes and gives, as [`shapes.txt`](../shapes.txt)
states it for tools to read; the notation is in
[docs/shape-rules.md](../../../docs/shape-rules.md). Quantizing keeps a tensor's shape; a scale for each channel is one for
each item along the first axis.

```text
c_lamp : <lo, hi> [*s] -> [*s]

s_cale : [*s] -> [] where prod(s) >= 1
q_uantize : [] [*s] -> [*s]
d_equantize : [*a] [*s] -> [*extend(a, s)]
s_ymmetric : [*s] -> ([*s], []) where prod(s) >= 1

a_ffineParams : [*s] -> ([], []) where prod(s) >= 1
q_uantizeAffine : ([], [*z]) [*s] -> [*extend(z, s)]
d_equantizeAffine : ([*a], [*z]) [*s] -> [*extend(a, extend(z, s))]
a_ffine : [*s] -> ([*s], [], []) where prod(s) >= 1

# Every channel has an element, if there is a channel.
s_cales : [c, *r] -> [c] where c <= c * prod(r)
q_uantizeChannels : <*v> [c, *r] -> [c, *r] where count(v) = c
# One scale alone is broadcast over every channel.
d_equantizeChannels : <v> [c, *r] -> [c, *r]
                    | <*v> [c, *r] -> [c, *r] where count(v) = c
p_erChannel : [c, *r] -> ([c, *r], [c]) where c <= c * prod(r)

e_rrors : [*s] [*s] -> ([], []) where prod(s) >= 1

l_oraParameters : [] = <r> <o, i> -> [] = <r * (o + i)> where r >= 1
l_oraRatio : [] = <r> <o, i> -> [] where r >= 1, nonzero(o * i)
```

## Examples

From `../tests/examples.xtl` (each also checked against values computed
by hand in `../tests/quantize.xtl` and `../tests/lora.xtl`):

```
      r_ound 2.5 3.5 -2.5 0.6
2 4 -2 1
      qz:s_ymmetric 0.3 -1.0 0.123 0.77 0.0
(38 -127 16 98 0, 0.007874015748031496)
      0.007874015748031496 qz:d_equantize 38 -127 16 98 0
0.2992125984251969 -1.0 0.12598425196850394 0.7716535433070866 0.0
      0.3 -1.0 0.123 0.77 0.0 qz:e_rrors 0.007874015748031496 qz:d_equantize 38 -127 16 98 0
(0.002984251968503937, 0.0010850393700787219)
      qz:a_ffine 0.0 0.5 1.0 2.55 0.1
(0 50 100 255 10, 0.009999999999999998, 0)
      qz:a_ffineParams 0.5 -1.27 0.02 1.0 -0.3 0.75
(0.008901960784313726, 143)
      16 qz:l_oraParameters 4096 4096
131072
      16 qz:l_oraRatio 4096 4096
0.0078125
```

The errors, from the `../tests/panic-*.xtl` programs:

```
      0.0 qz:q_uantize 1.0 2.0
error[domain]: a scale is more than 0, got 0.0
      1.0 2.0 3.0 qz:q_uantizeChannels 2 2 r_eshape 1.0
error[length-mismatch]: 3 scales for 2 channels (shape 2 2)
      qz:s_cales 3.0
error[rank]: s_cales takes one scale per item along the first axis; a scalar has none
      1.0 2.0 qz:e_rrors 1.0 2.0 3.0
error[shape-mismatch]: shapes 2 and 3 differ
      0 qz:l_oraParameters 4096 4096
error[domain]: a LoRA rank is 1 or more, got 0
      16 qz:l_oraParameters 4096
error[length-mismatch]: a weight matrix's shape is two lengths, d_out d_in, got 4096
```

## Demos

- [`demos/quantize-weights.xtl`](../demos/quantize-weights.xtl): a
  seeded random weight matrix with one small row, quantized with one
  scale and with a scale per row (the small row's levels and both
  errors); activations after ReLU, symmetric against affine; the bytes
  of a 4096 by 4096 matrix at FP32, FP16 and INT8.
- [`demos/lora.xtl`](../demos/lora.xtl): the research's LoRA table
  (16,777,216 parameters against 131,072, 0.78%, 32.00 against
  0.250 MiB at FP16), the same for ranks 4 to 128, and B's tensor rank,
  2 at every LoRA rank.

## Provenance

Written for X_eTaL-tensors from the documented behavior of PyTorch's
quantization (`quantize_per_tensor`, `quantize_per_channel` with axis
0, `quint8` and `qint8`, its min-max observers that widen the range to
include 0, and rounding half to even), the LoRA paper's parameter
count (Hu et al.: r (d_in + d_out)), and the research behind this
repository (`docs/research.txt`, section 8, demo 7: LoRA and
fine-tuning, and its quantization rows), with the symmetric range
-127..127.
