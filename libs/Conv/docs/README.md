# Conv

2-D convolution (stride, padding, channels, batches), im2col, pooling.

```
"cv:" u_se< "Conv"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `cv:` is the
recommended alias. Conv imports Tensor and Contract.

Images are channels first, as in PyTorch:

| Object | Shape |
| ------ | ----- |
| grayscale image | `[H,W]` |
| color image | `[3,H,W]` |
| batch of images | `[B,3,H,W]` |
| weights of a convolution layer | `[O,3,KH,KW]` |
| output feature maps | `[B,O,Hout,Wout]` |

## Cross-correlation, not flipped

What PyTorch, TensorFlow and every ML library call convolution is
cross-correlation: the kernel is laid on the image as it is, and each
output is the sum of the kernel times the window under it. The
convolution of mathematics and signal processing turns the kernel by
180 degrees first. This library follows the ML libraries; `cv:f_lip`
turns a kernel, so `x cv:c_onv2d cv:f_lip k` is the textbook
convolution. For a symmetric kernel such as the Laplacian the two are
the same; a learned kernel is simply learned turned, so a network does
not care. The test `../tests/conv.xtl` shows the difference on an image
with a single 1: cross-correlation draws the kernel turned, convolution
draws it as it is.

## Functions

| Function | Type | What |
| -------- | ---- | ---- |
| `x cv:c_onv2d k` | `Num a => a -> a -> a` | the research's case: an image `[H,W]`, a kernel `[KH,KW]`, stride 1, no padding |
| `stride padding cv:c_onv (x, w)` | `Num a => Int -> (a, a) -> a` | the cross-correlation at that stride and zero padding: `[H,W]` with `[KH,KW]`, `[C,H,W]` with `[O,C,KH,KW]` to `[O,Hout,Wout]`, `[B,C,H,W]` to `[B,O,Hout,Wout]`; each output channel sums over every input channel |
| `kernel stride padding cv:o_utSize n` | `Int -> Int -> Int` | the output length along an axis of length n: 1 + (n + 2 padding - kernel) / stride, rounded down |
| `p cv:p_ad x` | `Int -> a -> a` | p zeros around the last two axes |
| `cv:f_lip k` | `a -> a` | the kernel turned by 180 degrees (its last two axes reversed) |
| `(stride padding, kh kw) cv:i_m2col x` | `(Int, Int) -> a -> a` | the image `[C,H,W]` (or `[H,W]`) as a C*KH*KW by Hout*Wout matrix, one column per window |
| `window stride cv:m_axPool x` | `Num a => Int -> a -> a` | the largest element of each window of the last two axes; leading axes kept |
| `window stride cv:a_vgPool x` | `Num a => Int -> a -> Float` | the mean of each window |

Every window is read at once: an index tensor of shape
`[B,C,KH,KW,Hout,Wout]` picks, from the padded image, the element under
kernel position (i, j) for output position (y, x), and the convolution
contracts the weights with it over C, KH and KW (Contract's
`c_ontract`, NumPy's `tensordot`). `i_m2col` lays the same windows out
as a matrix, and the convolution is then one matrix product, the way
many libraries compute it:

```
((O, C*KH*KW) r_eshape w) ct:m_atmul (stride padding, KH KW) cv:i_m2col x
```

reshaped to `[O,Hout,Wout]`; `../tests/im2col.xtl` checks that it
equals `c_onv` for several strides and paddings. There is no bias,
dilation or grouping, and pooling has no padding.

An empty batch gives an empty batch: `[0,C,H,W]` with `[O,C,KH,KW]`
gives `[0,O,Hout,Wout]`, and padding, pooling and `i_m2col` likewise.
An image with no elements is not padded (a `domain` error): an empty
array does not tell which type's zero its border would be.

## Shapes

What each function takes and gives, as [`shapes.txt`](../shapes.txt)
states it for tools to read; the notation is in
[docs/shape-rules.md](../../../docs/shape-rules.md). The output lengths are `o_utSize`'s, and a window must fit the padded
image.

```text
o_utSize : <k, s, p> [*z] = <*n> -> [*z] = <*(n + 2 * p - k) / s + 1>
p_ad : <p> [*c, h, w] -> [*c, h + 2 * p, w + 2 * p] where p >= 0, p * prod(c) <= p * prod(c) * h * w
f_lip : [*c, h, w] -> [*c, h, w]

c_onv : <s, p> ([h, w], [kh, kw]) -> [(h + 2 * p - kh) / s + 1, (w + 2 * p - kw) / s + 1]
          where s >= 1, p >= 0, kh <= h + 2 * p, kw <= w + 2 * p,
                p <= p * h * w
      | <s, p> ([c, h, w], [o, c, kh, kw]) -> [o, (h + 2 * p - kh) / s + 1, (w + 2 * p - kw) / s + 1]
          where s >= 1, p >= 0, kh <= h + 2 * p, kw <= w + 2 * p,
                p * c <= p * c * h * w
      | <s, p> ([b, c, h, w], [o, c, kh, kw]) -> [b, o, (h + 2 * p - kh) / s + 1, (w + 2 * p - kw) / s + 1]
          where s >= 1, p >= 0, kh <= h + 2 * p, kw <= w + 2 * p,
                p * b * c <= p * b * c * h * w
c_onv2d : [h, w] [kh, kw] -> [h - kh + 1, w - kw + 1] where kh <= h, kw <= w
        | [c, h, w] [o, c, kh, kw] -> [o, h - kh + 1, w - kw + 1] where kh <= h, kw <= w
        | [b, c, h, w] [o, c, kh, kw] -> [b, o, h - kh + 1, w - kw + 1] where kh <= h, kw <= w
i_m2col : (<s, p>, <kh, kw>) [h, w] -> [kh * kw, ((h + 2 * p - kh) / s + 1) * ((w + 2 * p - kw) / s + 1)]
            where s >= 1, p >= 0, kh >= 0, kw >= 0, kh <= h + 2 * p, kw <= w + 2 * p,
                  p <= p * h * w
        | (<s, p>, <kh, kw>) [c, h, w] -> [c * kh * kw, ((h + 2 * p - kh) / s + 1) * ((w + 2 * p - kw) / s + 1)]
            where s >= 1, p >= 0, kh >= 0, kw >= 0, kh <= h + 2 * p, kw <= w + 2 * p,
                  p * c <= p * c * h * w

m_axPool : <k, s> [*c, h, w] -> [*c, (h - k) / s + 1, (w - k) / s + 1] where k >= 1, s >= 1, k <= h, k <= w
a_vgPool : <k, s> [*c, h, w] -> [*c, (h - k) / s + 1, (w - k) / s + 1] where k >= 1, s >= 1, k <= h, k <= w
```

## Examples

From `../tests/examples.xtl` (each also checked against outputs
computed by hand in `../tests/conv.xtl`, `../tests/im2col.xtl` and
`../tests/pool.xtl`). The research's 5 by 5 image with the Laplacian
kernel, 3 by 3 out; then stride 2 with padding 1, two channels in and
two out (the first output channel shown), and the shapes of a batch:

```
      (5 5 r_eshape 0 0 0 0 0 0 0 9 0 0 0 9 9 9 0 0 0 9 0 0 0 0 0 0 0) cv:c_onv2d 3 3 r_eshape 0 -1 0 -1 4 -1 0 -1 0
-18 27 -18
 27  0  27
-18 27 -18
      2 1 cv:c_onv (5 5 r_eshape r_ange 25, 3 3 r_eshape 0 -1 0 -1 4 -1 0 -1 0)
-4 -2  6
10  0 16
46 28 56
      1 s_elect 1 0 cv:c_onv (2 3 3 r_eshape r_ange 18, 2 2 2 2 r_eshape r_ange 16)
356 392
464 500
      s_hape 1 1 cv:c_onv (4 3 32 32 r_eshape 1.0, 8 3 3 3 r_eshape 0.5)
4 8 32 32
      3 1 1 cv:o_utSize 28 28
28 28
      3 2 1 cv:o_utSize 5
3
      1 cv:p_ad 2 2 r_eshape 1 2 3 4
0 0 0 0
0 1 2 0
0 3 4 0
0 0 0 0
      cv:f_lip 3 3 r_eshape r_ange 9
9 8 7
6 5 4
3 2 1
      (1 0, 2 2) cv:i_m2col 2 3 3 r_eshape r_ange 18
 1  2  4  5
 2  3  5  6
 4  5  7  8
 5  6  8  9
10 11 13 14
11 12 14 15
13 14 16 17
14 15 17 18
      2 2 cv:m_axPool 4 4 r_eshape r_ange 16
 6  8
14 16
      2 2 cv:a_vgPool 4 4 r_eshape r_ange 16
 3.5  5.5
11.5 13.5
```

The errors, from the `../tests/panic-*.xtl` programs:

```
      1 0 cv:c_onv (2 5 5 r_eshape 1, 4 3 3 3 r_eshape 1)
error[shape-mismatch]: the input has 2 channels, the weights take 3: shapes 2 5 5 and 4 3 3 3
      (2 2 r_eshape 1) cv:c_onv2d 3 3 r_eshape 1
error[shape-mismatch]: a 3 3 window does not fit a 2 2 image padded by 0
      1 0 cv:c_onv (5 5 r_eshape 1, 4 1 3 3 r_eshape 1)
error[rank]: c_onv takes [H,W] with [KH,KW], [C,H,W] or [B,C,H,W] with [O,C,KH,KW]; got shapes 5 5 and 4 1 3 3
      0 1 cv:c_onv (5 5 r_eshape 1, 3 3 r_eshape 1)
error[domain]: the stride is 1 or more and the padding 0 or more, got stride 0, padding 1
      (1 0, 2 2) cv:i_m2col 1 2 3
error[rank]: i_m2col takes [C,H,W] or [H,W], got shape 3
      -1 cv:p_ad 2 2 r_eshape 1
error[domain]: padding is 0 or more, got -1
      1 cv:p_ad 2 0 3 r_eshape 1
error[domain]: p_ad needs an image with elements, got shape 2 0 3
      0 1 cv:m_axPool 4 4 r_eshape 1
error[domain]: the window and stride are 1 or more, got 0 1
```

## Demos

- [`demos/edge-detect.xtl`](../demos/edge-detect.xtl): a small image
  drawn in characters, its edges found by the Laplacian kernel and its
  vertical and horizontal edges by Sobel kernels (padding 1 keeps the
  size), the edge map max-pooled to half size, and the sign a flip
  gives a Sobel kernel.

## Provenance

Written for X_eTaL-tensors from the documented behavior of PyTorch
(`conv2d` without bias, dilation or groups, `max_pool2d`, `avg_pool2d`,
`unfold`, and its output-size formula) and Caffe's im2col, and the
research behind this repository (`docs/research.txt`, section 8,
demo 4: the CNN convolution explorer, its 5 by 5 image and Laplacian
kernel, and its table of image and weight shapes). The Sobel and
Laplacian kernels are the standard ones.
