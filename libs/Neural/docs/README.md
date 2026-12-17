# Neural

Activations, softmax, dense layers, an MLP forward pass, losses.

```
"nn:" u_se< "Neural"
```

Put each library's `src/` directory on `XETAL_PATH` (`just path`
prints them; see the [README](../../../README.md)); `nn:` is the
recommended alias. Neural imports Tensor and Contract.

A batch of inputs is a matrix with one row per example. The network in
the research takes a `32 784` batch (32 flattened 28 by 28 images) to
`32 128`, then to `32 10` class scores (the logits), then to a loss of
rank 0, a single number:

```
input          [32 784]
hidden (ReLU)  [32 128]
logits         [32 10]
predictions    [32]
loss           [] 2.319028732729183
```

Functions that work along an axis (softmax, log softmax, argmax, the
cross-entropy) use the last axis, the classes, for a tensor of any
rank: each row of a matrix, each row of each matrix of a rank-3 tensor.
They apply a vector function to each row with X_eTaL's rank form,
`1 'f r_ank t`. Only the forward pass is here: there are no gradients
and no training.

## Functions

### Activations

Each works element by element and keeps the shape. X_eTaL's built-in
`t_anh` is the hyperbolic tangent activation.

| Function | Type | What |
| -------- | ---- | ---- |
| `nn:r_elu t` | `Num a => a -> a` | each element, or 0 when negative: max(0, x) |
| `nn:s_igmoid t` | `Num a => a -> Float` | 1 / (1 + e^-x), between 0 and 1 |
| `nn:g_elu t` | `Num a => a -> Float` | GELU in its tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))) |

### Along the last axis

| Function | Type | What |
| -------- | ---- | ---- |
| `nn:s_oftmax t` | `Num a => a -> Float` | each row's e^x over the row's sum: positive, summing to 1; the row's maximum subtracted first, so large scores do not overflow |
| `nn:l_ogSoftmax t` | `Num a => a -> Float` | the logarithm of the softmax, without the logarithm of a tiny number |
| `nn:a_rgmax t` | `Num a => a -> Int` | each row's position (from 1) of its largest element, the first of equals; one axis fewer |

A scalar has no axis to work along (`rank`); `a_rgmax` of an empty axis
is a `domain` error. The softmax of a tensor with no elements (an empty
batch, shape 0 10) has the same shape.

### Layers

| Function | Type | What |
| -------- | ---- | ---- |
| `nn:d_ense (x, w, b)` | `Num a => (a, a, a) -> a` | a fully connected layer: x (n by i) matmul w (i by o), plus the bias b (o values) on every row; n by o |
| `layers nn:m_lp x` | `Num a => Box (a, a) -> a -> a` | a multilayer perceptron's forward pass: `d_ense` for each layer, `r_elu` after each but the last |
| `nn:p_arameters layers` | `Box (a, b) -> Int` | the number of weights and biases in the layers |

The bias is broadcast over the batch by name, with Tensor's
`b_roadcastTo`, as X_eTaL never broadcasts on its own; where PyTorch's
`nn.Linear` adds a bias of the wrong length to nothing silently or
broadcasts it, `d_ense` stops with `shape-mismatch`. The layers of an
MLP have different shapes, so the list is a vector of boxed tuples,
first layer first:

```
layers := (e_nclose (w1, b1)) c_at e_nclose (w2, b2)
```

### Losses

Each gives a rank-0 tensor.

| Function | Type | What |
| -------- | ---- | ---- |
| `p nn:m_se y` | `Num a => a -> a -> Float` | the mean squared error of predictions p against targets y of the same shape |
| `z nn:c_rossEntropy y` | `Num a => a -> Int -> Float` | the mean over rows of -log softmax(z) at each row's label; y holds one class number (from 1) per row of logits z |

As everywhere in X_eTaL, classes count from 1: a label of 1 is the
first class, where PyTorch's `cross_entropy` counts from 0.

## Shapes

What each function takes and gives, as [`shapes.txt`](../shapes.txt)
states it for tools to read; the notation is in
[docs/shape-rules.md](../../../docs/shape-rules.md). The softmax functions keep their operand's shape; `a_rgmax` drops the
last axis; the losses are scalars.

```text
r_elu : [*s] -> [*s]
s_igmoid : [*s] -> [*s]
g_elu : [*s] -> [*s]

s_oftmax : [*s, n] -> [*s, n]
l_ogSoftmax : [*s, n] -> [*s, n]
a_rgmax : [*s, n] -> [*s] where n >= 1

d_ense : ([n, i], [i, o], [o]) -> [n, o]
# The layers are boxes, whose contents a shape does not show: the number
# of outputs is the last layer's.
m_lp : [0] [*s] -> [*s]
     | [] [n, i] -> [n, _]
     | [l] [n, i] -> [n, _] where l >= 1
p_arameters : _ -> []

m_se : [*s] [*s] -> [] where prod(s) >= 1
c_rossEntropy : [*s, c] [*s] = <*k> -> [] where k >= 1, k <= c, prod(s) >= 1
```

## Examples

From `../tests/examples.xtl` (each also checked against values computed
by hand in `../tests/activations.xtl`, `../tests/layers.xtl` and
`../tests/losses.xtl`):

```
      nn:r_elu -2.0 0.0 1.5
0.0 0.0 1.5
      nn:s_igmoid -2 0 1
0.11920292202211755 0.5 0.7310585786300049
      nn:g_elu -1 0 1 2
-0.1588080093917233 0.0 0.8411919906082768 1.954597694087775
      nn:s_oftmax 1 2 3
0.09003057317038046 0.24472847105479764 0.6652409557748218
      nn:s_oftmax 1000 1001 1002
0.09003057317038046 0.24472847105479764 0.6652409557748218
      nn:l_ogSoftmax 1 2 3
-2.4076059644443806 -1.4076059644443804 -0.4076059644443804
      nn:a_rgmax 2 3 r_eshape 1 5 2 9 0 0
2 1
      nn:d_ense (2 3 r_eshape 1.0 2.0 3.0 4.0 5.0 6.0, 3 2 r_eshape 1.0 0.0 0.0 1.0 1.0 -1.0, 10.0 20.0)
14.0 19.0
20.0 19.0
      nn:p_arameters (e_nclose (784 128 r_eshape 0.0, 128 r_eshape 0.0)) c_at e_nclose (128 10 r_eshape 0.0, 10 r_eshape 0.0)
101770
      1.5 2.0 1.0 nn:m_se 1.0 2.0 3.0
1.4166666666666667
      (2 3 r_eshape 2.0 1.0 0.0 0.0 0.0 3.0) nn:c_rossEntropy 1 3
0.25126446043267053
```

The errors, from the `../tests/panic-*.xtl` programs:

```
      nn:s_oftmax 3.0
error[rank]: s_oftmax works along the last axis; a scalar has none
      nn:a_rgmax 2 0 r_eshape 1
error[domain]: a_rgmax of an empty axis, shape 2 0
      nn:d_ense (2 3 r_eshape 1.0, 3 4 r_eshape 1.0, 1.0 2.0 3.0)
error[shape-mismatch]: a bias of shape 3 for a layer of 4 outputs (weights of shape 3 4), which needs shape 4
      nn:d_ense (2 3 r_eshape 1.0, 5 4 r_eshape 1.0, 4 r_eshape 0.0)
error[shape-mismatch]: contracted lengths 3 and 5 differ: shapes 2 3 and 5 4
      1.0 2.0 nn:m_se 1.0 2.0 3.0
error[shape-mismatch]: shapes 2 and 3 differ
      (2 3 r_eshape 0.0) nn:c_rossEntropy 1 2 3
error[shape-mismatch]: labels of shape 3 for logits of shape 2 3: one label for each row, shape 2
      (2 3 r_eshape 0.0) nn:c_rossEntropy 1 4
error[domain]: a label is a class from 1 to 3, got 1 4
```

## Demos

- [`demos/network-shapes.xtl`](../demos/network-shapes.xtl): the
  research's network layer by layer on a small seeded random batch:
  the shape after each layer, the predictions, the scalar loss (near
  log 10, as for a network that has not learned), the 101770
  parameters, and the same logits from `m_lp`.

## Provenance

Written for X_eTaL-tensors from the documented behavior of PyTorch
(`relu`, `sigmoid`, `tanh`, `gelu` with `approximate='tanh'`,
`softmax`, `log_softmax`, `argmax`, `nn.Linear`, `mse_loss`,
`cross_entropy`), the GELU paper's tanh approximation (Hendrycks and
Gimpel), and the research behind this repository (`docs/research.txt`,
section 8, demo 4: neural network shapes), with classes counted from 1
and the bias broadcast by name.
