# API reference

These pages come from the docstrings in the source. The documentation build runs
`mojo doc` and then [`docs/gen_api.py`](https://github.com/nico-byte/ember/blob/master/docs/gen_api.py).
To change a page, change the docstring.

| Package                      | Contents                                                       |
| ---------------------------- | -------------------------------------------------------------- |
| [`ember.tensor`](tensor.md)  | `Tensor`, `TensorLayout`.                                      |
| [`ember.interop`](interop.md) | `from_numpy`, `numpy_view`: tensors from NumPy arrays.        |
| [`ember.ops`](ops.md)        | `matmul`, `matmul_nt`, `matmul_into`, `matmul_nt_into`, `relu`, `relu_backward`, `sigmoid`, `tanh`. |
| [`ember.nn`](nn.md)          | `Linear`, `ParamRef`, `cross_entropy`.                         |
| [`ember.optim`](optim.md)    | `Optimizer`, `SGD`, `Adam`.                                    |
| [`ember.autograd`](autograd.md) | `Tape` and the operations on it: `linear`, `relu`, `sigmoid`, `tanh`, `add`, `mul`, `sum`, `mean`, `reshape`, `mse`, `cross_entropy`. In progress. |

The package `ember` exports the most used names. You can write
`from ember import Tensor, matmul, matmul_nt, relu, relu_backward`. Layers and losses
come from `ember.nn`, the optimizer from `ember.optim`.

Names that start with an underscore are internal. They are not on these pages, and they can
change at any time. The same holds for the package `ember.kernels`, which has the compute
kernels that `ember.ops` calls; [How the matmul works](../performance/matmul-design.md)
describes them.
