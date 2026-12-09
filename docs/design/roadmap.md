# Roadmap

The next large feature is automatic differentiation, as the [autograd proposal](autograd.md)
describes. This page lists the stages and their state. Update the state when a stage is
complete.

| Stage                       | Contents                                                                                                       | Complete when                                                                 | State       |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ----------- |
| 1. Kernels                  | `matmul_tn` for weight gradients. A matmul that adds into C. Elementwise operations and SGD on all cores.       | The SD19 step is faster with the current hand-written backward functions.     | Not started |
| 2. Tape core                | Values, parameters, nodes, the backward pass, needs_grad, summary.                                             | The gradients of a chain of two operations match torch.autograd.              | Not started |
| 3. First operations         | linear, relu, add, mul, sigmoid, tanh, cross_entropy, mse, sum, mean, reshape.                                 | Each operation passes a gradient test against torch.                          | Not started |
| 4. Modules and optimizers   | Module trait, Linear, SGD and Adam. MNIST and SD19 use the tape.                                               | Accuracy is the same as now. Epoch time does not increase.                    | Not started |
| 5. Speed                    | Buffer reuse between steps, fused bias and activation, gradient accumulation in matmul.                        | An SD19 epoch is faster than with the hand-written version.                   | Not started |
| 6. Visualization            | `write_dot` output, and a page that draws a recorded tape.                                                     | The graph of any model shows correctly.                                       | Not started |

## Why the kernels come first

In the [SD19 experiment](../experiments/sd19.md), one step takes about 11 ms. The SGD update
of the first layer takes 2.3 ms on one thread. The forward matmul takes 3.6 ms, and its
lower limit is near 3.5 ms. Thus parallel elementwise operations give the largest gain now.
The tape will use the same kernels.

## Known limits

- Elementwise operators do not broadcast and do not check shapes.
- `copy()`, `reshape()` and the elementwise operators do not support strided views.
- Only CPU. Only float types were tested.
