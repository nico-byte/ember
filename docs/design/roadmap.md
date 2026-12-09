# Roadmap

The next large feature is automatic differentiation, as the [autograd proposal](autograd.md)
describes. This page lists the stages and their state. Update the state when a stage is
complete.

| Stage                       | Contents                                                                                                       | Complete when                                                                 | State       |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ----------- |
| 1. Tape core                | `Tape`, `Value`, `Node`, record, accumulate, the backward pass, needs_grad, reset, summary.                     | The gradients of a chain of operations match torch.autograd.                  | Complete    |
| 2. First operations         | linear, relu, add (with bias broadcasting), mul, sigmoid, tanh, cross_entropy, mse, sum, mean, reshape. One file each; `sum` and `mean` share one. | Each operation passes a gradient test against torch.                   | Complete    |
| 3. Kernels                  | `matmul_tn` for weight gradients. A matmul that adds into C. Elementwise operations, SGD and Adam on all cores. A row sum for bias gradients. | The SD19 step is faster with the current hand-written backward functions. | Not started |
| 4. Modules and optimizers   | `Parameter` (value and gradient), Module trait, Linear on the tape, `opt.step()` and `zero_grad()`. MNIST and SD19 use the tape. Then the hand-written backward functions and `step(*grads)` are removed. | Accuracy is the same as now. Epoch time does not increase. | Not started |
| 5. Speed                    | `reset()` reuses the buffers of the last step. Fused bias and activation. Gradient accumulation in matmul.     | An SD19 epoch is faster than with the hand-written version.                   | Not started |
| 6. Visualization            | Kept tensors and totals in `summary()`. `write_dot` output, and a page that draws a recorded tape.             | The graph of any model shows correctly.                                       | Not started |

## Why the operations come before the kernels

Stages 1 and 2 test the design: does each gradient match torch? The current kernels are
correct, so they are sufficient for this. The kernels of stage 3 make the steps faster. Speed
is a condition only from stage 4, when the experiments move to the tape.

In the [SD19 experiment](../experiments/sd19.md), one step takes about 11 ms. The SGD update
of the first layer takes 2.3 ms on one thread. The forward matmul takes 3.6 ms, and its
lower limit is near 3.5 ms. Thus parallel elementwise operations give the largest gain.

## Not planned

- Higher-order derivatives.
- In-place changes to recorded values. This is a rule; there is no version counter.
- Hooks, the GPU, and Python bindings for the tape.

## Known limits

- Elementwise operators do not broadcast and do not check shapes.
- `copy()`, `reshape()` and the elementwise operators do not support strided views.
- Only CPU. Only float types were tested.
