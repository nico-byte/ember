# Roadmap

Ember added automatic differentiation in six stages, as the [autograd design](autograd.md)
describes. All six are complete. This page lists the stages and what each one showed.

| Stage                       | Contents                                                                                                       | Complete when                                                                 | State       |
| --------------------------- | -------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------- | ----------- |
| 1. Tape core                | `Tape`, `Value`, `Node`, record, accumulate, the backward pass, needs_grad, reset, summary.                     | The gradients of a chain of operations match torch.autograd.                  | Complete    |
| 2. First operations         | linear, relu, add (with bias broadcasting), mul, sigmoid, tanh, cross_entropy, mse, sum, mean, reshape. One file each; `sum` and `mean` share one. | Each operation passes a gradient test against torch.                   | Complete    |
| 3. Kernels                  | `matmul_tn` for weight gradients. A matmul that adds into C. Elementwise operations, SGD and Adam on all cores. A row sum for bias gradients. | The SD19 step is faster with the current hand-written backward functions. | Complete, see below |
| 4. Modules and optimizers   | `Parameter` (value and gradient), Module trait, Linear on the tape, `opt.step()` and `zero_grad()`. MNIST and SD19 use the tape. Then the hand-written backward functions and `step(*grads)` are removed. | Accuracy is the same as now. Epoch time does not increase. | Complete, see below |
| 5. Speed                    | Measure where a tape step spends its time. A thread grid for the matmul that balances the blocks and packs less. | An SD19 epoch is faster than with the hand-written version.                   | Complete, see below |
| 6. Visualization            | Kept tensors and totals in `summary()`. `write_dot` output, and a page that draws a recorded tape.             | The graph of any model shows correctly.                                       | Complete, see below |

## Why the operations come before the kernels

Stages 1 and 2 test the design: does each gradient match torch? The current kernels are
correct, so they are sufficient for this. The kernels of stage 3 make the steps faster. Speed
is a condition only from stage 4, when the experiments move to the tape.

## What stage 3 showed

The kernels are in: `matmul_tn`, the `accumulate` option of the `_into` forms, and elementwise,
SGD and Adam loops on all cores. In an A/B test with three epochs of SD19 (two rounds), the
epochs took 4.6 to 5.2 s, against 4.9 to 5.0 s before. Loss and accuracy were the same in
every epoch.

The gain is small because the step is limited by memory bandwidth, not by the number of
threads. The SGD update moves 200 MB for each step. A fused update, W += (−lr · dy)ᵀ x in
one accumulating GEMM, does not write the gradient. In a benchmark it decreases the weight
gradient and the update from 6.2 ms to 3.6 ms. It only works for plain SGD, and the optimizer
would no longer see the gradient. Thus Ember does not use it: see below and the
[SD19 page](../experiments/sd19.md#where-the-time-goes).

## What stage 4 showed

MNIST and SD19 train on the tape. The hand-written `Linear.backward`, `backward_params` and
`step(*grads)` are removed. In an A/B test against the hand-written version, loss and test
accuracy were the same in every epoch of both experiments. The epoch times:

| Experiment | Hand-written      | Tape              |
| ---------- | ----------------: | ----------------: |
| MNIST      | 0.15 to 0.17 s    | 0.15 to 0.16 s    |
| SD19       | 4.7 to 5.7 s      | 4.9 to 5.3 s      |

At first, the MNIST epoch took 0.19 s on the tape. A step takes about 160 µs, so fixed costs
count. `linear` adds the bias row by row with `binary`, and `parallel_vectorize` asked for
the number of cores before it checked the size. Small loops now return before that call.

## What stage 5 showed

The plan for this stage was to reuse the buffers of the last step in `reset()` and to fuse
the bias and the activation. A profile of one step showed that this cannot help:

| Step  | Kernels alone | Tape step | Overhead of the tape |
| ----- | ------------: | --------: | -------------------: |
| MNIST | 132 µs        | 142 µs    | about 5 µs, with the 5 µs SGD step excluded |
| SD19  | 10.1 ms       | 10.1 ms   | `reset()` takes 4 µs |

The time is in the matmuls. The forward matmul of SD19 ran at 1180 GFLOP/s, against 1640
GFLOP/s for a square product with the same number of operations. Its thread grid was the
cause: 4 x 4 blocks for 13 column panels, and each column of the weight packed four times.
The new grid rule estimates the time of each grid and picks 1 x 13 for this product. The
[matmul design](../performance/matmul-design.md) describes the rule.

The SD19 epochs in an A/B test, three rounds of three epochs:

| Version                  | Median epoch | Mean epoch |
| ------------------------ | -----------: | ---------: |
| Hand-written (`88deeec`) | 5.06 s       | 5.05 s     |
| Tape, old grid           | 5.09 s       | 5.27 s     |
| Tape, new grid           | 4.70 s       | 4.83 s     |

Loss and accuracy were the same in every epoch: the grid changes which thread calculates a
block, not the order of the sums. Buffer reuse and the fused bias and activation are not
done. They would save at most the few microseconds of overhead above.

## What stage 6 showed

`summary()` gives the kept values and three totals, `write_dot` writes Graphviz, and
`write_json` writes a file for the [tape viewer](../guide/visualize.md). Each operation now
names the values its backward function reads. A test compares the summary of a small network
with its exact text, and checks the DOT and JSON output.

The viewer was checked with the SD19 tape and with a graph that has a skip connection, a
layer used twice and long names. An edge that skips columns arcs above the rows, so it does
not run behind the boxes between its ends.

Two bugs came up while writing the snippet and the tests. Both are the same problem: the
tape holds views, and Mojo frees a value after its last use.

- A script that records one step and does not use the model after it frees the parameters
  before the backward pass writes their gradients. Tensor memory is now reference-counted:
  views, slices, NumPy views and `ParamRef`s keep it alive, so the tape keeps everything it
  recorded. `unsafe_ptr()` returns a pointer that carries the tensor's origin, so Mojo keeps
  the tensor alive while the pointer is used, and the kernels take pointers of any origin.
- A test from stage 1 wrote to a tensor after its last use. It corrupted the heap silently,
  because each test file runs in its own process. All test files now pass in one process too.

## Not planned

- Higher-order derivatives.
- In-place changes to recorded values. This is a rule; there is no version counter.
- Hooks, the GPU, and Python bindings for the tape.
- A fused SGD update in the weight-gradient GEMM. It is faster, but only for plain SGD, and it
  goes around the `Optimizer` interface. All optimizers get the gradient.

## Known limits

- Elementwise operators do not broadcast and do not check shapes.
- `copy()`, `reshape()` and the elementwise operators do not support strided views.
- Only CPU. Only float types were tested.
