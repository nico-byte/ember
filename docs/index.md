# Ember

Ember is a small PyTorch-style tensor library in [Mojo](https://mojolang.org). Its center
is a blocked, SIMD-vectorized and parallel matrix multiplication. On the benchmark
machine, its mean speed is higher than NumPy (OpenBLAS) and PyTorch (MKL) in each size range
of the test.

```mojo
--8<-- "docs/snippets/quickstart.mojo:matmul"
```

## What Ember contains

- **`Tensor[dtype]`**: an N-dimensional row-major tensor with elementwise arithmetic,
  transposes, reshapes, 2D views and a copy from NumPy.
- **`matmul`**: matrix products with the semantics of `torch.matmul`, including
  batches and broadcasting.
- **`matmul_nt`**: `a @ b.T` without a copy of `b.T`.
- **`autograd.Tape`**: reverse-mode automatic differentiation. The forward pass records each
  operation on a tape. `tape.backward(loss)` runs the backward functions in reverse order.
- **`nn.Linear`, `nn.Module`**: layers and models whose parameters the tape trains.
- **`optim.SGD`, `optim.Adam`**: optimizers that update the parameters of the layers.

The [autograd design](autograd/design.md) describes how the tape works, and the
[training guide](guide/training.md) shows a complete training step.

## Headline numbers

Mean GFLOP/s for square float32 matrices on a Ryzen 7 9850X3D (8 cores, AVX-512):

| Sizes     | Ember | NumPy (OpenBLAS) | PyTorch (MKL) |
| --------- | ----: | ---------------: | ------------: |
| 200-1000  |   590 |              400 |           533 |
| 1000-2400 |  1348 |             1029 |           771 |
| 2400-4000 |  1585 |             1375 |           973 |

The [benchmarks page](performance/benchmarks.md) gives the method, more libraries and the
full curve. A 16384-1024-10 network on [NIST SD19 digits](experiments/sd19.md) trains in
4.1 s per epoch in 1.4 GB with Ember, and in 13.4 s in 1.7 GB with PyTorch.

## Where to go next

<div class="grid cards" markdown>

- **[Install](getting-started/install.md)**: get Mojo 1.2 and run the tests.
- **[Quickstart](getting-started/quickstart.md)**: tensors, matmul and a layer in five minutes.
- **[How the matmul works](performance/matmul-design.md)**: tiles, packing, caches, threads.
- **[API reference](reference/index.md)**: every public type and function.

</div>
