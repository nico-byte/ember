# Ember 🔥

A small PyTorch-style tensor library written in [Mojo](https://mojolang.org), built around a
blocked, SIMD-vectorized and parallel matmul kernel.

Requires **Mojo 1.2.0** (pinned in `pyproject.toml`) and Linux or macOS. On Windows, use WSL.

## What's in it

- `Tensor[dtype]`: an N-D row-major tensor with elementwise arithmetic, `transpose`, `T()`,
  `reshape`, `slice` views, and `from_numpy`.
- `matmul`: follows `torch.matmul` semantics for 1-D, 2-D and batched N-D inputs, including
  broadcasting of batch dimensions.
- `relu` and `relu_backward`.
- `nn.Linear`: forward and backward passes, matching the `torch.nn.Linear` layout, plus an
  SGD update (`sgd_step`).
- `nn.cross_entropy`: mean softmax cross-entropy and its gradient, matching
  `torch.nn.functional.cross_entropy`.

```mojo
from ember import Tensor, matmul
from ember.nn import Linear

def main() raises:
    var a = Tensor[DType.float32](64, 128)
    var b = Tensor[DType.float32](128, 32)
    a.rand()
    b.rand()
    var c = matmul(a, b)  # [64, 32]

    var layer = Linear[DType.float32](128, 10)
    var y = layer.forward(a)  # [64, 10]
```

## Usage

```sh
uv sync
make test    # compare matmul, layers and gradients against torch
make run     # matmul timings vs numpy/torch, plus a Linear demo
make bench   # GFLOP/s sweep, written to benchmark_results.svg
make format
```

## Example: MNIST

[examples/mnist/train.mojo](examples/mnist/train.mojo) trains a 784-128-10 MLP
(Linear, ReLU, Linear) with plain SGD on MNIST.

```sh
make mnist-data   # download MNIST (~11 MB) into data/mnist/
make mnist        # train for 5 epochs, printing loss and test accuracy
```

On a Ryzen 7 9850X3D it reaches about 97.5% test accuracy after 5 epochs and about 98%
after 20, at 0.22 s per epoch. [examples/mnist/train_torch.py](examples/mnist/train_torch.py)
trains the same model in PyTorch, which takes 0.19 s per epoch and reaches the same accuracy.

The GEMM kernel is adapted from [YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo).
