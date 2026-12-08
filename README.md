# mojo-torch

A small PyTorch-style tensor library written in [Mojo](https://mojolang.org), built around a
blocked, SIMD-vectorized and parallel matmul kernel.

Requires **Mojo 1.2.0** (pinned in `pyproject.toml`) and Linux or macOS. On Windows, use WSL.

## What's in it

- `Tensor[dtype]`: an N-D row-major tensor with elementwise arithmetic, `transpose`, `T()`,
  `reshape`, `slice` views, and `from_numpy`.
- `matmul`: follows `torch.matmul` semantics for 1-D, 2-D and batched N-D inputs, including
  broadcasting of batch dimensions.
- `relu` and `relu_backward`.
- `nn.Linear`: forward and backward passes, matching the `torch.nn.Linear` layout.

```mojo
from mojo_torch import Tensor, matmul
from mojo_torch.nn import Linear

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
make test    # compare matmul against torch.matmul
make run     # matmul timings vs numpy/torch, plus a Linear demo
make bench   # GFLOP/s sweep, written to benchmark_results.svg
make format
```

The GEMM kernel is adapted from [YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo).
