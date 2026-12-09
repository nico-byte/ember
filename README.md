# Ember 🔥

A small PyTorch-style tensor library written in [Mojo](https://mojolang.org), built around a
blocked, SIMD-vectorized and parallel matmul kernel.

**Documentation: [nico-byte.github.io/mojo-torch](https://nico-byte.github.io/mojo-torch/)**

Requires **Mojo 1.2.0** (pinned in `pyproject.toml`) and Linux or macOS. On Windows, use WSL.

## What's in it

- `Tensor[dtype]`: an N-D row-major tensor with elementwise arithmetic, transposes, reshapes,
  2D views and `from_numpy`.
- `matmul` with `torch.matmul` semantics (1-D, 2-D, batched, broadcasting), and `matmul_nt`
  for `a @ b.T` without copying `b.T`.
- `nn.Linear`, `relu` and `nn.cross_entropy`, with backward functions and an SGD update.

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
make test         # compare matmul, layers and gradients against torch
make run          # matmul timings vs numpy/torch, plus a Linear demo
make bench        # GFLOP/s sweep, written to benchmark_results.svg
make mnist-data && make mnist
make sd19-data && make sd19
make docs-serve   # this documentation at http://127.0.0.1:8000
```

## Performance

Mean GFLOP/s for square float32 matmuls on a Ryzen 7 9850X3D (Zen 5, 8 cores, AVX-512):

| Sizes     | Ember | NumPy (OpenBLAS) | NumPy (BLIS) | PyTorch (MKL) |
| --------- | ----: | ---------------: | -----------: | ------------: |
| 200-1000  |   590 |              400 |          417 |           533 |
| 1000-2400 |  1348 |             1029 |         1060 |           771 |
| 2400-4000 |  1585 |             1375 |         1179 |           973 |

A 16384-1024-10 MLP on 128 x 128 NIST SD19 digits trains at 5.2 s per epoch with Ember and
12.9 s with PyTorch. See [Benchmarks](https://nico-byte.github.io/mojo-torch/performance/benchmarks/)
for the method and a comparison with zentorch, and
[How the matmul works](https://nico-byte.github.io/mojo-torch/performance/matmul-design/)
for the kernel.

The GEMM kernel is adapted from [YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo).
