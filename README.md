# Ember 🔥

A small PyTorch-style tensor library written in [Mojo](https://mojolang.org), built around a
blocked, SIMD-vectorized and parallel matmul kernel.

Requires **Mojo 1.2.0** (pinned in `pyproject.toml`) and Linux or macOS. On Windows, use WSL.

## What's in it

- `Tensor[dtype]`: an N-D row-major tensor with elementwise arithmetic, `transpose`, `T()`,
  `reshape`, `slice` views, `from_numpy`, and `Tensor.uninitialized` for outputs a kernel
  fully overwrites.
- `matmul`: follows `torch.matmul` semantics for 1-D, 2-D and batched N-D inputs, including
  broadcasting of batch dimensions.
- `matmul_nt(a, b)`: `a @ b.T` for 2-D tensors, without copying `b.T`. The kernel reads the
  transposed operand while packing, which is how `nn.Linear` applies its `[out, in]` weight.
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

## Experiments

### MNIST

[experiments/mnist/train.mojo](experiments/mnist/train.mojo) trains a 784-128-10 MLP
(Linear, ReLU, Linear) with plain SGD on MNIST.

```sh
make mnist-data   # download MNIST (~11 MB) into data/mnist/
make mnist        # train for 5 epochs, printing loss and test accuracy
```

On a Ryzen 7 9850X3D it reaches about 97.5% test accuracy after 5 epochs and about 98%
after 20, at about 0.2 s per epoch.
[experiments/mnist/train_torch.py](experiments/mnist/train_torch.py) trains the same model in
PyTorch, which takes 0.19 s per epoch and reaches the same accuracy.

### NIST SD19 digits (large matmuls)

[experiments/sd19/train.mojo](experiments/sd19/train.mojo) is the same task at 128 x 128:
handwritten digits from NIST Special Database 19, the source MNIST and EMNIST were cut from.
A 16384-1024-10 MLP with batches of 128 makes the first layer's matmuls 128 x 16384 x 1024.

```sh
make sd19-data   # download by_class.zip (~1 GB) and sample 60,000 / 10,000 digits
make sd19        # train for 5 epochs
```

The test digits come from NIST's test partition (`hsf_4`), so no writer is in both sets.
A sample is used because all ~400k digits at 128 x 128 would need about 26 GB as float32.
Change it with `download.py --train N --test N`, and the model with `-D HIDDEN=n -D BATCH=n`.

After 5 epochs Ember reaches 91.7% test accuracy at 6.1 s per epoch.
[experiments/sd19/train_torch.py](experiments/sd19/train_torch.py) trains the same model in
PyTorch to 91.3% at 12.9 s per epoch.

## How the matmul works

The 2-D kernel follows the BLIS design: C is computed in 5 x 80 tiles (on AVX-512; the tile
is derived from the SIMD width and register count) by a register-blocked micro kernel,
over packed blocks of A and B.

- **Block sizes from the cache.** The K-block depth `kc` and row block `mc` come from the
  analytical model of Low et al., *Analytical Modeling Is Enough for High-Performance BLIS*
  (2016), applied at run time to the L1d/L2 size and associativity the OS reports (Linux
  `sysconf`). Without that information it assumes a 32 KiB 8-way L1d and 512 KiB 8-way L2.
  Override with `-D EMBER_KC=n` / `-D EMBER_MC=n` for experiments.
- **Packing.** A is packed into row-major `mr`-row panels (plain row copies) and B into
  `nr`-column panels, so the micro kernel streams contiguous memory.
- **One parallel region per matmul.** C is split into a grid of near-square blocks, one per
  worker, each with private packing buffers.
- **Worker count by size.** Small products run on the calling thread (a 64 x 64 matmul
  takes ~4 us inline vs ~75 us when waking 8 threads); large ones use one worker per
  logical CPU, which keeps every core equally loaded. Override with `-D EMBER_WORKERS=n`.
- **No zero-fill.** The first K-block overwrites C, so outputs are allocated uninitialized.

## Performance

`make bench` sweeps square float32 matmuls from 200 to 3973 against NumPy and PyTorch and
writes `benchmark_results.svg`. Every library gets fresh random inputs per call and the
faster of one thread per physical or per logical core.

Mean GFLOP/s on a Ryzen 7 9850X3D (Zen 5, 8 cores / 16 threads, AVX-512) under WSL2:

| Sizes     | Ember | NumPy (OpenBLAS) | NumPy (BLIS) | PyTorch (MKL) | zentorch\* |
| --------- | ----: | ---------------: | -----------: | ------------: | ---------: |
| 200-1000  |   590 |              400 |          417 |           533 |        787 |
| 1000-2400 |  1348 |             1029 |         1060 |           771 |       1332 |
| 2400-4000 |  1585 |             1375 |         1179 |           973 |       1549 |

\* zentorch 2.15 (AMD's ZenDNN plugin for PyTorch), run with `ZENDNNL_MATMUL_WEIGHT_CACHE=0`.
With its default settings, `torch.ops.zentorch.zentorch_mm` (and the `torch.compile`
backend) treat B as a constant weight: they repack B *in place* and cache it by address,
so B is modified and a new tensor at a recycled address gives wrong results (5-10 of 20
calls with fresh inputs in our tests). Its default-mode numbers are therefore not
comparable. NumPy-BLIS (conda-forge BLIS 2.1, which does not detect Zen 5, so run with
`BLIS_ARCH_TYPE=skx`) and zentorch were measured with a separate Python harness using the
same method.

Per size, zentorch is clearly faster below about 700, the two trade places between 700 and
2900 (within run-to-run noise of about 10%), and Ember is faster at every size above that.
For small products, zentorch's OpenMP threads spin briefly between calls while Ember's
(from Modular's `max` runtime) sleep and must be woken, which dominates the run time.

The GEMM kernel is adapted from [YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo).
