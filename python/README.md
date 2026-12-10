# ember-mojo

Fast matrix products for NumPy arrays. The kernel is
[Ember](https://github.com/nico-byte/ember), a blocked, SIMD-vectorized and parallel matmul
written in [Mojo](https://mojolang.org).

```sh
pip install ember-mojo
```

```python
import numpy as np
import ember

a = np.random.rand(2048, 2048).astype(np.float32)
b = np.random.rand(2048, 2048).astype(np.float32)
c = ember.matmul(a, b)  # same result as a @ b

w = np.random.rand(1024, 2048).astype(np.float32)
y = ember.matmul_nt(a, w)  # a @ w.T, with no copy of w.T
```

## How it works

The package contains the Mojo source of the kernel. The first `import ember` compiles it
for the CPU of your machine, for example with AVX-512 on a recent x86 CPU or NEON on Apple
silicon. This takes a few seconds. Later imports use the compiled file from a cache.

The functions read the NumPy arrays in place and write the result into a new array. There is
no copy when the inputs are C-contiguous and have the result dtype.

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon. These are the
  platforms of the Mojo compiler.
- Python 3.10 to 3.14.
- The `mojo` and `max` packages, about 1 GB. pip installs them as dependencies.

## API

| Function             | Result                                                                   |
| -------------------- | ------------------------------------------------------------------------ |
| `matmul(a, b)`       | `a @ b`, with the shape rules of `numpy.matmul` (1D, 2D, batches, broadcasting). |
| `matmul_nt(a, b)`    | `a @ b.T` for 2D arrays.                                                 |

Both accept float32 and float64 arrays. The result is float64 if an operand is float64.

## Speed

Mean GFLOP/s for square float32 matrices on a Ryzen 7 9850X3D (8 cores, AVX-512):

| Sizes     | Ember | NumPy (OpenBLAS) | PyTorch (MKL) |
| --------- | ----: | ---------------: | ------------: |
| 200-1000  |   590 |              400 |           533 |
| 1000-2400 |  1348 |             1029 |           771 |
| 2400-4000 |  1585 |             1375 |           973 |

The [documentation](https://nico-byte.github.io/ember/) gives the method and more results.

## License

Apache License 2.0. See [LICENSE](https://github.com/nico-byte/ember/blob/master/LICENSE).
