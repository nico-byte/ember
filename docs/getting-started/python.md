# Use Ember from Python

The package `ember-mojo` gives Python programs the Ember matmul for NumPy arrays.

```sh
pip install ember-mojo
```

```python
import numpy as np
import ember

a = np.random.rand(2048, 2048).astype(np.float32)
b = np.random.rand(2048, 2048).astype(np.float32)
c = ember.matmul(a, b)        # same result as a @ b

w = np.random.rand(1024, 2048).astype(np.float32)
y = ember.matmul_nt(a, w)     # a @ w.T, with no copy of w.T
```

## Functions

| Function          | Result                                                                          |
| ----------------- | ------------------------------------------------------------------------------- |
| `matmul(a, b)`    | `a @ b`, with the shape rules of `numpy.matmul`: 1D, 2D, batches, broadcasting. |
| `matmul_nt(a, b)` | `a @ b.T` for 2D arrays.                                                        |

- Both functions accept float32 and float64 arrays, and lists. Other dtypes cause a
  `TypeError`.
- The result is float64 if an operand is float64. Else it is float32.
- Shapes that do not fit cause a `ValueError`.

## The first import compiles the kernel

The package contains the Mojo source of Ember, not compiled code. The first
`import ember` compiles the kernel for the CPU of your machine. This takes about 4 s.
The compiled file goes into a cache, so later imports are fast. A new version of the package
compiles again.

This method has two advantages:

- The kernel uses the vector instructions of your CPU, for example AVX-512 or NEON.
- One wheel works on all platforms that Mojo supports.

The disadvantage is the size: the `mojo` and `max` packages that contain the compiler need
about 1 GB.

## Copies

The functions read the NumPy arrays in place. They make a copy of an input only when it is
not C-contiguous or does not have the result dtype. The result is always a new array.

## Speed from Python

Best of 5 runs for square float32 matrices on a Ryzen 7 9850X3D, called from Python:

| Size | `ember.matmul` | NumPy (OpenBLAS) |
| ---: | ------------------: | ---------------: |
|  256 |      231 GFLOP/s    |     117 GFLOP/s  |
| 1024 |      746 GFLOP/s    |     520 GFLOP/s  |
| 2048 |     1917 GFLOP/s    |    1577 GFLOP/s  |
| 3000 |     1633 GFLOP/s    |    1660 GFLOP/s  |

The cost of the Python call is small compared with the product.

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon.
- Python 3.10 to 3.14.

## How the package is made

`make wheel` builds the wheel. The build copies the `ember/` Mojo library into the Python
package, next to the bindings in `python/ember/_ext.mojo`. `make test-python` installs
the wheel into a new environment and runs `test/python/`.

The workflow `.github/workflows/python-package.yml` tests the wheel on Linux x86-64,
Linux ARM64 and macOS. A tag `v<version>` that matches the version in `pyproject.toml`
publishes the wheel to PyPI.
