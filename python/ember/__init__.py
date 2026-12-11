"""Ember: matrix products, automatic differentiation and neural network
training on NumPy arrays, written in Mojo.

The first import compiles the Mojo kernel for the CPU of this machine. This
takes a few seconds. Later imports use the compiled file from a cache.

    >>> import numpy as np, ember
    >>> a = np.random.rand(512, 256).astype(np.float32)
    >>> b = np.random.rand(256, 128).astype(np.float32)
    >>> c = ember.matmul(a, b)        # same as a @ b
    >>> w = np.random.rand(10, 256).astype(np.float32)
    >>> y = ember.matmul_nt(a, w)     # same as a @ w.T, w is not copied

Training runs on a tape (see `ember.Tape`):

    >>> model = ember.Sequential(ember.Linear(256, 64), ember.ReLU(), ember.Linear(64, 10))
    >>> opt = ember.Adam(model.parameters(), lr=1e-3)
    >>> tape = ember.Tape()
    >>> loss = ember.cross_entropy(model(tape.input(a)), labels)
    >>> tape.backward(loss)
    >>> opt.step(); opt.zero_grad(); tape.reset()

With a GPU, layers take `device="gpu"`, `ember.Tensor` keeps batches there,
and `ember.capture` records a training step to replay (see `ember.capture`).
"""

from __future__ import annotations

import warnings
from importlib.metadata import PackageNotFoundError, version

import mojo.importer  # noqa: F401  (registers the import hook for .mojo files)
import numpy as np

with warnings.catch_warnings():
    # Python 3.12+ warns that the Mojo types (Tape, Parameter, ...) have no
    # __module__; the bindings cannot set one.
    warnings.filterwarnings("ignore", "builtin type", DeprecationWarning)
    from . import _ext  # compiled from _ext.mojo on the first import
from ._api import *

try:
    __version__ = version("ember-mojo")
except PackageNotFoundError:  # running from a source tree
    __version__ = "0.0.0"

# The names of _api.__all__ are listed too: docs/gen_bindings.py reads this list.
__all__ = [
    "SGD",
    "Adam",
    "Conv2d",
    "Flatten",
    "Linear",
    "MaxPool2d",
    "Module",
    "Parameter",
    "ReLU",
    "Sequential",
    "Sigmoid",
    "StepGraph",
    "Tanh",
    "Tape",
    "Tensor",
    "Value",
    "__version__",
    "capture",
    "conv2d",
    "cross_entropy",
    "get_float32_matmul_precision",
    "gpu_count",
    "linear",
    "matmul",
    "matmul_nt",
    "max_pool2d",
    "mse",
    "relu",
    "relu_",
    "seed",
    "set_float32_matmul_precision",
    "sigmoid",
    "tanh",
]

_FLOAT_TYPES = (np.dtype(np.float32), np.dtype(np.float64))


def _result_dtype(a: np.ndarray, b: np.ndarray) -> np.dtype:
    dtype = np.result_type(a, b)
    if dtype not in _FLOAT_TYPES:
        raise TypeError(
            f"ember supports float32 and float64 arrays, not {a.dtype} and {b.dtype}"
        )
    return dtype


def _gemm(a: np.ndarray, b: np.ndarray, transpose_b: bool) -> np.ndarray:
    """One 2D product. `a` and `b` must be C-contiguous and of one float dtype."""
    m, k = a.shape
    n = b.shape[0] if transpose_b else b.shape[1]
    if k == 0:
        return np.zeros((m, n), dtype=a.dtype)
    out = np.empty((m, n), dtype=a.dtype)
    if out.size:
        _ext.gemm(out, a, b, 1 if transpose_b else 0)
    return out


def _gemm_into(out: np.ndarray, a: np.ndarray, b: np.ndarray) -> None:
    """One 2D product into a C-contiguous slice of an output array."""
    if a.shape[1] == 0:
        out[...] = 0
    elif out.size:
        _ext.gemm(out, np.ascontiguousarray(a), np.ascontiguousarray(b), 0)


def matmul(a, b) -> np.ndarray:
    """Matrix product with the semantics of `numpy.matmul` and `torch.matmul`.

    - 1D @ 1D: dot product, returns a 0-dimensional array.
    - 2D @ 2D: matrix product.
    - 1D @ 2D and 2D @ 1D: the 1D operand becomes a row or a column, and the
      result loses that dimension.
    - N-D: a batch of matrix products. The batch dimensions broadcast.

    Args:
        a: The left operand, with at least 1 dimension.
        b: The right operand, with at least 1 dimension.

    Returns:
        A new array. Its dtype is float64 if an operand is float64, else
        float32.

    Raises:
        TypeError: If the dtypes are not float32 or float64.
        ValueError: If an operand has 0 dimensions or the shapes do not fit.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError("matmul: both arguments need at least 1 dimension")
    dtype = _result_dtype(a, b)
    a = np.ascontiguousarray(a, dtype=dtype)
    b = np.ascontiguousarray(b, dtype=dtype)

    # A 1D operand becomes a matrix, and the result loses that dimension.
    squeeze = []
    if a.ndim == 1:
        a = a[None, :]
        squeeze.append(-2)
    if b.ndim == 1:
        b = b[:, None]
        squeeze.append(-1)
    if a.shape[-1] != b.shape[-2]:
        raise ValueError(
            f"matmul: inner dimensions do not match: {a.shape[-1]} and {b.shape[-2]}"
        )

    if a.ndim == 2 and b.ndim == 2:
        out = _gemm(a, b, transpose_b=False)
    else:
        try:
            batch = np.broadcast_shapes(a.shape[:-2], b.shape[:-2])
        except ValueError:
            raise ValueError(
                f"matmul: cannot broadcast batch dimensions {a.shape[:-2]} and {b.shape[:-2]}"
            ) from None
        m, n = a.shape[-2], b.shape[-1]
        a_full = np.broadcast_to(a, batch + a.shape[-2:])
        b_full = np.broadcast_to(b, batch + b.shape[-2:])
        out = np.empty(batch + (m, n), dtype=dtype)
        for index in np.ndindex(*batch):
            _gemm_into(out[index], a_full[index], b_full[index])

    if len(squeeze) == 2:  # 1D @ 1D, or batches of it
        return out.reshape(out.shape[:-2])
    if squeeze:
        return out.squeeze(squeeze[0])
    return out


def matmul_nt(a, b) -> np.ndarray:
    """Calculate `a @ b.T` for 2D arrays, without a copy of `b.T`.

    Use this function when `b` is stored as [out, in], as a layer weight is.
    The kernel reads `b` in its stored order. `numpy` would need `b.T`, which
    is a strided view that a BLAS library often copies.

    Args:
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].

    Returns:
        A new array with shape [m, n].

    Raises:
        TypeError: If the dtypes are not float32 or float64.
        ValueError: If an operand is not 2D or the `k` dimensions do not match.
    """
    a = np.asarray(a)
    b = np.asarray(b)
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("matmul_nt: both arguments must be 2D")
    if a.shape[1] != b.shape[1]:
        raise ValueError(f"matmul_nt: shapes {a.shape} and {b.shape}.T are not aligned")
    dtype = _result_dtype(a, b)
    return _gemm(
        np.ascontiguousarray(a, dtype=dtype),
        np.ascontiguousarray(b, dtype=dtype),
        transpose_b=True,
    )
