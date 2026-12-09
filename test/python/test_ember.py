"""Tests for the ember Python package. They compare it with NumPy.

Run them against a built wheel with `make test-python`.
"""

import numpy as np
import pytest

import ember

RNG = np.random.default_rng(42)


def rand(*shape, dtype=np.float32):
    return RNG.standard_normal(shape).astype(dtype)


def tol(dtype):
    if dtype == np.float32:
        return {"rtol": 1e-4, "atol": 1e-4}
    return {"rtol": 1e-10, "atol": 1e-10}


SHAPES = [
    ((3,), (3,)),  # dot product
    ((2, 3), (3, 2)),
    ((3,), (3, 2)),  # 1D @ 2D
    ((2, 3), (3,)),  # 2D @ 1D
    ((67, 129), (129, 45)),  # partial tiles
    ((256, 700), (700, 530)),  # several K blocks, runs in parallel
    ((1000, 64), (64, 7)),  # tall and skinny
    ((2, 3, 4), (4, 2)),  # batch @ matrix
    ((3, 4), (2, 4, 5)),  # matrix @ batch
    ((2, 3, 4), (4,)),  # batch @ vector
    ((2, 1, 3, 4), (5, 4, 6)),  # broadcast batch dimensions
    ((4,), (2, 4, 3)),  # vector @ batch
]


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(("sa", "sb"), SHAPES)
def test_matmul_matches_numpy(sa, sb, dtype):
    a, b = rand(*sa, dtype=dtype), rand(*sb, dtype=dtype)
    got = ember.matmul(a, b)
    want = np.matmul(a, b)
    assert got.shape == want.shape
    assert got.dtype == dtype
    np.testing.assert_allclose(got, want, **tol(dtype))


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("m", "n", "k"), [(1, 1, 1), (7, 37, 21), (67, 129, 300), (128, 1024, 2048)]
)
def test_matmul_nt_matches_numpy(m, n, k, dtype):
    a, b = rand(m, k, dtype=dtype), rand(n, k, dtype=dtype)
    got = ember.matmul_nt(a, b)
    assert got.shape == (m, n)
    np.testing.assert_allclose(got, a @ b.T, **tol(dtype))


def test_matmul_nt_equals_matmul_of_transpose_exactly():
    a, b = rand(67, 300), rand(129, 300)
    np.testing.assert_array_equal(
        ember.matmul_nt(a, b), ember.matmul(a, np.ascontiguousarray(b.T))
    )


def test_non_contiguous_inputs():
    big = rand(300, 400)
    a = big[::2, 10:110]  # strided rows, offset columns
    b = rand(80, 100).T  # transposed view, Fortran order
    np.testing.assert_allclose(ember.matmul(a, b), a @ b, rtol=1e-4, atol=1e-4)


def test_inputs_are_not_changed():
    a, b = rand(50, 60), rand(60, 70)
    a0, b0 = a.copy(), b.copy()
    ember.matmul(a, b)
    ember.matmul_nt(a, b.T.copy())
    np.testing.assert_array_equal(a, a0)
    np.testing.assert_array_equal(b, b0)


def test_mixed_dtypes_give_float64():
    a, b = rand(5, 6), rand(6, 7, dtype=np.float64)
    got = ember.matmul(a, b)
    assert got.dtype == np.float64
    np.testing.assert_allclose(got, a.astype(np.float64) @ b, rtol=1e-6)


def test_lists_are_accepted():
    got = ember.matmul([[1.0, 2.0]], [[3.0], [4.0]])
    np.testing.assert_array_equal(got, [[11.0]])


def test_empty_dimensions():
    assert ember.matmul(rand(0, 5), rand(5, 3)).shape == (0, 3)
    np.testing.assert_array_equal(
        ember.matmul(rand(4, 0), rand(0, 3)), np.zeros((4, 3))
    )
    np.testing.assert_array_equal(
        ember.matmul(rand(2, 4, 0), rand(0, 3)), np.zeros((2, 4, 3))
    )


@pytest.mark.parametrize(
    ("a", "b", "error"),
    [
        (np.ones((2, 3), dtype=np.int64), np.ones((3, 2), dtype=np.int64), TypeError),
        (rand(2, 3), rand(4, 2), ValueError),  # inner dimensions
        (rand(2, 2, 3), rand(3, 3, 2), ValueError),  # batch dimensions
        (np.float32(1.0), rand(3), ValueError),  # 0-dimensional
    ],
)
def test_matmul_errors(a, b, error):
    with pytest.raises(error):
        ember.matmul(a, b)


def test_matmul_nt_errors():
    with pytest.raises(ValueError):
        ember.matmul_nt(rand(3), rand(3, 3))
    with pytest.raises(ValueError):
        ember.matmul_nt(rand(2, 3), rand(4, 5))


def test_version():
    assert ember.__version__ != "0.0.0"
