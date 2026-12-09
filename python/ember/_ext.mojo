"""Python bindings for Ember: 2D matrix products on NumPy arrays, no copies.

The Python package `ember` checks shapes, dtypes and memory order, makes
the output array, and calls `gemm` for each 2D product. `gemm` wraps the
memory of the NumPy arrays in non-owning tensors and runs the Ember kernel.
"""

from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from ember import Tensor, matmul_into, matmul_nt_into


@export
def PyInit__ext() abi("C") -> PythonObject:
    """Create the `_ext` Python module.

    Returns:
        The module object.
    """
    try:
        var m = PythonModuleBuilder("_ext")
        m.def_function[gemm](
            "gemm",
            docstring=(
                "gemm(result, a, b, transpose_b): write a @ b (or a @ b.T)"
                " into result. All three must be C-contiguous 2D arrays of one dtype,"
                " float32 or float64."
            ),
        )
        return m.finalize()
    except e:
        abort(String("ember: cannot create the _ext module: ", e))


def _view[
    dtype: DType
](array: PythonObject, rows: Int, cols: Int) raises -> Tensor[dtype]:
    """Non-owning 2D tensor over the memory of a C-contiguous NumPy array."""
    var ptr = array.ctypes.data.unsafe_get_as_pointer[dtype]()
    return Tensor[dtype](
        ptr.unsafe_origin_cast[MutUntrackedOrigin](), (rows, cols)
    )


def _gemm[
    dtype: DType
](
    result: PythonObject, a: PythonObject, b: PythonObject, transpose_b: Bool
) raises:
    var m = Int(py=a.shape[0])
    var k = Int(py=a.shape[1])
    var n = Int(py=result.shape[1])
    var c = _view[dtype](result, m, n)
    if transpose_b:
        matmul_nt_into(c, _view[dtype](a, m, k), _view[dtype](b, n, k))
    else:
        matmul_into(c, _view[dtype](a, m, k), _view[dtype](b, k, n))


def gemm(
    result: PythonObject,
    a: PythonObject,
    b: PythonObject,
    transpose_b: PythonObject,
) raises -> PythonObject:
    """Write `a @ b`, or `a @ b.T`, into `result`.

    Args:
        result: The output array, C-contiguous, shape [m, n].
        a: The left operand, C-contiguous, shape [m, k].
        b: The right operand, C-contiguous, shape [k, n] or [n, k].
        transpose_b: If true, calculate `a @ b.T`.

    Returns:
        None.

    Raises:
        An error if the dtype is not float32 or float64, or the shapes do not
        fit.
    """
    var dtype = String(result.dtype)
    var nt = Int(py=transpose_b) != 0
    if dtype == "float32":
        _gemm[DType.float32](result, a, b, nt)
    elif dtype == "float64":
        _gemm[DType.float64](result, a, b, nt)
    else:
        raise Error("ember: unsupported dtype " + dtype)
    return PythonObject(None)
