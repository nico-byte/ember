"""Tensors from NumPy arrays: as a copy, or as a view without a copy."""

from std.memory import unsafe_memcpy
from std.python import Python, PythonObject

from ember.tensor import TensorLayout, Tensor


def from_numpy[dtype: DType](array: PythonObject) raises -> Tensor[dtype]:
    """Create a tensor from a NumPy ndarray (copies the data).

    The array is converted to `dtype` and C order first if needed, then
    copied in one block.

    Parameters:
        dtype: The element type of the tensor.

    Args:
        array: A NumPy array of any dtype and memory order.

    Returns:
        A new tensor that owns a copy of the data.

    Raises:
        An error if NumPy cannot convert the array.
    """
    var np = Python.import_module("numpy")
    var src = np.ascontiguousarray(array, dtype=np.dtype(String(dtype)))
    # `ascontiguousarray` makes a 0-d array 1-d: take the shape from the
    # original array, so a scalar array gives shape [].
    var original = np.asarray(array)
    var shape = List[Int]()
    for i in range(Int(py=original.ndim)):
        shape.append(Int(py=original.shape[i]))

    var tensor = Tensor[dtype](shape)
    unsafe_memcpy(
        dest=tensor.unsafe_ptr(),
        src=src.ctypes.data.unsafe_get_as_pointer[dtype](),
        count=tensor.size,
    )
    return tensor^


def numpy_view[dtype: DType](array: PythonObject) raises -> Tensor[dtype]:
    """A tensor over the memory of a NumPy array, without a copy.

    The view has the array's shape and strides, so it also works for a
    non-contiguous array; kernels that need contiguous memory check
    `layout.strides` themselves. The view keeps the array alive, so it stays
    valid after the array goes out of scope in Python or Mojo.

    Parameters:
        dtype: The element type; it must be the array's dtype.

    Args:
        array: A NumPy array.

    Returns:
        A tensor that reads and writes the array's memory.

    Raises:
        An error if the array's dtype is not `dtype`, or a stride is not a
        whole number of elements.
    """
    if String(array.dtype) != String(dtype):
        raise Error(
            "numpy_view: the array has dtype ",
            String(array.dtype),
            ", not ",
            String(dtype),
        )
    var itemsize = Int(py=array.itemsize)
    var shape = List[Int]()
    var strides = List[Int]()
    for i in range(Int(py=array.ndim)):
        shape.append(Int(py=array.shape[i]))
        var stride = Int(py=array.strides[i])
        if stride % itemsize != 0:
            raise Error(
                "numpy_view: a stride is not a whole number of elements"
            )
        strides.append(stride // itemsize)
    var ptr = array.ctypes.data.unsafe_get_as_pointer[dtype]()
    return Tensor[dtype]._external(
        ptr.unsafe_origin_cast[MutUntrackedOrigin](),
        TensorLayout(shape, strides),
        array,
    )
