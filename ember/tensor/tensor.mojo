"""The `Tensor` type and its `LayoutTensor` shape and stride description.
"""

from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.sys import simd_width_of
from std.algorithm import vectorize
from std.python import Python, PythonObject
import std.random as random

comptime DataPointer[dtype: DType] = MutPointer[
    Scalar[dtype], MutUntrackedOrigin
]
"""Raw storage pointer used by `Tensor`.

Parameters:
    dtype: The element type.
"""


def _row_major_strides(shape: List[Int]) -> List[Int]:
    """Strides of a C-contiguous (row-major) tensor with the given shape."""
    var strides = List[Int](length=len(shape), fill=0)
    var stride = 1
    for i in reversed(range(len(shape))):
        strides[i] = stride
        stride *= shape[i]
    return strides^


struct LayoutTensor(Copyable, Writable):
    """Shape and strides of a tensor."""

    var shape: List[Int]
    """The size of each dimension."""
    var strides: List[Int]
    """The element step between neighbours in each dimension."""

    def __init__(out self, shape: List[Int]):
        """Create a row-major (C-contiguous) layout.

        Args:
            shape: The size of each dimension.
        """
        self.shape = shape.copy()
        self.strides = _row_major_strides(shape)

    def __init__(out self, shape: List[Int], strides: List[Int]):
        """Create a layout with explicit strides.

        Args:
            shape: The size of each dimension.
            strides: The element step in each dimension.
        """
        self.shape = shape.copy()
        self.strides = strides.copy()

    def __init__(out self, shape: Tuple[Int, Int], strides: Tuple[Int, Int]):
        """Create a 2D layout with explicit strides.

        Args:
            shape: The rows and columns.
            strides: The row stride and the column stride.
        """
        self.shape = [shape[0], shape[1]]
        self.strides = [strides[0], strides[1]]

    def __init__(out self, shape: Tuple[Int, Int]):
        """Create a 2D row-major layout.

        Args:
            shape: The rows and columns.
        """
        self.shape = [shape[0], shape[1]]
        self.strides = [shape[1], 1]

    @always_inline
    def __call__(self, indices: List[Int]) -> Int:
        """Flat offset of a multi-dimensional index.

        Args:
            indices: One index for each dimension.

        Returns:
            The offset of the element from the first element.
        """
        var offset = 0
        for d in range(len(indices)):
            offset += indices[d] * self.strides[d]
        return offset

    @always_inline
    def rank(self) -> Int:
        """Number of dimensions.

        Returns:
            The length of `shape`.
        """
        return len(self.shape)

    @always_inline
    def size(self) -> Int:
        """Number of elements.

        Returns:
            The product of all dimensions.
        """
        var total = 1
        for dim in self.shape:
            total *= dim
        return total

    def write_to(self, mut writer: Some[Writer]):
        """Write the shape and the strides as text.

        Args:
            writer: The destination.
        """
        writer.write("Shape: ")
        for dim in self.shape:
            writer.write(dim, " ")
        writer.write("| Strides: ")
        for stride in self.strides:
            writer.write(stride, " ")


struct Tensor[dtype: DType](Copyable):
    """N-dimensional row-major tensor.

    A tensor either owns its storage (freed on destruction, deep-copied on
    `.copy()`) or is a non-owning view created from a raw pointer, e.g. by
    `slice()`. Views must not outlive the tensor they point into.

    Parameters:
        dtype: The element type.
    """

    comptime simd_width = simd_width_of[Self.dtype]()
    """SIMD width of `dtype` on this target, used by vectorized loops."""

    var data: DataPointer[Self.dtype]
    """Pointer to the first element."""
    var size: Int
    """Number of elements."""
    var layout: LayoutTensor
    """Shape and strides."""
    var _owns_data: Bool

    # ===------------------------------------------------------------------=== #
    # Construction and lifecycle
    # ===------------------------------------------------------------------=== #

    def __init__(out self, var layout: LayoutTensor):
        """Allocate a zero-initialized tensor with the given layout.

        Args:
            layout: The shape and strides.
        """
        self.size = layout.size()
        self.layout = layout^
        # Always allocate at least one element so scalar tensors work.
        self.data = unsafe_alloc[Scalar[Self.dtype]](max(self.size, 1))
        unsafe_memset_zero(self.data, max(self.size, 1))
        self._owns_data = True

    def __init__(out self, shape: List[Int]):
        """Allocate a zero-initialized row-major tensor.

        Args:
            shape: The size of each dimension.
        """
        self = Self(LayoutTensor(shape))

    def __init__(out self, *dims: Int):
        """Allocate a zero-initialized row-major tensor, e.g. `Tensor[F32](2, 3)`.

        Args:
            dims: The size of each dimension.
        """
        var shape = List[Int]()
        for dim in dims:
            shape.append(dim)
        self = Self(LayoutTensor(shape))

    def __init__(out self, shape: List[Int], fill: Scalar[Self.dtype]):
        """Allocate a row-major tensor with every element set to one value.

        Args:
            shape: The size of each dimension.
            fill: The value of each element.
        """
        self = Self(shape)
        self.fill(fill)

    def __init__(
        out self,
        data: DataPointer[Self.dtype],
        var layout: LayoutTensor,
        *,
        owned: Bool = False,
    ):
        """Wrap existing memory: a non-owning view by default, or take
        ownership of an `unsafe_alloc` allocation with `owned=True`.

        Args:
            data: Pointer to the first element.
            layout: The shape and strides.
            owned: If True, the tensor frees `data` on destruction.
        """
        self.data = data
        self.size = layout.size()
        self.layout = layout^
        self._owns_data = owned

    def __init__(
        out self, data: DataPointer[Self.dtype], shape: Tuple[Int, Int]
    ):
        """Create a non-owning 2D row-major view over existing memory.

        Args:
            data: Pointer to the first element.
            shape: The rows and columns.
        """
        self = Self(data, LayoutTensor(shape))

    def __init__(out self, *, copy: Self):
        """Deep copy: the result always owns a contiguous copy of the data.

        Args:
            copy: The tensor to copy.
        """
        self.layout = copy.layout.copy()
        self.size = copy.size
        self.data = unsafe_alloc[Scalar[Self.dtype]](max(self.size, 1))
        unsafe_memcpy(dest=self.data, src=copy.data, count=max(self.size, 1))
        self._owns_data = True

    def __deinit__(deinit self):
        """Free the storage if this tensor owns it."""
        if self._owns_data:
            self.data.unsafe_free()

    @staticmethod
    def uninitialized(shape: List[Int]) -> Self:
        """Allocate a tensor without zeroing it; every element must be written
        before it is read. Used for outputs that a kernel fully overwrites.

        Args:
            shape: The size of each dimension.

        Returns:
            A new row-major tensor with undefined contents.
        """
        var layout = LayoutTensor(shape)
        var size = layout.size()
        return Self(
            unsafe_alloc[Scalar[Self.dtype]](max(size, 1)), layout^, owned=True
        )

    @staticmethod
    def scalar(value: Scalar[Self.dtype]) -> Self:
        """Create a 0-dimensional (scalar) tensor.

        Args:
            value: The value of the single element.

        Returns:
            A new tensor with shape [].
        """
        var tensor = Self(List[Int]())
        tensor.data.unsafe_store(0, value)
        return tensor^

    @staticmethod
    def from_numpy(array: PythonObject) raises -> Self:
        """Create a tensor from a NumPy ndarray (copies the data).

        The array is converted to this tensor's dtype and C order first if
        needed, then copied in one block.

        Args:
            array: A NumPy array of any dtype and memory order.

        Returns:
            A new tensor that owns a copy of the data.

        Raises:
            An error if NumPy cannot convert the array.
        """
        var np = Python.import_module("numpy")
        var src = np.ascontiguousarray(
            array, dtype=np.dtype(String(Self.dtype))
        )
        var shape = List[Int]()
        for i in range(Int(py=src.ndim)):
            shape.append(Int(py=src.shape[i]))

        var tensor = Self(shape)
        unsafe_memcpy(
            dest=tensor.data,
            src=src.ctypes.data.unsafe_get_as_pointer[Self.dtype](),
            count=tensor.size,
        )
        return tensor^

    def fill(mut self, value: Scalar[Self.dtype]):
        """Set every element to one value.

        Args:
            value: The new value of each element.
        """
        for i in range(self.size):
            self.data.unsafe_store(i, value)

    def rand(mut self):
        """Fill with uniform random values in [0, 1)."""
        random.rand(self.data, self.size)

    # ===------------------------------------------------------------------=== #
    # Indexing
    # ===------------------------------------------------------------------=== #

    @always_inline
    def rank(self) -> Int:
        """Number of dimensions.

        Returns:
            The length of the shape.
        """
        return self.layout.rank()

    @always_inline
    def shape(self) -> ref[self.layout.shape] List[Int]:
        """The size of each dimension.

        Returns:
            A reference to the shape list.
        """
        return self.layout.shape

    @always_inline
    def slice(self, i: Int, j: Int, rows: Int, cols: Int) -> Self:
        """Non-owning 2D view of `rows x cols` elements starting at (i, j).

        The view keeps the strides of `self`. It must not outlive `self`.

        Args:
            i: The first row.
            j: The first column.
            rows: The number of rows.
            cols: The number of columns.

        Returns:
            A view into the memory of `self`.
        """
        var offset = self.layout([i, j])
        return Self(
            self.data.unsafe_offset(offset),
            LayoutTensor(
                (rows, cols), (self.layout.strides[0], self.layout.strides[1])
            ),
        )

    def __getitem__(self, *indices: Int) -> Scalar[Self.dtype]:
        """Read one element, e.g. `t[i, j]`.

        Args:
            indices: One index for each dimension.

        Returns:
            The element value.
        """
        var offset = 0
        for i in range(len(indices)):
            offset += indices[i] * self.layout.strides[i]
        return self.data.unsafe_load(offset)

    def __setitem__(mut self, *indices: Int, val: Scalar[Self.dtype]):
        """Write one element, e.g. `t[i, j] = v`.

        Args:
            indices: One index for each dimension.
            val: The new value.
        """
        var offset = 0
        for i in range(len(indices)):
            offset += indices[i] * self.layout.strides[i]
        self.data.unsafe_store(offset, val)

    def __len__(self) -> Int:
        """Number of elements.

        Returns:
            The total element count, as `size`.
        """
        return self.size

    def item(self) -> Scalar[Self.dtype]:
        """Value of a single-element tensor.

        Prints a warning if the tensor has more than one element.

        Returns:
            The first element.
        """
        if self.size != 1:
            print(
                "Warning: item() called on a tensor with", self.size, "elements"
            )
        return self.data.unsafe_load(0)

    # ===------------------------------------------------------------------=== #
    # Comparison
    # ===------------------------------------------------------------------=== #

    def __eq__(self, rhs: Self) -> Bool:
        """Compare shapes and all elements exactly.

        Args:
            rhs: The other tensor.

        Returns:
            True if the shapes and all elements are equal.
        """
        if self.layout.shape != rhs.layout.shape:
            return False
        for i in range(self.size):
            if self.data.unsafe_load(i) != rhs.data.unsafe_load(i):
                return False
        return True

    def __ne__(self, rhs: Self) -> Bool:
        """Negation of `__eq__`.

        Args:
            rhs: The other tensor.

        Returns:
            True if the shapes or any elements differ.
        """
        return not self == rhs

    # ===------------------------------------------------------------------=== #
    # Elementwise arithmetic
    # ===------------------------------------------------------------------=== #

    @always_inline
    def _binary[
        op: def[w: Int](SIMD[Self.dtype, w], SIMD[Self.dtype, w]) thin -> SIMD[
            Self.dtype, w
        ]
    ](self, rhs: Self) -> Self:
        var out = Self(self.layout.shape)

        def body[w: Int](i: Int) {mut out, imm self, imm rhs}:
            out.data.unsafe_store(
                i,
                op[w](
                    self.data.unsafe_load[width=w](i),
                    rhs.data.unsafe_load[width=w](i),
                ),
            )

        vectorize[Self.simd_width](self.size, body)
        return out^

    @always_inline
    def _binary_scalar[
        op: def[w: Int](SIMD[Self.dtype, w], SIMD[Self.dtype, w]) thin -> SIMD[
            Self.dtype, w
        ]
    ](self, rhs: Scalar[Self.dtype]) -> Self:
        var out = Self(self.layout.shape)

        def body[w: Int](i: Int) {mut out, imm self, imm rhs}:
            out.data.unsafe_store(
                i,
                op[w](
                    self.data.unsafe_load[width=w](i), SIMD[Self.dtype, w](rhs)
                ),
            )

        vectorize[Self.simd_width](self.size, body)
        return out^

    def __add__(self, rhs: Self) -> Self:
        """Add elementwise. Both tensors must have the same number of
        elements; there is no broadcasting.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary[_add[Self.dtype, ...]](rhs)

    def __sub__(self, rhs: Self) -> Self:
        """Subtract elementwise. Both tensors must have the same number of
        elements; there is no broadcasting.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary[_sub[Self.dtype, ...]](rhs)

    def __mul__(self, rhs: Self) -> Self:
        """Multiply elementwise. Both tensors must have the same number of
        elements; there is no broadcasting.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary[_mul[Self.dtype, ...]](rhs)

    def __truediv__(self, rhs: Self) -> Self:
        """Divide elementwise. Both tensors must have the same number of
        elements; there is no broadcasting.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary[_div[Self.dtype, ...]](rhs)

    def __pow__(self, rhs: Self) -> Self:
        """Raise to the power of elementwise. Both tensors must have the same number of
        elements; there is no broadcasting.

        Args:
            rhs: The right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary[_pow[Self.dtype, ...]](rhs)

    def __add__(self, rhs: Scalar[Self.dtype]) -> Self:
        """Add each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary_scalar[_add[Self.dtype, ...]](rhs)

    def __sub__(self, rhs: Scalar[Self.dtype]) -> Self:
        """Subtract each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary_scalar[_sub[Self.dtype, ...]](rhs)

    def __mul__(self, rhs: Scalar[Self.dtype]) -> Self:
        """Multiply each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary_scalar[_mul[Self.dtype, ...]](rhs)

    def __truediv__(self, rhs: Scalar[Self.dtype]) -> Self:
        """Divide each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary_scalar[_div[Self.dtype, ...]](rhs)

    def __pow__(self, rhs: Scalar[Self.dtype]) -> Self:
        """Raise to the power of each element and one scalar.

        Args:
            rhs: The scalar right operand.

        Returns:
            A new tensor with the shape of `self`.
        """
        return self._binary_scalar[_pow[Self.dtype, ...]](rhs)

    # ===------------------------------------------------------------------=== #
    # Shape manipulation
    # ===------------------------------------------------------------------=== #

    def reshape(self, shape: List[Int]) raises -> Self:
        """Return a contiguous copy with a new shape of the same size.

        Args:
            shape: The new size of each dimension.

        Returns:
            A new tensor that owns a copy of the data.

        Raises:
            An error if the new shape has a different number of elements.
        """
        var result = Self(shape)
        if result.size != self.size:
            raise Error(
                "reshape: cannot reshape ",
                self.size,
                " elements into a tensor of ",
                result.size,
            )
        unsafe_memcpy(dest=result.data, src=self.data, count=self.size)
        return result^

    def T(self) raises -> Self:
        """Transpose of a 2D tensor, returned as a contiguous tensor.

        Returns:
            A new tensor that owns the transposed data.

        Raises:
            An error if the tensor is not 2D.
        """
        if self.rank() != 2:
            raise Error("T() is only defined for 2D tensors")
        return self.transpose(0, 1)

    def transpose(self, axis1: Int, axis2: Int) raises -> Self:
        """Swap two axes, returning a contiguous (row-major) tensor.

        Args:
            axis1: The first axis.
            axis2: The second axis.

        Returns:
            A new tensor that owns the data in the new order.

        Raises:
            An error if an axis is out of range.
        """
        var rank = self.rank()
        if axis1 < 0 or axis1 >= rank or axis2 < 0 or axis2 >= rank:
            raise Error("transpose: axes out of range for rank ", rank)

        var new_shape = self.layout.shape.copy()
        new_shape[axis1] = self.layout.shape[axis2]
        new_shape[axis2] = self.layout.shape[axis1]

        # Strides to read `self` in the order of the transposed tensor.
        var src_strides = self.layout.strides.copy()
        src_strides[axis1] = self.layout.strides[axis2]
        src_strides[axis2] = self.layout.strides[axis1]

        var result = Self(new_shape)
        if result.size == 0:
            return result^
        if rank == 2:
            _transpose_2d(
                result.data,
                self.data,
                new_shape[0],
                new_shape[1],
                src_strides[0],
                src_strides[1],
            )
            return result^

        # Walk the output in order, stepping the source offset like an
        # odometer instead of recomputing it from the flat index.
        var index = List[Int](length=rank, fill=0)
        var src = 0
        for flat in range(result.size):
            result.data.unsafe_store(flat, self.data.unsafe_load(src))
            var d = rank - 1
            while d >= 0:
                index[d] += 1
                src += src_strides[d]
                if index[d] < new_shape[d]:
                    break
                src -= index[d] * src_strides[d]
                index[d] = 0
                d -= 1
        return result^


comptime _TRANSPOSE_TILE = 32


def _transpose_2d[
    dtype: DType
](
    dst: DataPointer[dtype],
    src: DataPointer[dtype],
    rows: Int,
    cols: Int,
    src_row_stride: Int,
    src_col_stride: Int,
):
    """Write dst[i, j] = src[i * src_row_stride + j * src_col_stride].

    `dst` is a contiguous rows x cols block. Works in square tiles so both the
    reads and the writes stay within a few cache lines.
    """
    for i0 in range(0, rows, _TRANSPOSE_TILE):
        var i_end = min(i0 + _TRANSPOSE_TILE, rows)
        for j0 in range(0, cols, _TRANSPOSE_TILE):
            var j_end = min(j0 + _TRANSPOSE_TILE, cols)
            for i in range(i0, i_end):
                var out_row = dst.unsafe_offset(i * cols)
                var base = i * src_row_stride
                for j in range(j0, j_end):
                    out_row.unsafe_store(
                        j, src.unsafe_load(base + j * src_col_stride)
                    )


# ===----------------------------------------------------------------------=== #
# Elementwise kernels
# ===----------------------------------------------------------------------=== #


@always_inline
def _add[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a + b


@always_inline
def _sub[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a - b


@always_inline
def _mul[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a * b


@always_inline
def _div[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a / b


@always_inline
def _pow[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a**b
