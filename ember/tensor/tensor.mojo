from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.sys import simd_width_of
from std.algorithm import vectorize
from std.python import Python, PythonObject
import std.random as random

comptime DataPointer[dtype: DType] = MutPointer[
    Scalar[dtype], MutUntrackedOrigin
]
"""Raw storage pointer used by `Tensor`."""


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
    var strides: List[Int]

    def __init__(out self, shape: List[Int]):
        self.shape = shape.copy()
        self.strides = _row_major_strides(shape)

    def __init__(out self, shape: List[Int], strides: List[Int]):
        self.shape = shape.copy()
        self.strides = strides.copy()

    def __init__(out self, shape: Tuple[Int, Int], strides: Tuple[Int, Int]):
        self.shape = [shape[0], shape[1]]
        self.strides = [strides[0], strides[1]]

    def __init__(out self, shape: Tuple[Int, Int]):
        self.shape = [shape[0], shape[1]]
        self.strides = [shape[1], 1]

    @always_inline
    def __call__(self, indices: List[Int]) -> Int:
        """Flat offset of a multi-dimensional index."""
        var offset = 0
        for d in range(len(indices)):
            offset += indices[d] * self.strides[d]
        return offset

    @always_inline
    def rank(self) -> Int:
        return len(self.shape)

    @always_inline
    def size(self) -> Int:
        var total = 1
        for dim in self.shape:
            total *= dim
        return total

    def write_to(self, mut writer: Some[Writer]):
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
    """

    comptime simd_width = simd_width_of[Self.dtype]()

    var data: DataPointer[Self.dtype]
    var size: Int
    var layout: LayoutTensor
    var _owns_data: Bool

    # ===------------------------------------------------------------------=== #
    # Construction and lifecycle
    # ===------------------------------------------------------------------=== #

    def __init__(out self, var layout: LayoutTensor):
        """Allocate a zero-initialized tensor with the given layout."""
        self.size = layout.size()
        self.layout = layout^
        # Always allocate at least one element so scalar tensors work.
        self.data = unsafe_alloc[Scalar[Self.dtype]](max(self.size, 1))
        unsafe_memset_zero(self.data, max(self.size, 1))
        self._owns_data = True

    def __init__(out self, shape: List[Int]):
        self = Self(LayoutTensor(shape))

    def __init__(out self, *dims: Int):
        var shape = List[Int]()
        for dim in dims:
            shape.append(dim)
        self = Self(LayoutTensor(shape))

    def __init__(out self, shape: List[Int], fill: Scalar[Self.dtype]):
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
        ownership of an `unsafe_alloc` allocation with `owned=True`."""
        self.data = data
        self.size = layout.size()
        self.layout = layout^
        self._owns_data = owned

    def __init__(
        out self, data: DataPointer[Self.dtype], shape: Tuple[Int, Int]
    ):
        """Create a non-owning 2D row-major view over existing memory."""
        self = Self(data, LayoutTensor(shape))

    def __init__(out self, *, copy: Self):
        """Deep copy: the result always owns a contiguous copy of the data."""
        self.layout = copy.layout.copy()
        self.size = copy.size
        self.data = unsafe_alloc[Scalar[Self.dtype]](max(self.size, 1))
        unsafe_memcpy(dest=self.data, src=copy.data, count=max(self.size, 1))
        self._owns_data = True

    def __deinit__(deinit self):
        if self._owns_data:
            self.data.unsafe_free()

    @staticmethod
    def uninitialized(shape: List[Int]) -> Self:
        """Allocate a tensor without zeroing it; every element must be written
        before it is read. Used for outputs that a kernel fully overwrites.
        """
        var layout = LayoutTensor(shape)
        var size = layout.size()
        return Self(
            unsafe_alloc[Scalar[Self.dtype]](max(size, 1)), layout^, owned=True
        )

    @staticmethod
    def scalar(value: Scalar[Self.dtype]) -> Self:
        """Create a 0-dimensional (scalar) tensor."""
        var tensor = Self(List[Int]())
        tensor.data.unsafe_store(0, value)
        return tensor^

    @staticmethod
    def from_numpy(array: PythonObject) raises -> Self:
        """Create a tensor from a NumPy ndarray (copies the data).

        The array is converted to this tensor's dtype and C order first if
        needed, then copied in one block.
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
        return self.layout.rank()

    @always_inline
    def shape(self) -> ref[self.layout.shape] List[Int]:
        return self.layout.shape

    @always_inline
    def slice(self, i: Int, j: Int, rows: Int, cols: Int) -> Self:
        """Non-owning 2D view of `rows x cols` elements starting at (i, j)."""
        var offset = self.layout([i, j])
        return Self(
            self.data.unsafe_offset(offset),
            LayoutTensor(
                (rows, cols), (self.layout.strides[0], self.layout.strides[1])
            ),
        )

    def __getitem__(self, *indices: Int) -> Scalar[Self.dtype]:
        var offset = 0
        for i in range(len(indices)):
            offset += indices[i] * self.layout.strides[i]
        return self.data.unsafe_load(offset)

    def __setitem__(mut self, *indices: Int, val: Scalar[Self.dtype]):
        var offset = 0
        for i in range(len(indices)):
            offset += indices[i] * self.layout.strides[i]
        self.data.unsafe_store(offset, val)

    def __len__(self) -> Int:
        return self.size

    def item(self) -> Scalar[Self.dtype]:
        """Value of a single-element tensor."""
        if self.size != 1:
            print(
                "Warning: item() called on a tensor with", self.size, "elements"
            )
        return self.data.unsafe_load(0)

    # ===------------------------------------------------------------------=== #
    # Comparison
    # ===------------------------------------------------------------------=== #

    def __eq__(self, rhs: Self) -> Bool:
        if self.layout.shape != rhs.layout.shape:
            return False
        for i in range(self.size):
            if self.data.unsafe_load(i) != rhs.data.unsafe_load(i):
                return False
        return True

    def __ne__(self, rhs: Self) -> Bool:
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
        return self._binary[_add[Self.dtype, ...]](rhs)

    def __sub__(self, rhs: Self) -> Self:
        return self._binary[_sub[Self.dtype, ...]](rhs)

    def __mul__(self, rhs: Self) -> Self:
        return self._binary[_mul[Self.dtype, ...]](rhs)

    def __truediv__(self, rhs: Self) -> Self:
        return self._binary[_div[Self.dtype, ...]](rhs)

    def __pow__(self, rhs: Self) -> Self:
        return self._binary[_pow[Self.dtype, ...]](rhs)

    def __add__(self, rhs: Scalar[Self.dtype]) -> Self:
        return self._binary_scalar[_add[Self.dtype, ...]](rhs)

    def __sub__(self, rhs: Scalar[Self.dtype]) -> Self:
        return self._binary_scalar[_sub[Self.dtype, ...]](rhs)

    def __mul__(self, rhs: Scalar[Self.dtype]) -> Self:
        return self._binary_scalar[_mul[Self.dtype, ...]](rhs)

    def __truediv__(self, rhs: Scalar[Self.dtype]) -> Self:
        return self._binary_scalar[_div[Self.dtype, ...]](rhs)

    def __pow__(self, rhs: Scalar[Self.dtype]) -> Self:
        return self._binary_scalar[_pow[Self.dtype, ...]](rhs)

    # ===------------------------------------------------------------------=== #
    # Shape manipulation
    # ===------------------------------------------------------------------=== #

    def reshape(self, shape: List[Int]) raises -> Self:
        """Return a contiguous copy with a new shape of the same size."""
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
        """Transpose of a 2D tensor, returned as a contiguous tensor."""
        if self.rank() != 2:
            raise Error("T() is only defined for 2D tensors")
        return self.transpose(0, 1)

    def transpose(self, axis1: Int, axis2: Int) raises -> Self:
        """Swap two axes, returning a contiguous (row-major) tensor."""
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
