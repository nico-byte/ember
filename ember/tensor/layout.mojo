"""`LayoutTensor`: the shape and strides of a tensor."""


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
