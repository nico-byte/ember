"""Reductions: sums over all elements or over the rows of a matrix."""

from std.algorithm import vectorize
from std.sys import simd_width_of

from ember.tensor._pointer import DataPointer


comptime _ROW_BLOCK = 256
"""Rows that `sum_rows` adds before it adds their sum to the result."""


def sum_rows[
    dtype: DType, //
](
    dst: MutPointer[Scalar[dtype], _],
    src: Pointer[Scalar[dtype], _],
    rows: Int,
    cols: Int,
):
    """Write dst[j] = sum over i of src[i, j], for a row-major matrix.

    This is the gradient of a bias that the forward pass added to each row.

    Parameters:
        dtype: The element type.

    Args:
        dst: The output, `cols` elements.
        src: The matrix, `rows` x `cols` contiguous elements.
        rows: The number of rows.
        cols: The number of columns.
    """
    comptime if dtype.is_half_float():
        # 16-bit elements are summed in float32.
        var acc = List[Float32](length=cols, fill=0)
        for i in range(rows):
            for j in range(cols):
                acc[j] += src.unsafe_load(i * cols + j).cast[DType.float32]()
        for j in range(cols):
            dst.unsafe_store(j, acc[j].cast[dtype]())
        return
    for j in range(cols):
        dst.unsafe_store(j, 0)
    # Blocks of rows are summed apart and their sums added: one sum over
    # all the rows was off by 5e-6 in float32 for 100,000 rows.
    var part = List[Scalar[dtype]](length=cols, fill=0)
    var pp = part.unsafe_ptr()
    for first in range(0, rows, _ROW_BLOCK):
        for j in range(cols):
            pp.unsafe_store(j, 0)
        for i in range(first, min(rows, first + _ROW_BLOCK)):
            var row = src.unsafe_offset(i * cols)

            def body[w: Int](j: Int) {imm pp, imm row}:
                pp.unsafe_store(
                    j, pp.unsafe_load[width=w](j) + row.unsafe_load[width=w](j)
                )

            vectorize[simd_width_of[dtype]()](cols, body)

        def fold[w: Int](j: Int) {imm dst, imm pp}:
            dst.unsafe_store(
                j, dst.unsafe_load[width=w](j) + pp.unsafe_load[width=w](j)
            )

        vectorize[simd_width_of[dtype]()](cols, fold)


def sum_all[
    dtype: DType, //
](src: Pointer[Scalar[dtype], _], size: Int) -> Float64:
    """The sum of `size` contiguous elements, accumulated in Float64.

    Parameters:
        dtype: The element type.

    Args:
        src: The elements.
        size: The number of elements.

    Returns:
        The sum.
    """
    var total = Float64(0)
    for i in range(size):
        total += Float64(src.unsafe_load(i))
    return total
