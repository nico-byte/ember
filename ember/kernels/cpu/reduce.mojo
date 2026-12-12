"""Reductions: sums over all elements or over the rows of a matrix."""

from std.algorithm import vectorize
from std.sys import simd_width_of

from ember.kernels.cpu.parallel import parallel_for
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


comptime _SUM_BLOCK = 1 << 16
"""Elements that `sum_all` adds into one partial sum. The blocks do not
depend on the number of cores, so neither does the result."""


def sum_all[
    dtype: DType, //
](src: Pointer[Scalar[dtype], _], size: Int) -> Float64:
    """The sum of `size` contiguous elements, accumulated in Float64.

    Blocks of 65,536 elements are summed on all cores, each with four
    vectors of Float64, and the sums of the blocks are added in order. One
    Float64 loop over all elements took 7 ms for 16.8 million float32
    elements: an addition must wait for the one before it.

    Parameters:
        dtype: The element type.

    Args:
        src: The elements.
        size: The number of elements.

    Returns:
        The sum.
    """
    if size <= _SUM_BLOCK:
        return _sum_block(src, size)
    var blocks = (size + _SUM_BLOCK - 1) // _SUM_BLOCK
    var partial = List[Float64](length=blocks, fill=0)
    var pp = partial.unsafe_ptr()

    def block(b: Int) {imm src, imm pp, imm size}:
        var first = b * _SUM_BLOCK
        pp.unsafe_store(
            b,
            _sum_block(src.unsafe_offset(first), min(_SUM_BLOCK, size - first)),
        )

    # An element costs a quarter of what one costs in an elementwise loop
    # (0.03 ns): a task is worth its start from a million elements.
    parallel_for(blocks, _SUM_BLOCK // 4, block)
    var total = Float64(0)
    for b in range(blocks):
        total += partial[b]
    return total


@always_inline
def _sum_block[
    dtype: DType, //
](src: Pointer[Scalar[dtype], _], size: Int) -> Float64:
    """The sum of one block: four accumulators, so that four additions run
    at a time, then the last elements one by one."""
    comptime F64 = DType.float64
    comptime w = simd_width_of[F64]()
    var a0 = SIMD[F64, w](0)
    var a1 = SIMD[F64, w](0)
    var a2 = SIMD[F64, w](0)
    var a3 = SIMD[F64, w](0)
    var i = 0
    while i + 4 * w <= size:
        a0 += src.unsafe_load[width=w](i).cast[F64]()
        a1 += src.unsafe_load[width=w](i + w).cast[F64]()
        a2 += src.unsafe_load[width=w](i + 2 * w).cast[F64]()
        a3 += src.unsafe_load[width=w](i + 3 * w).cast[F64]()
        i += 4 * w
    while i + w <= size:
        a0 += src.unsafe_load[width=w](i).cast[F64]()
        i += w
    var total = ((a0 + a1) + (a2 + a3)).reduce_add()
    while i < size:
        total += Float64(src.unsafe_load(i))
        i += 1
    return total
