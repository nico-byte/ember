"""Copies that reorder memory: a tiled 2D transpose, and a gather of any
strided view into contiguous memory."""

from ember.tensor._pointer import DataPointer

comptime _TRANSPOSE_TILE = 32


def transpose_2d[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], _],
    src: Pointer[Scalar[dtype], _],
    rows: Int,
    cols: Int,
    src_row_stride: Int,
    src_col_stride: Int,
):
    """Write dst[i, j] = src[i * src_row_stride + j * src_col_stride].

    `dst` is a contiguous rows x cols block. Works in square tiles so both the
    reads and the writes stay within a few cache lines.

    Parameters:
        dtype: The element type.

    Args:
        dst: The contiguous output, rows x cols.
        src: The first element of the input.
        rows: The rows of the output.
        cols: The columns of the output.
        src_row_stride: The input step for one output row.
        src_col_stride: The input step for one output column.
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


def copy_strided[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], _],
    src: Pointer[Scalar[dtype], _],
    shape: List[Int],
    src_strides: List[Int],
):
    """Copy a strided view into contiguous row-major memory.

    Element `index` of the output is `src[sum(index[d] * src_strides[d])]`.
    With permuted strides this is a transpose; with the strides of a view it
    makes a contiguous copy of the view.

    Parameters:
        dtype: The element type.

    Args:
        dst: The contiguous output, with `shape`.
        src: The first element of the input.
        shape: The shape of the output.
        src_strides: The input step for each output dimension.
    """
    var rank = len(shape)
    var size = 1
    for dim in shape:
        size *= dim
    if size == 0:
        return
    # Walk the output in order, stepping the source offset like an
    # odometer instead of recomputing it from the flat index.
    var index = List[Int](length=rank, fill=0)
    var offset = 0
    for flat in range(size):
        dst.unsafe_store(flat, src.unsafe_load(offset))
        var d = rank - 1
        while d >= 0:
            index[d] += 1
            offset += src_strides[d]
            if index[d] < shape[d]:
                break
            offset -= index[d] * src_strides[d]
            index[d] = 0
            d -= 1
