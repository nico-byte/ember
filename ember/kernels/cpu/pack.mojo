# The blocked GEMM kernel is adapted from
# https://github.com/YichengDWu/matmul.mojo (Apache-2.0).

"""Packing of A and B into the panel layouts that the micro kernel reads."""

from std.algorithm import vectorize
from std.memory import (
    unsafe_memcpy,
    unsafe_memset_zero,
)
from std.sys import (
    simd_width_of,
    size_of,
)
from ember.tensor import Tensor, TensorLayout
from ember.tensor._pointer import DataPointer
from ember.kernels.cpu.intmath import (
    _log2,
    _roundup,
)


@always_inline
def _pack_A[
    dtype: DType, //, mr: Int
](Ac_buffer: DataPointer[dtype], Ac: Tensor[dtype]) -> Tensor[dtype]:
    """Pack a block of A into row-major `mr`-row panels (`mr x cols` each)."""
    var rows = Ac.layout.shape[0]
    var cols = Ac.layout.shape[1]
    var row_stride = Ac.layout.strides[0]

    def pack_panel(idx: Int) {imm}:
        var i = idx * mr
        var dst_ptr = Ac_buffer.unsafe_offset(i * cols)
        var src_ptr = Ac.unsafe_ptr().unsafe_offset(i * row_stride)
        var panel_rows = min(rows - i, mr)
        # Row-major panel: each row is a contiguous copy, so packing is a
        # few memcpys; the micro kernel reads the mr rows as parallel streams.
        for r in range(panel_rows):
            unsafe_memcpy(
                dest=dst_ptr.unsafe_offset(r * cols),
                src=src_ptr.unsafe_offset(r * row_stride),
                count=cols,
            )
        if panel_rows < mr:
            unsafe_memset_zero(
                dst_ptr.unsafe_offset(panel_rows * cols),
                (mr - panel_rows) * cols,
            )

    for idx in range((rows + mr - 1) // mr):
        pack_panel(idx)

    # Panels of mr rows are stored one after another, each row-major, so the
    # row-major layout below is exact; the macro kernel only reads `.unsafe_ptr()` and
    # the column count.
    return Tensor[dtype].unsafe_from_pointer(
        Ac_buffer, TensorLayout((_roundup(rows, mr), cols))
    )


@always_inline
def _pack_A_transposed[
    dtype: DType, //, mr: Int
](Ac_buffer: DataPointer[dtype], At: Tensor[dtype]) -> Tensor[dtype]:
    """Pack a block of A into `mr`-row panels, reading it from A^T.

    `At` is the (cols x rows) block of A^T, so each column of A is a
    contiguous row of `At`. The output layout is the same as `_pack_A`'s.
    """
    var cols = At.layout.shape[0]
    var rows = At.layout.shape[1]
    var row_stride = At.layout.strides[0]

    for idx in range((rows + mr - 1) // mr):
        var i = idx * mr
        var dst_ptr = Ac_buffer.unsafe_offset(i * cols)
        var panel_rows = min(rows - i, mr)
        for p in range(cols):
            var src_ptr = At.unsafe_ptr().unsafe_offset(p * row_stride + i)
            for r in range(panel_rows):
                dst_ptr.unsafe_store(r * cols + p, src_ptr.unsafe_load(r))
        if panel_rows < mr:
            unsafe_memset_zero(
                dst_ptr.unsafe_offset(panel_rows * cols),
                (mr - panel_rows) * cols,
            )

    return Tensor[dtype].unsafe_from_pointer(
        Ac_buffer, TensorLayout((_roundup(rows, mr), cols))
    )


@always_inline
def _pack_B[
    dtype: DType, //, nr: Int
](Bc_buffer: DataPointer[dtype], Bc: Tensor[dtype]) -> Tensor[dtype]:
    """Pack a block of B into row-major `nr`-column panels."""
    comptime simd_width = simd_width_of[dtype]()
    var rows = Bc.layout.shape[0]
    var cols = Bc.layout.shape[1]
    var row_stride = Bc.layout.strides[0]

    def pack_panel(idx: Int) {imm}:
        var j = idx * nr
        var dst_ptr = Bc_buffer.unsafe_offset(j * rows)
        var src_ptr = Bc.unsafe_ptr().unsafe_offset(j)
        var panel_cols = min(cols - j, nr)
        for _ in range(rows):

            def pack_row[width: Int](l: Int) {imm}:
                dst_ptr.unsafe_store[alignment=size_of[dtype]() * simd_width](
                    l, src_ptr.unsafe_load[width=width](l)
                )

            vectorize[simd_width, unroll_factor=nr // simd_width](
                panel_cols, pack_row
            )

            for l in range(panel_cols, nr):
                dst_ptr.unsafe_store(l, Scalar[dtype](0))

            dst_ptr = dst_ptr.unsafe_offset(nr)
            src_ptr = src_ptr.unsafe_offset(row_stride)

    for idx in range((cols + nr - 1) // nr):
        pack_panel(idx)

    # NOTE: The strides are a lie and only used for slicing.
    return Tensor[dtype].unsafe_from_pointer(
        Bc_buffer, TensorLayout((rows, _roundup(cols, nr)), (nr, 1))
    )


@always_inline
def _transpose_tile[dtype: DType, w: Int](mut rows: Array[SIMD[dtype, w], w]):
    """Transpose a w x w tile held as w row vectors, in place.

    log2(w) rounds of interleaving row i with row i + w/2 (a perfect
    shuffle); for w = 16 that is 64 two-source permutes per 256 elements.
    """
    comptime half = w // 2
    comptime for _ in range(_log2[w]()):
        var shuffled = Array[SIMD[dtype, w], w](fill=SIMD[dtype, w](0))
        comptime for i in range(half):
            var pair = rows[i].interleave(rows[i + half])
            shuffled[2 * i] = pair.slice[w, offset=0]()
            shuffled[2 * i + 1] = pair.slice[w, offset=w]()
        rows = shuffled^


@always_inline
def _pack_B_transposed[
    dtype: DType, //, nr: Int
](Bc_buffer: DataPointer[dtype], Bt: Tensor[dtype]) -> Tensor[dtype]:
    """Pack a block of B into `nr`-column panels, reading it from B^T.

    `Bt` is the (cols x rows) block of B^T, so each column of B is a
    contiguous row of `Bt`. The output layout is the same as `_pack_B`'s.

    Works in w x w tiles (w = SIMD width): load w rows of `Bt`, transpose
    them in registers, and store w contiguous panel rows. Edges that do not
    fill a tile are copied one element at a time.
    """
    comptime w = simd_width_of[dtype]()
    var cols = Bt.layout.shape[0]
    var rows = Bt.layout.shape[1]
    var row_stride = Bt.layout.strides[0]
    var tiled_rows = rows // w * w
    for j in range(0, cols, nr):
        var dst_ptr = Bc_buffer.unsafe_offset(j * rows)
        var panel_cols = min(cols - j, nr)
        var tiled_cols = panel_cols // w * w
        for l0 in range(0, tiled_cols, w):
            var src_ptr = Bt.unsafe_ptr().unsafe_offset((j + l0) * row_stride)
            for kk0 in range(0, tiled_rows, w):
                var tile = Array[SIMD[dtype, w], w](fill=SIMD[dtype, w](0))
                comptime for i in range(w):
                    tile[i] = src_ptr.unsafe_load[width=w](i * row_stride + kk0)
                _transpose_tile(tile)
                comptime for q in range(w):
                    dst_ptr.unsafe_store((kk0 + q) * nr + l0, tile[q])
            for l in range(l0, l0 + w):
                for kk in range(tiled_rows, rows):
                    dst_ptr.unsafe_store(
                        kk * nr + l,
                        Bt.unsafe_ptr().unsafe_load((j + l) * row_stride + kk),
                    )
        for l in range(tiled_cols, panel_cols):
            var src_ptr = Bt.unsafe_ptr().unsafe_offset((j + l) * row_stride)
            for kk in range(rows):
                dst_ptr.unsafe_store(kk * nr + l, src_ptr.unsafe_load(kk))
        for l in range(panel_cols, nr):
            for kk in range(rows):
                dst_ptr.unsafe_store(kk * nr + l, Scalar[dtype](0))

    return Tensor[dtype].unsafe_from_pointer(
        Bc_buffer, TensorLayout((rows, _roundup(cols, nr)), (nr, 1))
    )
