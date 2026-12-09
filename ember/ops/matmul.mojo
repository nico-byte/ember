# The blocked GEMM kernel (`_matmul` and helpers) is adapted from
# https://github.com/YichengDWu/matmul.mojo

"""Matrix products: `matmul`, `matmul_nt`, and the blocked GEMM kernel.

The kernel follows the BLIS design. A register-blocked micro kernel
calculates C in `mr x nr` tiles over packed blocks of A and B. Block sizes
come from the cache sizes that the OS reports. One parallel region
calculates each product.
"""

from std.algorithm import vectorize
from std.memory import (
    unsafe_memcpy,
    unsafe_memset_zero,
    unsafe_stack_allocation,
)
from std.memory.alloc import unsafe_alloc
from std.sys import (
    CompilationTarget,
    num_logical_cores,
    num_physical_cores,
    simd_width_of,
    size_of,
)
from std.ffi import external_call
from std.sys.defines import get_defined_int
from std.utils import IndexList

from max.algorithm import parallelize

from ember.tensor import DataPointer, LayoutTensor, Tensor

comptime _SIZE_HINT = 4096
"""Problem-size hint for runtime-shaped matmuls; it only caps the `mc` block,
so a large value lets the cache-derived block size apply."""


def matmul[
    dtype: DType
](input: Tensor[dtype], other: Tensor[dtype]) raises -> Tensor[dtype]:
    """Matrix product of two tensors, following `torch.matmul` semantics.

    - 1D x 1D: dot product, returns a 0-dimensional tensor.
    - 2D x 2D: matrix-matrix product.
    - 1D x 2D: a 1 is prepended to the first operand's shape for the product,
      then removed from the result.
    - 2D x 1D: matrix-vector product.
    - N-D (N > 2): batched matrix multiply with broadcasting of batch dims.

    Args:
        input: The left operand, with at least 1 dimension.
        other: The right operand, with at least 1 dimension.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the product.

    Raises:
        An error if an operand has 0 dimensions, the inner dimensions do not
        match, or the batch dimensions cannot broadcast.
    """
    var a_rank = input.rank()
    var b_rank = other.rank()

    if a_rank == 0 or b_rank == 0:
        raise Error("matmul: both arguments need at least 1 dimension")

    if a_rank == 1 and b_rank == 1:
        return _dot(input, other)
    if a_rank == 2 and b_rank == 2:
        return _matmul_2d(input, other)
    if a_rank == 1 and b_rank == 2:
        var row = input.reshape([1, input.layout.shape[0]])
        return _matmul_2d(row, other).reshape([other.layout.shape[1]])
    if a_rank == 2 and b_rank == 1:
        return _matvec(input, other)
    return _batched_matmul(input, other)


def matmul_nt[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    """`a @ b.T` for 2D `a` [m, k] and `b` [n, k], without copying `b.T`.

    The kernel packs B's columns straight from the rows of `b`, so this is
    the fast way to apply a weight stored as [out, in] (as in `nn.Linear`):
    materializing `b.T()` first costs a full single-threaded copy of `b`.

    Args:
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with shape [m, n].

    Raises:
        An error if an operand is not 2D or the `k` dimensions do not match.
    """
    if a.rank() != 2 or b.rank() != 2:
        raise Error("matmul_nt: both arguments must be 2D")
    var c = Tensor[dtype].uninitialized([a.layout.shape[0], b.layout.shape[0]])
    matmul_nt_into(c, a, b)
    return c^


def matmul_into[
    dtype: DType
](mut c: Tensor[dtype], a: Tensor[dtype], b: Tensor[dtype]) raises:
    """Write `a @ b` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first. `c` must not share
    memory with `a` or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand, shape [m, k].
        b: The right operand, shape [k, n].

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_into: all arguments must be 2D")
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[1]
    if (
        k != b.layout.shape[0]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_into: shapes [",
            m,
            ", ",
            k,
            "] @ [",
            b.layout.shape[0],
            ", ",
            n,
            "] do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    _matmul[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c, a, b)


def matmul_nt_into[
    dtype: DType
](mut c: Tensor[dtype], a: Tensor[dtype], b: Tensor[dtype]) raises:
    """Write `a @ b.T` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first. `c` must not share
    memory with `a` or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_nt_into: all arguments must be 2D")
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[0]
    if (
        k != b.layout.shape[1]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_nt: shapes [",
            m,
            ", ",
            k,
            "] and [",
            n,
            ", ",
            b.layout.shape[1],
            "].T do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    _matmul[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, transpose_b=True](c, a, b)


def _dot[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    if a.size != b.size:
        raise Error(
            "matmul: dot product of tensors with ",
            a.size,
            " and ",
            b.size,
            " elements",
        )
    var acc = Scalar[dtype](0)
    for i in range(a.size):
        acc += a.data.unsafe_load(i) * b.data.unsafe_load(i)
    return Tensor[dtype].scalar(acc)


def _matvec[
    dtype: DType
](a: Tensor[dtype], x: Tensor[dtype]) raises -> Tensor[dtype]:
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    if k != x.layout.shape[0]:
        raise Error(
            "matmul: shapes [",
            m,
            ", ",
            k,
            "] and [",
            x.layout.shape[0],
            "] are not aligned",
        )
    var result = Tensor[dtype]([m])
    for i in range(m):
        var acc = Scalar[dtype](0)
        for j in range(k):
            acc += a[i, j] * x.data.unsafe_load(j)
        result.data.unsafe_store(i, acc)
    return result^


def _matmul_2d[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[1]
    if k != b.layout.shape[0]:
        raise Error(
            "matmul: shapes [",
            m,
            ", ",
            k,
            "] and [",
            b.layout.shape[0],
            ", ",
            n,
            "] are not aligned",
        )
    var c = Tensor[dtype].uninitialized([m, n])
    _matmul[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c, a, b)
    return c^


def _broadcast_batch_shape(
    a: Span[Int, _], b: Span[Int, _]
) raises -> List[Int]:
    """Broadcast two batch shapes (right-aligned, NumPy rules)."""
    var rank = max(len(a), len(b))
    var result = List[Int](length=rank, fill=1)
    for i in range(rank):
        var da = a[len(a) - rank + i] if i >= rank - len(a) else 1
        var db = b[len(b) - rank + i] if i >= rank - len(b) else 1
        if da != db and da != 1 and db != 1:
            raise Error("matmul: cannot broadcast batch dims ", da, " and ", db)
        result[i] = max(da, db)
    return result^


def _batch_offset(
    tensor_shape: List[Int],
    tensor_strides: List[Int],
    batch_coords: List[Int],
) -> Int:
    """Flat offset of the matrix at `batch_coords` (broadcast coordinates)."""
    var batch_rank = len(tensor_shape) - 2
    var skip = len(batch_coords) - batch_rank
    var offset = 0
    for d in range(batch_rank):
        if tensor_shape[d] != 1:
            offset += batch_coords[skip + d] * tensor_strides[d]
    return offset


def _batched_matmul[
    dtype: DType
](input: Tensor[dtype], other: Tensor[dtype]) raises -> Tensor[dtype]:
    # Promote 1D operands to matrices, remembering which dim to drop later.
    var a = (
        input.reshape([1, input.layout.shape[0]]) if input.rank()
        == 1 else input.copy()
    )
    var b = (
        other.reshape([other.layout.shape[0], 1]) if other.rank()
        == 1 else other.copy()
    )

    var m = a.layout.shape[a.rank() - 2]
    var k = a.layout.shape[a.rank() - 1]
    var n = b.layout.shape[b.rank() - 1]
    if k != b.layout.shape[b.rank() - 2]:
        raise Error(
            "matmul: inner dimensions ",
            k,
            " and ",
            b.layout.shape[b.rank() - 2],
            " do not match",
        )

    var batch_shape = _broadcast_batch_shape(
        a.layout.shape[: a.rank() - 2], b.layout.shape[: b.rank() - 2]
    )
    var result_shape = batch_shape.copy()
    result_shape.append(m)
    result_shape.append(n)
    var result = Tensor[dtype].uninitialized(result_shape)

    var num_batches = 1
    for d in batch_shape:
        num_batches *= d

    var coords = List[Int](length=len(batch_shape), fill=0)
    for batch in range(num_batches):
        var rem = batch
        for d in reversed(range(len(batch_shape))):
            coords[d] = rem % batch_shape[d]
            rem //= batch_shape[d]

        var a_view = Tensor[dtype](
            a.data.unsafe_offset(
                _batch_offset(a.layout.shape, a.layout.strides, coords)
            ),
            (m, k),
        )
        var b_view = Tensor[dtype](
            b.data.unsafe_offset(
                _batch_offset(b.layout.shape, b.layout.strides, coords)
            ),
            (k, n),
        )
        var c_view = Tensor[dtype](
            result.data.unsafe_offset(batch * m * n), (m, n)
        )
        _matmul[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c_view, a_view, b_view)

    # Drop the dimensions that were added by promoting 1D operands.
    if input.rank() == 1 or other.rank() == 1:
        var final_shape = batch_shape.copy()
        if input.rank() != 1:
            final_shape.append(m)
        if other.rank() != 1:
            final_shape.append(n)
        return result.reshape(final_shape)
    return result^


# ===----------------------------------------------------------------------=== #
# Blocked GEMM kernel
# ===----------------------------------------------------------------------=== #


@always_inline
def _roundup(a: Int, b: Int) -> Int:
    return ((a + b - 1) // b) * b


@always_inline
def _rounddown(a: Int, b: Int) -> Int:
    return (a // b) * b


def _intsqrt[n: Int]() -> Int:
    """Integer square root, usable at compile time."""
    comptime if n == 0:
        return 0
    var x = n
    var y = (x + 1) // 2
    while y < x:
        x = y
        y = (n // x + x) // 2
    return x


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
        var src_ptr = Ac.data.unsafe_offset(i * row_stride)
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
    # row-major layout below is exact; the macro kernel only reads `.data` and
    # the column count.
    return Tensor[dtype](Ac_buffer, LayoutTensor((_roundup(rows, mr), cols)))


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
        var src_ptr = Bc.data.unsafe_offset(j)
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
    return Tensor[dtype](
        Bc_buffer, LayoutTensor((rows, _roundup(cols, nr)), (nr, 1))
    )


def _log2[n: Int]() -> Int:
    """Floor of log2(n), usable at compile time."""
    var result = 0
    var x = n
    while x > 1:
        x //= 2
        result += 1
    return result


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
            var src_ptr = Bt.data.unsafe_offset((j + l0) * row_stride)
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
                        Bt.data.unsafe_load((j + l) * row_stride + kk),
                    )
        for l in range(tiled_cols, panel_cols):
            var src_ptr = Bt.data.unsafe_offset((j + l) * row_stride)
            for kk in range(rows):
                dst_ptr.unsafe_store(kk * nr + l, src_ptr.unsafe_load(kk))
        for l in range(panel_cols, nr):
            for kk in range(rows):
                dst_ptr.unsafe_store(kk * nr + l, Scalar[dtype](0))

    return Tensor[dtype](
        Bc_buffer, LayoutTensor((rows, _roundup(cols, nr)), (nr, 1))
    )


comptime _FLOPS_PER_US_PER_CORE = 200_000
"""Approximate single-core GEMM throughput (200 GFLOP/s), used to estimate
how long a matmul takes. Measured on Zen 5; only the order of magnitude matters.
"""


@always_inline
def _parallel_overhead_us(workers: Int) -> Int:
    """Fixed cost of one `parallelize` call with `workers` busy workers.

    Measured on the `max` CPU runtime: about 40/50/75 us for 2/4/8 workers
    (waking sleeping threads dominates) and ~370 us once there are more
    workers than physical cores; zero for running inline.
    """
    if workers <= 1:
        return 0
    var smt_penalty = 300 if workers > num_physical_cores() else 0
    return 30 + 5 * workers + smt_penalty


def _choose_workers(M: Int, N: Int, K: Int, max_workers: Int) -> Int:
    """Pick the worker count that minimizes estimated time for an MxK @ KxN.

    Small products run fastest on the calling thread: a 64x64 matmul takes
    ~3 us inline but ~70 us on 8 workers. Override with `-D EMBER_WORKERS=n`.
    """
    comptime forced = get_defined_int["EMBER_WORKERS", 0]()
    comptime if forced > 0:
        return forced

    var flops = 2 * M * N * K
    var best = 1
    var best_us = flops // _FLOPS_PER_US_PER_CORE
    var w = 2
    while w <= max_workers:
        var us = flops // (_FLOPS_PER_US_PER_CORE * w) + _parallel_overhead_us(
            w
        )
        if us < best_us:
            best = w
            best_us = us
        w *= 2
    if max_workers > 1 and best * 2 > max_workers:
        # Use every core when the largest power of two was best.
        var us = flops // (_FLOPS_PER_US_PER_CORE * max_workers)
        if us + _parallel_overhead_us(max_workers) <= best_us:
            best = max_workers
    return best


def _split_grid(
    M: Int, N: Int, workers: Int, mr: Int, nr: Int
) -> Tuple[Int, Int]:
    """Split C into a `rows x cols` grid of blocks, at most one per worker.

    Keeps the most workers busy, then minimizes the rows plus columns of the
    largest block, counted in whole mr / nr panels. That is the amount of A
    and B each worker loads and packs per unit of output, so near-square
    blocks win; measured shapes with many thin row or column blocks were
    up to 30% slower even with less compute per block.
    """
    var row_panels = (M + mr - 1) // mr
    var col_panels = (N + nr - 1) // nr
    var best_rows = 1
    var best_cols = 1
    var best_blocks = 0
    var best_cost = 0
    for rows in range(1, min(workers, row_panels) + 1):
        var cols = min(workers // rows, col_panels)
        var bm = (row_panels + rows - 1) // rows
        var bn = (col_panels + cols - 1) // cols
        # Blocks that actually get work after rounding to whole panels.
        var blocks = ((row_panels + bm - 1) // bm) * (
            (col_panels + bn - 1) // bn
        )
        var cost = bm * mr + bn * nr
        if blocks > best_blocks or (blocks == best_blocks and cost < best_cost):
            best_rows = rows
            best_cols = cols
            best_blocks = blocks
            best_cost = cost
    return best_rows, best_cols


@always_inline
def _matmul_impl[
    dtype: DType,
    //,
    mr: Int,
    nr: Int,
    transpose_b: Bool = False,
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype], mc: Int, kc: Int,):
    """Parallel blocked GEMM with a single parallel region.

    With `transpose_b`, `B` holds B^T ([N, K]) and is read transposed while
    packing.

    C is split into one 2D block per worker. Each worker runs the BLIS loop
    nest (pc -> ic -> macro kernel) on its block with private packing buffers,
    so there is one `parallelize` barrier per matmul. A few rows of A / columns
    of B are packed by more than one worker, which is cheap compared to the
    O(M*N*K) compute and far cheaper than per-K-block barriers.

    Large products use one worker per logical CPU, not per physical core.
    With one per core, the OS (or a hypervisor such as WSL2's) can place two
    workers on the same core while another sits idle, and every worker then
    waits for the slow pair; measured 25-80% faster at n >= 1024 on Zen 5.
    """
    var M = C.layout.shape[0]
    var N = C.layout.shape[1]
    var K = A.layout.shape[1]
    if K == 0:
        # Empty sum: no K-block runs, so write the zeros here.
        for i in range(M):
            for j in range(N):
                C[i, j] = 0
        return
    var workers = _choose_workers(M, N, K, num_logical_cores())

    var grid = _split_grid(M, N, workers, mr, nr)
    var grid_rows = grid[0]
    var grid_cols = grid[1]
    # Whole panels per block, spread as evenly as the panel counts allow.
    var block_m = ((M + mr - 1) // mr + grid_rows - 1) // grid_rows * mr
    var block_n = ((N + nr - 1) // nr + grid_cols - 1) // grid_cols * nr

    def block(idx: Int) {imm}:
        var i0 = (idx // grid_cols) * block_m
        var j0 = (idx % grid_cols) * block_n
        if i0 >= M or j0 >= N:
            return
        var m = min(M - i0, block_m)
        var n = min(N - j0, block_n)

        var Ac_buffer = unsafe_alloc[Scalar[dtype]](mc * kc, alignment=64)
        var Bc_buffer = unsafe_alloc[Scalar[dtype]](
            kc * _roundup(n, nr), alignment=64
        )
        for pc in range(0, K, kc):
            var k = min(K - pc, kc)
            var Bc: Tensor[dtype]
            comptime if transpose_b:
                Bc = _pack_B_transposed[nr](Bc_buffer, B.slice(j0, pc, n, k))
            else:
                Bc = _pack_B[nr](Bc_buffer, B.slice(pc, j0, k, n))
            for ic in range(i0, i0 + m, mc):
                var mcur = min(i0 + m - ic, mc)
                var Ac = _pack_A[mr](Ac_buffer, A.slice(ic, pc, mcur, k))
                var Cc = C.slice(ic, j0, mcur, n)
                # The first K-block overwrites C; later ones add to it.
                _macro_kernel[mr, nr](Cc, Ac, Bc, pc != 0)
        Ac_buffer.unsafe_free()
        Bc_buffer.unsafe_free()

    if workers == 1:
        block(0)
    else:
        parallelize(block, grid_rows * grid_cols, workers)


@always_inline
def _macro_kernel[
    dtype: DType,
    //,
    mr: Int,
    nr: Int,
](
    mut Cc: Tensor[dtype],
    Ac: Tensor[dtype],
    Bc: Tensor[dtype],
    accumulate: Bool,
):
    """Run the micro kernel over every (mr x nr) tile of `Cc`.

    Tiles are visited column-panel-major so many A panels stream against the
    same packed B panel, which stays hot in L1.
    """
    var rows = Cc.layout.shape[0]
    var cols = Cc.layout.shape[1]
    var kc = Ac.layout.shape[1]
    var c_stride = Cc.layout.strides[0]
    var row_tiles = (rows + mr - 1) // mr
    var col_tiles = (cols + nr - 1) // nr

    def tile(idx: Int) {imm}:
        var ir = (idx % row_tiles) * mr
        var jr = (idx // row_tiles) * nr
        var c_rows = min(rows - ir, mr)
        var c_cols = min(cols - jr, nr)
        var c_ptr = Cc.data.unsafe_offset(ir * c_stride + jr)
        var a_panel = Ac.data.unsafe_offset(ir * kc)
        var b_panel = Bc.data.unsafe_offset(jr * kc)
        var full = c_rows == mr and c_cols == nr
        if full and accumulate:
            _micro_kernel[mr, nr, False, True](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )
        elif full:
            _micro_kernel[mr, nr, False, False](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )
        elif accumulate:
            _micro_kernel[mr, nr, True, True](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )
        else:
            _micro_kernel[mr, nr, True, False](
                c_ptr, c_stride, c_rows, c_cols, a_panel, b_panel, kc
            )

    for idx in range(row_tiles * col_tiles):
        tile(idx)


@always_inline
def _micro_kernel[
    dtype: DType, //, mr: Int, nr: Int, padding: Bool, accumulate: Bool
](
    Cr_ptr: DataPointer[dtype],
    c_stride: Int,
    c_rows: Int,
    c_cols: Int,
    a_panel: DataPointer[dtype],
    b_panel: DataPointer[dtype],
    k: Int,
):
    """C[c_rows, c_cols] (+)= A_panel[mr, k] @ B_panel[k, nr].

    `a_panel` is a packed row-major mr x k panel, `b_panel` a packed row-major
    k x nr panel; C is row-major with `c_stride`.
    With `accumulate` the product is added to C, otherwise it overwrites C
    (which is then never read, so it may be uninitialized). With `padding`,
    only the valid `c_rows x c_cols` part of the tile is read and written.
    """
    comptime simd_width = simd_width_of[dtype]()
    comptime alignment = size_of[dtype]() * simd_width
    comptime assert nr % simd_width == 0, "nr must be a multiple of simd_width"

    var Ar_ptr = a_panel
    var Br_ptr = b_panel

    var br = Array[SIMD[dtype, simd_width], nr // simd_width](
        fill=SIMD[dtype, simd_width](0)
    )
    var cr_ptr = unsafe_stack_allocation[mr * nr, dtype, alignment=64]()

    # Load the C tile into the local accumulator, or start from zero.
    comptime if not accumulate:
        comptime for i in range(mr):
            comptime for j in range(0, nr, simd_width):
                cr_ptr.unsafe_store(i * nr + j, SIMD[dtype, simd_width](0))
    elif padding:
        comptime for i in range(mr):
            if i < c_rows:

                def load_col[width: Int](j: Int) {imm}:
                    cr_ptr.unsafe_store(
                        i * nr + j,
                        Cr_ptr.unsafe_load[width=width](i * c_stride + j),
                    )

                vectorize[simd_width](c_cols, load_col)
    else:
        comptime for i in range(mr):
            comptime for j in range(0, nr, simd_width):
                cr_ptr.unsafe_store(
                    i * nr + j,
                    Cr_ptr.unsafe_load[width=simd_width](i * c_stride + j),
                )

    # Rank-1 updates over the K dimension.
    for _ in range(k):
        comptime for j in range(0, nr, simd_width):
            br[j // simd_width] = Br_ptr.unsafe_load[
                width=simd_width, alignment=alignment
            ](j)

        comptime for i in range(mr):
            var ar = SIMD[dtype, simd_width](Ar_ptr.unsafe_load(i * k))
            comptime for j in range(0, nr, simd_width):
                var c = cr_ptr.unsafe_offset(i * nr + j)
                c.unsafe_store(
                    0,
                    ar.fma(
                        br[j // simd_width], c.unsafe_load[width=simd_width]()
                    ),
                )

        Ar_ptr = Ar_ptr.unsafe_offset(1)
        Br_ptr = Br_ptr.unsafe_offset(nr)

    # Write the accumulator back to C.
    comptime if padding:
        comptime for i in range(mr):
            if i < c_rows:

                def store_row[width: Int](j: Int) {imm}:
                    Cr_ptr.unsafe_store(
                        i * c_stride + j,
                        cr_ptr.unsafe_load[width=width](i * nr + j),
                    )

                vectorize[simd_width](c_cols, store_row)
    else:
        comptime for i in range(mr):
            comptime for j in range(0, nr, simd_width):
                Cr_ptr.unsafe_store(
                    i * c_stride + j,
                    cr_ptr.unsafe_load[width=simd_width](i * nr + j),
                )


def matmul_params[dtype: DType]() -> IndexList[2]:
    """Register tile (mr, nr) of the micro kernel for this target.

    `nr` is a multiple of the SIMD width; the tile uses nearly all vector
    registers (32 with AVX-512 or NEON, else 16) for accumulators, leaving
    room for the B vectors and the A broadcast.

    Parameters:
        dtype: The element type.

    Returns:
        The tile shape as (mr, nr).
    """
    comptime N = simd_width_of[dtype]()
    comptime Vectors = 32 if (
        CompilationTarget.has_avx512f() or CompilationTarget.has_neon()
    ) else 16

    def compute_params[C: Int]() -> IndexList[2]:
        comptime p = C // (_intsqrt[C]() + 1)
        comptime mr = C // p - 1
        comptime nr = p * N
        return IndexList[2](mr, nr)

    comptime if dtype.is_floating_point():
        return compute_params[Vectors - 1]()
    elif dtype == DType.int64 and not CompilationTarget.has_avx512f():
        return compute_params[Vectors - 3]()
    else:
        return compute_params[Vectors - 2]()


# glibc `sysconf` names (bits/confname.h); the same on every Linux target.
comptime _SC_LEVEL1_DCACHE_SIZE = 188
comptime _SC_LEVEL1_DCACHE_ASSOC = 189
comptime _SC_LEVEL2_CACHE_SIZE = 191
comptime _SC_LEVEL2_CACHE_ASSOC = 192


def _sysconf(name: Int) -> Int:
    """`sysconf(name)` on Linux; -1 (unknown) elsewhere or on failure."""
    comptime if CompilationTarget.is_linux():
        return Int(external_call["sysconf", Int64](Int32(name)))
    else:
        return -1


def cache_block_sizes[dtype: DType, mr: Int, nr: Int]() -> Tuple[Int, Int]:
    """Block sizes (mc, kc) for this machine's L1d and L2 caches.

    Uses the analytical model of Low et al., "Analytical Modeling Is Enough
    for High-Performance BLIS" (2016), with the cache sizes and
    associativities reported by the OS. Falls back to a common 32 KiB 8-way
    L1d and 512 KiB 8-way L2 when they are unknown (e.g. outside Linux).

    - kc: the packed B micro-panel (kc x nr) stays in L1 across a column of
      tiles, using all but the ways needed for the streaming A micro-panel.
    - mc: the packed A block (mc x kc) stays in L2, using the ways not needed
      for the B micro-panel and the C tile.

    Parameters:
        dtype: The element type.
        mr: Rows of the micro-kernel tile.
        nr: Columns of the micro-kernel tile.

    Returns:
        The block sizes as (mc, kc).
    """
    var l1 = _sysconf(_SC_LEVEL1_DCACHE_SIZE)
    var l1_ways = _sysconf(_SC_LEVEL1_DCACHE_ASSOC)
    var l2 = _sysconf(_SC_LEVEL2_CACHE_SIZE)
    var l2_ways = _sysconf(_SC_LEVEL2_CACHE_ASSOC)
    if l1 <= 0 or l1_ways <= 1:
        l1 = 32 * 1024
        l1_ways = 8
    if l2 <= 0 or l2_ways <= 2:
        l2 = 512 * 1024
        l2_ways = 8

    comptime S = size_of[dtype]()
    # L1: ways for the B micro-panel, in proportion nr : mr to the A panel.
    var b_ways = Int(Float64(l1_ways - 1) / (1.0 + Float64(mr) / Float64(nr)))
    var kc = max(b_ways * (l1 // l1_ways) // (nr * S), 16)

    # L2: one way for C, enough ways for the B micro-panel, the rest for A.
    var l2_way = l2 // l2_ways
    var b_panel_ways = (kc * nr * S + l2_way - 1) // l2_way
    var a_ways = max(l2_ways - 1 - b_panel_ways, 1)
    var mc = max(_rounddown(a_ways * l2_way // (kc * S), mr), mr)
    return mc, kc


def _matmul[
    dtype: DType,
    //,
    m: Int,
    n: Int,
    k: Int,
    transpose_b: Bool = False,
](mut C: Tensor[dtype], A: Tensor[dtype], B: Tensor[dtype]):
    """Blocked GEMM: C = A @ B, with block sizes tuned for an m x n x k problem.

    C is overwritten without being read, so it may be uninitialized. With
    `transpose_b`, `B` is given as B^T ([N, K]) and C = A @ B^T.
    """
    comptime params = matmul_params[dtype]()
    comptime mr = params[0]
    comptime nr = params[1]
    var blocks = cache_block_sizes[dtype, mr, nr]()
    # Build-time overrides for experiments: -D EMBER_MC=... -D EMBER_KC=...
    comptime forced_mc = get_defined_int["EMBER_MC", 0]()
    comptime forced_kc = get_defined_int["EMBER_KC", 0]()
    var mc = forced_mc if forced_mc > 0 else blocks[0]
    var kc = forced_kc if forced_kc > 0 else blocks[1]
    _matmul_impl[mr, nr, transpose_b](C, A, B, _roundup(min(mc, m), mr), kc)
