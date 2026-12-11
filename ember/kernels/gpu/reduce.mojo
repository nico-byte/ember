"""Reductions on the GPU: the sum of all elements, and the sum of the rows
of a matrix.

`sum_all` runs in two kernels: blocks add strided parts of the input into
Float64 partial sums, then one block adds the partial sums. No atomics, so
the result is the same on every run.

Adding every element in Float64, like the CPU `sum_all`, made the sum of
16.8 million floats take 217 µs on an RTX 5060 Ti, against 170 µs for
PyTorch, which adds in Float32: each slow Float64 add waited for the one
before, and the thread's next load waited with it. So each thread loads
`_UNROLL` vectors at once, adds them in Float32, and adds that to its
Float64 total. The Float32 rounding is that of a 4-term sum, however large
the tensor.
"""

from std.math import ceildiv
from std.memory import stack_allocation
from std.sys import size_of
from std.utils.numerics import get_accum_type

from max.gpu import (
    barrier,
    block_dim,
    block_idx,
    global_idx,
    grid_dim,
    thread_idx,
)
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
import max.gpu.primitives.block as block

from ember.kernels.gpu.elementwise import GpuPointer, sm_count

comptime _BLOCK = 256
"""Threads per block."""

comptime _MAX_BLOCKS = 1024
"""Blocks of the first pass; each thread then adds many elements."""

comptime _WIDTH = 4
"""Elements per load in the first pass of `sum_all`: 16 bytes of float32."""

comptime _UNROLL = 4
"""Vectors that a thread loads at once and adds in Float32 before one Float64
add."""


def _partial_sums_kernel[
    dtype: DType, aligned: Bool
](partials: GpuPointer[DType.float64], src: GpuPointer[dtype], size: Int64):
    var n = Int(size)
    var step = Int(grid_dim.x) * _BLOCK
    var acc = SIMD[DType.float64, _WIDTH](0)
    comptime if aligned:
        # One 16-byte load of `_WIDTH` elements per step; the elements after
        # the last full vector go to the first threads one by one.
        comptime align = _WIDTH * size_of[dtype]()
        comptime part_dtype = (
            DType.float32 if size_of[dtype]() <= 4 else DType.float64
        )
        var vectors = n // _WIDTH
        var v = Int(global_idx.x)
        # `_UNROLL` independent loads per step keep several reads in
        # flight; their sum, in Float32, is one Float64 add.
        while v + (_UNROLL - 1) * step < vectors:
            var part = SIMD[part_dtype, _WIDTH](0)
            comptime for u in range(_UNROLL):
                part += src.unsafe_load[width=_WIDTH, alignment=align](
                    (v + u * step) * _WIDTH
                ).cast[part_dtype]()
            acc += part.cast[DType.float64]()
            v += _UNROLL * step
        while v < vectors:
            acc += src.unsafe_load[width=_WIDTH, alignment=align](
                v * _WIDTH
            ).cast[DType.float64]()
            v += step
        var tail = vectors * _WIDTH + Int(global_idx.x)
        if tail < n:
            acc[0] += Float64(src.unsafe_load(tail))
    else:
        var i = Int(global_idx.x)
        while i < n:
            acc[0] += Float64(src.unsafe_load(i))
            i += step
    var total = block.sum[block_size=_BLOCK, broadcast=False](acc.reduce_add())
    if thread_idx.x == 0:
        partials.unsafe_store(Int(block_idx.x), total)


def _final_sum_kernel[
    dtype: DType
](dst: GpuPointer[dtype], partials: GpuPointer[DType.float64], count: Int64):
    var acc = Float64(0)
    var i = Int(thread_idx.x)
    while i < Int(count):
        acc += partials.unsafe_load(i)
        i += _BLOCK
    var total = block.sum[block_size=_BLOCK, broadcast=False](acc)
    if thread_idx.x == 0:
        dst.unsafe_store(0, total.cast[dtype]())


def sum_all[
    dtype: DType, //
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    size: Int,
) raises:
    """Queue dst[0] = the sum of `size` contiguous elements, accumulated in
    Float64.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output, one element.
        src: The elements.
        size: The number of elements.

    Raises:
        An error if a launch fails.
    """
    var blocks = max(1, min(_MAX_BLOCKS, ceildiv(size, _BLOCK * _WIDTH)))
    # Freed in stream order, after the second kernel has read it.
    var partials = ctx.enqueue_create_buffer[DType.float64](blocks)
    var p = partials.unsafe_ptr()
    if Int(src) % (_WIDTH * size_of[dtype]()) == 0:
        ctx.enqueue_function[_partial_sums_kernel[dtype, True]](
            p, src, Int64(size), grid_dim=blocks, block_dim=_BLOCK
        )
    else:
        ctx.enqueue_function[_partial_sums_kernel[dtype, False]](
            p, src, Int64(size), grid_dim=blocks, block_dim=_BLOCK
        )
    ctx.enqueue_function[_final_sum_kernel[dtype]](
        dst, p, Int64(blocks), grid_dim=1, block_dim=_BLOCK
    )


comptime _ROWS_PER_CHUNK = 64
"""Rows that one thread adds in the first pass of `sum_rows`."""

comptime _TARGET_THREADS = 1 << 16
"""Enough threads to keep the GPU's memory busy."""


def _sum_rows_kernel[
    dtype: DType, odtype: DType
](
    dst: GpuPointer[odtype],
    src: GpuPointer[dtype],
    rows: Int64,
    cols: Int64,
    rows_per_chunk: Int64,
):
    """dst[chunk, j] = the sum of src[i, j] over the rows of the chunk.
    Threads of a block take neighbouring columns of the same rows."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var c = Int(cols)
    if j >= c:
        return
    var chunk = Int(block_idx.y)
    var first = chunk * Int(rows_per_chunk)
    var last = min(Int(rows), first + Int(rows_per_chunk))
    var acc = Scalar[get_accum_type[dtype]()](0)
    for i in range(first, last):
        acc += src.unsafe_load(i * c + j).cast[acc.dtype]()
    dst.unsafe_store(chunk * c + j, acc.cast[odtype]())


comptime _GROUPS = 8
"""Warps per block of `_sum_rows_block_kernel`, each on its own rows."""

comptime _SMALL_ROWS = 2048
"""The most rows that `sum_rows` adds in one kernel."""


def _sum_rows_block_kernel[
    dtype: DType
](dst: GpuPointer[dtype], src: GpuPointer[dtype], rows: Int64, cols: Int64):
    """dst[j] for 32 columns per block: warp g adds rows g, g + 8, ...,
    with lane l on column j; then warp 0 adds the 8 sums in order."""
    var lane = Int(thread_idx.x) % 32
    var group = Int(thread_idx.x) // 32
    var j = Int(block_idx.x) * 32 + lane
    var c = Int(cols)
    var r = Int(rows)
    comptime AT = get_accum_type[dtype]()
    var sums = stack_allocation[
        _GROUPS * 32, Scalar[AT], address_space=AddressSpace.SHARED
    ]()
    var acc0 = Scalar[AT](0)
    var acc1 = Scalar[AT](0)
    if j < c:
        var i = group
        while i + _GROUPS < r:
            acc0 += src.unsafe_load(i * c + j).cast[AT]()
            acc1 += src.unsafe_load((i + _GROUPS) * c + j).cast[AT]()
            i += 2 * _GROUPS
        if i < r:
            acc0 += src.unsafe_load(i * c + j).cast[AT]()
    sums.unsafe_store(group * 32 + lane, acc0 + acc1)
    barrier()
    if group == 0 and j < c:
        var total = sums.unsafe_load(lane)
        comptime for g in range(1, _GROUPS):
            total += sums.unsafe_load(g * 32 + lane)
        dst.unsafe_store(j, total.cast[dtype]())


def sum_rows[
    dtype: DType, //
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    rows: Int,
    cols: Int,
) raises:
    """Queue dst[j] = the sum over i of src[i, j], for a row-major matrix.

    Up to 2048 rows, one kernel does it: each block takes 32 columns, and
    its 8 warps each add every eighth row, then add their 8 sums in order.
    For the [256 x 128] gradient of a bias, with cold caches, two kernels
    took 8.8 µs and one takes 6.4 µs.

    With more rows, a matrix with few columns, such as the [batch x 128]
    gradient of a small layer, has too few columns for one thread each to
    fill the GPU. So the rows are split into chunks: the first pass writes one row of
    partial sums per chunk, and the second adds those rows. Each thread
    adds its rows in order, in `dtype` like the CPU `sum_rows` (16-bit
    elements in float32, partial sums included); no atomics, so the result
    is the same on every run.

    Parameters:
        dtype: The element type.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output, `cols` elements.
        src: The matrix, `rows` x `cols` contiguous elements.
        rows: The number of rows.
        cols: The number of columns.

    Raises:
        An error if a launch fails.
    """
    if cols == 0:
        return
    if rows <= _SMALL_ROWS:
        # One kernel: 8 warps per block share the rows of 32 columns.
        ctx.enqueue_function[_sum_rows_block_kernel[dtype]](
            dst,
            src,
            Int64(rows),
            Int64(cols),
            grid_dim=ceildiv(cols, 32),
            block_dim=32 * _GROUPS,
        )
        return
    # Up to 256 threads per block, a multiple of a 32-thread warp.
    var threads = min(_BLOCK, ceildiv(cols, 32) * 32)
    var col_blocks = ceildiv(cols, threads)
    var chunks = min(
        max(1, ceildiv(rows, _ROWS_PER_CHUNK)),
        max(1, ceildiv(_TARGET_THREADS, cols)),
    )
    var per_chunk = max(1, ceildiv(rows, chunks))
    chunks = max(1, ceildiv(rows, per_chunk))
    if chunks == 1:
        ctx.enqueue_function[_sum_rows_kernel[dtype, dtype]](
            dst,
            src,
            Int64(rows),
            Int64(cols),
            Int64(max(rows, 1)),
            grid_dim=(col_blocks, 1),
            block_dim=threads,
        )
        return
    # Freed in stream order, after the second pass has read it.
    comptime AT = get_accum_type[dtype]()
    var partials = ctx.enqueue_create_buffer[AT](chunks * cols)
    var p = partials.unsafe_ptr()
    ctx.enqueue_function[_sum_rows_kernel[dtype, AT]](
        p,
        src,
        Int64(rows),
        Int64(cols),
        Int64(per_chunk),
        grid_dim=(col_blocks, chunks),
        block_dim=threads,
    )
    ctx.enqueue_function[_sum_rows_kernel[AT, dtype]](
        dst,
        p,
        Int64(chunks),
        Int64(cols),
        Int64(chunks),
        grid_dim=(col_blocks, 1),
        block_dim=threads,
    )


def _channel_partials_kernel[
    dtype: DType
](
    partials: GpuPointer[DType.float64],
    src: GpuPointer[dtype],
    batch: Int64,
    channels: Int64,
    plane: Int64,
    per_chunk: Int64,
):
    """Block (channel, chunk): the sum of the channel over the images of
    the chunk. The block adds its threads' sums in Float64.

    A thread adds its elements in float32 (Float64 for Float64 data), and
    keeps the rounding error of every add in a second float32 sum
    (Knuth's TwoSum), which it adds at the end: a thread adds a chunk's
    images times plane / 256 elements, thousands with many channels, and
    a plain float32 sum of 4,096 equal elements was off by 3e-5. Float64
    throughout ran at the Float64 rate of a consumer GPU, 1/64 of
    float32: 237k cycles for 256 x 32 x 28 x 28, 3x the time to read
    it."""
    comptime AT = DType.float64 if dtype == DType.float64 else DType.float32
    var c = Int(block_idx.x)
    var chunk = Int(block_idx.y)
    var first = chunk * Int(per_chunk)
    var last = min(Int(batch), first + Int(per_chunk))
    var acc = Scalar[AT](0)
    var lost = Scalar[AT](0)
    for img in range(first, last):
        var base = (img * Int(channels) + c) * Int(plane)
        var q = Int(thread_idx.x)
        while q < Int(plane):
            var x = src.unsafe_load(base + q).cast[AT]()
            comptime if AT == DType.float64:
                acc += x
            else:
                # acc + x = t + e exactly, for any sizes of acc and x.
                var t = acc + x
                var part = t - acc
                lost += (acc - (t - part)) + (x - part)
                acc = t
            q += _BLOCK
    var total = block.sum[block_size=_BLOCK, broadcast=False](
        acc.cast[DType.float64]() + lost.cast[DType.float64]()
    )
    if thread_idx.x == 0:
        partials.unsafe_store(chunk * Int(channels) + c, total)


def _channel_total_kernel[
    dtype: DType, accumulate: Bool
](
    dst: GpuPointer[dtype],
    partials: GpuPointer[DType.float64],
    channels: Int64,
    chunks: Int64,
):
    var c = Int(global_idx.x)
    if c >= Int(channels):
        return
    var acc = Float64(0)
    for j in range(Int(chunks)):
        acc += partials.unsafe_load(j * Int(channels) + c)
    comptime if accumulate:
        acc += Float64(dst.unsafe_load(c))
    dst.unsafe_store(c, acc.cast[dtype]())


def channel_sums[
    dtype: DType, //, accumulate: Bool = False
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    src: GpuPointer[dtype],
    batch: Int,
    channels: Int,
    plane: Int,
) raises:
    """Queue dst[c] = (or +=) the sum of channel c of an NCHW tensor: the
    bias gradient of a convolution.

    Blocks add a channel over a chunk of images, each thread in float32
    with the rounding errors of its adds kept, and the threads in Float64;
    one thread per channel adds the chunks in order: no atomics. The sum
    is the Float64 sum rounded to `dtype`.

    Parameters:
        dtype: The element type.
        accumulate: Whether to add to `dst` instead of overwriting it.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The sums, [channels].
        src: The tensor, [batch, channels, plane], contiguous.
        batch: Images.
        channels: Channels.
        plane: Elements per channel and image.

    Raises:
        An error if a launch fails.
    """
    if channels == 0:
        return
    # About four blocks per SM, whole images per block.
    var chunks = max(1, min(batch, ceildiv(4 * sm_count(ctx), channels)))
    var per_chunk = ceildiv(max(batch, 1), chunks)
    chunks = max(1, ceildiv(batch, per_chunk))
    var partials = ctx.enqueue_create_buffer[DType.float64](chunks * channels)
    var p = partials.unsafe_ptr()
    ctx.enqueue_function[_channel_partials_kernel[dtype]](
        p,
        src,
        Int64(batch),
        Int64(channels),
        Int64(plane),
        Int64(per_chunk),
        grid_dim=(channels, chunks),
        block_dim=_BLOCK,
    )
    ctx.enqueue_function[_channel_total_kernel[dtype, accumulate]](
        dst,
        p,
        Int64(channels),
        Int64(chunks),
        grid_dim=ceildiv(channels, _BLOCK),
        block_dim=_BLOCK,
    )
