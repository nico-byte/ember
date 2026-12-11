"""Elementwise kernels for the GPU.

They apply the same SIMD formulas as the CPU loops (`add`, `relu`, ...,
from `ember.kernels.cpu.elementwise` and `ember.kernels.cpu.activation`),
so the CPU and the GPU compute each element the same way. Each thread
handles `_WIDTH` consecutive elements, 16 bytes (4 of float32, 8 of
bfloat16); the last thread of an odd-sized tensor handles the rest one by
one.

When every pointer is 16-byte aligned, as new GPU buffers are, the kernel
is compiled with that alignment and each thread reads each input with one
16-byte load. Without it, the compiler must assume 4-byte alignment and
splits each vector into four 4-byte loads. Views that start elsewhere use
that slower form.

The launch functions queue the kernel on the context's stream and return
without waiting.
"""

from std.math import ceildiv
from std.sys import size_of

from max.gpu import global_idx
from max.gpu.host import DeviceAttribute, DeviceContext

from ember.kernels.cpu.elementwise import BinaryFn, UnaryFn

comptime GpuPointer[dtype: DType] = MutPointer[Scalar[dtype], MutAnyOrigin]
"""A pointer to GPU memory, as kernels take it.

Parameters:
    dtype: The element type.
"""

comptime _BLOCK = 256
"""Threads per block."""

comptime _WIDTH[dtype: DType] = (
    4 if size_of[dtype]() >= 4 else 16 // size_of[dtype]()
)
"""Elements per thread: 16-byte loads for float32 and 16-bit types."""


comptime _ALIGNED[dtype: DType] = _WIDTH[dtype] * size_of[dtype]()
"""The alignment of a full vector, in bytes."""


@always_inline
def _blocks[dtype: DType](size: Int) -> Int:
    return max(1, ceildiv(ceildiv(size, _WIDTH[dtype]), _BLOCK))


@always_inline
def sm_count(ctx: DeviceContext) raises -> Int:
    """The streaming multiprocessors of the GPU of `ctx`; launches size their
    grids and splits by it.

    Args:
        ctx: The context of the GPU.

    Returns:
        The number of multiprocessors.

    Raises:
        An error if the driver does not answer.
    """
    return Int(ctx.get_attribute(DeviceAttribute.MULTIPROCESSOR_COUNT))


def _aligned[dtype: DType](a: GpuPointer[dtype], b: GpuPointer[dtype]) -> Bool:
    """Whether both pointers are aligned to a full vector."""
    return (Int(a) | Int(b)) % _ALIGNED[dtype] == 0


def _unary_kernel[
    dtype: DType, aligned: Bool, f: UnaryFn[dtype]
](dst: GpuPointer[dtype], a: GpuPointer[dtype], size: Int64):
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var n = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= n:
        dst.unsafe_store[alignment=align](
            i,
            f[_WIDTH[dtype]](
                a.unsafe_load[width=_WIDTH[dtype], alignment=align](i)
            ),
        )
    else:
        for j in range(i, n):
            dst.unsafe_store(j, f[1](a.unsafe_load(j)))


def _binary_kernel[
    dtype: DType, aligned: Bool, f: BinaryFn[dtype]
](
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    size: Int64,
):
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var n = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= n:
        dst.unsafe_store[alignment=align](
            i,
            f[_WIDTH[dtype]](
                a.unsafe_load[width=_WIDTH[dtype], alignment=align](i),
                b.unsafe_load[width=_WIDTH[dtype], alignment=align](i),
            ),
        )
    else:
        for j in range(i, n):
            dst.unsafe_store(j, f[1](a.unsafe_load(j), b.unsafe_load(j)))


def _binary_scalar_kernel[
    dtype: DType, aligned: Bool, f: BinaryFn[dtype]
](dst: GpuPointer[dtype], a: GpuPointer[dtype], b: Scalar[dtype], size: Int64):
    var i = Int(global_idx.x) * _WIDTH[dtype]
    var n = Int(size)
    comptime align = _ALIGNED[dtype] if aligned else size_of[dtype]()
    if i + _WIDTH[dtype] <= n:
        dst.unsafe_store[alignment=align](
            i,
            f[_WIDTH[dtype]](
                a.unsafe_load[width=_WIDTH[dtype], alignment=align](i),
                SIMD[dtype, _WIDTH[dtype]](b),
            ),
        )
    else:
        for j in range(i, n):
            dst.unsafe_store(j, f[1](a.unsafe_load(j), b))


def unary[
    dtype: DType, //, f: UnaryFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    size: Int,
) raises:
    """Queue dst[i] = f(a[i]) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `a`.
        a: The input.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    if _aligned(dst, a):
        ctx.enqueue_function[_unary_kernel[dtype, True, f]](
            dst, a, Int64(size), grid_dim=_blocks[dtype](size), block_dim=_BLOCK
        )
    else:
        ctx.enqueue_function[_unary_kernel[dtype, False, f]](
            dst, a, Int64(size), grid_dim=_blocks[dtype](size), block_dim=_BLOCK
        )


def binary[
    dtype: DType, //, f: BinaryFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: GpuPointer[dtype],
    size: Int,
) raises:
    """Queue dst[i] = f(a[i], b[i]) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `a` or `b`.
        a: The first input.
        b: The second input.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    if _aligned(dst, a) and _aligned(b, b):
        ctx.enqueue_function[_binary_kernel[dtype, True, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )
    else:
        ctx.enqueue_function[_binary_kernel[dtype, False, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )


def binary_scalar[
    dtype: DType, //, f: BinaryFn[dtype]
](
    ctx: DeviceContext,
    dst: GpuPointer[dtype],
    a: GpuPointer[dtype],
    b: Scalar[dtype],
    size: Int,
) raises:
    """Queue dst[i] = f(a[i], b) for `size` contiguous elements.

    Parameters:
        dtype: The element type.
        f: The function.

    Args:
        ctx: The context of the GPU that holds the memory.
        dst: The output; it may be `a`.
        a: The input.
        b: The scalar second operand.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    if _aligned(dst, a):
        ctx.enqueue_function[_binary_scalar_kernel[dtype, True, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )
    else:
        ctx.enqueue_function[_binary_scalar_kernel[dtype, False, f]](
            dst,
            a,
            b,
            Int64(size),
            grid_dim=_blocks[dtype](size),
            block_dim=_BLOCK,
        )


def _cast_kernel[
    src: DType, dst: DType, aligned: Bool
](out_: GpuPointer[dst], a: GpuPointer[src], size: Int64):
    comptime W = _WIDTH[src] if size_of[src]() >= size_of[dst]() else _WIDTH[
        dst
    ]
    var i = Int(global_idx.x) * W
    var n = Int(size)
    if i + W <= n:
        comptime if aligned:
            out_.unsafe_store[alignment=W * size_of[dst]()](
                i,
                a.unsafe_load[width=W, alignment=W * size_of[src]()](i).cast[
                    dst
                ](),
            )
        else:
            out_.unsafe_store(i, a.unsafe_load[width=W](i).cast[dst]())
    else:
        for j in range(i, n):
            out_.unsafe_store(j, a.unsafe_load(j).cast[dst]())


def cast[
    src: DType, dst: DType, //
](
    ctx: DeviceContext,
    out_: GpuPointer[dst],
    a: GpuPointer[src],
    size: Int,
) raises:
    """Queue out_[i] = a[i] converted to `dst` (to nearest, ties to even),
    for `size` contiguous elements.

    Parameters:
        src: The element type of the input.
        dst: The element type of the output.

    Args:
        ctx: The context of the GPU that holds the memory.
        out_: The output.
        a: The input.
        size: The number of elements.

    Raises:
        An error if the launch fails.
    """
    if size == 0:
        return
    comptime W = _WIDTH[src] if size_of[src]() >= size_of[dst]() else _WIDTH[
        dst
    ]
    var blocks = max(1, ceildiv(ceildiv(size, W), _BLOCK))
    if (Int(a) % (W * size_of[src]())) | (
        Int(out_) % (W * size_of[dst]())
    ) == 0:
        ctx.enqueue_function[_cast_kernel[src, dst, True]](
            out_, a, Int64(size), grid_dim=blocks, block_dim=_BLOCK
        )
    else:
        ctx.enqueue_function[_cast_kernel[src, dst, False]](
            out_, a, Int64(size), grid_dim=blocks, block_dim=_BLOCK
        )
