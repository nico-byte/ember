"""2D convolution and max pooling over NCHW images, without a tape.

`conv2d` multiplies the weight with the im2col matrix of a few images at a
time. A chunk's buffers hold at most `CONV_CHUNK_ELEMENTS` elements, so the extra
memory does not grow with the batch, and the matrix stays in the cache.
"""

from std.algorithm import vectorize
from std.sys import simd_width_of

from ember.kernels.cpu.conv import (
    ConvGeometry,
    col2im_add,
    im2col,
    max_pool,
    max_pool_backward,
)
from ember.kernels.cpu.parallel import parallel_for
from ember.ops.matmul import matmul_into, matmul_nt_into, matmul_tn_into
from ember.tensor import Tensor


comptime CONV_CHUNK_ELEMENTS = 1 << 20
"""The most elements of the two buffers of a chunk, its im2col matrix and
its product: 4 MB as float32."""


def conv_geometry[
    dtype: DType
](
    x: Tensor[dtype], weight: Tensor[dtype], stride: Int, padding: Int
) raises -> ConvGeometry:
    """Check the shapes of a convolution and return its sizes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width], contiguous.
        weight: The weight, [out_channels, channels, kernel_h, kernel_w],
            contiguous.
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The sizes.

    Raises:
        An error if the shapes do not fit.
    """
    if x.rank() != 4 or weight.rank() != 4:
        raise Error(
            "conv2d: input ",
            x.layout,
            " and weight ",
            weight.layout,
            " must be 4D",
        )
    if not x.is_contiguous() or not weight.is_contiguous():
        raise Error("conv2d: input and weight must be contiguous")
    if weight.layout.shape[1] != x.layout.shape[1]:
        raise Error(
            "conv2d: the input has ",
            x.layout.shape[1],
            " channels, the weight expects ",
            weight.layout.shape[1],
        )
    if stride < 1 or padding < 0:
        raise Error("conv2d: stride must be positive and padding not negative")
    var g = ConvGeometry(
        x.layout.shape[0],
        x.layout.shape[1],
        x.layout.shape[2],
        x.layout.shape[3],
        weight.layout.shape[2],
        weight.layout.shape[3],
        stride,
        padding,
    )
    if g.out_h() < 1 or g.out_w() < 1:
        raise Error("conv2d: the kernel is larger than the padded input ", g)
    return g


def chunk_images(g: ConvGeometry, out_channels: Int) -> Int:
    """How many images one chunk holds.

    Args:
        g: The sizes.
        out_channels: The output channels.

    Returns:
        At least 1, at most the batch.
    """
    var per_image = (g.patch() + out_channels) * g.positions()
    return max(1, min(g.batch, CONV_CHUNK_ELEMENTS // per_image))


def conv2d[
    dtype: DType
](
    x: Tensor[dtype],
    weight: Tensor[dtype],
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Tensor[dtype]:
    """2D convolution without a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    return _conv2d(x, weight, Tensor[dtype](0), False, stride, padding)


def conv2d[
    dtype: DType
](
    x: Tensor[dtype],
    weight: Tensor[dtype],
    bias: Tensor[dtype],
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Tensor[dtype]:
    """2D convolution with a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        bias: The bias, [out_channels].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    if bias.size != weight.layout.shape[0]:
        raise Error(
            "conv2d: bias ",
            bias.layout,
            " does not match ",
            weight.layout.shape[0],
            " output channels",
        )
    return _conv2d(x, weight, bias, True, stride, padding)


def _conv2d[
    dtype: DType
](
    x: Tensor[dtype],
    weight: Tensor[dtype],
    bias: Tensor[dtype],
    has_bias: Bool,
    stride: Int,
    padding: Int,
) raises -> Tensor[dtype]:
    var g = conv_geometry(x, weight, stride, padding)
    var oc = weight.layout.shape[0]
    var p = g.positions()
    var k = g.patch()
    var y = Tensor[dtype].uninitialized([g.batch, oc, g.out_h(), g.out_w()])
    var nc = chunk_images(g, oc)
    var cols_buf = Tensor[dtype].uninitialized([k * nc * p])
    var out_buf = Tensor[dtype].uninitialized([oc * nc * p])
    var w2 = weight.view([oc, k])
    for first in range(0, g.batch, nc):
        var count = min(nc, g.batch - first)
        var cols = cols_buf._prefix_view([k, count * p])
        im2col(cols.unsafe_ptr(), x.unsafe_ptr(), g, first, count)
        var out = out_buf._prefix_view([oc, count * p])
        matmul_into(out, w2, cols)
        scatter_chunk(y, out, bias, has_bias, first, count)
    return y^


def scatter_chunk[
    dtype: DType
](
    mut y: Tensor[dtype],
    chunk: Tensor[dtype],
    bias: Tensor[dtype],
    has_bias: Bool,
    first: Int,
    count: Int,
):
    """Copy a chunk's product [oc, count * p] into the NCHW output, adding
    the bias.

    Parameters:
        dtype: The element type.

    Args:
        y: The output, [batch, oc, out_h, out_w].
        chunk: The product of the chunk, [oc, count * positions].
        bias: The bias, [oc]; ignored without `has_bias`.
        has_bias: Whether to add the bias.
        first: The first image of the chunk.
        count: The images in the chunk.
    """
    var oc = y.layout.shape[1]
    var p = y.layout.shape[2] * y.layout.shape[3]
    var dst = y.unsafe_ptr()
    var src = chunk.unsafe_ptr()
    var b = bias.unsafe_ptr()

    def copy(
        task: Int,
    ) {
        imm dst,
        imm src,
        imm b,
        imm has_bias,
        imm oc,
        imm p,
        imm first,
        imm count,
    }:
        var img = task // oc
        var c = task % oc
        var d = dst.unsafe_offset(((first + img) * oc + c) * p)
        var s = src.unsafe_offset(c * count * p + img * p)
        var shift = b.unsafe_load(c) if has_bias else Scalar[dtype](0)

        def body[w: Int](i: Int) {imm d, imm s, imm shift}:
            d.unsafe_store(i, s.unsafe_load[width=w](i) + shift)

        vectorize[simd_width_of[dtype]()](p, body)

    parallel_for(count * oc, p, copy)


def gather_chunk[
    dtype: DType
](mut chunk: Tensor[dtype], dy: Tensor[dtype], first: Int, count: Int):
    """Copy images of an NCHW gradient into the chunk layout
    [oc, count * positions]; the reverse of `scatter_chunk`.

    Parameters:
        dtype: The element type.

    Args:
        chunk: The chunk, [oc, count * positions].
        dy: The gradient, [batch, oc, out_h, out_w].
        first: The first image of the chunk.
        count: The images in the chunk.
    """
    var oc = dy.layout.shape[1]
    var p = dy.layout.shape[2] * dy.layout.shape[3]
    var dst = chunk.unsafe_ptr()
    var src = dy.unsafe_ptr()

    def copy(task: Int) {imm dst, imm src, imm oc, imm p, imm first, imm count}:
        var img = task // oc
        var c = task % oc
        var d = dst.unsafe_offset(c * count * p + img * p)
        var s = src.unsafe_offset(((first + img) * oc + c) * p)

        def body[w: Int](i: Int) {imm d, imm s}:
            d.unsafe_store(i, s.unsafe_load[width=w](i))

        vectorize[simd_width_of[dtype]()](p, body)

    parallel_for(count * oc, p, copy)


def channel_sums[dtype: DType](dy: Tensor[dtype]) -> Tensor[dtype]:
    """The sum of an NCHW tensor over batch, height and width: the bias
    gradient of a convolution.

    Parameters:
        dtype: The element type.

    Args:
        dy: The gradient, [batch, channels, height, width], contiguous.

    Returns:
        The sums, [channels].
    """
    var n = dy.layout.shape[0]
    var oc = dy.layout.shape[1]
    var p = dy.layout.shape[2] * dy.layout.shape[3]
    var db = Tensor[dtype].uninitialized([oc])
    var dst = db.unsafe_ptr()
    var src = dy.unsafe_ptr()

    def sum_channel(c: Int) {imm dst, imm src, imm n, imm oc, imm p}:
        comptime w = simd_width_of[dtype]()
        var acc = SIMD[dtype, w](0)
        var tail = Scalar[dtype](0)
        var main = p // w * w
        for img in range(n):
            var s = src.unsafe_offset((img * oc + c) * p)
            for i in range(0, main, w):
                acc += s.unsafe_load[width=w](i)
            for i in range(main, p):
                tail += s.unsafe_load(i)
        dst.unsafe_store(c, acc.reduce_add() + tail)

    parallel_for(oc, n * p, sum_channel)
    return db^


def conv2d_input_grad[
    dtype: DType
](dy: Tensor[dtype], weight: Tensor[dtype], g: ConvGeometry) raises -> Tensor[
    dtype
]:
    """The gradient of a convolution with respect to its input.

    Parameters:
        dtype: The element type.

    Args:
        dy: The output gradient, [batch, oc, out_h, out_w], contiguous.
        weight: The weight, [oc, channels, kernel_h, kernel_w].
        g: The sizes of the forward pass.

    Returns:
        The input gradient, [batch, channels, height, width].

    Raises:
        An error if a matrix product fails.
    """
    var oc = weight.layout.shape[0]
    var p = g.positions()
    var k = g.patch()
    var nc = chunk_images(g, oc)
    var dx = Tensor[dtype]([g.batch, g.channels, g.height, g.width], 0)
    var dy_buf = Tensor[dtype].uninitialized([oc * nc * p])
    var dcols_buf = Tensor[dtype].uninitialized([k * nc * p])
    var w2 = weight.view([oc, k])
    for first in range(0, g.batch, nc):
        var count = min(nc, g.batch - first)
        var dyc = dy_buf._prefix_view([oc, count * p])
        gather_chunk(dyc, dy, first, count)
        var dcols = dcols_buf._prefix_view([k, count * p])
        # dcols = Wᵀ dy
        matmul_tn_into(dcols, w2, dyc)
        col2im_add(dx.unsafe_ptr(), dcols.unsafe_ptr(), g, first, count)
    return dx^


def conv2d_weight_grad[
    dtype: DType
](
    mut dw: Tensor[dtype],
    x: Tensor[dtype],
    dy: Tensor[dtype],
    g: ConvGeometry,
    *,
    accumulate: Bool,
) raises:
    """Write or add the gradient of a convolution with respect to its
    weight.

    The im2col matrix is built again, a chunk at a time, instead of being
    kept from the forward pass.

    Parameters:
        dtype: The element type.

    Args:
        dw: The weight gradient, [oc, channels, kernel_h, kernel_w],
            contiguous.
        x: The input of the forward pass.
        dy: The output gradient, [batch, oc, out_h, out_w], contiguous.
        g: The sizes of the forward pass.
        accumulate: If True, add to `dw`; otherwise overwrite it.

    Raises:
        An error if a matrix product fails.
    """
    var oc = dw.layout.shape[0]
    var p = g.positions()
    var k = g.patch()
    var nc = chunk_images(g, oc)
    var dy_buf = Tensor[dtype].uninitialized([oc * nc * p])
    var cols_buf = Tensor[dtype].uninitialized([k * nc * p])
    var dw2 = dw.view([oc, k])
    for first in range(0, g.batch, nc):
        var count = min(nc, g.batch - first)
        var dyc = dy_buf._prefix_view([oc, count * p])
        gather_chunk(dyc, dy, first, count)
        var cols = cols_buf._prefix_view([k, count * p])
        im2col(cols.unsafe_ptr(), x.unsafe_ptr(), g, first, count)
        # dW (+)= dy colsᵀ
        matmul_nt_into(dw2, dyc, cols, accumulate=accumulate or first > 0)


def pool_geometry[
    dtype: DType
](x: Tensor[dtype], kernel: Int, stride: Int) raises -> ConvGeometry:
    """Check the input of a max pooling and return its sizes.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width], contiguous.
        kernel: The window size.
        stride: The step between windows.

    Returns:
        The sizes.

    Raises:
        An error if the input is not 4D and contiguous or the window does
        not fit.
    """
    if x.rank() != 4 or not x.is_contiguous():
        raise Error(
            "max_pool2d: the input ", x.layout, " must be 4D and contiguous"
        )
    if kernel < 1 or stride < 1:
        raise Error("max_pool2d: kernel and stride must be positive")
    var g = ConvGeometry(
        x.layout.shape[0],
        x.layout.shape[1],
        x.layout.shape[2],
        x.layout.shape[3],
        kernel,
        kernel,
        stride,
        0,
    )
    if g.out_h() < 1 or g.out_w() < 1:
        raise Error("max_pool2d: the window is larger than the input ", g)
    return g


def max_pool2d[
    dtype: DType
](x: Tensor[dtype], kernel: Int, stride: Int = 0) raises -> Tensor[dtype]:
    """Max pooling over square windows, as `torch.nn.functional.max_pool2d`
    without padding.

    Parameters:
        dtype: The element type.

    Args:
        x: The input, [batch, channels, height, width].
        kernel: The window size.
        stride: The step between windows; 0 means `kernel`.

    Returns:
        The output, [batch, channels, out_h, out_w].

    Raises:
        An error if the input does not fit.
    """
    var g = pool_geometry(x, kernel, stride if stride > 0 else kernel)
    var y = Tensor[dtype].uninitialized(
        [g.batch, g.channels, g.out_h(), g.out_w()]
    )
    max_pool(y.unsafe_ptr(), x.unsafe_ptr(), g)
    return y^


def max_pool2d_backward[
    dtype: DType
](
    x: Tensor[dtype], dy: Tensor[dtype], kernel: Int, stride: Int = 0
) raises -> Tensor[dtype]:
    """The input gradient of `max_pool2d`.

    The position of each maximum is found again from `x`; the forward pass
    keeps no indices.

    Parameters:
        dtype: The element type.

    Args:
        x: The input of the forward pass.
        dy: The output gradient.
        kernel: The window size.
        stride: The step between windows; 0 means `kernel`.

    Returns:
        The input gradient, with the shape of `x`.

    Raises:
        An error if the shapes do not fit.
    """
    var g = pool_geometry(x, kernel, stride if stride > 0 else kernel)
    if (
        dy.layout.shape != [g.batch, g.channels, g.out_h(), g.out_w()]
        or not dy.is_contiguous()
    ):
        raise Error(
            "max_pool2d_backward: the gradient ", dy.layout, " does not fit ", g
        )
    var dx = Tensor[dtype].uninitialized(x.layout.shape)
    max_pool_backward(dx.unsafe_ptr(), x.unsafe_ptr(), dy.unsafe_ptr(), g)
    return dx^
