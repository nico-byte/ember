"""2D convolution and max pooling over NCHW images, without a tape.

`conv2d` splits the batch into one range of images per core. Each core
builds the im2col matrix of a few of its images at a time, at most
`CONV_TASK_ELEMENTS` elements with the product, and multiplies it with the
weight on its own thread. The extra memory does not grow with the batch,
and each core's matrices stay in its cache.
"""

from std.algorithm import vectorize
from std.memory import unsafe_memset_zero
from std.sys import num_logical_cores, num_physical_cores, simd_width_of
from max.algorithm import parallelize

from ember.kernels.cpu.conv import (
    ConvGeometry,
    col2im_add,
    im2col,
    max_pool,
    max_pool_backward,
)
from ember.kernels.cpu.gemm import gemm
from ember.kernels.cpu.parallel import PARALLEL_GRAIN, parallel_for
from ember.tensor import Tensor


comptime CONV_TASK_ELEMENTS = 1 << 18
"""The most elements of one core's two buffers, its im2col matrix and its
product: 1 MB as float32."""

comptime _SIZE_HINT = 4096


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


@fieldwise_init
struct _Split(ImplicitlyCopyable):
    """How a convolution splits the batch: `tasks` ranges of `per_task`
    images, each worked through `chunk` images at a time."""

    var tasks: Int
    var per_task: Int
    var chunk: Int


def _split(g: ConvGeometry, out_channels: Int) -> _Split:
    var per_image = (g.patch() + out_channels) * g.positions()
    var tasks = max(
        1,
        min(
            num_physical_cores(), g.batch, g.batch * per_image // PARALLEL_GRAIN
        ),
    )
    var per_task = (g.batch + tasks - 1) // tasks
    tasks = (g.batch + per_task - 1) // per_task
    var chunk = max(1, min(per_task, CONV_TASK_ELEMENTS // per_image))
    return _Split(tasks, per_task, chunk)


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
    var s = _split(g, oc)
    var yp = y.unsafe_ptr()
    var xp = x.unsafe_ptr()
    var wp = weight.unsafe_ptr()
    var bp = bias.unsafe_ptr()

    def task(
        t: Int,
    ) {
        imm yp,
        imm xp,
        imm wp,
        imm bp,
        imm has_bias,
        imm g,
        imm s,
        imm oc,
        imm p,
        imm k,
    }:
        var cols_buf = Tensor[dtype].uninitialized([k * s.chunk * p])
        var out_buf = Tensor[dtype].uninitialized([oc * s.chunk * p])
        var w2 = Tensor[dtype].unsafe_from_pointer(wp, (oc, k))
        var end = min(g.batch, (t + 1) * s.per_task)
        for first in range(t * s.per_task, end, s.chunk):
            var count = min(s.chunk, end - first)
            var cols = Tensor[dtype].unsafe_from_pointer(
                cols_buf.unsafe_ptr(), (k, count * p)
            )
            im2col(cols.unsafe_ptr(), xp, g, first, count)
            var out = Tensor[dtype].unsafe_from_pointer(
                out_buf.unsafe_ptr(), (oc, count * p)
            )
            gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, serial=True](out, w2, cols)
            # [oc, count * p] -> images [count, oc, p], adding the bias.
            for img in range(count):
                for c in range(oc):
                    var d = yp.unsafe_offset(((first + img) * oc + c) * p)
                    var src = out.unsafe_ptr().unsafe_offset(
                        c * count * p + img * p
                    )
                    var shift = bp.unsafe_load(c) if has_bias else Scalar[
                        dtype
                    ](0)

                    def add_bias[w: Int](i: Int) {imm d, imm src, imm shift}:
                        d.unsafe_store(i, src.unsafe_load[width=w](i) + shift)

                    vectorize[simd_width_of[dtype]()](p, add_bias)
        _ = cols_buf^
        _ = out_buf^

    _parallel(s.tasks, task)
    _ = x
    _ = weight
    _ = bias
    return y^


@always_inline
def _parallel[func: def(Int) -> None, //](tasks: Int, task: func):
    if tasks == 1:
        task(0)
    else:
        parallelize(task, tasks, tasks)


@always_inline
def _gather_dy[
    dtype: DType
](
    dst: MutPointer[Scalar[dtype], _],
    dy: Pointer[Scalar[dtype], _],
    oc: Int,
    p: Int,
    first: Int,
    count: Int,
):
    """Images [first, first + count) of an NCHW gradient in the chunk layout
    [oc, count * p]."""
    for img in range(count):
        for c in range(oc):
            var d = dst.unsafe_offset(c * count * p + img * p)
            var s = dy.unsafe_offset(((first + img) * oc + c) * p)

            def copy[w: Int](i: Int) {imm d, imm s}:
                d.unsafe_store(i, s.unsafe_load[width=w](i))

            vectorize[simd_width_of[dtype]()](p, copy)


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
        An error if the gradient does not fit.
    """
    var oc = weight.layout.shape[0]
    if (
        dy.layout.shape != [g.batch, oc, g.out_h(), g.out_w()]
        or not dy.is_contiguous()
    ):
        raise Error(
            "conv2d: the output gradient ", dy.layout, " does not fit ", g
        )
    var p = g.positions()
    var k = g.patch()
    var plane = g.channels * g.height * g.width
    var dx = Tensor[dtype].uninitialized(
        [g.batch, g.channels, g.height, g.width]
    )
    var s = _split(g, oc)
    var dxp = dx.unsafe_ptr()
    var dyp = dy.unsafe_ptr()
    var wp = weight.unsafe_ptr()

    def task(
        t: Int,
    ) {imm dxp, imm dyp, imm wp, imm g, imm s, imm oc, imm p, imm k, imm plane}:
        var dy_buf = Tensor[dtype].uninitialized([oc * s.chunk * p])
        var dcols_buf = Tensor[dtype].uninitialized([k * s.chunk * p])
        var w2 = Tensor[dtype].unsafe_from_pointer(wp, (oc, k))
        var start = t * s.per_task
        var end = min(g.batch, start + s.per_task)
        unsafe_memset_zero(
            dxp.unsafe_offset(start * plane), (end - start) * plane
        )
        for first in range(start, end, s.chunk):
            var count = min(s.chunk, end - first)
            var dyc = Tensor[dtype].unsafe_from_pointer(
                dy_buf.unsafe_ptr(), (oc, count * p)
            )
            _gather_dy(dyc.unsafe_ptr(), dyp, oc, p, first, count)
            var dcols = Tensor[dtype].unsafe_from_pointer(
                dcols_buf.unsafe_ptr(), (k, count * p)
            )
            # dcols = Wᵀ dy
            gemm[
                _SIZE_HINT,
                _SIZE_HINT,
                _SIZE_HINT,
                transpose_a=True,
                serial=True,
            ](dcols, w2, dyc)
            col2im_add(dxp, dcols.unsafe_ptr(), g, first, count)
        _ = dy_buf^
        _ = dcols_buf^

    _parallel(s.tasks, task)
    _ = dy
    _ = weight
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

    Each core sums the products of its own images into a private partial
    gradient, building the im2col matrix again instead of keeping it from
    the forward pass. The partial gradients are added at the end.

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
        An error if the gradients do not fit.
    """
    var oc = dw.layout.shape[0]
    var k = g.patch()
    if dw.size != oc * k or not dw.is_contiguous():
        raise Error(
            "conv2d: the weight gradient ", dw.layout, " does not fit ", g
        )
    if (
        dy.layout.shape != [g.batch, oc, g.out_h(), g.out_w()]
        or not dy.is_contiguous()
    ):
        raise Error(
            "conv2d: the output gradient ", dy.layout, " does not fit ", g
        )
    var p = g.positions()
    var s = _split(g, oc)
    # With fewer patch elements than output channels, as for a first layer
    # on gray images (9 vs 32), the transposed product [k, oc] fills the
    # GEMM's register tiles better.
    var transposed = k < oc
    var partials = Tensor[dtype].uninitialized([s.tasks * oc * k])
    var pp = partials.unsafe_ptr()
    var xp = x.unsafe_ptr()
    var dyp = dy.unsafe_ptr()

    def task(
        t: Int,
    ) {
        imm pp,
        imm xp,
        imm dyp,
        imm g,
        imm s,
        imm oc,
        imm p,
        imm k,
        imm transposed,
    }:
        var dy_buf = Tensor[dtype].uninitialized([oc * s.chunk * p])
        var cols_buf = Tensor[dtype].uninitialized([k * s.chunk * p])
        var part = Tensor[dtype].unsafe_from_pointer(
            pp.unsafe_offset(t * oc * k), (oc, k)
        )
        var part_t = Tensor[dtype].unsafe_from_pointer(
            pp.unsafe_offset(t * oc * k), (k, oc)
        )
        var start = t * s.per_task
        var end = min(g.batch, start + s.per_task)
        for first in range(start, end, s.chunk):
            var count = min(s.chunk, end - first)
            var dyc = Tensor[dtype].unsafe_from_pointer(
                dy_buf.unsafe_ptr(), (oc, count * p)
            )
            _gather_dy(dyc.unsafe_ptr(), dyp, oc, p, first, count)
            var cols = Tensor[dtype].unsafe_from_pointer(
                cols_buf.unsafe_ptr(), (k, count * p)
            )
            im2col(cols.unsafe_ptr(), xp, g, first, count)
            if transposed:
                # partᵀ (+)= cols dyᵀ
                if first == start:
                    gemm[
                        _SIZE_HINT,
                        _SIZE_HINT,
                        _SIZE_HINT,
                        transpose_b=True,
                        serial=True,
                    ](part_t, cols, dyc)
                else:
                    gemm[
                        _SIZE_HINT,
                        _SIZE_HINT,
                        _SIZE_HINT,
                        transpose_b=True,
                        accumulate=True,
                        serial=True,
                    ](part_t, cols, dyc)
            # part (+)= dy colsᵀ
            elif first == start:
                gemm[
                    _SIZE_HINT,
                    _SIZE_HINT,
                    _SIZE_HINT,
                    transpose_b=True,
                    serial=True,
                ](part, dyc, cols)
            else:
                gemm[
                    _SIZE_HINT,
                    _SIZE_HINT,
                    _SIZE_HINT,
                    transpose_b=True,
                    accumulate=True,
                    serial=True,
                ](part, dyc, cols)
        _ = dy_buf^
        _ = cols_buf^

    _parallel(s.tasks, task)

    # dw (+)= the sum of the partial gradients.
    var dst = dw.unsafe_ptr()
    var size = oc * k
    var tasks = s.tasks
    if transposed:
        for c in range(oc):
            for j in range(k):
                var acc = dst.unsafe_load(c * k + j) if accumulate else Scalar[
                    dtype
                ](0)
                for t in range(tasks):
                    acc += pp.unsafe_load(t * size + j * oc + c)
                dst.unsafe_store(c * k + j, acc)
        _ = partials^
        _ = x
        _ = dy
        return

    def reduce[
        w: Int
    ](i: Int) {imm dst, imm pp, imm size, imm tasks, imm accumulate}:
        var acc = dst.unsafe_load[width=w](i) if accumulate else SIMD[dtype, w](
            0
        )
        for t in range(tasks):
            acc += pp.unsafe_load[width=w](t * size + i)
        dst.unsafe_store(i, acc)

    vectorize[simd_width_of[dtype]()](size, reduce)
    _ = partials^
    _ = x
    _ = dy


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
