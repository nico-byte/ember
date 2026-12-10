"""Kernels for 2D convolution (im2col, col2im) and max pooling.

Images are NCHW: [batch, channels, height, width], contiguous.

The im2col matrix of a chunk of `nc` images has one row for each input
channel and kernel offset, and one column for each output position:
[C * KH * KW, nc * OH * OW]. Row `(ci * KH + ky) * KW + kx` matches the
column order of the weight [OC, C, KH, KW] seen as [OC, C * KH * KW], so the
convolution of the chunk is one matrix product, weight @ cols.
"""

from std.algorithm import vectorize
from std.sys import simd_width_of

from ember.kernels.cpu.parallel import parallel_for


@fieldwise_init
struct ConvGeometry(ImplicitlyCopyable, Writable):
    """The sizes of a 2D convolution or pooling window over NCHW images."""

    var batch: Int
    """The number of images."""
    var channels: Int
    """The input channels."""
    var height: Int
    """The input height."""
    var width: Int
    """The input width."""
    var kernel_h: Int
    """The window height."""
    var kernel_w: Int
    """The window width."""
    var stride: Int
    """The step between windows, the same in both directions."""
    var padding: Int
    """The zero rows and columns added on each side."""

    @always_inline
    def out_h(self) -> Int:
        """The output height.

        Returns:
            The number of window positions down the image.
        """
        return (
            self.height + 2 * self.padding - self.kernel_h
        ) // self.stride + 1

    @always_inline
    def out_w(self) -> Int:
        """The output width.

        Returns:
            The number of window positions across the image.
        """
        return (
            self.width + 2 * self.padding - self.kernel_w
        ) // self.stride + 1

    @always_inline
    def positions(self) -> Int:
        """The output positions of one image.

        Returns:
            The product out_h * out_w.
        """
        return self.out_h() * self.out_w()

    @always_inline
    def patch(self) -> Int:
        """The elements of one window over all input channels.

        Returns:
            The product channels * kernel_h * kernel_w.
        """
        return self.channels * self.kernel_h * self.kernel_w

    def write_to(self, mut writer: Some[Writer]):
        """Write the sizes as text.

        Args:
            writer: The destination.
        """
        writer.write(
            "[",
            self.batch,
            ", ",
            self.channels,
            ", ",
            self.height,
            ", ",
            self.width,
            "], kernel ",
            self.kernel_h,
            "x",
            self.kernel_w,
            ", stride ",
            self.stride,
            ", padding ",
            self.padding,
        )


@always_inline
def _valid_range(
    g: ConvGeometry, k: Int, extent: Int, count: Int
) -> Tuple[Int, Int]:
    """The output indices o in [lo, hi) whose input o * stride - padding + k
    lies inside [0, extent)."""
    # o * s - p + k >= 0  <=>  o >= ceil((p - k) / s)
    var lo = max(0, (g.padding - k + g.stride - 1) // g.stride)
    # o * s - p + k <= extent - 1  <=>  o <= floor((extent - 1 + p - k) / s)
    var top = extent - 1 + g.padding - k
    var hi = 0 if top < 0 else min(count, top // g.stride + 1)
    return (lo, max(lo, hi))


def im2col[
    dtype: DType, //
](
    cols: MutPointer[Scalar[dtype], _],
    x: Pointer[Scalar[dtype], _],
    g: ConvGeometry,
    first: Int,
    count: Int,
):
    """Write the im2col matrix of images [first, first + count).

    Args:
        cols: The output, [patch, count * positions], contiguous.
        x: The images, [batch, channels, height, width], contiguous.
        g: The sizes.
        first: The first image.
        count: The number of images.
    """
    var oh = g.out_h()
    var ow = g.out_w()
    var p = oh * ow
    var kk = g.kernel_h * g.kernel_w
    var row_len = count * p
    var plane = g.height * g.width

    # One call per (row, image) pair: a row of `positions` elements.
    def fill(
        task: Int,
    ) {
        imm cols,
        imm x,
        imm g,
        imm first,
        imm count,
        imm oh,
        imm ow,
        imm p,
        imm kk,
        imm row_len,
        imm plane,
    }:
        var row = task // count
        var img = task % count
        var ci = row // kk
        var ky = (row % kk) // g.kernel_w
        var kx = row % g.kernel_w
        var src = x.unsafe_offset(((first + img) * g.channels + ci) * plane)
        var dst = cols.unsafe_offset(row * row_len + img * p)
        var xs = _valid_range(g, kx, g.width, ow)
        for oy in range(oh):
            var d = dst.unsafe_offset(oy * ow)
            var iy = oy * g.stride - g.padding + ky
            if iy < 0 or iy >= g.height:
                for ox in range(ow):
                    d.unsafe_store(ox, 0)
                continue
            var s = src.unsafe_offset(iy * g.width - g.padding + kx)
            for ox in range(xs[0]):
                d.unsafe_store(ox, 0)
            if g.stride == 1:
                comptime w = simd_width_of[dtype]()

                def copy[width: Int](i: Int) {imm d, imm s, imm xs}:
                    var j = xs[0] + i
                    d.unsafe_store(j, s.unsafe_load[width=width](j))

                vectorize[w](xs[1] - xs[0], copy)
            else:
                for ox in range(xs[0], xs[1]):
                    d.unsafe_store(ox, s.unsafe_load(ox * g.stride))
            for ox in range(xs[1], ow):
                d.unsafe_store(ox, 0)

    parallel_for(g.patch() * count, p, fill)


def col2im_add[
    dtype: DType, //
](
    dx: MutPointer[Scalar[dtype], _],
    cols: Pointer[Scalar[dtype], _],
    g: ConvGeometry,
    first: Int,
    count: Int,
):
    """Add an im2col-shaped gradient back onto images [first, first + count).

    The reverse of `im2col`: each element of `cols` adds to the input
    element it was read from.

    Args:
        dx: The image gradient, [batch, channels, height, width],
            contiguous.
        cols: The gradient of the im2col matrix, [patch, count * positions].
        g: The sizes.
        first: The first image.
        count: The number of images.
    """
    var oh = g.out_h()
    var ow = g.out_w()
    var p = oh * ow
    var kk = g.kernel_h * g.kernel_w
    var row_len = count * p
    var plane = g.height * g.width

    # One call per (image, channel) plane, so no two calls write the same
    # element.
    def add_plane(
        task: Int,
    ) {
        imm dx,
        imm cols,
        imm g,
        imm first,
        imm count,
        imm oh,
        imm ow,
        imm p,
        imm kk,
        imm row_len,
        imm plane,
    }:
        var img = task // g.channels
        var ci = task % g.channels
        var dst = dx.unsafe_offset(((first + img) * g.channels + ci) * plane)
        for ky in range(g.kernel_h):
            for kx in range(g.kernel_w):
                var row = ci * kk + ky * g.kernel_w + kx
                var src = cols.unsafe_offset(row * row_len + img * p)
                var xs = _valid_range(g, kx, g.width, ow)
                for oy in range(oh):
                    var iy = oy * g.stride - g.padding + ky
                    if iy < 0 or iy >= g.height:
                        continue
                    var s = src.unsafe_offset(oy * ow)
                    var d = dst.unsafe_offset(iy * g.width - g.padding + kx)
                    if g.stride == 1:
                        comptime w = simd_width_of[dtype]()

                        def acc[width: Int](i: Int) {imm d, imm s, imm xs}:
                            var j = xs[0] + i
                            d.unsafe_store(
                                j,
                                d.unsafe_load[width=width](j)
                                + s.unsafe_load[width=width](j),
                            )

                        vectorize[w](xs[1] - xs[0], acc)
                    else:
                        for ox in range(xs[0], xs[1]):
                            var j = ox * g.stride
                            d.unsafe_store(
                                j, d.unsafe_load(j) + s.unsafe_load(ox)
                            )

    parallel_for(count * g.channels, g.patch() // g.channels * p, add_plane)


def max_pool[
    dtype: DType, //
](
    y: MutPointer[Scalar[dtype], _],
    x: Pointer[Scalar[dtype], _],
    g: ConvGeometry,
):
    """The maximum of each window, for every image and channel.

    Padding is not supported: `g.padding` must be 0.

    Args:
        y: The output, [batch, channels, out_h, out_w], contiguous.
        x: The input, [batch, channels, height, width], contiguous.
        g: The sizes.
    """
    var oh = g.out_h()
    var ow = g.out_w()
    var plane = g.height * g.width

    def pool_plane(task: Int) {imm y, imm x, imm g, imm oh, imm ow, imm plane}:
        var src = x.unsafe_offset(task * plane)
        var dst = y.unsafe_offset(task * oh * ow)
        for oy in range(oh):
            for ox in range(ow):
                var corner = src.unsafe_offset(
                    oy * g.stride * g.width + ox * g.stride
                )
                var best = corner.unsafe_load(0)
                for ky in range(g.kernel_h):
                    for kx in range(g.kernel_w):
                        best = max(best, corner.unsafe_load(ky * g.width + kx))
                dst.unsafe_store(oy * ow + ox, best)

    parallel_for(g.batch * g.channels, plane, pool_plane)


def max_pool_backward[
    dtype: DType, //
](
    dx: MutPointer[Scalar[dtype], _],
    x: Pointer[Scalar[dtype], _],
    dy: Pointer[Scalar[dtype], _],
    g: ConvGeometry,
):
    """Send the gradient of each window to its largest input.

    The position of the maximum is found again from `x`, so the forward
    pass stores no indices. As PyTorch, a tie goes to the first maximum in
    row-major order. `dx` is overwritten.

    Args:
        dx: The input gradient, [batch, channels, height, width],
            contiguous.
        x: The input of the forward pass.
        dy: The output gradient, [batch, channels, out_h, out_w].
        g: The sizes.
    """
    var oh = g.out_h()
    var ow = g.out_w()
    var plane = g.height * g.width

    def plane_grad(
        task: Int,
    ) {imm dx, imm x, imm dy, imm g, imm oh, imm ow, imm plane}:
        var src = x.unsafe_offset(task * plane)
        var dst = dx.unsafe_offset(task * plane)
        var grad = dy.unsafe_offset(task * oh * ow)
        for i in range(plane):
            dst.unsafe_store(i, 0)
        for oy in range(oh):
            for ox in range(ow):
                var corner = oy * g.stride * g.width + ox * g.stride
                var best_at = corner
                var best = src.unsafe_load(corner)
                for ky in range(g.kernel_h):
                    for kx in range(g.kernel_w):
                        var at = corner + ky * g.width + kx
                        var v = src.unsafe_load(at)
                        if v > best:
                            best = v
                            best_at = at
                dst.unsafe_store(
                    best_at,
                    dst.unsafe_load(best_at) + grad.unsafe_load(oy * ow + ox),
                )

    parallel_for(g.batch * g.channels, plane, plane_grad)
