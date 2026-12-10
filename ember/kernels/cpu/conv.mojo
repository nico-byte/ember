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


@always_inline
def _keeps_size(g: ConvGeometry) -> Bool:
    """Whether the output has the input's height and width, at stride 1.

    Then a row of the im2col matrix is the input plane shifted by a fixed
    offset, except at the left and right edges, where the window reads the
    padding.
    """
    return (
        g.stride == 1
        and g.out_h() == g.height
        and g.out_w() == g.width
        and g.padding < g.width
    )


@always_inline
def _edge_columns(g: ConvGeometry, kx: Int) -> Tuple[Int, Int]:
    """For a `_keeps_size` window column `kx`: the output columns [lo, hi)
    whose input lies in the left or right padding, or (0, 0)."""
    if kx < g.padding:
        return (0, g.padding - kx)
    if kx > g.padding:
        return (g.width - (kx - g.padding), g.width)
    return (0, 0)


def im2col[
    dtype: DType, //
](
    cols: MutPointer[Scalar[dtype], _],
    x: Pointer[Scalar[dtype], _],
    g: ConvGeometry,
    first: Int,
    count: Int,
    *,
    oy0: Int = 0,
    oy1: Int = -1,
):
    """Write the im2col matrix of images [first, first + count), on the
    calling thread: of all their output positions, or of the band of output
    rows [oy0, oy1).

    Args:
        cols: The output, [patch, count * band positions], contiguous, where
            the band has (oy1 - oy0) * out_w positions.
        x: The images, [batch, channels, height, width], contiguous.
        g: The sizes.
        first: The first image.
        count: The number of images.
        oy0: The first output row of the band.
        oy1: The end of the band; -1 means `out_h`.
    """
    var oh = g.out_h()
    var ow = g.out_w()
    var y1 = oh if oy1 < 0 else oy1
    var p0 = oy0 * ow  # the band's positions are [p0, p1) of each image
    var p1 = y1 * ow
    var p = p1 - p0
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
        imm oy0,
        imm y1,
        imm ow,
        imm p0,
        imm p1,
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
        comptime w = simd_width_of[dtype]()
        if _keeps_size(g):
            # One shifted copy of the band, then zeros where the window
            # reads the padding. Position j of the image is dst[j - p0].
            var shift = (ky - g.padding) * g.width + (kx - g.padding)
            var j0 = min(p1, max(p0, -shift))
            var j1 = max(j0, min(p1, plane - shift))
            var s = src.unsafe_offset(shift + p0)

            def copy_flat[width: Int](i: Int) {imm dst, imm s, imm j0, imm p0}:
                var j = j0 - p0 + i
                dst.unsafe_store(j, s.unsafe_load[width=width](j))

            for j in range(p0, j0):
                dst.unsafe_store(j - p0, 0)
            vectorize[w](j1 - j0, copy_flat)
            for j in range(j1, p1):
                dst.unsafe_store(j - p0, 0)
            var edge = _edge_columns(g, kx)
            for oy in range(oy0, y1):
                for ox in range(edge[0], edge[1]):
                    dst.unsafe_store((oy - oy0) * ow + ox, 0)
            return
        var xs = _valid_range(g, kx, g.width, ow)
        for oy in range(oy0, y1):
            var d = dst.unsafe_offset((oy - oy0) * ow)
            var iy = oy * g.stride - g.padding + ky
            if iy < 0 or iy >= g.height:
                for ox in range(ow):
                    d.unsafe_store(ox, 0)
                continue
            var s = src.unsafe_offset(iy * g.width - g.padding + kx)
            for ox in range(xs[0]):
                d.unsafe_store(ox, 0)
            if g.stride == 1:

                def copy[width: Int](i: Int) {imm d, imm s, imm xs}:
                    var j = xs[0] + i
                    d.unsafe_store(j, s.unsafe_load[width=width](j))

                vectorize[w](xs[1] - xs[0], copy)
            else:
                for ox in range(xs[0], xs[1]):
                    d.unsafe_store(ox, s.unsafe_load(ox * g.stride))
            for ox in range(xs[1], ow):
                d.unsafe_store(ox, 0)

    for task in range(g.patch() * count):
        fill(task)


def col2im_add[
    dtype: DType, //
](
    dx: MutPointer[Scalar[dtype], _],
    cols: MutPointer[Scalar[dtype], _],
    g: ConvGeometry,
    first: Int,
    count: Int,
    *,
    oy0: Int = 0,
    oy1: Int = -1,
):
    """Add an im2col-shaped gradient back onto images [first, first + count),
    on the calling thread: of all their output positions, or of the band of
    output rows [oy0, oy1).

    The reverse of `im2col`: each element of `cols` adds to the input
    element it was read from. Elements of `cols` that `im2col` read from the
    padding may be set to zero. Neighboring bands add to the same input
    rows, so the bands of one image must not run at the same time.

    Args:
        dx: The image gradient, [batch, channels, height, width],
            contiguous.
        cols: The gradient of the im2col matrix, [patch, count * band
            positions].
        g: The sizes.
        first: The first image.
        count: The number of images.
        oy0: The first output row of the band.
        oy1: The end of the band; -1 means `out_h`.
    """
    var oh = g.out_h()
    var ow = g.out_w()
    var y1 = oh if oy1 < 0 else oy1
    var p0 = oy0 * ow
    var p1 = y1 * ow
    var p = p1 - p0
    var kk = g.kernel_h * g.kernel_w
    var row_len = count * p
    var plane = g.height * g.width

    # One call per (image, channel) plane.
    def add_plane(
        task: Int,
    ) {
        imm dx,
        imm cols,
        imm g,
        imm first,
        imm count,
        imm oy0,
        imm y1,
        imm ow,
        imm p0,
        imm p1,
        imm p,
        imm kk,
        imm row_len,
        imm plane,
    }:
        var img = task // g.channels
        var ci = task % g.channels
        var dst = dx.unsafe_offset(((first + img) * g.channels + ci) * plane)
        comptime w = simd_width_of[dtype]()
        for ky in range(g.kernel_h):
            for kx in range(g.kernel_w):
                var row = ci * kk + ky * g.kernel_w + kx
                var src = cols.unsafe_offset(row * row_len + img * p)
                if _keeps_size(g):
                    # Zero what came from the padding, then one shifted add
                    # over the band. Position j of the image is src[j - p0].
                    var edge = _edge_columns(g, kx)
                    for oy in range(oy0, y1):
                        for ox in range(edge[0], edge[1]):
                            src.unsafe_store((oy - oy0) * ow + ox, 0)
                    var shift = (ky - g.padding) * g.width + (kx - g.padding)
                    var j0 = min(p1, max(p0, -shift))
                    var j1 = max(j0, min(p1, plane - shift))
                    var d = dst.unsafe_offset(shift + j0)
                    var sj = src.unsafe_offset(j0 - p0)

                    def add_flat[width: Int](i: Int) {imm d, imm sj}:
                        d.unsafe_store(
                            i,
                            d.unsafe_load[width=width](i)
                            + sj.unsafe_load[width=width](i),
                        )

                    vectorize[w](j1 - j0, add_flat)
                    continue
                var xs = _valid_range(g, kx, g.width, ow)
                for oy in range(oy0, y1):
                    var iy = oy * g.stride - g.padding + ky
                    if iy < 0 or iy >= g.height:
                        continue
                    var s = src.unsafe_offset((oy - oy0) * ow)
                    var d = dst.unsafe_offset(iy * g.width - g.padding + kx)
                    if g.stride == 1:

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

    for task in range(count * g.channels):
        add_plane(task)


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
        if g.kernel_h == 2 and g.kernel_w == 2 and g.stride == 2:
            for oy in range(oh):
                _max_pool2_row(
                    dst.unsafe_offset(oy * ow),
                    src.unsafe_offset(2 * oy * g.width),
                    g.width,
                    ow,
                )
            return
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
        var fast = g.kernel_h == 2 and g.kernel_w == 2 and g.stride == 2
        if not fast or g.height % 2 == 1 or g.width % 2 == 1:
            # The 2x2 path writes every element that a window covers.
            for i in range(plane):
                dst.unsafe_store(i, 0)
        if fast:
            for oy in range(oh):
                var at = 2 * oy * g.width
                _max_pool2_grad_row(
                    dst.unsafe_offset(at),
                    src.unsafe_offset(at),
                    grad.unsafe_offset(oy * ow),
                    g.width,
                    ow,
                )
            return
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


@always_inline
def _max_pool2_row[
    dtype: DType, //
](
    dst: MutPointer[Scalar[dtype], _],
    r0: Pointer[Scalar[dtype], _],
    width: Int,
    count: Int,
):
    """One output row of 2x2 max pooling with stride 2, from the input row
    at `r0` and the one below it."""
    comptime w = simd_width_of[dtype]()
    var r1 = r0.unsafe_offset(width)
    var ox = 0
    # Full vectors, then half and quarter vectors for short rows such as
    # the 14 and 7 outputs of MNIST.
    comptime for shift in range(3):
        comptime v = max(1, w >> shift)
        while ox + v <= count:
            var m = max(
                r0.unsafe_load[width=2 * v](2 * ox),
                r1.unsafe_load[width=2 * v](2 * ox),
            )
            var pairs = m.deinterleave()
            dst.unsafe_store(
                ox, rebind[SIMD[dtype, v]](max(pairs[0], pairs[1]))
            )
            ox += v
    while ox < count:
        var j = 2 * ox
        dst.unsafe_store(
            ox,
            max(
                max(r0.unsafe_load(j), r0.unsafe_load(j + 1)),
                max(r1.unsafe_load(j), r1.unsafe_load(j + 1)),
            ),
        )
        ox += 1


@always_inline
def _max_pool2_grad_row[
    dtype: DType, //
](
    d0: MutPointer[Scalar[dtype], _],
    r0: Pointer[Scalar[dtype], _],
    grad: Pointer[Scalar[dtype], _],
    width: Int,
    count: Int,
):
    """The input gradient of one output row of 2x2 max pooling with stride
    2: each window's gradient goes to its first maximum, the other three
    elements get 0. Writes the input row at `d0` and the one below it."""
    comptime w = simd_width_of[dtype]()
    var d1 = d0.unsafe_offset(width)
    var r1 = r0.unsafe_offset(width)
    var ox = 0
    comptime for shift in range(3):
        comptime v = max(1, w >> shift)
        while ox + v <= count:
            var top = r0.unsafe_load[width=2 * v](2 * ox).deinterleave()
            var bottom = r1.unsafe_load[width=2 * v](2 * ox).deinterleave()
            var a = rebind[SIMD[dtype, v]](top[0])
            var b = rebind[SIMD[dtype, v]](top[1])
            var c = rebind[SIMD[dtype, v]](bottom[0])
            var d = rebind[SIMD[dtype, v]](bottom[1])
            var m = max(max(a, b), max(c, d))
            var gy = grad.unsafe_load[width=v](ox)
            var zero = SIMD[dtype, v](0)
            var is_a = a.eq(m)
            var is_b = b.eq(m) & ~is_a
            var taken = is_a | is_b
            var is_c = c.eq(m) & ~taken
            var is_d = ~(taken | is_c)
            d0.unsafe_store(
                2 * ox, is_a.select(gy, zero).interleave(is_b.select(gy, zero))
            )
            d1.unsafe_store(
                2 * ox, is_c.select(gy, zero).interleave(is_d.select(gy, zero))
            )
            ox += v
    while ox < count:
        var j = 2 * ox
        var a = r0.unsafe_load(j)
        var b = r0.unsafe_load(j + 1)
        var c = r1.unsafe_load(j)
        var d = r1.unsafe_load(j + 1)
        var m = max(max(a, b), max(c, d))
        var gy = grad.unsafe_load(ox)
        var zero = Scalar[dtype](0)
        d0.unsafe_store(j, gy if a == m else zero)
        d0.unsafe_store(j + 1, gy if b == m and a != m else zero)
        d1.unsafe_store(j, gy if c == m and a != m and b != m else zero)
        d1.unsafe_store(
            j + 1, gy if d == m and a != m and b != m and c != m else zero
        )
        ox += 1
