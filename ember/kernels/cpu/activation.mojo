"""Activation formulas and their derivatives, on SIMD vectors.

Each function has the shape that `elementwise.unary` or `elementwise.binary`
expects. To add an activation, write its formula and the formula of its
backward function here, and an operation in `ember.ops.activation` that
runs them.
"""

import std.math as math
from std.math import exp
from std.memory import bitcast
from std.sys.info import is_gpu


@always_inline
def relu[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """ReLU: max(x, 0).

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise ReLU.
    """
    return max(x, SIMD[d, w](0))


@always_inline
def relu_grad[
    d: DType, w: Int
](output: SIMD[d, w], grad_output: SIMD[d, w]) -> SIMD[d, w]:
    """ReLU backward: the gradient where the output is positive, else 0.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        output: The output of `relu`.
        grad_output: The gradient with respect to that output.

    Returns:
        The gradient with respect to the input of `relu`.
    """
    return output.gt(SIMD[d, w](0)).select(grad_output, SIMD[d, w](0))


@always_inline
def sigmoid[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """Sigmoid: 1 / (1 + exp(-x)).

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise sigmoid.
    """
    comptime assert d.is_floating_point(), "needs a float type"
    return 1 / (1 + exp(-x))


@always_inline
def sigmoid_grad[
    d: DType, w: Int
](output: SIMD[d, w], grad_output: SIMD[d, w]) -> SIMD[d, w]:
    """Sigmoid backward: grad_output * s * (1 - s), with s the output.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        output: The output of `sigmoid`.
        grad_output: The gradient with respect to that output.

    Returns:
        The gradient with respect to the input of `sigmoid`.
    """
    return grad_output * output * (1 - output)


@always_inline
def tanh[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """Hyperbolic tangent: within 4.8 ulp in float32 and 2.6 in float64,
    and within 0.5 in the 16-bit types, which are computed in float32. A
    NaN stays one, large values return exactly 1 or -1, and no result
    exceeds them.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise tanh.
    """
    comptime assert d.is_floating_point(), "needs a float type"
    comptime if d == DType.float64:
        return _tanh64(x.cast[DType.float64]()).cast[d]()
    else:
        var x32 = x.cast[DType.float32]()
        comptime if d == DType.float32:
            return _tanh32(x32).cast[d]()
        else:
            # 16-bit types, in float32. On the GPU the library's tanh is
            # off by 128 float32 ulp, which rounds away in 16 bits, and
            # it is 17% faster than `_tanh32` when the tensor fits in L2.
            comptime if is_gpu():
                return math.tanh(x32).cast[d]()
            else:
                return _tanh32(x32).cast[d]()


@always_inline
def _tanh32[w: Int](x0: SIMD[DType.float32, w]) -> SIMD[DType.float32, w]:
    """tanh in float32, within 4.8 ulp: the quotient of two polynomials in
    x^2 that Eigen uses for float (a minimax fit of degree 13 over degree
    6), with one leading coefficient for both, so that a tiny x returns
    itself.

    The quotient first rounds to 1 at 7.932197 and exceeds 1 further out
    (by 2 ulp at 8.5), so x is held there: larger values return exactly
    1 or -1 and nothing exceeds them. The selects keep a NaN, which a
    minimum would replace."""
    comptime T = SIMD[DType.float32, w]
    var x = x0.gt(T(7.932197)).select(T(7.932197), x0)
    x = x.lt(T(-7.932197)).select(T(-7.932197), x)
    var x2 = x * x
    var p = T(-2.76076847742355e-16)
    p = p.fma(x2, 2.00018790482477e-13)
    p = p.fma(x2, -8.60467152213735e-11)
    p = p.fma(x2, 5.12229709037114e-08)
    p = p.fma(x2, 1.48572235717979e-05)
    p = p.fma(x2, 6.37261928875436e-04)
    p = p.fma(x2, 4.89352518554385e-03)
    var q = T(1.19825839466702e-06)
    q = q.fma(x2, 1.18534705686654e-04)
    q = q.fma(x2, 2.26843463243900e-03)
    q = q.fma(x2, 4.89352518554385e-03)
    return x * (p / q)


@always_inline
def _tanh64[w: Int](x: SIMD[DType.float64, w]) -> SIMD[DType.float64, w]:
    """tanh in float64, within 2.6 ulp: -m / (m + 2) with
    m = expm1(-2 |x|), which loses nothing near 0.

    With -2 |x| = k ln(2) + r and |r| <= ln(2) / 2,
    m = 2^k (exp(r) - 1) + (2^k - 1): exp(r) - 1 is r times a polynomial
    of degree 12 (the Taylor series; what is left out is under 2e-17 of
    it), and 2^k - 1 is exact. From |x| = 20 on, m rounds to -1 and the
    result to 1 or -1."""
    comptime T = SIMD[DType.float64, w]
    var a = abs(x)
    a = a.gt(T(20)).select(T(20), a)
    var z = -2 * a
    var k = math.floor(z.fma(T(1.4426950408889634), T(0.5)))
    # ln(2) in two parts: k times the first is exact.
    var r = k.fma(T(-6.93147180369123816490e-01), z)
    r = k.fma(T(-1.90821492927058770002e-10), r)
    var e = T(1.0 / 6227020800.0)
    e = e.fma(r, 1.0 / 479001600.0)
    e = e.fma(r, 1.0 / 39916800.0)
    e = e.fma(r, 1.0 / 3628800.0)
    e = e.fma(r, 1.0 / 362880.0)
    e = e.fma(r, 1.0 / 40320.0)
    e = e.fma(r, 1.0 / 5040.0)
    e = e.fma(r, 1.0 / 720.0)
    e = e.fma(r, 1.0 / 120.0)
    e = e.fma(r, 1.0 / 24.0)
    e = e.fma(r, 1.0 / 6.0)
    e = e.fma(r, 0.5)
    e = e.fma(r, 1.0)
    e = e * r
    var scale = bitcast[DType.float64, w]((k.cast[DType.int64]() + 1023) << 52)
    var m = scale.fma(e, scale - 1)
    return math.copysign(-m / (m + 2), x)


@always_inline
def tanh_grad[
    d: DType, w: Int
](output: SIMD[d, w], grad_output: SIMD[d, w]) -> SIMD[d, w]:
    """Tanh backward: grad_output * (1 - t * t), with t the output.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        output: The output of `tanh`.
        grad_output: The gradient with respect to that output.

    Returns:
        The gradient with respect to the input of `tanh`.
    """
    return grad_output * (1 - output * output)
