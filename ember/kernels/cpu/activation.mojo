"""Activation formulas and their derivatives, on SIMD vectors.

Each function has the shape that `elementwise.unary` or `elementwise.binary`
expects. To add an activation, write its formula and the formula of its
backward function here, and an operation in `ember.ops.activation` that
runs them.
"""

import std.math as math
from std.math import exp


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
    """Hyperbolic tangent.

    Parameters:
        d: The element type.
        w: The SIMD width.

    Args:
        x: The input.

    Returns:
        The elementwise tanh.
    """
    comptime assert d.is_floating_point(), "needs a float type"
    return math.tanh(x)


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
