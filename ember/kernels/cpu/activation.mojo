"""Activation formulas and their derivatives, on SIMD vectors.

Each function has the shape that `elementwise.unary` or `elementwise.binary`
expects. To add an activation, write its formula and the formula of its
backward function here, and an operation in `ember.ops.activation` that
runs them.
"""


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
