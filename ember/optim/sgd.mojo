"""Plain stochastic gradient descent."""

from ember.tensor import Tensor
from ember.kernels.cpu.elementwise import axpy


def sgd_step[
    dtype: DType
](mut param: Tensor[dtype], grad: Tensor[dtype], lr: Scalar[dtype]) raises:
    """Update a parameter in place: param -= lr * grad.

    Both tensors must be contiguous.

    Parameters:
        dtype: The element type.

    Args:
        param: The parameter to update.
        grad: The gradient of the loss with respect to `param`.
        lr: The learning rate.

    Raises:
        An error if `param` and `grad` have different shapes.
    """
    if param.layout.shape != grad.layout.shape:
        raise Error(
            "sgd_step: param shape ",
            param.layout,
            " does not match grad shape ",
            grad.layout,
        )
    axpy(param.data, grad.data, -lr, param.size)
