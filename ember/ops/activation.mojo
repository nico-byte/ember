"""Activation functions and their backward functions.

The formulas are in `ember.kernels.cpu.activation`; these functions make
the output tensor and run a formula over every element.
"""

from ember.tensor import Tensor
from ember.kernels.cpu import activation
from ember.kernels.cpu.elementwise import binary, unary, unary_inplace


def relu[dtype: DType](x: Tensor[dtype]) -> Tensor[dtype]:
    """ReLU activation: max(0, x).

    Args:
        x: The input tensor.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the same shape.
    """
    var output = Tensor[dtype].uninitialized(x.layout.shape)
    unary[activation.relu[dtype, ...]](
        output.unsafe_ptr(), x.unsafe_ptr(), x.size
    )
    return output^


def relu_[dtype: DType](mut x: Tensor[dtype]) raises:
    """ReLU in place: x = max(0, x), without a new tensor.

    Args:
        x: The tensor to change. It must be contiguous.

    Parameters:
        dtype: The element type.

    Raises:
        An error if `x` is not contiguous.
    """
    if not x.is_contiguous():
        raise Error("relu_: the tensor is not contiguous")
    unary_inplace[activation.relu[dtype, ...]](x.unsafe_ptr(), x.size)


def relu_backward[
    dtype: DType
](output: Tensor[dtype], grad_output: Tensor[dtype]) -> Tensor[dtype]:
    """ReLU backward: pass the gradient through where the output is positive.

    Args:
        output: The output of `relu` in the forward pass.
        grad_output: The gradient with respect to that output.

    Parameters:
        dtype: The element type.

    Returns:
        The gradient with respect to the input of `relu`.
    """
    var grad_input = Tensor[dtype].uninitialized(grad_output.layout.shape)
    binary[activation.relu_grad[dtype, ...]](
        grad_input.unsafe_ptr(),
        output.unsafe_ptr(),
        grad_output.unsafe_ptr(),
        grad_output.size,
    )
    return grad_input^


def sigmoid[dtype: DType](x: Tensor[dtype]) -> Tensor[dtype]:
    """Sigmoid activation: 1 / (1 + exp(-x)).

    Args:
        x: The input tensor.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the same shape.
    """
    var output = Tensor[dtype].uninitialized(x.layout.shape)
    unary[activation.sigmoid[dtype, ...]](
        output.unsafe_ptr(), x.unsafe_ptr(), x.size
    )
    return output^


def tanh[dtype: DType](x: Tensor[dtype]) -> Tensor[dtype]:
    """Hyperbolic tangent activation.

    Args:
        x: The input tensor.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the same shape.
    """
    var output = Tensor[dtype].uninitialized(x.layout.shape)
    unary[activation.tanh[dtype, ...]](
        output.unsafe_ptr(), x.unsafe_ptr(), x.size
    )
    return output^
