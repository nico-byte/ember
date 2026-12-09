"""Activation functions and their backward functions.
"""

from ember.tensor import Tensor


def relu[dtype: DType](x: Tensor[dtype]) -> Tensor[dtype]:
    """ReLU activation: max(0, x).

    Args:
        x: The input tensor.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the same shape.
    """
    var output = Tensor[dtype](x.layout.shape)
    for i in range(x.size):
        output.data.unsafe_store(i, max(x.data.unsafe_load(i), 0))
    return output^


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
    var grad_input = Tensor[dtype](grad_output.layout.shape)
    for i in range(grad_output.size):
        if output.data.unsafe_load(i) > 0:
            grad_input.data.unsafe_store(i, grad_output.data.unsafe_load(i))
    return grad_input^
