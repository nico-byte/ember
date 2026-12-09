"""The `Optimizer` trait and the checks that every optimizer shares."""

from ember.nn.param import ParamRef
from ember.tensor import Tensor


trait Optimizer:
    """Updates a fixed list of parameters from their gradients.

    An optimizer gets its parameters when it is created, as `ParamRef`s from
    the layers' `parameters()`. It keeps any state it needs per parameter,
    for example a velocity, in the same order.
    """

    comptime dtype: DType
    """The element type of the parameters."""

    def step(mut self, *grads: Tensor[Self.dtype]) raises:
        """Update every parameter in place from its gradient.

        Args:
            grads: One gradient per parameter, in the order of the parameter
                list, each with the shape of its parameter.

        Raises:
            An error if the number or the shapes of the gradients do not
            match the parameters.
        """
        ...


def _check_grad_count[
    dtype: DType
](name: StaticString, params: List[ParamRef[dtype]], count: Int) raises:
    """Raise unless there is one gradient for each parameter.

    Parameters:
        dtype: The element type.

    Args:
        name: The optimizer, for the error message.
        params: The parameters of the optimizer.
        count: The number of gradients.

    Raises:
        An error if `count` differs from the number of parameters.
    """
    if count != len(params):
        raise Error(
            name,
            ".step: got ",
            count,
            " gradients for ",
            len(params),
            " parameters",
        )


def _check_grad_shape[
    dtype: DType
](
    name: StaticString,
    params: List[ParamRef[dtype]],
    index: Int,
    grad: Tensor[dtype],
) raises:
    """Raise unless a gradient has the shape of its parameter.

    Parameters:
        dtype: The element type.

    Args:
        name: The optimizer, for the error message.
        params: The parameters of the optimizer.
        index: The position of the parameter and its gradient.
        grad: The gradient.

    Raises:
        An error if the shapes differ.
    """
    var shape = params[index].shape()
    if shape != grad.layout.shape:
        raise Error(
            name,
            ".step: gradient ",
            index,
            " has shape ",
            grad.layout,
            " but its parameter has shape ",
            params[index].tensor().layout,
        )
