"""Sum and mean of all elements on the tape."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu.reduce import sum_all
from ember.tensor import Tensor


def sum[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """The sum of all elements.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The sum, a tensor of shape [].

    Raises:
        An error if the tape already ran its backward pass.
    """
    var total = sum_all(tape[x].unsafe_ptr(), tape[x].size)
    return tape.record(
        "sum",
        [x],
        Tensor[dtype].scalar(Scalar[dtype](total)),
        _sum_backward[dtype],
        attrs=[1.0],
    )


def mean[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """The mean of all elements.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The mean, a tensor of shape [].

    Raises:
        An error if the tape already ran its backward pass.
    """
    var scale = 1.0 / Float64(tape[x].size)
    var total = sum_all(tape[x].unsafe_ptr(), tape[x].size)
    return tape.record(
        "mean",
        [x],
        Tensor[dtype].scalar(Scalar[dtype](total * scale)),
        _sum_backward[dtype],
        attrs=[scale],
    )


def _sum_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    """Every element gets the output gradient times the scale in attrs[0]."""
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var scale = tape.nodes[i].attrs[0]
    var dy = Float64(tape.grad(y).load(0))
    tape.accumulate(
        x, Tensor[dtype](tape[x].layout.shape, Scalar[dtype](dy * scale))
    )
