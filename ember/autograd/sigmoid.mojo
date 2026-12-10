"""Sigmoid on the tape."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu import activation
from ember.kernels.cpu.elementwise import binary_inplace_right
from ember.ops.activation import sigmoid as sigmoid_eager


def sigmoid[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Sigmoid activation: 1 / (1 + exp(-x)). The backward pass uses the output.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.

    Returns:
        The output, with the shape of `x`.

    Raises:
        An error if the tape already ran its backward pass.
    """
    return tape.record(
        "sigmoid",
        [x],
        sigmoid_eager(tape[x]),
        _sigmoid_backward[dtype],
        keep_output=True,
    )


def _sigmoid_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var dx = tape.take_grad(y)
    if dx.device().is_gpu():
        dx = tape[y]._zip[activation.sigmoid_grad[dtype, ...]](dx)
    else:
        binary_inplace_right[activation.sigmoid_grad[dtype, ...]](
            dx.unsafe_ptr(), tape[y].unsafe_ptr(), dx.size
        )
    tape.accumulate(x, dx^)
