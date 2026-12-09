"""ReLU on the tape."""

from ember.autograd.tape import Tape, Value
from ember.ops.activation import relu as relu_eager, relu_backward


def relu[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """ReLU activation: max(0, x).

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
        "relu",
        [x],
        relu_eager(tape[x]),
        _relu_backward[dtype],
        keep_output=True,
    )


def _relu_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    tape.accumulate(x, relu_backward(tape[y], tape.grad(y)))
