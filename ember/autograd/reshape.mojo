"""Reshape on the tape."""

from ember.autograd.tape import Tape, Value


def reshape[
    dtype: DType, //
](mut tape: Tape[dtype], x: Value, shape: List[Int]) raises -> Value:
    """The same elements in a new shape.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input.
        shape: The new shape, with the same number of elements.

    Returns:
        A copy of `x` with the new shape.

    Raises:
        An error if the number of elements differs.
    """
    return tape.record(
        "reshape", [x], tape[x].reshape(shape), _reshape_backward[dtype]
    )


def _reshape_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    tape.accumulate(x, tape.grad(y).reshape(tape[x].layout.shape))
