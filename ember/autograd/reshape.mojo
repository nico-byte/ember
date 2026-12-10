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
        `x` with the new shape: a view without a copy if `x` is contiguous,
        otherwise a copy.

    Raises:
        An error if the number of elements differs.
    """
    var y = (
        tape[x]
        .view(shape) if tape[x]
        .is_contiguous() else tape[x]
        .reshape(shape)
    )
    return tape.record("reshape", [x], y^, _reshape_backward[dtype])


def _reshape_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    ref dy = tape.grad(y)
    var shape = tape[x].layout.shape.copy()
    var dx = dy.view(shape) if dy.is_contiguous() else dy.reshape(shape)
    tape.accumulate(x, dx^)
