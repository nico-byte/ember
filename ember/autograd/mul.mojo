"""Elementwise multiplication on the tape."""

from ember.autograd.tape import Tape, Value


def mul[
    dtype: DType, //
](mut tape: Tape[dtype], a: Value, b: Value) raises -> Value:
    """Elementwise product a * b. The shapes must be equal.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        a: The first operand.
        b: The second operand.

    Returns:
        The product, with the shape of `a`.

    Raises:
        An error if the shapes differ.
    """
    if tape[a].layout.shape != tape[b].layout.shape:
        raise Error(
            "mul: shapes ", tape[a].layout, " and ", tape[b].layout, " differ"
        )
    return tape.record(
        "mul", [a, b], tape[a] * tape[b], _mul_backward[dtype], keeps=[a, b]
    )


def _mul_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var a = tape.nodes[i].inputs[0]
    var b = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    if tape.needs_grad(a):
        tape.accumulate(a, tape.grad(y) * tape[b])
    if tape.needs_grad(b):
        tape.accumulate(b, tape.grad(y) * tape[a])
