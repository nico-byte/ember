"""Tanh on the tape."""

from ember.autograd.tape import Tape, Value
from ember.kernels.cpu import activation
from ember.kernels.cpu.elementwise import binary
from ember.ops.activation import tanh as tanh_eager
from ember.tensor import Tensor


def tanh[dtype: DType, //](mut tape: Tape[dtype], x: Value) raises -> Value:
    """Hyperbolic tangent. The backward pass uses the output.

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
        "tanh",
        [x],
        tanh_eager(tape[x]),
        _tanh_backward[dtype],
        keep_output=True,
    )


def _tanh_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var dx = Tensor[dtype].uninitialized(tape[y].layout.shape)
    binary[activation.tanh_grad[dtype, ...]](
        dx.unsafe_ptr(),
        tape[y].unsafe_ptr(),
        tape.grad(y).unsafe_ptr(),
        dx.size,
    )
    tape.accumulate(x, dx^)
