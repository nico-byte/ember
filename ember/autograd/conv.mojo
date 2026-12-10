"""2D convolution and max pooling on the tape.

Neither operation keeps more than its input for the backward pass. The
convolution builds its im2col matrix again, a chunk at a time, and max
pooling finds the position of each maximum again. PyTorch keeps 64-bit
indices for max pooling: twice the memory of a float32 output.
"""

from ember.autograd.tape import Tape, Value
from ember.ops.conv import (
    channel_sums,
    conv2d as conv2d_eager,
    conv2d_input_grad,
    conv2d_weight_grad,
    conv_geometry,
    max_pool2d as max_pool2d_eager,
    max_pool2d_backward,
)


def conv2d[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    weight: Value,
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Value:
    """2D convolution without a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    return tape.record(
        "conv2d",
        [x, weight],
        conv2d_eager(tape[x], tape[weight], stride=stride, padding=padding),
        _conv2d_backward[dtype],
        int_attrs=[stride, padding],
        keeps=[x, weight],
    )


def conv2d[
    dtype: DType, //
](
    mut tape: Tape[dtype],
    x: Value,
    weight: Value,
    bias: Value,
    *,
    stride: Int = 1,
    padding: Int = 0,
) raises -> Value:
    """2D convolution with a bias, as `torch.nn.functional.conv2d`.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, [batch, channels, height, width].
        weight: The weight, [out_channels, channels, kernel_h, kernel_w].
        bias: The bias, [out_channels].
        stride: The step between windows.
        padding: The zero border on each side.

    Returns:
        The output, [batch, out_channels, out_h, out_w].

    Raises:
        An error if the shapes do not fit.
    """
    return tape.record(
        "conv2d",
        [x, weight, bias],
        conv2d_eager(
            tape[x], tape[weight], tape[bias], stride=stride, padding=padding
        ),
        _conv2d_backward[dtype],
        int_attrs=[stride, padding],
        keeps=[x, weight],
    )


def _conv2d_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var weight = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    var g = conv_geometry(
        tape[x],
        tape[weight],
        tape.nodes[i].int_attrs[0],
        tape.nodes[i].int_attrs[1],
    )
    if tape.needs_grad(weight):
        # Straight into the gradient buffer, as for `linear`.
        var add_to = tape.has_grad(weight)
        var dw = tape.grad_buffer(weight)
        conv2d_weight_grad(dw, tape[x], tape.grad(y), g, accumulate=add_to)
        tape.set_has_grad(weight)
    if len(tape.nodes[i].inputs) == 3:
        var bias = tape.nodes[i].inputs[2]
        if tape.needs_grad(bias):
            tape.accumulate(bias, channel_sums(tape.grad(y)))
    if tape.needs_grad(x):
        tape.accumulate(x, conv2d_input_grad(tape.grad(y), tape[weight], g))


def max_pool2d[
    dtype: DType, //
](
    mut tape: Tape[dtype], x: Value, kernel: Int, stride: Int = 0
) raises -> Value:
    """Max pooling over square windows, as `torch.nn.functional.max_pool2d`
    without padding.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        x: The input, [batch, channels, height, width].
        kernel: The window size.
        stride: The step between windows; 0 means `kernel`.

    Returns:
        The output, [batch, channels, out_h, out_w].

    Raises:
        An error if the input does not fit.
    """
    var s = stride if stride > 0 else kernel
    return tape.record(
        "max_pool2d",
        [x],
        max_pool2d_eager(tape[x], kernel, s),
        _max_pool2d_backward[dtype],
        int_attrs=[kernel, s],
        keeps=[x],
    )


def _max_pool2d_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    tape.accumulate(
        x,
        max_pool2d_backward(
            tape[x],
            tape.grad(y),
            tape.nodes[i].int_attrs[0],
            tape.nodes[i].int_attrs[1],
        ),
    )
