"""Softmax cross-entropy on the tape."""

from ember.autograd.tape import Tape, Value
from ember.nn.loss import cross_entropy as cross_entropy_fused
from ember.tensor import Tensor


def cross_entropy[
    dtype: DType, //
](mut tape: Tape[dtype], logits: Value, labels: List[Int]) raises -> Value:
    """Mean softmax cross-entropy over a batch.

    Matches `torch.nn.functional.cross_entropy(logits, labels)`. The forward
    pass also calculates the gradient (softmax - one_hot) / batch and keeps
    it on the tape, so the backward pass only scales it.

    Parameters:
        dtype: The element type.

    Args:
        tape: The tape.
        logits: Unnormalized scores, shape [batch, classes].
        labels: The class of each row, each in [0, classes).

    Returns:
        The loss, a tensor of shape [].

    Raises:
        An error if `logits` is not 2D, the number of labels differs from the
        rows, or a label is out of range.
    """
    var result = cross_entropy_fused(tape[logits], labels)
    var grad = tape.input(result[1].copy(), name="d_cross_entropy")
    return tape.record(
        "cross_entropy",
        [logits],
        Tensor[dtype].scalar(Scalar[dtype](result[0])),
        _cross_entropy_backward[dtype],
        int_attrs=[grad.id],
        keeps=[grad],
    )


def _cross_entropy_backward[dtype: DType](mut tape: Tape[dtype], i: Int) raises:
    var logits = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var grad = Value(tape.nodes[i].int_attrs[0])
    var dy = tape.grad(y).data.unsafe_load(0)
    tape.accumulate(logits, tape[grad] * dy)
