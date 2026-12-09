"""Loss functions that return the loss and its gradient.
"""

from std.math import exp, log

from ember.tensor import Tensor


def cross_entropy[
    dtype: DType
](logits: Tensor[dtype], labels: List[Int]) raises -> Tuple[
    Float64, Tensor[dtype]
]:
    """Mean softmax cross-entropy over a batch, and its gradient.

    Matches `torch.nn.functional.cross_entropy(logits, labels)`.

    Args:
        logits: Unnormalized scores, shape [batch, classes].
        labels: Class index per row, each in [0, classes).

    Parameters:
        dtype: The element type.

    Returns:
        The mean loss and d(loss)/d(logits), shape [batch, classes].

    Raises:
        An error if `logits` is not 2D, the label count does not match the
        rows, or a label is out of range.
    """
    if logits.rank() != 2:
        raise Error("cross_entropy: logits must be 2D [batch, classes]")
    var rows = logits.layout.shape[0]
    var cols = logits.layout.shape[1]
    if len(labels) != rows:
        raise Error(
            String(t"cross_entropy: {len(labels)} labels for {rows} rows")
        )

    var grad = Tensor[dtype](rows, cols)
    var total = 0.0
    var inv_rows = 1.0 / Float64(rows)
    for i in range(rows):
        var label = labels[i]
        if label < 0 or label >= cols:
            raise Error(String(t"cross_entropy: label {label} out of range"))
        var x = logits.unsafe_ptr().unsafe_offset(i * cols)
        var g = grad.unsafe_ptr().unsafe_offset(i * cols)

        # Subtract the row max before exp for numerical stability.
        var row_max = Float64(x.unsafe_load(0))
        for j in range(1, cols):
            row_max = max(row_max, Float64(x.unsafe_load(j)))
        var denom = 0.0
        for j in range(cols):
            var e = exp(Float64(x.unsafe_load(j)) - row_max)
            g.unsafe_store(j, Scalar[dtype](e))
            denom += e
        total += log(denom) - (Float64(x.unsafe_load(label)) - row_max)

        # grad = (softmax - one_hot) / batch
        for j in range(cols):
            var p = Float64(g.unsafe_load(j)) / denom
            if j == label:
                p -= 1.0
            g.unsafe_store(j, Scalar[dtype](p * inv_rows))
    return total * inv_rows, grad^
