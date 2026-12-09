"""The fully connected `Linear` layer."""

from std.algorithm import vectorize
from std.math import sqrt
import std.random as random
from std.sys import simd_width_of

from ember.tensor import Tensor
from ember.ops.matmul import matmul, matmul_nt


struct Linear[dtype: DType](Writable):
    """Fully connected layer: y = x @ W^T + b.

    `weight` has shape [out_features, in_features] and `bias` has shape
    [1, out_features], matching `torch.nn.Linear`.

    Parameters:
        dtype: The element type.
    """

    comptime simd_width = simd_width_of[Self.dtype]()
    """SIMD width of `dtype` on this target, used by vectorized loops."""

    var in_features: Int
    """The size of each input row."""
    var out_features: Int
    """The size of each output row."""
    var has_bias: Bool
    """True if the layer adds a bias."""
    var weight: Tensor[Self.dtype]
    """The weight, shape [out_features, in_features]."""
    var bias: Tensor[Self.dtype]
    """The bias, shape [1, out_features]."""

    def __init__(
        out self, in_features: Int, out_features: Int, bias: Bool = True
    ):
        """Create a layer with Xavier-uniform weights and a zero bias.

        Args:
            in_features: The size of each input row.
            out_features: The size of each output row.
            bias: If True, the layer adds a learned bias.
        """
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias

        # Xavier/Glorot uniform initialization.
        var bound = sqrt(6.0 / Float64(in_features + out_features))
        self.weight = Tensor[Self.dtype](out_features, in_features)
        random.rand(self.weight.data, self.weight.size, min=-bound, max=bound)
        self.bias = Tensor[Self.dtype](1, out_features)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Forward pass: [batch, in] -> [batch, out].

        Args:
            input: The input batch, shape [batch, in_features].

        Returns:
            The output batch, shape [batch, out_features].

        Raises:
            An error if the input shape does not match the weight.
        """
        var output = matmul_nt(input, self.weight)
        if self.has_bias:
            var cols = self.out_features
            for i in range(output.layout.shape[0]):
                var row = output.data.unsafe_offset(i * cols)

                def add_bias[w: Int](j: Int) {imm self, imm row}:
                    row.unsafe_store(
                        j,
                        row.unsafe_load[width=w](j)
                        + self.bias.data.unsafe_load[width=w](j),
                    )

                vectorize[Self.simd_width](cols, add_bias)
        return output^

    def backward(
        self, input: Tensor[Self.dtype], grad_output: Tensor[Self.dtype]
    ) raises -> Tuple[
        Tensor[Self.dtype], Tensor[Self.dtype], Tensor[Self.dtype]
    ]:
        """Gradients w.r.t. (input, weight, bias) for upstream `grad_output`.

        Args:
            input: The input of the forward pass.
            grad_output: The gradient with respect to the output.

        Returns:
            The gradients with respect to the input, the weight and the bias.

        Raises:
            An error if the shapes do not match.
        """
        # [batch, out] @ [out, in] -> [batch, in]
        var grad_input = matmul(grad_output, self.weight)
        return (
            grad_input^,
            self._grad_weight(input, grad_output),
            self._grad_bias(grad_output),
        )

    def backward_params(
        self, input: Tensor[Self.dtype], grad_output: Tensor[Self.dtype]
    ) raises -> Tuple[Tensor[Self.dtype], Tensor[Self.dtype]]:
        """Gradients w.r.t. (weight, bias) only.

        Use this for the first layer of a network, where the gradient w.r.t.
        the input data is not needed; it saves one matmul.

        Args:
            input: The input of the forward pass.
            grad_output: The gradient with respect to the output.

        Returns:
            The gradients with respect to the weight and the bias.

        Raises:
            An error if the shapes do not match.
        """
        return self._grad_weight(input, grad_output), self._grad_bias(
            grad_output
        )

    def _grad_weight(
        self, input: Tensor[Self.dtype], grad_output: Tensor[Self.dtype]
    ) raises -> Tensor[Self.dtype]:
        # [out, batch] @ [batch, in] -> [out, in]
        return matmul(grad_output.T(), input)

    def _grad_bias(self, grad_output: Tensor[Self.dtype]) -> Tensor[Self.dtype]:
        # Sum over the batch dimension -> [1, out]
        var grad_bias = Tensor[Self.dtype](1, self.out_features)
        var cols = self.out_features
        for i in range(grad_output.layout.shape[0]):
            var row = grad_output.data.unsafe_offset(i * cols)

            def sum_rows[w: Int](j: Int) {mut grad_bias, imm row}:
                grad_bias.data.unsafe_store(
                    j,
                    grad_bias.data.unsafe_load[width=w](j)
                    + row.unsafe_load[width=w](j),
                )

            vectorize[Self.simd_width](cols, sum_rows)
        return grad_bias^

    def sgd_step(
        mut self,
        grad_weight: Tensor[Self.dtype],
        grad_bias: Tensor[Self.dtype],
        lr: Scalar[Self.dtype],
    ):
        """Plain gradient descent update: param -= lr * grad.

        Args:
            grad_weight: The gradient of the weight.
            grad_bias: The gradient of the bias.
            lr: The learning rate.
        """
        _axpy(self.weight, grad_weight, -lr)
        if self.has_bias:
            _axpy(self.bias, grad_bias, -lr)

    def write_to(self, mut writer: Some[Writer]):
        """Write the layer as text, e.g. `Linear(784, 128)`.

        Args:
            writer: The destination.
        """
        writer.write("Linear(", self.in_features, ", ", self.out_features, ")")


def _axpy[
    dtype: DType
](mut y: Tensor[dtype], x: Tensor[dtype], alpha: Scalar[dtype]):
    """In place: y += alpha * x (same number of elements)."""
    var yp = y.data
    var xp = x.data

    def body[w: Int](i: Int) {imm yp, imm xp, imm alpha}:
        yp.unsafe_store(
            i, xp.unsafe_load[width=w](i).fma(alpha, yp.unsafe_load[width=w](i))
        )

    vectorize[simd_width_of[dtype]()](y.size, body)
