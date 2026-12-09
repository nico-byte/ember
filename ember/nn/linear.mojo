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
    """

    comptime simd_width = simd_width_of[Self.dtype]()

    var in_features: Int
    var out_features: Int
    var has_bias: Bool
    var weight: Tensor[Self.dtype]
    var bias: Tensor[Self.dtype]

    def __init__(
        out self, in_features: Int, out_features: Int, bias: Bool = True
    ):
        self.in_features = in_features
        self.out_features = out_features
        self.has_bias = bias

        # Xavier/Glorot uniform initialization.
        var bound = sqrt(6.0 / Float64(in_features + out_features))
        self.weight = Tensor[Self.dtype](out_features, in_features)
        random.rand(self.weight.data, self.weight.size, min=-bound, max=bound)
        self.bias = Tensor[Self.dtype](1, out_features)

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Forward pass: [batch, in] -> [batch, out]."""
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
        """Gradients w.r.t. (input, weight, bias) for upstream `grad_output`."""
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
        """Plain gradient descent update: param -= lr * grad."""
        _axpy(self.weight, grad_weight, -lr)
        if self.has_bias:
            _axpy(self.bias, grad_bias, -lr)

    def write_to(self, mut writer: Some[Writer]):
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
