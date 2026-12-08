from std.math import sqrt
import std.random as random

from mojo_torch.tensor import Tensor
from mojo_torch.ops.matmul import matmul


struct Linear[dtype: DType](Writable):
    """Fully connected layer: y = x @ W^T + b.

    `weight` has shape [out_features, in_features] and `bias` has shape
    [1, out_features], matching `torch.nn.Linear`.
    """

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
        var output = matmul(input, self.weight.T())
        if self.has_bias:
            for i in range(output.layout.shape[0]):
                for j in range(self.out_features):
                    output[i, j] = output[i, j] + self.bias[0, j]
        return output^

    def backward(
        self, input: Tensor[Self.dtype], grad_output: Tensor[Self.dtype]
    ) raises -> Tuple[
        Tensor[Self.dtype], Tensor[Self.dtype], Tensor[Self.dtype]
    ]:
        """Gradients w.r.t. (input, weight, bias) for upstream `grad_output`."""
        # [batch, out] @ [out, in] -> [batch, in]
        var grad_input = matmul(grad_output, self.weight)
        # [out, batch] @ [batch, in] -> [out, in]
        var grad_weight = matmul(grad_output.T(), input)
        # Sum over the batch dimension -> [1, out]
        var grad_bias = Tensor[Self.dtype](1, self.out_features)
        for i in range(grad_output.layout.shape[0]):
            for j in range(self.out_features):
                grad_bias[0, j] = grad_bias[0, j] + grad_output[i, j]
        return grad_input^, grad_weight^, grad_bias^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Linear(", self.in_features, ", ", self.out_features, ")")
