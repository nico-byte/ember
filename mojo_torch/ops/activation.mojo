from mojo_torch.tensor import Tensor


def relu[dtype: DType](x: Tensor[dtype]) -> Tensor[dtype]:
    """ReLU activation: max(0, x)."""
    var output = Tensor[dtype](x.layout.shape)
    for i in range(x.size):
        output.data.unsafe_store(i, max(x.data.unsafe_load(i), 0))
    return output^


def relu_backward[
    dtype: DType
](output: Tensor[dtype], grad_output: Tensor[dtype]) -> Tensor[dtype]:
    """ReLU backward: pass the gradient through where the output is positive."""
    var grad_input = Tensor[dtype](grad_output.layout.shape)
    for i in range(grad_output.size):
        if output.data.unsafe_load(i) > 0:
            grad_input.data.unsafe_store(i, grad_output.data.unsafe_load(i))
    return grad_input^
