"""Plain stochastic gradient descent."""

from ember.kernels.cpu.elementwise import axpy
from ember.nn.param import ParamRef
from ember.optim.optimizer import (
    Optimizer,
    _check_grad_count,
    _check_grad_shape,
)
from ember.tensor import Tensor


struct SGD[dtype_: DType](Optimizer):
    """Stochastic gradient descent: param -= lr * grad.

    ```mojo
    var params = model.fc1.parameters()
    params.extend(model.fc2.parameters())
    var opt = SGD[DType.float32](params^, lr=0.1)
    ...
    opt.step(grad_w1, grad_b1, grad_w2, grad_b2)
    ```

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""

    var params: List[ParamRef[Self.dtype]]
    """The parameters, in the order `step` expects the gradients."""
    var lr: Scalar[Self.dtype]
    """The learning rate. Change it between steps for a schedule."""

    def __init__(
        out self, var params: List[ParamRef[Self.dtype]], *, lr: Scalar[Self.dtype]
    ):
        """Create the optimizer.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
        """
        self.params = params^
        self.lr = lr

    def step(mut self, *grads: Tensor[Self.dtype]) raises:
        """Update every parameter: param -= lr * grad.

        Args:
            grads: One gradient per parameter, in the order of `params`.

        Raises:
            An error if the number or the shapes of the gradients do not
            match the parameters.
        """
        _check_grad_count("SGD", self.params, len(grads))
        for i in range(len(grads)):
            _check_grad_shape("SGD", self.params, i, grads[i])
        for i in range(len(grads)):
            axpy(
                self.params[i].unsafe_ptr(),
                grads[i].data,
                -self.lr,
                self.params[i].size(),
            )
