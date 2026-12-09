"""Plain stochastic gradient descent."""

from ember.kernels.cpu.elementwise import axpy
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.tensor import Tensor


struct SGD[dtype_: DType](Optimizer):
    """Stochastic gradient descent: param -= lr * grad.

    ```mojo
    var opt = SGD[DType.float32](model.parameters(), lr=0.1)
    ...
    opt.zero_grad()
    tape.backward(loss)
    opt.step()
    ```

    Parameters:
        dtype_: The element type of the parameters.
    """

    comptime dtype = Self.dtype_
    """The element type of the parameters."""

    var params: List[ParamRef[Self.dtype]]
    """The parameters to update."""
    var lr: Scalar[Self.dtype]
    """The learning rate. Change it between steps for a schedule."""

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.dtype],
    ):
        """Create the optimizer.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
        """
        self.params = params^
        self.lr = lr

    def step(mut self) raises:
        """Update every parameter that has a gradient: param -= lr * grad.

        Raises:
            Never; the trait allows optimizers that can fail.
        """
        for ref p in self.params:
            if p.has_grad():
                axpy(p.unsafe_ptr(), p.grad_ptr(), -self.lr, p.size())

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
