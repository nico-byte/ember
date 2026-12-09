"""The Adam optimizer."""

from std.math import sqrt

from ember.kernels.cpu.optim import adam_update
from ember.nn.param import ParamRef
from ember.optim.optimizer import (
    Optimizer,
    _check_grad_count,
    _check_grad_shape,
)
from ember.tensor import Tensor


struct Adam[dtype_: DType](Optimizer):
    """Adam (Kingma and Ba, 2015), with the update of `torch.optim.Adam`.

    It keeps two running averages per parameter: the mean of the gradient
    (`m`) and the mean of its square (`v`). Each parameter moves by
    `lr * m / (sqrt(v) + eps)`, with both averages corrected for their
    zero start.

    ```mojo
    var opt = Adam[DType.float32](model.parameters(), lr=1e-3)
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
    var beta1: Scalar[Self.dtype]
    """The decay rate of the mean of the gradient."""
    var beta2: Scalar[Self.dtype]
    """The decay rate of the mean of the squared gradient."""
    var eps: Scalar[Self.dtype]
    """The term added to the denominator for numerical stability."""
    var steps: Int
    """The number of steps taken so far."""
    var _m: List[Tensor[Self.dtype]]
    var _v: List[Tensor[Self.dtype]]

    def __init__(
        out self,
        var params: List[ParamRef[Self.dtype]],
        *,
        lr: Scalar[Self.dtype] = 1e-3,
        beta1: Scalar[Self.dtype] = 0.9,
        beta2: Scalar[Self.dtype] = 0.999,
        eps: Scalar[Self.dtype] = 1e-8,
    ):
        """Create the optimizer and its zeroed state.

        The defaults are those of `torch.optim.Adam`.

        Args:
            params: The parameters to update, from the layers' `parameters()`.
            lr: The learning rate.
            beta1: The decay rate of the mean of the gradient.
            beta2: The decay rate of the mean of the squared gradient.
            eps: The term added to the denominator.
        """
        self._m = List[Tensor[Self.dtype]]()
        self._v = List[Tensor[Self.dtype]]()
        for p in params:
            self._m.append(Tensor[Self.dtype](p.shape()))
            self._v.append(Tensor[Self.dtype](p.shape()))
        self.params = params^
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.steps = 0

    def step(mut self, *grads: Tensor[Self.dtype]) raises:
        """Update every parameter with one Adam step.

        Args:
            grads: One gradient per parameter, in the order of `params`.

        Raises:
            An error if the number or the shapes of the gradients do not
            match the parameters.
        """
        _check_grad_count("Adam", self.params, len(grads))
        for i in range(len(grads)):
            _check_grad_shape("Adam", self.params, i, grads[i])

        self.steps += 1
        # The bias corrections in Float64, as torch computes them in Python.
        var t = Float64(self.steps)
        var correction1 = 1 - Float64(self.beta1) ** t
        var correction2 = 1 - Float64(self.beta2) ** t
        var step_size = Scalar[Self.dtype](Float64(self.lr) / correction1)
        var correction2_sqrt = Scalar[Self.dtype](sqrt(correction2))

        for i in range(len(grads)):
            adam_update(
                self.params[i].unsafe_ptr(),
                grads[i].data,
                self._m[i].data,
                self._v[i].data,
                self.params[i].size(),
                self.beta1,
                self.beta2,
                self.eps,
                step_size,
                correction2_sqrt,
            )
