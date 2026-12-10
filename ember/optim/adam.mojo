"""The Adam optimizer."""

from std.math import sqrt
from std.os import abort
from std.sys import has_accelerator

from ember.kernels.cpu.optim import adam_update
import ember.kernels.gpu.train as gpu_train
from ember.nn.param import ParamRef
from ember.optim.optimizer import Optimizer
from ember.tensor import Device, Tensor
from ember.tensor._gpu import gpu_context


struct Adam[dtype_: DType](Optimizer):
    """Adam (Kingma and Ba, 2015), with the update of `torch.optim.Adam`.

    It keeps two running averages per parameter: the mean of the gradient
    (`m`) and the mean of its square (`v`). Each parameter moves by
    `lr * m / (sqrt(v) + eps)`, with both averages corrected for their
    zero start.

    ```mojo
    var opt = Adam[DType.float32](model.parameters(), lr=1e-3)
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
    var _counts: List[Tensor[DType.float64]]
    """Per GPU used, the step count and bias corrections on that GPU: a
    captured step must not take them from the host."""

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
        self._counts = List[Tensor[DType.float64]]()
        try:
            for p in params:
                self._m.append(Tensor[Self.dtype].zeros(p.shape(), p.device()))
                self._v.append(Tensor[Self.dtype].zeros(p.shape(), p.device()))
                if p.device().is_gpu() and len(self._counts) == 0:
                    self._counts.append(
                        Tensor[DType.float64].zeros([3], p.device())
                    )
        except e:
            abort(String("Adam: cannot allocate its state: ", e))
        self.params = params^
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.steps = 0

    def step(mut self) raises:
        """Update every parameter that has a gradient with one Adam step.

        The step count, and with it the bias correction, is shared by all
        parameters, as in `torch.optim.Adam` when every parameter has a
        gradient in every step.

        Raises:
            If a kernel cannot be launched for a parameter on the GPU.
        """
        self.steps += 1
        if len(self._counts) > 0:
            self._step_gpu()
        # The bias corrections in Float64, as torch computes them in Python.
        var t = Float64(self.steps)
        var correction1 = 1 - Float64(self.beta1) ** t
        var correction2 = 1 - Float64(self.beta2) ** t
        var step_size = Scalar[Self.dtype](Float64(self.lr) / correction1)
        var correction2_sqrt = Scalar[Self.dtype](sqrt(correction2))

        for i in range(len(self.params)):
            ref p = self.params[i]
            if not p.has_grad() or p.device().is_gpu():
                continue
            adam_update(
                p.unsafe_ptr(),
                p.grad_ptr(),
                self._m[i].unsafe_ptr(),
                self._v[i].unsafe_ptr(),
                p.size(),
                self.beta1,
                self.beta2,
                self.eps,
                step_size,
                correction2_sqrt,
            )

    def _step_gpu(mut self) raises:
        """The update of the parameters on the GPU, with the step count
        kept there."""
        comptime if has_accelerator():
            var device = self._counts[0].device()
            var ctx = gpu_context(device)
            var counts = self._counts[0]._gpu_ptr()
            gpu_train.adam_count(
                ctx,
                counts,
                Float64(self.lr),
                Float64(self.beta1),
                Float64(self.beta2),
            )
            for i in range(len(self.params)):
                ref p = self.params[i]
                if not p.has_grad() or p.device().is_cpu():
                    continue
                if p.device() != device:
                    raise Error("Adam: parameters on two GPUs")
                gpu_train.adam_update(
                    ctx,
                    p._value._gpu_ptr(),
                    p._grad._gpu_ptr(),
                    self._m[i]._gpu_ptr(),
                    self._v[i]._gpu_ptr(),
                    p.size(),
                    self.beta1,
                    self.beta2,
                    self.eps,
                    counts,
                )

    def zero_grad(mut self):
        """Forget the gradients of all parameters."""
        for p in self.params:
            p.set_has_grad(False)
