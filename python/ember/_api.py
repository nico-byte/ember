"""The training API: a tape for automatic differentiation, layers and
optimizers, on float32 NumPy arrays.

The Mojo objects live in `_ext`; the classes here give them a Python shape:

    >>> import numpy as np, ember
    >>> model = ember.Sequential(ember.Linear(784, 128), ember.ReLU(), ember.Linear(128, 10))
    >>> opt = ember.Adam(model.parameters(), lr=1e-3)
    >>> tape = ember.Tape()
    >>> x = tape.input(images)               # float32 [batch, 784]
    >>> loss = ember.cross_entropy(model(x), labels)
    >>> tape.backward(loss)
    >>> opt.step(); opt.zero_grad(); tape.reset()

Layers called on a NumPy array run without a tape, for inference.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from . import _ext

__all__ = [
    "SGD",
    "Adam",
    "Conv2d",
    "Flatten",
    "Linear",
    "MaxPool2d",
    "Module",
    "Parameter",
    "ReLU",
    "Sequential",
    "Sigmoid",
    "Tanh",
    "Tape",
    "Value",
    "conv2d",
    "cross_entropy",
    "linear",
    "max_pool2d",
    "mse",
    "relu",
    "relu_",
    "seed",
    "sigmoid",
    "tanh",
]


def _f32(x) -> np.ndarray:
    return np.ascontiguousarray(x, dtype=np.float32)


# --------------------------------------------------------------------------- #
# Tape and values
# --------------------------------------------------------------------------- #


class Tape:
    """Records operations on values, then calculates the gradients of a loss.

    One tape is used for one training step: `backward`, then `reset` before
    the next step. The backward pass frees each intermediate value and
    gradient as soon as nothing needs it any more, so only inputs, leaves,
    parameters, the loss and values marked with `Value.retain` can be read
    afterwards.
    """

    def __init__(self) -> None:
        self._tape = _ext.Tape()
        self._step = 0
        self._arrays: list[np.ndarray] = []

    def input(self, array, name: str = "") -> Value:
        """Add data that needs no gradient, e.g. a batch of images.

        A float32 C-contiguous array is used without a copy, so it must not
        change until `reset`. Other arrays are converted first.
        """
        a = _f32(array)
        self._arrays.append(a)
        return Value(self, self._tape.input(a, name))

    def leaf(self, array, name: str = "") -> Value:
        """Add a copy of `array` as a value that gets a gradient."""
        return Value(self, self._tape.leaf(_f32(array), name))

    def param(self, p: Parameter, name: str = "") -> Value:
        """Add a parameter. Its gradient goes into the parameter, where an
        optimizer reads it."""
        return Value(self, self._tape.param(p._p, name or p.name))

    def backward(self, loss: Value) -> None:
        """Calculate the gradients of a scalar `loss`."""
        self._check(loss)
        self._tape.backward(loss._id)

    def reset(self) -> None:
        """Clear the tape for the next step. Values from earlier steps can no
        longer be used. Parameter gradients stay until `zero_grad`."""
        self._tape.reset()
        self._arrays.clear()
        self._step += 1

    def summary(self) -> str:
        """A table of the recorded operations, shapes and sizes."""
        return str(self._tape.summary())

    def memory(self) -> dict:
        """Bytes of the step: values, values kept for backward, gradients,
        and the most held at once (`peak`)."""
        values, kept, grads, peak = self._tape.memory()
        return {
            "values": int(values),
            "kept": int(kept),
            "grads": int(grads),
            "peak": int(peak),
        }

    def __len__(self) -> int:
        return int(self._tape.size())

    def _check(self, *values: Value) -> None:
        for v in values:
            if not isinstance(v, Value):
                raise TypeError(f"expected an ember.Value, got {type(v).__name__}")
            if v._tape is not self:
                raise ValueError("the values are on different tapes")
            if v._step != self._step:
                raise ValueError("the value is from before the last Tape.reset()")


class Value:
    """A tensor on a tape. Operations on values are recorded for `backward`."""

    __slots__ = ("_id", "_step", "_tape")

    def __init__(self, tape: Tape, id) -> None:
        self._tape = tape
        self._id = int(id)
        self._step = tape._step

    @property
    def shape(self) -> tuple:
        self._tape._check(self)
        return tuple(self._tape._tape.shape(self._id))

    def numpy(self) -> np.ndarray:
        """A copy of the data."""
        self._tape._check(self)
        return self._tape._tape.value(self._id)

    def item(self) -> float:
        """The value of a one-element tensor, e.g. a loss."""
        self._tape._check(self)
        return float(self._tape._tape.item(self._id))

    @property
    def grad(self) -> np.ndarray | None:
        """A copy of the gradient after `backward`, or None."""
        self._tape._check(self)
        return self._tape._tape.grad(self._id)

    def retain(self) -> Value:
        """Keep this value and its gradient through `backward`."""
        self._tape._check(self)
        self._tape._tape.retain(self._id)
        return self

    def backward(self) -> None:
        """Same as `tape.backward(self)`."""
        self._tape.backward(self)

    def _op1(self, op: str) -> Value:
        self._tape._check(self)
        return Value(self._tape, self._tape._tape.op1(op, self._id))

    def _op2(self, op: str, other: Value) -> Value:
        self._tape._check(self, other)
        return Value(self._tape, self._tape._tape.op2(op, self._id, other._id))

    def relu(self) -> Value:
        return self._op1("relu")

    def relu_(self) -> Value:
        """ReLU that overwrites this value instead of making a new one. Use
        the result, not this value, afterwards."""
        return self._op1("relu_")

    def sigmoid(self) -> Value:
        return self._op1("sigmoid")

    def tanh(self) -> Value:
        return self._op1("tanh")

    def sum(self) -> Value:
        return self._op1("sum")

    def mean(self) -> Value:
        return self._op1("mean")

    def reshape(self, *shape) -> Value:
        """A value with the same elements in a new shape; one size may be -1."""
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        shape = list(shape)
        if shape.count(-1) == 1:
            known = int(np.prod([d for d in shape if d != -1]))
            shape[shape.index(-1)] = int(np.prod(self.shape)) // max(known, 1)
        self._tape._check(self)
        return Value(self._tape, self._tape._tape.reshape(self._id, shape))

    def flatten(self) -> Value:
        """[batch, ...] to [batch, features]."""
        return self.reshape(self.shape[0], -1)

    def __add__(self, other: Value) -> Value:
        return self._op2("add", other)

    def __mul__(self, other: Value) -> Value:
        return self._op2("mul", other)

    def __repr__(self) -> str:
        if self._step != self._tape._step:
            return "Value(stale)"
        return f"Value(shape={self.shape})"


# --------------------------------------------------------------------------- #
# Functions: on values they are recorded, on arrays they run directly
# --------------------------------------------------------------------------- #


def relu(x):
    """max(0, x) of a Value or an array."""
    if isinstance(x, Value):
        return x.relu()
    return _ext.relu(_f32(x))


def relu_(x: Value) -> Value:
    """ReLU in place on a tape: saves the memory of one activation."""
    return x.relu_()


def sigmoid(x):
    """The sigmoid of a Value or an array."""
    if isinstance(x, Value):
        return x.sigmoid()
    return _ext.sigmoid(_f32(x))


def tanh(x):
    """The tanh of a Value or an array."""
    if isinstance(x, Value):
        return x.tanh()
    return _ext.tanh(_f32(x))


def _as_value(tape: Tape, p) -> Value:
    if isinstance(p, Value):
        return p
    if isinstance(p, Parameter):
        return tape.param(p)
    raise TypeError(f"expected a Value or a Parameter, got {type(p).__name__}")


def linear(x, weight, bias=None):
    """x @ weight.T + bias, as `torch.nn.functional.linear`.

    On a Value, `weight` and `bias` are Parameters or Values; on an array,
    they are arrays or Parameters.
    """
    if isinstance(x, Value):
        t = x._tape
        w = _as_value(t, weight)
        b = -1 if bias is None else _as_value(t, bias)._id
        t._check(x, w)
        return Value(t, t._tape.linear(x._id, w._id, b))
    from . import matmul_nt  # the 2D product of ember/__init__.py

    w = weight.numpy() if isinstance(weight, Parameter) else weight
    y = matmul_nt(_f32(x), _f32(w))
    if bias is not None:
        y += (bias.numpy() if isinstance(bias, Parameter) else _f32(bias)).reshape(
            1, -1
        )
    return y


def conv2d(x, weight, bias=None, stride: int = 1, padding: int = 0):
    """A 2D convolution of NCHW images, as `torch.nn.functional.conv2d`."""
    if isinstance(x, Value):
        t = x._tape
        w = _as_value(t, weight)
        b = -1 if bias is None else _as_value(t, bias)._id
        t._check(x, w)
        return Value(t, t._tape.conv2d(x._id, w._id, b, (stride, padding)))
    w = weight.numpy() if isinstance(weight, Parameter) else _f32(weight)
    if isinstance(bias, Parameter):
        bias = bias.numpy()
    b = None if bias is None else _f32(bias).reshape(-1)
    return _ext.conv2d(_f32(x), w, b, stride, padding)


def max_pool2d(x, kernel: int, stride: int | None = None):
    """Max pooling of NCHW images over square windows, without padding.
    `stride` defaults to `kernel`."""
    s = kernel if stride is None else stride
    if isinstance(x, Value):
        x._tape._check(x)
        return Value(x._tape, x._tape._tape.max_pool2d(x._id, kernel, s))
    return _ext.max_pool2d(_f32(x), kernel, s)


def cross_entropy(logits, labels):
    """The mean cross-entropy of logits [n, classes] and n integer labels,
    as `torch.nn.functional.cross_entropy`. On arrays it returns a float."""
    labels = np.ascontiguousarray(labels, dtype=np.int64).reshape(-1)
    if isinstance(logits, Value):
        logits._tape._check(logits)
        t = logits._tape
        return Value(t, t._tape.cross_entropy(logits._id, labels))
    t = Tape()
    return t._tape.item(t._tape.cross_entropy(t._tape.input(_f32(logits), ""), labels))


def mse(prediction, target):
    """The mean squared error. On a Value, `target` may be an array or a
    Value; on arrays it returns a float."""
    if isinstance(prediction, Value):
        if not isinstance(target, Value):
            target = prediction._tape.input(target)
        return prediction._op2("mse", target)
    d = _f32(prediction) - _f32(target)
    return float(np.mean(d * d))


def seed(value: int) -> None:
    """Seed the random numbers that initialize new layers."""
    _ext.seed(int(value))


# --------------------------------------------------------------------------- #
# Parameters and layers
# --------------------------------------------------------------------------- #


class Parameter:
    """A trainable float32 tensor and its gradient, shared between a layer,
    the tapes it is used on and an optimizer."""

    def __init__(self, data, name: str = "") -> None:
        self._p = (
            data if isinstance(data, _ext.Parameter) else _ext.parameter(_f32(data))
        )
        self.name = name

    @property
    def shape(self) -> tuple:
        return tuple(self._p.shape())

    def numpy(self) -> np.ndarray:
        """A copy of the data."""
        return self._p.numpy()

    @property
    def grad(self) -> np.ndarray | None:
        """A copy of the gradient, or None if there is none."""
        return self._p.grad()

    def assign(self, array) -> None:
        """Overwrite the data with an array of the same shape."""
        a = _f32(array)
        if a.shape != self.shape:
            raise ValueError(
                f"cannot assign an array of shape {a.shape} to a parameter of shape {self.shape}"
            )
        self._p.assign(a)

    def __repr__(self) -> str:
        return f"Parameter(shape={self.shape})"


class Module:
    """Base class of layers. A subclass sets `forward(x)`; calling the
    module on a Value records it on that value's tape, calling it on an
    array runs it directly."""

    def forward(self, x):
        raise NotImplementedError

    def __call__(self, x):
        return self.forward(x)

    def parameters(self) -> list[Parameter]:
        """The trainable parameters of this module and of its sub-modules."""
        out: list[Parameter] = []
        for v in vars(self).values():
            if isinstance(v, Parameter):
                out.append(v)
            elif isinstance(v, Module):
                out.extend(v.parameters())
            elif isinstance(v, (list, tuple)):
                for m in v:
                    if isinstance(m, Module):
                        out.extend(m.parameters())
        return out

    def state_dict(self) -> dict[str, np.ndarray]:
        """Copies of the parameters by name, e.g. for `np.savez`."""
        return {f"p{i}": p.numpy() for i, p in enumerate(self.parameters())}

    def load_state_dict(self, state: dict) -> None:
        """Overwrite the parameters with arrays from `state_dict`."""
        params = self.parameters()
        if len(state) != len(params):
            raise ValueError(f"expected {len(params)} arrays, got {len(state)}")
        for i, p in enumerate(params):
            p.assign(state[f"p{i}"])


class Linear(Module):
    """y = x @ weight.T + bias, as `torch.nn.Linear`. The weight is
    [out_features, in_features], Xavier-uniform; the bias is zero."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        w, b = _ext.linear_parameters(in_features, out_features, bias)
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(w, "weight")
        self.bias = None if b is None else Parameter(b, "bias")

    def forward(self, x):
        return linear(x, self.weight, self.bias)

    def __repr__(self) -> str:
        return f"Linear({self.in_features}, {self.out_features}, bias={self.bias is not None})"


class Conv2d(Module):
    """A 2D convolution over NCHW images, as `torch.nn.Conv2d` with square
    kernels. He-uniform weights, a zero bias."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        w, b = _ext.conv2d_parameters(in_channels, out_channels, kernel_size, bias)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.weight = Parameter(w, "weight")
        self.bias = None if b is None else Parameter(b, "bias")

    def forward(self, x):
        return conv2d(x, self.weight, self.bias, self.stride, self.padding)

    def __repr__(self) -> str:
        return (
            f"Conv2d({self.in_channels}, {self.out_channels}, {self.kernel_size},"
            f" stride={self.stride}, padding={self.padding})"
        )


class ReLU(Module):
    """max(0, x). With `inplace=True` it overwrites its input on a tape."""

    def __init__(self, inplace: bool = False) -> None:
        self.inplace = inplace

    def forward(self, x):
        if self.inplace and isinstance(x, Value):
            return x.relu_()
        return relu(x)

    def __repr__(self) -> str:
        return "ReLU(inplace=True)" if self.inplace else "ReLU()"


class Sigmoid(Module):
    def forward(self, x):
        return sigmoid(x)

    def __repr__(self) -> str:
        return "Sigmoid()"


class Tanh(Module):
    def forward(self, x):
        return tanh(x)

    def __repr__(self) -> str:
        return "Tanh()"


class MaxPool2d(Module):
    def __init__(self, kernel_size: int, stride: int | None = None) -> None:
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        return max_pool2d(x, self.kernel_size, self.stride)

    def __repr__(self) -> str:
        return (
            f"MaxPool2d({self.kernel_size}, stride={self.stride or self.kernel_size})"
        )


class Flatten(Module):
    """[batch, ...] to [batch, features]."""

    def forward(self, x):
        if isinstance(x, Value):
            return x.flatten()
        x = np.asarray(x)
        return x.reshape(x.shape[0], -1)

    def __repr__(self) -> str:
        return "Flatten()"


class Sequential(Module):
    """Modules applied one after another."""

    def __init__(self, *modules: Module) -> None:
        self.modules = list(modules)

    def forward(self, x):
        for m in self.modules:
            x = m(x)
        return x

    def __getitem__(self, i: int) -> Module:
        return self.modules[i]

    def __len__(self) -> int:
        return len(self.modules)

    def __repr__(self) -> str:
        inner = "\n".join(f"  ({i}) {m!r}" for i, m in enumerate(self.modules))
        return f"Sequential(\n{inner}\n)"


# --------------------------------------------------------------------------- #
# Optimizers
# --------------------------------------------------------------------------- #


def _params(params: Iterable[Parameter]) -> list:
    params = list(params)
    if not params:
        raise ValueError("the optimizer got no parameters")
    for p in params:
        if not isinstance(p, Parameter):
            raise TypeError(f"expected ember.Parameter, got {type(p).__name__}")
    return [p._p for p in params]


class SGD:
    """Plain stochastic gradient descent: p -= lr * grad."""

    def __init__(self, params: Iterable[Parameter], lr: float) -> None:
        self.lr = lr
        self._opt = _ext.sgd(_params(params), float(lr))

    def step(self) -> None:
        self._opt.step()

    def zero_grad(self) -> None:
        self._opt.zero_grad()


class Adam:
    """Adam, with the defaults of `torch.optim.Adam`."""

    def __init__(
        self,
        params: Iterable[Parameter],
        lr: float = 1e-3,
        betas: Sequence[float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.lr = lr
        b1, b2 = betas
        self._opt = _ext.adam(
            _params(params), (float(lr), float(b1), float(b2), float(eps))
        )

    def step(self) -> None:
        self._opt.step()

    def zero_grad(self) -> None:
        self._opt.zero_grad()
