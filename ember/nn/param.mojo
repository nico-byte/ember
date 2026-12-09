"""`Parameter` and `ParamRef`: trainable tensors and references to them."""

from std.memory import ArcPointer
from std.memory.alloc import unsafe_alloc

from ember.tensor import Tensor, TensorLayout
from ember.tensor._pointer import DataPointer

comptime _Flag = Scalar[DType.bool]
comptime _FlagPointer = MutPointer[_Flag, MutUntrackedOrigin]


struct _ParamStorage[dtype: DType](Movable):
    """The memory of a parameter: value, gradient and flag.

    `Parameter` and every `ParamRef` share it through an `ArcPointer`, so it
    is freed when the last of them is gone.
    """

    var value: Tensor[Self.dtype]
    var grad: Tensor[Self.dtype]
    var has_grad: _FlagPointer

    def __init__(
        out self,
        var value: Tensor[Self.dtype],
        var grad: Tensor[Self.dtype],
        has_grad: Bool,
    ):
        self.value = value^
        self.grad = grad^
        self.has_grad = unsafe_alloc[_Flag](1)
        self.has_grad.unsafe_store(0, has_grad)

    def __deinit__(deinit self):
        self.has_grad.unsafe_free()


struct Parameter[dtype: DType](Copyable):
    """A trainable tensor and its gradient.

    The gradient has the shape of the value. A flag records whether it holds
    a gradient: `zero_grad` clears the flag and does not write the buffer,
    like `set_to_none` in PyTorch. Then the next backward pass writes the
    gradient, and later passes add to it.

    The memory is reference-counted and shared with every `ParamRef` to the
    parameter. A tape or an optimizer that holds a `ParamRef` keeps the
    memory alive, even after the layer is destroyed, and a `ParamRef` stays
    valid when the `Parameter` moves.

    Parameters:
        dtype: The element type.
    """

    var value: Tensor[Self.dtype]
    """A view of the trainable values."""
    var grad: Tensor[Self.dtype]
    """A view of the gradient. Read it only if `has_grad()` is True."""
    var _storage: ArcPointer[_ParamStorage[Self.dtype]]

    def __init__(out self, var value: Tensor[Self.dtype]):
        """Wrap a tensor as a parameter, with no gradient yet.

        Args:
            value: The initial values. The parameter takes it over.
        """
        var grad = Tensor[Self.dtype](value.layout.shape)
        self.value = value.view()
        self.grad = grad.view()
        self._storage = ArcPointer(
            _ParamStorage[Self.dtype](value^, grad^, False)
        )

    def __init__(out self, *, copy: Self):
        """Deep copy: the value, the gradient and the flag.

        Args:
            copy: The parameter to copy.
        """
        var value = copy.value.copy()
        var grad = copy.grad.copy()
        self.value = value.view()
        self.grad = grad.view()
        self._storage = ArcPointer(
            _ParamStorage[Self.dtype](value^, grad^, copy.has_grad())
        )

    def has_grad(self) -> Bool:
        """Whether `grad` holds a gradient.

        Returns:
            True after a backward pass reached the parameter, until
            `zero_grad`.
        """
        return Bool(self._storage[].has_grad.unsafe_load(0))

    def zero_grad(mut self):
        """Forget the gradient. The next backward pass overwrites it."""
        self._storage[].has_grad.unsafe_store(0, False)


struct ParamRef[dtype: DType](Copyable):
    """A shared reference to a `Parameter`: its value, gradient and flag.

    Layers return these from `parameters()`. The tape uses them to make
    leaves that share memory with the layer, and optimizers use them to
    update the values in place. Copying a `ParamRef` copies the reference,
    not the data. The parameter's memory lives as long as any `ParamRef` to
    it, so the tape and the optimizers keep it alive.

    Parameters:
        dtype: The element type.
    """

    var _data: DataPointer[Self.dtype]
    var _grad: DataPointer[Self.dtype]
    var _has_grad: _FlagPointer
    var _layout: TensorLayout
    var _storage: ArcPointer[_ParamStorage[Self.dtype]]

    def __init__(out self, param: Parameter[Self.dtype]):
        """Refer to a parameter.

        Args:
            param: The parameter.
        """
        self._data = param.value.data
        self._grad = param.grad.data
        self._has_grad = param._storage[].has_grad
        self._layout = param.value.layout.copy()
        self._storage = param._storage.copy()

    def tensor(self) -> Tensor[Self.dtype]:
        """A non-owning view of the value.

        Returns:
            A tensor that shares the parameter's storage.
        """
        return Tensor[Self.dtype](self._data, self._layout.copy())

    def grad_tensor(self) -> Tensor[Self.dtype]:
        """A non-owning view of the gradient buffer.

        Returns:
            A tensor that shares the parameter's gradient storage.
        """
        return Tensor[Self.dtype](self._grad, self._layout.copy())

    def has_grad(self) -> Bool:
        """Whether the gradient buffer holds a gradient.

        Returns:
            The flag of the parameter.
        """
        return Bool(self._has_grad.unsafe_load(0))

    def set_has_grad(self, value: Bool):
        """Set the flag of the parameter.

        Args:
            value: True after a gradient was written, False to forget it.
        """
        self._has_grad.unsafe_store(0, value)

    def shape(self) -> List[Int]:
        """The shape of the parameter.

        Returns:
            The size of each dimension.
        """
        return self._layout.shape.copy()

    def size(self) -> Int:
        """The number of elements.

        Returns:
            The product of the shape.
        """
        return self._layout.size()

    def unsafe_ptr(self) -> DataPointer[Self.dtype]:
        """The pointer to the first value, for kernels.

        Returns:
            The raw storage pointer of the value.
        """
        return self._data

    def grad_ptr(self) -> DataPointer[Self.dtype]:
        """The pointer to the first gradient element, for kernels.

        Returns:
            The raw storage pointer of the gradient.
        """
        return self._grad
