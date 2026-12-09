"""`ParamRef`: a reference to a parameter tensor of a layer."""

from ember.tensor import Tensor, TensorLayout
from ember.tensor._pointer import DataPointer


struct ParamRef[dtype: DType](Copyable):
    """A non-owning reference to a parameter tensor of a layer.

    Layers return these from `parameters()`, and optimizers keep them to
    update the weights in place. Copying a `ParamRef` copies the reference,
    not the data, so a list of them can be copied and joined freely. A
    `ParamRef` must not outlive the layer it points into.

    Parameters:
        dtype: The element type.
    """

    var _data: DataPointer[Self.dtype]
    var _layout: TensorLayout

    def __init__(out self, tensor: Tensor[Self.dtype]):
        """Refer to the storage of a contiguous tensor.

        Args:
            tensor: The parameter tensor. It must stay alive while the
                reference is used.
        """
        self._data = tensor.data
        self._layout = tensor.layout.copy()

    def tensor(self) -> Tensor[Self.dtype]:
        """A non-owning view of the parameter.

        Returns:
            A tensor that shares the parameter's storage.
        """
        return Tensor[Self.dtype](self._data, self._layout.copy())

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
        """The pointer to the first element, for kernels.

        Returns:
            The raw storage pointer.
        """
        return self._data
