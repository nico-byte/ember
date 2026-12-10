"""`Sequential`: layers applied one after another."""

from std.utils import Variant

from ember.autograd.tape import Tape, Value
from ember.nn.conv import Conv2d
from ember.nn.layers import Flatten, MaxPool2d, ReLU, Sigmoid, Tanh
from ember.nn.linear import Linear
from ember.nn.module import Module
from ember.nn.param import ParamRef
from ember.tensor import Tensor


comptime Layer[dtype: DType] = Variant[
    Linear[dtype],
    Conv2d[dtype],
    ReLU[dtype],
    Sigmoid[dtype],
    Tanh[dtype],
    MaxPool2d[dtype],
    Flatten[dtype],
]
"""One layer of a `Sequential`: any of the layers of `ember.nn`.

Parameters:
    dtype: The element type.
"""


struct Sequential[dtype_: DType](Defaultable, Module, Sized, Writable):
    """Layers applied one after another, as `torch.nn.Sequential`.

    ```mojo
    var model = Sequential[DType.float32]()
    model.append(Linear[DType.float32](784, 128))
    model.append(ReLU[DType.float32]())
    model.append(Linear[DType.float32](128, 10))
    var logits = model(tape, x)
    ```

    The layers are those of `ember.nn`. For other layers, write a struct
    that implements `Module`.

    Parameters:
        dtype_: The element type.
    """

    comptime dtype = Self.dtype_
    """The element type."""

    var layers: List[Layer[Self.dtype]]
    """The layers, in order."""

    def __init__(out self):
        """Create an empty model."""
        self.layers = List[Layer[Self.dtype]]()

    def append(mut self, var layer: Layer[Self.dtype]):
        """Add a layer at the end.

        Args:
            layer: The layer; it is moved into the model.
        """
        self.layers.append(layer^)

    def __len__(self) -> Int:
        """The number of layers.

        Returns:
            The number of layers.
        """
        return len(self.layers)

    def __call__(self, mut tape: Tape[Self.dtype], x: Value) raises -> Value:
        """Apply the layers on a tape.

        Args:
            tape: The tape.
            x: The input of the first layer.

        Returns:
            The output of the last layer.

        Raises:
            An error if a layer refuses its input.
        """
        var h = x
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            if layer.isa[Linear[Self.dtype]]():
                h = layer[Linear[Self.dtype]](tape, h)
            elif layer.isa[Conv2d[Self.dtype]]():
                h = layer[Conv2d[Self.dtype]](tape, h)
            elif layer.isa[ReLU[Self.dtype]]():
                h = layer[ReLU[Self.dtype]](tape, h)
            elif layer.isa[Sigmoid[Self.dtype]]():
                h = layer[Sigmoid[Self.dtype]](tape, h)
            elif layer.isa[Tanh[Self.dtype]]():
                h = layer[Tanh[Self.dtype]](tape, h)
            elif layer.isa[MaxPool2d[Self.dtype]]():
                h = layer[MaxPool2d[Self.dtype]](tape, h)
            else:
                h = layer[Flatten[Self.dtype]](tape, h)
        return h

    def forward(self, input: Tensor[Self.dtype]) raises -> Tensor[Self.dtype]:
        """Apply the layers without a tape.

        Args:
            input: The input of the first layer.

        Returns:
            The output of the last layer.

        Raises:
            An error if a layer refuses its input.
        """
        var h = input.view()  # no copy; each layer makes a new tensor
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            if layer.isa[Linear[Self.dtype]]():
                h = layer[Linear[Self.dtype]].forward(h)
            elif layer.isa[Conv2d[Self.dtype]]():
                h = layer[Conv2d[Self.dtype]].forward(h)
            elif layer.isa[ReLU[Self.dtype]]():
                h = layer[ReLU[Self.dtype]].forward(h)
            elif layer.isa[Sigmoid[Self.dtype]]():
                h = layer[Sigmoid[Self.dtype]].forward(h)
            elif layer.isa[Tanh[Self.dtype]]():
                h = layer[Tanh[Self.dtype]].forward(h)
            elif layer.isa[MaxPool2d[Self.dtype]]():
                h = layer[MaxPool2d[Self.dtype]].forward(h)
            else:
                h = layer[Flatten[Self.dtype]].forward(h)
        return h^

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """References to the parameters of all layers, in order.

        Returns:
            The parameters.
        """
        var params = List[ParamRef[Self.dtype]]()
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            if layer.isa[Linear[Self.dtype]]():
                params.extend(layer[Linear[Self.dtype]].parameters())
            elif layer.isa[Conv2d[Self.dtype]]():
                params.extend(layer[Conv2d[Self.dtype]].parameters())
        return params^

    def write_to(self, mut writer: Some[Writer]):
        """Write the model as text, one layer per line.

        Args:
            writer: The destination.
        """
        writer.write("Sequential(")
        for i in range(len(self.layers)):
            ref layer = self.layers[i]
            writer.write("\n  (", i, ") ")
            if layer.isa[Linear[Self.dtype]]():
                writer.write(layer[Linear[Self.dtype]])
            elif layer.isa[Conv2d[Self.dtype]]():
                writer.write(layer[Conv2d[Self.dtype]])
            elif layer.isa[ReLU[Self.dtype]]():
                writer.write(layer[ReLU[Self.dtype]])
            elif layer.isa[Sigmoid[Self.dtype]]():
                writer.write(layer[Sigmoid[Self.dtype]])
            elif layer.isa[Tanh[Self.dtype]]():
                writer.write(layer[Tanh[Self.dtype]])
            elif layer.isa[MaxPool2d[Self.dtype]]():
                writer.write(layer[MaxPool2d[Self.dtype]])
            else:
                writer.write(layer[Flatten[Self.dtype]])
        writer.write("\n)")
