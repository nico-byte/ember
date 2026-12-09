"""The `Module` trait: a layer or a model with parameters."""

from ember.autograd.tape import Tape, Value
from ember.nn.param import ParamRef


trait Module:
    """A layer or model that maps one value to another on a tape.

    A model is a struct of layers. It implements `__call__` by calling its
    layers in order, and `parameters` by collecting theirs:

    ```mojo
    struct MLP(Module):
        comptime dtype = DType.float32
        var fc1: Linear[Self.dtype]
        var fc2: Linear[Self.dtype]

        def __call__(self, mut tape: Tape[Self.dtype], x: Value) raises -> Value:
            return self.fc2(tape, relu(tape, self.fc1(tape, x)))

        def parameters(self) -> List[ParamRef[Self.dtype]]:
            var params = self.fc1.parameters()
            params.extend(self.fc2.parameters())
            return params^
    ```
    """

    comptime dtype: DType
    """The element type of the parameters."""

    def __call__(self, mut tape: Tape[Self.dtype], x: Value) raises -> Value:
        """Apply the module on a tape.

        Args:
            tape: The tape.
            x: The input.

        Returns:
            The output.

        Raises:
            An error if the input does not fit the module.
        """
        ...

    def parameters(self) -> List[ParamRef[Self.dtype]]:
        """References to the trainable parameters, for an optimizer.

        Returns:
            The parameters, in a fixed order.
        """
        ...
