"""The tape: values, gradients and the recorded nodes of one step.

The core knows no operations. An operation calls `Tape.record` in its forward
function and `Tape.accumulate` in its backward function. `Tape.backward` runs
the nodes in the reverse order of their recording.
"""

from ember.kernels.cpu.elementwise import add, binary
from ember.tensor import Tensor, TensorLayout


comptime BackwardFn[dtype: DType] = def(
    mut Tape[dtype], Int
) raises thin -> None
"""The backward function of an operation.

It gets the tape and the index of its node. It reads the gradient of the
node's output with `Tape.grad` and adds the gradients of the inputs with
`Tape.accumulate`.

Parameters:
    dtype: The element type of the tape.
"""


@fieldwise_init
struct Value(Equatable, ImplicitlyCopyable, Writable):
    """A handle to a value on a tape.

    A value is an index into the storage of its tape. It is only valid on the
    tape that made it, until the next `Tape.reset`.
    """

    var id: Int
    """The index of the value on its tape."""

    def __eq__(self, other: Self) -> Bool:
        """Compare two handles.

        Args:
            other: The other handle.

        Returns:
            True if both refer to the same value.
        """
        return self.id == other.id

    def write_to(self, mut writer: Some[Writer]):
        """Write the handle as text, e.g. `%3`.

        Args:
            writer: The destination.
        """
        writer.write("%", self.id)


struct Node[dtype: DType](Copyable):
    """One recorded operation.

    Parameters:
        dtype: The element type of the tape.
    """

    var name: String
    """The name of the operation, for summaries, e.g. `linear`."""
    var inputs: List[Value]
    """The inputs, in the order the operation got them."""
    var output: Value
    """The output."""
    var attrs: List[Float64]
    """Scalar settings that the backward function needs, e.g. a slope."""
    var int_attrs: List[Int]
    """Integer data that the backward function needs, e.g. class labels."""
    var backward: BackwardFn[Self.dtype]
    """The backward function."""

    def __init__(
        out self,
        name: String,
        var inputs: List[Value],
        output: Value,
        backward: BackwardFn[Self.dtype],
        var attrs: List[Float64],
        var int_attrs: List[Int],
    ):
        """Create a node.

        Args:
            name: The name of the operation.
            inputs: The inputs.
            output: The output.
            backward: The backward function.
            attrs: Scalar settings for the backward function.
            int_attrs: Integer data for the backward function.
        """
        self.name = name
        self.inputs = inputs^
        self.output = output
        self.backward = backward
        self.attrs = attrs^
        self.int_attrs = int_attrs^


struct Tape[dtype: DType](Sized):
    """Records the operations of one forward pass and runs them in reverse.

    ```mojo
    var tape = Tape[DType.float32]()
    var x = tape.leaf(x_tensor^, name="x")
    var y = some_op(tape, x)     # forward functions call tape.record
    tape.backward(loss)          # backward functions call tape.accumulate
    print(tape.grad(x))
    tape.reset()                 # before the next step
    ```

    Rules:

    - A recorded value must not change until `reset`. The forward and backward
      functions read the values again in the backward pass.
    - A value needs a gradient if one of the inputs of its operation needs
      one. An operation without such an input records no node, so the
      backward pass does not calculate gradients that nothing uses.
    - The gradients of a value that several operations use add together.

    Parameters:
        dtype: The element type of all values.
    """

    var _values: List[Tensor[Self.dtype]]
    var _grads: List[Tensor[Self.dtype]]
    var _has_grad: List[Bool]
    var _needs_grad: List[Bool]
    var _names: List[String]
    var nodes: List[Node[Self.dtype]]
    """The recorded operations, in the order they ran."""
    var _backward_done: Bool

    def __init__(out self):
        """Create an empty tape."""
        self._values = List[Tensor[Self.dtype]]()
        self._grads = List[Tensor[Self.dtype]]()
        self._has_grad = List[Bool]()
        self._needs_grad = List[Bool]()
        self._names = List[String]()
        self.nodes = List[Node[Self.dtype]]()
        self._backward_done = False

    # ===------------------------------------------------------------------=== #
    # Values
    # ===------------------------------------------------------------------=== #

    def _add_value(
        mut self, var tensor: Tensor[Self.dtype], needs_grad: Bool, name: String
    ) -> Value:
        self._values.append(tensor^)
        self._grads.append(Tensor[Self.dtype](TensorLayout([0])))
        self._has_grad.append(False)
        self._needs_grad.append(needs_grad)
        self._names.append(name)
        return Value(len(self._values) - 1)

    def input(
        mut self, var tensor: Tensor[Self.dtype], *, name: String = ""
    ) -> Value:
        """Add a value that needs no gradient, e.g. a batch of data.

        Args:
            tensor: The data. A view stays a view: the tape does not copy it.
            name: A name for summaries.

        Returns:
            The handle of the value.
        """
        return self._add_value(tensor^, False, name)

    def leaf(
        mut self, var tensor: Tensor[Self.dtype], *, name: String = ""
    ) -> Value:
        """Add a value that needs a gradient.

        The tape allocates the gradient when the backward pass first reaches
        the value.

        Args:
            tensor: The data. A view stays a view: the tape does not copy it.
            name: A name for summaries.

        Returns:
            The handle of the value.
        """
        return self._add_value(tensor^, True, name)

    def __getitem__(
        self, v: Value
    ) -> ref[self._values[v.id]] Tensor[Self.dtype]:
        """The tensor of a value.

        Args:
            v: The value.

        Returns:
            A reference to the tensor.
        """
        return self._values[v.id]

    def needs_grad(self, v: Value) -> Bool:
        """Whether the backward pass calculates a gradient for a value.

        Args:
            v: The value.

        Returns:
            True if the value needs a gradient.
        """
        return self._needs_grad[v.id]

    def has_grad(self, v: Value) -> Bool:
        """Whether a gradient reached the value in the backward pass.

        Args:
            v: The value.

        Returns:
            True if the value has a gradient.
        """
        return self._has_grad[v.id]

    def grad(
        self, v: Value
    ) raises -> ref[self._grads[v.id]] Tensor[Self.dtype]:
        """The gradient of the loss with respect to a value.

        Args:
            v: The value.

        Returns:
            A reference to the gradient, with the shape of the value.

        Raises:
            An error if no gradient reached the value.
        """
        if not self._has_grad[v.id]:
            raise Error("Tape.grad: ", v, " has no gradient")
        return self._grads[v.id]

    def name(self, v: Value) -> String:
        """The name of a value for summaries: its own name or its handle.

        Args:
            v: The value.

        Returns:
            The name.
        """
        if self._names[v.id]:
            return self._names[v.id]
        return String(v)

    def __len__(self) -> Int:
        """The number of values.

        Returns:
            The number of values on the tape.
        """
        return len(self._values)

    # ===------------------------------------------------------------------=== #
    # Recording and the backward pass
    # ===------------------------------------------------------------------=== #

    def record(
        mut self,
        name: String,
        var inputs: List[Value],
        var output: Tensor[Self.dtype],
        backward: BackwardFn[Self.dtype],
        *,
        var attrs: List[Float64] = [],
        var int_attrs: List[Int] = [],
    ) raises -> Value:
        """Add the output of an operation and, if it needs a gradient, a node.

        Call this at the end of the forward function of an operation.

        Args:
            name: The name of the operation.
            inputs: The inputs of the operation.
            output: The result of the operation.
            backward: The backward function of the operation.
            attrs: Scalar settings for the backward function.
            int_attrs: Integer data for the backward function.

        Returns:
            The handle of the output.

        Raises:
            An error if `backward` already ran: call `reset` first.
        """
        if self._backward_done:
            raise Error(
                "Tape.record: the backward pass already ran; call reset()"
            )
        var needs = False
        for v in inputs:
            needs = needs or self._needs_grad[v.id]
        var out = self._add_value(output^, needs, "")
        if needs:
            self.nodes.append(
                Node[Self.dtype](
                    name, inputs^, out, backward, attrs^, int_attrs^
                )
            )
        return out

    def accumulate(mut self, v: Value, var grad: Tensor[Self.dtype]) raises:
        """Add a gradient to a value.

        The first gradient of a value becomes its gradient without a copy.
        Later gradients add to it. A value that needs no gradient ignores
        the call.

        Args:
            v: The value.
            grad: The gradient, with the shape of the value.

        Raises:
            An error if the shape of `grad` differs from the value.
        """
        if not self._needs_grad[v.id]:
            return
        if grad.layout.shape != self._values[v.id].layout.shape:
            raise Error(
                "Tape.accumulate: gradient shape ",
                grad.layout,
                " does not match ",
                self.name(v),
                " with shape ",
                self._values[v.id].layout,
            )
        if not self._has_grad[v.id]:
            self._grads[v.id] = grad^
            self._has_grad[v.id] = True
            return
        ref dst = self._grads[v.id]
        binary[add[Self.dtype, ...]](dst.data, dst.data, grad.data, dst.size)
        _ = grad^  # `grad.data` is a raw pointer: keep `grad` alive until here

    def backward(mut self, loss: Value) raises:
        """Calculate the gradient of a one-element loss for every value.

        Args:
            loss: The loss. It must have exactly one element.

        Raises:
            An error if the loss has more than one element, needs no
            gradient, or if the backward pass already ran.
        """
        if self._values[loss.id].size != 1:
            raise Error(
                "Tape.backward: the loss must have one element, not ",
                self._values[loss.id].size,
            )
        self.backward(
            loss, Tensor[Self.dtype](self._values[loss.id].layout.shape, 1)
        )

    def backward(mut self, output: Value, var seed: Tensor[Self.dtype]) raises:
        """Run the backward pass from an output with a given gradient.

        Args:
            output: The value to start from.
            seed: The gradient of the output, with its shape.

        Raises:
            An error if the output needs no gradient, if the shapes differ,
            or if the backward pass already ran.
        """
        if self._backward_done:
            raise Error(
                "Tape.backward: the backward pass already ran; call reset()"
            )
        if not self._needs_grad[output.id]:
            raise Error(
                "Tape.backward: ",
                self.name(output),
                " does not depend on a value that needs a gradient",
            )
        self.accumulate(output, seed^)
        self._backward_done = True
        for i in reversed(range(len(self.nodes))):
            if self._has_grad[self.nodes[i].output.id]:
                var f = self.nodes[i].backward
                f(self, i)

    def reset(mut self):
        """Remove all values, gradients and nodes, for the next step."""
        self._values.clear()
        self._grads.clear()
        self._has_grad.clear()
        self._needs_grad.clear()
        self._names.clear()
        self.nodes.clear()
        self._backward_done = False

    # ===------------------------------------------------------------------=== #
    # Summary
    # ===------------------------------------------------------------------=== #

    def summary(self) -> String:
        """One line for each node: its operation, inputs and output shape.

        Returns:
            The table as text.
        """
        var out = String("#  op  inputs  ->  output\n")
        for i in range(len(self.nodes)):
            ref n = self.nodes[i]
            var line = String(i, "  ", n.name, "  ")
            for j in range(len(n.inputs)):
                if j > 0:
                    line += ", "
                line += self.name(n.inputs[j])
            line += String(
                "  ->  ",
                self.name(n.output),
                " ",
                self._values[n.output.id].layout.shape,
                "\n",
            )
            out += line
        return out
