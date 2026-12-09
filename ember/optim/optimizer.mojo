"""The `Optimizer` trait."""

from ember.nn.param import ParamRef


trait Optimizer:
    """Updates a fixed list of parameters from their gradients.

    An optimizer gets its parameters when it is created, as `ParamRef`s from
    a module's `parameters()`. It keeps any state it needs per parameter, for
    example a running average, in the same order.

    ```mojo
    opt.zero_grad()
    var loss = cross_entropy(tape, model(tape, x), labels)
    tape.backward(loss)
    opt.step()
    tape.reset()
    ```
    """

    comptime dtype: DType
    """The element type of the parameters."""

    def step(mut self) raises:
        """Update every parameter that has a gradient, in place.

        A parameter without a gradient, e.g. one the loss does not depend
        on, keeps its value, as in PyTorch.

        Raises:
            An error if an update fails.
        """
        ...

    def zero_grad(mut self):
        """Forget the gradients of all parameters.

        Call this before each backward pass. Without it, the gradients of
        the next pass add to the current ones.
        """
        ...
