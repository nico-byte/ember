# A 784-128-10 MLP with one SGD step on random data. The full MNIST version
# is experiments/mnist/train.mojo.
from ember import Tensor, relu, relu_backward
from ember.nn import Linear, ParamRef, cross_entropy
from ember.optim import SGD

comptime F32 = DType.float32
comptime LR: Float32 = 0.1


# --8<-- [start:model]
struct MLP(Movable):
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self):
        self.fc1 = Linear[F32](784, 128)
        self.fc2 = Linear[F32](128, 10)

    def forward(self, x: Tensor[F32]) raises -> Tensor[F32]:
        return self.fc2.forward(relu(self.fc1.forward(x)))

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.fc1.parameters()
        params.extend(self.fc2.parameters())
        return params^

    # --8<-- [end:model]

    # --8<-- [start:step]
    def train_step(
        mut self, mut opt: SGD[F32], x: Tensor[F32], labels: List[Int]
    ) raises -> Float64:
        # Forward pass. Keep `h`: the backward pass needs it.
        var h = relu(self.fc1.forward(x))
        var logits = self.fc2.forward(h)
        # Loss and d(loss)/d(logits) in one call.
        var loss_grad = cross_entropy(logits, labels)
        # Backward pass, from the last layer to the first.
        var g2 = self.fc2.backward(h, loss_grad[1])
        var g1 = self.fc1.backward_params(x, relu_backward(h, g2[0]))
        # Update the parameters, in the order of `parameters()`.
        opt.step(g1[0], g1[1], g2[1], g2[2])
        return loss_grad[0]

    # --8<-- [end:step]


def main() raises:
    var model = MLP()
    var opt = SGD[F32](model.parameters(), lr=LR)
    var x = Tensor[F32](64, 784)
    x.rand()
    var labels = List[Int](length=64, fill=3)
    for _ in range(3):
        print("loss", model.train_step(opt, x, labels))
