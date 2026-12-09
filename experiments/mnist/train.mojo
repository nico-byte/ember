# Train a 784-128-10 MLP on MNIST with Ember.
#
#   uv run python experiments/mnist/download.py   # once, ~11 MB
#   uv run mojo run -I . experiments/mnist/train.mojo
#
# Set the epoch count with -D EPOCHS=n (default 5). experiments/mnist/train_torch.py
# trains the same model in PyTorch for comparison.

from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.sys.defines import get_defined_int
import std.random as random
from std.time import perf_counter

from ember import Tensor, relu
from ember.autograd import Tape, Value
import ember.autograd as ag
from ember.interop import from_numpy
from ember.nn import Linear, Module, ParamRef
from ember.optim import SGD

comptime F32 = DType.float32
comptime DATA_DIR = "data/mnist/"
comptime HIDDEN = 128
comptime BATCH = 64
comptime EPOCHS = get_defined_int["EPOCHS", 5]()
comptime LR: Float32 = 0.1
comptime SEED = 42


def load_images(np: PythonObject, name: String) raises -> Tensor[F32]:
    """Load [N, 28, 28] uint8 images as [N, 784] float32, normalized."""
    var raw = np.load(DATA_DIR + name + ".npy")
    var x = raw.reshape(Int(py=raw.shape[0]), 784).astype(np.float32) / 255.0
    # Mean and standard deviation of the MNIST training pixels.
    return from_numpy[F32]((x - 0.1307) / 0.3081)


def load_labels(np: PythonObject, name: String) raises -> List[Int]:
    var raw = np.load(DATA_DIR + name + ".npy").astype(np.int64)
    var n = Int(py=raw.shape[0])
    var labels = List[Int](length=n, fill=0)
    unsafe_memcpy(
        dest=labels.unsafe_ptr().unsafe_bitcast[Int64](),
        src=raw.ctypes.data.unsafe_get_as_pointer[DType.int64](),
        count=n,
    )
    return labels^


struct MLP(Module):
    comptime dtype = F32
    var fc1: Linear[F32]
    var fc2: Linear[F32]

    def __init__(out self):
        self.fc1 = Linear[F32](784, HIDDEN, name="fc1")
        self.fc2 = Linear[F32](HIDDEN, 10, name="fc2")

    def __call__(self, mut tape: Tape[F32], x: Value) raises -> Value:
        return self.fc2(tape, ag.relu(tape, self.fc1(tape, x)))

    def predict(self, x: Tensor[F32]) raises -> Tensor[F32]:
        """The logits without a tape, for evaluation."""
        return self.fc2.forward(relu(self.fc1.forward(x)))

    def parameters(self) -> List[ParamRef[F32]]:
        var params = self.fc1.parameters()
        params.extend(self.fc2.parameters())
        return params^

    def train_step(
        self,
        mut opt: SGD[F32],
        mut tape: Tape[F32],
        x: Tensor[F32],
        labels: List[Int],
    ) raises -> Float64:
        """One SGD step on a batch; returns the batch loss."""
        opt.zero_grad()
        # The images need no gradient: `input`, not `leaf`.
        var loss = ag.cross_entropy(
            tape, self(tape, tape.input(x.view())), labels
        )
        tape.backward(loss)
        opt.step()
        var value = Float64(tape[loss].item())
        tape.reset()
        return value


def accuracy(model: MLP, x: Tensor[F32], labels: List[Int]) raises -> Float64:
    var logits = model.predict(x)
    var correct = 0
    for i in range(len(labels)):
        var row = logits.unsafe_ptr().unsafe_offset(i * 10)
        var best = 0
        for j in range(1, 10):
            if row.unsafe_load(j) > row.unsafe_load(best):
                best = j
        if best == labels[i]:
            correct += 1
    return Float64(correct) / Float64(len(labels))


def main() raises:
    var np = Python.import_module("numpy")
    random.seed(SEED)
    np.random.seed(SEED)

    var train_x = load_images(np, "train_images")
    var train_y = load_labels(np, "train_labels")
    var test_x = load_images(np, "test_images")
    var test_y = load_labels(np, "test_labels")
    var n = len(train_y)
    print("Train", train_x.layout.shape, "test", test_x.layout.shape)

    var model = MLP()
    var opt = SGD[F32](model.parameters(), lr=LR)
    var tape = Tape[F32]()
    var batch_x = Tensor[F32](BATCH, 784)
    var batch_y = List[Int](length=BATCH, fill=0)
    var steps = n // BATCH  # drop the last partial batch

    for epoch in range(1, EPOCHS + 1):
        var order = np.random.permutation(n).astype(np.int64)
        var perm = order.ctypes.data.unsafe_get_as_pointer[DType.int64]()
        var start = perf_counter()
        var total_loss = 0.0
        for step in range(steps):
            # Gather the shuffled rows into the batch buffers.
            for i in range(BATCH):
                var src = Int(perm.unsafe_load(step * BATCH + i))
                unsafe_memcpy(
                    dest=batch_x.unsafe_ptr().unsafe_offset(i * 784),
                    src=train_x.unsafe_ptr().unsafe_offset(src * 784),
                    count=784,
                )
                batch_y[i] = train_y[src]
            total_loss += model.train_step(opt, tape, batch_x, batch_y)
        var seconds = perf_counter() - start
        _ = order  # keep the permutation alive while `perm` is in use
        print(
            "epoch",
            epoch,
            "| loss",
            round(total_loss / Float64(steps), 4),
            "| test accuracy",
            round(100.0 * accuracy(model, test_x, test_y), 2),
            "% |",
            round(seconds, 2),
            "s",
        )
