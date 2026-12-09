# Train a 16384-1024-10 MLP on 128x128 NIST SD19 digits with Ember.
#
#   uv run python experiments/sd19/download.py   # once, ~1 GB download
#   uv run mojo run -I . experiments/sd19/train.mojo
#
# The same task as MNIST with 21x more inputs per image, so the first layer's
# matmuls are large (128 x 16384 x 1024 per step with the defaults).
# Options: -D EPOCHS=n (default 5), -D HIDDEN=n (1024), -D BATCH=n (128).
# experiments/sd19/train_torch.py trains the same model in PyTorch.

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
comptime DATA_DIR = "data/sd19/"
comptime INPUTS = 128 * 128
comptime HIDDEN = get_defined_int["HIDDEN", 1024]()
comptime BATCH = get_defined_int["BATCH", 128]()
comptime EPOCHS = get_defined_int["EPOCHS", 5]()
comptime LR: Float32 = 0.01
comptime SEED = 42


def load_images(
    np: PythonObject, name: String, stats: PythonObject
) raises -> Tensor[F32]:
    """Load [N, 128, 128] uint8 images as [N, 16384] float32, normalized.

    Normalizes in place: the training set is ~4 GB as float32.
    """
    var raw = np.load(DATA_DIR + name + ".npy")
    var x = raw.reshape(Int(py=raw.shape[0]), INPUTS).astype(np.float32)
    var scale = 1.0 / (255.0 * Float64(py=stats[1]))
    var shift = Float64(py=stats[0]) / Float64(py=stats[1])
    _ = np.multiply(x, scale, out=x)
    _ = np.subtract(x, shift, out=x)
    return from_numpy[F32](x)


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
        self.fc1 = Linear[F32](INPUTS, HIDDEN, name="fc1")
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

    var stats = np.load(DATA_DIR + "stats.npy")
    var train_x = load_images(np, "train_images", stats)
    var train_y = load_labels(np, "train_labels")
    var test_x = load_images(np, "test_images", stats)
    var test_y = load_labels(np, "test_labels")
    var n = len(train_y)
    print("Train", train_x.layout.shape, "test", test_x.layout.shape)
    print("Hidden", HIDDEN, "batch", BATCH)

    var model = MLP()
    var opt = SGD[F32](model.parameters(), lr=LR)
    var tape = Tape[F32]()
    var batch_x = Tensor[F32](BATCH, INPUTS)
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
                    dest=batch_x.unsafe_ptr().unsafe_offset(i * INPUTS),
                    src=train_x.unsafe_ptr().unsafe_offset(src * INPUTS),
                    count=INPUTS,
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
