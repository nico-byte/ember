from std.python import Python
from std.time import perf_counter_ns

from ember import Tensor, matmul
from ember.autograd import Tape
from ember.autograd import sum as tape_sum
from ember.nn import Linear

comptime N = 1024
comptime NUM_ITER = 500


def report(name: String, total_ns: Float64, min_ns: Float64):
    print(
        "matmul (",
        name,
        "): avg ",
        total_ns / NUM_ITER / 1e3,
        " us, min ",
        min_ns / 1e3,
        " us",
        sep="",
    )


def main() raises:
    print("Running", N, "x", N, "matmul benchmarks...")

    var total = 0.0
    var best = 1e18
    for _ in range(NUM_ITER):
        var a = Tensor[DType.float32](N, N)
        var b = Tensor[DType.float32](N, N)
        a.rand()
        b.rand()

        var start = perf_counter_ns()
        var c = matmul(a, b)
        var elapsed = Float64(perf_counter_ns() - start)
        _ = c^
        total += elapsed
        best = min(best, elapsed)
    report("mojo", total, best)

    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var shape = Python.tuple(N, N)

    total = 0.0
    best = 1e18
    for _ in range(NUM_ITER):
        var a = np.ones(shape).astype(np.float32)
        var b = np.ones(shape).astype(np.float32)
        var start = perf_counter_ns()
        _ = np.matmul(a, b)
        var elapsed = Float64(perf_counter_ns() - start)
        total += elapsed
        best = min(best, elapsed)
    report("numpy", total, best)

    total = 0.0
    best = 1e18
    for _ in range(NUM_ITER):
        var a = torch.ones(shape)
        var b = torch.ones(shape)
        var start = perf_counter_ns()
        _ = torch.matmul(a, b)
        var elapsed = Float64(perf_counter_ns() - start)
        total += elapsed
        best = min(best, elapsed)
    report("torch", total, best)

    var layer = Linear[DType.float32](512, 256)
    var input = Tensor[DType.float32](12, 512)  # batch size 12
    input.rand()
    var tape = Tape[DType.float32]()
    var x = tape.leaf(input^, name="x")
    var y = layer(tape, x)
    tape.backward(tape_sum(tape, y))
    print()
    print(layer, "output shape:", tape[y].layout.shape)
    print(
        "grad shapes: input",
        tape.grad(x).layout.shape,
        "weight",
        layer.weight.grad.layout.shape,
        "bias",
        layer.bias.grad.layout.shape,
    )
