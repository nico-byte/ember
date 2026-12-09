from std.python import Python, PythonObject

from ember.autograd import (
    Tape,
    Value,
    add,
    cross_entropy,
    linear,
    mean,
    mse,
    mul,
    relu,
    reshape,
    sigmoid,
    sum,
    tanh,
)
from ember.interop import from_numpy
from test.utils.compare import check_tensor
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime OpFn = def(mut Tape[F32], List[Value]) raises thin -> Value


def check_op[
    f: OpFn
](
    mut results: TensorTestResults,
    name: String,
    torch_fn: PythonObject,
    arrays: PythonObject,
    leaves: List[Bool],
) raises:
    """Compare an operation with torch: the output and every input gradient.

    The backward pass starts from a random output gradient, so each element
    of the output gets a different weight.

    Args:
        results: The test results.
        name: The name of the test.
        torch_fn: The torch function that takes the same inputs.
        arrays: A Python list of NumPy float32 arrays, one per input.
        leaves: For each input, True if it needs a gradient.
    """
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var call = Python.evaluate("lambda f, args: f(*args)")
    var leaf = Python.evaluate(
        "lambda a, g: __import__('torch').tensor(a, requires_grad=g)"
    )

    var tape = Tape[F32]()
    var values = List[Value]()
    var tensors = Python.list()
    for i in range(len(leaves)):
        var t = from_numpy[F32](arrays[i])
        if leaves[i]:
            values.append(tape.leaf(t^))
        else:
            values.append(tape.input(t^))
        tensors.append(leaf(arrays[i], leaves[i]))
    var out = f(tape, values)
    var t_out = call(torch_fn, tensors)
    check_tensor(results, name + ": forward", tape[out], t_out)

    var shape = Python.list()
    for d in tape[out].layout.shape:
        shape.append(d)
    var seed = np.asarray(np.random.standard_normal(shape), dtype=np.float32)
    tape.backward(out, from_numpy[F32](seed))
    t_out.backward(torch.from_numpy(seed).reshape(t_out.shape))

    for i in range(len(leaves)):
        var label = String(name, ": grad of input ", i)
        if leaves[i]:
            check_tensor(results, label, tape.grad(values[i]), tensors[i].grad)
        else:
            results.assert_close(
                Float64(tape.has_grad(values[i])), 0, label + " (none)"
            )


def _randn(*dims: Int) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var shape = Python.list()
    for d in dims:
        shape.append(d)
    return np.random.standard_normal(shape).astype(np.float32)


def _list(a: PythonObject) raises -> PythonObject:
    return Python.list(a)


def _list(a: PythonObject, b: PythonObject) raises -> PythonObject:
    return Python.list(a, b)


def _list(
    a: PythonObject, b: PythonObject, c: PythonObject
) raises -> PythonObject:
    return Python.list(a, b, c)


# Each operation with the signature that `check_op` calls.


def _linear(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return linear(t, v[0], v[1], v[2])


def _linear_no_bias(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return linear(t, v[0], v[1])


def _relu(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return relu(t, v[0])


def _sigmoid(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return sigmoid(t, v[0])


def _tanh(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return tanh(t, v[0])


def _add(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return add(t, v[0], v[1])


def _mul(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mul(t, v[0], v[1])


def _sum(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return sum(t, v[0])


def _mean(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mean(t, v[0])


def _mse(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return mse(t, v[0], v[1])


def _reshape(mut t: Tape[F32], v: List[Value]) raises -> Value:
    return reshape(t, v[0], [6, 10])


def check_all_ops(mut results: TensorTestResults) raises:
    """Every operation against torch, with inputs that are not a multiple of
    the SIMD width."""
    print("\nTest: autograd operations vs torch.autograd")
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")
    var ev = Python.evaluate

    check_op[_linear](
        results,
        "linear, bias [7]",
        F.linear,
        _list(_randn(5, 11), _randn(7, 11), _randn(7)),
        [True, True, True],
    )
    check_op[_linear](
        results,
        "linear, bias [1, 7]",
        ev(
            "lambda x, w, b: __import__('torch').nn.functional.linear(x, w,"
            " b.reshape(-1))"
        ),
        _list(_randn(5, 11), _randn(7, 11), _randn(1, 7)),
        [True, True, True],
    )
    check_op[_linear_no_bias](
        results,
        "linear, no bias",
        F.linear,
        _list(_randn(5, 11), _randn(7, 11)),
        [True, True],
    )
    check_op[_linear](
        results,
        "linear, input needs no grad",
        F.linear,
        _list(_randn(5, 11), _randn(7, 11), _randn(7)),
        [False, True, True],
    )
    check_op[_relu](results, "relu", torch.relu, _list(_randn(5, 37)), [True])
    check_op[_sigmoid](
        results, "sigmoid", torch.sigmoid, _list(_randn(5, 37)), [True]
    )
    check_op[_tanh](results, "tanh", torch.tanh, _list(_randn(5, 37)), [True])
    check_op[_add](
        results,
        "add, same shape",
        torch.add,
        _list(_randn(5, 37), _randn(5, 37)),
        [True, True],
    )
    check_op[_add](
        results,
        "add, row [37]",
        torch.add,
        _list(_randn(5, 37), _randn(37)),
        [True, True],
    )
    check_op[_add](
        results,
        "add, row [1, 37]",
        torch.add,
        _list(_randn(5, 37), _randn(1, 37)),
        [True, True],
    )
    check_op[_mul](
        results,
        "mul",
        torch.mul,
        _list(_randn(5, 37), _randn(5, 37)),
        [True, False],
    )
    check_op[_sum](results, "sum", torch.sum, _list(_randn(5, 37)), [True])
    check_op[_mean](results, "mean", torch.mean, _list(_randn(5, 37)), [True])
    check_op[_mse](
        results,
        "mse",
        F.mse_loss,
        _list(_randn(5, 37), _randn(5, 37)),
        [True, True],
    )
    check_op[_reshape](
        results,
        "reshape",
        ev("lambda x: x.reshape(6, 10)"),
        _list(_randn(5, 12)),
        [True],
    )


def check_mlp(mut results: TensorTestResults) raises:
    """linear, relu, linear and cross_entropy together, against torch."""
    print("\nTest: MLP on the tape vs torch.autograd")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")
    var x_np = _randn(9, 20)
    var w1_np = _randn(16, 20)
    var b1_np = _randn(16)
    var w2_np = _randn(10, 16)
    var b2_np = _randn(10)
    var labels_np = np.random.randint(0, 10, 9)
    var labels = List[Int]()
    for i in range(9):
        labels.append(Int(py=labels_np[i]))

    var tape = Tape[F32]()
    var x = tape.input(from_numpy[F32](x_np), name="x")
    var w1 = tape.leaf(from_numpy[F32](w1_np), name="fc1.W")
    var b1 = tape.leaf(from_numpy[F32](b1_np), name="fc1.b")
    var w2 = tape.leaf(from_numpy[F32](w2_np), name="fc2.W")
    var b2 = tape.leaf(from_numpy[F32](b2_np), name="fc2.b")
    var h = relu(tape, linear(tape, x, w1, b1))
    var loss = cross_entropy(tape, linear(tape, h, w2, b2), labels)
    tape.backward(loss)

    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var tw1 = param(w1_np)
    var tb1 = param(b1_np)
    var tw2 = param(w2_np)
    var tb2 = param(b2_np)
    var t_logits = F.linear(
        F.relu(F.linear(torch.from_numpy(x_np), tw1, tb1)), tw2, tb2
    )
    var t_loss = F.cross_entropy(t_logits, torch.from_numpy(labels_np))
    t_loss.backward()

    check_tensor(results, "MLP loss", tape[loss], t_loss)
    check_tensor(results, "MLP grad fc1.W", tape.grad(w1), tw1.grad)
    check_tensor(results, "MLP grad fc1.b", tape.grad(b1), tb1.grad)
    check_tensor(results, "MLP grad fc2.W", tape.grad(w2), tw2.grad)
    check_tensor(results, "MLP grad fc2.b", tape.grad(b2), tb2.grad)
    results.assert_close(Float64(tape.has_grad(x)), 0, "MLP: x has no grad")
    results.assert_close(Float64(len(tape.nodes)), 4, "MLP: four nodes")


def check_shape_errors(mut results: TensorTestResults) raises:
    """Operations raise on shapes that do not fit."""
    print("\nTest: autograd shape errors")
    var tape = Tape[F32]()
    var a = tape.leaf(from_numpy[F32](_randn(5, 37)))
    var b = tape.leaf(from_numpy[F32](_randn(5, 36)))
    var c = tape.leaf(from_numpy[F32](_randn(2, 37)))
    var count = 0
    try:
        _ = add(tape, a, b)
    except:
        count += 1
    try:
        _ = add(tape, a, c)
    except:
        count += 1
    try:
        _ = mul(tape, a, b)
    except:
        count += 1
    try:
        _ = mse(tape, a, b)
    except:
        count += 1
    try:
        _ = reshape(tape, a, [7, 7])
    except:
        count += 1
    try:
        _ = linear(tape, a, c, b)
    except:
        count += 1
    results.assert_close(Float64(count), 6, "six shape errors raised")


def autograd_ops_test() raises:
    var results = TensorTestResults()
    check_all_ops(results)
    check_mlp(results)
    check_shape_errors(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(
            String(results.failed) + " autograd operation checks failed"
        )
