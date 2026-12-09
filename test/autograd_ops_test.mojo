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
from ember import Tensor
from ember.interop import from_numpy
from ember.nn import Linear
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


def check_graph_output(mut results: TensorTestResults) raises:
    """summary(), dot() and json() of a small recorded network."""
    print("\nTest: summary, dot and json")
    var json = Python.import_module("json")
    var layer = Linear[F32](3, 4, name="fc")
    var tape = Tape[F32]()
    var x = tape.input(Tensor[F32](2, 3), name="x")
    var h = relu(tape, layer(tape, x))
    tape.set_name(h, "h")
    var loss = sum(tape, h)
    tape.set_name(loss, "loss")
    tape.backward(loss)

    var want = String(
        "#  op      inputs                 output     keeps\n",
        "0  linear  x, fc.weight, fc.bias  %3 [2, 4]  x, fc.weight\n",
        "1  relu    %3                     h [2, 4]   h\n",
        "2  sum     h                      loss []\n",
        "parameters 16 | kept 0.0 MB | grads 0.0 MB\n",
    )
    var got = tape.summary()
    if got != want:
        print(got)
    results.assert_close(Float64(got == want), 1, "summary text")
    results.assert_close(Float64(tape.parameter_count()), 16, "parameter count")
    # Kept: x (6) and h (8) floats. The weight is kept too, but it is the
    # layer's memory, not the tape's.
    results.assert_close(Float64(tape.kept_bytes()), 56, "kept bytes")
    # Gradients: weight 12, bias 4, %3 8, h 8, loss 1.
    results.assert_close(Float64(tape.grad_bytes()), 132, "grad bytes")

    var dot = tape.dot()
    var kept_param = String(
        'v1 [shape=box, style=filled, fillcolor="#fde2c8", penwidth=2,',
        ' label="fc.weight\\n[4, 3]"];',
    )
    results.assert_close(
        Float64(dot.find(kept_param) >= 0), 1, "dot: a kept parameter"
    )
    results.assert_close(
        Float64(dot.find("v0 -> n0;") >= 0 and dot.find("n2 -> v5;") >= 0),
        1,
        "dot: edges",
    )

    var graph = json.loads(tape.json())
    results.assert_close(Float64(len(graph["values"])), 6, "json: six values")
    results.assert_close(
        Float64(String(graph["values"][1]["kind"]) == "param"), 1, "json: kind"
    )
    results.assert_close(
        Float64(String(graph["nodes"][0]["keeps"]) == "[0, 1]"),
        1,
        "json: keeps",
    )
    results.assert_close(
        Float64(
            Bool(graph["values"][4]["kept"])
            and Bool(graph["values"][4]["has_grad"])
        ),
        1,
        "json: flags",
    )

    var dir = String(Python.import_module("tempfile").mkdtemp())
    tape.write_json(dir + "/tape.json")
    tape.write_dot(dir + "/tape.dot")
    var builtins = Python.import_module("builtins")
    var same = (
        String(builtins.open(dir + "/tape.json").read()) == tape.json()
        and String(builtins.open(dir + "/tape.dot").read()) == dot
    )
    results.assert_close(Float64(same), 1, "write_json and write_dot")


def check_param_lifetime(mut results: TensorTestResults) raises:
    """The tape keeps a layer's parameters alive after the layer is gone."""
    print("\nTest: tape keeps parameters alive")
    var tape = Tape[F32]()
    var w: Value
    var y: Value
    var x = tape.input(Tensor[F32]([2, 3], 1.0), name="x")
    var layer = Linear[F32](3, 4, name="fc")
    layer.weight.value.fill(0.5)
    var params = layer.parameters()
    y = layer(tape, x)
    w = Value(1)
    # `layer` is not used after this point, so Mojo destroys it here.
    # Fill the freed memory with other allocations before the backward pass.
    var others = List[Tensor[F32]]()
    for i in range(64):
        others.append(Tensor[F32]([4 + i % 3, 3], 9.0))
    var loss = sum(tape, y)
    tape.backward(loss)
    # Each output row is 0.5 * 3 + bias 0 = 1.5; 4 outputs per row, 2 rows.
    results.assert_close(
        Float64(tape[loss].data.unsafe_load(0)), 12, "loss after layer freed"
    )
    # d loss / d w[j, k] = sum over rows of x[r, k] = 2.
    results.assert_close(
        Float64(tape.grad(w).data.unsafe_load(5)), 2, "weight gradient"
    )
    results.assert_close(Float64(params[0].has_grad()), 1, "flag set")
    results.assert_close(
        Float64(params[0].grad_tensor().data.unsafe_load(0)), 2, "shared grad"
    )
    tape.reset()
    # The optimizer's references alone still keep the memory valid.
    results.assert_close(
        Float64(params[0].tensor().data.unsafe_load(0)), 0.5, "value kept"
    )
    _ = params^  # a view from `tensor()` does not keep `params` alive


def autograd_ops_test() raises:
    var results = TensorTestResults()
    check_graph_output(results)
    check_param_lifetime(results)
    check_all_ops(results)
    check_mlp(results)
    check_shape_errors(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(
            String(results.failed) + " autograd operation checks failed"
        )
