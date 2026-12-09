from std.memory import unsafe_memcpy
from std.python import Python, PythonObject

from ember import Tensor, relu, relu_backward
from ember.nn import Linear, cross_entropy
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _to_numpy(t: Tensor[F32]) raises -> PythonObject:
    var np = Python.import_module("numpy")
    var shape = Python.list()
    for dim in t.layout.shape:
        shape.append(dim)
    var out = np.zeros(shape, dtype=np.float32)
    unsafe_memcpy(
        dest=out.ctypes.data.unsafe_get_as_pointer[F32](),
        src=t.data,
        count=t.size,
    )
    return out


def _check(
    mut results: TensorTestResults,
    name: String,
    got: Tensor[F32],
    want: PythonObject,
) raises:
    """Compare a tensor with a torch tensor (or numpy array) element-wise."""
    var to_np = Python.evaluate(
        "lambda t: t.detach().numpy() if hasattr(t, 'detach')"
        " else __import__('numpy').asarray(t)"
    )
    var want_np = to_np(want)
    var flat = want_np.flatten()
    var bad = 0
    for i in range(got.size):
        var w = Float64(py=flat[i])
        var g = Float64(got.data.unsafe_load(i))
        if abs(g - w) > 1e-5 + 1e-4 * abs(w):
            bad += 1
            if bad <= 3:
                results.assert_close(g, w, name + " [" + String(i) + "]")
    if bad == 0:
        results.assert_close(0, 0, name)
        print("✓", name)


def check_mlp_against_autograd(mut results: TensorTestResults) raises:
    """Forward, loss and backward of Linear-ReLU-Linear vs torch autograd."""
    print("\nTest: 2-layer MLP + cross entropy vs torch autograd")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")
    var F = Python.import_module("torch.nn.functional")

    comptime BATCH = 33
    var x_np = np.random.standard_normal(Python.list(BATCH, 20)).astype(
        np.float32
    )
    var labels_np = np.random.randint(0, 10, BATCH)
    var labels = List[Int]()
    for i in range(BATCH):
        labels.append(Int(py=labels_np[i]))

    var fc1 = Linear[F32](20, 16)
    var fc2 = Linear[F32](16, 10)
    fc1.bias.rand()  # non-zero biases so the bias path is exercised
    fc2.bias.rand()

    # Ember forward / backward.
    var x = Tensor[F32].from_numpy(x_np)
    var h = relu(fc1.forward(x))
    var logits = fc2.forward(h)
    var loss_grad = cross_entropy(logits, labels)
    var g2 = fc2.backward(h, loss_grad[1])
    var g1 = fc1.backward(x, relu_backward(h, g2[0]))

    # Same network in torch.
    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var tx = param(x_np)
    var w1 = param(_to_numpy(fc1.weight))
    var b1 = param(_to_numpy(fc1.bias).reshape(-1))
    var w2 = param(_to_numpy(fc2.weight))
    var b2 = param(_to_numpy(fc2.bias).reshape(-1))
    var t_logits = F.linear(F.relu(F.linear(tx, w1, b1)), w2, b2)
    var t_loss = F.cross_entropy(t_logits, torch.from_numpy(labels_np))
    t_loss.backward()

    _check(results, "logits", logits, t_logits)
    results.assert_close(
        loss_grad[0], Float64(py=t_loss.item()), "loss", rtol=1e-5
    )
    _check(results, "grad fc2.weight", g2[1], w2.grad)
    _check(results, "grad fc2.bias", g2[2], b2.grad)
    _check(results, "grad fc1.weight", g1[1], w1.grad)
    _check(results, "grad fc1.bias", g1[2], b1.grad)
    _check(results, "grad input", g1[0], tx.grad)

    # One SGD step: w <- w - lr * grad.
    var lr: Float32 = 0.1
    fc1.sgd_step(g1[1], g1[2], lr)
    _check(
        results,
        "sgd_step weight",
        fc1.weight,
        (w1 - w1.grad * 0.1).detach(),
    )
    _check(results, "sgd_step bias", fc1.bias, (b1 - b1.grad * 0.1).detach())


def check_from_numpy(mut results: TensorTestResults) raises:
    """from_numpy converts dtype and handles non-contiguous input."""
    print("\nTest: from_numpy conversions")
    var np = Python.import_module("numpy")
    var a = np.arange(12, dtype=np.float64).reshape(3, 4)
    var t = Tensor[F32].from_numpy(a.T)  # float64, Fortran order
    results.assert_shape_equal(t.layout.shape, [4, 3], "from_numpy shape")
    _check(results, "from_numpy values", t, a.T)


def check_transpose(mut results: TensorTestResults) raises:
    """T() and N-D transpose against numpy, including a strided view."""
    print("\nTest: transpose")
    var np = Python.import_module("numpy")
    var a_np = np.random.standard_normal(Python.list(70, 45)).astype(np.float32)
    var a = Tensor[F32].from_numpy(a_np)
    _check(results, "T() 70x45", a.T(), a_np.T)
    # Non-contiguous source: a 20x30 view into the 70x45 tensor.
    var view = a.slice(5, 7, 20, 30)
    _check(results, "T() of slice view", view.T(), a_np[5:25, 7:37].T)

    var b_np = np.random.standard_normal(Python.list(3, 4, 5, 6)).astype(
        np.float32
    )
    var b = Tensor[F32].from_numpy(b_np)
    _check(
        results, "transpose(1, 3) 4D", b.transpose(1, 3), b_np.swapaxes(1, 3)
    )
    _check(
        results, "transpose(0, 2) 4D", b.transpose(0, 2), b_np.swapaxes(0, 2)
    )


def check_backward_params(mut results: TensorTestResults) raises:
    """backward_params matches the weight/bias parts of backward."""
    print("\nTest: Linear.backward_params")
    var layer = Linear[F32](12, 7)
    var x = Tensor[F32](5, 12)
    var g = Tensor[F32](5, 7)
    x.rand()
    g.rand()
    var full = layer.backward(x, g)
    var params = layer.backward_params(x, g)
    results.assert_close(Float64(params[0] == full[1]), 1, "weight grad")
    results.assert_close(Float64(params[1] == full[2]), 1, "bias grad")


def check_cross_entropy_errors(mut results: TensorTestResults) raises:
    print("\nTest: cross_entropy rejects bad labels")
    var logits = Tensor[F32](2, 3)
    var raised = False
    try:
        _ = cross_entropy(logits, [0, 3])
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "label out of range raises")


def nn_test() raises:
    var results = TensorTestResults()
    check_mlp_against_autograd(results)
    check_from_numpy(results)
    check_transpose(results)
    check_backward_params(results)
    check_cross_entropy_errors(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " nn checks failed")
