from std.memory import unsafe_memcpy
from std.python import Python, PythonObject

from ember import Tensor, relu, relu_backward
from ember.interop import from_numpy, numpy_view
from ember.nn import Linear, cross_entropy
from ember.optim import SGD, Adam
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
    var x = from_numpy[F32](x_np)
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
    var opt = SGD[F32](fc1.parameters(), lr=lr)
    opt.step(g1[1], g1[2])
    _check(
        results,
        "SGD step weight",
        fc1.weight,
        (w1 - w1.grad * 0.1).detach(),
    )
    _check(results, "SGD step bias", fc1.bias, (b1 - b1.grad * 0.1).detach())


def check_from_numpy(mut results: TensorTestResults) raises:
    """from_numpy converts dtype and handles non-contiguous input."""
    print("\nTest: from_numpy conversions")
    var np = Python.import_module("numpy")
    var a = np.arange(12, dtype=np.float64).reshape(3, 4)
    var t = from_numpy[F32](a.T)  # float64, Fortran order
    results.assert_shape_equal(t.layout.shape, [4, 3], "from_numpy shape")
    _check(results, "from_numpy values", t, a.T)


def check_elementwise(mut results: TensorTestResults) raises:
    """Arithmetic and relu against numpy; 37 elements leave a SIMD tail."""
    print("\nTest: elementwise operators")
    var np = Python.import_module("numpy")
    var a_np = np.random.standard_normal(Python.list(37)).astype(np.float32)
    var b_np = (np.random.random(Python.list(37)) + 0.5).astype(np.float32)
    var a = from_numpy[F32](a_np)
    var b = from_numpy[F32](b_np)
    _check(results, "a + b", a + b, a_np + b_np)
    _check(results, "a - b", a - b, a_np - b_np)
    _check(results, "a * b", a * b, a_np * b_np)
    _check(results, "a / b", a / b, a_np / b_np)
    _check(results, "b ** a", b**a, b_np**a_np)
    _check(results, "a * 3", a * 3.0, a_np * np.float32(3.0))
    _check(results, "a - 0.5", a - 0.5, a_np - np.float32(0.5))
    var y = relu(a)
    _check(results, "relu", y, np.maximum(a_np, 0))
    _check(
        results,
        "relu_backward",
        relu_backward(y, b),
        np.where(a_np > 0, b_np, np.float32(0)),
    )


def check_numpy_view(mut results: TensorTestResults) raises:
    """numpy_view shares memory, keeps strides, and checks the dtype."""
    print("\nTest: numpy_view")
    var np = Python.import_module("numpy")
    var a_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    var v = numpy_view[F32](a_np)
    results.assert_shape_equal(v.layout.shape, [3, 4], "view shape")
    v[1, 2] = 100.0  # writes through to the array
    results.assert_close(Float64(py=a_np[1][2]), 100, "view writes the array")
    # A transposed array is a strided view, not a copy.
    var t = numpy_view[F32](a_np.T)
    results.assert_shape_equal(t.layout.shape, [4, 3], "strided view shape")
    _check(results, "strided view T()", t.T(), a_np)
    var raised = False
    try:
        _ = numpy_view[F32](a_np.astype(np.float64))
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "wrong dtype raises")


def check_transpose(mut results: TensorTestResults) raises:
    """T() and N-D transpose against numpy, including a strided view."""
    print("\nTest: transpose")
    var np = Python.import_module("numpy")
    var a_np = np.random.standard_normal(Python.list(70, 45)).astype(np.float32)
    var a = from_numpy[F32](a_np)
    _check(results, "T() 70x45", a.T(), a_np.T)
    # Non-contiguous source: a 20x30 view into the 70x45 tensor.
    var view = a.slice(5, 7, 20, 30)
    _check(results, "T() of slice view", view.T(), a_np[5:25, 7:37].T)

    var b_np = np.random.standard_normal(Python.list(3, 4, 5, 6)).astype(
        np.float32
    )
    var b = from_numpy[F32](b_np)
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


def check_sgd_errors(mut results: TensorTestResults) raises:
    """SGD.step raises on a wrong number or shape of gradients."""
    print("\nTest: SGD.step rejects wrong gradients")
    var layer = Linear[F32](3, 2)
    var opt = SGD[F32](layer.parameters(), lr=0.1)
    var raised = False
    try:
        opt.step(Tensor[F32](3, 2), Tensor[F32](1, 2))
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "shape mismatch raises")
    raised = False
    try:
        opt.step(Tensor[F32](2, 3))
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "missing gradient raises")
    var no_bias = Linear[F32](3, 2, bias=False)
    results.assert_close(
        Float64(len(no_bias.parameters())), 1, "no bias, one parameter"
    )


def check_adam_against_torch(mut results: TensorTestResults) raises:
    """Five Adam steps on a Linear layer vs torch.optim.Adam."""
    print("\nTest: Adam vs torch.optim.Adam")
    var np = Python.import_module("numpy")
    var torch = Python.import_module("torch")

    # 37 inputs: not a multiple of the SIMD width, so the tail loop runs.
    var layer = Linear[F32](37, 5)
    layer.bias.rand()
    var param = Python.evaluate(
        "lambda a: __import__('torch').tensor(a, requires_grad=True)"
    )
    var w = param(_to_numpy(layer.weight))
    var b = param(_to_numpy(layer.bias))
    var t_opt = torch.optim.Adam(
        Python.list(w, b), lr=0.01, betas=Python.tuple(0.8, 0.99), eps=1e-6
    )
    var opt = Adam[F32](
        layer.parameters(), lr=0.01, beta1=0.8, beta2=0.99, eps=1e-6
    )

    for _ in range(5):
        var gw = np.random.standard_normal(Python.list(5, 37)).astype(
            np.float32
        )
        var gb = np.random.standard_normal(Python.list(1, 5)).astype(
            np.float32
        )
        w.grad = torch.from_numpy(gw)
        b.grad = torch.from_numpy(gb)
        t_opt.step()
        opt.step(from_numpy[F32](gw), from_numpy[F32](gb))

    results.assert_close(Float64(opt.steps), 5, "Adam step count")
    _check(results, "Adam weight after 5 steps", layer.weight, w)
    _check(results, "Adam bias after 5 steps", layer.bias, b)

    var raised = False
    try:
        opt.step(from_numpy[F32](np.zeros(Python.list(5, 37), np.float32)))
    except:
        raised = True
    results.assert_close(Float64(raised), 1, "Adam missing gradient raises")


def nn_test() raises:
    var results = TensorTestResults()
    check_mlp_against_autograd(results)
    check_from_numpy(results)
    check_elementwise(results)
    check_numpy_view(results)
    check_transpose(results)
    check_backward_params(results)
    check_cross_entropy_errors(results)
    check_sgd_errors(results)
    check_adam_against_torch(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " nn checks failed")
