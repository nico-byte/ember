import std.math as math

from ember import Device, Tensor, gpu_count
from ember.autograd import Tape
from ember.autograd import map as tape_map
from ember.autograd import sum as tape_sum
from ember.kernels.cpu import activation
from ember.ops import map, map_
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32
comptime F64 = DType.float64


def _gelu[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    """GELU in its tanh form: eight operations as a chain of tensors."""
    return (
        0.5
        * x
        * (1 + activation.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))
    )


def _gelu_grad[d: DType, w: Int](x: SIMD[d, w]) -> SIMD[d, w]:
    var t = activation.tanh(0.7978845608 * (x + 0.044715 * x * x * x))
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * 0.7978845608 * (
        1 + 0.134145 * x * x
    )


def _hypot2[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a * a + b * b


def _blend[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    """a where c is positive, b elsewhere, plus the product."""
    return c.gt(0).select(a, b) + a * b * c


def _update[
    d: DType, w: Int
](
    p: SIMD[d, w],
    m: SIMD[d, w],
    v: SIMD[d, w],
    g: SIMD[d, w],
    lr: SIMD[d, w],
    decay: SIMD[d, w],
) -> SIMD[d, w]:
    """Six values: four tensors and two scalars."""
    return p - lr * (m / (v * v + 1) + decay * g)


def _weighted[
    d: DType, w: Int
](
    a: SIMD[d, w],
    b: SIMD[d, w],
    c: SIMD[d, w],
    k: SIMD[d, w],
    e: SIMD[d, w],
    g: SIMD[d, w],
    h: SIMD[d, w],
    i: SIMD[d, w],
) -> SIMD[d, w]:
    """Eight values, each with its own weight, so that two values in each
    other's place change the result."""
    return a + 2 * b + 4 * c + 8 * k + 16 * e + 32 * g + 64 * h + 128 * i


def _scaled[d: DType, w: Int](x: SIMD[d, w], s: SIMD[d, w]) -> SIMD[d, w]:
    return x * s


def _mix[
    d: DType, w: Int
](a: SIMD[d, w], t: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    """A scalar between tensors: a + t * (b - a) + c."""
    return a + t * (b - a) + c


def _affine[
    d: DType, w: Int
](
    x: SIMD[d, w],
    mean: SIMD[d, w],
    scale: SIMD[d, w],
    gamma: SIMD[d, w],
    beta: SIMD[d, w],
) -> SIMD[d, w]:
    return (x - mean) * scale * gamma + beta


def _product[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return a * b * b


def _product_da[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return b * b


def _product_db[d: DType, w: Int](a: SIMD[d, w], b: SIMD[d, w]) -> SIMD[d, w]:
    return 2 * a * b


def _fma[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return a * b + c * c


def _fma_da[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return b


def _fma_db[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return a


def _fma_dc[
    d: DType, w: Int
](a: SIMD[d, w], b: SIMD[d, w], c: SIMD[d, w]) -> SIMD[d, w]:
    return 2 * c


def _gelu_ref(x: Float64) -> Float64:
    return 0.5 * x * (1 + math.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


def _signed[dtype: DType](n: Int) -> Tensor[dtype]:
    """Values between -4 and 4."""
    var t = Tensor[dtype]([n])
    t.rand()
    return (t - 0.5) * 8


def _worst[dtype: DType](a: Tensor[dtype], b: Tensor[dtype]) raises -> Float64:
    """The largest |a - b| / max(1, |a|) over the elements, on the CPU; 1e300
    for a NaN or for different shapes."""
    if a.layout.shape != b.layout.shape:
        return 1e300
    var x = a.cpu()
    var y = b.cpu()
    var worst = 0.0
    for i in range(x.size):
        var u = Float64(x.load(i))
        var d = abs(u - Float64(y.load(i))) / max(1.0, abs(u))
        if not (d <= 1e300):
            return 1e300
        worst = max(worst, d)
    return worst


def _check_device[
    dtype: DType
](
    mut results: TensorTestResults,
    device: Device,
    name: String,
    atol: Float64,
) raises:
    """`map` and `map_` with one, two and three inputs on `device`, against
    each element calculated alone."""
    # Sizes around the SIMD width and the 4 elements of a GPU thread, and
    # more than one block.
    for n in [1, 3, 4, 7, 17, 1001, 70001]:
        var tag = String(" ", name, " n=", n)
        var a = _signed[dtype](n)
        var b = _signed[dtype](n)
        var c = _signed[dtype](n)
        var gelu = Tensor[dtype]([n])
        var hypot2 = Tensor[dtype]([n])
        var blend = Tensor[dtype]([n])
        for i in range(n):
            var x = a.load(i)
            var y = b.load(i)
            var z = c.load(i)
            gelu.store(i, Scalar[dtype](_gelu_ref(Float64(x))))
            hypot2.store(i, x * x + y * y)
            blend.store(i, (x if z > 0 else y) + x * y * z)
        var da = a.to(device)
        var db = b.to(device)
        var dc = c.to(device)
        var one = map[_gelu[dtype, ...]](da)
        var two = map[_hypot2[dtype, ...]](da, db)
        var three = map[_blend[dtype, ...]](da, db, dc)
        results.assert_close(_worst(gelu, one), 0, "one input" + tag, atol=atol)
        results.assert_close(
            _worst(hypot2, two), 0, "two inputs" + tag, atol=atol
        )
        results.assert_close(
            _worst(blend, three), 0, "three inputs" + tag, atol=atol
        )
        results.assert_close(
            Float64(Int(three.device() == device)), 1, "device" + tag
        )
        # In place: the same elements as the new tensor, bit for bit.
        var x1 = da.copy()
        map_[_gelu[dtype, ...]](x1)
        results.assert_close(_worst(one, x1), 0, "one, in place" + tag, atol=0)
        var x2 = da.copy()
        map_[_hypot2[dtype, ...]](x2, db)
        results.assert_close(_worst(two, x2), 0, "two, in place" + tag, atol=0)
        var x3 = da.copy()
        map_[_blend[dtype, ...]](x3, db, dc)
        results.assert_close(
            _worst(three, x3), 0, "three, in place" + tag, atol=0
        )
        # Scalars that are only known at run time, as the element type and
        # as Float64, after and between the tensors.
        var lr = Scalar[dtype](0.25) * Scalar[dtype](n % 3 + 1)
        var decay = 0.125 * Float64(n % 5)
        var update = Tensor[dtype]([n])
        var scaled = Tensor[dtype]([n])
        var mix = Tensor[dtype]([n])
        var affine = Tensor[dtype]([n])
        for i in range(n):
            var x = a.load(i)
            var y = b.load(i)
            var z = c.load(i)
            update.store(
                i, x - lr * (y / (z * z + 1) + Scalar[dtype](decay) * x)
            )
            scaled.store(i, x * lr)
            mix.store(i, x + lr * (y - x) + z)
            affine.store(i, (x - lr) * Scalar[dtype](decay) * y + z)
        results.assert_close(
            _worst(update, map[_update[dtype, ...]](da, db, dc, da, lr, decay)),
            0,
            "six values, two scalars" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(scaled, map[_scaled[dtype, ...]](da, lr)),
            0,
            "a tensor and a scalar" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(mix, map[_mix[dtype, ...]](da, lr, db, dc)),
            0,
            "a scalar between tensors" + tag,
            atol=atol,
        )
        results.assert_close(
            _worst(affine, map[_affine[dtype, ...]](da, lr, decay, db, dc)),
            0,
            "five values" + tag,
            atol=atol,
        )
        var weighted = Tensor[dtype]([n])
        for i in range(n):
            var x = a.load(i)
            var y = b.load(i)
            var z = c.load(i)
            weighted.store(
                i,
                x
                + 2 * y
                + 4 * z
                + 8 * lr
                + 16 * x
                + 32 * Scalar[dtype](decay)
                + 64 * y
                + 128 * z,
            )
        results.assert_close(
            _worst(
                weighted,
                map[_weighted[dtype, ...]](da, db, dc, lr, da, decay, db, dc),
            ),
            0,
            "eight values" + tag,
            atol=64 * atol,
        )
        var x8 = db.copy()
        map_[_weighted[dtype, ...]](x8, db, dc, lr, da, decay, db, dc)
        results.assert_close(
            _worst(
                map[_weighted[dtype, ...]](db, db, dc, lr, da, decay, db, dc),
                x8,
            ),
            0,
            "eight, in place" + tag,
            atol=0,
        )
        var x6 = da.copy()
        map_[_update[dtype, ...]](x6, db, dc, da, lr, decay)
        results.assert_close(
            _worst(update, x6), 0, "six, in place" + tag, atol=atol
        )
    # The shape of the inputs is kept.
    var m = Tensor[dtype]([3, 5, 7])
    m.rand()
    var dm = m.to(device)
    results.assert_close(
        Float64(
            Int(map[_hypot2[dtype, ...]](dm, dm).layout.shape == [3, 5, 7])
        ),
        1,
        String("shape kept ", name),
    )
    # A row of a slice starts one element in: on a GPU, not 16-byte aligned.
    var wide = Tensor[dtype]([3, 33])
    wide.rand()
    var row = wide.slice(1, 1, 1, 32)
    var expected = Tensor[dtype]([1, 32])
    for j in range(32):
        expected[0, j] = Scalar[dtype](_gelu_ref(Float64(row[0, j])))
    results.assert_close(
        _worst(
            expected, map[_gelu[dtype, ...]](wide.to(device).slice(1, 1, 1, 32))
        ),
        0,
        String("misaligned view ", name),
        atol=atol,
    )


def check_map(mut results: TensorTestResults) raises:
    print("\nTest: map on the CPU")
    _check_device[F32](results, Device.cpu(), "float32", 2e-6)
    _check_device[F64](results, Device.cpu(), "float64", 1e-14)
    if gpu_count() == 0:
        print("\nSkipped: map on the GPU (no GPU)")
        return
    print("\nTest: map on the GPU")
    _check_device[F32](results, Device.gpu(), "float32 on the GPU", 2e-6)
    _check_device[F64](results, Device.gpu(), "float64 on the GPU", 1e-14)


def _raises_one(x: Tensor[F32]) -> Bool:
    try:
        _ = map[_gelu[F32, ...]](x)
    except:
        return True
    return False


def _raises_two(a: Tensor[F32], b: Tensor[F32]) -> Bool:
    try:
        _ = map[_hypot2[F32, ...]](a, b)
    except:
        return True
    return False


def _raises_three(a: Tensor[F32], b: Tensor[F32], c: Tensor[F32]) -> Bool:
    try:
        _ = map[_blend[F32, ...]](a, b, c)
    except:
        return True
    return False


def check_map_errors(mut results: TensorTestResults) raises:
    print("\nTest: map refuses what it cannot run")
    var a = Tensor[F32]([4, 6])
    var b = Tensor[F32]([6, 4])
    var c = Tensor[F32]([4, 6])
    a.rand()
    b.rand()
    c.rand()
    results.assert_close(
        Float64(Int(_raises_two(a, b))), 1, "two inputs, shapes differ"
    )
    results.assert_close(
        Float64(Int(_raises_three(a, c, b))), 1, "three inputs, shapes differ"
    )
    # Columns 1 to 4 of every row: the rows have gaps between them.
    var gaps = a.slice(0, 1, 4, 4)
    results.assert_close(
        Float64(Int(_raises_one(gaps))), 1, "a view that is not contiguous"
    )
    results.assert_close(
        Float64(Int(_raises_two(a.slice(0, 0, 4, 4), gaps))),
        1,
        "a second input that is not contiguous",
    )
    var raised = False
    var d = a.copy()
    try:
        map_[_hypot2[F32, ...]](d, b)
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "in place, shapes differ")
    results.assert_close(
        Float64(Int(not _raises_three(a, c, a))), 1, "equal shapes run"
    )
    if gpu_count() > 0:
        results.assert_close(
            Float64(Int(_raises_two(a, c.gpu()))), 1, "two devices"
        )
        results.assert_close(
            Float64(Int(_raises_three(a.gpu(), c.gpu(), a))),
            1,
            "three, two devices",
        )


def _gradient(device: Device, x: Tensor[F32]) raises -> Tensor[F32]:
    """The gradient of sum(gelu(x)) from the tape, on `device`."""
    var tape = Tape[F32]()
    var v = tape.leaf(x.to(device), name="x")
    var y = tape_map[_gelu[F32, ...], _gelu_grad[F32, ...]](
        tape, v, name="gelu"
    )
    var loss = tape_sum(tape, y)
    tape.backward(loss)
    return tape.grad(v).cpu()


def check_map_on_tape(mut results: TensorTestResults) raises:
    print("\nTest: map on the tape")
    var n = 1003
    var x = _signed[F32](n)
    # The derivative by central differences in float64.
    var want = Tensor[F32]([n])
    for i in range(n):
        var u = Float64(x.load(i))
        want.store(
            i, Float32((_gelu_ref(u + 1e-6) - _gelu_ref(u - 1e-6)) / 2e-6)
        )
    results.assert_close(
        _worst(want, _gradient(Device.cpu(), x)), 0, "gradient", atol=1e-5
    )
    if gpu_count() > 0:
        results.assert_close(
            _worst(want, _gradient(Device.gpu(), x)),
            0,
            "gradient on the GPU",
            atol=1e-5,
        )


def _gradients(
    device: Device, a: Tensor[F32], b: Tensor[F32], c: Tensor[F32]
) raises -> List[Tensor[F32]]:
    """The gradients of sum(a * b * b) and of sum(a * b + c * c) on the
    tape, with `b` of the first and `a` of the second as inputs that need
    none."""
    var out = List[Tensor[F32]]()
    var tape = Tape[F32]()
    var va = tape.leaf(a.to(device), name="a")
    var vb = tape.leaf(b.to(device), name="b")
    var vc = tape.leaf(c.to(device), name="c")
    var y = tape_map[
        _product[F32, ...], _product_da[F32, ...], _product_db[F32, ...]
    ](tape, va, vb)
    tape.backward(tape_sum(tape, y))
    out.append(tape.grad(va).cpu())
    out.append(tape.grad(vb).cpu())
    var tape3 = Tape[F32]()
    var wa = tape3.input(a.to(device))
    var wb = tape3.leaf(b.to(device), name="b")
    var wc = tape3.leaf(c.to(device), name="c")
    var z = tape_map[
        _fma[F32, ...], _fma_da[F32, ...], _fma_db[F32, ...], _fma_dc[F32, ...]
    ](tape3, wa, wb, wc, name="fma")
    tape3.backward(tape_sum(tape3, z))
    out.append(tape3.grad(wb).cpu())
    out.append(tape3.grad(wc).cpu())
    return out^


def check_map_inputs_on_tape(mut results: TensorTestResults) raises:
    print("\nTest: map of two and three inputs on the tape")
    var n = 1003
    var a = _signed[F32](n)
    var b = _signed[F32](n)
    var c = _signed[F32](n)
    var da = Tensor[F32]([n])
    var db = Tensor[F32]([n])
    var eb = Tensor[F32]([n])
    var ec = Tensor[F32]([n])
    for i in range(n):
        da.store(i, b.load(i) * b.load(i))
        db.store(i, 2 * a.load(i) * b.load(i))
        eb.store(i, a.load(i))
        ec.store(i, 2 * c.load(i))
    var devices: List[Device] = [Device.cpu()]
    if gpu_count() > 0:
        devices.append(Device.gpu())
    for device in devices:
        var g = _gradients(device, a, b, c)
        var tag = String(" on ", device)
        results.assert_close(
            _worst(da, g[0]), 0, "two inputs, first" + tag, atol=1e-6
        )
        results.assert_close(
            _worst(db, g[1]), 0, "two inputs, second" + tag, atol=1e-6
        )
        results.assert_close(
            _worst(eb, g[2]), 0, "three inputs, second" + tag, atol=1e-6
        )
        results.assert_close(
            _worst(ec, g[3]), 0, "three inputs, third" + tag, atol=1e-6
        )


def map_test() raises:
    var results = TensorTestResults()
    check_map(results)
    check_map_errors(results)
    check_map_on_tape(results)
    check_map_inputs_on_tape(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " map checks failed")
