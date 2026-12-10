"""Python bindings for Ember.

Matrix products: the Python package `ember` checks shapes, dtypes and memory
order, makes the output array, and calls `gemm` for each 2D product. `gemm`
wraps the memory of the NumPy arrays in tensors without a copy
(`ember.interop.numpy_view`) and runs the Ember kernel.

Training: the types `Tape`, `Parameter`, `SGD` and `Adam` hold the Mojo
objects. The Python classes in `ember` (`Value`, the layers, the optimizers)
call their methods. Values on a tape are passed as integer ids. Everything
here is float32.
"""

from std.memory import unsafe_memcpy
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from ember import Tensor, matmul_into, matmul_nt_into
import ember.autograd as ag
from ember.autograd import Tape, Value
from ember.interop import from_numpy, numpy_view
from ember.nn import Conv2d, Linear, Parameter, ParamRef
from ember.nn import seed as seed_layers
from ember.ops import (
    conv2d as conv2d_eager,
    max_pool2d as max_pool2d_eager,
    relu as relu_eager,
    sigmoid as sigmoid_eager,
    tanh as tanh_eager,
)
from ember.optim import Adam, SGD

comptime F32 = DType.float32


@export
def PyInit__ext() abi("C") -> PythonObject:
    """Create the `_ext` Python module.

    Returns:
        The module object.
    """
    try:
        var m = PythonModuleBuilder("_ext")
        m.def_function[gemm](
            "gemm",
            docstring=(
                "gemm(result, a, b, transpose_b): write a @ b (or a @ b.T) into"
                " result. All three must be C-contiguous 2D arrays of one"
                " dtype, float32 or float64."
            ),
        )
        # Eager functions on float32 arrays.
        m.def_function[relu]("relu")
        m.def_function[sigmoid]("sigmoid")
        m.def_function[tanh]("tanh")
        m.def_function[conv2d]("conv2d")
        m.def_function[max_pool2d]("max_pool2d")
        m.def_function[seed]("seed")
        # Constructors of the training types.
        m.def_function[parameter]("parameter")
        m.def_function[linear_parameters]("linear_parameters")
        m.def_function[conv2d_parameters]("conv2d_parameters")
        m.def_function[sgd]("sgd")
        m.def_function[adam]("adam")

        _ = (
            m.add_type[PyParameter]("Parameter")
            .def_method[PyParameter.numpy]("numpy")
            .def_method[PyParameter.grad]("grad")
            .def_method[PyParameter.has_grad]("has_grad")
            .def_method[PyParameter.shape]("shape")
            .def_method[PyParameter.assign]("assign")
        )
        _ = (
            m.add_type[PyTape]("Tape")
            .def_init_defaultable[PyTape]()
            .def_method[PyTape.input]("input")
            .def_method[PyTape.leaf]("leaf")
            .def_method[PyTape.param]("param")
            .def_method[PyTape.op1]("op1")
            .def_method[PyTape.op2]("op2")
            .def_method[PyTape.linear]("linear")
            .def_method[PyTape.conv2d]("conv2d")
            .def_method[PyTape.max_pool2d]("max_pool2d")
            .def_method[PyTape.reshape]("reshape")
            .def_method[PyTape.cross_entropy]("cross_entropy")
            .def_method[PyTape.backward]("backward")
            .def_method[PyTape.reset]("reset")
            .def_method[PyTape.value]("value")
            .def_method[PyTape.grad]("grad")
            .def_method[PyTape.has_grad]("has_grad")
            .def_method[PyTape.shape]("shape")
            .def_method[PyTape.item]("item")
            .def_method[PyTape.retain]("retain")
            .def_method[PyTape.summary]("summary")
            .def_method[PyTape.memory]("memory")
            .def_method[PyTape.size]("size")
        )
        _ = (
            m.add_type[PySGD]("SGD")
            .def_method[PySGD.step]("step")
            .def_method[PySGD.zero_grad]("zero_grad")
        )
        _ = (
            m.add_type[PyAdam]("Adam")
            .def_method[PyAdam.step]("step")
            .def_method[PyAdam.zero_grad]("zero_grad")
        )
        return m.finalize()
    except e:
        abort(String("ember: cannot create the _ext module: ", e))


# --------------------------------------------------------------------------- #
# Matrix products
# --------------------------------------------------------------------------- #


def _gemm[
    dtype: DType
](
    result: PythonObject, a: PythonObject, b: PythonObject, transpose_b: Bool
) raises:
    # Views without copies; the Python side made the arrays C-contiguous.
    var c = numpy_view[dtype](result)
    if transpose_b:
        matmul_nt_into(c, numpy_view[dtype](a), numpy_view[dtype](b))
    else:
        matmul_into(c, numpy_view[dtype](a), numpy_view[dtype](b))


def gemm(
    result: PythonObject,
    a: PythonObject,
    b: PythonObject,
    transpose_b: PythonObject,
) raises -> PythonObject:
    """Write `a @ b`, or `a @ b.T`, into `result`.

    Args:
        result: The output array, C-contiguous, shape [m, n].
        a: The left operand, C-contiguous, shape [m, k].
        b: The right operand, C-contiguous, shape [k, n] or [n, k].
        transpose_b: If true, calculate `a @ b.T`.

    Returns:
        None.

    Raises:
        An error if the dtype is not float32 or float64, or the shapes do not
        fit.
    """
    var dtype = String(result.dtype)
    var nt = Int(py=transpose_b) != 0
    if dtype == "float32":
        _gemm[DType.float32](result, a, b, nt)
    elif dtype == "float64":
        _gemm[DType.float64](result, a, b, nt)
    else:
        raise Error("ember: unsupported dtype " + dtype)
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _to_numpy(t: Tensor[F32]) raises -> PythonObject:
    """A new float32 array with a copy of `t`."""
    var np = Python.import_module("numpy")
    var shape = Python.list()
    for d in t.layout.shape:
        shape.append(d)
    var out = np.empty(shape, dtype=np.float32)
    if t.size == 0:
        return out
    var dst = numpy_view[F32](out)
    if t.is_contiguous():
        unsafe_memcpy(dest=dst.unsafe_ptr(), src=t.unsafe_ptr(), count=t.size)
    else:
        var c = t.reshape(t.layout.shape.copy())
        unsafe_memcpy(dest=dst.unsafe_ptr(), src=c.unsafe_ptr(), count=c.size)
    return out


def _array(x: PythonObject) raises -> Tensor[F32]:
    """A view of a float32 C-contiguous array; the Python side converts."""
    return numpy_view[F32](x)


def _ints(shape: PythonObject) raises -> List[Int]:
    var out = List[Int]()
    for d in shape:
        out.append(Int(py=d))
    return out^


def _shape(shape: List[Int]) raises -> PythonObject:
    var out = Python.list()
    for d in shape:
        out.append(d)
    return out  # a list; the Python side makes it a tuple


def _param_list(params: PythonObject) raises -> List[ParamRef[F32]]:
    var out = List[ParamRef[F32]]()
    for p in params:
        out.append(p.downcast_value_ptr[PyParameter]()[].param.copy())
    return out^


# --------------------------------------------------------------------------- #
# Eager functions
# --------------------------------------------------------------------------- #


def relu(x: PythonObject) raises -> PythonObject:
    """`max(0, x)` of a float32 C-contiguous array, as a new array."""
    return _to_numpy(relu_eager(_array(x)))


def sigmoid(x: PythonObject) raises -> PythonObject:
    """The sigmoid of a float32 C-contiguous array, as a new array."""
    return _to_numpy(sigmoid_eager(_array(x)))


def tanh(x: PythonObject) raises -> PythonObject:
    """The tanh of a float32 C-contiguous array, as a new array."""
    return _to_numpy(tanh_eager(_array(x)))


def conv2d(
    x: PythonObject,
    weight: PythonObject,
    bias: PythonObject,
    stride: PythonObject,
    padding: PythonObject,
) raises -> PythonObject:
    """A 2D convolution of float32 NCHW images; `bias` may be None."""
    var w = _array(weight)
    var s = Int(py=stride)
    var p = Int(py=padding)
    if bias is None:
        return _to_numpy(conv2d_eager(_array(x), w, stride=s, padding=p))
    return _to_numpy(
        conv2d_eager(_array(x), w, _array(bias), stride=s, padding=p)
    )


def max_pool2d(
    x: PythonObject, kernel: PythonObject, stride: PythonObject
) raises -> PythonObject:
    """Max pooling of float32 NCHW images over square windows."""
    return _to_numpy(
        max_pool2d_eager(_array(x), Int(py=kernel), Int(py=stride))
    )


def seed(value: PythonObject) raises -> PythonObject:
    """Seed the random numbers that initialize new layers."""
    seed_layers(Int(py=value))
    return PythonObject(None)


# --------------------------------------------------------------------------- #
# Parameters
# --------------------------------------------------------------------------- #


struct PyParameter(Movable, Writable):
    """A trainable tensor and its gradient, shared with the layer and the
    optimizer."""

    var param: ParamRef[F32]

    def __init__(out self, var param: ParamRef[F32]):
        self.param = param^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Parameter(", self.param.tensor().layout, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("Parameter(", self.param.tensor().layout, ")")

    @staticmethod
    def numpy(py_self: PythonObject) raises -> PythonObject:
        return _to_numpy(py_self.downcast_value_ptr[Self]()[].param.tensor())

    @staticmethod
    def grad(py_self: PythonObject) raises -> PythonObject:
        ref p = py_self.downcast_value_ptr[Self]()[].param
        if not p.has_grad():
            return PythonObject(None)
        return _to_numpy(p.grad_tensor())

    @staticmethod
    def has_grad(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(
            py_self.downcast_value_ptr[Self]()[].param.has_grad()
        )

    @staticmethod
    def shape(py_self: PythonObject) raises -> PythonObject:
        return _shape(
            py_self.downcast_value_ptr[Self]()[].param.tensor().layout.shape
        )

    @staticmethod
    def assign(
        py_self: PythonObject, array: PythonObject
    ) raises -> PythonObject:
        var t = py_self.downcast_value_ptr[Self]()[].param.tensor()
        var src = _array(array)
        if src.layout.shape != t.layout.shape:
            raise Error(
                "Parameter.assign: shape ",
                src.layout,
                " does not match ",
                t.layout,
            )
        unsafe_memcpy(dest=t.unsafe_ptr(), src=src.unsafe_ptr(), count=t.size)
        return PythonObject(None)


def _py_param(var param: ParamRef[F32]) raises -> PythonObject:
    return PythonObject(alloc=PyParameter(param^))


def parameter(array: PythonObject) raises -> PythonObject:
    """A new parameter with a copy of a float32 array."""
    var p = Parameter[F32](from_numpy[F32](array))
    return _py_param(ParamRef(p))


def linear_parameters(
    in_features: PythonObject, out_features: PythonObject, bias: PythonObject
) raises -> PythonObject:
    """The weight and bias of a new `Linear` layer, initialized as in Ember:
    Xavier-uniform weights, a zero bias [1, out]. The bias is None if not
    requested."""
    var layer = Linear[F32](
        Int(py=in_features), Int(py=out_features), Bool(py=bias)
    )
    var out = Python.list()
    out.append(_py_param(ParamRef(layer.weight)))
    if layer.has_bias:
        out.append(_py_param(ParamRef(layer.bias)))
    else:
        out.append(PythonObject(None))
    return out


def conv2d_parameters(
    in_channels: PythonObject,
    out_channels: PythonObject,
    kernel: PythonObject,
    bias: PythonObject,
) raises -> PythonObject:
    """The weight and bias of a new `Conv2d` layer, initialized as in Ember:
    He-uniform weights, a zero bias. The bias is None if not requested."""
    var layer = Conv2d[F32](
        Int(py=in_channels),
        Int(py=out_channels),
        Int(py=kernel),
        bias=Bool(py=bias),
    )
    var out = Python.list()
    out.append(_py_param(ParamRef(layer.weight)))
    if layer.has_bias:
        out.append(_py_param(ParamRef(layer.bias)))
    else:
        out.append(PythonObject(None))
    return out


# --------------------------------------------------------------------------- #
# The tape
# --------------------------------------------------------------------------- #


def _v(id: PythonObject) raises -> Value:
    return Value(Int(py=id))


def _id(v: Value) -> PythonObject:
    return PythonObject(v.id)


struct PyTape(Defaultable, Movable, Writable):
    """A float32 tape. Methods take and return value ids."""

    var tape: Tape[F32]

    def __init__(out self):
        self.tape = Tape[F32]()

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Tape(", len(self.tape), " nodes)")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("Tape(", len(self.tape), " nodes)")

    @staticmethod
    def input(
        py_self: PythonObject, array: PythonObject, name: PythonObject
    ) raises -> PythonObject:
        """A value without a gradient, as a view of a float32 C-contiguous
        array: the array must not change until `reset`."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(t.input(_array(array), name=String(name)))

    @staticmethod
    def leaf(
        py_self: PythonObject, array: PythonObject, name: PythonObject
    ) raises -> PythonObject:
        """A value with a gradient, as a copy of an array."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(t.leaf(from_numpy[F32](array), name=String(name)))

    @staticmethod
    def param(
        py_self: PythonObject, p: PythonObject, name: PythonObject
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        ref r = p.downcast_value_ptr[PyParameter]()[].param
        return _id(t.param(r, name=String(name)))

    @staticmethod
    def op1(
        py_self: PythonObject, op: PythonObject, x: PythonObject
    ) raises -> PythonObject:
        """A one-input operation by name: relu, relu_, sigmoid, tanh, sum,
        mean."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var name = String(op)
        var v = _v(x)
        if name == "relu":
            return _id(ag.relu(t, v))
        if name == "relu_":
            return _id(ag.relu_(t, v))
        if name == "sigmoid":
            return _id(ag.sigmoid(t, v))
        if name == "tanh":
            return _id(ag.tanh(t, v))
        if name == "sum":
            return _id(ag.sum(t, v))
        if name == "mean":
            return _id(ag.mean(t, v))
        raise Error("Tape.op1: unknown operation ", name)

    @staticmethod
    def op2(
        py_self: PythonObject,
        op: PythonObject,
        a: PythonObject,
        b: PythonObject,
    ) raises -> PythonObject:
        """A two-input operation by name: add, mul, mse."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var name = String(op)
        if name == "add":
            return _id(ag.add(t, _v(a), _v(b)))
        if name == "mul":
            return _id(ag.mul(t, _v(a), _v(b)))
        if name == "mse":
            return _id(ag.mse(t, _v(a), _v(b)))
        raise Error("Tape.op2: unknown operation ", name)

    @staticmethod
    def linear(
        py_self: PythonObject, x: PythonObject, w: PythonObject, b: PythonObject
    ) raises -> PythonObject:
        """The product x Wᵀ + b; `b` is -1 for no bias."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var bias = Int(py=b)
        if bias < 0:
            return _id(ag.linear(t, _v(x), _v(w)))
        return _id(ag.linear(t, _v(x), _v(w), Value(bias)))

    @staticmethod
    def conv2d(
        py_self: PythonObject,
        x: PythonObject,
        w: PythonObject,
        b: PythonObject,
        geometry: PythonObject,
    ) raises -> PythonObject:
        """A convolution; `b` is -1 for no bias, `geometry` is (stride,
        padding)."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var s = Int(py=geometry[0])
        var p = Int(py=geometry[1])
        var bias = Int(py=b)
        if bias < 0:
            return _id(ag.conv2d(t, _v(x), _v(w), stride=s, padding=p))
        return _id(ag.conv2d(t, _v(x), _v(w), Value(bias), stride=s, padding=p))

    @staticmethod
    def max_pool2d(
        py_self: PythonObject,
        x: PythonObject,
        kernel: PythonObject,
        stride: PythonObject,
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(ag.max_pool2d(t, _v(x), Int(py=kernel), Int(py=stride)))

    @staticmethod
    def reshape(
        py_self: PythonObject, x: PythonObject, shape: PythonObject
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _id(ag.reshape(t, _v(x), _ints(shape)))

    @staticmethod
    def cross_entropy(
        py_self: PythonObject, logits: PythonObject, labels: PythonObject
    ) raises -> PythonObject:
        """Cross-entropy of logits [n, classes] and an int64 C-contiguous
        array of n labels."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var n = Int(py=labels.shape[0])
        var src = labels.ctypes.data.unsafe_get_as_pointer[DType.int64]()
        var list = List[Int](capacity=n)
        for i in range(n):
            list.append(Int(src.unsafe_load(i)))
        _ = labels
        return _id(ag.cross_entropy(t, _v(logits), list))

    @staticmethod
    def backward(
        py_self: PythonObject, loss: PythonObject
    ) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        t.backward(_v(loss))
        return PythonObject(None)

    @staticmethod
    def reset(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].tape.reset()
        return PythonObject(None)

    @staticmethod
    def value(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        """A copy of a value; it raises an error if the backward pass freed
        the value."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var id = _v(v)
        if t[id].size == 0 and t.shape(id).__len__() > 0:
            var n = 1
            for d in t.shape(id):
                n *= d
            if n > 0:
                raise Error(
                    "Value.numpy: the backward pass freed ",
                    t.name(id),
                    "; call retain() before backward() to keep it",
                )
        return _to_numpy(t[id])

    @staticmethod
    def grad(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        """A copy of a gradient, or None."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var id = _v(v)
        if not t.has_grad(id):
            return PythonObject(None)
        return _to_numpy(t.grad(id))

    @staticmethod
    def has_grad(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return PythonObject(t.has_grad(_v(v)))

    @staticmethod
    def shape(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return _shape(t.shape(_v(v)))

    @staticmethod
    def item(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        var id = _v(v)
        if t[id].size != 1:
            raise Error(
                "Value.item: ", t.name(id), " has ", t[id].size, " elements"
            )
        return PythonObject(Float64(t[id].load(0)))

    @staticmethod
    def retain(py_self: PythonObject, v: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].tape.retain(_v(v))
        return PythonObject(None)

    @staticmethod
    def summary(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(py_self.downcast_value_ptr[Self]()[].tape.summary())

    @staticmethod
    def memory(py_self: PythonObject) raises -> PythonObject:
        """(value_bytes, kept_bytes, grad_bytes, peak_bytes)."""
        ref t = py_self.downcast_value_ptr[Self]()[].tape
        return Python.tuple(
            t.value_bytes(), t.kept_bytes(), t.grad_bytes(), t.peak_bytes()
        )

    @staticmethod
    def size(py_self: PythonObject) raises -> PythonObject:
        return PythonObject(len(py_self.downcast_value_ptr[Self]()[].tape))


# --------------------------------------------------------------------------- #
# Optimizers
# --------------------------------------------------------------------------- #


struct PySGD(Movable, Writable):
    var opt: SGD[F32]

    def __init__(out self, var opt: SGD[F32]):
        self.opt = opt^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("SGD")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("SGD")

    @staticmethod
    def step(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.step()
        return PythonObject(None)

    @staticmethod
    def zero_grad(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.zero_grad()
        return PythonObject(None)


struct PyAdam(Movable, Writable):
    var opt: Adam[F32]

    def __init__(out self, var opt: Adam[F32]):
        self.opt = opt^

    def write_to(self, mut writer: Some[Writer]):
        writer.write("Adam")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("Adam")

    @staticmethod
    def step(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.step()
        return PythonObject(None)

    @staticmethod
    def zero_grad(py_self: PythonObject) raises -> PythonObject:
        py_self.downcast_value_ptr[Self]()[].opt.zero_grad()
        return PythonObject(None)


def sgd(params: PythonObject, lr: PythonObject) raises -> PythonObject:
    """Plain SGD over a list of Parameter objects."""
    return PythonObject(
        alloc=PySGD(SGD[F32](_param_list(params), lr=Float32(Float64(py=lr))))
    )


def adam(params: PythonObject, settings: PythonObject) raises -> PythonObject:
    """Adam over a list of Parameter objects; `settings` is (lr, beta1,
    beta2, eps)."""
    return PythonObject(
        alloc=PyAdam(
            Adam[F32](
                _param_list(params),
                lr=Float32(Float64(py=settings[0])),
                beta1=Float32(Float64(py=settings[1])),
                beta2=Float32(Float64(py=settings[2])),
                eps=Float32(Float64(py=settings[3])),
            )
        )
    )
