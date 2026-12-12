"""A formula over the elements of tensors, in one pass.

An expression of tensor operations runs one loop for each operation: as
`y = a * b + c`, one loop writes `a * b` to a temporary tensor and a second
loop reads it again. `map` takes the formula as a function of SIMD vectors
and compiles it into the loop, so each input is read once and the output
is written once, with no temporary tensors. On a GPU the formula becomes
one kernel.

```mojo
from ember.ops import map

comptime F32 = DType.float32


def step[
    w: Int
](p: SIMD[F32, w], g: SIMD[F32, w], lr: SIMD[F32, w]) -> SIMD[F32, w]:
    return p - lr * g


var updated = map[step](params, grads, learning_rate)
```

A formula takes one to eight values. The first is a tensor; each of the
others is a tensor of the same shape on the same device, or a scalar: a
`Scalar` of the element type or a `Float64`, which the formula gets in
every lane of a vector. A number that is known when the program is
compiled can also be written in the formula itself.

The formula must work for every vector width `w`: the CPU loop uses the
SIMD width of the machine and width 1 for the last elements, and a GPU
thread uses 4 elements of float32. It may call other such functions, as the
formulas in `ember.kernels.cpu.activation` (`tanh`, `sigmoid`, `relu`). It
is a compile-time parameter, so it cannot read variables of the caller: a
value that is only known at run time is passed as a scalar.

Every count of values runs the same loop (`formula` in
`ember.kernels.cpu.elementwise`) and the same GPU kernel; the `map` and
`map_` functions below differ only in how many values they pass on.
"""

from std.sys import has_accelerator

from ember.kernels.cpu.elementwise import MAP_VALUES, Values, ValuesFn
from ember.kernels.cpu.elementwise import formula as cpu_formula
import ember.kernels.gpu.elementwise as gpu_elementwise
from ember.tensor import Tensor
from ember.tensor._gpu import gpu_context

comptime _Addresses = SIMD[DType.int64, MAP_VALUES]
"""Where the tensors of a formula start, by value; 0 for a scalar."""

comptime _is_scalar[T: AnyType, dtype: DType] = (0 if T == Tensor[dtype] else 1)
"""1 if a value of type `T` is a scalar, 0 if it is a tensor."""

comptime Formula1[dtype: DType] = def[w: Int](SIMD[dtype, w]) thin -> SIMD[
    dtype, w
]
"""A formula of one value, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula2[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w]
) thin -> SIMD[dtype, w]
"""A formula of two values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula3[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> SIMD[dtype, w]
"""A formula of three values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula4[dtype: DType] = def[w: Int](
    SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w], SIMD[dtype, w]
) thin -> SIMD[dtype, w]
"""A formula of four values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula5[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of five values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula6[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of six values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula7[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of seven values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""

comptime Formula8[dtype: DType] = def[w: Int](
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
    SIMD[dtype, w],
) thin -> SIMD[dtype, w]
"""A formula of eight values, for SIMD vectors of any width `w`.

Parameters:
    dtype: The element type.
"""


@always_inline
def _pack1[
    dtype: DType, f: Formula1[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0])


@always_inline
def _pack2[
    dtype: DType, f: Formula2[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1])


@always_inline
def _pack3[
    dtype: DType, f: Formula3[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1], values[2])


@always_inline
def _pack4[
    dtype: DType, f: Formula4[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1], values[2], values[3])


@always_inline
def _pack5[
    dtype: DType, f: Formula5[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](values[0], values[1], values[2], values[3], values[4])


@always_inline
def _pack6[
    dtype: DType, f: Formula6[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](
        values[0], values[1], values[2], values[3], values[4], values[5]
    )


@always_inline
def _pack7[
    dtype: DType, f: Formula7[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
    )


@always_inline
def _pack8[
    dtype: DType, f: Formula8[dtype], w: Int
](values: Values[dtype, w]) -> SIMD[dtype, w]:
    return f[w](
        values[0],
        values[1],
        values[2],
        values[3],
        values[4],
        values[5],
        values[6],
        values[7],
    )


def _first[
    dtype: DType
](name: StringLiteral, a: Tensor[dtype]) raises -> _Addresses:
    """The addresses of a formula whose first value is `a`."""
    if not a.is_contiguous():
        raise Error(name, ": the tensor ", a.layout, " is not contiguous")
    var addresses = _Addresses(0)
    addresses[0] = Int64(Int(a._gpu_ptr()))
    return addresses


def _add[
    dtype: DType, T: AnyType
](
    name: StringLiteral,
    a: Tensor[dtype],
    j: Int,
    value: T,
    mut addresses: _Addresses,
    mut constants: SIMD[dtype, MAP_VALUES],
) raises:
    """Record value j of a formula: a tensor like `a`, or a scalar."""
    comptime if T == Tensor[dtype]:
        ref t = rebind[Tensor[dtype]](value)
        if not t.is_contiguous():
            raise Error(name, ": the tensor ", t.layout, " is not contiguous")
        if t.layout.shape != a.layout.shape:
            raise Error(
                name, ": shapes ", a.layout, " and ", t.layout, " differ"
            )
        if t.device() != a.device():
            raise Error(
                name,
                ": tensors on ",
                a.device(),
                " and ",
                t.device(),
                ": move one with .to() first",
            )
        addresses[j] = Int64(Int(t._gpu_ptr()))
    elif T == Scalar[dtype]:
        constants[j] = rebind[Scalar[dtype]](value)
    elif T == Float64:
        constants[j] = Scalar[dtype](rebind[Float64](value))
    else:
        comptime assert False, (
            "map: each value after the first is a Tensor of the element"
            " type, a Scalar of that type or a Float64"
        )


def _run[
    dtype: DType, //, n: Int, scalars: Int, f: ValuesFn[dtype]
](
    a: Tensor[dtype],
    dst: Int,
    addresses: _Addresses,
    constants: SIMD[dtype, MAP_VALUES],
) raises:
    """Run the formula over the elements, on the device of `a`, into the
    memory at `dst`."""
    var out_ = MutPointer[Scalar[dtype], MutAnyOrigin](unsafe_from_address=dst)
    if a.device().is_cpu():
        cpu_formula[n, scalars, f](out_, addresses, constants, a.size)
        return
    comptime if has_accelerator():
        gpu_elementwise.formula[n, scalars, f](
            gpu_context(a.device()), out_, addresses, constants, a.size
        )
    else:
        raise Error("map: Ember was compiled without GPU support")


def map[
    dtype: DType, //, f: Formula1[dtype]
](a: Tensor[dtype]) raises -> Tensor[dtype]:
    """Apply `f` to each element of `a`, in one pass.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[1, 0, _pack1[dtype, f, ...]](
        a, Int(result._gpu_ptr()), addresses, constants
    )
    return result^


def map[
    dtype: DType, B: AnyType, //, f: Formula2[dtype]
](a: Tensor[dtype], b: B) raises -> Tensor[dtype]:
    """Apply `f` to each element of `a` and `b`, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[2, _is_scalar[B, dtype] << 1, _pack2[dtype, f, ...]](
        a, Int(result._gpu_ptr()), addresses, constants
    )
    return result^


def map[
    dtype: DType, B: AnyType, C: AnyType, //, f: Formula3[dtype]
](a: Tensor[dtype], b: B, c: C) raises -> Tensor[dtype]:
    """Apply `f` to each element of the three values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        3,
        _is_scalar[B, dtype] << 1 | _is_scalar[C, dtype] << 2,
        _pack3[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType, B: AnyType, C: AnyType, D: AnyType, //, f: Formula4[dtype]
](a: Tensor[dtype], b: B, c: C, d: D) raises -> Tensor[dtype]:
    """Apply `f` to each element of the four values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        4,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3,
        _pack4[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    //,
    f: Formula5[dtype],
](a: Tensor[dtype], b: B, c: C, d: D, e: E) raises -> Tensor[dtype]:
    """Apply `f` to each element of the five values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        5,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4,
        _pack5[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    //,
    f: Formula6[dtype],
](a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G) raises -> Tensor[dtype]:
    """Apply `f` to each element of the six values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    _add("map", a, 5, g, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        6,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5,
        _pack6[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    //,
    f: Formula7[dtype],
](
    a: Tensor[dtype],
    b: B,
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
) raises -> Tensor[
    dtype
]:
    """Apply `f` to each element of the seven values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    _add("map", a, 5, g, addresses, constants)
    _add("map", a, 6, h, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        7,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6,
        _pack7[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    //,
    f: Formula8[dtype],
](
    a: Tensor[dtype],
    b: B,
    c: C,
    d: D,
    e: E,
    g: G,
    h: H,
    i: I,
) raises -> Tensor[
    dtype
]:
    """Apply `f` to each element of the eight values, in one pass.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.

    Returns:
        A new tensor with the shape of `a`, on its device.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map", a, 1, b, addresses, constants)
    _add("map", a, 2, c, addresses, constants)
    _add("map", a, 3, d, addresses, constants)
    _add("map", a, 4, e, addresses, constants)
    _add("map", a, 5, g, addresses, constants)
    _add("map", a, 6, h, addresses, constants)
    _add("map", a, 7, i, addresses, constants)
    var result = Tensor[dtype].uninitialized(a.layout.shape, a.device())
    _run[
        8,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7,
        _pack8[dtype, f, ...],
    ](a, Int(result._gpu_ptr()), addresses, constants)
    return result^


def map_[dtype: DType, //, f: Formula1[dtype]](mut a: Tensor[dtype]) raises:
    """In place: a = f(a) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.

    Raises:
        An error if a tensor is not contiguous.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _run[1, 0, _pack1[dtype, f, ...]](
        a, Int(a._gpu_ptr()), addresses, constants
    )


def map_[
    dtype: DType, B: AnyType, //, f: Formula2[dtype]
](mut a: Tensor[dtype], b: B) raises:
    """In place: a = f(a, b) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _run[2, _is_scalar[B, dtype] << 1, _pack2[dtype, f, ...]](
        a, Int(a._gpu_ptr()), addresses, constants
    )


def map_[
    dtype: DType, B: AnyType, C: AnyType, //, f: Formula3[dtype]
](mut a: Tensor[dtype], b: B, c: C) raises:
    """In place: a = f(a, b, c) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _run[
        3,
        _is_scalar[B, dtype] << 1 | _is_scalar[C, dtype] << 2,
        _pack3[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType, B: AnyType, C: AnyType, D: AnyType, //, f: Formula4[dtype]
](mut a: Tensor[dtype], b: B, c: C, d: D) raises:
    """In place: a = f(a, b, c, d) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _run[
        4,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3,
        _pack4[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    //,
    f: Formula5[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E) raises:
    """In place: a = f(a, b, c, d, e) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _run[
        5,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4,
        _pack5[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    //,
    f: Formula6[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G) raises:
    """In place: a = f(a, b, c, d, e, g) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _add("map_", a, 5, g, addresses, constants)
    _run[
        6,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5,
        _pack6[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    //,
    f: Formula7[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G, h: H,) raises:
    """In place: a = f(a, ..., h) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _add("map_", a, 5, g, addresses, constants)
    _add("map_", a, 6, h, addresses, constants)
    _run[
        7,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6,
        _pack7[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)


def map_[
    dtype: DType,
    B: AnyType,
    C: AnyType,
    D: AnyType,
    E: AnyType,
    G: AnyType,
    H: AnyType,
    I: AnyType,
    //,
    f: Formula8[dtype],
](mut a: Tensor[dtype], b: B, c: C, d: D, e: E, g: G, h: H, i: I,) raises:
    """In place: a = f(a, ..., i) for each element, without a new tensor.

    Parameters:
        dtype: The element type.
        B: The type of `b`.
        C: The type of `c`.
        D: The type of `d`.
        E: The type of `e`.
        G: The type of `g`.
        H: The type of `h`.
        I: The type of `i`.
        f: The formula, for SIMD vectors of any width.

    Args:
        a: The first value, a contiguous tensor and the output.
        b: A tensor like `a`, or a scalar.
        c: A tensor like `a`, or a scalar.
        d: A tensor like `a`, or a scalar.
        e: A tensor like `a`, or a scalar.
        g: A tensor like `a`, or a scalar.
        h: A tensor like `a`, or a scalar.
        i: A tensor like `a`, or a scalar.

    Raises:
        An error if a tensor is not contiguous, or if the shapes
        or the devices of the tensors differ.
    """
    var addresses = _first("map_", a)
    var constants = SIMD[dtype, MAP_VALUES](0)
    _add("map_", a, 1, b, addresses, constants)
    _add("map_", a, 2, c, addresses, constants)
    _add("map_", a, 3, d, addresses, constants)
    _add("map_", a, 4, e, addresses, constants)
    _add("map_", a, 5, g, addresses, constants)
    _add("map_", a, 6, h, addresses, constants)
    _add("map_", a, 7, i, addresses, constants)
    _run[
        8,
        _is_scalar[B, dtype] << 1
        | _is_scalar[C, dtype] << 2
        | _is_scalar[D, dtype] << 3
        | _is_scalar[E, dtype] << 4
        | _is_scalar[G, dtype] << 5
        | _is_scalar[H, dtype] << 6
        | _is_scalar[I, dtype] << 7,
        _pack8[dtype, f, ...],
    ](a, Int(a._gpu_ptr()), addresses, constants)
