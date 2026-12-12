"""Formulas on the tape, with their derivatives.

`map` records a formula of one to three values as one operation. The
forward pass is `ember.ops.map`: one loop, or one GPU kernel. The backward
pass needs the derivative of the formula with respect to each value, as a
formula of the same values, and multiplies it by the gradient of the output
in one more pass per value that needs a gradient.
"""

from ember.autograd.tape import Tape, Value
from ember.ops.map import Formula1, Formula2, Formula3
from ember.ops.map import map as map_eager
from ember.ops.map import map_ as map_eager_


def map[
    dtype: DType, //, f: Formula1[dtype], df: Formula1[dtype]
](mut tape: Tape[dtype], x: Value, name: String = "map") raises -> Value:
    """Apply `f` to each element in one pass, as `ember.ops.map`.

    The backward pass multiplies the gradient by `df(x)`, also in one pass.
    Nothing checks that `df` is the derivative of `f`.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.
        df: Its derivative with respect to x, as a function of x.

    Args:
        tape: The tape.
        x: The input.
        name: The name of the operation in `summary()` and the graph.

    Returns:
        The output, with the shape of `x`.

    Raises:
        An error if the tape already ran its backward pass, or if `x` is
        not contiguous.
    """
    return tape.record(
        name,
        [x],
        map_eager[f](tape[x]),
        _backward1[dtype, df],
        keeps=[x],
        takes_uniform=True,
    )


def map[
    dtype: DType,
    //,
    f: Formula2[dtype],
    da: Formula2[dtype],
    db: Formula2[dtype],
](
    mut tape: Tape[dtype], a: Value, b: Value, name: String = "map"
) raises -> Value:
    """Apply `f` to each pair of elements in one pass, as `ember.ops.map`.

    The backward pass multiplies the gradient by `da(a, b)` for `a` and by
    `db(a, b)` for `b`, one pass for each that needs a gradient. Nothing
    checks that they are the derivatives of `f`.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.
        da: Its derivative with respect to a, as a function of a and b.
        db: Its derivative with respect to b.

    Args:
        tape: The tape.
        a: The first input.
        b: The second input, with the shape of `a`.
        name: The name of the operation in `summary()` and the graph.

    Returns:
        The output, with the shape of `a`.

    Raises:
        An error if the tape already ran its backward pass, if the shapes
        differ, or if an input is not contiguous.
    """
    return tape.record(
        name,
        [a, b],
        map_eager[f](tape[a], tape[b]),
        _backward2[dtype, da, db],
        keeps=[a, b],
        takes_uniform=True,
    )


def map[
    dtype: DType,
    //,
    f: Formula3[dtype],
    da: Formula3[dtype],
    db: Formula3[dtype],
    dc: Formula3[dtype],
](
    mut tape: Tape[dtype],
    a: Value,
    b: Value,
    c: Value,
    name: String = "map",
) raises -> Value:
    """Apply `f` to each triple of elements in one pass, as `ember.ops.map`.

    The backward pass multiplies the gradient by `da(a, b, c)` for `a`, and
    by `db` and `dc` for the others, one pass for each that needs a
    gradient. Nothing checks that they are the derivatives of `f`.

    Parameters:
        dtype: The element type.
        f: The formula, for SIMD vectors of any width.
        da: Its derivative with respect to a, as a function of a, b and c.
        db: Its derivative with respect to b.
        dc: Its derivative with respect to c.

    Args:
        tape: The tape.
        a: The first input.
        b: The second input, with the shape of `a`.
        c: The third input, with the shape of `a`.
        name: The name of the operation in `summary()` and the graph.

    Returns:
        The output, with the shape of `a`.

    Raises:
        An error if the tape already ran its backward pass, if the shapes
        differ, or if an input is not contiguous.
    """
    return tape.record(
        name,
        [a, b, c],
        map_eager[f](tape[a], tape[b], tape[c]),
        _backward3[dtype, da, db, dc],
        keeps=[a, b, c],
        takes_uniform=True,
    )


@always_inline
def _chain1[
    dtype: DType, df: Formula1[dtype], w: Int
](grad: SIMD[dtype, w], x: SIMD[dtype, w]) -> SIMD[dtype, w]:
    """The gradient of the input: grad * df(x)."""
    return grad * df[w](x)


@always_inline
def _chain2[
    dtype: DType, d: Formula2[dtype], w: Int
](grad: SIMD[dtype, w], a: SIMD[dtype, w], b: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return grad * d[w](a, b)


@always_inline
def _chain3[
    dtype: DType, d: Formula3[dtype], w: Int
](
    grad: SIMD[dtype, w],
    a: SIMD[dtype, w],
    b: SIMD[dtype, w],
    c: SIMD[dtype, w],
) -> SIMD[dtype, w]:
    return grad * d[w](a, b, c)


# The same products with the gradient as the last value: below a `sum` or a
# `mean` the gradient of the output is one number (`Tape.uniform_grad`), which
# `map` takes as a scalar. The pass then reads the inputs only.


@always_inline
def _scaled1[
    dtype: DType, df: Formula1[dtype], w: Int
](x: SIMD[dtype, w], grad: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return grad * df[w](x)


@always_inline
def _scaled2[
    dtype: DType, d: Formula2[dtype], w: Int
](a: SIMD[dtype, w], b: SIMD[dtype, w], grad: SIMD[dtype, w]) -> SIMD[dtype, w]:
    return grad * d[w](a, b)


@always_inline
def _scaled3[
    dtype: DType, d: Formula3[dtype], w: Int
](
    a: SIMD[dtype, w],
    b: SIMD[dtype, w],
    c: SIMD[dtype, w],
    grad: SIMD[dtype, w],
) -> SIMD[dtype, w]:
    return grad * d[w](a, b, c)


def _backward1[
    dtype: DType, df: Formula1[dtype]
](mut tape: Tape[dtype], i: Int) raises:
    var x = tape.nodes[i].inputs[0]
    var y = tape.nodes[i].output
    var one = tape.uniform_grad(y)
    if one:
        tape.accumulate(
            x, map_eager[_scaled1[dtype, df, ...]](tape[x], one.value())
        )
        return
    # The gradient of the output is not read again: it becomes the result.
    var dx = tape.take_grad(y)
    map_eager_[_chain1[dtype, df, ...]](dx, tape[x])
    tape.accumulate(x, dx^)


def _backward2[
    dtype: DType, da: Formula2[dtype], db: Formula2[dtype]
](mut tape: Tape[dtype], i: Int) raises:
    var a = tape.nodes[i].inputs[0]
    var b = tape.nodes[i].inputs[1]
    var y = tape.nodes[i].output
    var one = tape.uniform_grad(y)
    if one:
        var g = one.value()
        if tape.needs_grad(a):
            tape.accumulate(
                a, map_eager[_scaled2[dtype, da, ...]](tape[a], tape[b], g)
            )
        if tape.needs_grad(b):
            tape.accumulate(
                b, map_eager[_scaled2[dtype, db, ...]](tape[a], tape[b], g)
            )
        return
    if tape.needs_grad(a):
        tape.accumulate(
            a,
            map_eager[_chain2[dtype, da, ...]](tape.grad(y), tape[a], tape[b]),
        )
    if tape.needs_grad(b):
        tape.accumulate(
            b,
            map_eager[_chain2[dtype, db, ...]](tape.grad(y), tape[a], tape[b]),
        )


def _backward3[
    dtype: DType, da: Formula3[dtype], db: Formula3[dtype], dc: Formula3[dtype]
](mut tape: Tape[dtype], i: Int) raises:
    var a = tape.nodes[i].inputs[0]
    var b = tape.nodes[i].inputs[1]
    var c = tape.nodes[i].inputs[2]
    var y = tape.nodes[i].output
    var one = tape.uniform_grad(y)
    if one:
        var g = one.value()
        if tape.needs_grad(a):
            tape.accumulate(
                a,
                map_eager[_scaled3[dtype, da, ...]](
                    tape[a], tape[b], tape[c], g
                ),
            )
        if tape.needs_grad(b):
            tape.accumulate(
                b,
                map_eager[_scaled3[dtype, db, ...]](
                    tape[a], tape[b], tape[c], g
                ),
            )
        if tape.needs_grad(c):
            tape.accumulate(
                c,
                map_eager[_scaled3[dtype, dc, ...]](
                    tape[a], tape[b], tape[c], g
                ),
            )
        return
    if tape.needs_grad(a):
        tape.accumulate(
            a,
            map_eager[_chain3[dtype, da, ...]](
                tape.grad(y), tape[a], tape[b], tape[c]
            ),
        )
    if tape.needs_grad(b):
        tape.accumulate(
            b,
            map_eager[_chain3[dtype, db, ...]](
                tape.grad(y), tape[a], tape[b], tape[c]
            ),
        )
    if tape.needs_grad(c):
        tape.accumulate(
            c,
            map_eager[_chain3[dtype, dc, ...]](
                tape.grad(y), tape[a], tape[b], tape[c]
            ),
        )
