"""Matrix products: `matmul`, `matmul_nt`, `matmul_tn` and their `_into`
forms.

This module has the shape rules (1D, 2D and batched inputs, broadcasting)
and checks the operands. The blocked GEMM kernel that does the work is in
`ember.kernels.cpu`.
"""

from ember.tensor import Tensor
from ember.kernels.cpu.gemm import gemm
from ember.kernels.cpu.skinny import SKINNY_ROWS, skinny_nt

comptime _SIZE_HINT = 4096
"""Problem-size hint for runtime-shaped matmuls; it only caps the `mc` block,
so a large value lets the cache-derived block size apply."""


def matmul[
    dtype: DType
](input: Tensor[dtype], other: Tensor[dtype]) raises -> Tensor[dtype]:
    """Matrix product of two tensors, following `torch.matmul` semantics.

    - 1D x 1D: dot product, returns a 0-dimensional tensor.
    - 2D x 2D: matrix-matrix product.
    - 1D x 2D: a 1 is prepended to the first operand's shape for the product,
      then removed from the result.
    - 2D x 1D: matrix-vector product.
    - N-D (N > 2): batched matrix multiply with broadcasting of batch dims.

    Args:
        input: The left operand, with at least 1 dimension.
        other: The right operand, with at least 1 dimension.

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with the product.

    Raises:
        An error if an operand has 0 dimensions, the inner dimensions do not
        match, or the batch dimensions cannot broadcast.
    """
    var a_rank = input.rank()
    var b_rank = other.rank()

    if a_rank == 0 or b_rank == 0:
        raise Error("matmul: both arguments need at least 1 dimension")

    if a_rank == 1 and b_rank == 1:
        return _dot(input, other)
    if a_rank == 2 and b_rank == 2:
        return _matmul_2d(input, other)
    if a_rank == 1 and b_rank == 2:
        var row = input.reshape([1, input.layout.shape[0]])
        return _matmul_2d(row, other).reshape([other.layout.shape[1]])
    if a_rank == 2 and b_rank == 1:
        return _matvec(input, other)
    return _batched_matmul(input, other)


def matmul_nt[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    """`a @ b.T` for 2D `a` [m, k] and `b` [n, k], without copying `b.T`.

    The kernel packs B's columns straight from the rows of `b`, so this is
    the fast way to apply a weight stored as [out, in] (as in `nn.Linear`):
    materializing `b.T()` first costs a full single-threaded copy of `b`.

    Args:
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with shape [m, n].

    Raises:
        An error if an operand is not 2D or the `k` dimensions do not match.
    """
    if a.rank() != 2 or b.rank() != 2:
        raise Error("matmul_nt: both arguments must be 2D")
    var c = Tensor[dtype].uninitialized([a.layout.shape[0], b.layout.shape[0]])
    matmul_nt_into(c, a, b)
    return c^


def matmul_into[
    dtype: DType
](
    mut c: Tensor[dtype],
    a: Tensor[dtype],
    b: Tensor[dtype],
    *,
    accumulate: Bool = False,
) raises:
    """Write `a @ b` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first, or with
    `accumulate` adds the product to it. `c` must not share memory with `a`
    or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand, shape [m, k].
        b: The right operand, shape [k, n].
        accumulate: If True, compute c += a @ b.

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_into: all arguments must be 2D")
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[1]
    if (
        k != b.layout.shape[0]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_into: shapes [",
            m,
            ", ",
            k,
            "] @ [",
            b.layout.shape[0],
            ", ",
            n,
            "] do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    if accumulate:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, accumulate=True](c, a, b)
    else:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c, a, b)


def matmul_nt_into[
    dtype: DType
](
    mut c: Tensor[dtype],
    a: Tensor[dtype],
    b: Tensor[dtype],
    *,
    accumulate: Bool = False,
) raises:
    """Write `a @ b.T` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first, or with
    `accumulate` adds the product to it. `c` must not share memory with `a`
    or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].
        accumulate: If True, compute c += a @ b.T.

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_nt_into: all arguments must be 2D")
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[0]
    if (
        k != b.layout.shape[1]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_nt: shapes [",
            m,
            ", ",
            k,
            "] and [",
            n,
            ", ",
            b.layout.shape[1],
            "].T do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    if (
        0 < m <= SKINNY_ROWS
        and k > 0
        and n > 0
        and a.is_contiguous()
        and b.is_contiguous()
        and c.is_contiguous()
    ):
        # A few rows, e.g. a linear layer at batch 1: dot products read the
        # weight once; the blocked GEMM would copy all of it into panels.
        if accumulate:
            skinny_nt[accumulate=True](
                c.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(), m, n, k
            )
        else:
            skinny_nt(c.unsafe_ptr(), a.unsafe_ptr(), b.unsafe_ptr(), m, n, k)
        return
    if accumulate:
        gemm[
            _SIZE_HINT,
            _SIZE_HINT,
            _SIZE_HINT,
            transpose_b=True,
            accumulate=True,
        ](c, a, b)
    else:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, transpose_b=True](c, a, b)


def matmul_tn[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    """`a.T @ b` for 2D `a` [k, m] and `b` [k, n], without copying `a.T`.

    This is the weight gradient of a linear layer: dW = dyᵀ x, with `dy`
    [batch, out] and `x` [batch, in].

    Args:
        a: The left operand before the transpose, shape [k, m].
        b: The right operand, shape [k, n].

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with shape [m, n].

    Raises:
        An error if an operand is not 2D or the `k` dimensions do not match.
    """
    if a.rank() != 2 or b.rank() != 2:
        raise Error("matmul_tn: both arguments must be 2D")
    var c = Tensor[dtype].uninitialized([a.layout.shape[1], b.layout.shape[1]])
    matmul_tn_into(c, a, b)
    return c^


def matmul_tn_into[
    dtype: DType
](
    mut c: Tensor[dtype],
    a: Tensor[dtype],
    b: Tensor[dtype],
    *,
    accumulate: Bool = False,
) raises:
    """Write `a.T @ b` into an existing 2D tensor `c`, without allocation.

    The kernel overwrites `c` and does not read it first, or with
    `accumulate` adds the product to it. `c` must not share memory with `a`
    or `b`. All three tensors must be contiguous.

    Args:
        c: The output, shape [m, n].
        a: The left operand before the transpose, shape [k, m].
        b: The right operand, shape [k, n].
        accumulate: If True, compute c += a.T @ b.

    Parameters:
        dtype: The element type.

    Raises:
        An error if a tensor is not 2D or the shapes do not match.
    """
    if a.rank() != 2 or b.rank() != 2 or c.rank() != 2:
        raise Error("matmul_tn_into: all arguments must be 2D")
    var k = a.layout.shape[0]
    var m = a.layout.shape[1]
    var n = b.layout.shape[1]
    if (
        k != b.layout.shape[0]
        or c.layout.shape[0] != m
        or c.layout.shape[1] != n
    ):
        raise Error(
            "matmul_tn: shapes [",
            k,
            ", ",
            m,
            "].T and [",
            b.layout.shape[0],
            ", ",
            n,
            "] do not fit an output of [",
            c.layout.shape[0],
            ", ",
            c.layout.shape[1],
            "]",
        )
    if accumulate:
        gemm[
            _SIZE_HINT,
            _SIZE_HINT,
            _SIZE_HINT,
            transpose_a=True,
            accumulate=True,
        ](c, a, b)
    else:
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT, transpose_a=True](c, a, b)


def _dot[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    if a.size != b.size:
        raise Error(
            "matmul: dot product of tensors with ",
            a.size,
            " and ",
            b.size,
            " elements",
        )
    var acc = Scalar[dtype](0)
    for i in range(a.size):
        acc += a.unsafe_ptr().unsafe_load(i) * b.unsafe_ptr().unsafe_load(i)
    return Tensor[dtype].scalar(acc)


def _matvec[
    dtype: DType
](a: Tensor[dtype], x: Tensor[dtype]) raises -> Tensor[dtype]:
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    if k != x.layout.shape[0]:
        raise Error(
            "matmul: shapes [",
            m,
            ", ",
            k,
            "] and [",
            x.layout.shape[0],
            "] are not aligned",
        )
    var result = Tensor[dtype]([m])
    for i in range(m):
        var acc = Scalar[dtype](0)
        for j in range(k):
            acc += a[i, j] * x.unsafe_ptr().unsafe_load(j)
        result.unsafe_ptr().unsafe_store(i, acc)
    return result^


def _matmul_2d[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    var m = a.layout.shape[0]
    var k = a.layout.shape[1]
    var n = b.layout.shape[1]
    if k != b.layout.shape[0]:
        raise Error(
            "matmul: shapes [",
            m,
            ", ",
            k,
            "] and [",
            b.layout.shape[0],
            ", ",
            n,
            "] are not aligned",
        )
    var c = Tensor[dtype].uninitialized([m, n])
    gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c, a, b)
    return c^


def _broadcast_batch_shape(
    a: Span[Int, _], b: Span[Int, _]
) raises -> List[Int]:
    """Broadcast two batch shapes (right-aligned, NumPy rules)."""
    var rank = max(len(a), len(b))
    var result = List[Int](length=rank, fill=1)
    for i in range(rank):
        var da = a[len(a) - rank + i] if i >= rank - len(a) else 1
        var db = b[len(b) - rank + i] if i >= rank - len(b) else 1
        if da != db and da != 1 and db != 1:
            raise Error("matmul: cannot broadcast batch dims ", da, " and ", db)
        result[i] = max(da, db)
    return result^


def _batch_offset(
    tensor_shape: List[Int],
    tensor_strides: List[Int],
    batch_coords: List[Int],
) -> Int:
    """Flat offset of the matrix at `batch_coords` (broadcast coordinates)."""
    var batch_rank = len(tensor_shape) - 2
    var skip = len(batch_coords) - batch_rank
    var offset = 0
    for d in range(batch_rank):
        if tensor_shape[d] != 1:
            offset += batch_coords[skip + d] * tensor_strides[d]
    return offset


def _batched_matmul[
    dtype: DType
](input: Tensor[dtype], other: Tensor[dtype]) raises -> Tensor[dtype]:
    # Promote 1D operands to matrices, remembering which dim to drop later.
    var a = (
        input.reshape([1, input.layout.shape[0]]) if input.rank()
        == 1 else input.copy()
    )
    var b = (
        other.reshape([other.layout.shape[0], 1]) if other.rank()
        == 1 else other.copy()
    )

    var m = a.layout.shape[a.rank() - 2]
    var k = a.layout.shape[a.rank() - 1]
    var n = b.layout.shape[b.rank() - 1]
    if k != b.layout.shape[b.rank() - 2]:
        raise Error(
            "matmul: inner dimensions ",
            k,
            " and ",
            b.layout.shape[b.rank() - 2],
            " do not match",
        )

    var batch_shape = _broadcast_batch_shape(
        a.layout.shape[: a.rank() - 2], b.layout.shape[: b.rank() - 2]
    )
    var result_shape = batch_shape.copy()
    result_shape.append(m)
    result_shape.append(n)
    var result = Tensor[dtype].uninitialized(result_shape)

    var num_batches = 1
    for d in batch_shape:
        num_batches *= d

    var coords = List[Int](length=len(batch_shape), fill=0)
    for batch in range(num_batches):
        var rem = batch
        for d in reversed(range(len(batch_shape))):
            coords[d] = rem % batch_shape[d]
            rem //= batch_shape[d]

        var a_view = Tensor[dtype].unsafe_from_pointer(
            a.unsafe_ptr().unsafe_offset(
                _batch_offset(a.layout.shape, a.layout.strides, coords)
            ),
            (m, k),
        )
        var b_view = Tensor[dtype].unsafe_from_pointer(
            b.unsafe_ptr().unsafe_offset(
                _batch_offset(b.layout.shape, b.layout.strides, coords)
            ),
            (k, n),
        )
        var c_view = Tensor[dtype].unsafe_from_pointer(
            result.unsafe_ptr().unsafe_offset(batch * m * n), (m, n)
        )
        gemm[_SIZE_HINT, _SIZE_HINT, _SIZE_HINT](c_view, a_view, b_view)

    # Drop the dimensions that were added by promoting 1D operands.
    if input.rank() == 1 or other.rank() == 1:
        var final_shape = batch_shape.copy()
        if input.rank() != 1:
            final_shape.append(m)
        if other.rank() != 1:
            final_shape.append(n)
        return result.reshape(final_shape)
    return result^
