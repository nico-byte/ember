"""Update loops of the optimizers in `ember.optim`.

SGD uses `axpy` from `ember.kernels.cpu.elementwise`; the optimizers with
state have a fused loop here that reads each element once.
"""

from std.math import sqrt
from std.sys import simd_width_of

from ember.kernels.cpu.parallel import parallel_vectorize
from ember.tensor._pointer import DataPointer


@always_inline
def adam_update[
    dtype: DType, //
](
    param: MutPointer[Scalar[dtype], _],
    grad: Pointer[Scalar[dtype], _],
    m: MutPointer[Scalar[dtype], _],
    v: MutPointer[Scalar[dtype], _],
    size: Int,
    beta1: Scalar[dtype],
    beta2: Scalar[dtype],
    eps: Scalar[dtype],
    step_size: Scalar[dtype],
    bias_correction2_sqrt: Scalar[dtype],
):
    """One Adam step for `size` contiguous elements, in place.

    The order of the operations follows `torch.optim.Adam`:

    ```text
    m = m + (1 - beta1) * (g - m)
    v = beta2 * v + (1 - beta2) * g * g
    p = p - step_size * m / (sqrt(v) / bias_correction2_sqrt + eps)
    ```

    Parameters:
        dtype: The element type.

    Args:
        param: The parameter, updated in place.
        grad: The gradient.
        m: The first moment, updated in place.
        v: The second moment, updated in place.
        size: The number of elements.
        beta1: The decay rate of the first moment.
        beta2: The decay rate of the second moment.
        eps: The term added to the denominator.
        step_size: The learning rate divided by `1 - beta1**t`.
        bias_correction2_sqrt: The square root of `1 - beta2**t`.
    """
    var one_minus_beta1 = 1 - beta1
    var one_minus_beta2 = 1 - beta2

    def body[
        w: Int
    ](i: Int) {
        imm param,
        imm grad,
        imm m,
        imm v,
        imm beta2,
        imm eps,
        imm step_size,
        imm bias_correction2_sqrt,
        imm one_minus_beta1,
        imm one_minus_beta2,
    }:
        var g = grad.unsafe_load[width=w](i)
        var m_old = m.unsafe_load[width=w](i)
        var m_new = (g - m_old).fma(one_minus_beta1, m_old)
        var v_new = (g * g).fma(
            one_minus_beta2, v.unsafe_load[width=w](i) * beta2
        )
        var denom = sqrt(v_new) / bias_correction2_sqrt + eps
        m.unsafe_store(i, m_new)
        v.unsafe_store(i, v_new)
        param.unsafe_store(
            i, param.unsafe_load[width=w](i) - step_size * m_new / denom
        )

    parallel_vectorize[simd_width_of[dtype]()](size, body)
