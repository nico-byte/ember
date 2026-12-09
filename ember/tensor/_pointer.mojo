"""`DataPointer`: the raw storage pointer of a tensor. Internal."""

comptime DataPointer[dtype: DType] = MutPointer[
    Scalar[dtype], MutUntrackedOrigin
]
"""Raw storage pointer used by `Tensor` and the kernels.

Parameters:
    dtype: The element type.
"""
