"""Ember: a small PyTorch-style tensor library in Mojo.

The top-level package exports the most used names: `Tensor`, `matmul`,
`matmul_nt`, `relu`, `relu_`, `relu_backward` and
`set_float32_matmul_precision` / `get_float32_matmul_precision` (TF32 on
tensor cores for float32 products on a GPU). Neural-network layers and
losses are in `ember.nn`.
"""

from ember.tensor import Device, Tensor, gpu_count
from ember.ops import (
    matmul,
    matmul_nt,
    matmul_into,
    matmul_nt_into,
    relu,
    relu_,
    relu_backward,
    set_float32_matmul_precision,
    get_float32_matmul_precision,
)
