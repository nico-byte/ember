"""Ember: a small PyTorch-style tensor library in Mojo.

The top-level package exports the most used names: `Tensor`, `matmul`,
`matmul_nt`, `relu`, `relu_` and `relu_backward`. Neural-network layers and losses
are in `ember.nn`.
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
)
