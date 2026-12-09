"""CPU kernels: the blocked GEMM and its tuning."""

from .gemm import gemm
from .tuning import cache_block_sizes, matmul_params
