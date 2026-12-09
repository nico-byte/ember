# The blocked GEMM kernel is adapted from
# https://github.com/YichengDWu/matmul.mojo (Apache-2.0).

"""Register tile and cache block sizes of the GEMM kernel for this machine."""

from std.sys import (
    CompilationTarget,
    simd_width_of,
    size_of,
)
from std.ffi import external_call
from std.utils import IndexList
from ember.kernels.cpu.intmath import (
    _intsqrt,
    _rounddown,
)


def matmul_params[dtype: DType]() -> IndexList[2]:
    """Register tile (mr, nr) of the micro kernel for this target.

    `nr` is a multiple of the SIMD width; the tile uses nearly all vector
    registers (32 with AVX-512 or NEON, else 16) for accumulators, leaving
    room for the B vectors and the A broadcast.

    Parameters:
        dtype: The element type.

    Returns:
        The tile shape as (mr, nr).
    """
    comptime N = simd_width_of[dtype]()
    comptime Vectors = 32 if (
        CompilationTarget.has_avx512f() or CompilationTarget.has_neon()
    ) else 16

    def compute_params[C: Int]() -> IndexList[2]:
        comptime p = C // (_intsqrt[C]() + 1)
        comptime mr = C // p - 1
        comptime nr = p * N
        return IndexList[2](mr, nr)

    comptime if dtype.is_floating_point():
        return compute_params[Vectors - 1]()
    elif dtype == DType.int64 and not CompilationTarget.has_avx512f():
        return compute_params[Vectors - 3]()
    else:
        return compute_params[Vectors - 2]()


# glibc `sysconf` names (bits/confname.h); the same on every Linux target.
comptime _SC_LEVEL1_DCACHE_SIZE = 188
comptime _SC_LEVEL1_DCACHE_ASSOC = 189
comptime _SC_LEVEL2_CACHE_SIZE = 191
comptime _SC_LEVEL2_CACHE_ASSOC = 192


def _sysconf(name: Int) -> Int:
    """`sysconf(name)` on Linux; -1 (unknown) elsewhere or on failure."""
    comptime if CompilationTarget.is_linux():
        return Int(external_call["sysconf", Int64](Int32(name)))
    else:
        return -1


def cache_block_sizes[dtype: DType, mr: Int, nr: Int]() -> Tuple[Int, Int]:
    """Block sizes (mc, kc) for this machine's L1d and L2 caches.

    Uses the analytical model of Low et al., "Analytical Modeling Is Enough
    for High-Performance BLIS" (2016), with the cache sizes and
    associativities reported by the OS. Falls back to a common 32 KiB 8-way
    L1d and 512 KiB 8-way L2 when they are unknown (e.g. outside Linux).

    - kc: the packed B micro-panel (kc x nr) stays in L1 across a column of
      tiles, using all but the ways needed for the streaming A micro-panel.
    - mc: the packed A block (mc x kc) stays in L2, using the ways not needed
      for the B micro-panel and the C tile.

    Parameters:
        dtype: The element type.
        mr: Rows of the micro-kernel tile.
        nr: Columns of the micro-kernel tile.

    Returns:
        The block sizes as (mc, kc).
    """
    var l1 = _sysconf(_SC_LEVEL1_DCACHE_SIZE)
    var l1_ways = _sysconf(_SC_LEVEL1_DCACHE_ASSOC)
    var l2 = _sysconf(_SC_LEVEL2_CACHE_SIZE)
    var l2_ways = _sysconf(_SC_LEVEL2_CACHE_ASSOC)
    if l1 <= 0 or l1_ways <= 1:
        l1 = 32 * 1024
        l1_ways = 8
    if l2 <= 0 or l2_ways <= 2:
        l2 = 512 * 1024
        l2_ways = 8

    comptime S = size_of[dtype]()
    # L1: ways for the B micro-panel, in proportion nr : mr to the A panel.
    var b_ways = Int(Float64(l1_ways - 1) / (1.0 + Float64(mr) / Float64(nr)))
    var kc = max(b_ways * (l1 // l1_ways) // (nr * S), 16)

    # L2: one way for C, enough ways for the B micro-panel, the rest for A.
    var l2_way = l2 // l2_ways
    var b_panel_ways = (kc * nr * S + l2_way - 1) // l2_way
    var a_ways = max(l2_ways - 1 - b_panel_ways, 1)
    var mc = max(_rounddown(a_ways * l2_way // (kc * S), mr), mr)
    return mc, kc
