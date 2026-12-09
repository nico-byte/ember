"""How many threads a matmul uses, and how it splits C between them."""

from std.sys import num_physical_cores
from std.sys.defines import get_defined_int


comptime _FLOPS_PER_US_PER_CORE = 200_000
"""Approximate single-core GEMM throughput (200 GFLOP/s), used to estimate
how long a matmul takes. Measured on Zen 5; only the order of magnitude matters.
"""


@always_inline
def _parallel_overhead_us(workers: Int) -> Int:
    """Fixed cost of one `parallelize` call with `workers` busy workers.

    Measured on the `max` CPU runtime: about 40/50/75 us for 2/4/8 workers
    (waking sleeping threads dominates) and ~370 us once there are more
    workers than physical cores; zero for running inline.
    """
    if workers <= 1:
        return 0
    var smt_penalty = 300 if workers > num_physical_cores() else 0
    return 30 + 5 * workers + smt_penalty


def _choose_workers(M: Int, N: Int, K: Int, max_workers: Int) -> Int:
    """Pick the worker count that minimizes estimated time for an MxK @ KxN.

    Small products run fastest on the calling thread: a 64x64 matmul takes
    ~3 us inline but ~70 us on 8 workers. Override with `-D EMBER_WORKERS=n`.
    """
    comptime forced = get_defined_int["EMBER_WORKERS", 0]()
    comptime if forced > 0:
        return forced

    var flops = 2 * M * N * K
    var best = 1
    var best_us = flops // _FLOPS_PER_US_PER_CORE
    var w = 2
    while w <= max_workers:
        var us = flops // (_FLOPS_PER_US_PER_CORE * w) + _parallel_overhead_us(
            w
        )
        if us < best_us:
            best = w
            best_us = us
        w *= 2
    if max_workers > 1 and best * 2 > max_workers:
        # Use every core when the largest power of two was best.
        var us = flops // (_FLOPS_PER_US_PER_CORE * max_workers)
        if us + _parallel_overhead_us(max_workers) <= best_us:
            best = max_workers
    return best


comptime _PACK_WEIGHT = 160
"""The cost of one row or column of a block, in elements of C.

A worker computes its whole block (rows x cols of C per step of K) and packs
its rows of A and its columns of B (rows + cols per step of K). Packing
streams from memory, while the compute runs from registers and L1, so one
packed row or column costs as much as many elements of C. Measured on Zen 5
with 16 workers: 160 picks the fastest grid for the SD19 forward
(128 x 1024 x 16384), for 256-row products and for square sizes; small
values pick tall grids that were up to 25% slower on square products.
"""


def _split_grid(
    M: Int, N: Int, workers: Int, mr: Int, nr: Int
) -> Tuple[Int, Int]:
    """Split C into a `rows x cols` grid of blocks, at most one per worker.

    Minimizes the time of the largest block: its area (rows x cols of C,
    rounded up to whole mr / nr panels) plus `_PACK_WEIGHT` times its rows
    plus columns, the A and B it packs. Thus a grid can leave a few workers
    idle. For example, a [128, 1024] output on 16 workers with 5 x 80 tiles
    splits as 1 x 13: every block then packs all 128 rows of A, but each
    column of B is packed only once, and 13 panels do not split evenly
    into 4 x 4 blocks.
    """
    var row_panels = (M + mr - 1) // mr
    var col_panels = (N + nr - 1) // nr
    var best_rows = 1
    var best_cols = 1
    var best_cost = -1
    for rows in range(1, min(workers, row_panels) + 1):
        for cols in range(1, min(workers // rows, col_panels) + 1):
            var bm = (row_panels + rows - 1) // rows * mr
            var bn = (col_panels + cols - 1) // cols * nr
            var cost = bm * bn + _PACK_WEIGHT * (min(bm, M) + min(bn, N))
            if best_cost < 0 or cost < best_cost:
                best_rows = rows
                best_cols = cols
                best_cost = cost
    return best_rows, best_cols
