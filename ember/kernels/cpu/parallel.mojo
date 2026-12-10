"""Run a vectorized loop body on all cores."""

from std.algorithm import vectorize
from std.sys import num_physical_cores
from max.algorithm import parallelize

comptime PARALLEL_GRAIN = 1 << 18
"""The smallest number of elements for one task.

Below this, the cost to start a task is larger than the work. A loop with
fewer elements runs on the calling thread.
"""


@always_inline
def parallel_vectorize[
    func: def[width: Int](idx: Int) -> None, //, simd_width: Int
](size: Int, closure: func):
    """Like `vectorize`, but split into contiguous chunks on all cores.

    `closure[w](i)` must handle the elements `i` to `i + w - 1` and must not
    depend on other elements, as for `vectorize`. Each chunk starts at a
    multiple of `4 * simd_width`, so aligned loads stay aligned.

    Parameters:
        func: The type of the loop body.
        simd_width: The SIMD width of the body.

    Args:
        size: The number of elements.
        closure: The loop body.
    """
    # Small loops, the common case, return before the core count is read.
    if size <= PARALLEL_GRAIN:
        vectorize[simd_width](size, closure)
        return
    var tasks = min(
        num_physical_cores(), (size + PARALLEL_GRAIN - 1) // PARALLEL_GRAIN
    )
    if tasks <= 1:
        vectorize[simd_width](size, closure)
        return
    comptime step = 4 * simd_width
    var chunk = ((size + tasks - 1) // tasks + step - 1) // step * step

    def task(t: Int) {imm closure, imm chunk, imm size}:
        var start = t * chunk
        var end = min(size, start + chunk)
        if start >= end:
            return

        def shifted[w: Int](i: Int) {imm closure, imm start}:
            closure[w](start + i)

        vectorize[simd_width](end - start, shifted)

    parallelize(task, tasks, tasks)


@always_inline
def parallel_for[
    func: def(idx: Int) -> None, //
](count: Int, work_per_item: Int, body: func):
    """Call `body(i)` for i in [0, count), split into contiguous chunks on
    all cores.

    Each call must be independent of the others. With fewer than
    `PARALLEL_GRAIN` elements of work in total, the loop runs on the calling
    thread.

    Parameters:
        func: The type of the loop body.

    Args:
        count: The number of calls.
        work_per_item: About how many elements one call reads or writes.
        body: The loop body.
    """
    var tasks = min(
        num_physical_cores(), count, (count * work_per_item) // PARALLEL_GRAIN
    )
    if tasks <= 1:
        for i in range(count):
            body(i)
        return
    var per_task = (count + tasks - 1) // tasks

    def task(t: Int) {imm body, imm per_task, imm count}:
        for i in range(t * per_task, min(count, (t + 1) * per_task)):
            body(i)

    parallelize(task, tasks, tasks)
