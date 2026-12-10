"""Tensor memory from the system allocator. Internal.

A model allocates the same large outputs on every forward pass, and the
first write to each page of fresh memory costs a page fault. On Linux,
`alloc_data` asks for transparent huge pages for buffers of 2 MiB and more:
then one fault and one TLB entry cover 2 MiB instead of 4 KiB. In the SD19
CNN at batch 64 this took the forward pass from 15.6-22.5 ms, which varied
with the heap layout, to 13.6-16.3 ms, with 5,000 page faults instead of up
to a million.

A cache of freed buffers, as PyTorch keeps on the GPU, was slower: 18.2 ms,
and it held 40 MB more.
"""

from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget, size_of

comptime _HUGE_PAGE = 1 << 21
"""Buffers of at least this size (2 MiB) are aligned to it and marked for
transparent huge pages on Linux."""

comptime _MADV_HUGEPAGE = 14


def alloc_data[
    dtype: DType
](count: Int) -> MutPointer[Scalar[dtype], MutUntrackedOrigin]:
    """Memory for `count` elements; free it with `unsafe_free`.

    Where the system keeps huge pages off, `madvise` fails and the buffer
    uses small pages, as without it.

    Parameters:
        dtype: The element type.

    Args:
        count: The number of elements.

    Returns:
        The memory.
    """
    comptime if CompilationTarget.is_linux():
        var bytes = count * size_of[dtype]()
        if bytes >= _HUGE_PAGE:
            var p = unsafe_alloc[UInt8](bytes, alignment=_HUGE_PAGE)
            _ = external_call["madvise", Int32](p, bytes, Int32(_MADV_HUGEPAGE))
            return p.unsafe_bitcast[Scalar[dtype]]()
    return unsafe_alloc[Scalar[dtype]](count)
