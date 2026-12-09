# How the matmul works

The 2D kernel follows the BLIS design [^blis] [^goto]. It started from
[YichengDWu/matmul.mojo](https://github.com/YichengDWu/matmul.mojo). Batched and 1D products
call the same 2D kernel for each matrix.

The code is in two layers. [`ember/ops/matmul.mojo`](https://github.com/nico-byte/ember/blob/master/ember/ops/matmul.mojo) has the
shape rules of `matmul`, `matmul_nt` and `matmul_tn` and checks the operands. The kernel is in
[`ember/kernels/cpu/`](https://github.com/nico-byte/ember/blob/master/ember/kernels/cpu), which is internal:

| File            | Contents                                                          |
| --------------- | ----------------------------------------------------------------- |
| `gemm.mojo`     | `gemm`, the entry point; the macro kernel and the micro kernel.    |
| `pack.mojo`     | Packing of A and B into panels, and the transposed packing for A^T and B^T. |
| `schedule.mojo` | The number of threads, and the split of C into thread blocks.      |
| `tuning.mojo`   | `matmul_params` (the register tile) and `cache_block_sizes`.       |
| `intmath.mojo`  | Rounding, integer square root and log2 for block sizes.            |

## The loops

C = A B, with A of shape [M, K] and B of shape [K, N]. The kernel divides the work in five
loops:

```text
for each column block of C, width nc          (one block for each worker)
  for each K block, depth kc
    pack B[kc, nc] into nr-column panels      (B panels stay in L1)
    for each row block of C, height mc
      pack A[mc, kc] into mr-row panels       (A block stays in L2)
      for each nr-column panel of B           (macro kernel)
        for each mr-row panel of A
          C[mr, nr] += A_panel @ B_panel      (micro kernel, in registers)
```

## The micro kernel

The micro kernel calculates one tile of C with `mr x nr` elements. It keeps the full tile in
vector registers while it goes through K. For each step of K, it:

1. loads `nr / w` vectors from the B panel (`w` is the SIMD width),
2. broadcasts one value of A for each of the `mr` rows,
3. does `mr * nr / w` fused multiply-adds.

`matmul_params` calculates the tile from the SIMD width and the number of vector registers. On
AVX-512 (32 registers of 16 float32 values), the tile is 5 x 80. The 25 accumulators use 25
registers, and the B vectors and the A value use the rest.

## Packing

The kernel copies blocks of A and B into buffers before it uses them. This is "packing".

- **A** goes into row-major panels of `mr` rows. Each panel row is a plain copy of a row of A.
- **B** goes into panels of `nr` columns. Within a panel, the `nr` values of one row of B are
  next to each other.

After packing, the micro kernel reads both operands in order, with no stride, from memory
that is in the cache.

For `matmul_nt`, the stored matrix is B transposed. The packing reads `w x w` tiles from it,
transposes each tile in registers with `log2(w)` rounds of interleave operations, and writes
the rows of the panel. Thus `a @ b.T` costs the same as `a @ b`.

For `matmul_tn`, the stored matrix is A transposed. The packing of A reads each column of A
as a contiguous row of A^T. The A block is small (`mc x kc`), so this costs little. `a.T @ b`
is the weight gradient of a linear layer, dW = dyᵀ x.

The `_into` forms take `accumulate=True`. Then the first K block also adds to C, so the call
calculates C += A B. Without it, the first K block overwrites C, and C is never read.

## Block sizes from the cache

The block depth `kc` and the row block `mc` come from the analytical model of Low et al.
[^low]. The model uses the size and the associativity of the L1d and L2 caches:

- **kc**: one packed B panel (`kc x nr`) stays in L1 while the A panels go through it. It
  uses all ways of L1 but the ways that the streaming A panel needs.
- **mc**: the packed A block (`mc x kc`) stays in L2. It uses the ways that the B panel and
  the C tile do not need.

`cache_block_sizes` reads the cache sizes from Linux `sysconf` when the program starts. When
they are not known, for example on macOS, it uses a 32 KiB 8-way L1d and a 512 KiB 8-way L2.

## Threads

- **One parallel region for each matmul.** The kernel divides C into a grid of blocks, one for
  each worker. Each worker has its own packing buffers. There is no synchronization during
  the product.
- **The grid shape.** The kernel tries each grid of at most one block for each worker and
  estimates the time of its largest block: the area of the block (rows x columns of C, in
  whole `mr` and `nr` panels) plus 160 times its rows plus columns. The second term is the A
  and B that the block packs. Packing streams from memory, so one packed row or column costs
  as much as about 160 elements of C. The grid with the smallest estimate wins, even if it
  leaves a few workers idle.

  An example is the forward matmul of SD19, with C of shape [128, 1024] and 16 workers. With
  5 x 80 tiles, C has 26 x 13 panels. A 4 x 4 grid uses all workers, but 13 column panels do
  not divide by 4, and each column of the 67 MB weight is packed by four workers. A 1 x 13
  grid packs each column once. It is 13 to 18% faster, although three workers have no
  block. The weight 160 comes from measurements on Zen 5. Smaller values picked tall grids
  such as 8 x 2, which were up to 25% slower on square products.
- **The worker count depends on the size.** It costs time to wake the threads: about 40 us for
  2 workers and 75 us for 8 workers. A 64 x 64 product takes about 3 us on the calling
  thread. The kernel estimates the time for 1, 2, 4, ... workers and uses the fastest. Large
  products use one worker for each logical CPU.

## No zero-fill

The first K block writes C, and the next K blocks add to it. Thus the output does not need
zeros first, and `matmul` allocates it with `Tensor.uninitialized`.

[^blis]: F. G. Van Zee and R. A. van de Geijn, "BLIS: A Framework for Rapidly Instantiating BLAS Functionality", ACM TOMS 41(3), 2015.
[^goto]: K. Goto and R. A. van de Geijn, "Anatomy of High-Performance Matrix Multiplication", ACM TOMS 34(3), 2008.
[^low]: T. M. Low, F. D. Igual, T. M. Smith and E. S. Quintana-Orti, "Analytical Modeling Is Enough for High-Performance BLIS", ACM TOMS 43(2), 2016.
