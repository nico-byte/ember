# How the GPU kernels work

Ember's GPU kernels are its own Mojo code. They use the low-level GPU API that ships with Mojo
(`max.gpu`: launches, thread indices, block primitives), but not Modular's kernel libraries
(`max.algorithm`, `linalg`, `nn`), so every kernel can be read and tuned here. That includes
the matrix product and the convolution (step 4 of the [roadmap](../roadmap.md)).

All numbers on this page are from an NVIDIA RTX 5060 Ti (Blackwell, sm_120, 16 GB, 448 GB/s)
under WSL 2, with Mojo 1.2 and PyTorch 2.15 (CUDA 13.2).

| File | Contents |
| ---- | -------- |
| [`ember/tensor/device.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/device.mojo) | `Device`: `cpu` or `gpu:i`, and `gpu_count()`. |
| [`ember/tensor/_gpu.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/_gpu.mojo) | One shared `DeviceContext` per GPU. |
| [`ember/kernels/gpu/elementwise.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/elementwise.mojo) | Unary, binary and tensor-scalar kernels. |
| [`ember/kernels/gpu/reduce.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/reduce.mojo) | `sum_all` and `sum_rows`. |
| [`ember/kernels/gpu/pool.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/pool.mojo) | Max pooling, forward and backward. |
| [`ember/kernels/gpu/gemm.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/gemm.mojo) | The tiled matrix product, its operand types and its tile sizes. |
| [`ember/kernels/gpu/conv.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/conv.mojo) | Convolutions as matrix products, and direct kernels for few channels. |

## From an operation to a kernel

A tensor's buffer records its device. On the GPU it holds a `DeviceBuffer` instead of host
memory. An operation such as `relu(x)` checks the device of `x`: on the CPU it runs the SIMD
loop, on the GPU it allocates the output on the same GPU and calls a launcher such as
`ember.kernels.gpu.elementwise.unary`.

Each GPU has one `DeviceContext`, created on first use and shared by all tensors on that GPU.
Creating one costs about a hundred milliseconds. Mojo 1.2 has no global variables, so the
contexts live in a `_Global` of the standard library. A context owns one stream: launches and
allocations are queued on it in order and return at once. Only operations that need the result
on the host wait, such as `Tensor.to(Device.cpu())` or `item()`.

## Compiling and launching

Kernels are compiled ahead of time, when Ember itself is compiled. Each kernel is a Mojo
function with compile-time parameters, and every combination that Ember uses becomes its own
compiled kernel. For example, `_binary_kernel[dtype, aligned, f]` exists once for each element
type, each formula (`add`, `mul`, ...) and each alignment case. Mojo compiles each one to PTX
and then, with NVIDIA's `ptxas`, to machine code for the GPU.

All GPU code sits behind `comptime if has_accelerator()`. On a machine where Mojo finds no
GPU, as in CI and on macOS, none of it is compiled, and a GPU operation raises an error that
says so.

A launch is `ctx.enqueue_function[kernel](arguments, grid_dim=..., block_dim=...)`. The context
loads each compiled kernel on its first launch and keeps it, so later launches only look it up.
A launch with a small grid costs about 6 µs, of which the allocation of the output takes
0.35 µs. That is a limit for small tensors: PyTorch measured the same 7 to 8 µs per small
operation on this machine.

### Why the compiled kernels are not cached by Ember

The Mojo documentation describes a second way to launch: compile a kernel once with
`ctx.compile_function[kernel]()`, keep the returned `DeviceFunction` and launch it again with
`ctx.enqueue_function(compiled, ...)`. That skips the lookup. On this machine it saved 0.5 to
1 µs per launch (5.5 to 7.3 µs instead of 6.4 to 7.5 µs). Ember cannot use it yet, because
Mojo 1.2 cannot express where to keep the compiled kernels:

1. **A cache needs a slot per kernel.** Each compiled kernel has its own type,
   `DeviceFunction[kernel, argument_types]`, so one list cannot hold them all. Without global
   variables, each kernel needs its own `_Global`, named by
   `std.reflection.get_linkage_name[kernel]()`. That part works: the name is unique for each
   combination of parameters.
2. **The `capturing` mark spreads to the cache.** `compile_function` takes only a kernel whose
   type is marked `capturing`, a function that may use variables from around it. A function
   generic over a kernel of that type is then itself treated as capturing, and that includes
   the function that creates the empty cache. `_Global` refuses a capturing function for that
   job, because it calls it later, when captured variables may no longer exist.
3. **The argument types do not match.** Declaring the kernel parameter without `capturing`,
   which Ember's kernels are, satisfies `_Global`, but then `compile_function` rejects the
   kernel. It declares the list of argument types with a parameter that refers to itself
   (`declared_arg_types: TypeList[declared_arg_types.values]`), which code outside the
   standard library cannot write, and the nearest form that can be written, `TypeList[_]`, is
   not treated as the same type.

One cache for all kernels would need the compiled kernels stored as untyped handles and cast
back with unsafe bitcasts of a private type, which any Mojo update could break silently. That
is not worth under 1 µs per launch. Capturing a whole training step and replaying it (step 5
of the roadmap) removes the cost of every launch, the lookup included.

## Elementwise kernels

The elementwise kernels apply the same SIMD formulas as the CPU loops (`add`, `relu`,
`sigmoid`, ...), so both devices compute each element the same way. The GPU results differ from
the CPU only where the GPU's math functions round differently: at most 2.4e-6 relative, for
`tanh`.

Each thread handles 4 consecutive elements, 16 bytes of float32, in blocks of 256 threads; the
last thread of an odd-sized tensor handles the rest one by one.

The launcher checks the alignment of the pointers. If all of them are aligned to 16 bytes, as
new GPU buffers are, it launches the kernel version compiled with that alignment, and each
thread reads each input with one 16-byte load (`ld.global.v2.b64` in the PTX). Without that
guarantee the compiler must assume 4-byte alignment and splits each vector into four 4-byte
loads. Views that start elsewhere, such as a slice from the second element, use that version.

## Sum

`sum_all` adds all elements in two kernels and uses no atomics, so the result is the same on
every run.

1. Up to 1024 blocks of 256 threads go through the input in steps of the whole grid. Each block
   adds its threads' totals with `block.sum` (from `max.gpu.primitives.block`) and writes one
   Float64 partial sum.
2. One block adds the partial sums and writes the result in the tensor's type.

It accumulates in Float64 like the CPU `sum_all`. Adding every element in Float64 took 217 µs
for 16.8 million floats, against 170 µs for PyTorch, which adds in Float32: each Float64 add,
slow on a consumer GPU, waited for the one before, and the next load waited with it. So each
thread now loads 4 vectors at once (16 elements), adds them in Float32 and adds that to its
Float64 total. That takes 172 µs, and the Float32 rounding never covers more than 4 terms,
however large the tensor. The result still matches the CPU exactly in the tests.

## Column sums

`sum_rows` adds the rows of a 2D tensor, which is the gradient of a bias. One thread per column
reads down the rows, so neighbouring threads read neighbouring addresses. With only 128 columns
that leaves 128 threads for the whole GPU, and the first version took 10 ms for 131,072 rows.

So the rows are split into chunks of at least 64 rows, enough chunks to give about 65,536
threads. The first pass writes one row of partial sums per chunk, and a second pass of the same
kernel adds those rows. That brought it to 190 µs. The order of the additions differs from the
CPU, so the results differ by rounding: 1.2e-5 relative over 131,072 rows.

## Max pooling

The forward kernel has one thread per output element. It reads its window and keeps the
largest value.

The backward pass sends each output gradient to the position of its window's maximum. It finds
that maximum again from the input instead of keeping indices from the forward pass, like the
CPU version; that saves an index tensor per pooling layer. With ties it picks the first maximum
in row-major order, the same rule as the CPU, so both devices give the same result.

- **Windows that do not overlap** (stride at least the window size, as in the usual 2 x 2
  pooling): one thread per window writes the gradient to the maximum and 0 to the rest of the
  window, so every input element is written once. If the windows do not cover the whole input,
  the gradient is first set to 0.
- **Overlapping windows**: one thread per input element adds the gradients of every window
  whose maximum it is. That reads each window several times, so it is only used when needed.

The first backward version used the overlapping form for every case and reached 114 GB/s; the
per-window version reaches 370 GB/s.

## Matrix product

`gemm[A, B, C]` computes C = A B (or C += A B) for a batch of products. `A` and `B` are
operand types: they say where element (row, k) of each matrix is, so one kernel serves plain
matrices, transposed ones and the gathers of a convolution. `C` says how to write a result.
For plain matrices the operand is `Strided`: offsets from two strides, with k either
contiguous (`K_CONTIGUOUS`) or not.

### The pipeline

Each block computes one tile of C. The main kernel, `_gemm_async_kernel`, keeps `stages` tiles
of A and B in shared memory (4 for the largest tiles). While the block multiplies one, the
copies of the next ones are in flight: they use `cp.async`, which copies from global to shared
memory without passing through registers. The order inside a tile follows CUTLASS's SIMT
kernels: at the first k row of tile j the threads start the copies of tile j + stages - 1 into
the buffer that tile j - 1 freed; at the last k row they wait for tile j + 1, synchronize once,
and load its first fragments while the last row's multiplications still run. When K is not a
multiple of the tile depth, the partial tile is copied first into an extra buffer and
multiplied after the loop, so the loop itself has no bounds checks along k.

How a thread copies depends on the operand:

- **k contiguous** (A of `x @ W`, both operands of a weight gradient): one 4-byte copy per
  element. A warp takes 8 consecutive k of 4 rows, CUTLASS's "align1" map: 4 whole 32-byte
  sectors per copy instruction in global memory, and in shared memory, where tiles are stored
  k-major with rows padded by 4 elements, 32 different banks.
- **Rows contiguous**: 16-byte copies of 4 neighbouring rows of one k (`RUNS`).

For `Strided` operands (`AFFINE`), moving one tile along k moves every source address by the
same amount. Each thread computes its offsets once and then adds a constant per tile: the copy
of a whole tile costs about one instruction per copy.

Each thread accumulates its results (8 x 16 for the largest tiles) in a nested `Array` of
scalars. Both alternatives cost time: one flat `Array` of 128 scalars stayed in local memory
(2368 spills, 15 times slower), and one long SIMD vector made LLVM swap register halves at
every turn of the loop (30 to 64 moves per tile).

### Tile sizes and split K

| Tiles | Block | Per thread | Stages | Used for |
| ----- | ----- | ---------- | -----: | -------- |
| `LARGE` | 128 x 128 x 8 | 8 x 16 | 4 | Products with many tiles; the shape of cuBLAS's `128x128_8x4` SIMT kernel. |
| `MEDIUM` | 64 x 64 x 32 | 4 x 4 | 3 | Too few large tiles to fill the GPU. |
| `SKINNY` | 16 x 128 x 16 | 4 x 8 | 4 | Few rows. |
| `WIDE` | 128 x 32 x 16 | 8 x 4 | 3 | Few columns. |
| `SMALL` | 32 x 32 x 16 | 4 x 4 | 4 | Small products, usually with K split. |

`_choose` takes, among the tiles whose blocks fill every multiprocessor, the one that computes
the least area per element of C, weighted by what a tile reads per result (1 / rows + 1 /
columns): on a 64 x 128 product a 32 x 32 tile beat a 16 x 128 one that wastes no area.

When the tiles alone leave multiprocessors idle but K is long, K is split: each split writes a
partial product and a second kernel adds them in a fixed order, so the result is the same at
every run. The split count aims at about 256 threads per multiprocessor, with at least 4 tiles
per split.

Elements that are not 4 bytes wide, and operands that cannot copy whole tiles, use the older
kernel, `_gemm_kernel`, which stages the next tile in registers (the `STAGED_*` tiles).

## Convolution

The three products of a convolution are matrix products whose operands are gathered from the
images, so no im2col matrix is written to memory:

| Product | M | N | K |
| ------- | - | - | - |
| forward | out channels | batch x out positions | in channels x kernel |
| input gradient | in channels | batch x in positions | out channels x kernel |
| weight gradient | out channels | in channels x kernel | batch x out positions |

The address of a gathered element depends on k through a division (channel, kernel row,
kernel column), so it is not `AFFINE`. The first version computed every element's address
before each copy, and that cost more than staging the tiles in registers. The gather operands
are now `PIPELINED`: at the start of a block each thread computes what it can about the rows
or columns it copies (`start`: for 4 output positions, the image offset and the corner of
their windows), and for each tile it decodes its k once and derives the addresses from that
(`copy`). A thread's copies of a tile share one k in both layouts above, so the division
happens once per tile, not once per element.

The tile shapes for gathers were chosen by a sweep over the benchmark layers, not by
`_choose`'s areas (`_gather`): all have 128 threads and depth 8.

| Rows (M) | Forward and input gradient | Weight gradient |
| -------- | -------------------------- | --------------- |
| more than 32 | 64 x 64, 8 x 4 per thread, 4 stages | 64 x 128, 8 x 8, 6 stages |
| 17 to 32 | 32 x 128, 8 x 4, 2 stages | 32 x 64, 8 x 4, 3 stages |
| up to 16 | 16 x 128, 4 x 4, 4 stages | (as above) |

More threads per block mattered more than fewer reads per multiplication: 64 x 128 tiles with
8 x 8 results per thread took 30% longer on a 64-channel forward pass, and 32-row tiles with
3 or 4 stages took 3 to 10% longer than with 2.

### Few channels: direct kernels

With 1 to 4 input channels the input gradient is a product with 1 to 4 rows, and the smallest
GEMM tile has 16. `_input_grad_direct_kernel` skips the GEMM: a thread sums, for all input
channels at 4 neighbouring positions of a row, the output gradients of the windows that contain
them. It loads the 6 output gradients that a 3 x 3 kernel row covers once and slides over them
in registers. When there are few positions, 2 to 8 neighbouring lanes split the output channels
and add their sums with warp shuffles: on MNIST's first layer 8 lanes halved the time.

The weight gradient of a 3 x 3, stride-1 convolution with 1 to 3 input channels has 9 to 27
columns. `_weight_grad_direct_kernel` gives each lane of a warp one output channel; the warp
walks along rows of the output, 32 positions at a time. It copies those positions' output
gradients for its 32 channels into shared memory, one coalesced row per channel, and the 3 x 34
input values under them; each lane then slides its 3 x 3 window along the 32 positions. Each
block (one per multiprocessor) writes its sums, and a second kernel adds the blocks' sums, one
warp per weight, in a fixed order.

## Measuring kernels

The card limits its power, and its clock changes from run to run: a kernel's duration varied by
up to 30% even under Nsight Compute. Its cycle count (`sm__cycles_elapsed.max`) varies by
about 1%, so the kernels were compared in cycles, summed over all kernels of an operation (a
split-K product counts its add).

Nsight Compute empties the caches before each kernel by default ("cold"). Within a training
step the input of a kernel is often still in the 32 MB L2 cache, written by the kernel before;
`--cache-control none` keeps the caches ("warm"). The tables give both.

PyTorch was run with TF32 off and `cudnn.benchmark` on. cuDNN then picks its algorithm in each
process, and the pick varies: MNIST's first input gradient took 86 thousand cycles in one run
and 110 in another. The tables show one run.

## Speed against PyTorch

The same sizes and timing loop on both sides: 10 runs to warm up, then the mean of 50 runs
between two synchronizations. The table shows the best of three rounds, in µs. The GPU switches
between two speeds from run to run, so single runs vary by up to 20%.

| Operation | Ember | PyTorch |
| --------- | ----: | ------: |
| add, 1,024 elements | 5.7 | 7.7 |
| add, 16.8 million | 532 | 544 |
| relu, 16.8 million | 366 | 370 |
| sigmoid, 16.8 million | 366 | 370 |
| tanh, 16.8 million | 367 | 370 |
| `max_pool2d`, 64 x 16 x 128 x 128 | 189 | 320 |
| `max_pool2d_backward`, same input | 410 | 758 |
| `sum`, 16.8 million | 171 | 170 |
| `sum_rows`, 131,072 x 128 | 189 | 184 |

The elementwise operations and the sums run at 360 to 390 GB/s, close to what this card's
memory delivers in practice, so there is little left to gain on them. PyTorch's pooling reaches
200 to 260 GB/s on these sizes, and its backward also reads the indices saved by the forward
pass.

### Matrix products and convolutions

Thousands of cycles for one operation, PyTorch (cuBLAS, cuDNN) in brackets; negative is
faster.

| Product | Cold | Warm |
| ------- | ---: | ---: |
| 1024 x 1024 x 1024 | 376 (418), -10% | 375 (417), -10% |
| 4096 x 4096 x 4096 | 21208 (21002), +1.0% | 21086 (21000), +0.4% |
| `Linear` forward, 64 x 784 to 128 | 22.6 (24.9), -9% | 18.5 (21.2), -13% |
| its weight gradient | 12.3 (11.7), +5.1% | 11.3 (11.4), -1% |
| its input gradient | 13.9 (22.3), -38% | 13.3 (18.9), -30% |
| `Linear` forward, 256 x 4096 to 4096 | 1668 (2297), -27% | 1702 (2260), -25% |
| its weight gradient | 1434 (1376), +4.2% | 1432 (1380), +3.8% |
| 16 x 144 times 144 x 50176 | 187 (184), +1.8% | 193 (196), -1.5% |
| 64 x 65536 times 65536 x 64 | 230 (239), -3.6% | 227 (241), -5.7% |

| Convolution (3 x 3, padding 1) | Pass | Cold | Warm |
| ------------------------------ | ---- | ---: | ---: |
| MNIST 1: 64 x 1 x 28 x 28 to 32 channels | forward | 48 (113), -57% | 48 (101), -52% |
| | input gradient | 63 (110), -43% | 58 (314), -81% |
| | weight gradient | 80 (129), -38% | 62 (83), -25% |
| MNIST 2: 64 x 32 x 14 x 14 to 64 | forward | 145 (194), -25% | 146 (187), -22% |
| | input gradient | 201 (287), -30% | 199 (205), -3% |
| | weight gradient | 186 (195), -5% | 172 (170), +1.1% |
| SD19 1: 128 x 1 x 128 x 128 to 16 | forward | 1352 (3045), -56% | 1352 (3157), -57% |
| | input gradient | 989 (1640), -40% | 912 (1660), -45% |
| | weight gradient | 1500 (2827), -47% | 1513 (2908), -48% |
| SD19 2: 128 x 16 x 64 x 64 to 32 | forward | 1581 (2533), -38% | 1642 (2649), -38% |
| | input gradient | 2725 (3290), -17% | 2721 (3303), -18% |
| | weight gradient | 2241 (2305), -3% | 2228 (2268), -2% |
| SD19 3: 128 x 32 x 32 x 32 to 64 | forward | 1245 (1994), -38% | 1245 (1943), -36% |
| | input gradient | 1663 (1667), -0.3% | 1663 (1674), -0.7% |
| | weight gradient | 1552 (1899), -18% | 1495 (1910), -22% |

PyTorch's forward times include its separate bias kernel; Ember adds the bias when it writes
the result. The largest products remain about even with cuBLAS: both run the same SIMT
algorithm at the same tile shape, and ptxas schedules small source changes differently enough
to move the 4096 product by up to 7%.

## What was tried and not used

| Idea | Result |
| ---- | ------ |
| `elementwise` from `max.algorithm`, as the Mojo documentation shows it | As fast as Ember's kernels on large tensors and slightly faster on small ones, but it is Modular's kernel, not Ember's: not used, so the kernels stay under Ember's control. |
| `load[read_only=True]` from `max.gpu.memory` | On a single float32 it produces PTX that `ptxas` rejects. On 16-byte loads it compiles to the same plain `ld.global` as before, not the read-only `ld.global.nc`. |
| `eviction_policy=CacheEviction.EVICT_FIRST` on loads | No measurable change on a 16.8-million-element add. |
| 144 to 4096 blocks in the first pass of `sum` | No measurable change. |
| Compiling each kernel once with `compile_function` | Not expressible in Mojo 1.2; see [above](#why-the-compiled-kernels-are-not-cached-by-ember). |
| Capping the registers of the GEMM kernel for more warps per multiprocessor | Of three ways to set a cap, two crashed the compiler or were ignored. The third (`MAX_THREADS_PER_BLOCK` metadata) worked, but below the 246 registers the large tile needs it spilled: 69 million cycles instead of 21 million on 4096 x 4096. |
| 32-bit offsets for the copies | Slower than 64-bit ones. |
| One pointer and a stride per thread for the k-contiguous copies | No fewer registers, 7% slower on 4096 x 4096. |
| 5 stages for the large tile | One block per multiprocessor instead of two. |
| Each element's address computed before each copy, for convolutions | Slower than staging the tiles in registers; replaced by `PIPELINED` operands. |
| Two to eight lanes per element in the split-K sum | As fast as one lane. |
| The direct weight-gradient kernel reading the output gradient straight from global memory | Each lane read its own channel's plane: 29% hits in L1, 25 to 35% slower than the GEMM. Staging the rows in shared memory made it 20 to 32% faster than the GEMM. |
