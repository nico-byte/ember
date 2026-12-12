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
| [`ember/kernels/gpu/train.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/train.mojo) | The small kernels of a training step: bias rows, scaling by a GPU value, SGD, Adam, cross-entropy. |
| [`ember/tensor/capture.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/capture.mojo) | `capture`: record a step once and replay it. |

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
the CPU only where the two call different math functions. In float32 that is `**`, with the
standard library's `pow` (up to 38 ulp apart, 2.5e-6 relative), and `sigmoid`, with the
library's `exp` on the CPU and Ember's on the GPU ([below](#sigmoid); up to 4 ulp apart
between -30 and 30). `tanh` is Ember's own formula ([below](#tanh)) and returns the same bits
on both devices in float32 and float64, as `sigmoid` does in float64.

Each thread handles 4 consecutive elements, 16 bytes of float32, in blocks of 256 threads; the
last thread of an odd-sized tensor handles the rest one by one.

The launcher checks the alignment of the pointers. If all of them are aligned to 16 bytes, as
new GPU buffers are, it launches the kernel version compiled with that alignment, and each
thread reads each input with one 16-byte load (`ld.global.v2.b64` in the PTX). Without that
guarantee the compiler must assume 4-byte alignment and splits each vector into four 4-byte
loads. Views that start elsewhere, such as a slice from the second element, use that version.

### map

`ember.ops.map` compiles a formula of the caller into one kernel, `_formula_kernel`. A
formula of many operations then reads each input once, instead of one kernel and one
temporary tensor per operation.

The kernel is the same for every formula shape. It takes up to eight values, and two
compile-time parameters say how many there are and which of them are scalars. The addresses
of the tensors arrive as one vector of eight 64-bit integers and the scalars as one vector
of eight elements, so the arguments do not depend on the count. A compile-time loop over
the values emits a load of 4 elements for each tensor and a broadcast for each scalar, and
the formula runs on the result. For one tensor this is the code of `_unary_kernel`. The CPU
loop, `formula` in `ember.kernels.cpu.elementwise`, is built the same way.

More inputs do not cost throughput. A sum of the inputs for 16,777,216 float32 elements:

| Input tensors | Time | Memory read and written |
| ------------: | ---: | ----------------------: |
| 1 | 365 µs | 367 GB/s |
| 2 | 521 µs | 386 GB/s |
| 3 | 692 µs | 388 GB/s |
| 5 | 1,016 µs | 396 GB/s |

GELU in its tanh form, written as nine tensor operations and as one formula, in microseconds
per call for float32 (the best of 12 rounds; PyTorch 2.15 beside it):

| Elements | Ember, operators | Ember, `map` | PyTorch, operators | `F.gelu(approximate="tanh")` | `torch.compile` of the operators |
| -------- | ---------------: | -----------: | -----------------: | ---------------------------: | -------------------------------: |
| 16,777,216 | 3,758 | 363 | 3,806 | 369 | 366 |
| 1,048,576 | 70.0 | 7.8 | 74.9 | 8.8 | 11.1 |
| 65,536 | 52.3 | 6.0 | 64.5 | 6.4 | 10.9 |

The large tensor is bound by memory: the nine operations read or write its 64 MB 22 times,
the formula twice, and 0.36 ms for 128 MB is the 350 GB/s that `add` reaches. The small
ones are bound by the launches, 9 against 1. The fused kernel is as fast as the one Inductor
generates for PyTorch, without a compiler at run time: Mojo compiles the formula with the
program.

The same on the CPU (Ryzen 7 9850X3D), where `map_` writes into its input:

| Elements | Ember, operators | Ember, `map` | Ember, `map_` | PyTorch, operators | `F.gelu(approximate="tanh")` | `torch.compile` |
| -------- | ---------------: | -----------: | ------------: | -----------------: | ---------------------------: | --------------: |
| 16,777,216 | 21,865 | 2,338 | 550 | 83,307 | 9,882 | 10,076 |
| 1,048,576 | 548 | 74.9 | 70.3 | 4,321 | 136 | 153 |
| 65,536 | 29.9 | 8.9 | 14.5 | 55.1 | 9.4 | 13.0 |

For 16.8 million elements, `map` spends three quarters of its time on the new 64 MB tensor:
the first write to each of its pages is a page fault. How long that takes depends on the
layout of the heap: the [fused formulas experiment](../experiments/fused.md) measured
1,343 µs for the same call.

`map` is eight functions, one for each count of values, in front of the one kernel. A single
function with a variable argument list did not compile in Mojo 1.2: the type of the formula
depends on the count, and a parameter whose type depends on the length of an inferred
argument list is not matched (`cannot be converted`), nor can a list of types stand before
the `//` that makes the formula the first parameter.

A formula has one output. An optimizer step that updates three tensors is three kernels: an
AdamW step for 16,777,216 parameters takes 1.75 ms, against 1.28 ms for `torch.compile`,
which writes all three from one kernel, and 3.22 ms for the in-place calls of
`torch.optim`. The [fused formulas experiment](../experiments/fused.md) has this and seven
other formulas.

### tanh

`tanh` does not call the standard library's. Against a 120-bit reference (200,000 values from
-9.5 to 9.5 and magnitudes down to 1e-6, and every float32 from 7.5 to 9.5), the library's
was:

| Library `tanh` | Largest error | Also |
| -------------- | ------------: | ---- |
| CPU, float32 | 5.5 ulp | Results up to 1.0000002 between 8 and 9; a NaN returns 1. |
| CPU, bfloat16 | 4 ulp | Results beyond 1; a NaN and 20 return 0.996; 3 ns per element. |
| CPU, float64 | 2.5 ulp | A NaN returns 1. |
| GPU, float32 | 128 ulp | 1.1e-5 relative. |
| GPU, bfloat16 | 1 ulp | |
| GPU, float64 | 1.2e9 ulp | Float32 accuracy: 1e-7 relative, and 0.99999998 at 20. |

A NaN that returns 1 hides a diverged step: the activations after it look saturated.

The formulas in `ember/kernels/cpu/activation.mojo`, on both devices:

- **float32:** the quotient of two polynomials in x² that Eigen uses (degree 13 over degree 6),
  with the same leading coefficient above and below, so that a tiny x returns itself. The
  quotient first rounds to 1 at 7.932197 and exceeds 1 further out, so x is held at that value
  with two selects (a minimum would replace a NaN): larger inputs return exactly 1 or -1.
  4.8 ulp at most.
- **bfloat16 and float16:** in float32, 0.5 ulp. On the CPU with the formula above; on the GPU
  with the library's float32 `tanh`, whose 128 ulp are 0.002 ulp of bfloat16.
- **float64:** -m / (m + 2) with m = expm1(-2 |x|), which loses nothing near 0. With
  -2 |x| = k ln 2 + r, m = 2^k (exp(r) - 1) + (2^k - 1), and exp(r) - 1 is r times a polynomial
  of degree 12. 2.6 ulp at most.

PyTorch's is closer in float32: 0.5 ulp on the CPU and 1.8 on the GPU (1.4 in float64).

The time of one call in µs (best of 300 rounds of 10), before and after:

| | Elements | Before | After | PyTorch |
| --- | ---: | ---: | ---: | ---: |
| CPU, float32 | 65,536 | 5.3 | 5.3 | |
| CPU, float32 | 1,000,000 | 24.5 | 24.6 | 236 |
| CPU, bfloat16 | 65,536 | 195 | 6.2 | |
| CPU, bfloat16 | 1,000,000 | 777 | 27 | 165 |
| CPU, float64 | 65,536 | 79 | 29 | |
| CPU, float64 | 1,000,000 | 313 | 119 | |
| GPU, float32 | 4,000,000 | 19.5 | 19.1 | 84 |
| GPU, float32 | 16,000,000 | 350 | 350 | 350 |
| GPU, bfloat16 | 4,000,000 | 12.5 | 12.1 | 11.7 |
| GPU, float64 | 65,536 | 14.6 | 19.0 | 14.0 |
| GPU, float64 | 4,000,000 | 480 | 758 | 452 |
| GPU, float64 | 16,000,000 | 1,886 | 2,995 | 1,991 |

Float64 on the GPU takes 1.5 times PyTorch's time; before, it was as fast and wrong from the
8th digit on.

### sigmoid

`sigmoid` was 1 / (1 + exp(-x)) with the standard library's `exp`. Against the same reference,
for inputs from -100 to 100 (-740 to 40 in float64) whose result is not subnormal:

| Library `exp` in `sigmoid` | Largest error | Also |
| -------------------------- | ------------: | ---- |
| CPU, float32 | 5.2 ulp | At -85; 2.1 within -9.5 to 9.5. A NaN returns 0. |
| CPU, bfloat16 | 2 ulp | A NaN returns 0. |
| CPU and GPU, float64 | 2.6 million ulp | At -706; 43,000 (4.8e-12 relative) at -11.8. A NaN returns 0. |
| GPU, float32 | 60 ulp | At -84.6; 12 at -11. The error grows with \|x\|. |
| GPU, bfloat16 | 2 ulp | |

On the CPU the library's `exp` returns infinity for a NaN, so `sigmoid` returned 0: a diverged
step looked like a layer of zeros.

Now:

- **float32 on the GPU:** Ember's `exp`: 2^k exp(r) with -x = k ln 2 + r, ln 2 in two parts so
  that k times the first is exact (with one part the error grows with \|k\|, as above), and
  the polynomial of Cephes' `expf` for exp(r). 2.4 ulp, the same as PyTorch on the CPU (3.0 on
  the GPU).
- **float32 on the CPU:** the library's `exp`, 5.2 ulp: Ember's is 4% slower there.
- **bfloat16 and float16:** in float32 with the library's `exp`, whose errors round away:
  0.5 ulp, and a third faster on the CPU than in 16 bits.
- **float64:** Ember's `exp` with the Taylor series to degree 13: 2.0 ulp, the same bits on
  both devices and the same error as PyTorch.
- **A NaN** is put back with a select on `x.eq(x)`. `x.ne(x)` does not find it: Mojo's `ne` is
  an ordered comparison, false for a NaN.

Where the exact result is subnormal (below -87.3 in float32, -708.4 in float64) the result is
0 at the latest from -88.4 and -709.8, as before and as in PyTorch.

The time of one call in µs, before and after:

| | Elements | Before | After | PyTorch |
| --- | ---: | ---: | ---: | ---: |
| CPU, float32 | 65,536 | 6.9 | 7.0 | 6.9 |
| CPU, float32 | 1,000,000 | 30.7 | 31.0 | 32.7 |
| CPU, bfloat16 | 65,536 | 14.2 | 9.5 | 9.5 |
| CPU, bfloat16 | 1,000,000 | 57.7 | 39.8 | 38.5 |
| CPU, float64 | 65,536 | 22.0 | 22.6 | 15.3 |
| CPU, float64 | 1,000,000 | 90.5 | 89.1 | 76.8 |
| GPU, float32 | 1,000,000 | 8.6 | 8.6 | |
| GPU, float32 | 4,000,000 | 18.9 | 20.9 | 86.7 |
| GPU, float32 | 16,000,000 | 349 | 349 | 352 |
| GPU, bfloat16 | 4,000,000 | 12.4 | 12.5 | 14.1 |
| GPU, float64 | 4,000,000 | 604 | 625 | 511 |
| GPU, float64 | 16,000,000 | 2,470 | 2,470 | 2,090 |

Float32 on the GPU is 10% slower at 4 million elements, where input and output just fit the
GPU's L2 cache and the kernel is not waiting for memory, and unchanged at the other sizes.

### log

A `map` formula can call the `log` of `std.math`. Against `log` in float64, rounded to
float32, over every 499th normal float32 value from the smallest to the largest:

| `log` in a formula | Largest error | Also |
| ------------------ | ------------: | ---- |
| Library, CPU | 0.87 ulp | It does not get faster with threads: see below. |
| Library, GPU | 40,407 ulp | At 1.000027. The result is right to an absolute 7e-8, so the error grows as the result approaches 0. A subnormal input returns -infinity. |
| `activation.log`, CPU and GPU | 0.76 ulp | |

`ember.kernels.cpu.activation.log` is Cephes' `logf` on SIMD vectors: x = 2^e m with m
between sqrt(1/2) and sqrt(2), a polynomial of degree 8 in m - 1, and e times ln(2) added
in two parts, the first with 9 bits, so that it is exact. A subnormal input has no exponent
field to read and is multiplied by 2^23 first. Selects at the end give -infinity for 0, a NaN
for a negative number, and keep infinity and NaNs. Float64 uses the library, and the 16-bit
types are computed in float32. `ember.compile` writes this function for `np.log`.

Microseconds for one `map` call with `log` alone, float32:

| | Elements | Library `log` | `activation.log` |
| --- | ---: | ---: | ---: |
| CPU, 1 thread | 65,536 | 17.7 | 16.0 |
| CPU, 1 thread | 262,144 | 72.5 | 65.4 |
| CPU, 2 tasks | 524,288 | 289 | 102 |
| CPU, 4 tasks | 1,048,576 | 291 | 103 |
| CPU, 8 tasks | 2,097,152 | 304 | 156 |
| GPU | 65,536 | 6.4 to 13.1 | 7.1 to 7.3 |
| GPU | 16,777,216 | 386 | 384 |

The library's `log` is vectorized on the CPU, 0.27 ns per element on one thread, but two
tasks take four times as long as one thread takes for half the elements. The library's
`exp` and `log1p` scale with the tasks (1,048,576 elements: 61 µs and 131 µs), so the cause
is in that `log`; it was not looked for. On the GPU both are bound by memory.

The CPU worker threads treat subnormal numbers as zero, also for the library's functions:
`log` of a subnormal number is -infinity in a loop that runs as tasks, and -87.3 on the
calling thread.

A second attempt, `log1p` as `log(u) x / (u - 1)` with u = 1 + x, was 2.3 ulp off. The
library's `log1p` is within 0.78 ulp on both devices and as fast, so formulas use it.

## Sum

`sum_all` adds all elements in two kernels and uses no atomics, so the result is the same on
every run.

1. Up to 1024 blocks of 256 threads go through the input in steps of the whole grid. Each block
   adds its threads' totals with `block.sum` (from `max.gpu.primitives.block`) and writes one
   Float64 partial sum.
2. One block adds the partial sums and writes the result in the tensor's type.

It accumulates in Float64 like the CPU `sum_all`, which adds blocks of 65,536 elements on
all cores and then the block sums in order. Adding every element in Float64 took 217 µs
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

The gradient of a bias in a training step has as many rows as the batch, so up to 2048 rows
one kernel does it: each block takes 32 columns, and its 8 warps each add every eighth row,
then add their 8 sums in shared memory in a fixed order. For a [256 x 128] gradient with cold
caches, that takes 6.4 µs, against 8.8 µs for the two kernels.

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
| `TILE_64` | 64 x 64 x 8 | 8 x 4 | 4 | Products that 64 x 64 tiles fill, but 128 x 128 do not. |
| `ROWS_32` | 32 x 64 x 8 | 8 x 4 | 3 | At most 32 rows. |
| `SMALL` | 32 x 32 x 16 | 4 x 4 | 4 | Small products, and K split up to chunks of 1024. |
| `SPLIT_64` | 64 x 64 x 16 | 8 x 4 | 4 | Few tiles and K up to 16384, split. |
| `MEDIUM` | 64 x 64 x 32 | 4 x 4 | 3 | Few tiles and longer K, split: 256 threads. |

K is split for two reasons: when the tiles leave multiprocessors idle, the splits give them
work, and when K is long, each split is a shorter sum, which loses less to rounding. A split
takes one of two forms:

- **Partial products.** Each split writes its product to a buffer and a second kernel adds
  them in a fixed order.
- **[Ordered slices](#ordered-slices).** Each slice adds its sums to C itself, one slice
  after the other, with no buffer and no second kernel.

Both give the same result at every run.

`_choose_async` picks the tile and the split by rules taken from two sweeps, measured in
cycles: 17 tiles times 1 to 16 splits on 24 shapes (the squares and long K below, and the
linear layers of the MNIST models at batch 64 and 256, forward and backward), and 6 tiles in
1 to 16 slices on 27 shapes with K from 1024 to 16384:

1. 128 x 128 tiles if they give each multiprocessor two blocks, or one block when K is at
   least 512. Larger tiles read A and B less often, but only pay when K is long: on a
   [256 x 3136] product with K = 128 they took 19% longer than 64 x 64. They never run in
   slices.
2. With at most 32 rows, 32 x 64 tiles if they fill the GPU; from K = 4096 in 2 ordered
   slices.
3. `TILE_64`, then `SMALL`, the first that gives each multiprocessor a block without
   covering more than a quarter beyond C. With a long K, 64 x 64 tiles in slices replace
   both:
    - `TILE_64` fills the GPU and K is at least 4096: ordered slices of 512 terms, at most
      16.
    - Only `SMALL` fills it and K is at least 1024: with 16 or more tiles of 64 x 64,
      ordered slices of 256 to 512 terms that give each multiprocessor 3 blocks (from
      K = 4096 only, if those tiles cover more than a quarter beyond C); with fewer tiles,
      partial products on `SPLIT_64`.
4. Otherwise, with K below 192, `SMALL` without a split: the sums of a split need a second
   kernel, about 2 µs, which costs more than it saves. With longer K, `SMALL` with K split for
   about 1.8 blocks per multiprocessor, in chunks of at least 64.
5. If those chunks would be longer than 1024, `SPLIT_64` for K up to 16384, and `MEDIUM`
   beyond, split for one block per multiprocessor.

The earlier rule took the tile that wastes the least area among those whose blocks, split,
fill the GPU. It was tuned on the squares, one linear layer and long K, and picked badly for
the other layers of a training step: 128 x 128 tiles split 24 times for a [256 x 128] product
with K = 784 (72,400 cycles, against 40,700 for cuBLAS), and 8 splits of K = 256 for its
weight gradient (73,400 against 24,600). On the 24 shapes the rules pick a tile and split at
most 6% slower than the best of the sweep; every shape is now at most 3.7% slower than cuBLAS
with cold caches and 2.6% with warm caches.

Elements that are not 4 bytes wide, and operands that cannot copy whole tiles, use the older
kernel, `_gemm_kernel`, which stages the next tile in registers (the `STAGED_*` tiles).

### Ordered slices

One sum per thread over a long K loses accuracy: every add rounds, and when the terms are
alike each add rounds the same way. Over K = 4096 equal terms the sum is off by 9 times as
much as sums of 512 terms added afterwards.

cuBLAS has no block sums in its kernel either. Its float32 kernels are CUTLASS's SIMT kernels
(`cutlass_80_simt_sgemm_128x128_8x4`, `128x64_8x5`, `64x64_8x5`, `128x32_8x5` in the
profiler), one sum per thread like Ember's, but with K in slices along the z axis of the
grid. The profiler shows 8 slices of 64 x 64 tiles for a [128 x 784] product with K = 4096,
9 of 128 x 64 for 512 x 512 with K = 4096, 3 for 1024 x 1024 x 1024, and a single one for
4096 x 4096 x 4096. Sums simulated in those slices give cuBLAS's results bit for bit. For a
small C the slices write partial products and `splitKreduce_kernel` adds them; otherwise the
slices of a tile add to C one after the other inside the product kernel (CUTLASS's serial
split-K).

Ember's ordered slices are that second form. With `ordered`, `_gemm_async_kernel` runs
slice s of each tile in plane s of the grid. Every tile of C has a lock: an int32 with the
number of the slice whose turn it is, in a buffer that the launch creates and fills with
zeros. A block that has its sums waits until the lock shows its slice, writes (slice 0) or
adds (the others) its sums to C, and stores the next number in the lock. Two details make
this correct on a GPU:

- The first-level caches of two multiprocessors are not coherent. A block could read C or
  the lock from its own cache, from before another block's write. Both loads bypass the
  cache (`ld.volatile` in the PTX).
- The writes to C must be visible before the next slice runs: a memory fence (`membar.gl`)
  comes before the store to the lock.

Without both, 8 slices lost updates within 40 rounds of one product. With either one the
test passed; both are kept. In a [captured step](#step-capture) the buffer of the locks
belongs to the graph, and each replay fills it again. The output writer of a convolution adds
the bias in its store, which every slice would repeat, so convolutions keep partial products
(`Output.SLICES`).

The largest error of a product, relative to its largest element, for equal elements and for
random ones in [0, 1):

| Product (float32) | One sum per thread | Now | cuBLAS |
| ----------------- | -----------------: | --: | -----: |
| `matmul_tn` 128 x 784 x 4096 | 3.4e-5, 2.8e-6 | 3.7e-6, 4.4e-7 | 3.7e-6, 4.4e-7 |
| 512 x 512 x 4096 | 3.4e-5, 2.6e-6 | 3.7e-6, 3.4e-7 | 3.7e-6, 3.5e-7 |
| 32 x 4096 x 4096 | 3.4e-5, 3.2e-6 | 8.1e-6, 1.5e-6 | 8.2e-6, 1.1e-6 |
| 1024 x 1024 x 1024 | 1.1e-5, 1.6e-6 | the same | 3.3e-6, 5.5e-7 |
| 1024 x 1024 x 8192 | 4.8e-5, 3.6e-6 | the same | 9e-8, 9.9e-7 |
| 2048 x 2048 x 16384 | 1.2e-4, 6.1e-6 | the same | 2.1e-5, 2.5e-6 |
| 4096 x 4096 x 4096 | 3.4e-5, 3.1e-6 | the same | 3.4e-5, 3.0e-6 |

Products on 128 x 128 tiles stay one sum per thread. That tile is bound by its arithmetic,
so slices only add blocks and took 16 to 34% longer; cuBLAS, which slices 1024 x 1024 x 1024
three times, takes 11% longer than Ember there. Block sums inside the kernel cost more still.
Both are in [what was tried](#what-was-tried-and-not-used).

The slices are also faster, since the small tiles they replace waited for memory with few
blocks per multiprocessor. Thousands of cycles with cold caches, before, now, and PyTorch:

| Product | Before | Now | PyTorch | Now against PyTorch |
| ------- | -----: | --: | ------: | ------------------: |
| `matmul_tn` 128 x 784, K = 1024 | 70.4 | 67.8 | 105.2 | -36% |
| K = 2048 | 132.0 | 109.4 | 108.3 | +1.0% |
| K = 4096 | 254.0 | 189.5 | 193.0 | -1.8% |
| K = 8192 | 498.9 | 346.4 | 358.2 | -3.3% |
| K = 16384 | 989.6 | 665.3 | 644.8 | +3.2% |
| 256 x 256, K = 4096 | 202.8 | 141.3 | 141.1 | +0.1% |
| K = 16384 | 782.9 | 486.2 | 425.9 | +14% |
| 512 x 512, K = 4096 | 497.0 | 460.1 | 425.4 | +8.2% |
| K = 8192 | 991.5 | 869.3 | 787.4 | +10% |
| `matmul_nt` 256 x 512, K = 2048 | 224.9 | 164.7 | 251.8 | -35% |
| 64 x 2048, K = 4096 | 336.4 | 256.7 | 284.6 | -9.8% |
| 128 x 640, K = 4096 | 301.6 | 170.0 | 197.3 | -14% |
| 200 x 300, K = 5000 | 223.4 | 203.7 | 246.3 | -17% |
| 32 x 4096, K = 4096 | 424.7 | 429.7 | 430.6 | -0.2% |
| 192 x 192, K = 1024 (partial products) | 49.1 | 39.7 | 52.9 | -25% |
| K = 4096 | 170.1 | 84.5 | 125.0 | -32% |
| 128 x 320, K = 4096 (partial products) | 200.1 | 93.1 | 154.8 | -40% |
| 150 x 250, K = 4096 (partial products) | 220.9 | 119.6 | 118.5 | +0.9% |

The products of the first sweep take the same cycles as before, within 2%. In wall time a
[128 x 784] product with K = 4096 went from 91 to 70 µs: the buffer of the locks and its
fill cost less than the slices save.

Still more than 5% behind cuBLAS: 512 x 512 from K = 2048 (7 to 10%) and 256 x 256 with
K = 16384. cuBLAS runs them on 128 x 64 tiles, a shape the `cp.async` kernel does not have
yet.

A slice that waits is not free. Its block keeps one thread polling the lock, and that thread
takes instruction slots from the warps of its multiprocessor that still work. When the
slices of a tile follow each other in time, as with many tiles and few multiprocessors, at
most one waits. When they all run at once, all but one wait: with fewer than 16 tiles of
64 x 64, partial products are up to 25% faster than ordered slices, and the rule uses them.

### Tensor cores (TF32)

After `set_float32_matmul_precision("high")`, float32 products of `Strided` operands, and
the forward pass of convolutions with at least 256 inputs per output, run on the tensor cores
instead (`tensor_core.mojo`), as PyTorch's do with the same setting. The
kernel keeps the pipeline above and replaces the inner product: each warp multiplies a part
of the block's tile with `mma.sync.m16n8k8` instructions in TF32 (`mma` from
`max.gpu.compute.mma`, compiled to `HMMA.1688.F32.TF32`). A lane holds 4 elements of A, 2 of
B and 4 of C per instruction, at positions the instruction fixes; the products are summed in
float32.

**Rounding.** The instruction reads only the top 19 bits of each input, so it truncates. Like
cuBLAS, Ember first rounds every fragment element to nearest: truncating makes every product a
little smaller in magnitude, and sums of thousands of them drift. On 300 x 200 x 1000 the
largest relative error fell from 7e-4 to 5e-5. From sm_90 on, `cvt.rn.tf32.f32` (ties to even)
is one instruction, `F2FP.TF32`, the one cuBLAS's kernels use; before sm_90 PTX has only
`cvt.rna` (ties away from zero). The first version used `cvt.rna` everywhere, and on sm_120
`ptxas` expands it to a compare, an add, a mask and a select of the infinities: a 64 x 64 tile
then issued 14.0 million instructions on 1024 x 1024 x 1024 against cuBLAS's 8.1 million, and
took 348,000 cycles instead of 293,000. Adding half a TF32 place to the bits and letting the
instruction truncate also rounds with one integer add, but the GPU's own NaN (all mantissa bits
set) then carries into the sign bit and reads as 0, so a NaN would vanish from the result.

**Shared memory.** A K-contiguous operand (A of `x @ W`, both operands of `x @ W.T`) is
stored row-major in shared memory, rows `bk + 4` long, copied 16 bytes (4 k) at a time, and
read with `ldmatrix`: one instruction gives a lane its whole A fragment, or the B fragments of
two n8 tiles, already in the registers the instruction takes. With rows 4 elements longer than
a multiple of 8, the 8 rows that one `ldmatrix` matrix reads start 4 banks apart and cover
all 32. The other operands stay k-major as in the SIMT kernel, with rows padded by 8 instead
of 4: lanes t = 0..3 read k rows t, which then lie 8 banks apart. In A, rows g and g + 8 of
each m16 tile are stored next to each other, so a lane loads both with one 8-byte load, and
the results are written to the matching rows. The partial tile at the end of K takes the next
stage of the ring like a whole one, and the shared memory is dynamic: 4 stages of the 128 x
128 tile need 70 to 82 KB, over the 48 KB a block can allocate statically.

**Fragments.** The fragments of the next k step are loaded while the instructions of the
current one run, and at the last k step of a tile the block waits for the next tile, so the
tensor cores do not wait for shared memory. On 4096 x 4096 they are busy 97% of the time.

**Tiles and split K.** `choose_mma` picks among five tiles (128 x 128 with 8 warps of
64 x 32; 64 x 64, 64 x 32, 32 x 64 and 32 x 32 with 4 warps), all with 4 stages and depth 16,
and splits K like the SIMT kernel: the chunks write partial products and `_add_partials` adds
them in a fixed order. Its rules come from a sweep of 6 tiles and 1 to 64 splits over the 24
shapes below and the 4096 squares with A or B transposed, timing both kernels of a split; the
picks are 0.4% slower than the best of the sweep on average. 128 x 128 tiles need K of at
least 512 and a block for every multiprocessor; with short K, smaller tiles that give 1.5
blocks per multiprocessor hide the latency of the few tiles each block copies. Below K = 256
nothing is split, as the second kernel costs more than it saves. Split shapes use 64 x 64
tiles when the chunks are at least 192 long, else 32 x 32.

**Speed.** Thousands of cycles for one product with TF32 on, PyTorch (cuBLAS with
`torch.set_float32_matmul_precision("high")`) in brackets; negative is faster. Split products
include the kernel that adds the partials.

| Product | Cold | Warm |
| ------- | ---: | ---: |
| 1024 x 1024 x 1024 | 292 (279), +4.8% | 291 (278), +4.6% |
| 4096 x 4096 x 4096 | 15864 (15624), +1.5% | 15866 (15622), +1.6% |
| 4096 x 4096 x 4096, A transposed | 15842 (15572), +1.7% | 15843 (15570), +1.8% |
| 4096 x 4096 x 4096, B transposed | 15653 (15557), +0.6% | 15650 (15557), +0.6% |
| `Linear` forward, 64 x 784 to 128 | 20.3 (21.6), -6.0% | 16.7 (22.2), -25% |
| its weight gradient | 10.7 (10.9), -1.8% | 9.8 (9.9), -1.0% |
| its input gradient | 11.9 (12.1), -1.7% | 10.3 (11.2), -8.0% |
| `Linear` forward, 256 x 784 to 128 | 28.4 (27.6), +2.9% | 24.6 (23.2), +6.0% |
| its weight gradient | 17.7 (18.1), -2.2% | 16.5 (17.0), -2.9% |
| its input gradient | 16.9 (18.7), -9.6% | 15.8 (17.5), -9.7% |
| `Linear` forward, 256 x 128 to 10 | 10.6 (16.5), -36% | 9.0 (15.5), -42% |
| its weight gradient | 15.7 (15.4), +1.9% | 13.7 (14.6), -6.2% |
| its input gradient | 8.2 (16.9), -52% | 7.0 (14.3), -51% |
| `Linear` forward, 64 x 128 to 10 | 10.5 (15.7), -33% | 9.1 (14.9), -39% |
| its weight gradient | 9.5 (15.1), -37% | 7.9 (13.8), -43% |
| its input gradient | 8.3 (15.9), -48% | 7.0 (13.9), -50% |
| `Linear` forward, 64 x 3136 to 128 | 35.3 (32.5), +8.6% | 29.5 (27.8), +6.1% |
| its weight gradient | 20.2 (21.7), -6.9% | 18.1 (19.9), -9.0% |
| its input gradient | 19.0 (21.3), -11% | 16.0 (18.2), -12% |
| `Linear` forward, 256 x 3136 to 128 | 56.4 (49.2), +15% | 48.3 (42.7), +13% |
| its weight gradient | 39.4 (47.0), -16% | 36.6 (45.1), -19% |
| its input gradient | 42.7 (50.6), -16% | 41.7 (49.5), -16% |
| `Linear` forward, 256 x 4096 to 4096 | 1090 (1057), +3.2% | 1090 (1056), +3.2% |
| its weight gradient | 1116 (1153), -3.2% | 1117 (1151), -2.9% |
| 16 x 144 times 144 x 50176 | 185 (209), -12% | 102 (178), -43% |
| 64 x 65536 times 65536 x 64 | 229 (229), +0.0% | 158 (165), -3.8% |

Two shapes take more than 5% longer than cuBLAS, cold and warm: the forward passes of 256 and
64 x 3136 to 128 (256 x 784 to 128 does too, warm only, by 6%). cuBLAS runs the same algorithm there (64 x 64 tiles, K split in 4, a
separate kernel for the partials), but with 6 stages instead of 4: its main kernel takes
41,000 cycles on the 256-row one against Ember's 46,000. Ember's 64 x 64 tile with 6 stages
fits once per multiprocessor and was 4% faster on that shape, within the noise of the others;
it is not used. On 1024 x 1024 x 1024, 64 blocks of 128 x 128 on 36 multiprocessors leave the
tensor pipe busy 81% of the time against cuBLAS's 85%.

**Convolutions.** With TF32 on, the forward pass of a convolution with at least 256 inputs per
output (channels x kernel) runs on the tensor-core kernel: `Im2col`, which copies its own
tiles, takes the padding of the k-major layout as a parameter. The other passes stay on the
float32 kernels, which are faster for them: in the input and weight gradients both operands
are gathered, and the copies bound the time; the tensor-core kernel took 1.2 to 2 times as
long. With few channels, K is too short for the 16-deep tiles. Thousands of cycles, PyTorch
(cuDNN with `torch.backends.cudnn.allow_tf32`) in brackets:

| Convolution (3 x 3, padding 1) | Pass | Cold | Warm |
| ------------------------------ | ---- | ---: | ---: |
| MNIST 1: 64 x 1 x 28 x 28 to 32 channels | forward | 49.5 (196.0), -75% | 48.8 (101.2), -52% |
|  | input gradient | 64.3 (128.4), -50% | 56.8 (119.6), -52% |
|  | weight gradient | 80.1 (133.9), -40% | 60.3 (64.3), -6.2% |
| MNIST 2: 64 x 32 x 14 x 14 to 64 | forward (TF32) | 124 (164), -24% | 118 (142), -17% |
|  | input gradient | 203 (279), -27% | 199 (166), +19% |
|  | weight gradient | 188 (177), +6.7% | 171 (174), -2.1% |
| SD19 1: 128 x 1 x 128 x 128 to 16 | forward | 1352 (3100), -56% | 1352 (3164), -57% |
|  | input gradient | 924 (1640), -44% | 891 (1652), -46% |
|  | weight gradient | 1478 (2760), -46% | 1470 (2836), -48% |
| SD19 2: 128 x 16 x 64 x 64 to 32 | forward | 1584 (2385), -34% | 1588 (2626), -40% |
|  | input gradient | 2723 (3278), -17% | 2718 (3289), -17% |
|  | weight gradient | 2194 (2226), -1.4% | 2201 (2313), -4.8% |
| SD19 3: 128 x 32 x 32 x 32 to 64 | forward (TF32) | 1084 (1478), -27% | 1082 (1694), -36% |
|  | input gradient | 1661 (1706), -2.6% | 1662 (1628), +2.1% |
|  | weight gradient | 1517 (1389), +9.2% | 1496 (1487), +0.6% |

The two TF32 forward passes take 13 to 14% less time than in float32. cuDNN's times include
its layout conversions and, in the forward pass, its separate bias kernel.

### Tensor cores (bfloat16)

`bfloat16` products run on the tensor cores whenever both operands' rows start on 16-byte
boundaries (lengths a multiple of 8), with no setting: `_gemm_mma16_kernel` in
`tensor_core.mojo`, `mma.sync.m16n8k16` with bfloat16 inputs and float32 sums
(`HMMA.16816.F32.BF16`). A lane holds 8 elements of A, 4 of B and 4 of C per instruction, and
every fragment, of either operand in either layout, comes from one `ldmatrix`: a k-major tile
is read with `ldmatrix.trans`, which hands each lane the same registers a k-contiguous tile
would. Rows of C stay in order. The float32 sums are rounded to bfloat16 once, also when the
product is added to C: `Output.store` takes the sums in float32, adds C to them, and rounds
the result. Rounding the product first and adding in bfloat16 changed 10% of the elements of
a 64 x 64 x 64 product added to a C of 10 times its size.

**Shared memory.** The tiles are stored without padding and swizzled: the 16-byte chunks of
a row are permuted by XOR with the low bits of the row (`_swz`), so the 8 rows one `ldmatrix`
matrix reads fall in all 32 banks. Unpadded, 4 stages of 64 x 64 tiles at depth 32 take 32 KB.
Each lane computes its `ldmatrix` addresses once, for all stages. The first version, with rows
padded by 16 bytes and the addresses computed per fragment, took 157,500 cycles on 1024 x 1024
x 1024 with the tensor pipe busy 85% of the time; this one takes 146,600 at 92.5%, cuBLAS
144,000 at 94.9%.

**Tiles.** The tiles are those of the TF32 kernel, but the depth of a stage is 32 instead of
16: a stage holds the same bytes. In a sweep of 7 tiles and 1 to 32 splits over the 20 shapes
whose sizes are multiples of 8, 128 x 128 tiles were never the fastest, so `choose_mma` skips
them, and keeps the TF32 rule for tiles that fill the GPU without a split.

The products that no tile fills have their own rules. A bfloat16 product takes half the time
of the TF32 one, so the kernel that adds the partial sums of a split, 5,000 cycles and more,
weighs twice as much. The first rules were the TF32 ones with half the blocks per
multiprocessor; a sweep of 4 tiles and 1 to 32 splits over 49 such shapes (K from 320 to
65536, 1 to 91 blocks of 32 x 32), cold and warm, showed their picks 13% (cold) and 19%
(warm) slower than the best on average. They split too early (128 x 128 x 512 in two: 16,300
cycles against 11,600 unsplit), and one of them, 64 x 64 tiles with a split, could never
apply: it asked for at least 1 block per multiprocessor after capping the split at 0.9. The
rules from that sweep:

- 32 x 32 tiles without a split while K is below 768 plus 48 per block of 32 x 32 (at most 64
  blocks count). A split pays by using idle multiprocessors, so the fewer a product leaves
  idle, the longer K must be: 32 x 512 x 1280 (16 blocks) is 6% faster unsplit, 128 x 64 x 1280
  (8 blocks) 11% faster in 4 chunks.
- Above that, from 16 blocks of 32 x 32 on, 64 x 32 tiles if they cover at most 4/3 of the
  rows, split for about 2.2 blocks per multiprocessor (80 on this card): 192 x 192 x 4096 takes
  38,200 cycles in 4 chunks, 48,700 on 32 x 32 tiles unsplit.
- Otherwise 32 x 32 tiles, split for about 1.8 blocks per multiprocessor (64).

The number of chunks is the power of 2 nearest to the target, at most 32, with chunks of at
least 256. The picks are 1.1% (cold) and 1.6% (warm) slower than the best of the sweep on
average, and 10% and 11% faster than the first rules'. That leaves out 64 x 64 x 65536 warm,
where 16 chunks took twice as long as 32 on the three smaller tiles (119,200 cycles against
60,000 on 32 x 32). 64 x 64 tiles with 4 chunks were
the fastest for two of the 49 shapes (160 x 160 x 5000 by 9%), which no rule covers.

**Other shapes.** A product whose operand rows do not start on 16-byte boundaries is widened:
both operands are cast to float32 and the float32 product runs in TF32, which holds every
bfloat16 value, so the result is the same as on the bfloat16 tensor cores. The float32 kernels
need rows of only 4 bytes, but are the kernel the TF32 setting selects. Only C's rows not
being aligned keeps the tensor cores, with C written element by element. Before, these shapes
ran on the register-staged SIMT kernel, 2 to 7 times slower than cuBLAS. The casts cost about
5,000 cycles each, which is most of the time of the small products that need them.

Convolutions are widened the same way, forward and backward: the gathers of the float32
kernels copy 4 bytes at a time with `cp.async`, which has no 2-byte form, so a 16-bit gather
could only be staged in registers. The forward pass with at least 256 inputs per output runs on
the TF32 tensor cores; the gradients run on the float32 kernels. The bias gradient sums the
16-bit output gradient directly.

**Speed.** Thousands of cycles for one bfloat16 product, PyTorch (cuBLAS in bfloat16) in
brackets; negative is faster.

| Product | Cold | Warm |
| ------- | ---: | ---: |
| 1024 x 1024 x 1024 | 147.6 (144.4), +2.2% | 146.9 (143.2), +2.6% |
| 4096 x 4096 x 4096 | 7722 (7628), +1.2% | 7721 (7625), +1.3% |
| 4096 x 4096 x 4096, A transposed | 7739 (7619), +1.6% | 7745 (7617), +1.7% |
| 4096 x 4096 x 4096, B transposed | 7634 (7591), +0.6% | 7633 (7588), +0.6% |
| `Linear` forward, 64 x 784 to 128 | 16.3 (16.6), -1.8% | 12.2 (15.4), -21% |
| its weight gradient | 9.4 (10.2), -7.8% | 9.1 (9.7), -6.2% |
| its input gradient | 9.5 (10.1), -5.9% | 8.8 (9.3), -5.4% |
| `Linear` forward, 256 x 784 to 128 | 17.3 (20.3), -15% | 14.7 (21.1), -30% |
| its weight gradient | 12.9 (21.5), -40% | 12.5 (20.7), -40% |
| its input gradient | 13.1 (17.4), -25% | 12.0 (16.9), -29% |
| `Linear` forward, 256 x 128 to 10 | 8.5 (16.1), -47% | 8.4 (15.9), -47% |
| its weight gradient (widened) | 31.8 (14.3), +122% | 30.8 (14.9), +107% |
| its input gradient (widened) | 24.8 (17.1), +45% | 24.5 (17.0), +44% |
| `Linear` forward, 64 x 128 to 10 | 8.3 (16.2), -49% | 8.1 (16.0), -49% |
| its weight gradient (widened) | 25.9 (8.7), +198% | 23.7 (8.7), +172% |
| its input gradient (widened) | 24.4 (18.4), +33% | 22.4 (18.6), +20% |
| `Linear` forward, 64 x 3136 to 128 | 23.6 (25.4), -7.1% | 18.1 (21.8), -17% |
| its weight gradient | 14.0 (17.4), -20% | 12.3 (16.6), -26% |
| its input gradient | 13.7 (15.9), -14% | 11.6 (14.7), -21% |
| `Linear` forward, 256 x 3136 to 128 | 33.9 (32.9), +3.0% | 30.4 (28.3), +7.4% |
| its weight gradient | 23.9 (39.4), -39% | 22.8 (38.2), -40% |
| its input gradient | 26.2 (38.3), -32% | 24.6 (37.4), -34% |
| `Linear` forward, 256 x 4096 to 4096 | 551 (507), +8.7% | 550 (508), +8.3% |
| its weight gradient | 526 (519), +1.3% | 519 (519), +0.0% |
| 16 x 144 times 144 x 50176 | 98.8 (105.3), -6.2% | 60.3 (79.9), -25% |
| 64 x 65536 times 65536 x 64 | 120.6 (122.9), -1.9% | 65.1 (97.7), -33% |

Six take more than 5% longer than cuBLAS. Four are the widened gradients of the 10-output
layers, whose three casts alone take about 15,000 cycles; a kernel that copies unaligned 16-bit
tiles through registers into the tensor cores would remove them, and is not written. The others
are the forward passes of 256 x 3136 to 128, warm only, and of 256 x 4096 to 4096, where the
best tile of the sweep, 32 x 64, was 1.5% faster than the 64 x 64 one chosen. The first was 16%
slower cold and warm on 32 x 64 tiles with K in 2 chunks; it now runs on 64 x 32 tiles with 4,
the fastest of the sweep cold and within 2% of it warm. The warm times of 64 x 65536 times
65536 x 64 varied from 65,000 to 105,000 cycles between runs, and cuBLAS's from 98,000 to
128,000. On 1024 x 1024 x 1024 Ember issues 3.6 million instructions against cuBLAS's 3.2
million, with the same number of `ldmatrix` and `mma`.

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

A warp's staging area is 1,056 elements of output gradient, 102 of input per channel and 288 of
sums per channel, and a block has 8 warps: 11,568 elements with 1 channel, 17,808 with 3. In
4-byte elements that is 46 to 71 KB of the 99 KB of shared memory a block may use. In float64
it is 93, 118 and 142 KB for 1, 2 and 3 channels, and the assembler refuses a kernel that
declares more than the limit. The channel count is known only when a program runs, so every
program with a float64 convolution contained the three kernels and none compiled, even one
that only ran on the CPU. Blocks of 8-byte elements have 4 warps (46 to 71 KB again), and
`test/training_gpu_test.mojo` runs float64 convolutions on both devices: they agree to 1e-15.

## Training on the GPU

A training step runs on the GPU when its layers are created there, e.g.
`Linear[F32](784, 128, device=Device.gpu())`: the weights are drawn on the CPU, from the same
random numbers as on the CPU, and copied. The tape allocates each gradient on the device of
its value, and each backward function dispatches on the device of its tensors. The kernels
that matrix products and convolutions do not cover are in `train.mojo`:

| Kernel | Used by |
| ------ | ------- |
| `add_rows` | The bias of `linear` and `add` with a row; `Linear.forward`. |
| `scale`, `fill_scaled` | Backward functions that scale by the gradient of a loss: `cross_entropy`, `mse`, `sum`, `mean`. |
| `axpy` | `SGD.step`. |
| `adam_count`, `adam_update` | `Adam.step`. |
| `cross_entropy` | The softmax cross-entropy and its gradient, one warp per row, labels in an `int32` tensor. |

None of them reads, on the host, a value that changes from step to step. The gradient of the
loss stays a one-element tensor on the GPU, and `scale` reads it when it runs. Adam keeps its
step count, and the bias corrections computed from it, in three Float64 values on the GPU:
`adam_count` advances them before the updates. So a step gives the same results run eagerly
or replayed from a capture, which `test/training_gpu_test.mojo` checks with SGD and Adam.

With the same start, the losses on the GPU match the CPU to 1e-6 over the steps of the tests,
and the weights to 3e-7.

## Step capture

A training step of the MNIST MLP launches 21 kernels; most take 2 to 10 µs, and each launch
costs the CPU about 6 µs. `capture(device, body)` runs the body of a step once, while the
GPU's context records its work into a CUDA graph instead of running it (`DeviceGraph.create`
and `DeviceGraphBuilder.recording_context()` in `max.gpu.host`). `StepGraph.replay()` then
submits the whole step with one call; the first replay runs the recorded step for the first
time.

Ember's operations do not know about the capture. While the body runs, `gpu_context`
returns the recording context instead of the GPU's own: every launch, copy and allocation goes
into the graph. A replay repeats that GPU work with the same addresses:

- Buffers allocated during the recording belong to the graph. Freed ones are not handed to
  other tensors afterwards, which a test confirmed: a buffer allocated and dropped during the
  recording kept its address free while new buffers were allocated between replays.
- The inputs are tensors created before the capture; `copy_from` overwrites them between
  replays. The loss is copied, inside the step, to a tensor created before too.
- The host code of the body, including the tape's bookkeeping, runs only once. What it
  decided is fixed: shapes, kernel choices, the learning rate passed to a kernel.
- Copies between the host and the GPU raise an error during the recording, since they would
  wait for the GPU: `to`, `cpu`, and `copy_from` with a host tensor.

Recording and instantiating a step takes about 2 ms. Milliseconds per step, with the loss
read on the host after each step, best of 3 rounds of 300 steps; wall times on this card vary
by up to 30% between runs:

| Model | Batch | Ember eager | Ember captured | PyTorch eager | PyTorch CUDA graph |
| ----- | ----: | ----------: | -------------: | ------------: | -----------------: |
| MLP 784-128-10 | 64 | 0.17 | 0.058 | 0.69 | 0.078 |
| | 256 | 0.18 | 0.073 to 0.093 | 0.56 | 0.090 to 0.121 |
| CNN of the MNIST experiment | 64 | 0.73 | 0.42 to 0.47 | 1.08 | 0.58 |
| | 256 | 1.79 | 1.60 to 1.68 | 2.35 | 2.15 |

Copying a new batch into the step's input tensors from the host adds 0.06 to 0.14 ms: each
`copy_from` from the host waits until the copy is done.

The MLP step at batch 256 first replayed 42% slower than PyTorch's graph. Its kernels took
114 µs against 98 µs for PyTorch's, almost all of the gap in the matrix products of the first
layer, whose tile choice had not been tuned on these shapes (see
[Tile sizes and split K](#tile-sizes-and-split-k)). With the new rules they take 68 µs.

## Mixed-precision training

`Tape[DType.bfloat16]` computes a step in bfloat16, as `torch.autocast` does: the model, its
gradients and the optimizer stay in float32. `Tape.param_cast` adds a float32 parameter as a
bfloat16 copy, rounded to nearest by a cast kernel queued on the stream; at the end of the
backward pass the bfloat16 gradient is widened and written, or added, to the parameter's
float32 gradient. Products and convolutions sum in float32, as do the reductions: `sum_rows`
(the bias gradient of `linear`), `channel_sums` (that of `conv2d`), and the softmax of the
cross-entropy. The tape is of one
type, so the casts happen as values enter it; in PyTorch, autocast picks a type per
operation, and keeps the softmax of the loss in float32. In Python, `Tape("bfloat16")` uses
`param_cast` for every parameter, and casts inputs and the values it returns.

The optimizers can also hold 16-bit parameters themselves (`SGD[DType.bfloat16]`): they then
keep a float32 master copy of each, update it, and round it into the parameter. Their state,
settings and Adam's moments are float32 for 16-bit parameters, as `beta2 = 0.999` rounds to
1 in bfloat16, which makes `1 - beta2` zero, and Adam's denominator, and its first step, NaN.

Milliseconds per captured step, same loop as in [Step capture](#step-capture) (no copy of a
new batch), PyTorch's float32 with TF32 off and its bfloat16 with `torch.autocast`, both CUDA
graphs:

| Model | Batch | Ember float32 | Ember bfloat16 | PyTorch float32 | PyTorch bfloat16 |
| ----- | ----: | ------------: | -------------: | --------------: | ---------------: |
| MLP 784-128-10 | 64 | 0.039 | 0.047 | 0.079 | 0.065 |
| | 256 | 0.051 | 0.052 | 0.077 | 0.066 |
| CNN of the MNIST experiment | 64 | 0.34 | 0.36 | 0.53 | 0.43 |
| | 256 | 1.42 | 1.32 | 2.10 | 1.23 |

The MLP is too small to gain from bfloat16: its step is bound by launches, and the casts add
some. The CNN at batch 256 gains 7%, and takes 7% longer than PyTorch's bfloat16 step: cuDNN
runs its convolutions in bfloat16, while Ember widens them and spends about 700,000 cycles a
step (16%) in about 40 casts. A profile of that step also showed the bias gradient of the
convolutions, `channel_sums`, at 475,000 cycles: it added in Float64, which a consumer GPU runs
at 1/64 of the float32 rate. Each thread now adds in float32 and the block in Float64: 315,000
cycles in float32 steps, and 260,000 in bfloat16 ones, which read 2 bytes per element. A thread
adds a chunk's images times a 256th of the plane, thousands of elements when there are many
channels, so it keeps the rounding error of every add in a second float32 sum (TwoSum) and
adds that at the end: the result is the Float64 sum rounded once. Without it the sums of
1024 x 256 x 28 x 28 equal elements were off by 3e-5, 530 units in the last place, and with
it the kernel takes 0.2 to 2.6% more cycles. On the CPU the same sums of 16-bit elements were
added in bfloat16, which stops growing at 256 times the size of its elements: 200,704 halves
came to 4,224 instead of 100,352. They are added in float32 now, as on the GPU, and so is
the rest of a 16-bit convolution on the CPU
([Long sums](matmul-design.md#long-sums)).

With the same start, 3 steps of the test network in bfloat16 give losses within 2% of float32,
and SGD weights within 0.02; captured and eager bfloat16 steps agree to 1e-6
(`test/training_gpu_test.mojo`). Adam moves a weight by up to the learning rate per step
whatever the size of its gradient, so its weights are compared by their mean difference: 0.0009
after the 3 steps, 6% of how far they moved, against 0.012 with the gradients of wrong labels.
`test/bfloat16_test.mojo` checks the products, vector products, channel sums and convolution
gradients of a batch on the CPU, every tape operation
in bfloat16 on both devices against float32 (within 2.5% of a tensor's largest element; 0.9% at
worst), and `SGD` and `Adam` on bfloat16 parameters, whose weights after 50 steps are those of
the float32 run, rounded.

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
| 1024 x 1024 x 1024 | 375 (417), -10% | 374 (418), -11% |
| 4096 x 4096 x 4096 | 21092 (21172), -0.4% | 21086 (21014), +0.3% |
| `Linear` forward, 64 x 784 to 128 | 20.3 (25.1), -19% | 17.7 (21.4), -17% |
| its weight gradient | 12.2 (11.9), +2.5% | 11.5 (11.4), +0.9% |
| its input gradient | 14.0 (22.0), -36% | 13.5 (18.9), -29% |
| `Linear` forward, 256 x 784 to 128 | 34.2 (39.8), -14% | 32.5 (32.6), -0.3% |
| its weight gradient | 23.7 (24.6), -3.7% | 22.6 (23.8), -5.0% |
| its input gradient | 23.5 (28.0), -16% | 22.5 (27.4), -18% |
| `Linear` forward, 256 x 128 to 10 | 12.7 (15.2), -16% | 12.5 (14.7), -15% |
| its weight gradient | 14.6 (40.5), -64% | 12.7 (29.9), -58% |
| its input gradient | 7.9 (17.0), -54% | 7.6 (16.3), -53% |
| `Linear` forward, 64 x 128 to 10 | 12.6 (14.9), -15% | 12.4 (15.0), -17% |
| its weight gradient | 9.3 (19.2), -52% | 9.4 (19.7), -52% |
| its input gradient | 7.8 (13.7), -43% | 7.6 (14.0), -46% |
| `Linear` forward, 64 x 3136 to 128 | 36.5 (46.5), -22% | 34.2 (47.2), -28% |
| its weight gradient | 19.8 (20.0), -1.0% | 19.3 (20.3), -4.9% |
| its input gradient | 23.8 (28.3), -16% | 23.2 (28.3), -18% |
| `Linear` forward, 256 x 3136 to 128 | 76.7 (100.8), -24% | 74.4 (99.9), -26% |
| its weight gradient | 50.5 (53.0), -4.7% | 50.5 (52.9), -4.5% |
| its input gradient | 53.1 (52.7), +0.8% | 52.9 (52.5), +0.8% |
| `Linear` forward, 256 x 4096 to 4096 | 1660 (2300), -28% | 1705 (2271), -25% |
| its weight gradient | 1431 (1391), +2.8% | 1429 (1393), +2.6% |
| 16 x 144 times 144 x 50176 | 197 (190), +3.7% | 177 (191), -7.8% |
| 64 x 65536 times 65536 x 64 | 234 (238), -1.3% | 184 (244), -25% |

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
| TF32 by adding half a place to the bits (`+ 0x1000`) and letting `mma` truncate | Free, but the GPU's NaN (all mantissa bits set) carries into the sign and reads as 0. Guarding it with integer min/max cost 3 to 8%; with a compare and select, much more. |
| Rounding to TF32 once in shared memory, per tile, instead of per fragment | Slower: another pass over the tile and a barrier. |
| Accumulators of the tensor-core kernel as `SIMD` vectors | 3.5 times the register moves and 50 more registers than scalars copied around each `mma`. |
| 16-byte loads of k-major A fragments | More register moves than two 8-byte loads. |
| Depth 32 with 64 x 64 warp tiles | Spilled registers. |
| Tensor-core tiles for 2 blocks per multiprocessor, or 6 stages | With padded rows, 6 stages of 64 x 64 do not fit twice in shared memory. On 1024 x 1024 x 1024 the 2-block tiles with 5 stages took 302,000 cycles and 6 stages at one block 374,000, against 293,000 for 128 x 128. A swizzled layout would fit 6 stages twice; it was not tried, as cuBLAS's 6-stage kernel keeps the tensor pipe only 4 points busier. |
| TF32 for the input and weight gradients of convolutions | 1.2 to 2 times the float32 kernels' time: both operands are gathered, element by element, and the copies bound the time. The forward pass with fewer than 256 inputs per output took up to 3.3 times as long. |
| Adding the split-K partials in the same kernel: the last block of a tile (counted with an atomic) sums them in split order | Deterministic and one launch less, but one block per tile does the whole sum while the others have finished: 33,000 cycles for the sum of 8 splits of a 256 x 128 tile against 8,000 for the separate kernel. |
| Block sums inside the unsplit float32 kernel: a second set of accumulators in registers, added into every 512 terms by a branch in the tile loop | Exactly cuBLAS's error, but 37% slower on 128 x 128 tiles (376,000 to 518,000 cycles on 1024 x 1024 x 1024, 21.5 to 29.4 million on 4096 x 4096), 13% on 64 x 64 and 8.5% on 32 x 32. The cost is there even when the branch is never taken: 128 + 128 sums do not fit in 255 registers, and with the branch in the loop ptxas orders the loads and the barrier differently. |
| The same with the totals in local memory and the tile loop nested in a loop over blocks | 42% and 34% slower on the two squares, 33% on 64 x 64 tiles, 21% on 32 x 32. |
| The same with the totals in registers, added in the outer loop | 14% slower on 1024 x 1024 x 1024, 18% on 64 x 64 tiles, 9% on 32 x 32: the outer loop adds 19 instructions per turn that every warp runs, to a tile loop of 340. |
| K in slices on 128 x 128 tiles, ordered or as partial products | The tile is bound by its arithmetic, not by waiting for memory, so slices only add blocks: 1024 x 1024 x 1024 took 447,000 to 471,000 cycles in 2 to 8 ordered slices against 377,000, K = 8192 took 3.43 million against 2.90, and 2048 x 2048 x 2048 3.14 against 2.92. Partial products cost 16 to 34%. |
| Ordered slices for products whose slices all run at the same time | The blocks of a tile finish together and all but one wait. A waiting block still runs its polling thread, which takes instruction slots from the warps that work: 64 x 64 with K = 65536 in 36 slices took 338,000 cycles against 233,000 with partial products, a [256 x 128] product with K = 3136 in 2 slices 101,000 against 80,000. Without the wait, which gives the slices no order, they took 222,000 and 72,000. A pause between the polls made it worse: 382,000 and 113,000 with 8 writes to local memory, 369,000 and 113,000 with 100 turns of arithmetic. |
| The direct weight-gradient kernel reading the output gradient straight from global memory | Each lane read its own channel's plane: 29% hits in L1, 25 to 35% slower than the GEMM. Staging the rows in shared memory made it 20 to 32% faster than the GEMM. |
| A cost model for the tile and split, fitted to the sweep (block waves, occupancy, chunk length, partial sums) | Its best fit still picked tiles up to 3.4 times slower than the best on some shapes. Rules by tile count and chunk length came within 6%. |
| 64 x 64 tiles with K = 65536 split 64 times | 285,000 cycles, against 228,000 for the 256-thread 64 x 64 tile split 36 times. |
| bfloat16 tiles with 6 stages, swizzled to fit two blocks per multiprocessor as cuBLAS's | 154,800 cycles on 1024 x 1024 x 1024 against 147,100 with 4 stages, and slower on the other shapes of the sweep. |
| Separate copy code for whole bfloat16 tiles (no bounds checks) and the last partial tile | 0.8 million fewer instructions on 1024 x 1024 x 1024, but 115 registers instead of 96 and 1% more cycles. |
| bfloat16 products on unaligned rows in the register-staged SIMT kernel, with K split as for float32 | One or two blocks for the 10-output layers of the MNIST models: 2 to 7 times cuBLAS's time. Widening to float32 TF32 brings the forward passes to half of cuBLAS's time. |
| `tanh` as -m / (m + 2) with the library's `expm1` | 2.5 ulp in both types, but 5 times slower in float32 on the CPU (2.2 against 0.40 µs for 4,096 elements) and 1,549 µs for 4 million float64 on the GPU, where the library's `expm1` alone takes 1,436. Ember's own `expm1` takes 758. |
| Float64 `tanh` from `exp(-2 \|x\|)`, with a quotient of polynomials below 0.5 | The library's float64 `exp` is up to 43,000 ulp off, the result 3,900. With an exact `exp` of Ember's own it was 2.7 ulp but slower than the `expm1` form (970 against 762 µs for 4 million on the GPU). |
| Float32 `tanh` returning 1 through a select on \|x\| ≥ 7.905, or x held at 9 and the result at 1 | 5% and 11% slower on the CPU for 65,536 elements. Holding x where the quotient first rounds to 1 costs nothing. A separate branch for tiny x cost 5%; one shared leading coefficient gives the same result. |
| bfloat16 `tanh` on the GPU with the float32 formula | 14.4 µs for 4 million elements against 12.0 with the library's float32 `tanh`, with the same 0.5 ulp. |
| `sigmoid` as t / (1 + t) or 1 / (1 + t) with t = exp(-\|x\|), scaled in two steps so that subnormal results are exact | 35 to 60% slower than the library's `exp` on the CPU in float32 and float64, 22 to 26% on the GPU in float64. One clamped `exp` is within 4%. |
| Ember's float32 `exp` for `sigmoid` on the CPU, and for bfloat16 on the GPU | 4% slower than the library's on the CPU (7.2 against 6.95 µs for 65,536). bfloat16 on the GPU: 16.5 against 12.2 µs for 4 million, with the same 0.5 ulp. |
