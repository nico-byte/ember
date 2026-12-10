# How the GPU kernels work

Ember's GPU kernels are its own Mojo code. They use the low-level GPU API that ships with Mojo
(`max.gpu`: launches, thread indices, block primitives), but not Modular's kernel libraries
(`max.algorithm`, `linalg`, `nn`), so every kernel can be read and tuned here. Matmul and
convolution, when they come (step 4 of the [roadmap](../roadmap.md)), will be written the same
way.

All numbers on this page are from an NVIDIA RTX 5060 Ti (Blackwell, sm_120, 16 GB, 448 GB/s)
under WSL 2, with Mojo 1.2 and PyTorch 2.15 (CUDA 13.2).

| File | Contents |
| ---- | -------- |
| [`ember/tensor/device.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/device.mojo) | `Device`: `cpu` or `gpu:i`, and `gpu_count()`. |
| [`ember/tensor/_gpu.mojo`](https://github.com/nico-byte/ember/blob/master/ember/tensor/_gpu.mojo) | One shared `DeviceContext` per GPU. |
| [`ember/kernels/gpu/elementwise.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/elementwise.mojo) | Unary, binary and tensor-scalar kernels. |
| [`ember/kernels/gpu/reduce.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/reduce.mojo) | `sum_all` and `sum_rows`. |
| [`ember/kernels/gpu/pool.mojo`](https://github.com/nico-byte/ember/blob/master/ember/kernels/gpu/pool.mojo) | Max pooling, forward and backward. |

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

## What was tried and not used

| Idea | Result |
| ---- | ------ |
| `elementwise` from `max.algorithm`, as the Mojo documentation shows it | As fast as Ember's kernels on large tensors and slightly faster on small ones, but it is Modular's kernel, not Ember's: not used, so the kernels stay under Ember's control. |
| `load[read_only=True]` from `max.gpu.memory` | On a single float32 it produces PTX that `ptxas` rejects. On 16-byte loads it compiles to the same plain `ld.global` as before, not the read-only `ld.global.nc`. |
| `eviction_policy=CacheEviction.EVICT_FIRST` on loads | No measurable change on a 16.8-million-element add. |
| 144 to 4096 blocks in the first pass of `sum` | No measurable change. |
| Compiling each kernel once with `compile_function` | Not expressible in Mojo 1.2; see [above](#why-the-compiled-kernels-are-not-cached-by-ember). |
