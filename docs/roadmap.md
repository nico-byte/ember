# Roadmap

Ember has a tape-based autograd, [built in six stages](autograd/stages.md). This page lists the
work since then and what comes next: a GPU backend.

## Done since autograd: convolutions and memory

Ember gained `conv2d`, `max_pool2d` and two CNN experiments, then cut the memory of a step and
sped up the convolution. The numbers are for one machine (8-core Ryzen 7 9850X3D, WSL2).

| Work | Result |
| ---- | ------ |
| Byte images, converted per batch; NumPy views instead of copies | SD19 MLP: 1.4 GB process memory, against 1.7 GB for PyTorch. |
| Conv split by images across cores, each core in 1 MB chunks | MNIST CNN: 9.1 s to 4.4 s per epoch. |
| The backward pass frees values and gradients after their last use; `retain`, `shape`, `peak_bytes` | SD19 CNN, batch 128: the tape peak fell from 1.09 GB to 545 MB. |
| `relu_` overwrites its input | Peak 411 MB. |
| Elementwise backward functions reuse the output gradient (`take_grad`) | Peak 335 MB, set by the last pooling layer. Process memory 1.60 GB, against 2.07 GB for PyTorch. |
| im2col and col2im as one shifted copy of the plane; one pass for all conv gradients | MNIST CNN: 4.25 s to 3.46 s per epoch, against 3.12 s for PyTorch. |

Buffer reuse across steps was measured and dropped: Mojo's allocator already reuses the
memory, so a step has almost no page faults, and the kernel's share of the CPU time is 2 to 5 %.

## Done: CPU scaling

| Work | Result |
| ---- | ------ |
| Inference benchmark: `benchmark_inference.mojo` and `.py`, median µs per layer at any batch (`-D BATCH=n`) | Batch 1: MNIST CNN 70 µs against 80–112 µs for PyTorch, SD19 CNN 450 µs against 490–620 µs. |
| Elementwise loops, `gather` and the conv split use the physical cores | A parallel region with 15 workers cost 300 µs even when empty, with 8 about 5–30 µs. SD19 batch 64: `relu3` 387 to 115 µs, `pool1` 701 to 323 µs. |
| Linear layers with 1 to 4 rows use dot products split by columns, not the GEMM | Batch 1: `fc1` 66 to 11 µs (MNIST), 381 to 61 µs (SD19). |
| Conv splits each image into bands of output rows when the batch has fewer images than cores, or when one image's im2col buffer is larger than 1 MB | Batch-1 conv uses all cores; SD19 `conv2` 210 to 124 µs. The scratch memory of a core no longer grows with the image. |
| Tensors of 2 MiB or more ask Linux for transparent huge pages | The SD19 forward at batch 64 took 15.6–22.5 ms, depending on how many page faults the heap layout caused (80,000 to 1,000,000). Now 13.3–17 ms with about 6,000. A cache of freed buffers was slower (18.2 ms) and held 40 MB more. |
| The trainers memory-map their image files (`mmap_mode="r"`) | The page cache holds the images, so the system can reclaim them and a dataset larger than the RAM trains. |
| `sum` adds blocks of 65,536 elements on all cores, each with four Float64 vectors, and then the block sums in order | One Float64 loop took 7.2 ms for 16.8 million float32 elements and 440 µs for 1 million: each addition waited for the one before. Now 130 µs and 29 µs. The blocks do not depend on the core count, so neither does the result. Threads start from 1 million elements per task: below that one thread is faster. |
| `x ** 0.5` and `Tensor.sqrt()` run the square root, `x ** 2` a product | The general power takes 10 ns per element on the CPU: 653 µs for 65,536 elements, against 3.5 µs for the root. PyTorch makes the same exchange. On the GPU the power was no slower. |
| `log` for formulas (`ember.kernels.cpu.activation.log`), within 0.76 ulp | The library's float32 `log` does not get faster with threads on the CPU (524,288 elements: 289 µs, against 102 µs), and on the GPU it is 40,000 ulp off next to 1. [Measurements](performance/gpu-kernels.md#log). |
| The gradient below `sum` and `mean` stays one number (`Tape.accumulate_uniform`); `map` reads it as a scalar | `sum(gelu(x))` forward and backward for 16.8 million elements: 1,295 µs to 855 µs on the GPU, where PyTorch takes 859 µs, and 13.2 ms to 2.9 ms on the CPU together with the faster `sum`. The backward pass no longer writes and reads 64 MB of equal elements. |
| NumPy views check the array's type through `__array_interface__` | `str(array.dtype)` is Python code in NumPy and took 2.5 µs of each view. `ember.tanh` of 64 elements from Python: 7.9 µs to 3.1 µs. |

Two planned steps turned out differently:

- **Conv initialization.** The SD19 CNN's first epoch had a loss of 0.49 against 0.33 for
  PyTorch. Started from the same weights on the same batches, Ember and PyTorch give the
  same loss to four digits for the first steps, and the running mean after 300 steps
  differs by 0.0003. The gap comes from the random initial weights: at this learning rate
  the first steps spike (a loss of 40 at step 2), and how large the spikes get depends on
  the draw.
- **Thread pool.** Workers that spin between parallel regions need to call a region's
  closure from a thread that already exists. Mojo 1.2 cannot turn a closure into a runtime
  function pointer ("capturing closures cannot be materialized as runtime values"), so
  this waits for the language. `parallelize` costs 5–30 µs per region on 8 cores, which
  keeps small layers such as the MNIST ReLUs at batch 64 2.7 to 4 times slower than
  PyTorch's.

## Now: a GPU backend

A GPU backend can keep most of the tape and none of the CPU kernels.

| Part | On the GPU |
| ---- | ---------- |
| Tape, `keeps`, freeing in the backward pass, `relu_`, `take_grad`, `peak_bytes` | Kept. GPU memory is scarcer than RAM, so the freeing matters more. |
| Byte images converted per batch | Kept. Copying bytes moves 4 times less data over PCIe than float32. |
| The same graph at every step | Lets a step be captured once and replayed, which removes the launch cost of each kernel. It does on the GPU what a CPU thread pool would do. |
| im2col, the cache-tuned GEMM, the split across cores and bands | Not used. GPU kernels are new code. |

The steps:

1. **A tensor that knows its device.** Started. A tensor's shared buffer records its `Device`,
   so views and slices keep it. `Tensor.to(device)`, `.cpu()` and `.gpu()` copy explicitly,
   and `Tensor.zeros(shape, device)`, `fill` and `copy()` work on the GPU. Host code reads
   memory only through `unsafe_ptr()` and a few accessors, which stop the process with a
   message for a GPU tensor; on the CPU the check costs nothing measurable. Ember compiles
   its GPU code only when Mojo finds a GPU, so it still builds on machines without one.
   Tested on an RTX 5060 Ti (`sm_120`). Left: operations that dispatch by device and raise
   an error, instead of stopping, for a device they do not support.
2. **A caching allocator.** GPU allocation is slow, so freed buffers go back to a pool. GPU
   kernels run asynchronously, so a buffer goes back only after the kernels that use it are
   done.
3. **Elementwise kernels, reductions and pooling.** Simple and memory-bound; a first test of
   the device dispatch. Elementwise kernels are in (`ember.kernels.gpu.elementwise`): the
   tensor operators (`+ - * / **`, with a tensor or a scalar), `relu`, `relu_`,
   `relu_backward`, `sigmoid` and `tanh` run on the device of their input. They apply the
   CPU's SIMD formulas, 4 elements per thread, and agree with the CPU to 2.5e-6 relative
   (`**`) or better. On the RTX 5060 Ti a large `add` moves 340-350 GB/s, 78 % of the
   memory's 448 GB/s; a small one costs about 15 µs, mostly allocating the output, which
   step 2 addresses. Tensors on two devices, or a failed launch, stop the process: these
   operators cannot raise.

   Reductions and pooling are in too. `ember.ops.sum` (accumulated in Float64) and `sum_rows`
   (the bias gradient) run on either device, and so do `max_pool2d` and
   `max_pool2d_backward`, which raise an error for inputs on two devices. None uses atomics,
   so each result is the same on every run. Pooling matches the CPU exactly, ties included;
   `sum_rows` adds the rows in chunks, so it differs from the CPU by rounding (1.2e-5
   relative over 131,072 rows). On SD19-sized inputs (64 x 16 x 128 x 128):

   | Operation | CPU | GPU | GPU bandwidth |
   | --------- | --: | --: | ------------: |
   | `max_pool2d` | 341 µs | 187 µs | 450 GB/s |
   | `max_pool2d_backward` | 2207 µs | 408 µs | 370 GB/s |
   | `sum` | 130 µs | 172 µs | 390 GB/s |
   | `sum_rows`, 131,072 x 128 | 731 µs | 190 µs | 353 GB/s |

   Against PyTorch 2.15 (CUDA 13.2) on the same card: elementwise operations, `sum` and
   `sum_rows` run within 3% of it, and max pooling is 1.7x faster forward and 1.8x
   backward. Elementwise kernels use 16-byte loads when every pointer is 16-byte aligned,
   as new buffers are; misaligned views fall back to 4-byte loads.

   [How the GPU kernels work](performance/gpu-kernels.md) describes them in detail.

   Step 3 is complete for these operations. The tape, the layers and the optimizers still
   read host memory: they run on the GPU once the matmul and convolution of step 4 do.
4. **Matmul and convolution, as structured kernels.** Modular's
   [Structured Mojo Kernels](https://www.modular.com/blog/structured-mojo-kernels-part-1-peak-performance-half-the-code)
   series (four parts, March to April 2026) splits a GPU kernel into three parts with fixed
   interfaces:
   [TileIO, TilePipeline and TileOp](https://www.modular.com/blog/structured-mojo-kernels-part-2-the-three-pillars).
   TileIO moves tiles from memory to shared memory, TilePipeline synchronizes the producers
   and consumers of a tile, and TileOp runs the matrix instructions. A convolution is then a
   matmul with a different loader, which computes the im2col addresses while it loads, so the
   im2col matrix is never written to memory: about 130 new lines instead of a separate kernel of
   about 870 ([part 3](https://www.modular.com/blog/structured-mojo-kernels-part-3-composition-in-practice)).
   Part 4 recommends starting with
   [a portable kernel and specializing it](https://www.modular.com/blog/structured-mojo-kernels-part-4-portability-and-the-road-ahead)
   for each GPU family. Ember follows the same order: first a portable kernel with the same
   three-part split, then specialized parts where a profile shows the need.

   Status: `matmul` and the three passes of `conv2d` run on the GPU with Ember's own float32
   SIMT kernels. One tiled kernel serves both: operand types say where each element is (the
   copies, TileIO), a `cp.async` pipeline of 2 to 6 stages overlaps them with the
   multiplications (TilePipeline), and each thread multiplies an 8 x 16 or smaller block of
   results (TileOp). Convolutions with 1 to 4 input channels use direct kernels for the passes
   whose products have too few rows or columns. On an RTX 5060 Ti the measured matrix products
   take at most 5.1% longer than cuBLAS (with TF32 off), and the measured convolution passes at
   most 1.1% longer than cuDNN, most of them 20 to 55% less;
   [How the GPU kernels work](performance/gpu-kernels.md#matrix-product) has the numbers.
   With `set_float32_matmul_precision("high")`, float32 matrix products run on tensor cores in
   TF32 (Ember's own `mma.sync` kernel, `tensor_core.mojo`): 4096 x 4096 x 4096 takes 25% less
   time than in float32, within 2% of cuBLAS with TF32; of 26 measured products, two take 6 to
   15% longer than cuBLAS, a third 6% with warm caches only, the rest at most 5% longer or less. Convolution forward passes with
   at least 256 inputs per output use it too, 13 to 14% faster than in float32; the other
   passes stay in float32, which is faster for them and mostly faster than cuDNN with TF32.
   [Tensor cores](performance/gpu-kernels.md#tensor-cores-tf32) has the numbers.
   bfloat16 products run on tensor cores too (`mma.sync.m16n8k16`, float32 sums), within 3% of
   cuBLAS in bfloat16 on the large squares; products with unaligned rows and convolutions are
   widened to float32 and run in TF32, which holds bfloat16 exactly.
   `Tape[DType.bfloat16]` with `param_cast` (Python: `Tape("bfloat16")`) trains in bfloat16
   with float32 parameters and optimizers, as `torch.autocast`; a captured MNIST CNN step at
   batch 256 then takes 7% less time than in float32 and 7% more than PyTorch's.
   [Tensor cores (bfloat16)](performance/gpu-kernels.md#tensor-cores-bfloat16) and
   [Mixed-precision training](performance/gpu-kernels.md#mixed-precision-training) have the
   numbers. Not yet written: bfloat16 convolutions on the tensor cores, which need 2-byte
   gathers staged through registers.
5. **Step capture**: done. Every operation of a training step runs on the GPU, including the
   loss and the optimizers, and `capture` records a step as a CUDA graph to replay. Captured
   steps of the MNIST MLP and CNN run as fast as PyTorch's CUDA graphs or up to a quarter faster;
   [Step capture](performance/gpu-kernels.md#step-capture) has the numbers.

Limits of the series for Ember:

- The results are for data-center GPUs: NVIDIA Blackwell (B200), and AMD MI300X and MI355X.
  The series gives no AMD speed numbers and nothing for consumer GPUs or for CPUs.
- The posts call TileIO, TilePipeline and TileOp "pattern names, not library APIs". The
  structs that implement them are in Modular's open-source kernel library. The posts do not
  say whether those structs are a stable interface. Ember copies the split, not the structs,
  unless they become a stable API.
- Attention is future work there; Ember needs no attention yet.

## Not planned

- Higher-order derivatives.
- In-place changes to recorded values. This is a rule; there is no version counter. `relu_`
  refuses a value that a backward function reads.
- Hooks.
- A fused SGD update in the weight-gradient GEMM. It is faster, but only for plain SGD, and it
  goes around the `Optimizer` interface. All optimizers get the gradient.
- Buffer reuse across steps: the allocator already does it (see above).

## Known limits

- Elementwise operators do not broadcast and do not check shapes.
- `copy()`, `reshape()` and the elementwise operators do not support strided views.
- Only stride-1 convolutions that keep the image size use the fast im2col.
- On the GPU, the elementwise operations, `sum`, `sum_rows`, max pooling, `matmul`,
  `conv2d`, every operation of the tape, `cross_entropy`, SGD and Adam run; the others, such
  as `gather_rows`, stop the process with a message. Only float types were tested, and the
  fast matrix and convolution kernels need 4-byte elements (float32): other types use the
  slower kernel that stages tiles in registers.
- A captured step fixes what its host code decided at the capture: the shapes, the learning
  rate, and which parameters get a gradient. A different batch size needs its own capture.
- On the GPU, a float32 product on 128 x 128 tiles (1024 x 1024 and larger) is one sum per
  thread over all of K: 1024 x 1024 x 1024 of equal elements is off by 1.1e-5, 3 times
  cuBLAS's error. Smaller products with a long K run in
  [slices](performance/gpu-kernels.md#ordered-slices).
- `map` takes at most eight values and writes one tensor: a step that updates three tensors
  is three passes. On the tape it takes one to three inputs in Mojo, and up to seven
  arrays and numbers through `ember.compile` in Python.
- A formula of `ember.compile` has one output, does not broadcast and contains no
  reduction. Each formula compiles for about 5 s at its first call on a machine.
- The gradient that a formula gives a parameter is computed into a new tensor and copied
  into the parameter's buffer, one pass more than for another value. The layers write
  theirs in place.
- A loop of fewer than 262,144 elements runs on one thread, whatever the formula costs:
  the focal loss terms take 44 µs for 65,536 elements, against 23 µs under
  `torch.compile`.
