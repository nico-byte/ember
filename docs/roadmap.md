# Roadmap

Ember has a tape-based autograd, [built in six stages](autograd/stages.md). This page lists the
work since then and what comes next: CPU scaling, then a GPU backend.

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

## Next: CPU scaling

The rest of the MNIST gap is in starting parallel work, not in the arithmetic. Mojo's
`parallelize` wakes its workers one after another, about 11 µs each, so the last of 8 starts
about 100 µs late, and each core runs about 30 % slower in these short regions than alone.
Two limits of the convolution matter more on other machines and for inference.

| Step | Contents | Complete when |
| ---- | -------- | ------------- |
| 1. Split images too | Conv splits each image's output positions into chunks, as well as the batch. Batch 1 uses all cores. A core's scratch memory stays at 1 MB for any image size; now one 224 x 224 image with 64 channels needs about 128 MB per core. | Batch-1 conv uses all cores, and scratch memory does not grow with the image. |
| 2. Inference benchmark | Batch-1 forward latency of both CNNs against PyTorch. | The gap is measured, by operation. |
| 3. Thread pool | Workers that stay on their cores and spin for a short time between parallel regions, as OpenMP's do. `MODULAR_THREAD_BUSY_WAIT_US` does this for the runtime's pool, but it made the MNIST CNN 10 % faster and the SD19 CNN 10 % slower, and doubled the CPU time. | Starting a region costs a few µs. Neither CNN is slower. |
| 4. Memory-mapped datasets | Open the image files with NumPy's `mmap_mode="r"`. | A dataset larger than the RAM trains. SD19 needs about 1 GB less resident memory. |
| 5. Conv initialization | Ember's CNNs learn slower in the first epoch (SD19 loss 0.49 against 0.33). The gradients match torch, so the initialization is the first suspect. | The first epoch matches PyTorch. |

The thread pool helps the CPU only. With a GPU, one host thread launches kernels and does not
wait for them.

## Later: a GPU backend

A GPU backend can keep most of the tape and none of the CPU kernels.

| Part | On the GPU |
| ---- | ---------- |
| Tape, `keeps`, freeing in the backward pass, `relu_`, `take_grad`, `peak_bytes` | Kept. GPU memory is scarcer than RAM, so the freeing matters more. |
| Byte images converted per batch | Kept. Copying bytes moves 4 times less data over PCIe than float32. |
| The same graph at every step | Lets a step be captured once and replayed, which removes the launch cost of each kernel. This is the GPU counterpart of the thread pool. |
| im2col, the cache-tuned GEMM, the split across cores, the thread pool | Not used. GPU kernels are new code. |

The steps:

1. **A tensor that knows its device.** The tensor holds a host pointer, and every kernel reads
   it directly. Tensors need a device, operations need to dispatch by device, and copies
   between host and device need to be explicit. This is the largest change. It is cheaper
   before more CPU kernels are written against host pointers.
2. **A caching allocator.** GPU allocation is slow, so freed buffers go back to a pool. GPU
   kernels run asynchronously, so a buffer goes back only after the kernels that use it are
   done.
3. **Elementwise kernels, reductions and pooling.** Simple and memory-bound; a first test of
   the device dispatch.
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
5. **Step capture**, after the operations work.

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
- Hooks, and Python bindings for the tape.
- A fused SGD update in the weight-gradient GEMM. It is faster, but only for plain SGD, and it
  goes around the `Optimizer` interface. All optimizers get the gradient.
- Buffer reuse across steps: the allocator already does it (see above).

## Known limits

- Elementwise operators do not broadcast and do not check shapes.
- `copy()`, `reshape()` and the elementwise operators do not support strided views.
- Conv splits the work by images only: batch 1 uses one core, and a large image needs a large
  scratch buffer on each core. Only stride-1 convolutions that keep the image size use the
  fast im2col.
- Only CPU. Only float types were tested.
