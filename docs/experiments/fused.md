# Fused formulas

[`experiments/fused/fused.mojo`](https://github.com/nico-byte/ember/blob/master/experiments/fused/fused.mojo)
times formulas that a model or a training loop computes for every element: activations, loss
terms, a normalization and an optimizer step. Each is written twice. As tensor operators it
runs one loop, and writes one temporary tensor, for each operator. As a
[`map`](../guide/tensors.md#a-formula-in-one-pass) call it runs one loop, or one GPU kernel.

[`fused_torch.py`](https://github.com/nico-byte/ember/blob/master/experiments/fused/fused_torch.py)
times the same formulas in PyTorch: as operators, as the built-in function where PyTorch has
one, and as the operators through `torch.compile`, which fuses them when the program runs.

## The formulas

| Formula | Reads | Per element |
| ------- | ----- | ----------- |
| GELU, tanh form | 1 tensor | `0.5 x (1 + tanh(0.798 (x + 0.0447 x³)))` |
| SiLU | 1 tensor | `x sigmoid(x)` |
| Mish | 1 tensor | `x tanh(log(1 + eˣ))`, computed as `x u / (u + 2)` with `u = eˣ (eˣ + 2)` |
| Squareplus | 1 tensor, 1 scalar | `(x + sqrt(x² + b)) / 2` |
| Huber loss terms | 2 tensors, 1 scalar | `d² / 2` if `d < delta`, else `delta (d - delta / 2)`, with `d = abs(p - t)` |
| Focal loss terms | 2 tensors, 1 scalar | `alpha_t (1 - p_t)² ce` from a logit and a target: a sigmoid, an `exp` and a `log` |
| Normalization | 5 tensors, 1 scalar | `(x - mean) / sqrt(variance + eps) * gamma + beta` |
| AdamW step | 4 tensors, 5 scalars | Both moments and the parameters, in place: three formulas |
| GELU with gradient | 1 tensor | The forward and the backward pass of `sum(gelu(x))` on the tape |

The scalars (`b`, `delta`, `alpha`, `eps`, the learning rate) are variables of the program,
not constants of the formula: `map` passes them to the loop. A formula in Mojo:

```mojo
def huber[
    w: Int
](p: SIMD[F32, w], t: SIMD[F32, w], delta: SIMD[F32, w]) -> SIMD[F32, w]:
    var d = abs(p - t)
    return d.lt(delta).select(0.5 * d * d, delta * (d - 0.5 * delta))


var losses = map[huber](predictions, targets, delta)
```

Ember's operators cannot express Mish, the Huber terms or the focal terms: it has no `exp`,
`log`, `abs` or comparison for tensors. For these, `map` is the only form, and the table has
no operator time. The gradient case uses `ember.autograd.map[gelu, gelu_grad]`, which takes
the derivative as a second formula.

## Run

```sh
make fused                                             # all sizes, CPU and GPU
uv run mojo run -I . -D N=1048576 experiments/fused/fused.mojo
uv run python experiments/fused/fused_torch.py          # or with the element count
```

Both programs print a table: microseconds per call, as the best of 8 rounds of about 20 ms
after 0.5 s of calls that do not count, and the largest error of the fused result against
the formula in float64 over 4,096 elements. The inputs are random float32 values.

The warm-up matters on the GPU. While the CPU makes the inputs of a case, the GPU slows
its clock, and for the first 0.3 s after that a call took up to twice as long: the
normalization measured 2,062 µs with two warm-up rounds and 1,013 µs with 0.5 s.

## Results

Ember at this commit and PyTorch 2.15 on an RTX 5060 Ti and a Ryzen 7 9850X3D (8 cores, 8
threads in both libraries) under WSL2, measured on 2026-12-12. Microseconds per call.

### GPU

16,777,216 elements (64 MB per tensor):

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 3,778 | 364 | 3,976 | 398 | 399 |
| SiLU | 895 | 364 | 973 | 371 | 367 |
| Mish | | 364 | 3,072 | 368 | 368 |
| Squareplus | 1,984 | 363 | 2,004 | | 371 |
| Huber terms | | 530 | 3,310 | 608 | 530 |
| Focal terms | | 527 | 9,745 | | 532 |
| Normalization | 2,847 | 1,013 | 2,854 | | 1,020 |
| AdamW step | 5,413 | 1,753 | 5,575 | 3,223 | 1,278 |
| GELU with gradient | | 1,295 | 10,640 | 859 | |

1,048,576 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 71.6 | 7.7 | 110.6 | 7.5 | 14.1 |
| SiLU | 23.8 | 7.9 | 17.8 | 8.0 | 12.5 |
| Mish | | 10.7 | 62.4 | 10.9 | 12.7 |
| Squareplus | 39.5 | 8.0 | 40.0 | | 12.6 |
| Huber terms | | 8.1 | 65.3 | 10.2 | 12.5 |
| Focal terms | | 9.5 | 236.2 | | 13.6 |
| Normalization | 44.9 | 12.6 | 60.1 | | 13.9 |
| AdamW step | 154.1 | 24.3 | 145.0 | 72.2 | 18.8 |
| GELU with gradient | | 70.4 | 538.0 | 236.9 | |

65,536 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 55.3 | 6.1 | 55.2 | 6.2 | 12.2 |
| SiLU | 12.2 | 13.8 | 13.0 | 6.3 | 13.5 |
| Mish | | 5.7 | 45.8 | 7.3 | 12.0 |
| Squareplus | 30.2 | 6.2 | 32.0 | | 12.5 |
| Huber terms | | 6.0 | 52.5 | 7.1 | 12.5 |
| Focal terms | | 7.1 | 139.0 | | 15.0 |
| Normalization | 35.5 | 6.8 | 40.0 | | 13.9 |
| AdamW step | 76.3 | 19.2 | 93.4 | 44.3 | 13.9 |
| GELU with gradient | | 77.9 | 385.7 | 237.0 | |

What the numbers show:

- **A fused formula is bound by memory, whatever it computes.** For 16.8 million elements,
  GELU, SiLU, Mish and Squareplus all take 364 µs: one 64 MB read and one write at
  370 GB/s. Two input tensors take 530 µs and five take 1,013 µs. The operators read and
  write memory once per operation, so the focal terms cost PyTorch 9.7 ms.
- **`map` is as fast as the kernel `torch.compile` generates**, and as PyTorch's built-in
  functions, within 2 % at the large size. Mojo compiles the formula with the program;
  PyTorch compiles it at the first call.
- **Small tensors are bound by the launch.** One call takes about 6 µs in Ember and in
  PyTorch's built-in functions, and 12 µs through `torch.compile`. Times below 20 µs vary
  between runs: SiLU at 65,536 elements measured 6.7, 7.2 and 13.8 µs in three runs.
- **The AdamW step is three kernels in Ember**, one for each tensor it updates, since a
  formula has one output: 1,753 µs. `torch.compile` writes the three tensors from one
  kernel and reads each input once: 1,278 µs, 27 % less. The in-place calls that
  `torch.optim.AdamW` makes take 3,223 µs.
- **The gradient case is 51 % slower than PyTorch's built-in GELU at the large size** and
  3 times faster at the small ones. Both passes of the formula are one kernel each in both
  libraries. The difference is the loss: Ember's `sum` writes its gradient as a tensor of
  ones (64 MB), which the backward formula then reads. PyTorch keeps it as one number.
  A model's loss is not a sum over 16.8 million activations, so a training step does not
  pay this.

### CPU

16,777,216 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 20,832 | 1,343 | 84,854 | 10,067 | 9,538 |
| SiLU | 4,758 | 1,371 | 17,860 | 8,139 | 8,019 |
| Mish | | 1,323 | 63,120 | 13,441 | 8,548 |
| Squareplus | 33,495 | 1,276 | 42,295 | | 7,995 |
| Huber terms | | 2,766 | 66,756 | 8,911 | 8,804 |
| Focal terms | | 3,297 | 202,766 | | 11,230 |
| Normalization | 47,429 | 7,221 | 54,570 | | 12,228 |
| AdamW step | 68,256 | 8,073 | 115,601 | 25,049 | 25,990 |
| GELU with gradient | | 13,228 | 191,147 | 20,706 | |

1,048,576 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 539.7 | 76.5 | 3,401.8 | 194.0 | 205.3 |
| SiLU | 133.8 | 72.9 | 52.2 | 51.7 | 56.6 |
| Mish | | 80.9 | 1,707.4 | 398.6 | 70.0 |
| Squareplus | 2,972.8 | 56.9 | 125.6 | | 25.8 |
| Huber terms | | 69.7 | 1,549.5 | 24.4 | 35.9 |
| Focal terms | | 365.0 | 6,610.6 | | 280.7 |
| Normalization | 3,069.3 | 94.4 | 1,196.7 | | 66.4 |
| AdamW step | 3,495.7 | 171.8 | 3,176.3 | 136.5 | 70.0 |
| GELU with gradient | | 888.9 | 2,056.7 | 374.0 | |

65,536 elements:

| Formula | Ember, operators | Ember, `map` | PyTorch, operators | PyTorch, built-in | `torch.compile` |
| ------- | ---------------: | -----------: | -----------------: | ----------------: | --------------: |
| GELU | 28.8 | 9.1 | 54.8 | 11.8 | 27.1 |
| SiLU | 10.4 | 7.9 | 12.7 | 10.9 | 9.3 |
| Mish | | 9.0 | 35.0 | 83.0 | 9.7 |
| Squareplus | 668.1 | 4.0 | 22.6 | | 7.9 |
| Huber terms | | 3.0 | 97.7 | 5.8 | 7.9 |
| Focal terms | | 51.5 | 109.9 | | 23.3 |
| Normalization | 674.7 | 10.6 | 30.5 | | 8.5 |
| AdamW step | 714.1 | 10.0 | 63.3 | 31.9 | 9.5 |
| GELU with gradient | | 63.1 | 169.7 | 67.8 | |

What the numbers show:

- **At 16.8 million elements, `map` is 2 to 7 times faster than PyTorch in any form.**
  PyTorch's time is the new 64 MB result: the first write to each of its pages is a page
  fault. `torch.sigmoid(x)` takes 8.4 ms and `torch.sigmoid(x, out=y)` 1.4 ms. Ember asks
  for transparent huge pages for buffers of 2 MiB and more, so its new result has 32 pages
  instead of 16,384.
- **At 1 million elements, `torch.compile` is up to 2.4 times faster for cheap formulas**
  (Squareplus, Huber, AdamW). Every Ember formula takes 57 to 94 µs there, whatever it
  computes: the loop runs as 4 tasks, and starting them costs 5 to 30 µs
  ([no thread pool in Mojo 1.2](../roadmap.md)). PyTorch's pool is already running.
- **At 65,536 elements the loop runs on the calling thread**, and `map` is equal to or
  faster than `torch.compile`, except for the focal terms.
- **The focal terms are 2.2 times slower than `torch.compile` at 65,536 elements.** The
  formula calls `log`, which is the scalar library function on the CPU: 0.8 ns per element
  on one thread. `exp` and `sqrt` are vectorized.
- **Ember's operator times for Squareplus, the normalization and AdamW are the time of
  `pow`.** Ember has no square-root operator, so the operator form writes `x ** 0.5`:
  10 ns per element. In the formula, `sqrt` is one instruction.
- **The gradient case at 1 million elements is 2.4 times slower than PyTorch's built-in.**
  About 440 of Ember's 889 µs are `sum`, a single-threaded float64 loop on the CPU
  ([roadmap](../roadmap.md)).

### Accuracy

The largest error against float64, relative to the larger of 1 and the value:

| | Ember, `map` | `torch.compile` |
| --- | ---: | ---: |
| The eight formulas | 0.3e-7 to 4.6e-7 | 0.6e-7 to 3.7e-7 |
| The GELU gradient | 1.7e-6 to 2.4e-6 | 3.0e-7 to 3.4e-7 (operators) |

The GELU gradient contains `1 - tanh(u)²`, which cancels near 1 and multiplies the error of
`tanh` (up to 4.8 ulp in Ember, see [the GPU kernels page](../performance/gpu-kernels.md#tanh))
by up to 10 for inputs near 4.
