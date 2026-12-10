# ember-mojo

Fast matrix products and neural network training for NumPy arrays, with an API like
PyTorch's. It is [Ember](https://github.com/nico-byte/ember), a tensor, autograd and
neural network library written in [Mojo](https://mojolang.org).

```sh
pip install ember-mojo
```

```python
import numpy as np
import ember

a = np.random.rand(2048, 2048).astype(np.float32)
b = np.random.rand(2048, 2048).astype(np.float32)
c = ember.matmul(a, b)  # same result as a @ b

w = np.random.rand(1024, 2048).astype(np.float32)
y = ember.matmul_nt(a, w)  # a @ w.T, with no copy of w.T
```

## Training

```python
import numpy as np
import ember

model = ember.Sequential(
    ember.Conv2d(1, 32, 3, padding=1),
    ember.ReLU(inplace=True),
    ember.MaxPool2d(2),
    ember.Flatten(),
    ember.Linear(32 * 14 * 14, 10),
)
opt = ember.SGD(model.parameters(), lr=0.05)
tape = ember.Tape()

for images, labels in batches:  # float32 [64, 1, 28, 28] and int labels [64]
    loss = ember.cross_entropy(model(tape.input(images)), labels)
    tape.backward(loss)
    opt.step()
    opt.zero_grad()
    tape.reset()

predictions = model(test_images).argmax(axis=1)  # on arrays: no tape
```

Layers: `Linear`, `Conv2d`, `MaxPool2d`, `ReLU` (also in place), `Sigmoid`, `Tanh`,
`Flatten`, `Sequential`, and `Module` for your own models. Losses: `cross_entropy`, `mse`.
Optimizers: `SGD`, `Adam`. The gradients come from a tape: `tape.input(array)` adds data,
`tape.backward(loss)` calculates the gradients, `tape.reset()` starts the next step. The
backward pass frees each intermediate value as soon as it is not needed.

A small CNN on MNIST trains at 3.5 s per epoch from Python, 4 % slower than the same model
written in Mojo. The [guide](https://nico-byte.github.io/ember/getting-started/python/)
lists the whole API.

## How it works

The package contains the Mojo source of Ember. The first `import ember` compiles it
for the CPU of your machine, for example with AVX-512 on a recent x86 CPU or NEON on Apple
silicon. This takes about 10 seconds. Later imports use the compiled file from a cache.

The functions read the NumPy arrays in place and write the result into a new array. There is
no copy when the inputs are C-contiguous and have the result dtype.

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon. These are the
  platforms of the Mojo compiler.
- Python 3.10 to 3.14.
- The `mojo` and `max` packages, about 1 GB. pip installs them as dependencies.

## Matrix products

| Function             | Result                                                                   |
| -------------------- | ------------------------------------------------------------------------ |
| `matmul(a, b)`       | `a @ b`, with the shape rules of `numpy.matmul` (1D, 2D, batches, broadcasting). |
| `matmul_nt(a, b)`    | `a @ b.T` for 2D arrays.                                                 |

Both accept float32 and float64 arrays. The result is float64 if an operand is float64.

## Speed

Mean GFLOP/s for square float32 matrices on a Ryzen 7 9850X3D (8 cores, AVX-512):

| Sizes     | Ember | NumPy (OpenBLAS) | PyTorch (MKL) |
| --------- | ----: | ---------------: | ------------: |
| 200-1000  |   590 |              400 |           533 |
| 1000-2400 |  1348 |             1029 |           771 |
| 2400-4000 |  1585 |             1375 |           973 |

The [documentation](https://nico-byte.github.io/ember/) gives the method and more results.

## License

Apache License 2.0. See [LICENSE](https://github.com/nico-byte/ember/blob/master/LICENSE).
