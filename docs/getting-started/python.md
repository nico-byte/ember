# Use Ember from Python

The package `ember-mojo` gives Python programs Ember on NumPy arrays: the matmul, and
training with layers, a tape for the gradients and optimizers.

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

## Matrix products

| Function          | Result                                                                          |
| ----------------- | ------------------------------------------------------------------------------- |
| `matmul(a, b)`    | `a @ b`, with the shape rules of `numpy.matmul`: 1D, 2D, batches, broadcasting. |
| `matmul_nt(a, b)` | `a @ b.T` for 2D arrays.                                                        |

- Both functions accept float32 and float64 arrays, and lists. Other dtypes cause a
  `TypeError`.
- The result is float64 if an operand is float64. Else it is float32.
- Shapes that do not fit cause a `ValueError`.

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

The training API follows PyTorch, on a tape as in the Mojo library (see
[How autograd works](../autograd/design.md)). Every Python name wraps a Mojo name of the
same name, for example `ember.Sequential` wraps `ember.nn.Sequential` and `ember.Tape`
wraps `ember.autograd.Tape`; the [Python bindings](../python-bindings.md) page lists them.
Everything is float32.

| Name | What it is |
| --- | --- |
| `Tape()` | Records the operations of one step. `input(array)` adds data, `leaf(array)` a value that gets a gradient, `backward(loss)` calculates the gradients, `reset()` clears the tape for the next step. `summary()` and `memory()` describe the step. |
| `Value` | A tensor on a tape. `x + y`, `x * y`, `x.sum()`, `x.mean()`, `x.reshape(...)`, `x.flatten()`, `x.relu()`, `x.relu_()`; `x.numpy()`, `x.item()`, `x.grad`, `x.shape`, `x.retain()`. |
| `relu`, `relu_`, `sigmoid`, `tanh`, `linear`, `conv2d`, `max_pool2d` | On a `Value` they are recorded; on an array they run directly and return an array. |
| `cross_entropy(logits, labels)`, `mse(prediction, target)` | Losses. On arrays they return a float. |
| `Linear`, `Conv2d` | Layers with the initialization of the Mojo layers: Xavier-uniform and He-uniform weights, zero biases. `weight` and `bias` are `Parameter`s. |
| `ReLU`, `Sigmoid`, `Tanh`, `MaxPool2d`, `Flatten`, `Sequential` | Building blocks for models. `ReLU(inplace=True)` uses `relu_` on a tape. |
| `Module` | Base class for your own models: set `forward(x)`. `parameters()`, `state_dict()` and `load_state_dict()` work on sub-modules too. |
| `Parameter` | A trainable tensor. `numpy()`, `grad`, `shape`, `assign(array)`. |
| `SGD(params, lr)`, `Adam(params, lr, betas, eps)` | Optimizers. `step()` and `zero_grad()`. |
| `seed(n)` | Seeds the initialization of new layers. |

Rules of the tape:

- `tape.input(array)` uses a float32 C-contiguous array without a copy. Do not change it before
  `reset()`.
- The backward pass frees intermediate values and gradients as soon as nothing needs them. The
  inputs, leaves, parameters and the loss stay readable; call `retain()` on another value
  before `backward` to read it afterwards.
- After `reset()`, the values of the step can no longer be used.
- Parameter gradients add up over steps until `opt.zero_grad()`.

### Speed

The MNIST CNN of [experiments/mnist](../experiments/mnist.md), trained from Python with
[`experiments/mnist/train_cnn.py`](https://github.com/nico-byte/ember/blob/master/experiments/mnist/train_cnn.py),
takes 3.53 s per epoch. The same model in Mojo takes 3.4 s, so the Python layer
costs about 4 %. The work is in the Mojo kernels; Python only passes value ids.

## The first import compiles the kernel

The package contains the Mojo source of Ember, not compiled code. The first
`import ember` compiles it for the CPU of your machine. This takes about 10 s.
The compiled file goes into a cache, so later imports are fast. A new version of the package
compiles again.

This method has two advantages:

- The kernel uses the vector instructions of your CPU, for example AVX-512 or NEON.
- One wheel works on all platforms that Mojo supports.

The disadvantage is the size: the `mojo` and `max` packages that contain the compiler need
about 1 GB.

## Copies

The functions read the NumPy arrays in place. They make a copy of an input only when it is
not C-contiguous or does not have the result dtype. The result is always a new array.

## Speed from Python

Best of 5 runs for square float32 matrices on a Ryzen 7 9850X3D, called from Python:

| Size | `ember.matmul` | NumPy (OpenBLAS) |
| ---: | ------------------: | ---------------: |
|  256 |      231 GFLOP/s    |     117 GFLOP/s  |
| 1024 |      746 GFLOP/s    |     520 GFLOP/s  |
| 2048 |     1917 GFLOP/s    |    1577 GFLOP/s  |
| 3000 |     1633 GFLOP/s    |    1660 GFLOP/s  |

The cost of the Python call is small compared with the product.

## Requirements

- Linux (x86-64 or ARM64, glibc 2.34 or later) or macOS on Apple silicon.
- Python 3.10 to 3.14.

## How the package is made

`make wheel` builds the wheel. The build copies the `ember/` Mojo library into the Python
package, next to the bindings in `python/ember/_ext.mojo`. `make test-python` installs
the wheel into a new environment and runs `test/python/`.

The workflow `.github/workflows/python-package.yml` tests the wheel on Linux x86-64,
Linux ARM64 and macOS. A tag `v<version>` that matches the version in `pyproject.toml`
publishes the wheel to PyPI.
