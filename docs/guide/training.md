# Training a network

This page builds a 784-128-10 multilayer perceptron and trains it with SGD. The code comes
from [`docs/snippets/training.mojo`](https://github.com/nico-byte/ember/blob/master/docs/snippets/training.mojo).
The version that trains on real data is
[`experiments/mnist/train.mojo`](https://github.com/nico-byte/ember/blob/master/experiments/mnist/train.mojo).

## The model

```mojo
--8<-- "docs/snippets/training.mojo:model"
```

`Linear[F32](784, 128)` makes a weight of shape [128, 784] with Xavier-uniform values, and a
bias of shape [1, 128] with zeros.

## One training step

Ember has no automatic differentiation yet. You call each backward function yourself, in
the reverse order of the forward pass:

```mojo
--8<-- "docs/snippets/training.mojo:step"
```

The functions return these values:

| Call                                  | Returns                                            |
| ------------------------------------- | -------------------------------------------------- |
| `cross_entropy(logits, labels)`       | (mean loss, d loss / d logits)                     |
| `layer.backward(input, grad_out)`     | (d loss / d input, d loss / d weight, d loss / d bias) |
| `layer.backward_params(input, grad_out)` | (d loss / d weight, d loss / d bias)            |
| `relu_backward(output, grad_out)`     | d loss / d input of `relu`                         |

The optimizer then updates the parameters in place. Create it once, before the first step,
from the parameters of the model:

```mojo
var model = MLP()
var opt = SGD[F32](model.parameters(), lr=0.1)
```

`parameters()` returns references to the weight and the bias of each layer, not copies.
`opt.step(...)` takes one gradient per parameter, in the same order: here
`fc1.weight`, `fc1.bias`, `fc2.weight`, `fc2.bias`. It raises an error if the number of
gradients or a shape does not match. The optimizer must not outlive the model.

To train with Adam instead, create `Adam[F32](model.parameters(), lr=1e-3)` and change the
type of `opt` in `train_step`. `step` is the same. The defaults of `lr`, `beta1`, `beta2`
and `eps` are those of `torch.optim.Adam`. Adam keeps two running averages for each
parameter, so it uses twice the memory of the parameters.

Each backward function needs a value from the forward pass. Thus `train_step` keeps `h`, the
output of `relu`.

!!! tip "Skip the input gradient of the first layer"
    The loss gradient with respect to the images has no use. `backward_params` does not
    calculate it, so it saves one matmul for each step.

## The training loop

The MNIST example copies a shuffled batch into fixed buffers and calls `train_step` for each
batch. Reuse the buffers between steps. A new allocation for each batch costs time.

```sh
make mnist-data
make mnist
```

## Compare with PyTorch

Each experiment has a `train_torch.py` with the same model, batch size and
learning rate. Run it to compare the loss curve and the time per epoch:

```sh
uv run python experiments/mnist/train_torch.py
```
