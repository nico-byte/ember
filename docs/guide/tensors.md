# Tensors

`Tensor[dtype]` is an N-dimensional array of one element type, for example
`Tensor[DType.float32]`. Its elements are in row-major (C) order. The
[reference](../reference/tensor.md) lists every method.

## Create a tensor

| Code                                    | Result                                                 |
| --------------------------------------- | ------------------------------------------------------ |
| `Tensor[F32](2, 3)`                     | Shape [2, 3], all zeros.                               |
| `Tensor[F32]([2, 3, 4])`                | Shape [2, 3, 4], all zeros.                            |
| `Tensor[F32]([2, 3], fill=1.0)`         | Shape [2, 3], all ones.                                |
| `Tensor[F32].scalar(5.0)`               | Shape [], one element.                                 |
| `Tensor[F32].uninitialized([2, 3])`     | Shape [2, 3], contents not defined.                    |
| `from_numpy[F32](array)`                | A copy of a NumPy array, converted to `F32` if needed. |

Use `uninitialized` only when your code writes every element before it reads one. It saves
the time to write zeros. Ember uses it for matmul outputs.

Fill an existing tensor with `t.fill(value)` or `t.rand()`. `rand()` gives uniform values in
[0, 1). To make the values repeatable, call `std.random.seed(n)` first.

## Read and write elements

```mojo
var t = Tensor[F32](2, 3)
t[1, 2] = 4.0
print(t[1, 2], t.shape(), t.rank(), len(t))  # 4.0 [2, 3] 2 6
```

For loops over all elements, `t.load(i)` and `t.store(i, value)` read and write the element at
offset `i`, which is the row-major index for a contiguous tensor. They do no bounds check.

## Memory and views

The memory of a tensor is reference-counted. `t.view()` and `t.slice(i, j, rows, cols)` share
it without a copy and keep it alive, so a view stays valid after `t` is destroyed, e.g. when a
function returns a slice of a local tensor. `t.copy()` makes a deep copy.

Kernels take the pointer `t.unsafe_ptr()`. It carries the origin of `t`, so Mojo keeps `t`
alive while the pointer is used, and it is mutable only if `t` is. It does no bounds check.
Kernels take pointers of any origin, e.g. `MutPointer[Scalar[dtype], _]`. Two mutable pointers
to one tensor in one call are an error; use the in-place kernel, e.g. `binary_inplace`.

`Tensor.unsafe_from_pointer(ptr, layout)` makes a tensor over memory that it does not keep
alive. Ember uses it inside kernels, for packed buffers and views that only live during the
call.

## Arithmetic

`+`, `-`, `*`, `/` and `**` operate elementwise on two tensors, or on a tensor and a scalar.
The loops use SIMD.

!!! warning "No broadcasting"
    Both tensors must have the same number of elements. Ember does not check this.
    PyTorch broadcasts `[2, 3] + [3]`, but Ember reads past the end of the smaller tensor.

## Shapes

- **`reshape(shape)`** returns a new tensor with the same elements and a new shape. The
  number of elements must not change.
- **`T()`** returns the transpose of a 2D tensor as a new contiguous tensor.
- **`transpose(axis1, axis2)`** swaps two axes and returns a new contiguous tensor.

All three make a copy. PyTorch returns views from these functions. Ember does not.

## Views

`t.slice(i, j, rows, cols)` returns a 2D view into `t`, with no copy. The view uses the
memory of `t`, so:

- A change through the view also changes `t`.
- The view must not exist longer than `t`.
- The view keeps the strides of `t`. It is not contiguous.

!!! note "Current limit"
    `copy()`, `reshape()` and the operators read a tensor as one contiguous block. Do not
    give them a view. The matmul kernel uses views internally, with the correct strides.

## NumPy

The NumPy functions are in `ember.interop`, so that `ember` itself does not import Python:

```mojo
from ember.interop import from_numpy, numpy_view
```

`from_numpy[F32](array)` accepts an array of any dtype and memory order. NumPy converts it to
the dtype of the tensor and to C order first. Then Ember copies it in one block.

`numpy_view[F32](array)` makes no copy. The tensor reads and writes the memory of the array,
with its shape and strides, so a transposed array becomes a strided view. The dtype must
match. The view keeps the array alive, so it stays valid when Python drops the array. The
Python package uses it to run the matmul
on NumPy arrays without copies.

To get data out, the tests copy the memory into a NumPy array. See `_to_numpy` in
[`test/nn_test.mojo`](https://github.com/nico-byte/ember/blob/master/test/nn_test.mojo).
