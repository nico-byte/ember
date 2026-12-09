from ember import Tensor, matmul, matmul_nt, relu
from ember.nn import Linear

comptime F32 = DType.float32


def main() raises:
    # --8<-- [start:tensors]
    var a = Tensor[F32](64, 128)  # zero-initialized, shape [64, 128]
    var b = Tensor[F32](128, 32)
    a.rand()  # uniform in [0, 1)
    b.rand()
    a[0, 0] = 1.5  # write one element
    print(a.shape(), a.rank(), a[0, 0])
    # --8<-- [end:tensors]

    # --8<-- [start:matmul]
    var c = matmul(a, b)  # [64, 128] @ [128, 32] -> [64, 32]
    var w = Tensor[F32](10, 128)  # stored as [out, in], like torch
    w.rand()
    var d = matmul_nt(a, w)  # a @ w.T -> [64, 10], without a copy of w.T
    print(c.shape(), d.shape())
    # --8<-- [end:matmul]

    # --8<-- [start:layer]
    var layer = Linear[F32](128, 10)
    var y = relu(layer.forward(a))  # [64, 10]
    print(layer, "->", y.shape())
    # --8<-- [end:layer]
