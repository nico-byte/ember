"""The precision of float32 matrix products on the GPU.

As in PyTorch, `set_float32_matmul_precision("high")` lets float32
products run on tensor cores in TF32: each input is rounded to 10 bits of
mantissa (to nearest, as cuBLAS rounds) and the
products are summed in float32. Large products then take about a quarter
less time; results differ from float32 ones by about 1e-4 relative instead
of 1e-7. The default, "highest", keeps every product in float32.

The setting also covers the forward pass of convolutions with at least
256 inputs per output (channels x kernel), whose product is faster on
tensor cores; the other convolution passes stay in float32, which is
faster for them (PyTorch has a separate switch for convolutions,
`torch.backends.cudnn.allow_tf32`, on by default). The setting applies to
the GPU only: the CPU always computes in float32. A captured
step keeps the kernels chosen when it was recorded.

The setting lives in a `_Global` of the standard library, an internal API
that a Mojo update may change, as Ember's GPU contexts do.
"""

from std.ffi import _Global


struct _Precision(Movable):
    var tf32: Bool

    def __init__(out self):
        self.tf32 = False


def _new_precision() -> _Precision:
    return _Precision()


comptime _PRECISION = _Global["ember_matmul_precision", _new_precision]


def set_float32_matmul_precision(precision: String) raises:
    """Set the precision of float32 matrix products on the GPU, for the
    whole process.

    Args:
        precision: "highest" (the default) computes in float32; "high" and
            "medium" allow TF32 tensor cores. PyTorch's "medium" also
            allows bfloat16; Ember treats it as "high".

    Raises:
        An error for any other value, or if the setting's global state
        cannot be created.
    """
    var tf32: Bool
    if precision == "highest":
        tf32 = False
    elif precision == "high" or precision == "medium":
        tf32 = True
    else:
        raise Error(
            "set_float32_matmul_precision: '",
            precision,
            "' is not 'highest', 'high' or 'medium'",
        )
    _PRECISION.get_or_create_ptr()[].tf32 = tf32


def get_float32_matmul_precision() raises -> String:
    """The precision of float32 matrix products on the GPU.

    Returns:
        "highest" or "high" ("medium" reads back as "high").

    Raises:
        An error if the setting's global state cannot be created.
    """
    return "high" if allow_tf32() else "highest"


def allow_tf32() raises -> Bool:
    """Whether float32 products on the GPU may use TF32 tensor cores.

    Returns:
        True after `set_float32_matmul_precision("high")` or "medium".

    Raises:
        An error if the setting's global state cannot be created.
    """
    return _PRECISION.get_or_create_ptr()[].tf32
