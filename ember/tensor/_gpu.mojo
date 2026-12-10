"""The GPU contexts that tensors share, one per GPU. Internal.

A `DeviceContext` holds a GPU's stream, and creating one costs about a
hundred milliseconds, so Ember creates one per GPU on first use and keeps it.
The contexts live in a `_Global` of the standard library, an internal API
that a Mojo update may change.
"""

from std.ffi import _Global
from std.sys import has_accelerator

from max.gpu.host import DeviceContext

from ember.tensor.device import Device, gpu_count


struct _Contexts(Movable):
    var contexts: List[Optional[DeviceContext]]

    def __init__(out self):
        self.contexts = List[Optional[DeviceContext]]()


def _new_contexts() -> _Contexts:
    return _Contexts()


comptime _CONTEXTS = _Global["ember_gpu_contexts", _new_contexts]


def gpu_context(device: Device) raises -> DeviceContext:
    """The context of a GPU, created on first use.

    Not thread-safe on first use: create GPU tensors from one thread first.

    Args:
        device: A GPU.

    Returns:
        The context; copies share the GPU's stream.

    Raises:
        An error if `device` is not a GPU, Ember was compiled without GPU
        support, or the GPU does not exist.
    """
    if not device.is_gpu():
        raise Error("gpu_context: ", device, " is not a GPU")
    comptime if not has_accelerator():
        raise Error(
            "Ember was compiled without GPU support: Mojo found no GPU when"
            " it compiled Ember"
        )
    else:
        var count = gpu_count()
        if device.index < 0 or device.index >= count:
            raise Error(
                "no ", device, ": this machine has ", count, " GPU(s) for Ember"
            )
        var state = _CONTEXTS.get_or_create_ptr()
        while len(state[].contexts) <= device.index:
            state[].contexts.append(None)
        if not state[].contexts[device.index]:
            state[].contexts[device.index] = DeviceContext(
                device_id=device.index
            )
        return state[].contexts[device.index].value()
