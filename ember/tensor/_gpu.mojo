"""The GPU contexts that tensors share, one per GPU. Internal.

A `DeviceContext` holds a GPU's stream, and creating one costs about a
hundred milliseconds, so Ember creates one per GPU on first use and keeps it.
The contexts live in a `_Global` of the standard library, an internal API
that a Mojo update may change.

While `ember.tensor.capture` records a step, `gpu_context` returns the
recording context of that GPU instead: every launch, copy and allocation of
Ember's GPU code then goes into the graph, without a change to that code.
"""

from std.ffi import _Global
from std.sys import has_accelerator

from max.gpu.host import DeviceContext

from ember.tensor.device import Device, gpu_count


struct _Contexts(Movable):
    var contexts: List[Optional[DeviceContext]]
    var recording: Optional[DeviceContext]
    """The context that records a captured step, if one is being recorded."""
    var recording_gpu: Int
    """The GPU of `recording`."""

    def __init__(out self):
        self.contexts = List[Optional[DeviceContext]]()
        self.recording = None
        self.recording_gpu = -1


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
        if state[].recording and state[].recording_gpu == device.index:
            return state[].recording.value()
        while len(state[].contexts) <= device.index:
            state[].contexts.append(None)
        if not state[].contexts[device.index]:
            state[].contexts[device.index] = DeviceContext(
                device_id=device.index
            )
        return state[].contexts[device.index].value()


def _set_recording(device: Device, var ctx: Optional[DeviceContext]) raises:
    """Make `gpu_context(device)` return `ctx` until the next call; None
    ends the recording. Internal: `capture` uses it."""
    var state = _CONTEXTS.get_or_create_ptr()
    state[].recording = ctx^
    state[].recording_gpu = device.index if state[].recording else -1


def is_recording() raises -> Bool:
    """Whether a captured step is being recorded.

    Returns:
        True inside the body passed to `capture`.

    Raises:
        An error if the global state cannot be created.
    """
    comptime if not has_accelerator():
        return False
    else:
        var state = _CONTEXTS.get_or_create_ptr()
        return Bool(state[].recording)
