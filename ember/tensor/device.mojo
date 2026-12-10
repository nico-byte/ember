"""`Device`: where a tensor's memory lives, the CPU or a GPU."""

from std.sys import has_accelerator


struct Device(Equatable, TrivialRegisterPassable, Writable):
    """The CPU or one GPU.

    `Tensor.to(device)` copies a tensor to a device, and `Tensor.device()`
    tells where a tensor is.
    """

    var _kind: Int
    var index: Int
    """The number of the GPU; 0 for the CPU."""

    comptime _CPU = 0
    comptime _GPU = 1

    def __init__(out self, *, _kind: Int, index: Int):
        """A device from its parts. Internal: use `cpu()` or `gpu()`.

        Args:
            _kind: 0 for the CPU, 1 for a GPU.
            index: The number of the GPU.
        """
        self._kind = _kind
        self.index = index

    @staticmethod
    def cpu() -> Self:
        """The CPU.

        Returns:
            The device of host memory.
        """
        return Self(_kind=Self._CPU, index=0)

    @staticmethod
    def gpu(index: Int = 0) -> Self:
        """A GPU. Whether it exists is checked when a tensor moves to it.

        Args:
            index: The number of the GPU, from 0.

        Returns:
            The device.
        """
        return Self(_kind=Self._GPU, index=index)

    def is_cpu(self) -> Bool:
        """Whether this is the CPU.

        Returns:
            True for the CPU.
        """
        return self._kind == Self._CPU

    def is_gpu(self) -> Bool:
        """Whether this is a GPU.

        Returns:
            True for a GPU.
        """
        return self._kind == Self._GPU

    def __eq__(self, other: Self) -> Bool:
        """Whether both are the same device.

        Args:
            other: The other device.

        Returns:
            True if both are the CPU, or the same GPU.
        """
        return self._kind == other._kind and self.index == other.index

    def __ne__(self, other: Self) -> Bool:
        """Whether the devices differ.

        Args:
            other: The other device.

        Returns:
            True if they are not the same device.
        """
        return not self == other

    def write_to(self, mut writer: Some[Writer]):
        """Write `cpu` or `gpu:<index>`.

        Args:
            writer: The writer.
        """
        if self.is_cpu():
            writer.write("cpu")
        else:
            writer.write("gpu:", self.index)

    def write_repr_to(self, mut writer: Some[Writer]):
        """Write `Device(cpu)` or `Device(gpu:<index>)`.

        Args:
            writer: The writer.
        """
        writer.write("Device(", self, ")")


def gpu_count() -> Int:
    """The number of GPUs that Ember can use.

    0 if Ember was compiled for a machine without a GPU, or if no GPU is
    found at run time.

    Returns:
        The number of GPUs.
    """
    comptime if has_accelerator():
        from max.gpu.host import DeviceContext

        return DeviceContext.number_of_devices()
    else:
        return 0
