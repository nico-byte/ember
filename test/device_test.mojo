from ember import Device, Tensor, gpu_count
from test.utils.test_results import TensorTestResults

comptime F32 = DType.float32


def _counting(shape: List[Int]) -> Tensor[F32]:
    """A tensor with the elements 0, 1, 2, ..."""
    var t = Tensor[F32](shape)
    for i in range(t.size):
        t.store(i, Float32(i))
    return t^


def check_device_type(mut results: TensorTestResults) raises:
    print("\nTest: Device")
    results.assert_close(
        Float64(Int(Device.cpu() == Device.cpu())), 1, "cpu == cpu"
    )
    results.assert_close(
        Float64(Int(Device.gpu(0) != Device.gpu(1))), 1, "gpu:0 != gpu:1"
    )
    results.assert_close(
        Float64(Int(Device.cpu() != Device.gpu())), 1, "cpu != gpu"
    )
    results.assert_close(
        Float64(Int(String(Device.gpu(1)) == "gpu:1")), 1, "gpu text"
    )
    results.assert_close(
        Float64(Int(String(Device.cpu()) == "cpu")), 1, "cpu text"
    )


def check_cpu_tensors(mut results: TensorTestResults) raises:
    print("\nTest: tensors on the CPU")
    var a = _counting([2, 3])
    results.assert_close(
        Float64(Int(a.device() == Device.cpu())), 1, "new tensor on the CPU"
    )
    # to() the same device is a view: it shares the memory.
    var same = a.to(Device.cpu())
    same.store(0, 42)
    results.assert_close(Float64(a.load(0)), 42, "to(cpu) of a CPU tensor")
    var z = Tensor[F32].zeros([4], Device.cpu())
    results.assert_close(Float64(z[3]), 0, "zeros on the CPU")


def check_gpu_tensors(mut results: TensorTestResults) raises:
    if gpu_count() == 0:
        print("\nSkipped: GPU tensors (no GPU)")
        return
    print("\nTest: tensors on the GPU")
    var a = _counting([3, 4])
    var g = a.gpu()
    results.assert_close(
        Float64(Int(g.device() == Device.gpu(0))), 1, "gpu() is on gpu:0"
    )
    results.assert_close(
        Float64(Int(g.view([4, 3]).device() == Device.gpu())),
        1,
        "a view keeps the device",
    )
    results.assert_close(
        Float64(Int(g.slice(1, 0, 2, 4).device() == Device.gpu())),
        1,
        "a slice keeps the device",
    )
    var back = g.cpu()
    results.assert_close(Float64(Int(back == a)), 1, "round trip")

    # The copy is complete when to() returns.
    a.store(5, -1)
    results.assert_close(Float64(g.cpu().load(5)), 5, "copy, not a view")

    # copy() and fill() run on the GPU.
    var g2 = g.copy()
    g2.fill(7)
    results.assert_close(Float64(g2.cpu()[2, 3]), 7, "fill on the GPU")
    results.assert_close(Float64(g.cpu()[2, 3]), 11, "copy is deep")
    var z = Tensor[F32].zeros([1000], Device.gpu())
    results.assert_close(Float64(z.cpu()[999]), 0, "zeros on the GPU")

    var strided = a.slice(0, 0, 3, 2)
    var raised = False
    try:
        _ = strided.gpu()
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "non-contiguous refused")

    raised = False
    try:
        _ = a.to(Device.gpu(gpu_count()))
    except:
        raised = True
    results.assert_close(Float64(Int(raised)), 1, "missing GPU refused")


def device_test() raises:
    var results = TensorTestResults()
    check_device_type(results)
    check_cpu_tensors(results)
    check_gpu_tensors(results)
    results.print_summary()
    if results.failed > 0:
        raise Error(String(results.failed) + " device checks failed")
