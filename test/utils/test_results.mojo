from std.python import PythonObject


struct TensorTestResults:
    var passed: Int
    var failed: Int
    var total: Int

    def __init__(out self):
        self.passed = 0
        self.failed = 0
        self.total = 0

    def _record(mut self, ok: Bool):
        self.total += 1
        if ok:
            self.passed += 1
        else:
            self.failed += 1

    def assert_close(
        mut self,
        actual: Float64,
        expected: Float64,
        test_name: String,
        rtol: Float64 = 1e-5,
        atol: Float64 = 1e-6,
    ):
        var ok = abs(actual - expected) <= atol + rtol * abs(expected)
        self._record(ok)
        if not ok:
            print("✗ FAIL:", test_name, "- Expected:", expected, "Got:", actual)

    def assert_shape_equal(
        mut self,
        actual_shape: List[Int],
        expected_shape: List[Int],
        test_name: String,
    ):
        var ok = actual_shape == expected_shape
        self._record(ok)
        if not ok:
            print(
                "✗ FAIL:",
                test_name,
                "- Shape mismatch - Expected:",
                expected_shape,
                "Got:",
                actual_shape,
            )

    def print_summary(self):
        print("\n" + "=" * 50)
        print("TEST SUMMARY")
        print("=" * 50)
        print("Total tests:", self.total)
        print("Passed:", self.passed)
        print("Failed:", self.failed)
        if self.failed == 0:
            print("All tests passed!")
        else:
            print("Some tests failed. Please check the details above.")
        print("=" * 50)
