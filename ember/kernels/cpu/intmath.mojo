"""Small integer helpers for block sizes: rounding, square root, log2."""


@always_inline
def _roundup(a: Int, b: Int) -> Int:
    return ((a + b - 1) // b) * b


@always_inline
def _rounddown(a: Int, b: Int) -> Int:
    return (a // b) * b


def _intsqrt[n: Int]() -> Int:
    """Integer square root, usable at compile time."""
    comptime if n == 0:
        return 0
    var x = n
    var y = (x + 1) // 2
    while y < x:
        x = y
        y = (n // x + x) // 2
    return x


def _log2[n: Int]() -> Int:
    """Floor of log2(n), usable at compile time."""
    var result = 0
    var x = n
    while x > 1:
        x //= 2
        result += 1
    return result
