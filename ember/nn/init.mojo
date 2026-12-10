"""The random initialization of new layers."""

import std.random as random


def seed(value: Int):
    """Seed the random numbers that initialize new layers.

    Layers created after the same seed get the same weights.

    Args:
        value: The seed.
    """
    random.seed(value)
