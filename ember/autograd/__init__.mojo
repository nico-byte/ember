"""Automatic differentiation: a tape of recorded operations, run in reverse.
"""

from .tape import BackwardFn, Node, Tape, Value
