"""Exchange of tensors with Python libraries.

`ember` itself does not import Python. Import from here when a program
works with NumPy arrays: `from ember.interop import from_numpy`.
"""

from .numpy import from_numpy, numpy_view
