"""autoLie: Lie derivatives and Lie brackets of arbitrary numpy vector fields, by automatic differentiation.

The core works on autograd. `autolie.jax_lie` has the same operators on JAX (install the `jax` extra).
"""

from importlib.metadata import PackageNotFoundError, version

from autolie.lie_lib import L_bracket, L_d, L_dot, bracket_field
from autolie.op_plus import operable

try:
    __version__ = version("autolie")
except PackageNotFoundError:  # running from a source tree that is not installed
    __version__ = "0+unknown"

__all__ = ["L_bracket", "L_d", "L_dot", "bracket_field", "operable", "__version__"]
