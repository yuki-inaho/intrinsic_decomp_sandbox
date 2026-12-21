"""intrinsic_decomp: intrinsic image decomposition of Fu, Zhang and Xiao (ICME 2019).

An RGB image I in [0, 1] is split into reflectance R (RGB) and grey shading S with
I ≈ R × S and I ≤ S, by an L0 reflectance-sparsity prior, a smooth-shading prior and an
absolute-scale prior, solved by ADMM with FFT sub-problems. The solver core is written in
Go (several CPU backends, including AVX2 and AVX-512); a NumPy reference implementation
is the ``"numpy"`` backend.
"""

from ._params import Params
from .api import BACKENDS, DecompositionResult, available_backends, decompose
from .errors import BackendUnavailableError, NativeError, NativeLibraryNotFoundError

__all__ = [
    "BACKENDS",
    "BackendUnavailableError",
    "DecompositionResult",
    "NativeError",
    "NativeLibraryNotFoundError",
    "Params",
    "available_backends",
    "decompose",
]
__version__ = "0.1.0"
