"""intrinsic_decomp: variational intrinsic image / Retinex decompositions on the CPU.

An RGB image I in [0, 1] is split into reflectance R (RGB) and grey shading or
illumination S with I ≈ R × S. Several methods share one API::

    import intrinsic_decomp as idc
    res = idc.decompose(image, "fu2019")            # Fu et al., ICME 2019
    res = idc.decompose(image, "star2020")          # STAR, Xu et al., TIP 2020
    res = idc.decompose(image, "jiep2017")          # JieP, Cai et al., ICCV 2017

The solvers are written in Go (fu2019 has several CPU backends including AVX2 and
AVX-512); each method also has a NumPy reference implementation, the ``"numpy"`` backend.
"""

from . import methods  # registers the methods
from .api import DEFAULT_METHOD, available_backends, backends, decompose
from .core import Decomposition, Method, as_float_image
from .errors import (
    BackendUnavailableError,
    IntrinsicDecompError,
    NativeError,
    NativeLibraryNotFoundError,
    UnknownMethodError,
)
from .methods import *  # noqa: F403  (each method's Params class)
from .registry import get_method, method_names

__all__ = [
    "DEFAULT_METHOD",
    "BackendUnavailableError",
    "Decomposition",
    "IntrinsicDecompError",
    "Method",
    "NativeError",
    "NativeLibraryNotFoundError",
    "UnknownMethodError",
    "as_float_image",
    "available_backends",
    "backends",
    "decompose",
    "get_method",
    "method_names",
    *methods.__all__,
]
__version__ = "0.2.0"
