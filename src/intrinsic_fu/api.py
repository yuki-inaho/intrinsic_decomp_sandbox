"""Public API: decompose() and backend discovery."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from . import _native
from ._params import Params
from .errors import BackendUnavailableError
from .reference import decompose_reference

#: All backends, slowest first. "numpy" is the reference implementation.
BACKENDS = ("numpy",) + _native.GO_BACKENDS
#: Preference order of backend="auto" (fastest first). auto picks the first one that is
#: available and reports its name in DecompositionResult.backend.
AUTO_ORDER = ("go-avx512", "go-avx2", "go-soa32")


@dataclass
class DecompositionResult:
    reflectance: np.ndarray  # H×W×3
    shading: np.ndarray  # H×W
    iterations: int
    converged: bool
    eps_r: np.ndarray  # relative change of R per iteration
    eps_s: np.ndarray  # relative change of S per iteration
    backend: str
    workers: int
    elapsed_s: float
    params: Params = field(default_factory=Params)

    @property
    def reconstruction(self) -> np.ndarray:
        """R × S, to compare with the input."""
        return self.reflectance * self.shading[..., None]


def available_backends() -> list[str]:
    """Backends that can run here (the Go library must be built)."""
    names = ["numpy"]
    names += [b for b in _native.GO_BACKENDS if _native.backend_unavailable_reason(b) is None]
    return names


def _resolve_backend(backend: str) -> str:
    if backend == "auto":
        for b in AUTO_ORDER:
            if _native.backend_unavailable_reason(b) is None:
                return b
        raise BackendUnavailableError("backend='auto' found none of " + ", ".join(AUTO_ORDER))
    if backend not in BACKENDS:
        raise BackendUnavailableError(f"unknown backend {backend!r}; choose one of {BACKENDS} or 'auto'")
    return backend


def as_float_image(image: np.ndarray) -> np.ndarray:
    """Validate an H×W×3 image and return it as C-contiguous float64 in [0, 1].

    uint8 input is divided by 255. Float input must already be in [0, 1]; it is not clipped.
    """
    a = np.asarray(image)
    if a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"image must be H×W×3, got shape {a.shape}")
    if a.shape[0] < 2 or a.shape[1] < 2:
        raise ValueError(f"image must be at least 2×2, got {a.shape[:2]}")
    if a.dtype == np.uint8:
        a = a.astype(np.float64) / 255.0
    elif np.issubdtype(a.dtype, np.floating):
        a = a.astype(np.float64)
    else:
        raise ValueError(f"image dtype must be uint8 or floating, got {a.dtype}")
    if not np.all(np.isfinite(a)):
        raise ValueError("image contains NaN or Inf")
    if a.min() < 0 or a.max() > 1:
        raise ValueError(f"float image values must be in [0, 1], got [{a.min()}, {a.max()}]")
    return np.ascontiguousarray(a)


def decompose(
    image: np.ndarray, params: Params | None = None, backend: str = "auto", workers: int | None = None
) -> DecompositionResult:
    """Split ``image`` (H×W×3, float in [0, 1] or uint8) into reflectance and shading.

    ``backend`` is one of :data:`BACKENDS` or ``"auto"`` (fastest available Go backend, see
    :data:`AUTO_ORDER`). An unavailable backend raises :class:`BackendUnavailableError`.
    ``workers`` is the number of goroutines (default: ``os.cpu_count()``; go-naive uses one).
    """
    p = (params or Params()).validate()
    img = as_float_image(image)
    name = _resolve_backend(backend)
    n_workers = int(workers) if workers is not None else (os.cpu_count() or 1)
    t0 = time.perf_counter()
    if name == "numpy":
        r, s, info = decompose_reference(img, p)
        info["workers"] = 1
    else:
        r, s, info = _native.decompose_native(img, p, name, n_workers)
    elapsed = time.perf_counter() - t0
    return DecompositionResult(
        reflectance=r,
        shading=s,
        iterations=info["iterations"],
        converged=info["converged"],
        eps_r=info["eps_r"],
        eps_s=info["eps_s"],
        backend=name,
        workers=info["workers"],
        elapsed_s=elapsed,
        params=p,
    )
