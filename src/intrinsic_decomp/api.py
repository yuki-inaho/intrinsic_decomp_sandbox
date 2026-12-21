"""Public API: decompose() and method/backend discovery.

``api`` depends on the :class:`~intrinsic_decomp.core.Method` abstraction only; the
methods themselves live in :mod:`intrinsic_decomp.methods`.
"""

from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from . import _native
from .core import Decomposition, as_float_image
from .errors import BackendUnavailableError
from .registry import get_method

DEFAULT_METHOD = "fu2019"


def backends(method: str = DEFAULT_METHOD) -> tuple[str, ...]:
    """All backends of a method ("numpy" first), available on this CPU or not."""
    m = get_method(method)
    return ("numpy",) + _native.backends(m.name)


def available_backends(method: str = DEFAULT_METHOD) -> list[str]:
    """Backends of a method that can run here (the Go library must be built)."""
    m = get_method(method)
    names = ["numpy"]
    names += [b for b in _native.backends(m.name) if _native.backend_unavailable_reason(m.name, b) is None]
    return names


def _resolve_backend(method: str, backend: str) -> str:
    m = get_method(method)
    if backend == "auto":
        for b in m.auto_order:
            if _native.backend_unavailable_reason(m.name, b) is None:
                return b
        raise BackendUnavailableError(f"backend='auto' found none of {', '.join(m.auto_order)} for {m.name}")
    if backend == "numpy":
        return backend
    known = _native.backends(m.name)
    if backend not in known:
        raise BackendUnavailableError(
            f"{m.name} has no backend {backend!r}; choose one of {('numpy',) + known} or 'auto'"
        )
    return backend


def decompose(
    image: np.ndarray,
    method: str = DEFAULT_METHOD,
    *,
    params: Any | None = None,
    backend: str = "auto",
    workers: int | None = None,
) -> Decomposition:
    """Split ``image`` (H×W×3, float in [0, 1] or uint8) into reflectance and shading.

    ``method`` is a name from :func:`intrinsic_decomp.method_names` (``"fu2019"``,
    ``"star2020"``, ``"jiep2017"``). ``params`` is that method's Params instance (default
    values if None). ``backend`` is ``"numpy"`` (reference), a Go backend of the method, or
    ``"auto"`` (fastest available, reported in the result). There is no silent fallback:
    an unknown method or an unavailable backend raises. ``workers`` is the number of
    goroutines (default ``os.cpu_count()``).
    """
    m = get_method(method)
    p = m.check_params(params)
    img = as_float_image(image)
    name = _resolve_backend(m.name, backend)
    n_workers = int(workers) if workers is not None else (os.cpu_count() or 1)
    t0 = time.perf_counter()
    if name == "numpy":
        raw = m.reference(img, p)
        used = 1
    else:
        raw, used = _native.decompose(
            m.name, img, m.native_params(p), name, n_workers, m.history_names, m.max_history(p)
        )
    elapsed = time.perf_counter() - t0
    return Decomposition(
        reflectance=raw.reflectance,
        shading=raw.shading,
        method=m.name,
        backend=name,
        workers=used,
        iterations=raw.iterations,
        converged=raw.converged,
        history=raw.history,
        elapsed_s=elapsed,
        params=p,
    )
